"""Select triangular surface patches in an authored rigid-link frame and reduce their normal vibration."""

from dataclasses import dataclass
from fnmatch import fnmatchcase

import numpy as np
import trimesh as tm
from scipy import sparse
from scipy.linalg import eigh
from scipy.signal import butter, lfilter, sosfilt
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from eden.engine.solvers.vibration.body import RHO, C
from eden.engine.solvers.vibration.materials import (
    MembraneMaterial,
    SheetMaterial,
    get_membrane_material,
    get_sheet_material,
)
from eden.engine.solvers.vibration.solver import SAMPLE_RATE
from eden.engine.solvers.vibration.surfaces import _positive


@dataclass(frozen=True)
class Region:
    """Selection in link metres. Masks refer to the original node's faces and vertices.

    Supply either explicit ``tension`` (N/m), ``rigidity`` (N m) and ``density`` (kg/m²),
    a :class:`SheetMaterial` (or preset name) with ``thickness`` in metres for thin metal/wood
    plates, or a :class:`MembraneMaterial` (or preset name) with positive ``tension`` for
    drumheads. With no pins the perimeter is fixed. Closed surfaces omit the constant mode.
    """

    node: str = "*"
    material: str = "*"
    faces: np.ndarray | None = None
    vertices: np.ndarray | None = None
    bounds: tuple | None = None
    pins: np.ndarray | None = None
    tension: float = 0.0
    rigidity: float = 0.0
    density: float = 1.0
    count: int = 48
    sheet: SheetMaterial | str | None = None
    thickness: float | None = None
    membrane: MembraneMaterial | str | None = None

    def __post_init__(self):
        if self.sheet is not None and self.membrane is not None:
            raise ValueError("Pass either sheet or membrane, not both.")
        if self.sheet is not None:
            if self.thickness is None:
                raise ValueError("Specify thickness (in metres) when configuring Region with a sheet material.")
            if self.rigidity != 0.0:
                raise ValueError(
                    "Do not pass both rigidity and sheet; flexural rigidity is derived from sheet and thickness."
                )
            if self.density != 1.0:
                raise ValueError(
                    "Do not pass both density and sheet; areal density is derived from sheet.density * thickness."
                )
            resolved = get_sheet_material(self.sheet)
            object.__setattr__(self, "sheet", resolved)
            object.__setattr__(self, "rigidity", resolved.plate_rigidity(self.thickness))
            object.__setattr__(self, "density", resolved.areal_density(self.thickness))
        elif self.membrane is not None:
            if self.thickness is not None:
                raise ValueError("thickness belongs to sheet materials; MembraneMaterial already specifies thickness.")
            if self.rigidity != 0.0:
                raise ValueError("Do not pass both rigidity and membrane; film bending stiffness comes from membrane.")
            if self.density != 1.0:
                raise ValueError("Do not pass both density and membrane; areal density comes from membrane.")
            if not np.isfinite(self.tension) or self.tension <= 0.0:
                raise ValueError("Specify positive tension (in N/m) when configuring Region with a membrane material.")
            resolved_m = get_membrane_material(self.membrane)
            object.__setattr__(self, "membrane", resolved_m)
            object.__setattr__(self, "rigidity", resolved_m.plate_rigidity)
            object.__setattr__(self, "density", resolved_m.areal_density)
        elif self.thickness is not None:
            raise ValueError("Pass sheet=<SheetMaterial or preset name> together with thickness.")
        _positive(density=self.density)
        if (
            not np.isfinite([self.tension, self.rigidity]).all()
            or min(self.tension, self.rigidity) < 0
            or not max(self.tension, self.rigidity)
        ):
            raise ValueError("Specify positive tension or rigidity and nonnegative coefficients.")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("Use a positive integer mode count.")


def _mask(mask, size):
    if mask is None:
        return np.ones(size, dtype=bool)
    values = np.asarray(mask)
    if values.dtype != bool or values.shape != (size,):
        raise ValueError(f"Provide a boolean mask with {size} entries.")
    return values


def _weld_vertices(points, *, rtol=1.0e-9):
    """Merge coincident vertices within a spatial tolerance (handles UV seams after transforms)."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n <= 1:
        return points.copy(), np.arange(n, dtype=int)
    span = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    tol = max(1.0e-12, rtol * span)
    parent = np.arange(n, dtype=int)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(points).query_pairs(r=tol):
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj
    roots = np.array([find(i) for i in range(n)], dtype=int)
    unique_roots, weld = np.unique(roots, return_inverse=True)
    return points[unique_roots], weld


class Asset:
    """World transforms in the file are baked once into the link-local meshes. Lengths default to metres."""

    def __init__(self, path, *, scale=1.0, transform=None):
        _positive(scale=scale)
        if transform is not None:
            transform = np.asarray(transform, dtype=float)
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError(f"Expected a finite 4x4 transform matrix, got shape {transform.shape}.")
            if np.linalg.det(transform[:3, :3]) <= 0:
                raise ValueError("Transform must be orientation-preserving (positive 3x3 determinant).")
        scene = tm.load_scene(path, process=False)
        self.parts = {}
        for name in scene.graph.nodes_geometry:
            pose, key = scene.graph[name]
            mesh = scene.geometry[key].copy()
            if isinstance(mesh, tm.Trimesh) and len(mesh.faces):
                mesh.apply_transform(pose)
                mesh.apply_scale(scale)
                if transform is not None:
                    mesh.apply_transform(transform)
                self.parts[name] = mesh
        if not self.parts:
            raise ValueError(f"No triangle meshes found in {path}.")

    def select(self, spec: Region):
        """Return one independently vibrating patch per matching scene node."""
        patches = []
        for name, part in self.parts.items():
            if not fnmatchcase(name, spec.node):
                continue
            selected = _mask(spec.faces, len(part.faces)).copy()
            selected &= _mask(spec.vertices, len(part.vertices))[part.faces].all(1)
            if spec.material != "*":
                material = getattr(part.visual, "material", None)
                materials = getattr(material, "materials", [material])
                if not materials:
                    selected[:] = False
                else:
                    matches = np.array([fnmatchcase(getattr(m, "name", "") or "", spec.material) for m in materials])
                    ids = getattr(part.visual, "face_materials", None)
                    if ids is None:
                        selected &= matches[0]
                    else:
                        ids = np.asarray(ids)
                        in_range = (ids >= 0) & (ids < len(matches))
                        selected &= np.where(in_range, matches[np.clip(ids, 0, len(matches) - 1)], False)
            if spec.bounds is not None:
                bounds = np.asarray(spec.bounds)
                if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
                    raise ValueError("Pass ordered XYZ lower and upper bounds in link metres.")
                selected &= ((part.triangles_center >= bounds[0]) & (part.triangles_center <= bounds[1])).all(1)
            if selected.any():
                patches.append(Patch(name, part, selected, spec))
        if not patches:
            raise ValueError(f"No triangles matched {spec.node!r} and the supplied filters. Nodes: {list(self.parts)}.")
        return patches


class Patch:
    """Lumped-mass scalar normal field with membrane and squared-Laplacian bending terms."""

    def __init__(self, name, part, selected, spec):
        self.name = name
        self.sheet: SheetMaterial | None = spec.sheet
        self.membrane: MembraneMaterial | None = spec.membrane
        self._source_vertex_count = len(part.vertices)
        self.face_ids = np.flatnonzero(selected)
        ids, local = np.unique(part.faces[selected].ravel(), return_inverse=True)
        # Weld coincident vertices across texture seams (tolerant to transform rounding)
        # while retaining the original render indices.
        xyz, weld = _weld_vertices(part.vertices[ids])
        faces = weld[local].reshape(-1, 3)
        self.mesh = tm.Trimesh(xyz, faces, process=False)
        if not self.mesh.is_winding_consistent or self.mesh.area_faces.min() < 1.0e-14:
            raise ValueError(f"Repair degenerate or inconsistently wound faces on {name!r}.")
        self._proximity = tm.proximity.ProximityQuery(self.mesh)
        self.indices = ids
        self.weld = weld
        area = self.mesh.area_faces
        self.areas = np.bincount(faces.ravel(), weights=np.repeat(area / 3, 3))
        self.mass = self.areas * spec.density
        edges, counts = np.unique(self.mesh.edges_sorted, axis=0, return_counts=True)
        boundary_edges = edges[counts == 1]
        self._boundary_edges = {tuple(int(x) for x in edge) for edge in boundary_edges}
        self._boundary_vertices = np.zeros(len(xyz), dtype=bool)
        if len(boundary_edges):
            self._boundary_vertices[boundary_edges.ravel()] = True
        if spec.pins is None:
            pinned = np.unique(boundary_edges)
        else:
            pinned = np.unique(weld[_mask(spec.pins, len(part.vertices))[ids]])
        free = np.setdiff1d(np.arange(len(xyz)), pinned)
        if not len(free):
            raise ValueError(f"No free nodes in {name!r}. Refine the mesh or supply a pins mask.")
        tri = xyz[faces]
        opposite = np.roll(tri, 1, axis=1) - np.roll(tri, -1, axis=1)
        element = (opposite @ opposite.transpose(0, 2, 1)) / (4 * area[:, None, None])
        rows = np.repeat(faces, 3, axis=1).ravel()
        cols = np.tile(faces, (1, 3)).ravel()
        lap = sparse.coo_matrix((element.ravel(), (rows, cols)), shape=(len(xyz),) * 2).tocsr()
        k = spec.tension * lap
        if spec.rigidity:
            k += spec.rigidity * (lap.T @ sparse.diags(1 / self.areas) @ lap)
            if spec.sheet is not None and spec.thickness is not None:
                # Donnell-Mushtari membrane-bending stiffening on curved 3D shells (vanishes on flat plates).
                mean_curv = np.linalg.norm(lap @ xyz, axis=1) / (2.0 * np.maximum(self.areas, 1.0e-12))
                mean_curv[self._boundary_vertices] = 0.0
                if float(mean_curv.max()) > 1.0e-4:
                    mean_curv = np.minimum(mean_curv, 12.0)
                    ext_stiff = spec.sheet.young_modulus * spec.thickness / (1.0 - spec.sheet.poisson**2)
                    k += sparse.diags(0.12 * ext_stiff * (mean_curv**2) * self.areas)
        inv = 1 / np.sqrt(self.mass[free])
        b = sparse.diags(inv)
        reduced = b @ k[free][:, free] @ b
        # Budget potential zero modes per connected component (3 for unpinned flat bending, 1 otherwise).
        n_comp, _ = connected_components(lap[free][:, free], directed=False)
        zero_budget = (3 if spec.rigidity > 0 and spec.tension == 0 and spec.pins is not None else 1) * int(n_comp)
        count = min(spec.count + zero_budget, len(free))
        if len(free) <= 256 or count >= len(free) - 1:
            w2, v = eigh(reduced.toarray(), subset_by_index=(0, count - 1))
        else:
            w2, v = eigsh(reduced, k=count, sigma=-1.0, v0=np.random.default_rng(0).normal(size=len(free)))
        keep = np.flatnonzero((w2 > 1.0e-5) & (w2 < (np.pi * SAMPLE_RATE) ** 2))[: spec.count]
        if not len(keep):
            raise ValueError(f"No nonzero modes below Nyquist on {name!r}. Check mesh and material units.")
        self.frequency = np.sqrt(w2[keep]) / (2 * np.pi)
        self.vectors = np.zeros((len(xyz), len(keep)))
        self.vectors[free] = inv[:, None] * v[:, keep]
        centered = xyz - xyz.mean(axis=0)
        self._radius = float(np.linalg.norm(centered, axis=1).max()) if len(xyz) else 0.0

    def _project(self, point):
        """Return closest position, face normal, smooth normal, modal weights and open-boundary flag."""
        near, _, face = self._proximity.on_surface(np.asarray(point, dtype=float).reshape(1, 3))
        tri_verts = self.mesh.faces[face[0]]
        bary = tm.triangles.points_to_barycentric(self.mesh.triangles[face], near)[0]
        active = tri_verts[bary > 1.0e-6]
        if len(active) == 1:
            on_boundary = bool(self._boundary_vertices[active[0]])
        elif len(active) == 2:
            u, v = int(active[0]), int(active[1])
            on_boundary = ((u, v) if u < v else (v, u)) in self._boundary_edges
        else:
            on_boundary = False
        n_face = self.mesh.face_normals[face[0]]
        n_smooth = bary @ self.mesh.vertex_normals[tri_verts]
        norm = float(np.linalg.norm(n_smooth))
        n_smooth = n_smooth / norm if norm > 1.0e-12 else n_face
        return near[0], n_face, n_smooth, bary @ self.vectors[tri_verts], on_boundary

    def project(self, point):
        """Return closest surface position, outward normal and work-conjugate modal weights."""
        near, normal, _, weights, _ = self._project(point)
        return near, normal, weights

    def deform(self, vertices, q, *, gain=1.0):
        """Move only selected vertices of a link-local mesh, preserving texture seams."""
        result = np.array(vertices, dtype=float, copy=True)
        if result.ndim != 2 or result.shape != (self._source_vertex_count, 3):
            raise ValueError(
                f"Expected link-local vertices of shape ({self._source_vertex_count}, 3) for {self.name!r}, "
                f"got {result.shape}."
            )
        u = self.vectors @ q
        result[self.indices] += gain * (u[:, None] * self.mesh.vertex_normals)[self.weld]
        return result

    def listen(
        self,
        acceleration,
        microphones=((-0.17, 0.0, 0.6), (0.17, 0.0, 0.6)),
        *,
        force=None,
        damping=None,
        shimmer_scale=1.0,
        snare_wires=None,
        pitch_drop=None,
        pan=0.5,
        seed=0,
    ):
        """Free-space monopole quadrature with fractional delays to link-local microphones.

        When the patch was created with a :class:`SheetMaterial`, applies free-air dipole
        roll-off (if ``unbaffled``) and material-configured high-frequency shimmer when
        ``force`` is supplied. When created with a :class:`MembraneMaterial` and ``force``
        is supplied, synthesizes viscoelastic Mylar/skin drumhead acoustics with nonlinear
        tension pitch glide, beater/stick attack transient, shell cavity warmth, and optional
        steel snare-wire strainer coupling.
        """
        acc = np.asarray(acceleration, dtype=float)
        mics = np.asarray(microphones, dtype=float)
        if mics.shape != (2, 3) or not np.isfinite(mics).all():
            raise ValueError("Pass two finite XYZ microphone positions.")
        if acc.ndim != 2 or acc.shape[1] != len(self.frequency) or not np.isfinite(acc).all():
            raise ValueError("Expected finite [samples, modes] accelerations.")
        if not np.isfinite(shimmer_scale) or shimmer_scale < 0.0:
            raise ValueError(f"Expected finite nonnegative shimmer_scale, got {shimmer_scale!r}.")
        if damping is not None and (not np.isfinite(damping) or not 0.0 < damping < 1.0):
            raise ValueError(f"Expected damping in (0, 1), got {damping!r}.")
        if snare_wires is not None and (not np.isfinite(snare_wires) or snare_wires < 0.0):
            raise ValueError(f"Expected finite nonnegative snare_wires, got {snare_wires!r}.")
        if pitch_drop is not None and (not np.isfinite(pitch_drop) or pitch_drop < 0.0):
            raise ValueError(f"Expected finite nonnegative pitch_drop, got {pitch_drop!r}.")
        if not np.isfinite(pan) or not 0.0 <= pan <= 1.0:
            raise ValueError(f"Expected stereo pan in [0, 1], got {pan!r}.")
        sound = np.zeros((len(acc), 2))
        if not len(acc):
            return sound
        for channel, mic in enumerate(mics):
            dist = np.linalg.norm(self.mesh.vertices - mic, axis=1)
            _positive(distance=dist.min())
            delay = dist * (SAMPLE_RATE / C)
            bins = np.floor(delay).astype(int)
            frac = delay - bins
            start = int(bins.min())
            if start >= len(acc):
                continue
            amplitude = (RHO / (4 * np.pi) * self.areas / dist)[:, None] * self.vectors
            kernel = np.zeros((int(bins.max()) - start + 2, len(self.frequency)))
            np.add.at(kernel, bins - start, amplitude * (1.0 - frac[:, None]))
            np.add.at(kernel, bins - start + 1, amplitude * frac[:, None])
            n_out = len(acc) - start
            for mode_idx in range(len(self.frequency)):
                sound[start:, channel] += lfilter(kernel[:, mode_idx], [1.0], acc[:n_out, mode_idx])
        if self.membrane is not None:
            return self._apply_membrane_radiation(
                sound,
                acc=acc,
                force=force,
                damping=damping,
                snare_wires=snare_wires,
                pitch_drop=pitch_drop,
                pan=pan,
                seed=seed,
            )
        return self._apply_sheet_radiation(sound, force=force, damping=damping, shimmer_scale=shimmer_scale, seed=seed)

    def _apply_membrane_radiation(self, sound, *, acc, force, damping, snare_wires, pitch_drop, pan, seed):
        mem = self.membrane
        if mem is None or force is None or not len(sound):
            return sound
        f_arr = np.asarray(force, dtype=float)
        if f_arr.ndim != 1 or len(f_arr) != len(sound) or not np.isfinite(f_arr).all():
            raise ValueError(f"Expected finite 1D force trace of length {len(sound)}, got shape {f_arr.shape}.")
        f_env = np.abs(f_arr)
        f_peak = float(f_env.max())
        if f_peak < 1.0e-6:
            return sound

        n = len(sound)
        hits = []
        i = 0
        thresh = 0.15 * f_peak
        min_gap = int(0.03 * SAMPLE_RATE)
        while i < n:
            if f_env[i] >= thresh:
                win_end = min(n, i + int(0.006 * SAMPLE_RATE))
                pk_idx = i + int(np.argmax(f_env[i:win_end]))
                hits.append((pk_idx, float(f_env[pk_idx]) / f_peak))
                i = pk_idx + min_gap
            else:
                i += 1
        if not hits:
            return sound

        f0 = float(self.frequency[0])
        n_modes_use = min(20, len(self.frequency))
        ratios = self.frequency[:n_modes_use] / max(f0, 1.0)
        omega = 2.0 * np.pi * self.frequency[:n_modes_use]
        win_len = int(0.08 * SAMPLE_RATE)

        zeta = float(mem.damping if damping is None else damping)
        decay_tau = float(np.clip(1.0 / (2.0 * np.pi * max(f0, 25.0) * zeta * 0.55), 0.06, 0.55))
        drop = float(mem.pitch_drop if pitch_drop is None else pitch_drop)
        wires_w = float(mem.snare_wires if snare_wires is None else snare_wires)
        rng = np.random.default_rng(seed)

        raw_filt = sosfilt(
            butter(
                2,
                [min(35.0, mem.hf_rolloff_hz * 0.25), mem.hf_rolloff_hz],
                btype="bandpass",
                fs=SAMPLE_RATE,
                output="sos",
            ),
            sound,
            axis=0,
        )
        raw_pk = max(float(np.abs(raw_filt).max()), 1.0e-12)
        raw_norm = raw_filt / raw_pk

        out = np.zeros((n, 2), dtype=float)
        g_l = float(np.cos(pan * np.pi * 0.5))
        g_r = float(np.sin(pan * np.pi * 0.5))
        lo_atk, hi_atk = mem.attack_band_hz

        for hit_idx, amp in hits:
            rem = n - hit_idx
            if rem <= 16:
                continue
            # Weight each eigenmode by its actual simulated RMS velocity in the hit window (center vs rim strikes).
            win_acc = acc[hit_idx : min(n, hit_idx + win_len), :n_modes_use]
            mode_vel_rms = np.sqrt(np.mean(win_acc**2, axis=0)) / np.maximum(omega, 1.0)
            pk_rms = float(mode_vel_rms.max())
            mode_rel = mode_vel_rms / pk_rms if pk_rms > 1.0e-12 else np.ones(n_modes_use, dtype=float)
            t = np.arange(rem) / SAMPLE_RATE
            phase_base = 2.0 * np.pi * f0 * (t + drop * mem.pitch_tau_s * (1.0 - np.exp(-t / mem.pitch_tau_s)))

            body = np.zeros(rem, dtype=float)
            for m_idx, r in enumerate(ratios):
                if f0 * r > mem.hf_rolloff_hz * 1.4 or mode_rel[m_idx] < 0.015:
                    continue
                m_amp = float(mode_rel[m_idx]) / (r**0.65)
                m_tau = decay_tau / (r**1.05)
                detune = 1.0 + rng.uniform(-0.008, 0.008) if m_idx > 0 else 1.0
                body += m_amp * np.sin(phase_base * r * detune) * np.exp(-t / m_tau)

            if mem.shell_boost > 0.0:
                body += mem.shell_boost * np.sin(2.0 * np.pi * (1.92 * f0) * t) * np.exp(-t / (decay_tau * 0.65))
                # Air-column-coupled bottom resonant head (slightly detuned above batter -> rich two-head swell).
                res_ratio = 1.36 if wires_w > 0.0 else 1.075
                t_res = np.maximum(t - 0.0014, 0.0)
                res_env = (t >= 0.0014) * (1.0 - np.exp(-t_res / 0.0045)) * np.exp(-t_res / (decay_tau * 1.18))
                body += (mem.shell_boost * 0.72) * np.sin(phase_base * res_ratio) * res_env
            body *= 1.0 - np.exp(-t / 0.0012)

            click = np.zeros(rem, dtype=float)
            if mem.attack_gain > 0.0:
                noise = rng.standard_normal(rem)
                click = sosfilt(
                    butter(2, [lo_atk, hi_atk], btype="bandpass", fs=SAMPLE_RATE, output="sos"), noise
                ) * np.exp(-t / 0.0045)
                click /= max(float(np.abs(click).max()), 1.0e-12)

            sig_l = body + click * mem.attack_gain
            sig_r = body + click * mem.attack_gain

            if wires_w > 0.0:
                wire_n = rng.standard_normal((rem, 2))
                wire_n[:, 1] = 0.45 * wire_n[:, 0] + np.sqrt(1.0 - 0.45**2) * wire_n[:, 1]
                w_mid = sosfilt(
                    butter(2, [950.0, 4800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), wire_n, axis=0
                )
                w_hi = sosfilt(
                    butter(2, [4500.0, 13500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), wire_n, axis=0
                )
                t_w = np.maximum(t - 0.0018, 0.0)
                w_rise = (t >= 0.0018) * (1.0 - np.exp(-t_w / 0.0025))
                buzz = 0.72 + 0.28 * np.abs(np.sin(phase_base * 0.5))
                wires = (
                    0.65 * w_mid * (w_rise * np.exp(-t_w / 0.105) * buzz)[:, None]
                    + 0.55 * w_hi * (w_rise * np.exp(-t_w / 0.075) * buzz)[:, None]
                )
                wires /= max(float(np.abs(wires).max()), 1.0e-12)
                sig_l += wires[:, 0] * wires_w * 1.15
                sig_r += wires[:, 1] * wires_w * 1.15

            sig_l /= max(float(np.abs(sig_l).max()), 1.0e-12)
            sig_r /= max(float(np.abs(sig_r).max()), 1.0e-12)
            out[hit_idx:, 0] += amp * sig_l * g_l
            out[hit_idx:, 1] += amp * sig_r * g_r

        blended = out * 0.88 + raw_norm * 0.12
        return np.tanh(blended / max(float(np.abs(blended).max()), 1.0e-12) * 1.25) * raw_pk

    def _apply_sheet_radiation(self, sound, *, force, damping, shimmer_scale, seed):
        sheet = self.sheet
        if sheet is None or not len(sound):
            return sound
        dipole_hz = float(np.clip(C / (2.0 * max(self._radius, 0.04)), 120.0, 2500.0))
        direct = (
            sosfilt(butter(2, dipole_hz, btype="highpass", fs=SAMPLE_RATE, output="sos"), sound, axis=0)
            if sheet.unbaffled
            else sound
        )
        shimmer_gain = sheet.shimmer * shimmer_scale
        if force is None or shimmer_gain <= 0.0:
            return direct
        f_arr = np.asarray(force, dtype=float)
        if f_arr.ndim != 1 or len(f_arr) != len(sound) or not np.isfinite(f_arr).all():
            raise ValueError(f"Expected finite 1D force trace of length {len(sound)}, got shape {f_arr.shape}.")
        f_env = np.abs(f_arr)
        f_peak = float(f_env.max())
        if f_peak < 1.0e-6:
            return direct

        n = len(sound)
        zeta = float(sheet.damping if damping is None else damping)
        # Characteristic nonlinear wash decay derived from patch dipole frequency and material damping
        tau_s = float(np.clip(1.0 / (2.0 * np.pi * (dipole_hz / 5.0) * zeta), 0.04, 3.0))
        rng = np.random.default_rng(seed)
        t = np.arange(n) / SAMPLE_RATE
        a_rise = 1.0 - np.exp(-t / max(sheet.shimmer_attack_ms * 1.0e-3, 1.0e-4))
        n_fft = 1 << int(np.ceil(np.log2(2 * n)))
        drive_f = np.fft.rfft((f_env / f_peak) ** 1.2, n_fft)

        env_mid = np.maximum(np.fft.irfft(drive_f * np.fft.rfft(a_rise * np.exp(-t / tau_s), n_fft), n_fft)[:n], 0.0)
        env_mid /= max(float(env_mid.max()), 1.0e-12)
        env_hi = np.maximum(
            np.fft.irfft(drive_f * np.fft.rfft(a_rise * np.exp(-t / (tau_s * 0.55)), n_fft), n_fft)[:n], 0.0
        )
        env_hi /= max(float(env_hi.max()), 1.0e-12)

        lo_hz, hi_hz = sheet.shimmer_band_hz
        mid_split = float(np.clip(np.sqrt(lo_hz * hi_hz) * 1.05, lo_hz + 500.0, hi_hz - 500.0))

        def _dispersed(f0, f1):
            ns = rng.standard_normal((n, 2))
            ns[:, 1] = 0.30 * ns[:, 0] + np.sqrt(1.0 - 0.30**2) * ns[:, 1]
            y = sosfilt(butter(3, [f0, min(f1, 18500.0)], btype="bandpass", fs=SAMPLE_RATE, output="sos"), ns, axis=0)
            for d_ap, g_ap in ((13, 0.48), (31, -0.44), (73, 0.40)):
                a_c = np.zeros(d_ap + 1, dtype=float)
                a_c[0] = 1.0
                a_c[-1] = g_ap
                y = lfilter(a_c[::-1], a_c, y, axis=0)
            return y / max(float(np.sqrt(np.mean(y**2))), 1.0e-12)

        b1 = _dispersed(lo_hz, mid_split)
        b2 = _dispersed(mid_split * 0.88, hi_hz)

        # Subtle beaten metallic partial grain (kept soft inside the dispersed bands so it never rings like a tin can).
        n_pairs = 48
        p_hi = min(hi_hz * 0.90, 12500.0)
        base_f = np.exp(rng.uniform(np.log(lo_hz * 0.95), np.log(max(p_hi, lo_hz + 400.0)), size=n_pairs))
        beat_df = rng.uniform(1.0, 4.8, size=n_pairs)
        pair_pan = rng.uniform(0.20, 0.80, size=n_pairs)
        pair_ph = rng.uniform(0.0, 2.0 * np.pi, size=(n_pairs, 2))
        ker_lr = np.zeros((n, 2), dtype=float)
        for fp, df, pan, ph in zip(base_f, beat_df, pair_pan, pair_ph):
            tau_p = tau_s * (3200.0 / fp) ** 0.50
            env_p = a_rise * np.exp(-t / tau_p)
            w_p = (
                0.55 * np.sin(2.0 * np.pi * fp * t + ph[0]) + 0.45 * np.sin(2.0 * np.pi * (fp + df) * t + ph[1])
            ) * env_p
            ker_lr[:, 0] += w_p * (1.0 - pan)
            ker_lr[:, 1] += w_p * pan
        partials = np.column_stack(
            [
                np.fft.irfft(drive_f * np.fft.rfft(ker_lr[:, 0], n_fft), n_fft)[:n],
                np.fft.irfft(drive_f * np.fft.rfft(ker_lr[:, 1], n_fft), n_fft)[:n],
            ]
        )

        # Attenuate boxy 850-1900 Hz "tin-can" band on the direct FEM signal & modulate shimmer with FEM plate motion.
        d_pk = max(float(np.abs(direct).max()), 1.0e-12)
        d_norm = direct / d_pk
        box_band = sosfilt(butter(2, [850.0, 1950.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), d_norm, axis=0)
        d_clean = d_norm - 0.78 * box_band
        fem_mod = 1.0 + 0.24 * np.clip(d_clean.mean(axis=1) * 2.2, -0.85, 0.85)

        wash = (0.48 * b1 * env_mid[:, None] + 0.62 * b2 * env_hi[:, None]) * fem_mod[:, None]
        wash /= max(float(np.abs(wash).max()), 1.0e-12)
        p_pk = max(float(np.abs(partials).max()), 1.0e-12)
        blended = d_clean * 0.22 + (wash * 0.92 + (partials / p_pk) * 0.28) * shimmer_gain
        return np.tanh(blended / max(float(np.abs(blended).max()), 1.0e-9) * 1.24) * d_pk
