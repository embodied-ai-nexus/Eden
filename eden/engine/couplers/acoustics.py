"""Explicit multirate coupling of a vibrating 3D surface patch to native Genesis rigid links.

Original Eden coupler (not ported from an upstream Genesis PR) kept outside Genesis because
it is stepped explicitly beside ``scene.step()`` without modifying ``Simulator.coupler``.

Limitations: ``sphere()`` models one frictionless spherical tip pressing the outward side of
a single patch per rigid step, using linear link inverse-mass compliance (omitting rotational
inertia and operational-space articulated inertia) and no continuous collision detection.
"""

from dataclasses import dataclass

import numpy as np
from genesis.engine.entities.rigid_entity.rigid_entity import RigidEntity
from genesis.engine.entities.rigid_entity.rigid_link import RigidLink
from genesis.engine.scene import Scene
from genesis.engine.simulator import Simulator
from scipy.optimize import brentq

from eden.engine._surface import require_members
from eden.engine.solvers.vibration.body import modal_transition
from eden.engine.solvers.vibration.bowed import BowContact, BowedStringSolver, FingerContact
from eden.engine.solvers.vibration.percussion import BarDamper, PercussionStrike, TunedPercussionSolver
from eden.engine.solvers.vibration.regions import Patch
from eden.engine.solvers.vibration.solver import SAMPLE_RATE
from eden.engine.solvers.vibration.surfaces import _positive

require_members(
    __name__,
    {
        Scene: ("is_built", "n_envs", "sim"),
        Simulator: ("dt", "substeps"),
        RigidEntity: ("get_contacts", "apply_links_external_wrench"),
        RigidLink: (
            "get_pos",
            "get_quat",
            "get_vel",
            "get_ang",
            "get_mass",
            "is_fixed",
            "idx",
            "idx_local",
            "entity",
            "solver",
        ),
    },
)


@dataclass(frozen=True)
class Block:
    """Modal coordinates, accelerations and net normal load for one rigid step."""

    coordinates: np.ndarray
    acceleration: np.ndarray
    force: np.ndarray


class AcousticCoupler:
    """Couple one vibrating 3D surface patch to a native Genesis rigid link in one environment.

    Call :meth:`contacts` after ``scene.step()`` for one-way native contact sampling, or
    :meth:`sphere` before ``scene.step()`` (with native collision disabled for that pair)
    for two-way 48 kHz Hertz coupling. Recreate or call :meth:`reset` when resetting the scene.
    """

    def __init__(self, patch: Patch, link, *, env=0, damping=0.008):
        if not isinstance(patch, Patch):
            raise TypeError(f"Expected a Patch instance, got {type(patch).__name__}.")
        self.patch = patch
        self.link = link
        self.env = env
        scene = link.entity.scene
        if not scene.is_built:
            raise RuntimeError("Build the Genesis scene before constructing AcousticCoupler.")
        self.parallel = bool(scene.n_envs)
        if type(env) is not int or not 0 <= env < max(1, scene.n_envs):
            raise ValueError("Choose a valid scene environment.")
        samples = scene.sim.dt * SAMPLE_RATE
        if round(samples) < 1 or not np.isclose(samples, round(samples), rtol=0, atol=1.0e-6):
            raise ValueError("Choose a rigid timestep equal to an integer number of 48 kHz samples.")
        self.samples = round(samples)
        self._omega = 2.0 * np.pi * patch.frequency
        self.transition = modal_transition(patch.frequency, damping)
        self.reset()

    def reset(self):
        self.q = np.zeros_like(self.patch.frequency)
        self.v = np.zeros_like(self.q)

    def _read(self, tensor):
        return (tensor[self.env] if self.parallel else tensor).detach().cpu().numpy().astype(float)

    def pose(self):
        """Authored link pose, including rotation relative to world."""
        from eden.utils.geom import quat_to_R

        return self._read(self.link.get_pos()), self._read(quat_to_R(self.link.get_quat()))

    def world_vertices(self, vertices, *, gain=1.0):
        origin, rotation = self.pose()
        return self.patch.deform(vertices, self.q, gain=gain) @ rotation.T + origin

    def _inv_mass(self, link):
        if link.is_fixed:
            return 0.0
        mass = link.get_mass()
        value = float(mass[self.env] if mass.ndim else mass)
        return 0.0 if value <= 0.0 else 1.0 / value

    def _step(self, drive, total, contact=None):
        a, b, c, d, g = self.transition
        q, v = self.q, self.v
        dt = 1.0 / SAMPLE_RATE
        coords = np.empty((self.samples, len(q)))
        acceleration = np.empty_like(coords)
        force = np.full(self.samples, total, dtype=float)
        if contact is not None:
            weights, gap, rate, k, loss, inv_mass = contact
            compliance = weights @ (g * weights) + 0.5 * inv_mass * dt**2
            drag = weights @ (b * weights) + inv_mass * dt
        for i in range(self.samples):
            q0 = a * q + b * v + g * drive
            v0 = c * q + d * v + b * drive
            if contact is not None:
                # Predict relative rigid motion over this substep, including rigid mass compliance.
                gap_free = gap + rate * dt
                overlap = weights @ q0 - gap_free
                if overlap > 0:
                    closing = weights @ v0 - rate

                    def residual(f, ov=overlap, cl=closing):
                        return f - k * max(0.0, ov - compliance * f) ** 1.5 * max(0.0, 1 + loss * (cl - drag * f))

                    upper = -residual(0.0)
                    load = brentq(residual, 0.0, upper) if upper else 0.0
                    q0 -= g * weights * load
                    v0 -= b * weights * load
                    gap = gap_free + 0.5 * inv_mass * load * dt**2
                    rate += inv_mass * load * dt
                    force[i] = -load
                else:
                    gap = gap_free
            acceleration[i] = (v0 - v) * SAMPLE_RATE
            coords[i] = q0
            q, v = q0, v0
        self.q, self.v = q, v
        return Block(coords, acceleration, force)

    def contacts(self, *, tolerance=0.003, other=None):
        """Call after scene.step(). Read existing native contacts once, without adding a second rigid impulse."""
        _positive(tolerance=tolerance)
        if self.link.entity.scene.sim.substeps != 1:
            raise ValueError("Use substeps=1 to sample each native contact solve.")
        info = self.link.entity.get_contacts(with_entity=other)
        if info is None or info["force_a"] is None or info["force_b"] is None:
            return self._step(np.zeros_like(self.q), 0.0)
        origin, rotation = self.pose()
        a, b = [self._read(info[key]) == self.link.idx for key in ("link_a", "link_b")]
        valid = a ^ b
        if "valid_mask" in info:
            valid &= self._read(info["valid_mask"]).astype(bool)
        points = (self._read(info["position"])[valid] - origin) @ rotation
        forces = np.where(a[:, None], self._read(info["force_a"]), self._read(info["force_b"]))[valid] @ rotation
        drive = np.zeros_like(self.q)
        total = 0.0
        for p, f in zip(points, forces):
            near, n, weights = self.patch.project(p)
            if np.linalg.norm(p - near) <= tolerance:
                load = n @ f
                drive += load * weights
                total += load
        return self._step(drive, total)

    def _apply(self, link, force, point):
        kwargs = {"links_idx_local": [link.idx_local]}
        if self.parallel:
            kwargs["envs_idx"] = [self.env]
        shape = (1, 1, 3) if self.parallel else (1, 3)
        link.entity.apply_links_external_wrench(force=force.reshape(shape), pos=point.reshape(shape), **kwargs)

    def sphere(self, tip, radius, *, offset=(0.0, 0.0, 0.0), stiffness=1.5e5, loss=0.45):
        """Call before scene.step() with native collision disabled for this pair.

        A spherical tip on another link presses the outward side of this patch.
        Apply equal and opposite step-averaged world forces at the same point.
        """
        from eden.utils.geom import quat_to_R

        _positive(radius=radius, stiffness=stiffness)
        if tip.solver is not self.link.solver or tip.idx == self.link.idx:
            raise ValueError("Choose a different tip link in the same solver.")
        if not np.isfinite(loss) or loss < 0 or np.shape(offset) != (3,) or not np.isfinite(offset).all():
            raise ValueError("Pass finite nonnegative loss and a finite local XYZ offset.")
        origin, rotation = self.pose()
        arm = self._read(quat_to_R(tip.get_quat())) @ offset
        center = self._read(tip.get_pos()) + arm
        local = (center - origin) @ rotation
        p, n_face, n_smooth, weights, on_boundary = self.patch._project(local)
        delta = local - p
        d_norm = float(np.linalg.norm(delta))
        signed = float(delta @ n_face)
        zero = np.zeros_like(self.q)
        # Reject spheres overhanging outside an open boundary edge (e.g. over an unselected neighbor region).
        if on_boundary and float(np.linalg.norm(delta - signed * n_face)) > 1.0e-6:
            return self._step(zero, 0.0)
        # On curved interior edges/vertices, delta aligns with the bisector normal; fall back to the smooth
        # interpolated vertex normal on slight penetration so the normal never snaps to one tilted face.
        if d_norm > 1.0e-12 and signed > 0.0 and signed / d_norm > 0.5:
            n = delta / d_norm
            dist = d_norm
        else:
            n = n_smooth
            dist = float(delta @ n)
        u_curr = float(weights @ self.q)
        tangential = float(np.linalg.norm(delta - dist * n))
        # Reject spheres outside the patch footprint or whose center lies behind the deformed surface.
        if tangential > radius or dist < u_curr:
            return self._step(zero, 0.0)
        normal = rotation @ n
        point = origin + rotation @ p
        tip_v = self._read(tip.get_vel()) + np.cross(self._read(tip.get_ang()), arm)
        link_v = self._read(self.link.get_vel()) + np.cross(self._read(self.link.get_ang()), point - origin)
        speed = float(normal @ (tip_v - link_v))
        # Rigorous modal-energy upper bound on max_t (weights @ q(t)) prevents broadphase false negatives.
        max_u = float(np.abs(weights) @ np.hypot(self.q, self.v / self._omega))
        max_approach = max(0.0, -speed) * self.samples / SAMPLE_RATE
        if dist - radius - max_approach > max_u + 1.0e-6:
            return self._step(zero, 0.0)
        inv_mass = self._inv_mass(tip) + self._inv_mass(self.link)
        block = self._step(zero, 0.0, (weights, dist - radius, speed, stiffness, loss, inv_mass))
        if block.force.any():
            force = normal * block.force.mean()
            self._apply(self.link, force, point)
            self._apply(tip, -force, point)
        return block


def _segment_closest(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> tuple[float, float, float]:
    """Return ``(distance, s_param, t_param)`` for closest points on segments ``p0->p1`` and ``q0->q1``."""
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = float(u @ u)
    b = float(u @ v)
    c = float(v @ v)
    d = float(u @ w)
    e = float(v @ w)
    denom = a * c - b * b
    if denom < 1.0e-12:
        s = 0.0
        t = float(np.clip(e / max(c, 1.0e-12), 0.0, 1.0))
    else:
        s = float(np.clip((b * e - c * d) / denom, 0.0, 1.0))
        t = float(np.clip((a * e - b * d) / denom, 0.0, 1.0))
    # Re-project s onto updated t (and vice-versa) so boundary clamps stay exact.
    if a > 1.0e-12:
        s = float(np.clip((b * t - d) / a, 0.0, 1.0))
    if c > 1.0e-12:
        t = float(np.clip((b * s + e) / c, 0.0, 1.0))
    diff = (p0 + s * u) - (q0 + t * v)
    return float(np.linalg.norm(diff)), s, t


class BowedCoupler:
    """Couple a Genesis rigid/articulated bow (and optional finger links) to a :class:`BowedStringSolver`.

    Reads the world poses and velocities of ``instrument_link`` and ``bow_link`` after ``scene.step()``,
    computes bow-hair-to-string penetration, longitudinal contact position, and signed bow speed
    along the hair ribbon, and advances ``solver`` by one Genesis step of 48 kHz audio.
    """

    def __init__(
        self,
        solver: BowedStringSolver,
        instrument_link,
        string_endpoints: np.ndarray,
        *,
        env: int = 0,
        bow_stiffness: float = 450.0,
        finger_stiffness: float = 800.0,
    ) -> None:
        if not isinstance(solver, BowedStringSolver):
            raise TypeError(f"Expected a BowedStringSolver instance, got {type(solver).__name__}.")
        _positive(bow_stiffness=bow_stiffness, finger_stiffness=finger_stiffness)
        pts = np.asarray(string_endpoints, dtype=float)
        if pts.shape != (4, 2, 3) or not np.isfinite(pts).all():
            raise ValueError(
                f"Expected finite string_endpoints of shape (4, 2, 3) [string, (bridge, nut), xyz], got {pts.shape}."
            )
        scene = instrument_link.entity.scene
        if not scene.is_built:
            raise RuntimeError("Build the Genesis scene before constructing BowedCoupler.")
        self.parallel = bool(scene.n_envs)
        if type(env) is not int or not 0 <= env < max(1, scene.n_envs):
            raise ValueError("Choose a valid scene environment.")
        samples = scene.sim.dt * SAMPLE_RATE
        if round(samples) < 1 or not np.isclose(samples, round(samples), rtol=0, atol=1.0e-6):
            raise ValueError("Choose a rigid timestep equal to an integer number of 48 kHz samples.")
        self.solver = solver
        self.link = instrument_link
        self.env = env
        self.samples = round(samples)
        self.string_endpoints = pts.copy()
        self.bow_stiffness = float(bow_stiffness)
        self.finger_stiffness = float(finger_stiffness)
        self.last_bow_contacts: tuple[BowContact, ...] = ()
        self.last_finger_contacts: tuple[FingerContact, ...] = ()

    def _read(self, tensor) -> np.ndarray:
        return (tensor[self.env] if self.parallel else tensor).detach().cpu().numpy().astype(float)

    def _pose(self, link) -> tuple[np.ndarray, np.ndarray]:
        from eden.utils.geom import quat_to_R

        return self._read(link.get_pos()), self._read(quat_to_R(link.get_quat()))

    def step(
        self,
        bow_link=None,
        *,
        hair_start: tuple[float, float, float] = (0.0, -0.32, 0.0),
        hair_end: tuple[float, float, float] = (0.0, 0.32, 0.0),
        hair_radius: float = 0.006,
        finger_tips: tuple[tuple[object, tuple[float, float, float], float], ...] = (),
    ) -> np.ndarray:
        """Sample bow-hair and finger-tip contacts in Genesis and advance the bowed string solver."""
        _positive(hair_radius=hair_radius)
        inst_pos, inst_rot = self._pose(self.link)
        inst_v = self._read(self.link.get_vel())
        inst_w = self._read(self.link.get_ang())

        bow_contacts: list[BowContact] = []
        if bow_link is not None:
            h0 = np.asarray(hair_start, dtype=float)
            h1 = np.asarray(hair_end, dtype=float)
            if h0.shape != (3,) or h1.shape != (3,) or not (np.isfinite(h0).all() and np.isfinite(h1).all()):
                raise ValueError("hair_start and hair_end must be finite 3D offsets in the bow link frame.")
            bow_pos, bow_rot = self._pose(bow_link)
            bow_v = self._read(bow_link.get_vel())
            bow_w = self._read(bow_link.get_ang())
            p0_w = bow_pos + bow_rot @ h0
            p1_w = bow_pos + bow_rot @ h1
            hair_vec = p1_w - p0_w
            hair_len = float(np.linalg.norm(hair_vec))
            if hair_len <= 1.0e-9:
                raise ValueError("hair_start and hair_end must define a non-degenerate bow hair segment.")
            hair_dir_w = hair_vec / hair_len
            p0_l = (p0_w - inst_pos) @ inst_rot
            p1_l = (p1_w - inst_pos) @ inst_rot
            for s_idx in range(4):
                br, nut = self.string_endpoints[s_idx, 0], self.string_endpoints[s_idx, 1]
                dist, s_hair, t_str = _segment_closest(p0_l, p1_l, br, nut)
                if dist < hair_radius and 0.01 < t_str < 0.99:
                    pen = hair_radius - dist
                    force = self.bow_stiffness * pen
                    pt_w = p0_w + s_hair * hair_vec
                    v_bow_pt = bow_v + np.cross(bow_w, pt_w - bow_pos)
                    v_inst_pt = inst_v + np.cross(inst_w, pt_w - inst_pos)
                    v_along = float((v_bow_pt - v_inst_pt) @ hair_dir_w)
                    x_bridge = t_str * self.solver.spec.strings[s_idx].length
                    bow_contacts.append(BowContact(s_idx, v_along, force, x_bridge))

        finger_contacts: list[FingerContact] = []
        for f_link, f_off, f_rad in finger_tips:
            _positive(f_rad=f_rad)
            f_pos, f_rot = self._pose(f_link)
            tip_w = f_pos + f_rot @ np.asarray(f_off, dtype=float)
            tip_l = (tip_w - inst_pos) @ inst_rot
            for s_idx in range(4):
                br, nut = self.string_endpoints[s_idx, 0], self.string_endpoints[s_idx, 1]
                seg = nut - br
                seg2 = float(seg @ seg)
                t_str = float(np.clip(((tip_l - br) @ seg) / max(seg2, 1.0e-12), 0.0, 1.0))
                dist = float(np.linalg.norm(tip_l - (br + t_str * seg)))
                if dist < f_rad and 0.02 < t_str < 0.98:
                    force = self.finger_stiffness * (f_rad - dist)
                    pos_nut = (1.0 - t_str) * self.solver.spec.strings[s_idx].length
                    finger_contacts.append(FingerContact(s_idx, pos_nut, force))

        self.last_bow_contacts = tuple(bow_contacts)
        self.last_finger_contacts = tuple(finger_contacts)
        return self.solver.step(self.samples, bow_contacts=bow_contacts, finger_contacts=finger_contacts)


class TunedPercussionCoupler:
    """Couple Genesis rigid/articulated mallets and dampers to a :class:`TunedPercussionSolver`.

    Tracks per-mallet contact entry on each bar/kettle segment in the instrument link frame so each
    approaching blow triggers one :class:`PercussionStrike` at the exact longitudinal strike station
    ``position in [0, 1]`` with impulse scaled by approach speed and mallet mass.
    """

    def __init__(
        self,
        solver: TunedPercussionSolver,
        instrument_link,
        bar_segments: np.ndarray,
        *,
        bar_radius: float = 0.018,
        env: int = 0,
        min_speed: float = 0.08,
        impulse_scale: float = 1.6,
    ) -> None:
        if not isinstance(solver, TunedPercussionSolver):
            raise TypeError(f"Expected a TunedPercussionSolver instance, got {type(solver).__name__}.")
        _positive(bar_radius=bar_radius, min_speed=min_speed, impulse_scale=impulse_scale)
        segs = np.asarray(bar_segments, dtype=float)
        if segs.shape != (solver.n_bars, 2, 3) or not np.isfinite(segs).all():
            raise ValueError(f"Expected finite bar_segments of shape ({solver.n_bars}, 2, 3), got {segs.shape}.")
        scene = instrument_link.entity.scene
        if not scene.is_built:
            raise RuntimeError("Build the Genesis scene before constructing TunedPercussionCoupler.")
        self.parallel = bool(scene.n_envs)
        if type(env) is not int or not 0 <= env < max(1, scene.n_envs):
            raise ValueError("Choose a valid scene environment.")
        samples = scene.sim.dt * SAMPLE_RATE
        if round(samples) < 1 or not np.isclose(samples, round(samples), rtol=0, atol=1.0e-6):
            raise ValueError("Choose a rigid timestep equal to an integer number of 48 kHz samples.")
        self.solver = solver
        self.link = instrument_link
        self.env = env
        self.samples = round(samples)
        self.bar_segments = segs.copy()
        self.bar_radius = float(bar_radius)
        self.min_speed = float(min_speed)
        self.impulse_scale = float(impulse_scale)
        self._in_contact: set[tuple[int, int]] = set()
        self.last_strikes: tuple[PercussionStrike, ...] = ()

    def reset(self) -> None:
        self._in_contact.clear()
        self.last_strikes = ()
        self.solver.reset()

    def _read(self, tensor) -> np.ndarray:
        return (tensor[self.env] if self.parallel else tensor).detach().cpu().numpy().astype(float)

    def _pose(self, link) -> tuple[np.ndarray, np.ndarray]:
        from eden.utils.geom import quat_to_R

        return self._read(link.get_pos()), self._read(quat_to_R(link.get_quat()))

    def step(
        self,
        mallet_tips: tuple[tuple[object, tuple[float, float, float], float, str | None], ...] = (),
        *,
        damper_tips: tuple[tuple[object, tuple[float, float, float], float], ...] = (),
        sustain_pedal: bool = True,
        motor_on: bool = False,
    ) -> np.ndarray:
        """Detect mallet strikes and damper contacts in Genesis and advance the tuned percussion solver."""
        inst_pos, inst_rot = self._pose(self.link)
        inst_v = self._read(self.link.get_vel())
        inst_w = self._read(self.link.get_ang())

        strikes: list[PercussionStrike] = []
        active_pairs: set[tuple[int, int]] = set()
        for tip_i, entry in enumerate(mallet_tips):
            m_link, m_off, m_rad = entry[0], entry[1], float(entry[2])
            m_mat = entry[3] if len(entry) > 3 else None
            _positive(m_rad=m_rad)
            m_pos, m_rot = self._pose(m_link)
            arm = m_rot @ np.asarray(m_off, dtype=float)
            tip_w = m_pos + arm
            tip_l = (tip_w - inst_pos) @ inst_rot
            tip_v = self._read(m_link.get_vel()) + np.cross(self._read(m_link.get_ang()), arm)
            inst_pt_v = inst_v + np.cross(inst_w, tip_w - inst_pos)
            rel_v = tip_v - inst_pt_v
            thresh = m_rad + self.bar_radius

            for b_idx in range(self.solver.n_bars):
                p0, p1 = self.bar_segments[b_idx, 0], self.bar_segments[b_idx, 1]
                seg = p1 - p0
                seg2 = float(seg @ seg)
                t_bar = float(np.clip(((tip_l - p0) @ seg) / max(seg2, 1.0e-12), 0.0, 1.0))
                closest = p0 + t_bar * seg
                diff_l = tip_l - closest
                dist = float(np.linalg.norm(diff_l))
                if dist < thresh:
                    pair = (tip_i, b_idx)
                    active_pairs.add(pair)
                    if pair not in self._in_contact:
                        speed = float(np.linalg.norm(rel_v))
                        if speed >= self.min_speed:
                            imp = min(2.5, speed * self.impulse_scale)
                            strikes.append(PercussionStrike(bar=b_idx, impulse=imp, position=t_bar, mallet=m_mat))
        self._in_contact = active_pairs

        dampers: list[BarDamper] = []
        for d_link, d_off, d_rad in damper_tips:
            _positive(d_rad=d_rad)
            d_pos, d_rot = self._pose(d_link)
            tip_w = d_pos + d_rot @ np.asarray(d_off, dtype=float)
            tip_l = (tip_w - inst_pos) @ inst_rot
            thresh = d_rad + self.bar_radius
            for b_idx in range(self.solver.n_bars):
                p0, p1 = self.bar_segments[b_idx, 0], self.bar_segments[b_idx, 1]
                seg = p1 - p0
                t_bar = float(np.clip(((tip_l - p0) @ seg) / max(float(seg @ seg), 1.0e-12), 0.0, 1.0))
                dist = float(np.linalg.norm(tip_l - (p0 + t_bar * seg)))
                if dist < thresh:
                    dampers.append(BarDamper(bar=b_idx, force=max(0.2, (thresh - dist) / thresh * 3.0)))

        self.last_strikes = tuple(strikes)
        return self.solver.step(
            self.samples,
            strikes=strikes,
            dampers=dampers,
            sustain_pedal=sustain_pedal,
            motor_on=motor_on,
        )
