"""Explicit multirate coupling of a vibrating 3D surface patch to native Genesis rigid links.

Original Eden coupler (not ported from an upstream Genesis PR) kept outside Genesis because
it is stepped explicitly beside ``scene.step()`` without modifying ``Simulator.coupler``.

Limitations: ``sphere()`` models one frictionless spherical tip pressing the outward side of
a single patch per rigid step, using linear link inverse-mass compliance (omitting rotational
inertia and operational-space articulated inertia) and no continuous collision detection.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from genesis.engine.entities.rigid_entity.rigid_entity import RigidEntity
from genesis.engine.entities.rigid_entity.rigid_link import RigidLink
from genesis.engine.scene import Scene
from genesis.engine.simulator import Simulator
from scipy.optimize import brentq

from eden.engine._surface import require_members
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import Interface
from eden.engine.solvers.aero.options import AeroOptions, AirSource
from eden.engine.solvers.vibration.body import modal_transition
from eden.engine.solvers.vibration.bowed import BowContact, BowedStringSolver, FingerContact
from eden.engine.solvers.vibration.percussion import BarDamper, PercussionStrike, TunedPercussionSolver
from eden.engine.solvers.vibration.regions import Patch
from eden.engine.solvers.vibration.solver import SAMPLE_RATE
from eden.engine.solvers.vibration.surfaces import _positive
from eden.engine.solvers.vibration.wind import AeroFlowState, WindInstrumentSolver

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


def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a right-handed orthonormal triad ``(a, t1, t2)`` aligned with ``axis``."""
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n < 1.0e-12:
        raise ValueError(f"Expected nonzero finite 3D direction vector, got {axis!r}.")
    a = a / n
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(ref, a)
    t1 = t1 / float(np.linalg.norm(t1))
    t2 = np.cross(a, t1)
    return a, t1, t2


class AeroWindCoupler:
    """Two-way coupler between Eden's 3D ``MACGrid`` aero solver and :class:`WindInstrumentSolver`.

    **Forward (Aero -> Acoustics)**: Samples the 3D fluid velocity (axial blowing jet +
    tangential crosswind) via :class:`~eden.engine.solvers.aero.coupling.Interface` and
    computes local 3D fluid vorticity ``|curl(u)|`` at the embouchure/mouthpiece cell,
    passing an :class:`AeroFlowState` into :meth:`WindInstrumentSolver.step`.

    **Backward (Acoustics -> Aero)**: Feeds the instrument's radiated bell exhaust airflow
    back into ``MACGrid`` as a physical jet actuator at the bell opening, creating a live
    3D exhaust plume and vortex wake downstream of the bell.
    """

    def __init__(
        self,
        solver: WindInstrumentSolver,
        *,
        mouthpiece_pos: tuple[float, float, float] | np.ndarray,
        mouthpiece_dir: tuple[float, float, float] | np.ndarray,
        bell_pos: tuple[float, float, float] | np.ndarray,
        bell_dir: tuple[float, float, float] | np.ndarray,
        grid: MACGrid | None = None,
        instrument_link: RigidLink | None = None,
        dt: float = 1.0 / 60.0,
        spacing: float = 0.045,
        margin: float = 0.24,
        bell_radius: float | None = None,
        speed_of_sound: float = 343.0,
        nozzle_gain: float = 1.0,
        env_idx: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        if not isinstance(solver, WindInstrumentSolver):
            raise TypeError(f"Expected WindInstrumentSolver, got {type(solver).__name__}.")
        _positive(dt=dt, spacing=spacing, margin=margin, speed_of_sound=speed_of_sound, nozzle_gain=nozzle_gain)
        self.solver = solver
        self.instrument_link = instrument_link
        self.dt = float(dt)
        self.samples = max(1, round(self.dt * SAMPLE_RATE))
        self.speed_of_sound = float(speed_of_sound)
        self.nozzle_gain = float(nozzle_gain)
        self.env_idx = int(env_idx)

        self._mp_pos_local = np.asarray(mouthpiece_pos, dtype=float).reshape(3)
        self._mp_dir_local, _, _ = _orthonormal_basis(np.asarray(mouthpiece_dir, dtype=float))
        self._bell_pos_local = np.asarray(bell_pos, dtype=float).reshape(3)
        self._bell_dir_local, _, _ = _orthonormal_basis(np.asarray(bell_dir, dtype=float))
        if not (np.isfinite(self._mp_pos_local).all() and np.isfinite(self._bell_pos_local).all()):
            raise ValueError("Mouthpiece and bell coordinates must be finite 3D vectors.")

        if grid is None:
            pts = np.vstack([self._mp_pos_local, self._bell_pos_local])
            lo = pts.min(axis=0) - margin
            hi = pts.max(axis=0) + margin
            res = tuple(max(8, math.ceil(float(span) / spacing)) for span in (hi - lo))
            opts = AeroOptions(
                resolution=res,  # type: ignore[arg-type]
                spacing=spacing,
                origin=(float(lo[0]), float(lo[1]), float(lo[2])),
                boundaries=("open", "open", "open", "open", "open", "open"),
                max_subcycles=32,
            )
            self.grid = MACGrid(opts, batch=1, device=device, dtype=torch.float32)
            self._owns_grid = True
        else:
            if not isinstance(grid, MACGrid):
                raise TypeError(f"Expected MACGrid or None, got {type(grid).__name__}.")
            self.grid = grid
            self._owns_grid = False

        dx = float(self.grid.dx)
        self.jet_radius = max(dx * 1.15, 0.04)
        self.bell_radius = max(dx * 1.15, 0.045 if bell_radius is None else float(bell_radius))
        self._mouth_jet_speed = 0.0
        self._crosswind_speed = 0.0
        self._crosswind_dir = np.array([0.0, 1.0, 0.0], dtype=float)
        self._last_bell_exhaust = 0.0
        self._last_sources_sig: tuple[float, float, float] | None = None
        self._iface_cache: dict[tuple[int, bytes], tuple[Interface, Interface, Interface]] = {}
        self.last_flow: AeroFlowState = AeroFlowState()

    def _world_ports(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.instrument_link is None:
            return self._mp_pos_local, self._mp_dir_local, self._bell_pos_local, self._bell_dir_local
        pos = np.asarray(self.instrument_link.get_pos(), dtype=float).reshape(-1, 3)[0]
        quat = np.asarray(self.instrument_link.get_quat(), dtype=float).reshape(-1, 4)[0]
        w, x, y, z = quat
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ],
            dtype=float,
        )
        return (
            pos + rot @ self._mp_pos_local,
            rot @ self._mp_dir_local,
            pos + rot @ self._bell_pos_local,
            rot @ self._bell_dir_local,
        )

    def _in_grid(self, pt: np.ndarray) -> bool:
        lo = np.asarray(self.grid.options.origin, dtype=float)
        hi = lo + np.asarray(self.grid.options.resolution, dtype=float) * self.grid.dx
        return bool(np.all((pt >= lo + 1.0e-4) & (pt < hi - 1.0e-4)))

    def set_mouth_jet(self, speed_mps: float) -> None:
        """Set player blowing jet velocity (m/s) injected upstream of the mouthpiece in ``MACGrid``."""
        if not math.isfinite(speed_mps) or speed_mps < 0.0:
            raise ValueError(f"Expected nonnegative finite speed_mps, got {speed_mps!r}.")
        self._mouth_jet_speed = float(speed_mps)

    def set_crosswind(
        self, speed_mps: float, direction: tuple[float, float, float] | np.ndarray = (0.0, 1.0, 0.0)
    ) -> None:
        """Set ambient crosswind fan speed (m/s) blowing across the embouchure inside ``MACGrid``."""
        if not math.isfinite(speed_mps) or speed_mps < 0.0:
            raise ValueError(f"Expected nonnegative finite speed_mps, got {speed_mps!r}.")
        d, _, _ = _orthonormal_basis(np.asarray(direction, dtype=float))
        self._crosswind_speed = float(speed_mps)
        self._crosswind_dir = d

    def _sync_sources(self, mp_pos: np.ndarray, mp_dir: np.ndarray, bell_pos: np.ndarray, bell_dir: np.ndarray) -> None:
        if not self._owns_grid:
            return
        sig = (
            round(self._mouth_jet_speed, 2),
            round(self._crosswind_speed, 2),
            round(self._last_bell_exhaust, 1),
        )
        if sig == self._last_sources_sig and self.instrument_link is None:
            return
        self._last_sources_sig = sig

        sources: list[AirSource] = []
        dx = float(self.grid.dx)
        if self._mouth_jet_speed > 0.08:
            # Place player lip nozzle slightly upwind of the embouchure probe point.
            # Scale macroscopic grid jet speed by 1 / nozzle_gain (continuity A_room / A_slit).
            macro_speed = max(0.05, self._mouth_jet_speed / self.nozzle_gain)
            nozzle = mp_pos - mp_dir * (0.9 * dx)
            if not self._in_grid(nozzle):
                nozzle = mp_pos
            if self._in_grid(nozzle):
                sources.append(
                    AirSource(
                        kind="jet",
                        center=(float(nozzle[0]), float(nozzle[1]), float(nozzle[2])),
                        direction=(float(mp_dir[0]), float(mp_dir[1]), float(mp_dir[2])),
                        radius=self.jet_radius,
                        speed=macro_speed,
                    )
                )
        if self._crosswind_speed > 0.08:
            fan_pos = mp_pos - self._crosswind_dir * (2.2 * dx)
            if not self._in_grid(fan_pos):
                fan_pos = mp_pos
            if self._in_grid(fan_pos):
                sources.append(
                    AirSource(
                        kind="fan",
                        center=(float(fan_pos[0]), float(fan_pos[1]), float(fan_pos[2])),
                        direction=(
                            float(self._crosswind_dir[0]),
                            float(self._crosswind_dir[1]),
                            float(self._crosswind_dir[2]),
                        ),
                        radius=max(self.jet_radius * 1.4, 2.0 * dx),
                        speed=max(0.05, self._crosswind_speed / self.nozzle_gain),
                    )
                )
        if self._last_bell_exhaust > 0.15 and self._in_grid(bell_pos):
            # Backward acoustic -> aero coupling: radiated bell airflow drives a real 3D exhaust plume!
            sources.append(
                AirSource(
                    kind="jet",
                    center=(float(bell_pos[0]), float(bell_pos[1]), float(bell_pos[2])),
                    direction=(float(bell_dir[0]), float(bell_dir[1]), float(bell_dir[2])),
                    radius=self.bell_radius,
                    speed=min(max(0.08, self._last_bell_exhaust / self.nozzle_gain), 12.0),
                )
            )
        self.grid.set_sources(sources)

    @torch.no_grad()
    def sample_flow_vectors(self, points_world: np.ndarray, *, cache: bool = False) -> np.ndarray:
        """Sample exact 3D air velocity vectors ``(N, 3)`` from ``MACGrid`` at world points."""
        pts_np = np.ascontiguousarray(points_world, dtype=np.float64).reshape(-1, 3)
        n = len(pts_np)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float32)
        u = self.grid.velocity[self.env_idx : self.env_idx + 1]
        ifaces: tuple[Interface, Interface, Interface] | None = None
        key: tuple[int, bytes] | None = None
        if cache:
            key = (n, pts_np.tobytes())
            ifaces = self._iface_cache.get(key)
        if ifaces is None:
            pts_t = torch.as_tensor(pts_np, device=u.device, dtype=u.dtype).unsqueeze(0)
            built = []
            for ax in range(3):
                nrm = torch.zeros_like(pts_t)
                nrm[..., ax] = 1.0
                built.append(Interface(self.grid, pts_t, nrm, check_bounds=False))
            ifaces = (built[0], built[1], built[2])
            if cache and key is not None:
                if len(self._iface_cache) > 8:
                    self._iface_cache.clear()
                self._iface_cache[key] = ifaces
        out = np.empty((n, 3), dtype=np.float32)
        for ax in range(3):
            out[:, ax] = ifaces[ax].sample(u)[0].detach().cpu().numpy()
        return out

    @torch.no_grad()
    def _sample_mouth_flow(self, mp_pos: np.ndarray, mp_dir: np.ndarray) -> AeroFlowState:
        a, t1, t2 = _orthonormal_basis(mp_dir)
        dx = float(self.grid.dx)
        probes = np.array(
            [
                mp_pos,
                mp_pos + np.array([dx, 0.0, 0.0]),
                mp_pos - np.array([dx, 0.0, 0.0]),
                mp_pos + np.array([0.0, dx, 0.0]),
                mp_pos - np.array([0.0, dx, 0.0]),
                mp_pos + np.array([0.0, 0.0, dx]),
                mp_pos - np.array([0.0, 0.0, dx]),
            ],
            dtype=float,
        )
        vels = self.sample_flow_vectors(probes, cache=self.instrument_link is None).astype(float)
        u0 = vels[0] * self.nozzle_gain
        u_axial = float(u0 @ a)
        u_cross = math.hypot(float(u0 @ t1), float(u0 @ t2))
        inv2dx = 0.5 * self.nozzle_gain / dx
        du_dx = (vels[1] - vels[2]) * inv2dx
        du_dy = (vels[3] - vels[4]) * inv2dx
        du_dz = (vels[5] - vels[6]) * inv2dx
        curl = np.array([du_dy[2] - du_dz[1], du_dz[0] - du_dx[2], du_dx[1] - du_dy[0]], dtype=float)
        vorticity = float(np.linalg.norm(curl))
        return AeroFlowState(
            jet_speed=max(0.0, u_axial),
            cross_speed=u_cross,
            vorticity=vorticity,
            air_density=float(self.grid.options.density),
            speed_of_sound=self.speed_of_sound,
        )

    def step(self, *, advance_grid: bool | None = None, samples: int | None = None) -> np.ndarray:
        """Advance coupled 3D ``MACGrid`` aero flow and 48 kHz wind/brass waveguide by one step."""
        mp_pos, mp_dir, bell_pos, bell_dir = self._world_ports()
        self._sync_sources(mp_pos, mp_dir, bell_pos, bell_dir)
        do_adv = self._owns_grid if advance_grid is None else bool(advance_grid)
        if do_adv:
            self.grid.commit(self.grid.advance(self.dt))
        flow = self._sample_mouth_flow(mp_pos, mp_dir)
        self.last_flow = flow
        n_samp = self.samples if samples is None else int(samples)
        audio = self.solver.step(n_samp, aero=flow)
        # Smooth bell exhaust velocity for backward coupling into MACGrid on next fluid step
        self._last_bell_exhaust = 0.65 * self._last_bell_exhaust + 0.35 * self.solver.bell_exhaust_speed
        return audio
