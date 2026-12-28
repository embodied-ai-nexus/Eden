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
