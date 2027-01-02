"""Calibrated upright-bottle lift for a right Wuji hand in Genesis PD replay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.extensions.retargeting.surface.balance import _spin
from eden.extensions.retargeting.surface.rig import SurfaceRig, mv
from eden.extensions.retargeting.surface.solver import BatchResult
from eden.utils.geom import quat_from_axis_angle, quat_to_R

_FPS = 30
_HAND = (
    "r_thumb_cmc_flex",
    "r_thumb_cmc_abd",
    "r_thumb_mcp",
    "r_thumb_ip",
    *(
        f"r_{digit}_{joint}"
        for digit in ("index_finger", "middle_finger", "ring_finger", "pinky")
        for joint in ("mcp_flex", "mcp_abd", "pip", "dip")
    ),
)
# Right Wuji 2.2 calibration. Fit the first four fingertip collision surfaces
# to a 30.2 mm radius cylinder along wrist +X. Each row is one finger, in
# _HAND order. _INWARD is minus d(surface gap)/dq at the contact (metres/rad).
_CONTACT = np.array(
    [
        [0.882178, -1.009478, 0.952485, 0.497300],
        [0.448439, 0.009579, 0.617698, 0.701536],
        [0.578386, -0.013770, 0.551845, 0.634401],
        [0.439369, -0.056774, 0.524621, 0.693905],
    ]
)
_INWARD = np.array(
    [
        [0.022126, 0.063470, 0.035959, 0.011903],
        [0.059141, -0.009578, 0.033843, 0.007234],
        [0.064088, -0.001902, 0.035092, 0.008001],
        [0.063113, 0.004947, 0.035777, 0.009482],
    ]
)


@dataclass(frozen=True)
class PickupFeedback:
    """PD lead, grip preload and a second wrist path for an outward seating error."""

    offset: np.ndarray
    position_gain: np.ndarray
    velocity_gain: np.ndarray
    tilt_delta: np.ndarray
    tilt_lead: np.ndarray

    def bind(self, kin, target, fps, dt):
        """Create a controller with independent state on each replay."""
        joints = target[:, kin.n_base_q :]
        if fps != _FPS or self.offset.shape != joints.shape:
            raise ValueError(f"Use the pickup's {_FPS} Hz reference and matching joint offsets.")
        offset, kp, kd, delta, lead = (
            target.new_tensor(a)
            for a in (self.offset, self.position_gain, self.velocity_gain, self.tilt_delta, self.tilt_lead)
        )
        rig = SurfaceRig(kin, device=target.device, dtype=target.dtype)
        wrist = rig.names.index("r_wrist")
        previous = joints[0]
        check = round(1.1 / dt)
        hold = joints

        def control(i, measured, velocity, position):
            nonlocal hold, previous, offset
            # Sample once just after lift-off. The two paths coincide at the
            # decision, so a noisy measurement cannot cause repeated switching.
            if i == check and position is not None:
                p, R = rig.fk(measured[None])
                gap = (position - p[0, wrist]) @ R[0, wrist, :, 1]
                # The calibrated centerline is 55 mm from the wrist. Beyond
                # 6 mm of outward drift the extra tilt seats the load again.
                if gap > 0.061:
                    hold = joints + delta
                    offset = offset + lead
            t = (i + 1) * dt * fps
            a = min(int(t), len(hold) - 2)
            desired = torch.lerp(hold[a], hold[a + 1], t - a)
            feedforward = torch.lerp(offset[a], offset[a + 1], t - a)
            dv = (desired - previous) / dt - velocity
            correction = kp * (previous - measured[kin.n_base_q :]) + kd * dv
            previous = desired
            return desired + feedforward + correction.clamp(-0.45, 0.45)

        return control


@dataclass(frozen=True)
class BottlePickup:
    """Reference robot states, desired free-prop positions and simulated PD feedback."""

    qpos: np.ndarray
    centers: np.ndarray
    feedback: PickupFeedback
    fps: int = _FPS
    initial_quat: np.ndarray | None = None


def _ramp(t, start, duration):
    u = np.clip((t - start) / duration, 0, 1)
    return (u * u * (3 - 2 * u))[:, None]


def _fingers(t):
    # Back off each contact by 9 mm along its normal with a minimum-norm step.
    opening = 0.009 * _INWARD / (_INWARD**2).sum(1, keepdims=True)
    digits = _CONTACT.ravel() - (1 - _ramp(t, 0.05, 0.28)) * opening.ravel()
    # Keep the little finger clear of the table until lift-off. Sweep around
    # the bottom edge before curling under it to carry the vertical load.
    pinky = np.tile([10.0, -7.0, 18.0, 12.0], (len(t), 1))
    for start, duration, angles in (
        (0.680, 0.105, [-2, 39, 12, 15]),
        (0.774, 0.090, [0, 40, 30, 36]),
        (0.860, 0.085, [14, 40, 56, 44]),
        (0.950, 0.130, [22, 36, 58, 50]),
    ):
        pinky += _ramp(t, start, duration) * (angles - pinky)
    # Jacobian transpose preload in Nm. Unload after the pinky takes over.
    torque = (_INWARD * np.array([5.0, 1.65, 1.50, 1.15])[:, None]).ravel()
    squeeze = _ramp(t, 0.25, 0.21) * (1 - 0.55 * _ramp(t, 0.85, 0.28))
    return np.column_stack((digits, np.deg2rad(pinky))), squeeze * torque


class _Arm:
    """Freeze everything outside the seven revolute joints at each clip's seed."""

    def __init__(self, rig, seeds, cols):
        p, R = rig.fk(seeds)
        links = rig.links[cols]
        wrist = rig.names.index("r_wrist")
        self.seed = seeds[:, None, 7 + cols]
        self.lower, self.upper = rig.lower[cols], rig.upper[cols]
        self.axis = mv(R[:, links], rig.axis[cols])[:, None]
        self.wrist = R[:, None, wrist]
        anchor = p[:, links] + mv(R[:, links], rig.anchor[cols])
        point = p[:, wrist] + R[:, wrist] @ rig.tensor([0.006, 0.055, -0.092])
        self.shoulder = anchor[:, :1]
        self.segments = torch.cat((anchor, point[:, None]), 1).diff(dim=1)[:, None]

    def state(self, q):
        # Product of joint rotations about the seed's world axes. A segment
        # moves with every joint up to and including its own proximal joint.
        angles = (q - self.seed).unsqueeze(-1)
        rotations = list(quat_to_R(quat_from_axis_angle(angles * self.axis)).unbind(2))
        for j in range(1, len(rotations)):
            rotations[j] = rotations[j - 1] @ rotations[j]
        frame = torch.stack(rotations, 2)
        segments = mv(frame, self.segments)
        # One displacement from each joint to the grasp point for the Jacobian.
        lever = segments.flip(2).cumsum(2).flip(2)
        return self.shoulder + lever[:, :, 0], rotations[-1] @ self.wrist, mv(frame, self.axis), lever

    def reach(self, q, goal, basis, iterations):
        for _ in range(iterations):
            p, R, axis, lever = self.state(q)
            error = torch.cat((goal - p, 0.11 * _spin(basis, R)), -1)
            rows = torch.cat((torch.linalg.cross(axis, lever), 0.11 * axis), -1)
            gram = rows.mT @ rows
            gram.diagonal(dim1=-2, dim2=-1).add_(3e-4)
            step = mv(rows, torch.linalg.solve(gram, error.unsqueeze(-1)).squeeze(-1))
            updated = (q + step.clamp(-0.15, 0.15)).clamp(self.lower, self.upper)
            # Stop each pose independently so a difficult neighbor cannot
            # change the accepted answer by extending the iteration count.
            done = (updated - q).abs().amax(-1, keepdim=True) < 1e-10
            q = torch.where(done, q, updated)
            if done.all():
                break
        p, R, _, _ = self.state(q)
        reached = ((p - goal).norm(dim=-1) < 0.002) & ((R - basis).norm(dim=(-2, -1)) < 0.03)
        if not reached.all():
            bad = (~reached.all(1)).nonzero().flatten().tolist()
            raise ValueError(
                f"Bottle pickup outside the right arm workspace for rows {bad}. Use closer pre-grasp poses."
            )
        return q


class BottlePickupPlanner:
    """Reuse a CPU rig snapshot across batches. Full physics replay is a separate step."""

    def __init__(self, kin: RigKinematics):
        names = kin.var_names[kin.n_base_v :]
        arm = [i for i, name in enumerate(names) if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))]
        if not kin.floating or len(arm) != 7 or "r_wrist" not in kin.link_names or not set(_HAND).issubset(names):
            raise ValueError("Expected a floating G1 or Oli with a seven-joint right arm and a right Wuji 2.2 hand.")
        self.rig = rig = SurfaceRig(kin, device="cpu", dtype=torch.float64)
        self.arm = rig.index(arm)
        self.hand = np.array([names.index(n) for n in _HAND])
        chain = rig.moves[rig.links[self.arm]][:, self.arm]
        if not torch.equal(chain, torch.ones_like(chain).tril()) or not rig.rev[self.arm].all():
            raise ValueError("Use seven right-arm revolute joints in shoulder-to-wrist order.")

        def gains(method):
            return torch.cat([getattr(ent, method)()[0] for ent in kin.entities]).cpu().numpy()

        self.kp, kd = gains("get_dofs_kp"), gains("get_dofs_kd")
        if not (self.kp > 0).all() or not (kd >= 0).all():
            raise ValueError("Use the Wuji composite preset with positive stiffness and nonnegative damping.")
        self.lead = kd / self.kp
        self.gain = np.array([3.0 if i in arm or n.startswith("waist") else 0.0 for i, n in enumerate(names)])
        self.damping = (np.sqrt(1 + self.gain) - 1) * self.lead
        # Increase damping on the lower-damped G1 to limit lift-off overshoot.
        for i in arm:
            if names[i].startswith(("right_shoulder", "right_elbow")) and self.lead[i] < 0.09:
                self.damping[i] *= 2.3

    @torch.no_grad()
    def from_surface(
        self,
        results: Sequence[BatchResult],
        *,
        seed_frame: int,
        object_name="waterbottle",
        origin_offset=(0.0, 0.0, -0.008),
        duration=10.0,
    ) -> list[BottlePickup | None]:
        """Plan from SurfacePipeline.retarget_many outputs, preserving order and original trajectories.

        Skip rows without the selected bottle. The seed is a pre-grasp body pose,
        the initial bottle pose comes from frame zero. Supply the world-space
        displacement from the tracked origin to the simulation body origin.
        The default is calibrated to the upright, centered GRAB mesh.
        """
        if type(seed_frame) is not int or seed_frame < 0:
            raise ValueError("Use a nonnegative integer seed_frame.")
        offset = np.asarray(origin_offset, dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Expected a finite xyz origin_offset in metres.")
        indices, rows = [], []
        for i, result in enumerate(results):
            if object_name not in result.object_poses:
                continue
            if result.qpos.shape[0] != 1 or seed_frame >= result.qpos.shape[1]:
                raise ValueError(f"Expected one Surface clip containing frame {seed_frame} at index {i}.")
            if result.qpos.shape[-1] != self.rig.nq or result.object_poses[object_name].shape != (
                *result.valid.shape,
                7,
            ):
                raise ValueError(f"Use the same robot and one xyz-wxyz bottle pose per frame at index {i}.")
            pose = result.object_poses[object_name][0, 0]
            ok = result.valid[0, 0] & result.valid[0, seed_frame] & ~result.failed[0, 0] & ~result.failed[0, seed_frame]
            rows.append(torch.cat((result.qpos[0, seed_frame], pose, ok.reshape(1))))
            indices.append(i)
        output: list[BottlePickup | None] = [None] * len(results)
        if rows:
            # Transfer only one seed and one object pose per selected clip.
            data = torch.stack(rows).detach().cpu().double().numpy()
            if not data[:, -1].all():
                raise ValueError("Use valid Surface frames with a successful solve for the pickup.")
            poses = data[:, -8:-1]
            plans = self.plan_many(data[:, :-8], poses[:, :3] + offset, duration=duration, initial_quats=poses[:, 3:])
            for index, plan in zip(indices, plans, strict=True):
                output[index] = plan
        return output

    def plan_many(self, seeds, centers, *, duration=10.0, initial_quats=None) -> list[BottlePickup]:
        """Plan one independent pickup per seed [B,Q] and resting bottle origin [B,3]."""
        rig, hand, cols = self.rig, self.hand, self.arm
        seeds, centers = np.asarray(seeds, dtype=float), np.asarray(centers, dtype=float)
        if seeds.ndim != 2 or seeds.shape[1] != rig.nq or not np.isfinite(seeds).all():
            raise ValueError(f"Expected finite seed configurations of width {rig.nq}.")
        if centers.shape != (len(seeds), 3) or not np.isfinite(centers).all():
            raise ValueError("Expected one finite xyz bottle center in metres per seed.")
        if initial_quats is not None:
            initial_quats = np.asarray(initial_quats, dtype=float)
            if initial_quats.shape != (len(seeds), 4) or not np.allclose(
                np.linalg.norm(initial_quats, axis=1), 1.0, atol=1e-4
            ):
                raise ValueError("Expected one unit bottle quaternion (wxyz) per seed.")
        if not np.isfinite(duration) or duration < 2.5:
            raise ValueError("Provide at least 2.5 seconds for the lift and hold.")
        if not np.allclose(np.linalg.norm(seeds[:, 3:7], axis=1), 1, atol=1e-4):
            raise ValueError("Expected unit root quaternions in the seeds.")
        if np.any(seeds[:, 7:] < rig.lower.numpy() - 1e-5) or np.any(seeds[:, 7:] > rig.upper.numpy() + 1e-5):
            raise ValueError("Use seeds within the robot joint limits.")
        if not len(seeds):
            return []
        arm = _Arm(rig, rig.tensor(seeds), cols)
        frames = round(duration * _FPS) + 1
        t = np.arange(round(2.2 * _FPS) + 1) / _FPS
        lift = _ramp(t, 0.58, 0.50)
        settle = _ramp(t, 1.32, 0.80)
        target = centers[:, None] + lift * [0.0, 0.060, 0.080] + settle * [0.0, 0.0, 0.020]
        basis = rig.tensor(quat_to_R(quat_from_axis_angle(np.array([0.0, 0.0, np.deg2rad(-10.0)])))[:, [2, 0, 1]])
        # Coalesce duplicate targets before IK. Holds and the beginning of
        # both tilt branches share exactly the same wrist poses.
        levels, inverse = np.unique(lift[:, 0], return_inverse=True)
        grasp = centers[:, None] + levels[:, None] * [0.0, 0.06, 0.1] - [0.0, 0.0, 0.007]
        start = arm.reach(arm.seed.expand(-1, len(levels), -1), rig.tensor(grasp), basis, 50)
        height = 0.014 * (1 - _ramp(t, 0.0, 0.21)) + 0.025 * settle
        tilt = -np.deg2rad([12.0, 16.0])[:, None] * _ramp(t, 1.12, 0.68).T
        keys = np.stack(np.broadcast_arrays(inverse, height[:, 0], tilt), axis=-1)
        unique, expand = np.unique(keys.reshape(-1, 3), axis=0, return_inverse=True)
        index = unique[:, 0].astype(int)
        positions = grasp[:, index].copy()
        positions[:, :, 2] += unique[:, 1]
        rotation = basis @ rig.tensor(quat_to_R(quat_from_axis_angle(unique[:, 2:] * [0.0, 0.0, 1.0])))
        solved = arm.reach(start[:, index], rig.tensor(positions), rotation, 25)
        nominal, tilted = solved[:, expand].reshape(len(seeds), 2, len(t), 7).numpy().transpose(1, 0, 2, 3)
        qpos = np.repeat(seeds[:, None], len(t), axis=1)
        qpos[:, :, 7 + cols.numpy()] = nominal
        digits, torque = _fingers(t)
        qpos[:, :, 7 + hand] = np.clip(digits, rig.lower.numpy()[hand], rig.upper.numpy()[hand])
        delta = np.zeros_like(qpos[:, :, 7:])
        delta[:, :, cols.numpy()] = tilted - nominal
        offset = np.gradient(qpos[:, :, 7:], axis=1) * _FPS * self.lead
        offset[:, :, hand[:16]] += torque / self.kp[hand[:16]]
        tilt_lead = np.gradient(delta, axis=1) * _FPS * self.lead

        def extend(a):
            return np.pad(a, ((0, frames - len(a)), (0, 0)), mode="edge")

        output = []
        for i in range(len(seeds)):
            feedback = PickupFeedback(
                extend(offset[i]), self.gain.copy(), self.damping.copy(), extend(delta[i]), extend(tilt_lead[i])
            )
            quat = None if initial_quats is None else initial_quats[i].copy()
            output.append(BottlePickup(extend(qpos[i]), extend(target[i]), feedback, initial_quat=quat))
        return output


def plan_bottle_pickup(kin: RigKinematics, seed, center, *, duration=10.0) -> BottlePickup:
    """Plan one isolated, simulated pickup with a G1/Oli + Wuji facing world −Y.

    Start with the right hand pre-positioned around an upright 60 x 136 mm
    GRAB bottle. Supply the standing pose for IK and the resting body origin
    in metres. Use BottlePickupPlanner to amortize calibration over batches.
    """
    return BottlePickupPlanner(kin).plan_many([seed], [center], duration=duration)[0]
