"""Calibrated upright-bottle lift for a right Wuji hand in Genesis PD replay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.extensions.retargeting.surface.balance import _spin
from eden.extensions.retargeting.surface.rig import SurfaceRig, mv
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


def _reach(rig, q, arm, position, rotation, iterations):
    wrist = rig.index([rig.names.index("r_wrist")])
    local = rig.tensor([0.006, 0.055, -0.092])
    target, basis = rig.tensor(position), rig.tensor(rotation)
    for _ in range(iterations):
        p, R = rig.fk(q)
        point = p[:, wrist] + R[:, wrist] @ local
        linear, angular = rig.jacobian(q, p, R, wrist, point)
        error = torch.cat((target - point[:, 0], 0.11 * _spin(basis, R[:, wrist[0]])), 1)
        rows = torch.cat((linear[:, 0], 0.11 * angular[:, 0]), 1)[..., 6 + arm]
        gram = rows @ rows.mT
        gram.diagonal(dim1=-2, dim2=-1).add_(3e-4)
        step = mv(rows.mT, torch.linalg.solve(gram, error.unsqueeze(-1)).squeeze(-1))
        q[:, 7 + arm] = (q[:, 7 + arm] + step.clamp(-0.15, 0.15)).clamp(rig.lower[arm], rig.upper[arm])
    p, R = rig.fk(q)
    distance = (p[:, wrist[0]] + R[:, wrist[0]] @ local - target).norm(dim=1)
    if not (distance < 0.002).all() or not ((R[:, wrist[0]] - basis).norm(dim=(1, 2)) < 0.03).all():
        raise ValueError("Bottle pickup is outside the right arm workspace. Use a closer, pre-grasp body pose.")


def plan_bottle_pickup(kin: RigKinematics, seed, center, *, duration=10.0) -> BottlePickup:
    """Plan a simulated pickup from an open, pre-positioned right hand.

    Supply a G1/Oli + Wuji standing configuration facing world -Y, and the
    resting free body's xyz origin in metres. Calibrated for the 60 x 136 mm
    GRAB bottle. The input pose seeds arm IK and fixes the remaining body
    targets. This isolated lift and hold does not replay the rest of a clip.
    """
    seed, center = np.asarray(seed, dtype=float), np.asarray(center, dtype=float)
    if seed.shape != (kin.n_q,) or not np.isfinite(seed).all():
        raise ValueError(f"Expected a finite seed configuration of width {kin.n_q}.")
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Expected a finite xyz bottle center in metres.")
    if not np.isfinite(duration) or duration < 2.5:
        raise ValueError("Provide at least 2.5 seconds for the lift and hold.")
    names = kin.var_names[kin.n_base_v :]
    arm = [i for i, name in enumerate(names) if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))]
    if not kin.floating or len(arm) != 7 or "r_wrist" not in kin.link_names or not set(_HAND).issubset(names):
        raise ValueError("Expected a floating G1 or Oli with a seven-joint right arm and a right Wuji 2.2 hand.")
    if not np.isclose(np.linalg.norm(seed[3:7]), 1, atol=1e-4):
        raise ValueError("Expected a unit root quaternion in the seed.")
    if np.any(seed[7:] < kin.joint_lower - 1e-5) or np.any(seed[7:] > kin.joint_upper + 1e-5):
        raise ValueError("Use a seed within the robot joint limits.")
    hand = np.array([names.index(n) for n in _HAND])
    rig = SurfaceRig(kin, device="cpu", dtype=torch.float64)
    # Only solve the moving part. Reuse the identical last pose through the hold.
    frames = round(duration * _FPS) + 1
    t = np.arange(round(2.2 * _FPS) + 1) / _FPS
    lift = _ramp(t, 0.58, 0.50)
    settle = _ramp(t, 1.32, 0.80)
    centers = center + lift * [0.0, 0.060, 0.080] + settle * [0.0, 0.0, 0.020]
    grasp = center + lift * [0.0, 0.060, 0.100] - [0.0, 0.0, 0.007]
    # Upright solution first, then lower the open hand and tip the load into
    # the palm. Compensate for settling on the little finger during the lift.
    basis = quat_to_R(quat_from_axis_angle(np.array([0.0, 0.0, np.deg2rad(-10.0)])))[:, [2, 0, 1]]
    q = rig.tensor(seed).repeat(len(t), 1)
    cols = rig.index(arm)
    _reach(rig, q, cols, grasp, basis, 50)
    tilt = -_ramp(t, 1.12, 0.68) * [0.0, 0.0, 1.0]
    grasp[:, 2:] += 0.014 * (1 - _ramp(t, 0.0, 0.21)) + 0.025 * settle

    def tilted(degrees):
        path = q.clone()
        rotation = basis @ quat_to_R(quat_from_axis_angle(np.deg2rad(degrees) * tilt))
        _reach(rig, path, cols, grasp, rotation, 25)
        return path.numpy()

    qpos = tilted(12.0)
    delta = tilted(16.0)[:, 7:] - qpos[:, 7:]
    qpos[:, 7 + hand], torque = _fingers(t)
    qpos[:, 7 + hand] = np.clip(qpos[:, 7 + hand], kin.joint_lower[hand], kin.joint_upper[hand])

    def gains(method):
        return torch.cat([getattr(ent, method)()[0] for ent in kin.entities]).cpu().numpy()

    kp, kd = gains("get_dofs_kp"), gains("get_dofs_kd")
    if not (kp > 0).all() or not (kd >= 0).all():
        raise ValueError("Use the Wuji composite preset with positive stiffness and nonnegative damping.")
    # PD velocity lead and bounded arm feedback. Increase shoulder and elbow
    # damping on the lower-damped G1 to reduce overshoot at lift-off.
    lead = kd / kp
    offset = np.gradient(qpos[:, 7:], axis=0) * _FPS * lead
    offset[:, hand[:16]] += torque / kp[hand[:16]]
    gain = np.array([3.0 if i in arm or n.startswith("waist") else 0.0 for i, n in enumerate(names)])
    damping = (np.sqrt(1 + gain) - 1) * lead
    for i in arm:
        if names[i].startswith(("right_shoulder", "right_elbow")) and lead[i] < 0.09:
            damping[i] *= 2.3

    def extend(a):
        return np.pad(a, ((0, frames - len(a)), (0, 0)), mode="edge")

    tilt_lead = np.gradient(delta, axis=0) * _FPS * lead
    control = PickupFeedback(extend(offset), gain, damping, extend(delta), extend(tilt_lead))
    return BottlePickup(extend(qpos), extend(centers), control)
