"""Genesis replay of reference joint commands, with an optional unactuated prop."""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.utils.geom import quat_slerp


def replay_tracking(
    env,
    kin: RigKinematics,
    qpos,
    fps,
    *,
    prescribe_root=True,
    prop=None,
    centers=None,
    initial_quat=None,
    feedback=None,
    observe=None,
):
    """Reset a dedicated single scene and drive its joints through Genesis PD controls.

    Floating roots can be guided at every step or left free after initialization.
    If provided, prop must be a free rigid entity with its origin at the tracked
    center. Only its initial position and optional wxyz orientation are imposed. Supply world centers in metres
    at the reference frame rate. No reference forces or prop velocities are used.
    An optional feedback.bind(kin, target, fps, dt) creates a fresh joint controller
    per rollout. It receives the step, measured configuration, actuated velocities
    and optional prop position. Its output is clipped to the robot's joint limits.
    Supply observe(step_index, measured_qpos) to record states after each step.
    """
    q = np.asarray(qpos, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != kin.n_q or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError(f"Expected at least two finite frames of width {kin.n_q}.")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive finite frame rate.")
    if kin.floating and not np.allclose(np.linalg.norm(q[:, 3:7], axis=-1), 1, atol=1e-4):
        raise ValueError("Expected unit root quaternions.")
    if (prop is None) != (centers is None):
        raise ValueError("Supply both prop and centers or neither.")
    if initial_quat is not None:
        initial_quat = np.asarray(initial_quat, dtype=np.float64)
        if prop is None or initial_quat.shape != (4,) or not np.isclose(np.linalg.norm(initial_quat), 1, atol=1e-4):
            raise ValueError("Use initial_quat with a prop and one unit wxyz quaternion.")
    if prop is not None:
        centers = np.asarray(centers, dtype=np.float64)
        if centers.shape != (len(q), 3) or not np.isfinite(centers).all() or prop.has_immobile_base:
            raise ValueError("Expected a free object and one finite xyz center per frame.")
    root = kin.entities[0]
    dt = float(env.scene.dt)
    steps = math.floor((len(q) - 1) / (fps * dt))
    if steps < 1 or root.get_qpos().shape[0] != 1:
        raise ValueError("Use one simulation environment and at least one physics step.")
    target = torch.as_tensor(q, device=kin.device, dtype=root.get_qpos().dtype)
    if feedback is not None:
        control = feedback.bind(kin, target, fps, dt)
        lower, upper = target.new_tensor(kin.joint_lower), target.new_tensor(kin.joint_upper)
        measured = target[0]
    env.reset()
    kin.set_configuration(q[0])
    if prop is not None:
        prop.set_pos(target.new_tensor(centers[:1]))
        if initial_quat is not None:
            prop.set_quat(target.new_tensor(initial_quat[None]), relative=False)
    guided = kin.floating and prescribe_root
    if guided:
        velocity = target.new_tensor(np.stack([kin.difference(b, a)[:6] * fps for a, b in itertools.pairwise(q)]))
        ids = torch.arange(7, dtype=torch.int32, device=kin.device)
    widths = [len(part) for part in kin.entity_qpos(q[0])]
    errors = []
    root_errors = []
    object_errors = []
    heights = []
    contacts = {name: [] for name in kin.entity_names}
    for i in range(steps):
        t = (i + 1) * dt * fps
        a = min(int(t), len(q) - 2)
        u = t - a
        x = torch.lerp(target[a], target[a + 1], u)
        if guided:
            # Set the base at the start of the step, then advance under its reference velocity.
            start = i * dt * fps
            j = min(int(start), len(q) - 2)
            alpha = start - j
            base = torch.lerp(target[j, :7], target[j + 1, :7], alpha)
            base[3:] = quat_slerp(target[j, 3:7], target[j + 1, 3:7], target.new_tensor([alpha]))
            base[3:] /= base[3:].norm()
            root.set_qpos(base[None], qs_idx_local=ids, zero_velocity=False)
            root.set_dofs_vel(velocity[j : j + 1], dofs_idx_local=range(6))
        command = x
        if feedback is not None:
            measured_vel = torch.cat([ent.get_dofs_vel().flatten() for ent in kin.entities])
            position = prop.get_pos().flatten() if prop is not None else None
            joints = control(i, measured, measured_vel, position)
            if joints.shape != lower.shape:
                raise ValueError(
                    f"Expected feedback for {len(lower)} actuated joints, received shape {tuple(joints.shape)}."
                )
            command = x.clone()
            command[kin.n_base_q :] = joints.clamp(lower, upper)
        for ent, cmd in zip(kin.entities, torch.split(command, widths), strict=True):
            ent.control_dofs_pos(cmd[None, kin.n_base_q if ent is root else 0 :])
        env.scene.step(update_visualizer=False)
        measured = torch.cat([e.get_qpos().flatten() for e in kin.entities])
        if observe is not None:
            observe(i, measured.clone())
        errors.append(measured[kin.n_base_q :] - x[kin.n_base_q :])
        if kin.floating:
            root_errors.append((measured[:3] - x[:3]).norm())
        if prop is not None:
            goal = target.new_tensor((1 - u) * centers[a] + u * centers[a + 1])
            pos = prop.get_pos().flatten()
            heights.append(pos[2].clone())
            for name, ent in zip(kin.entity_names, kin.entities, strict=True):
                hits = prop.get_contacts(with_entity=ent, is_padded=True)
                contacts[name].append(hits["valid_mask"].any())
            object_errors.append((pos - goal).norm())
    error = torch.stack(errors).rad2deg()
    stats = {
        "steps": steps,
        "dt": dt,
        "joint_rmse_deg": float(error.square().mean().sqrt()),
        "peak_deg": float(error.abs().max()),
    }
    start = 0
    for name, part in zip(kin.entity_names, kin.entity_qpos(q[0]), strict=True):
        stop = start + len(part) - (kin.n_base_q if not start else 0)
        stats[f"{name}_rmse_deg"] = float(error[:, start:stop].square().mean().sqrt())
        start = stop
    if root_errors:
        stats["root_max_m"] = float(torch.stack(root_errors).max())
    if object_errors:
        for name, events in contacts.items():
            stats[f"{name}_prop_contact_fraction"] = float(torch.stack(events).float().mean())
        dist = torch.stack(object_errors)
        stats["peak_lift_m"] = max(0.0, float(torch.stack(heights).max()) - float(centers[0, 2]))
        stats["target_lift_m"] = float(centers[:, 2].max() - centers[0, 2])
        stats.update(
            prop_rmse_m=float(dist.square().mean().sqrt()),
            prop_max_m=float(dist.max()),
            prop_within_5cm=float((dist <= 0.05).float().mean()),
        )
    if not all(math.isfinite(v) for v in stats.values()):
        raise RuntimeError("Non-finite simulation state during PD replay.")
    return stats
