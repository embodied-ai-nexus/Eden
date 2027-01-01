"""Track demonstrated arm motion in the contact-free parts of object interactions."""

from __future__ import annotations

import numpy as np
import torch

from eden.extensions.retargeting.surface.constraints import _motion_safe
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.solver import _solve
from eden.extensions.retargeting.surface.temporal import TemporalFilter
from eden.utils.geom import quat_to_R


def _envelope(locked, valid, fps, dtype):
    """Fade on both sides of each contact without treating padding as a release."""
    t = torch.arange(valid.shape[1], device=valid.device)[None, :, None]
    hit = locked & valid[..., None]
    prev = torch.where(hit, t, -100000).cummax(1).values
    after = torch.where(hit, t, 100000).flip(1).cummin(1).values.flip(1)
    x = ((torch.minimum(t - prev, after - t).to(dtype) / fps - 0.17) / 0.58).clamp(0, 1)
    return x.square() * x * (10 - 15 * x + 6 * x.square()) * valid[..., None]


def _fraction(all_joints, joints, change, valid):
    """Intersect the per-arm RMS jerk constraint with global peak jerk and step bounds."""
    # At fraction a, the added squared jerk is a² ||d||² + 2a <j,d>.
    # Each arm can consume half the slack below the original peak.
    speed = all_joints.diff(dim=1) * valid[:, 1:, None]
    peak = speed.abs().amax((1, 2))
    velocity = joints.diff(dim=1)
    dv = change.diff(dim=1) * valid[:, 1:, None, None]
    cap = (peak[:, None, None, None] - velocity * dv.sign()) / dv.abs().clamp_min(1e-12)
    step = torch.where(dv != 0, cap, 1).amin((1, 3))
    jerk = speed.diff(n=2, dim=1).square().sum(-1) * valid[:, 3:]
    slack = 0.5 * (jerk.amax(1, keepdim=True) - jerk)
    j = velocity.diff(n=2, dim=1)
    d = dv.diff(n=2, dim=1) * valid[:, 3:, None, None]
    b = (j * d).sum(-1)
    c = d.square().sum(-1)
    total = -2 * b.sum(1) / c.sum(1).clamp_min(1e-14)
    bound = ((b.square() + c * slack[..., None]).sqrt() - b) / c.clamp_min(1e-14)
    instant = torch.where(c > 0, bound, 1.1).amin(1)
    fraction = torch.minimum(step, torch.minimum(total, instant))
    return (0.98 * fraction).clamp(0, 1)


def _near_support(center, radius, field):
    """Conservative sphere to local box test, including the grid margin."""
    from eden.extensions.retargeting.surface.field import field_bounds

    low, high = field_bounds(field, center)
    distance = torch.maximum(low - center, center - high).clamp_min(0)
    return distance.square().sum(-1) <= radius.square()


def _step(solver, q, valid, cols, links, target, wrist, pelvis, fields, guards, affected, held, floor, fps, matrix):
    rig = solver.rig
    B, T = valid.shape
    n = B * T

    def assess(p, R):
        rot = R[:, solver.links]
        center = p[:, solver.links] + mv(rot, solver.center)
        risk = torch.zeros(center.shape[:2], device=q.device, dtype=torch.bool)
        fast = q.is_cuda and q.dtype == torch.float32
        if fast:
            from eden.extensions.retargeting.surface._cuda import deepest, support
        if floor is not None:
            if fast:
                risk |= support(guards, rot[..., 2, :], center[..., 2], floor)[0] < 0.01
            else:
                risk |= center[..., 2] + (guards @ rot[..., 2, :, None]).amin((-2, -1)) < floor + 0.01
        for field, pose, fixed in fields:
            origin = pose[:, :3]
            basis = quat_to_R(pose[:, 3:])
            if fast:
                depth = deepest(guards, field, (center, rot, origin, basis), depth_only=True)[0]
            else:
                local = (center[:, :, None] + guards @ rot.mT - origin[:, None, None]) @ basis[:, None]
                depth = -field.query(local)[0].amin(-1)
            risk |= depth > (-0.012 if fixed else -0.045)
            if fixed:
                # A sampled field can miss a thin tabletop. Exclude the
                # padded local bounds of each obstacle, expanded by the
                # patch radius, on both the input and output trajectories.
                local_center = ((center - origin[:, None]) @ basis).view(B, T, -1, 3)
                radius = guards.norm(dim=-1).amax(-1)
                risk |= _near_support(local_center, radius, field).flatten(0, 1)
        gap = solver.self_collision.distances(center, rot, solver.center)[2]
        return (risk[..., None] & affected).any(1).view(B, T, 2), gap

    def advance(_):
        start = q.flatten(0, 1)
        p, R = rig.fk(start, fused=True)
        risk, gap = assess(p, R)
        blend = _envelope(risk | held, valid, fps, q.dtype)
        x = p[:, links]
        rot = R[:, links]
        # Preserve the robot's initial frame offsets. Compare changes of
        # orientation without imposing a human rest pose on the grasp.
        goal = target @ rot.view(B, T, 2, 3, 3, 3)[:, :1]
        error = goal.flatten(0, 1) @ rot.mT
        spin = (error - error.mT) * 0.5
        omega = torch.stack((spin[..., 2, 1], spin[..., 0, 2], spin[..., 1, 0]), -1)
        linear, angular = rig.jacobian(start, p, R, links.flatten(), x.flatten(1, 2))

        def arm_rows(a):
            a = a.view(n, 2, 3, 3, -1)
            return a.gather(-1, (cols - 1)[None, :, None, None, :].expand(n, 2, 3, 3, -1))

        J = torch.cat((arm_rows(angular).flatten(2, 3) * 0.46, arm_rows(linear)[:, :, 2]), 2)
        goal_pos = p[:, pelvis, None] + wrist.flatten(0, 1)
        # Keep part of the starting offset to avoid dragging a free wrist
        # toward a differently proportioned reference skeleton.
        position_error = (goal_pos - x[:, :, 2]).view(B, T, 2, 3)
        position_error = (position_error - 0.55 * position_error[:, :1]).flatten(0, 1)
        b = torch.cat((omega.flatten(2, 3) * 0.46, position_error), 2)
        H = J.mT @ J
        H.diagonal(dim1=-2, dim2=-1).add_(0.035)
        delta, info = _solve(H.flatten(0, 1), mv(J.mT, b).flatten(0, 1), True)
        joints = q[:, :, cols]
        step = delta.view_as(joints).clamp(-0.32, 0.32)
        proposed = (matrix @ (joints + step).flatten(2)).view_as(joints)
        lower, upper = rig.lower[cols - 7], rig.upper[cols - 7]
        proposed = proposed.clamp(lower, upper)
        # Remove high-frequency components introduced by contact transitions
        # and active limits. Only use samples in the same valid prefix.
        change = blend[..., None] * (proposed - joints)
        alt = joints + change
        for _ in range(3):
            curve = alt.diff(n=2, dim=1) * valid[:, 2:, None, None]
            gradient = torch.nn.functional.pad(curve, (0, 0, 0, 0, 2, 2)).diff(n=2, dim=1)
            alt = (alt - gradient * 0.06).clamp(lower, upper)
        change = torch.where(blend[..., None] > 0, alt - joints, 0)
        scale = _fraction(q[..., 7:], joints, change, valid)
        trial = q.clone()
        trial[:, :, cols] = (joints + change * scale[:, None, :, None]).clamp(lower, upper)
        tp, tr = rig.fk(trial.flatten(0, 1), fused=True)
        blocked, newgap = assess(tp, tr)
        safe = ~(blocked & (blend > 0) & (scale[:, None] > 0)).any((1, 2))
        safe &= ~(((newgap < gap.clamp_max(0) - 1e-6).any(-1).view(B, T)) & valid).any(1)
        safe &= ~((info.view(B, T, 2) != 0) & valid[..., None]).any((1, 2))
        safe &= _motion_safe(q[..., 7:], trial[..., 7:], valid, step_slack=0, check_peak=True, peak_rtol=1e-5)

        def cost(points, rotation):
            a = rotation[:, links].view(B, T, 2, 3, 3, 3)
            relative = a @ a[:, :1].mT
            angle = (((target * relative).sum((-2, -1)) - 1) * 0.5).clamp(-1, 1).acos()
            distance = (points[:, links[:, 2]] - goal_pos).norm(dim=-1)
            rotation_cost = (angle * valid[..., None, None]).sum((1, 2, 3))
            reach_cost = (distance.view(B, T, 2) * valid[..., None]).sum((1, 2))
            return rotation_cost, reach_cost

        before, pos = cost(p, R)
        after, newpos = cost(tp, tr)
        safe &= (after < before) & (newpos <= pos)
        q.copy_(torch.where(safe[:, None, None], trial, q))

    return advance


def follow(mapping, result, clips, tracks, wrists, fps, floor, cuda_graphs):
    """Refine only the arm joints after all grasp and object corrections."""
    if mapping.wrist_branches is None or any(t.field is None for t in tracks.values()):
        return result.qpos
    rig, solver = mapping.rig, mapping.solver
    valid = result.valid
    if valid.shape[1] < 4:
        return result.qpos
    cols, _ = mapping.wrist_branches
    joints = [s + "_" + j for s in ("left", "right") for j in ("shoulder", "elbow", "wrist")]
    style = {v: k for k, v in mapping.preset.style_links.items()}
    if not all(j in style for j in joints) or "pelvis" not in style:
        return result.qpos
    links = rig.index([rig.names.index(style[j]) for j in joints]).view(2, 3)
    target = np.empty((*valid.shape, 6, 3, 3), dtype=np.float32)
    for row, h in enumerate(clips):
        r = h.joint_rot[:, [h.joint_index(j) for j in joints]]
        target[row, : h.num_frames] = r @ r[:1].swapaxes(-1, -2)
        target[row, h.num_frames :] = target[row, h.num_frames - 1]
    affected = rig.moves[solver.links][:, cols - 7].amax(-1).bool()
    held = torch.zeros((*valid.shape, 2), dtype=torch.bool, device=valid.device)
    fields = []
    poses = {k: x.flatten(0, 1) for k, x in result.object_poses.items()}
    for k, t in tracks.items():
        fields.append((t.field, poses[k], t.fixed))
        if not t.fixed:
            a = t.anchors
            held |= ((a.weight[..., None] > 0) & affected[a.sample // solver.k]).any(2)
    held |= (result.failed | result.pair_overflow).any(1)[:, None, None]
    state = {
        "solver": solver,
        "q": result.qpos.clone(),
        "valid": valid,
        "cols": cols,
        "links": links,
        "target": rig.tensor(target).view(*valid.shape, 2, 3, 3, 3),
        "wrist": wrists.target,
        "pelvis": rig.names.index(style["pelvis"]),
        "fields": fields,
        "guards": torch.cat((solver.collision_offsets, mapping.check_offsets), 1),
        # Pass the mask in a replay slot. A tensor computed by the closure
        # factory before graph capture has no storage lifetime guarantee.
        "affected": affected,
        "held": held,
        "floor": floor,
        "fps": fps,
        "matrix": TemporalFilter(valid, rig.dtype, fps, 96, jerk=24).matrix,
    }
    if cuda_graphs and valid.is_cuda and rig.dtype == torch.float32:
        from eden.extensions.retargeting.surface.replay import run

        run(_step, state, [(0, 1)], outputs=("q",))
    else:
        _step(**state)(0)
    return state["q"]
