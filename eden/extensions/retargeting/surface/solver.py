"""Batched surface tracking with exact reduction of the dense least-squares terms."""

from __future__ import annotations

import copy
import itertools
import math
import threading
from dataclasses import dataclass

import torch
from torch import Tensor

from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.extensions.retargeting.common.tracks import RetargetResult
from eden.extensions.retargeting.surface.field import ObjectField
from eden.extensions.retargeting.surface.rig import SurfaceRig, mv
from eden.extensions.retargeting.surface.temporal import TemporalFilter, contact_centers
from eden.utils.geom import quat_box_minus, quat_from_axis_angle, quat_mul, quat_to_R, skew


@dataclass
class Targets:
    """Corresponding world samples and normals, both [B,T,L,K,3]."""

    points: Tensor
    normals: Tensor


@dataclass
class Anchors:
    """Persistent material correspondences. Use zero weight outside each contact interval.

    sample indexes the flattened L*K array. Target coordinates are in the world for
    landmarks/stance, or in the object's local frame for a grasp.
    """

    sample: Tensor  # [M]
    target: Tensor  # [B,T,M,3]
    weight: Tensor  # [B,T,M]
    relative_to: Tensor | None = None  # [M] second material sample for a relative displacement
    offsets: Tensor | None = None  # [B,T,M,3] weighted witness relative to the link patch center
    relative_offsets: Tensor | None = None  # optional second witness for per-clip opposition


@dataclass
class ObjectTrack:
    """Fixed obstacle, jointly fitted prop or prescribed grasp trajectory.

    A prescribed prop retains material, grip and clearance constraints
    while the robot alone supplies the optimization variables.
    """

    poses: Tensor  # [B,T,7] xyz + wxyz
    anchors: Anchors
    fixed: bool = True
    prior: float = 1.0
    half_extents: Tensor | None = None  # centered oriented box, [3], optional collision term
    field: ObjectField | None = None
    tabletop: tuple[Tensor, Tensor, Tensor] | None = None
    hand_frame: tuple[Tensor, Tensor] | None = None
    prescribed: bool = False  # Keep moving grasp targets but eliminate the prop DOFs.


@dataclass
class BatchResult:
    qpos: Tensor
    object_poses: dict[str, Tensor]
    valid: Tensor
    position_rmse_m: Tensor
    normal_error_deg: Tensor
    failed: Tensor  # numerical failure, not a collision or tracking certificate
    pair_overflow: Tensor
    checked_depth_m: Tensor | None = None
    repaired: Tensor | None = None

    def to_result(self, kin: RigKinematics, fps: float, *, row: int = 0) -> RetargetResult:
        """Export one valid clip using its original rig and frame rate, omitting batch padding."""
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Expected a positive finite frame rate.")
        if not 0 <= row < len(self.valid):
            raise IndexError("Clip row is outside the result batch.")
        if kin.n_q != self.qpos.shape[-1]:
            raise ValueError("Expected the rig used for the surface fit.")
        n = int(self.valid[row].sum())
        if not n or not self.valid[row, :n].all():
            raise ValueError("Expected a nonempty prefix of valid frames.")
        failed = int(self.failed[row, :n].sum())
        if failed:
            raise RuntimeError(f"Surface solve failed on {failed} frames.")

        def frames(x):
            return x[row, :n].detach().cpu().numpy()

        q = frames(self.qpos)
        result = RetargetResult(
            qpos=q,
            entity_qpos=dict(zip(kin.entity_names, kin.entity_qpos(q), strict=True)),
            object_poses={k: frames(v) for k, v in self.object_poses.items()},
            fps=fps,
            info={
                "position_rmse_m": frames(self.position_rmse_m),
                "normal_error_deg": frames(self.normal_error_deg),
                "pair_overflow": frames(self.pair_overflow),
            },
        )
        if self.checked_depth_m is not None:
            result.info["checked_depth_m"] = frames(self.checked_depth_m)
        if self.repaired is not None:
            result.stats["repaired"] = float(self.repaired[row])
        return result


def _pose_step(pose, delta):
    r = quat_mul(quat_from_axis_angle(delta[..., 3:6]), pose[..., 3:7])
    return torch.cat((pose[..., :3] + delta[..., :3], r), -1)


def _align(pose):
    """Remove adjacent quaternion sign flips along time, independently per clip."""
    q = pose[..., 3:7]
    flip = (q[:, 1:] * q[:, :-1]).sum(-1, keepdim=True) < 0
    sign = torch.where(flip, -1.0, 1.0).to(q).cumprod(1)
    quat = torch.cat((q[:, :1], q[:, 1:] * sign), 1)
    return torch.cat((pose[..., :3], quat, pose[..., 7:]), -1)


class _InputChecks:
    """Keep shape errors immediate and read CUDA value checks back together before solving."""

    def __init__(self, rig):
        self.rig = rig
        self.pending = []

    def require(self, ok, message):
        if ok.is_cuda:
            self.pending.append((ok, message))
        elif not ok:
            raise ValueError(message)

    def tensor(self, x, shape, name):
        message = f"{name} must be finite {self.rig.dtype} {tuple(shape)} on {self.rig.device}."
        if x.device != self.rig.device or x.dtype != self.rig.dtype or x.shape != shape:
            raise ValueError(message)
        self.require(torch.isfinite(x).all(), message)

    def pose(self, pose):
        self.require(_unit_pose(pose), "Expected unit pose quaternions in wxyz order.")

    def finish(self):
        if self.pending:
            flags, messages = zip(*self.pending, strict=True)
            for ok, message in zip(torch.stack(flags).tolist(), messages, strict=True):
                if not ok:
                    raise ValueError(message)


def _unit_pose(pose):
    return torch.isclose(pose[..., 3:7].norm(dim=-1), torch.ones_like(pose[..., 0]), atol=1e-4).all()


def _check_pose(pose):
    if not _unit_pose(pose):
        raise ValueError("Expected unit pose quaternions in wxyz order.")


def _accumulate(H, g, J, residual, weight):
    weighted = J * weight[..., None]
    if (
        J.is_cuda
        and J.dtype == torch.float32
        and not torch.is_grad_enabled()
        and J.ndim == 3
        and 64 <= J.shape[2] <= 96
        and 0 < J.shape[1] <= 160
        and J.is_contiguous()
        and weighted.is_contiguous()
        and H.is_contiguous()
        and H.shape == (len(J), J.shape[2], J.shape[2])
    ):
        from eden.extensions.retargeting.surface._cuda import add_gram

        add_gram(H, weighted, J)
    else:
        H.add_(weighted.mT @ J)
    g.add_(mv(weighted.mT, residual))


_workspaces = threading.local()


def _replay_steps(q, advance, cuts):
    """Replay identical updates on one ordered stream per device and host thread.

    Share the temporary pool across stages and calibrations. Each capture
    writes back into caller-owned tensors and is never replayed after the next
    capture. Holding the last graph keeps the pool valid between calls.
    """
    pools = _workspaces.__dict__
    with torch.cuda.device(q.device):
        if q.device not in pools:
            pools[q.device] = (torch.cuda.Stream(device=q.device), torch.cuda.graph_pool_handle(), None)
        stream, pool, _ = pools[q.device]
        caller = torch.cuda.current_stream(q.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                for start, stop in itertools.pairwise(cuts):
                    # Warm up libraries and establish persistent contact locks.
                    advance(start)
                    if stop - start < 5:
                        for i in range(start + 1, stop):
                            advance(i)
                        continue
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                    try:
                        advance(start + 1)
                    finally:
                        graph.capture_end()
                    pools[q.device] = (stream, pool, graph)
                    for _ in range(start + 1, stop):
                        graph.replay()
        except Exception:
            pools.pop(q.device, None)
            raise
        finally:
            caller.wait_stream(stream)


class SurfaceRetargeter:
    """One dense surface objective for bodies, hands and composites.

    links [L] are rig link indices. local and normals [L,K,3] hold K rigid samples per
    patch in link-local coordinates. The solver uses metres, radians and world twists.
    """

    def __init__(
        self, rig: SurfaceRig, links: Tensor, local: Tensor, normals: Tensor, *, normal_length=0.03, guards=None
    ):
        self.rig = rig
        self.self_collision = None
        self.links, self.local, self.normals = links, local, normals
        if (
            links.ndim != 1
            or links.dtype != torch.long
            or links.device != rig.device
            or not len(links)
            or (links < 0).any()
            or (links >= len(rig.names)).any()
        ):
            raise ValueError("Use a nonempty vector of rig link indices on the rig device.")
        if local.ndim != 3 or local.shape[0] != len(links) or local.shape[-1] != 3 or local.shape[1] < 1:
            raise ValueError("Expected surface points [links,samples,3].")
        self._check(local, local.shape, "local")
        self._check(normals, local.shape, "normals")
        if not torch.allclose(normals.norm(dim=-1), torch.ones_like(normals[..., 0]), atol=1e-4):
            raise ValueError("Expected unit link normals.")
        if not math.isfinite(normal_length) or normal_length < 0:
            raise ValueError("normal_length must be finite and nonnegative.")
        self.k = local.shape[1]
        self.center = local.mean(-2)
        self.dx = local - self.center[:, None, :]
        self.collision_offsets = self.dx
        if guards is not None:
            if guards.ndim != 3 or guards.shape[1] < 1:
                raise ValueError("Expected additional link-local collision points [links,guards,3].")
            self._check(guards, (len(links), guards.shape[1], 3), "guards")
            self.collision_offsets = torch.cat((self.dx, guards - self.center[:, None]), 1)
        self.s2 = normal_length**2
        C = (self.dx.mT @ self.dx + self.s2 * (normals.mT @ normals)) / self.k
        self.inertia = C.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None] * rig.eye - C

    def _check(self, x, shape, name):
        checks = _InputChecks(self.rig)
        checks.tensor(x, shape, name)
        checks.finish()

    def _moments(self, target):
        y = target.points.flatten(0, 1)
        m = target.normals.flatten(0, 1)
        center = y.mean(-2)
        cross = (self.dx.mT @ (y - center.unsqueeze(-2)) + self.s2 * (self.normals.mT @ m)) / self.k
        return center, cross

    def _system(self, q, center, cross, *, fused=False):
        # Recenter the rigid patch. Its mean translation and rotation no longer have
        # a cross term. This is algebraically identical to stacking all point/normal rows.
        p, R = self.rig.fk(q, fused=fused)
        Rl = R.index_select(1, self.links)
        c = p.index_select(1, self.links) + mv(Rl, self.center)
        jv, jw = self.rig.jacobian(q, p, R, self.links, c)
        M = Rl @ cross
        S = M.mT - M
        torque = torch.stack((S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]), -1)
        A = Rl.mT @ jw
        v = jv.flatten(1, 2)
        H = v.mT @ v + A.flatten(1, 2).mT @ (self.inertia @ A).flatten(1, 2)
        g = mv(v.mT, (c - center).flatten(1)) - mv(jw.flatten(1, 2).mT, torque.flatten(1))
        return H, g, c, Rl, jv, jw

    def _interaction(self, H, g, geometry, anchors, pose=None, start=None, scale=1.0):
        c, R, jv, jw = geometry
        i = anchors.sample // self.k
        local = (
            self.dx.flatten(0, 1).index_select(0, anchors.sample)
            if anchors.offsets is None
            else anchors.offsets.flatten(0, 1)
        )
        d = mv(R.index_select(1, i), local)
        x = c.index_select(1, i) + d
        if d.is_cuda and d.dtype == torch.float32 and not torch.is_grad_enabled():
            from eden.extensions.retargeting.surface._cuda import anchor_rows

            J = anchor_rows(jv, jw, i, d)
        else:
            J = jv.index_select(1, i) - skew(d) @ jw.index_select(1, i)
        if anchors.relative_to is not None:
            other = anchors.relative_to
            b = other // self.k
            delta = (
                self.dx.flatten(0, 1).index_select(0, other)
                if anchors.relative_offsets is None
                else anchors.relative_offsets.flatten(0, 1)
            )
            r = mv(R.index_select(1, b), delta)
            x = x - c.index_select(1, b) - r
            J = J - jv.index_select(1, b) + skew(r) @ jw.index_select(1, b)
        if H.shape[-1] > self.rig.nv:
            J = torch.nn.functional.pad(J, (0, H.shape[-1] - self.rig.nv))
        y = anchors.target.flatten(0, 1)
        if pose is not None:
            r = mv(quat_to_R(pose[:, 3:])[:, None], y)
            y = pose[:, None, :3] + r
            if start is not None:
                J[..., start : start + 3] = -self.rig.eye
                J[..., start + 3 : start + 6] = skew(r)
        w = anchors.weight.flatten(0, 1)[..., None].expand_as(x)
        if scale != 1.0:
            w = w * scale
        _accumulate(H, g, J.flatten(1, 2), (x - y).flatten(1), w.flatten(1))

    def _collision(
        self,
        H,
        g,
        geometry,
        *,
        floor=None,
        pose=None,
        half=None,
        field=None,
        start=None,
        clearance=0.0,
        graph=None,
        extended=False,
        grip=None,
        prescribed=False,
        tabletop=None,
    ):
        # One deepest sampled violation per link, recomputed at each iteration.
        c, R, jv, jw = geometry
        guards = self.collision_offsets
        fused = c.is_cuda and c.dtype == torch.float32 and (pose is None or field is not None)
        project = extended and fused
        if graph is not None:
            i, extra = graph.guards
            guards = torch.cat((guards, extra), 0)

            def repeat_head(a):
                return torch.cat((a, a[:, i : i + 1].expand(-1, len(extra), *a.shape[2:])), 1)

            c, R = repeat_head(c), repeat_head(R)
            if not project:
                jv, jw = repeat_head(jv), repeat_head(jw)
        if not fused:
            d = guards @ R.mT
            x = c.unsqueeze(-2) + d
        if pose is None:
            if project:
                from eden.extensions.retargeting.surface._cuda import support as plane_support

                distance, which = plane_support(guards, R[..., 2, :], c[..., 2], floor)
                amount = -distance
            else:
                if fused:
                    support = (guards @ R[..., 2, :, None]).squeeze(-1)
                    depth = floor - (support + c[..., 2, None])
                else:
                    depth = floor - x[..., 2]
                amount, which = depth.max(-1)
            normal = self.rig.eye[2].expand_as(c)
        else:
            Ro = quat_to_R(pose[:, 3:])
            if not fused:
                local = (x - pose[:, None, None, :3]) @ Ro[:, None]
            if field is None:
                depth, axis = (half - local.abs()).min(-1)
                amount, which = depth.max(-1)
                face = axis.gather(-1, which.unsqueeze(-1))
                pick = local.gather(-2, which[..., None, None].expand(-1, -1, 1, 3)).squeeze(-2)
                direction = torch.where(pick.gather(-1, face) < 0, -1.0, 1.0).to(x)
                normal = Ro.mT.gather(1, face.expand(-1, -1, 3)) * direction
            elif fused:
                from eden.extensions.retargeting.surface._cuda import deepest

                amount, which, selected = deepest(guards, field, (c, R, pose[:, :3], Ro))
                normal = selected @ Ro.mT
            else:
                distance, grad = field.query(local)
                amount, which = (-distance).max(-1)
                selected = grad.gather(-2, which[..., None, None].expand(-1, -1, 1, 3)).squeeze(-2)
                normal = selected @ Ro.mT
        if tabletop is not None:
            # A thin slab's nearest face changes to the underside after only
            # a few millimetres. Keep demonstrated top-side patches above it.
            origin, up, active = (v.flatten(0, 1) for v in tabletop)
            axis = up[:, None].expand_as(c)
            if project:
                from eden.extensions.retargeting.surface._cuda import support as plane_support

                support, index = plane_support(guards, mv(R.mT, axis))
            elif fused:
                support, index = (guards @ mv(R.mT, axis).unsqueeze(-1)).squeeze(-1).min(-1)
            else:
                support, index = (d * axis[:, :, None]).sum(-1).min(-1)
            gap = ((origin[:, None] - c) * axis).sum(-1) - support
            normal = torch.where(active[..., None], axis, normal)
            amount = torch.where(active, gap, amount)
            which = torch.where(active, index, which)
        if (start is not None or prescribed) and field is not None and (isinstance(clearance, Tensor) or clearance):
            # For movable props only. Keep the original point contact model on
            # fixed support surfaces where the object cannot move in response.
            # At a thin edge, the deepest vertex may already be on the far
            # face. Use the center's tangent plane to move the patch as one
            # unit. Reject long extrapolations on large or concave surfaces.
            distance, axis = field.query((c - pose[:, None, :3]) @ Ro)
            plane = axis @ Ro.mT
            if project:
                from eden.extensions.retargeting.surface._cuda import support as plane_support

                support, index = plane_support(guards, mv(R.mT, plane))
            elif fused:
                direction = R.mT @ plane.unsqueeze(-1)
                support, index = (guards @ direction).squeeze(-1).min(-1)
            else:
                support, index = (d @ plane.unsqueeze(-1)).squeeze(-1).min(-1)
            gap = -support - distance
            trapped = (amount > 0.003) & (gap > 0) & (gap < (0.08 if extended else 0.034)) & (distance < 0.019)
            if extended:
                broad = field.broad_surface()
                broad = broad.reshape(-1, 1).expand(-1, len(amount) // broad.numel()).reshape(-1, 1)
                # A palm can span a panel even when its center is clear.
                # Extend the support test without increasing the grip margin.
                trapped |= broad & (amount > 0.002) & (gap > 0) & (gap < 0.12) & (distance < 0.05)
                gap = torch.where(broad, 1.35 * gap, gap)
            normal = torch.where(trapped[..., None], plane, normal)
            amount = torch.where(trapped, 1.6 * gap, amount)
            which = torch.where(trapped, index, which)
            if graph is not None and extended:
                # A prop at the lower face can pass through a faceplate.
                # Keep the contact on its original side of the robot.
                i = graph.guards[0]
                front = graph.strength[..., 0].reshape(-1, 1)
                sl = slice(len(self.links), None)
                active = (front > 0.05) & (amount[:, sl] > 0.0)
                normal[:, sl] = torch.where(active[..., None], -R[:, i : i + 1, :, 0], normal[:, sl])
                amount[:, sl] = torch.where(active, 2.5 * amount[:, sl], amount[:, sl])
        if fused:
            offset = mv(R, guards[torch.arange(len(guards), device=c.device), which])
        else:
            offset = d.gather(-2, which[..., None, None].expand(-1, -1, 1, 3)).squeeze(-2)
        if project:
            from eden.extensions.retargeting.surface._cuda import normal_rows

            J = normal_rows(jv, jw, offset, normal, H.shape[-1], head=graph.guards[0] if graph else None)
        else:
            J = (normal.unsqueeze(-2) @ (jv - skew(offset) @ jw)).squeeze(-2)
            J = torch.nn.functional.pad(J, (0, H.shape[-1] - self.rig.nv))
        if start is not None:
            J[..., start : start + 3] = -normal
            J[..., start + 3 : start + 6] = torch.linalg.cross(normal, c + offset - pose[:, None, :3])
        depth = amount
        amount = amount + clearance
        if graph is not None:
            # Extra head patches participate in collision only, never grip.
            extra = amount[:, len(self.links) :]
            extra.add_(0.0018).masked_fill_(~graph.enabled, -torch.inf)
        # Keep normal damping for another 0.5 mm after separation. Switching it
        # off immediately let strong anchors repeatedly pull the link back inside.
        if grip is not None:
            from eden.extensions.retargeting.surface.constraints import contact_rows

            residual, weight = contact_rows(amount, grip)
        else:
            residual, weight = amount.clamp_min(0), (amount > -0.0005).to(c) * 150
        _accumulate(H, g, J, -residual, weight)
        return depth[:, : len(self.links)]

    def _hold(self, H, g, geom, pose, start, track, weight):
        """Couple link and free-object twists at fitted object-frame centers."""
        c, _, jv, _ = geom
        target, confidence = track
        r = target @ quat_to_R(pose[:, 3:]).mT
        J = jv if H.shape[-1] == self.rig.nv else torch.nn.functional.pad(jv, (0, H.shape[-1] - self.rig.nv))
        if start is not None:
            J[..., start : start + 3] = -self.rig.eye
            J[..., start + 3 : start + 6] = skew(r)
        w = confidence[..., None].expand_as(c) * weight
        _accumulate(H, g, J.flatten(1, 2), (c - r - pose[:, None, :3]).flatten(1), w.flatten(1))

    def _graph(self, H, g, geometry, pose, start, graph, scale, *, close_face=False, face_grip=None):
        """Direct and row-normalized Laplacian errors for each object-centered star."""
        c, R, jv, jw = geometry
        i = graph.patches
        d = graph.offsets @ R.index_select(1, i).mT
        p = c.index_select(1, i).unsqueeze(2) + d
        if d.is_cuda and d.dtype == torch.float32 and not torch.is_grad_enabled():
            from eden.extensions.retargeting.surface._cuda import anchor_rows

            J = anchor_rows(jv, jw, i, d)
        else:
            J = jv.index_select(1, i).unsqueeze(2) - skew(d) @ jw.index_select(1, i).unsqueeze(2)
        if H.shape[-1] > self.rig.nv:
            J = torch.nn.functional.pad(J, (0, H.shape[-1] - self.rig.nv))
        r = graph.target.flatten(0, 1) @ quat_to_R(pose[:, 3:])[:, None].mT
        residual = p - pose[:, None, None, :3] - r
        if start is not None:
            J[..., start : start + 3] = -self.rig.eye
            J[..., start + 3 : start + 6] = skew(r)
        a = graph.context.flatten(0, 1)
        avgJ = (a[..., None, None] * J).sum(2, keepdim=True)
        avg = (a[..., None] * residual).sum(2, keepdim=True)
        J = torch.cat((J, avgJ), 2)
        residual = torch.cat((residual, avg), 2)
        strength = graph.strength.flatten(0, 1)[..., None]
        weight = torch.cat((graph.direct.flatten(0, 1) * strength * 48.0, strength * 24.0), 2)
        weight = weight * scale / (1 + residual.square().sum(-1) / 0.08**2).sqrt()
        if close_face:
            from eden.extensions.retargeting.surface.graph import face_gain

            # Only strengthen the lower-face star when its demonstrated
            # material points have drifted forward of their target patch.
            front = R[:, graph.guards[0], :, 0]
            gain = face_gain(avg[:, 0, 0], front, strength[:, 0])
            weight[:, 0] *= gain + (1.5 * face_grip) * (gain - 1) if face_grip is not None else gain
        _accumulate(H, g, J.flatten(1, 3), residual.flatten(1), weight[..., None].expand_as(residual).flatten(1))

    @torch.no_grad()
    def retarget_motion(
        self,
        target: Targets,
        initial: Tensor,
        *,
        objects: dict[str, ObjectTrack] | None = None,
        landmarks: Anchors | None = None,
        pairs: Anchors | None = None,
        valid: Tensor | None = None,
        iterations=8,
        damping=1e-4,
        smooth=1e-4,
        floor=None,
        acceleration=0.0,
        fps=30.0,
        self_collision=False,
        posture=0.0,
        base_weight=0.0,
        resolve_limits=False,
        polish=0,
        graphs=None,
        constraints=None,
        boost=None,
        finger_pose=None,
        clearance=0.0,
        contact_stability=0.0,
        steady_grip=False,
        relaxation=1.0,
        cuda_graphs=False,
        _defer_repair=False,
        _polish_only=False,
        _source_tracks=None,
        _wrists=None,
        _face_lock=True,
        _body_frame=None,
        repair_passes=1,
    ):
        """Solve [clips,frames] together. Initial is [B,T,Q], masks are nonempty valid prefixes.

        The temporal term penalizes joint increments per frame. Each parallel update uses a
        diagonal upper bound for the temporal Hessian. Bucket clips with the same frame rate.
        Optional finger_pose contains the actuated columns and [B,T,F] bend angles in radians.
        Clearance is the object margin in metres. A positive contact_stability adds a grip
        term during polish for free objects with geometry and active contact anchors.
        steady_grip tapers the time window with three passes and boosts grip weight by 50%.
        """
        rig = self.rig
        if type(repair_passes) is not int or repair_passes not in (1, 2):
            raise ValueError("repair_passes must be 1 or 2.")
        if initial.ndim != 3 or min(initial.shape) < 1:
            raise ValueError("Expected nonempty [B,T,Q] initial configurations.")
        B, T, _ = initial.shape
        checks = _InputChecks(rig)
        checks.tensor(initial, (B, T, rig.nq), "initial")
        if rig.floating:
            checks.pose(initial)
        for name, x in (("points", target.points), ("normals", target.normals)):
            checks.tensor(x, (B, T, *self.local.shape), name)
        checks.require(
            torch.isclose(target.normals.norm(dim=-1), torch.ones_like(target.normals[..., 0]), atol=1e-3).all(),
            "Target normals must be unit vectors, including finite padding.",
        )
        if (
            not isinstance(iterations, int)
            or iterations < 1
            or not math.isfinite(smooth)
            or smooth < 0
            or not math.isfinite(damping)
            or damping <= 0
            or (floor is not None and not math.isfinite(floor))
        ):
            raise ValueError("Use iterations >= 1, finite damping > 0, smooth >= 0 and a finite floor height.")
        if valid is None:
            valid = torch.ones((B, T), device=rig.device, dtype=torch.bool)
        if valid.shape != (B, T) or valid.dtype != torch.bool or valid.device != rig.device:
            raise ValueError("valid must be a boolean [B,T] mask with a nonempty prefix per clip.")
        checks.require(
            valid[:, 0].all() & ~(valid[:, 1:] & ~valid[:, :-1]).any(),
            "valid must be a boolean [B,T] mask with a nonempty prefix per clip.",
        )
        if self_collision and self.self_collision is None:
            raise ValueError("Calibrate SurfaceMap first to provide self-collision capsules.")
        if not isinstance(polish, int) or polish < 0:
            raise ValueError("polish must be a nonnegative integer.")
        if not 0 < relaxation <= 1 or any(not math.isfinite(w) or w < 0 for w in (posture, base_weight)):
            raise ValueError("Expected relaxation in (0,1] and a finite nonnegative posture weight.")
        if (
            not math.isfinite(fps)
            or fps <= 0
            or any(not math.isfinite(x) or x < 0 for x in (clearance, contact_stability))
        ):
            raise ValueError("Provide positive fps and finite nonnegative clearance and contact_stability.")
        if finger_pose is not None:
            cols, bend = finger_pose
            if cols.ndim != 1 or cols.dtype != torch.long or cols.device != rig.device:
                raise ValueError("Use distinct actuated joint indices for finger_pose on the rig device.")
            checks.require(
                ((cols >= 0) & (cols < len(rig.joints))).all() & (cols.sort().values.diff() != 0).all(),
                "Use distinct actuated joint indices for finger_pose on the rig device.",
            )
            checks.tensor(bend, (B, T, len(cols)), "finger_pose")
        temporal = (
            TemporalFilter(valid, rig.dtype, fps, acceleration, boost=boost)
            if acceleration and not _polish_only
            else None
        )
        objects = objects or {}
        free = [name for name, obj in objects.items() if not obj.fixed]
        variable = [name for name in free if not objects[name].prescribed]
        n = rig.nv + 6 * len(variable)
        starts = {name: rig.nv + 6 * i for i, name in enumerate(variable)}
        prior_scale = rig.tensor([1, 1, 1, 0.01, 0.01, 0.01]) if free else None
        poses = {}
        for name, obj in objects.items():
            checks.tensor(obj.poses, (B, T, 7), name)
            checks.pose(obj.poses)
            if not math.isfinite(obj.prior) or obj.prior <= 0:
                raise ValueError("Object prior must be finite and positive.")
            if obj.half_extents is not None:
                checks.tensor(obj.half_extents, (3,), "half_extents")
                checks.require((obj.half_extents > 0).all(), "Box half_extents must be positive.")
            if obj.field is not None:
                if obj.half_extents is not None:
                    raise ValueError("Specify either box half_extents or an object field.")
                field = obj.field
                batch = (B,) if field.grid.ndim == 5 else ()
                checks.tensor(field.low, (*batch, 3), "low")
                checks.tensor(field.high, (*batch, 3), "high")
                if field.grid.shape[:-3] != (*batch, 4) or min(field.grid.shape[-3:]) < 2:
                    raise ValueError("Specify an ordered grid extent and [4,X,Y,Z] distance/gradient grid.")
                checks.require(
                    (field.high > field.low).all(),
                    "Specify an ordered grid extent and [4,X,Y,Z] distance/gradient grid.",
                )
                checks.tensor(field.grid, field.grid.shape, "grid")
            poses[name] = obj.poses.flatten(0, 1)
        if pairs is not None:
            other = pairs.relative_to
            if (
                other is None
                or other.shape != pairs.sample.shape
                or other.dtype != torch.long
                or other.device != rig.device
            ):
                raise ValueError("Relative anchors require a second vector of sample indices.")
            checks.require(
                ((other >= 0) & (other < len(self.links) * self.k)).all(),
                "Relative anchors require a second vector of sample indices.",
            )
        for a in [x for x in (landmarks, pairs) if x is not None] + [o.anchors for o in objects.values()]:
            if a is not pairs and a.relative_to is not None:
                raise ValueError("Use pairs for relative anchors.")
            if a.sample.dtype != torch.long or a.sample.ndim != 1 or a.sample.device != rig.device:
                raise ValueError("Anchor sample must index the flattened patch samples on the rig device.")
            checks.require(
                ((a.sample >= 0) & (a.sample < len(self.links) * self.k)).all(),
                "Anchor sample must index the flattened patch samples on the rig device.",
            )
            if a.offsets is not None:
                checks.tensor(a.offsets, (B, T, len(a.sample), 3), "anchor offsets")
            if a.relative_offsets is not None:
                if a.relative_to is None:
                    raise ValueError("Specify relative_to when providing relative_offsets.")
                checks.tensor(a.relative_offsets, (B, T, len(a.sample), 3), "relative offsets")
            checks.tensor(a.target, (B, T, len(a.sample), 3), "anchor target")
            checks.tensor(a.weight, (B, T, len(a.sample)), "anchor weight")
            checks.require((a.weight >= 0).all(), "Anchor weights must be nonnegative.")
        checks.finish()
        center, cross = self._moments(target)
        solver = self
        if _body_frame is not None:
            # Three orthogonal directions with length sqrt(weight) add
            # weight * R_goal.T to the cross moment and 2 * weight * I
            # to rotational inertia. The point centroids stay unchanged.
            weight, orientation = _body_frame
            solver = copy.copy(self)
            solver.inertia = self.inertia + (2 * weight) * rig.eye
            cross = cross + weight * orientation.flatten(0, 1).mT
        q = initial.flatten(0, 1).clone()
        q[:, rig.offset :] = q[:, rig.offset :].clamp(rig.lower, rig.upper)
        failed = torch.zeros(B * T, device=rig.device, dtype=torch.bool)
        overflow = torch.zeros_like(failed)
        edge = (valid[:, 1:] & valid[:, :-1]).to(q) * smooth
        degree = torch.nn.functional.pad(edge, (1, 0)) + torch.nn.functional.pad(edge, (0, 1))
        if constraints is not None:
            from eden.extensions.retargeting.surface.constraints import recover

            _contact_budget, check_offsets = constraints
        if steady_grip:
            contact_stability *= 1.5
        if _polish_only:
            iterations = 0
        stabilize = contact_stability > 0 and bool(free) and T > 1
        polish_scale = 0.425 if constraints is not None else 0.22 if stabilize else 0.04
        if _polish_only:
            polish_scale = 1.1 if stabilize else 0.74
            if stabilize and repair_passes == 2:
                # Resolve fast normal switches on narrow props in the fit,
                # before sparse collision repair. Keep each clip independent.
                thin = [objects[k].field.thin_surface_boost().expand(B) for k in free if objects[k].field is not None]
                if thin:
                    gain = torch.stack(thin).amax(0)
                    boost = gain if boost is None else torch.maximum(boost.to(q), gain)
                face = [graphs[k].strength[..., 0].amax(1) for k in free if graphs and k in graphs]
                if face and _face_lock:
                    boost = (0.0 if boost is None else boost) + 1.5 * torch.stack(face).amax(0)
        gentle = (
            TemporalFilter(valid, rig.dtype, fps, acceleration * polish_scale, boost=boost)
            if acceleration and polish
            else None
        )
        for name in variable:
            poses[name] = poses[name].clone()

        state = {
            "solver": solver,
            "q": q,
            "center": center,
            "cross": cross,
            "objects": {i: o for i, o in enumerate(objects.values())},
            "initial": initial,
            "valid": valid,
            "landmarks": landmarks,
            "pairs": pairs,
            "graphs": {i: graphs[k] for i, k in enumerate(objects) if graphs and k in graphs},
            "finger_pose": finger_pose,
            "free": bool(variable),
            "n": n,
            "starts": {i: starts[k] for i, k in enumerate(objects) if k in starts},
            "prior_scale": prior_scale,
            "poses": {i: poses[k] for i, k in enumerate(objects)},
            "failed": failed,
            "overflow": overflow,
            "edge": edge,
            "degree": degree,
            "temporal": temporal,
            "gentle": gentle,
            "iterations": iterations,
            "damping": damping,
            "smooth": smooth,
            "floor": floor,
            "self_collision": self_collision,
            "posture": posture,
            "base_weight": base_weight,
            "resolve_limits": resolve_limits,
            "polish": polish,
            "constraints": constraints,
            "clearance": q.new_tensor(clearance) if clearance and cuda_graphs else clearance,
            "contact_stability": contact_stability,
            "steady_grip": steady_grip,
            # A tensor lets a retry release the extra grip without a separate CUDA program.
            "face_grip": q.new_tensor(float(_face_lock)) if _polish_only and repair_passes == 2 and stabilize else None,
            "relaxation": relaxation,
            "stabilize": stabilize,
            "fps": fps,
            "B": B,
            "T": T,
            "_defer_repair": _defer_repair,
            "_polish_only": _polish_only,
        }
        end = iterations + polish
        cuts = {0, max(0, iterations - 3), iterations, end - (2 * polish // 3 if stabilize else 0), end}
        if cuda_graphs and q.is_cuda and (_defer_repair or _polish_only):
            from eden.extensions.retargeting.surface.replay import run

            if stabilize and polish:
                cuts.add(iterations + 1)
            schedule = [(a, b - a) for a, b in itertools.pairwise(sorted(cuts))]
            run(_updates, state, schedule)
        else:
            advance = _updates(**state)
            if cuda_graphs and q.is_cuda:
                _replay_steps(q, advance, sorted(cuts))
            else:
                for i in range(end):
                    advance(i)
        if _body_frame is not None and not _defer_repair and acceleration and T > 3:
            # Suppress short joint spikes from the last IK updates before
            # evaluating the delivered pose. Use valid prefixes and leave
            # continuous motion (including constant acceleration) intact.
            temporal = TemporalFilter(valid, rig.dtype, fps, 0, velocity=0, jerk=acceleration / 32)
            q = temporal.pose(q)
            q[:, rig.offset :] = q[:, rig.offset :].clamp(rig.lower, rig.upper)
        checked_depth = repaired = None
        if constraints is not None and not _defer_repair:
            guards = torch.cat((self.collision_offsets, check_offsets), 1)
            # Localized penetrations need a shorter correction window than the
            # pose filter. Smooth the total joint displacement only once.
            repair_filter = gentle
            if _polish_only and acceleration:
                repair_filter = TemporalFilter(valid, rig.dtype, fps, acceleration * 0.16)
            if _polish_only and acceleration and any(o.prescribed for o in objects.values()):
                # Suppress finger chatter before the nonlinear clearance check.
                # Keep the arm at full rate so it can follow fast object motion.
                fingers = [i for i, name in enumerate(rig.joints) if name.startswith(("l_", "r_"))]
                if fingers:
                    cols = rig.index(fingers)
                    grip_filter = TemporalFilter(valid, rig.dtype, fps, acceleration * 0.5)
                    joints = q[:, rig.offset :]
                    filtered = grip_filter.apply(joints[:, cols]).flatten(0, 1)
                    joints[:, cols] = filtered.clamp(rig.lower[cols], rig.upper[cols])
            q, checked_depth, repaired = recover(
                self,
                q,
                objects,
                poses,
                valid,
                repair_filter,
                guards,
                sparse=_polish_only,
                passes=repair_passes,
                cuda_graphs=cuda_graphs,
            )
            if _source_tracks is not None and len(free) == len(variable) == 1 and repair_passes == 2:
                from eden.extensions.retargeting.surface.swing import transfer

                key = free[0]
                q, poses[key], checked_depth = transfer(
                    self, q, poses[key], _source_tracks[key], valid, fps, guards, checked_depth, graphs.get(key)
                )
            if _wrists is not None and gentle is not None:
                from eden.extensions.retargeting.surface.contact import free_reach

                q = free_reach(self, q, _wrists, objects, poses, valid, gentle, guards, floor)
        if _defer_repair:
            return (
                q.view(B, T, -1),
                {k: p.view(B, T, 7) for k, p in poses.items()},
                failed.view(B, T) & valid,
                overflow.view(B, T) & valid,
            )
        return self._evaluate(q, target, objects, poses, valid, failed, overflow, checked_depth, repaired)

    def _evaluate(self, q, target, objects, poses, valid, failed, overflow, checked_depth, repaired):
        rig = self.rig
        B, T = valid.shape
        p, R = rig.fk(q)
        rot = R.index_select(1, self.links)
        x = p.index_select(1, self.links).unsqueeze(-2) + self.local @ rot.mT
        rmse = (x - target.points.flatten(0, 1)).square().sum(-1).mean((-1, -2)).sqrt()
        delta = (self.normals @ rot.mT - target.normals.flatten(0, 1)).norm(dim=-1)
        angle = (2 * torch.asin((delta / 2).clamp(max=1))).rad2deg().mean((-1, -2))
        result = q.view(B, T, -1)
        output = {
            name: (_align(pose.view(B, T, 7)) if not objects[name].fixed else objects[name].poses.clone())
            for name, pose in poses.items()
        }
        return BatchResult(
            _align(result) if rig.floating else result,
            output,
            valid,
            rmse.view(B, T),
            angle.view(B, T),
            failed.view(B, T) & valid,
            overflow.view(B, T) & valid,
            checked_depth,
            repaired,
        )


def _solve(H, g, fast):
    if fast and H.is_cuda and H.dtype == torch.float32 and H.shape[-1] <= 96 and hasattr(torch.cuda, "_compile_kernel"):
        from eden.extensions.retargeting.surface._cuda import spd

        return spd(H, g)
    solution, info = torch.linalg.solve_ex(H, g.unsqueeze(-1), check_errors=False)
    return solution.squeeze(-1), info


def _updates(
    *,
    solver,
    q,
    center,
    cross,
    objects,
    initial,
    valid,
    landmarks,
    pairs,
    graphs,
    finger_pose,
    free,
    n,
    starts,
    prior_scale,
    poses,
    failed,
    overflow,
    edge,
    degree,
    temporal,
    gentle,
    iterations,
    damping,
    smooth,
    floor,
    self_collision,
    posture,
    base_weight,
    resolve_limits,
    polish,
    constraints,
    clearance,
    contact_stability,
    steady_grip,
    face_grip,
    relaxation,
    stabilize,
    fps,
    B,
    T,
    _defer_repair,
    _polish_only,
):
    from eden.extensions.retargeting.surface.constraints import grip_retention, link_confidence, normalize

    rig = solver.rig
    contact_budget = constraints[0] if constraints else None
    locks = {}
    grips = {}

    def advance(iteration):
        nonlocal temporal, failed, overflow
        polishing = iteration >= iterations
        settling = stabilize and iteration >= iterations + polish - (2 * polish // 3)
        if polishing:
            temporal = gentle
        H, g, *geom = solver._system(q, center, cross, fused=_defer_repair or _polish_only)
        if free:
            H = torch.nn.functional.pad(H, (0, n - rig.nv, 0, n - rig.nv))
            g = torch.nn.functional.pad(g, (0, n - rig.nv))
        diag = H.diagonal(dim1=-2, dim2=-1)
        if landmarks is not None:
            solver._interaction(H, g, geom, landmarks)
        if pairs is not None:
            solver._interaction(H, g, geom, pairs)
        if polishing:
            # Reduce attraction while clearing small violations. Preserve
            # translation/rotation coupling and the clip-wide temporal solve.
            H *= 0.035
            g *= 0.035
        if floor is not None:
            solver._collision(
                H, g, geom, floor=floor + 0.0007 if polishing else floor, extended=_defer_repair or _polish_only
            )
        if self_collision and len(solver.self_collision.pairs):
            J, depth, w, excess = solver.self_collision.rows(
                geom, solver.center, limit=64 if constraints is not None else 24, project=_defer_repair or _polish_only
            )
            overflow |= excess
            _accumulate(H, g, torch.nn.functional.pad(J, (0, n - rig.nv)), depth, w)
        for name, obj in objects.items():
            k = starts.get(name)
            pose = poses[name]
            if (not polishing or obj.prescribed) and obj.anchors.sample.numel():
                solver._interaction(H, g, geom, obj.anchors, pose, k, scale=0.11 if polishing else 1.0)
            if obj.hand_frame is not None:
                track = tuple(x.flatten(0, 1) for x in obj.hand_frame)
                solver._hold(H, g, geom, pose, k, track, 4.4 if polishing else 40.0)
            graph = graphs.get(name) if graphs else None
            if graph is not None:
                solver._graph(
                    H, g, geom, pose, k, graph, 0.04 if polishing else 0.5, close_face=_polish_only, face_grip=face_grip
                )
            if obj.half_extents is not None or obj.field is not None:
                if _polish_only and stabilize and not obj.fixed and name not in grips:
                    rows = len(solver.links) + (len(graph.guards[1]) if graph is not None else 0)
                    grips[name] = link_confidence(obj.anchors, solver.k, rows)
                depth = solver._collision(
                    H,
                    g,
                    geom,
                    pose=pose,
                    half=obj.half_extents,
                    field=obj.field,
                    start=k,
                    clearance=clearance,
                    graph=graph,
                    extended=_polish_only or _defer_repair,
                    grip=grips.get(name),
                    prescribed=obj.prescribed,
                    tabletop=obj.tabletop,
                )
                if stabilize and not obj.fixed and polishing and obj.anchors.sample.numel():
                    if name not in locks:
                        centers = (geom[0] - pose[:, None, :3]) @ quat_to_R(pose[:, 3:])
                        active = valid & (obj.anchors.weight > 0).any(-1)
                        y, w = contact_centers(
                            centers.view(B, T, -1, 3),
                            depth.view(B, T, -1),
                            active,
                            fps,
                            steady_grip=steady_grip or constraints is not None,
                        )
                        if constraints is not None:
                            w = normalize(w, contact_budget) * (1.0 if steady_grip else 1.45)
                        if face_grip is not None and graph is not None:
                            # The face and arm form a closed chain through the held object.
                            # A continuous material lock lets the wrist follow the prop instead
                            # of allowing the face constraint to slide it through the hand.
                            close = graph.strength[..., :1].amax(1, keepdim=True)
                            w = w * (1 + (5 * face_grip) * close)
                        locks[name] = y.flatten(0, 1), w.flatten(0, 1)
                    hold = 1.0
                    if settling:
                        hold = grip_retention(depth, grips[name]) if _polish_only else 0.1
                    solver._hold(H, g, geom, pose, k, locks[name], contact_stability * hold)
            if k is not None:
                demo = obj.poses.flatten(0, 1)
                error = torch.cat((pose[:, :3] - demo[:, :3], quat_box_minus(pose[:, 3:], demo[:, 3:])), 1)
                prior = obj.prior * prior_scale
                if graph is not None:
                    # A single proximity constraint leaves rotation ambiguous.
                    prior = prior.expand(len(q), -1).clone()
                    prior[:, 3:] *= 1 + graph.enabled.to(q)
                if polishing:
                    error = error * 0
                g[:, k : k + 6] += error * prior
                diag[:, k : k + 6] += prior
        j = 6 if rig.floating else 0
        if rig.floating and base_weight and not polishing:
            demo = initial.flatten(0, 1)
            base = torch.cat((q[:, :3] - demo[:, :3], quat_box_minus(q[:, 3:7], demo[:, 3:7])), 1)
            g[:, :6] += base_weight * base
            diag[:, :6] += base_weight
        if posture and not polishing:
            g[:, j : rig.nv] += posture * (q[:, rig.offset :] - initial.flatten(0, 1)[:, rig.offset :])
            diag[:, j : rig.nv] += posture
        if finger_pose is not None and not polishing:
            cols, bend = finger_pose
            g[:, j + cols] += 0.042 * (q[:, rig.offset + cols] - bend.flatten(0, 1))
            diag[:, j + cols] += 0.042
        if smooth and T > 1:
            joints = q[:, rig.offset :].reshape(B, T, -1)
            diff = (joints[:, 1:] - joints[:, :-1]) * edge.unsqueeze(-1)
            g[:, j : rig.nv] += (
                torch.nn.functional.pad(diff, (0, 0, 1, 0)) - torch.nn.functional.pad(diff, (0, 0, 0, 1))
            ).flatten(0, 1)
            diag[:, j : rig.nv] += 2 * degree.reshape(-1, 1)
        diag.add_(damping if not polishing else 0.15)
        step, info = _solve(H, -g, _defer_repair or _polish_only)
        failed |= (info != 0) | ~torch.isfinite(step).all(-1)
        if resolve_limits:
            # Resolve once with bound-crossing DOFs fixed. Plain clipping
            # would discard the coupling with the base and other joints.
            trial = q[:, rig.offset :] + step[:, j : rig.nv]
            bound = trial.clamp(rig.lower, rig.upper) - q[:, rig.offset :]
            block = torch.nn.functional.pad((trial < rig.lower) | (trial > rig.upper), (j, n - rig.nv))
            fix = torch.nn.functional.pad(bound, (j, n - rig.nv)) * block
            A = H.masked_fill(block[:, :, None] | block[:, None, :], 0.0)
            A.diagonal(dim1=-2, dim2=-1).add_(block)
            rhs = torch.where(block, fix, -g - mv(H, fix))
            step, info = _solve(A, rhs, _defer_repair or _polish_only)
            failed |= (info != 0) | ~torch.isfinite(step).all(-1)
        step = torch.where((~failed & valid.flatten())[:, None], step, 0.0)
        step = step / (step.abs().amax(-1, keepdim=True) / 0.4).clamp_min(1)
        if relaxation < 1:
            step *= relaxation if iteration < iterations - 3 or polishing else relaxation * 0.45
        # In the last clearance steps smooth corrections in tangent space.
        # Re-filtering the pose itself can pull fast releases back into the object.
        if temporal is not None and settling:
            step = temporal.apply(step).flatten(0, 1)
            step = torch.where((~failed & valid.flatten())[:, None], step, 0.0)
        joints = (q[:, rig.offset :] + step[:, j : rig.nv]).clamp(rig.lower, rig.upper)
        updated = torch.cat((_pose_step(q, step), joints), 1) if rig.floating else joints
        if temporal is not None and not settling:
            updated = temporal.pose(updated) if rig.floating else temporal.apply(updated).flatten(0, 1)
            updated[:, rig.offset :] = updated[:, rig.offset :].clamp(rig.lower, rig.upper)
        q.copy_(updated)
        for name, k in starts.items():
            next_pose = _pose_step(poses[name], step[:, k : k + 6])
            if temporal is not None and not settling:
                next_pose = temporal.pose(next_pose)
            poses[name].copy_(next_pose)

    return advance
