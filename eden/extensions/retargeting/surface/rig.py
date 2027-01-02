"""Compile a Genesis articulation into immutable tensors for offline, batched FK."""

from __future__ import annotations

import numpy as np
import torch

from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.utils.geom import quat_from_axis_angle, quat_to_R, skew


def mv(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


class SurfaceRig:
    """Snapshot of one Eden rig, in Eden's named joint order. Use a dedicated calibration scene.

    `RigKinematics` is only used to read topology and joint frames. No simulation calls occur
    in FK, Jacobians or optimization. The batch size is independent of the number of environments.
    """

    def __init__(self, kin: RigKinematics, *, device=None, dtype=torch.float32):
        self.device = torch.empty(0, device=device or kin.device).device
        self.dtype = dtype
        self.floating = kin.floating
        self.nq, self.nv = kin.n_q, kin.n_v
        self.names = list(kin.link_names)
        self.joints = kin.var_names[kin.n_base_v :]
        self.lower = self.tensor(kin.joint_lower).clone()
        self.upper = self.tensor(kin.joint_upper).clone()
        self.offset = kin.n_base_q
        self.eye = torch.eye(3, device=self.device, dtype=dtype)
        self.entity_slices = dict(zip(kin.entity_names, kin._entity_q_slices))
        if len(set(kin._joint_link)) != len(kin._joint_link):
            raise ValueError("SurfaceRig needs at most one moving joint per link. Split compound joints first.")
        if not self.nv:
            raise ValueError("SurfaceRig requires a free base or a movable joint.")
        # Read every relative transform at *the same* configuration. q_ref need not be neutral.
        q = np.concatenate([ent.get_qpos().reshape(-1, ent.n_qs)[0].cpu().numpy() for ent in kin.entities]).astype(
            np.float64
        )
        p, R = kin.link_poses()
        parents = kin.link_parent.copy()
        roots = parents < 0
        pp, Rp = p[parents].copy(), R[parents].copy()
        pp[roots], Rp[roots] = (q[:3], quat_to_R(q[3:7])) if self.floating else (0.0, np.eye(3))
        Rt = Rp.swapaxes(-1, -2)
        self.R0 = self.tensor(Rt @ R)
        self.p0 = self.tensor(np.einsum("lij,lj->li", Rt, p - pp))
        self.qref = self.tensor(q[self.offset :])
        # Binary lifting. A final identity sentinel absorbs paths that reached the root early.
        self.ancestors = []
        parent = np.append(np.where(roots, len(p), parents), len(p))
        while np.any(parent[:-1] != len(p)):
            self.ancestors.append(self.index(parent))
            parent = parent[parent]
        order = np.argsort(kin._joint_var)
        links = kin._joint_link[order]
        self.links = self.index(links)
        self.axis = self.tensor(kin._joint_axis_local[order])
        self.axis = torch.nn.functional.normalize(self.axis, dim=-1)
        self.anchor = self.tensor(kin._joint_anchor_local[order])
        self.rev = self.tensor(kin._joint_revolute[order])[:, None]
        self.moves = self.tensor(kin.joint_moves_link[:, order])
        joint_of = np.full(len(p), len(links))
        joint_of[links] = np.arange(len(links))
        self.joint_of = self.index(joint_of)

    def _transfer(self, data, dtype):
        # The clip encoder issues many small host-to-device transfers
        # between kernels. Keep ordering on the current stream without
        # waiting for all earlier GPU work on each host submission.
        if self.device.type == "cuda" and not isinstance(data, torch.Tensor):
            return torch.as_tensor(data, dtype=dtype, device="cpu").to(self.device, non_blocking=True)
        return torch.as_tensor(data, device=self.device, dtype=dtype)

    def tensor(self, data):
        return self._transfer(data, self.dtype)

    def index(self, data):
        return self._transfer(data, torch.long)

    def fk(self, q, *, fused=False):
        """[N,Q] -> world link positions and rotations. N may flatten arbitrary clip/time axes."""
        if q.ndim != 2 or q.shape[1] != self.nq:
            raise ValueError(f"Expected q [frames,{self.nq}], got {tuple(q.shape)}.")
        n = len(q)
        v = self.axis * (q[:, self.offset :] - self.qref).unsqueeze(-1)
        D = quat_to_R(quat_from_axis_angle(v * self.rev))
        shift = self.anchor - mv(D, self.anchor) + v * (1 - self.rev)
        if (
            fused
            and n
            and not q.requires_grad
            and q.is_cuda
            and q.dtype == self.dtype == torch.float32
            and 0 < len(self.R0) < 256
            and hasattr(torch.cuda, "_compile_kernel")
        ):
            from eden.extensions.retargeting.surface._cuda import lift

            return lift(self, q, D, shift, quat_to_R(q[:, 3:7]) if self.floating else self.eye)
        identity = self.eye.expand(n, 1, 3, 3)
        zero = q.new_zeros((n, 1, 3))
        R = self.R0 @ torch.cat((D, identity), 1).index_select(1, self.joint_of)
        p = self.p0 + mv(self.R0, torch.cat((shift, zero), 1).index_select(1, self.joint_of))
        R, p = torch.cat((R, identity), 1), torch.cat((p, zero), 1)
        for parent in self.ancestors:
            Rp = R.index_select(1, parent)
            p = p.index_select(1, parent) + mv(Rp, p)
            R = Rp @ R
        p, R = p[:, :-1], R[:, :-1]
        if self.floating:
            base = quat_to_R(q[:, 3:7])[:, None]
            p, R = mv(base, p) + q[:, None, :3], base @ R
        return p, R

    def jacobian(self, q, p, R, links, x):
        """World linear and angular Jacobians at x [N,L,3], one point on each specified link."""
        rot = R.index_select(1, self.links)
        axis = mv(rot, self.axis)
        anchor = p.index_select(1, self.links) + mv(rot, self.anchor)
        w = axis * self.rev
        v = axis * (1 - self.rev) - torch.linalg.cross(w, anchor)
        moves = self.moves.index_select(0, links)[:, None, :]
        if self.floating and v.is_cuda and v.dtype == torch.float32 and not torch.is_grad_enabled() and len(links) >= 8:
            from eden.extensions.retargeting.surface._cuda import rig_rows

            return rig_rows(v, w, moves, x, q[:, :3])
        jw = w.mT[:, None] * moves
        jv = v.mT[:, None] * moves - skew(x) @ jw
        if self.floating:
            eye = self.eye.expand(*x.shape, 3)
            jw = torch.cat((torch.zeros_like(eye), eye, jw), -1)
            jv = torch.cat((eye, -skew(x - q[:, None, :3]), jv), -1)
        return jv, jw
