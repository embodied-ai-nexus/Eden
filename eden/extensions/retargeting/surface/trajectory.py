"""Time grids for coarse articulation fitting and dense contact refinement."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from eden.extensions.retargeting.surface.solver import Targets, _align, _check_pose
from eden.extensions.retargeting.surface.temporal import TemporalFilter


@lru_cache(maxsize=32)
def _interpolation(frames, stride):
    """Share the CPU spline between lanes and clips of equal native length."""
    count = (frames - 2) // stride + 2
    knots = np.rint(np.linspace(0, frames - 1, count)).astype(int)
    if count == 1:
        return knots, np.ones((frames, 1))
    spline = CubicSpline(knots, np.eye(count), bc_type="natural")
    return knots, spline(np.arange(frames))


class TrajectoryGrid:
    """Select nearly uniform knots with both endpoints of each clip, including short prefixes."""

    def __init__(self, rig, lengths, stride, *, width=None):
        width = width or max(lengths)
        size = (width - 2) // stride + 2
        indices = np.empty((len(lengths), size), dtype=np.int64)
        basis = np.zeros((len(lengths), width, size))
        sizes = []
        for row, n in enumerate(lengths):
            # Keep long, potentially quadratic matrices out of the cache.
            knots, coefficients = (_interpolation if n <= 300 else _interpolation.__wrapped__)(n, stride)
            count = len(knots)
            sizes.append(count)
            indices[row, :count] = knots
            indices[row, count:] = n - 1
            basis[row, :n, :count] = coefficients
            basis[row, n:, count - 1] = 1
        self.stride = stride
        self.basis = rig.tensor(basis)
        self.index = rig.index(indices)
        self.valid = torch.arange(size, device=rig.device)[None] < rig.index(sizes)[:, None]
        self.rows = torch.arange(len(lengths), device=rig.device)[:, None]

    def take(self, x):
        return x[self.rows, self.index]

    def anchors(self, a):
        if a is None:
            return None
        return replace(
            a,
            target=self.take(a.target),
            weight=self.take(a.weight),
            offsets=self.take(a.offsets) if a.offsets is not None else None,
            relative_offsets=self.take(a.relative_offsets) if a.relative_offsets is not None else None,
        )

    def track(self, o):
        # Moving priors become fitted poses before the dense stage, so
        # validate their original quaternions between knots as well.
        if not o.fixed:
            _check_pose(o.poses)
        tabletop = tuple(self.take(x) for x in o.tabletop) if o.tabletop is not None else None
        hand_frame = tuple(self.take(x) for x in o.hand_frame) if o.hand_frame is not None else None
        return replace(
            o, poses=self.take(o.poses), anchors=self.anchors(o.anchors), tabletop=tabletop, hand_frame=hand_frame
        )

    def graph(self, g):
        fields = {k: self.take(getattr(g, k)) for k in ("target", "direct", "context", "strength")}
        return replace(g, **fields, enabled=g.active[:, None].expand_as(self.valid).reshape(-1, 1))

    def expand(self, q, floating, temporal):
        y = self.basis @ (_align(q) if floating else q)
        if floating:
            r = y[..., 3:7]
            norm = r.norm(dim=-1, keepdim=True)
            quat = torch.where(norm > 1e-6, r / norm.clamp_min(1e-6), q[:, :1, 3:7])
            y = torch.cat((y[..., :3], quat, y[..., 7:]), -1)
        if temporal is None:
            return y.flatten(0, 1)
        return temporal.pose(y) if floating else temporal.apply(y).flatten(0, 1)

    def solve(self, solver, target, seed, tracks, graphs, pairs, config, fit, refine, *, seed_clearance=None):
        """Keep contact detection at native rate. Only the expensive nonlinear fit uses knots."""
        rig = solver.rig
        finger = config["finger_pose"]
        opts = dict(
            config,
            valid=self.valid,
            fps=config["fps"] / self.stride,
            landmarks=self.anchors(config["landmarks"]),
            finger_pose=None if finger is None else (finger[0], self.take(finger[1])),
        )
        if opts["landmarks"] is not None:
            opts["landmarks"].weight *= 1.6
        samples = Targets(self.take(target.points), self.take(target.normals))
        initial, _, failed, _ = solver.retarget_motion(samples, self.take(seed), _defer_repair=True, **fit, **opts)
        refine = dict(refine, polish=0)
        coarse, props, error, overflow = solver.retarget_motion(
            samples,
            initial,
            objects={k: self.track(o) for k, o in tracks.items()},
            graphs={k: self.graph(g) for k, g in graphs.items()},
            pairs=self.anchors(pairs),
            _defer_repair=True,
            **(refine if seed_clearance is None else dict(refine, clearance=seed_clearance)),
            **opts,
        )
        valid = config["valid"]
        temporal = (
            TemporalFilter(valid, rig.dtype, config["fps"], config["acceleration"] * 0.20, boost=config["boost"])
            if config["acceleration"]
            else None
        )
        q = self.expand(coarse, rig.floating, temporal)
        q[:, rig.offset :] = q[:, rig.offset :].clamp(rig.lower, rig.upper)
        poses = {
            k: o.poses.flatten(0, 1) if o.fixed or o.prescribed else self.expand(props[k], True, temporal)
            for k, o in tracks.items()
        }
        dense = {k: replace(o, poses=poses[k].view(*valid.shape, 7)) for k, o in tracks.items()}
        # Stronger stance and grip rows compensate for smoothing through
        # support transitions. Fixed objects retain every source pose.
        feet = config["landmarks"]
        if feet is not None:
            config = dict(config, landmarks=replace(feet, weight=feet.weight * 2.2))
        refine.update(
            polish=12, clearance=refine["clearance"] * 1.5, contact_stability=refine["contact_stability"] * 1.5
        )
        result = solver.retarget_motion(
            target,
            q.view(*valid.shape, -1),
            objects=dense,
            graphs=graphs,
            pairs=pairs,
            _polish_only=True,
            _source_tracks=tracks,
            **refine,
            **config,
        )
        result.failed |= (error | failed).any(-1, keepdim=True) & valid
        result.pair_overflow |= overflow.any(-1, keepdim=True) & valid
        return result
