"""Whole-clip regularization and contact intervals on padded tensors."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_active_filters = ContextVar("surface_filters", default=None)


@contextmanager
def _reuse_filters():
    """Share read-only projection matrices for the duration of one offline call."""
    token = _active_filters.set({})
    try:
        yield
    finally:
        _active_filters.reset(token)


def _register_prefix(valid, lengths):
    # Only the actual mask built from these lengths is eligible. Arbitrary
    # masks passed by a caller, slices and compacted tool batches are distinct.
    active = _active_filters.get()
    if active is not None and valid.is_cuda:
        active["valid"] = valid
        active["lengths"] = tuple(lengths)


class TemporalFilter:
    """Symmetric acceleration-regularized projection for short offline sequences.

    Solve min ||x-y||² + v||Dx||² + a||D²x||² + j||D³x||², independently on each valid
    prefix. Keep the right-hand side dense so a single batched GEMM filters all
    joint and pose channels in each iteration. Scale coefficients with frame rate.
    """

    def __init__(self, valid, dtype, fps, acceleration, velocity=0.02, *, boost=None, jerk=0.0):
        if (
            not math.isfinite(fps)
            or fps <= 0
            or any(not math.isfinite(k) or k < 0 for k in (acceleration, velocity, jerk))
        ):
            raise ValueError("Use positive fps and finite nonnegative temporal weights.")
        t = valid.shape[1]
        cache = _active_filters.get()
        self.valid = valid
        # Boosted filters depend on the actual contacts. Bound memory even
        # for an offline stream of clips with many different durations.
        key = None
        if boost is None and cache is not None and valid is cache.get("valid") and len(valid) * t * t <= 262144:
            key = (valid.device, dtype, t, cache["lengths"], fps, acceleration, velocity, jerk)
            if key in cache:
                self.matrix = cache[key]
                return
        identity = torch.eye(t, dtype=dtype, device=valid.device)
        A = identity.expand(len(valid), -1, -1)
        for order, k in ((1, velocity), (2, acceleration), (3, jerk)):
            if not k:
                continue
            if t > order:
                # Give approaching body contacts more acceleration damping
                # without changing inactive clips in a mixed bucket.
                if order == 2 and boost is not None:
                    k = k * (1 + boost[:, None, None].to(dtype))
                D = identity.diff(n=order, dim=0)
                A = A + k * (fps / 30.0) ** (2 * order) * (D.T @ (D * valid[:, order:, None]))
        self.matrix = torch.linalg.inv_ex(A, check_errors=False).inverse
        if key is not None and len(cache) < 34:
            cache[key] = self.matrix

    def apply(self, x):
        return self.matrix @ x.reshape(*self.valid.shape, -1)

    def pose(self, x):
        """Chordal quaternion mean after a continuous sign lift. Preserve a valid fallback near cancellation."""
        x = x.reshape(*self.valid.shape, -1)
        quat = x[..., 3:7]
        flip = (quat[:, 1:] * quat[:, :-1]).sum(-1, keepdim=True) < 0
        sign = torch.where(flip, -1.0, 1.0).to(x).cumprod(1)
        aligned = torch.cat((quat[:, :1], quat[:, 1:] * sign), 1)
        y = self.apply(torch.cat((x[..., :3], aligned, x[..., 7:]), -1))
        mag = y[..., 3:7].norm(dim=-1, keepdim=True)
        r = torch.where(mag > 1e-5, y[..., 3:7] / mag.clamp_min(1e-5), aligned)
        return torch.cat((y[..., :3], r, y[..., 7:]), -1).flatten(0, 1)


def contact_centers(points, depth, valid, fps, *, steady_grip=False):
    """Average per-link channels in object space over a bounded contact interval.

    Each link gets its own interval. Prefix sums keep memory linear in frames and
    link count. Distant contacts, padding and separate grasps never share a mean.
    """
    weight = ((depth + 0.022) / 0.016).clamp(0, 1) * valid[..., None]
    active = weight > 0
    t = torch.arange(points.shape[1], device=points.device)[None, :, None]
    radius = max(1, round(fps * (1.25 if steady_grip else 0.75)))
    lo = torch.where(active, -1, t).cummax(1).values + 1
    hi = torch.where(active, points.shape[1], t).flip(1).cummin(1).values.flip(1)
    lo = torch.maximum(lo, t - radius).clamp_max(points.shape[1])
    hi = torch.minimum(hi, t + radius + 1)
    # Cascaded box filters taper the effect of a point entering or leaving
    # the window. Reuse the original confidence and interval boundaries on
    # every pass so a release never becomes a bridge between two grasps.
    mean = points
    for _ in range(3 if steady_grip else 1):
        samples = torch.cat((mean * weight[..., None], weight[..., None]), -1)
        prefix = torch.nn.functional.pad(samples.cumsum(1), (0, 0, 0, 0, 1, 0))
        sums = prefix.gather(1, hi[..., None].expand_as(samples)) - prefix.gather(1, lo[..., None].expand_as(samples))
        filtered = sums[..., :-1] / sums[..., -1:].clamp_min(1.0e-5)
        mean = torch.where(active[..., None], filtered, points)
    return mean, weight


def contact_mask(enter, stay, valid):
    """Hysteresis, reset by release or padding."""
    valid = valid[..., None]
    t = torch.arange(valid.shape[1], device=enter.device).view(1, -1, 1)
    entry = torch.where(enter & stay & valid, t, -1).cummax(1).values
    release = torch.where(stay & valid, -1, t).cummax(1).values
    return entry > release


def stick_intervals(points, enter, stay, *, max_slide, valid):
    """Lock material witnesses for each interval. Re-anchor a slide after max_slide.

    An onset is remembered until the first release. After onset, an intentional
    displacement beyond max_slide follows the demonstrated sliding track.
    """
    active = contact_mask(enter, stay, valid)
    t = torch.arange(points.shape[1], device=points.device).view(1, -1, 1)
    onset = active & ~torch.nn.functional.pad(active[:, :-1], (0, 0, 1, 0))
    first = torch.where(onset, t, 0).cummax(1).values
    anchor = points.gather(1, first[..., None].expand_as(points))
    displacement = (points - anchor).norm(dim=-1, keepdim=True)
    mix = ((displacement - max_slide) / max_slide).clamp(0, 1)
    return torch.lerp(anchor, points, mix), active
