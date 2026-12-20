"""A moving 2:1 refinement patch for a shell flying in quiescent, open air."""

import numpy as np
import torch
from torch.nn import functional as F

from eden.engine.solvers.aero.air import MACGrid


def _copy_overlap(grid, source, destination, shift, *, interior=False):
    """Copy coincident faces into an already initialized field, without wrap."""
    for j in range(3):
        src = grid.box.component(source, j)
        dst = grid.box.component(destination, j)
        for axis, delta in enumerate(shift, 1):
            margin = int(interior and axis == j + 1)
            start = max(-int(delta), margin)
            stop = dst.size(axis) - max(int(delta), margin)
            src = src.narrow(axis, start + int(delta), stop - start)
            dst = dst.narrow(axis, start, stop - start)
        dst.copy_(src)


class MovingPatch:
    """Track one body with a fine MAC box inside a co-moving coarse box.

    Call sync after advancing the fine grid by dt, including all shell impulses.
    The fine grid stays authoritative inside the patch. The coarse grid retains
    outgoing vorticity and supplies incoming faces as the patch moves. Each
    level has its own pressure projection, not a composite pressure solve.
    """

    def __init__(self, fine):
        opt = fine.options
        if fine.velocity.size(0) != 1 or opt.boundaries != ("open",) * 6 or fine.sources or any(opt.wind):
            raise ValueError("MovingPatch needs one environment with six open faces, zero wind and no sources.")
        if any(n % 4 or n < 8 for n in opt.resolution):
            raise ValueError(f"MovingPatch needs at least 8 cells and multiples of 4 per axis, got {opt.resolution}.")
        self.fine = fine
        self.size = np.asarray(opt.resolution)
        self.pad = self.size // 4
        origin = np.asarray(opt.origin) - self.pad * 2 * fine.dx
        coarse = opt.model_copy(update={"spacing": 2 * fine.dx, "origin": tuple(origin)})
        self.coarse = MACGrid(coarse, 1, device=fine.velocity.device, dtype=fine.velocity.dtype)
        self.coords = []
        for j in range(3):
            # grid_sample expects normalized coordinates in z,y,x order.
            axes = []
            for i, n in enumerate(self.size):
                count = int(n) + (i == j)
                x = torch.arange(count, device=fine.velocity.device, dtype=fine.velocity.dtype)
                idx = self.pad[i] + 0.5 * x - (0 if i == j else 0.25)
                axes.append(2 * idx / (count - 1) - 1)
            self.coords.append(torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], -1)[None])
        self.coarse.velocity = self._restrict(self.coarse.velocity)

    def _restrict(self, outer):
        # Average four coplanar fine faces per coarse face. The discrete
        # divergence in each covered coarse cell is the fine volume average.
        result = outer.clone()
        for j in range(3):
            src = self.fine.box.component(self.fine.velocity, j).movedim(j + 1, 1)
            averaged = F.avg_pool2d(src[:, ::2], 2)
            dst = self.coarse.box.component(result, j)
            for axis, (start, n) in enumerate(zip(self.pad, self.size)):
                dst = dst.narrow(axis + 1, int(start), int(n // 2) + (axis == j))
            dst.movedim(j + 1, 1).copy_(averaged)
        return self.coarse.project(result)

    def _prolong(self, outer):
        incoming = torch.zeros_like(self.fine.velocity)
        for j, coords in enumerate(self.coords):
            field = self.coarse.box.component(outer, j)
            self.fine.box.component(incoming, j).copy_(F.grid_sample(field[:, None], coords, align_corners=True)[:, 0])
        return incoming

    @torch.no_grad()
    def sync(self, center, dt):
        fine, coarse = self.fine, self.coarse
        if fine.sources:
            raise ValueError("MovingPatch does not support moving sources.")
        offset = (np.asarray(center) - fine.options.origin) / fine.dx - self.size / 2
        shift = np.rint(offset / 2).astype(int)
        if np.any(np.abs(shift) * 2 >= self.size):
            raise ValueError("Air windows do not overlap. Synchronize the patch more often.")
        outer = self._restrict(coarse.advance(dt))
        if shift.any():
            moved = torch.zeros_like(outer)
            _copy_overlap(coarse, outer, moved, shift)
            outer = coarse.project(moved)
        incoming = self._prolong(outer)
        # Leave outer normal faces at their coarse-grid values even when
        # stationary, then remove the interpolation divergence.
        _copy_overlap(fine, fine.velocity, incoming, 2 * shift, interior=True)
        fine.velocity.copy_(fine.project(incoming))
        coarse.commit(outer)
        if not shift.any():
            return
        for level in (fine, coarse):
            if level.maps is not None:
                level.maps.shift(shift if level is coarse else 2 * shift)
            level.options = level.options.model_copy(update={"origin": tuple(level.options.origin + shift * coarse.dx)})
