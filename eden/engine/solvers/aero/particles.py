"""Remeshed particle transport on staggered velocity lattices."""

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from eden.engine.solvers.aero.boundaries import limited_slope

if TYPE_CHECKING:
    from eden.engine.solvers.aero.air import MACGrid


class FaceParticles:
    """One scalar momentum carrier per active MAC face, reseeded each CFL step.

    Trace particles forward in the full vector field. Deposit their local affine
    velocity profiles with trilinear weights. Remeshing makes the projected grid
    the sole state, including across strong-solve retries and moving patches.
    """

    def __init__(self, grid: "MACGrid") -> None:
        u = grid.velocity
        self.box = grid.box
        self.halo = 3 if grid.options.transport == "flowmap" else 2
        self.corners = u.new_tensor(list(itertools.product((0, 1), repeat=3)), dtype=torch.long)
        self.offsets = 0.5 * (1 - torch.eye(3, device=u.device, dtype=u.dtype))
        self.faces: list[torch.Tensor] = []
        self.sizes: list[torch.Tensor] = []
        self.sizes_float: list[torch.Tensor] = []
        self.inflow_masks: list[torch.Tensor] = []
        self.inflow_values: list[torch.Tensor] = []
        self.extents: list[torch.Tensor] = []
        for i in range(3):
            shape = self.component(u, i).shape[1:]
            size = self.corners.new_tensor(shape)
            self.sizes.append(size)
            self.sizes_float.append(size.to(u.dtype))
            self.extents.append(u.new_tensor(shape) + (2 * self.halo - 1 if self.box is None else -1))
            if self.box is not None:
                mask = torch.zeros(shape, device=u.device, dtype=torch.bool)
                value = torch.zeros(shape, device=u.device, dtype=u.dtype)
                # Open faces draw ambient wind; prescribed inlets override at shared corners.
                for kind, fill in (("open", self.box.wind[i]), ("inlet", self.box.inlet[i])):
                    for axis in range(3):
                        for side, k in enumerate((0, -1)):
                            if self.box.faces[2 * axis + side] == kind:
                                mask.select(axis, k).fill_(True)
                                value.select(axis, k).fill_(fill)
                self.inflow_masks.append(mask)
                self.inflow_values.append(value)
            axes = [torch.arange(n, device=u.device, dtype=u.dtype) for n in shape]
            self.faces.append(torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(1, -1, 3))
        self.seeds = torch.cat([x + self.offsets[i] for i, x in enumerate(self.faces)], 1)
        self.counts = [x.size(1) for x in self.faces]

    def component(self, u: torch.Tensor, i: int) -> torch.Tensor:
        return u[:, i] if self.box is None else self.box.component(u, i)

    def _neighbors(self, field: torch.Tensor, i: int, axis: int) -> tuple[torch.Tensor, torch.Tensor]:
        lo = torch.roll(field, 1, axis)
        hi = torch.roll(field, -1, axis)
        if self.box is not None:
            j = axis - 1
            if self.box.faces[2 * j] == "inlet":
                lo.select(axis, 0).fill_(self.box.inlet[i])
            else:
                lo.select(axis, 0).copy_(field.select(axis, 0))
            if self.box.faces[2 * j + 1] == "inlet":
                hi.select(axis, -1).fill_(self.box.inlet[i])
            else:
                hi.select(axis, -1).copy_(field.select(axis, -1))
        return lo, hi

    def sample(self, fields: list[torch.Tensor], points: torch.Tensor) -> torch.Tensor:
        components = []
        for i, field in enumerate(fields):
            # The periodic halo covers half-step traces from staggered faces.
            p = points - self.offsets[i] + (self.halo if self.box is None else 0)
            xyz = 2 * p / self.extents[i] - 1
            lookup = xyz.flip(-1).view(field.size(0), 1, 1, -1, 3)
            components.append(F.grid_sample(field, lookup, align_corners=True, padding_mode="border")[:, 0, 0, 0])
        return torch.stack(components, -1)

    def deposit(
        self, field: torch.Tensor, delta: torch.Tensor, i: int, diffusion: torch.Tensor | float
    ) -> torch.Tensor:
        shape = field.shape[1:]
        b = field.size(0)
        slopes = []
        for axis in range(1, 4):
            lo, hi = self._neighbors(field, i, axis)
            slopes.append(limited_slope(field - lo, hi - field))
        gradients = torch.stack(slopes, -1).reshape(b, -1, 1, 3)
        # With half the limited slope, the affine terms cancel the leading
        # interpolation diffusion for a smooth translating profile.
        # Guard float->int64 conversion so nonfinite velocities cannot produce
        # undefined or out-of-range scatter_add_ indices before the caller raises.
        base = torch.nan_to_num(delta.floor(), nan=0.0, posinf=0.0, neginf=0.0)
        distance = base.unsqueeze(2) + self.corners - delta.unsqueeze(2)
        weights = (1 - distance.abs()).prod(-1)
        size = self.sizes[i]
        size_f = self.sizes_float[i]
        if self.box is None:
            wrapped = torch.remainder(base, size_f)
            indices = (self.faces[i] + wrapped).long().unsqueeze(2) + self.corners
            indices = indices % size
        else:
            clamped = base.clamp(min=-size_f - 1, max=size_f)
            indices = (self.faces[i] + clamped).long().unsqueeze(2) + self.corners
            weights = weights * ((indices >= 0) & (indices < size)).all(-1)
            indices = torch.minimum(indices.clamp_min(0), size - 1)
        x, y, z = indices.unbind(-1)
        idx = ((x * shape[1] + y) * shape[2] + z).flatten(1)
        values = field.reshape(b, -1, 1) + 0.5 * (gradients * distance).sum(-1)
        mass = field.new_zeros((b, field[0].numel())).scatter_add_(1, idx, weights.flatten(1))
        momentum = torch.zeros_like(mass).scatter_add_(1, idx, (weights * values).flatten(1))
        result = (momentum / mass.clamp_min(1e-12)).reshape_as(field)
        if self.box is None:
            result = result + (field - result).mean((1, 2, 3), keepdim=True)
        else:
            # Replace missing carrier volume at open/inlet faces with ambient wind or
            # prescribed inlet velocity, counting the mass deficit once per face.
            kept = mass.reshape_as(field).clamp_max(1)
            blended = result * kept + self.inflow_values[i] * (1 - kept)
            result = torch.where(self.inflow_masks[i], blended, result)
        return self._diffuse(result, i, diffusion)

    def _diffuse(self, field: torch.Tensor, i: int, diffusion: torch.Tensor | float) -> torch.Tensor:
        if isinstance(diffusion, (int, float)) and diffusion == 0:
            return field
        laplacian = torch.zeros_like(field)
        for axis in range(1, 4):
            lo, hi = self._neighbors(field, i, axis)
            laplacian += (hi - field) - (field - lo)
        return field + diffusion * laplacian

    def _fields(self, u: torch.Tensor) -> list[torch.Tensor]:
        fields = [self.component(u, i)[:, None] for i in range(3)]
        if self.box is None:
            fields = [F.pad(x, (self.halo,) * 6, mode="circular") for x in fields]
        return fields

    def _advect(
        self, u: torch.Tensor, fields: list[torch.Tensor], courant: torch.Tensor, nu_over_dx: float
    ) -> torch.Tensor:
        start = self.seeds.expand(u.size(0), -1, -1)
        scale = courant.view(-1, 1, 1)
        mid = start + 0.5 * scale * self.sample(fields, start)
        delta = scale * self.sample(fields, mid)
        diffusion: torch.Tensor | float = courant.view(-1, 1, 1, 1) * nu_over_dx if nu_over_dx else 0.0
        out = torch.zeros_like(u)
        for i, d in enumerate(delta.split(self.counts, 1)):
            self.component(out, i).copy_(self.deposit(self.component(u, i), d, i, diffusion))
        return out

    def transport(self, u: torch.Tensor, courant: torch.Tensor, nu_over_dx: float) -> torch.Tensor:
        return self._advect(u, self._fields(u), courant, nu_over_dx)


class FlowMaps(FaceParticles):
    """Forward material maps from MAC seed locations with incremental momentum updates.

    Keep the accepted map immutable during prediction. The difference between
    the next input and the pre-projection deposit includes pressure, viscosity,
    and the accepted interface impulse. Pull it back to the particles.
    """

    def __init__(self, grid: "MACGrid") -> None:
        super().__init__(grid)
        self.period = grid.options.map_steps
        u = grid.velocity
        self.state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
            self.seeds.new_zeros((len(u), self.seeds.size(1), 3)),
            torch.zeros_like(u),
            torch.zeros_like(u),
            u.new_zeros(len(u)),
        )
        self.pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def reset(self, idx: object) -> None:
        self.pending = None
        for field in self.state:
            field[idx] = 0

    def shift(self, shift: Sequence[int] | np.ndarray) -> None:
        self.pending = None
        if not any(shift):
            return
        # Reindex reference lattice and particle histories in the moving window.
        disp, reference, last, _age = self.state
        for j, d in enumerate(disp.split(self.counts, 1)):
            shape = self.component(last, j).shape
            for field in (d.view(*shape, 3), self.component(reference, j), self.component(last, j)):
                for axis, s in enumerate(shift, 1):
                    if s:
                        field.copy_(field.roll(-int(s), axis))
                        n = min(abs(int(s)), field.size(axis))
                        field.narrow(axis, field.size(axis) - n if s > 0 else 0, n).zero_()

    def transport(self, u: torch.Tensor, courant: torch.Tensor, nu_over_dx: float) -> torch.Tensor:
        assert self.pending is not None
        old, reference, last, age = self.pending
        continuing = (age > 0) & (age < self.period)
        displacement = torch.where(continuing[:, None, None], old, 0.0)
        points = self.seeds + displacement
        fields = self._fields(u)
        scale = courant.reshape(-1, 1, 1)
        mid = points + 0.5 * scale * self.sample(fields, points)
        traced = displacement + scale * self.sample(fields, mid)
        increments = self._fields(u - last)
        carried = torch.zeros_like(u)
        deposit = torch.zeros_like(u)
        for j, (pos, delta) in enumerate(zip(points.split(self.counts, 1), traced.split(self.counts, 1))):
            v = self.component(u, j)
            p = pos - self.offsets[j] + (self.halo if self.box is None else 0)
            lookup = (2 * p / self.extents[j] - 1).flip(-1).view(len(u), 1, 1, -1, 3)
            change = F.grid_sample(increments[j], lookup, align_corners=True, padding_mode="border").reshape_as(v)
            value = torch.where(continuing[:, None, None, None], self.component(reference, j) + change, v)
            self.component(carried, j).copy_(value)
            self.component(deposit, j).copy_(self.deposit(value, delta, j, 0.0))
        del increments, points, mid
        # Blend with freshly seeded carriers to fill holes and limit distortion.
        fresh = self._advect(u, fields, courant, 0.0)
        del fields
        mapped = torch.lerp(fresh, deposit, 0.5)
        if self.box is None:
            mapped = mapped + (u - mapped).mean((2, 3, 4), keepdim=True)
        active = scale[:, 0, 0] > 0
        next_state = (traced, carried, mapped, torch.where(continuing, age + 1, 1.0))
        self.pending = (
            torch.where(active.view(-1, 1, 1), next_state[0], self.pending[0]),
            torch.where(active.view(-1, 1, 1, 1, 1), next_state[1], self.pending[1]),
            torch.where(active.view(-1, 1, 1, 1, 1), next_state[2], self.pending[2]),
            torch.where(active, next_state[3], self.pending[3]),
        )
        if not nu_over_dx:
            return mapped
        diffusion = courant.view(-1, 1, 1, 1) * nu_over_dx
        out = torch.zeros_like(mapped)
        for j in range(3):
            self.component(out, j).copy_(self._diffuse(self.component(mapped, j), j, diffusion))
        return out
