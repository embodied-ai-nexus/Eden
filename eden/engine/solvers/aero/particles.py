"""Remeshed particle transport on staggered velocity lattices."""

import itertools
from typing import TYPE_CHECKING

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
            self.extents.append(u.new_tensor(shape) + (3 if self.box is None else -1))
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
            p = points - self.offsets[i] + (2 if self.box is None else 0)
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
            clamped = base.clamp(min=-size_f, max=size_f)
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
        if not isinstance(diffusion, (int, float)) or diffusion != 0:
            laplacian = torch.zeros_like(result)
            for axis in range(1, 4):
                lo, hi = self._neighbors(result, i, axis)
                laplacian += (hi - result) - (result - lo)
            result = result + diffusion * laplacian
        return result

    def transport(self, u: torch.Tensor, courant: torch.Tensor, nu_over_dx: float) -> torch.Tensor:
        fields = [self.component(u, i)[:, None] for i in range(3)]
        if self.box is None:
            fields = [F.pad(x, (2,) * 6, mode="circular") for x in fields]
        start = self.seeds.expand(u.size(0), -1, -1)
        scale = courant.view(-1, 1, 1)
        mid = start + 0.5 * scale * self.sample(fields, start)
        delta = scale * self.sample(fields, mid)
        diffusion: torch.Tensor | float = courant.view(-1, 1, 1, 1) * nu_over_dx if nu_over_dx else 0.0
        out = torch.zeros_like(u)
        for i, d in enumerate(delta.split(self.counts, 1)):
            self.component(out, i).copy_(self.deposit(self.component(u, i), d, i, diffusion))
        return out
