"""Remeshed particle transport on staggered velocity lattices."""

import itertools

import torch
import torch.nn.functional as F

from eden.engine.solvers.aero.boundaries import limited_slope


class FaceParticles:
    """One scalar momentum carrier per active MAC face, reseeded each CFL step.

    Trace particles forward in the full vector field. Deposit their local affine
    velocity profiles with trilinear weights. Remeshing makes the projected grid
    the sole state, including across strong-solve retries and moving patches.
    """

    def __init__(self, grid):
        u = grid.velocity
        self.box = grid.box
        self.halo = 3 if grid.options.transport == "flowmap" else 2
        self.corners = u.new_tensor(list(itertools.product((0, 1), repeat=3)), dtype=torch.long)
        self.offsets = 0.5 * (1 - torch.eye(3, device=u.device, dtype=u.dtype))
        self.faces = []
        self.sizes = []
        self.open_edges = []
        self.extents = []
        for i in range(3):
            shape = self.component(u, i).shape[1:]
            self.sizes.append(self.corners.new_tensor(shape))
            self.extents.append(u.new_tensor(shape) + (2 * self.halo - 1 if self.box is None else -1))
            if self.box is not None:
                edge = torch.zeros(shape, device=u.device, dtype=torch.bool)
                for axis in range(3):
                    for side, k in enumerate((0, -1)):
                        if self.box.faces[2 * axis + side] == "open":
                            edge.select(axis, k).fill_(True)
                self.open_edges.append(edge)
            axes = [torch.arange(n, device=u.device, dtype=u.dtype) for n in shape]
            self.faces.append(torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(1, -1, 3))
        self.seeds = torch.cat([x + self.offsets[i] for i, x in enumerate(self.faces)], 1)
        self.counts = [x.size(1) for x in self.faces]

    def component(self, u, i):
        return u[:, i] if self.box is None else self.box.component(u, i)

    def sample(self, fields, points):
        components = []
        for i, field in enumerate(fields):
            # The periodic halo covers half-step traces from staggered faces.
            p = points - self.offsets[i] + (self.halo if self.box is None else 0)
            xyz = 2 * p / self.extents[i] - 1
            lookup = xyz.flip(-1).view(field.size(0), 1, 1, -1, 3)
            components.append(F.grid_sample(field, lookup, align_corners=True, padding_mode="border")[:, 0, 0, 0])
        return torch.stack(components, -1)

    def deposit(self, field, delta, i, diffusion):
        shape = field.shape[1:]
        b = field.size(0)
        slopes = []
        laplacian = torch.zeros_like(field)
        for axis in range(1, 4):
            lo = torch.roll(field, 1, axis)
            hi = torch.roll(field, -1, axis)
            if self.box is not None:
                lo.select(axis, 0).copy_(field.select(axis, 0))
                hi.select(axis, -1).copy_(field.select(axis, -1))
            backward = field - lo
            forward = hi - field
            slopes.append(limited_slope(backward, forward))
            laplacian += forward - backward
        gradients = torch.stack(slopes, -1).reshape(b, -1, 1, 3)
        # With half the limited slope, the affine terms cancel the leading
        # interpolation diffusion for a smooth translating profile.
        base = delta.floor()
        distance = base.unsqueeze(2) + self.corners - delta.unsqueeze(2)
        weights = (1 - distance.abs()).prod(-1)
        indices = (self.faces[i] + base).long().unsqueeze(2) + self.corners
        size = self.sizes[i]
        if self.box is None:
            indices = indices % size
        else:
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
            # Replace missing carrier volume at open faces with still air.
            # Count the missing mass once even on edges shared by open faces.
            result = torch.where(self.open_edges[i], result * mass.reshape_as(field).clamp_max(1), result)
        return result + diffusion * laplacian

    def transport(self, u, courant, nu_over_dx):
        fields = [self.component(u, i)[:, None] for i in range(3)]
        if self.box is None:
            fields = [F.pad(x, (self.halo,) * 6, mode="circular") for x in fields]
        start = self.seeds.expand(u.size(0), -1, -1)
        scale = courant.view(-1, 1, 1)
        mid = start + 0.5 * scale * self.sample(fields, start)
        delta = scale * self.sample(fields, mid)
        out = torch.zeros_like(u)
        for i, d in enumerate(delta.split(self.counts, 1)):
            self.component(out, i).copy_(self.deposit(self.component(u, i), d, i, courant[:, 0] * nu_over_dx))
        return out


class FlowMaps(FaceParticles):
    """Forward material maps from MAC seed locations with incremental momentum updates.

    Keep the accepted map immutable during prediction. The difference between
    the next input and the pre-projection deposit includes pressure, viscosity,
    and the accepted interface impulse. Pull it back to the particles.
    """

    def __init__(self, grid):
        super().__init__(grid)
        self.period = grid.options.map_steps
        u = grid.velocity
        self.state = (
            self.seeds.new_zeros((len(u), self.seeds.size(1), 3)),
            torch.zeros_like(u),
            torch.zeros_like(u),
            u.new_zeros(len(u)),
        )
        self.pending = None

    def reset(self, idx):
        self.pending = None
        for field in self.state:
            field[idx] = 0

    def shift(self, shift):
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

    def fields(self, u):
        fields = [self.component(u, i)[:, None] for i in range(3)]
        if self.box is None:
            fields = [F.pad(x, (3,) * 6, mode="circular") for x in fields]
        return fields

    def transport(self, u, courant, nu_over_dx):
        old, reference, last, age = self.pending
        continuing = (age > 0) & (age < self.period)
        displacement = torch.where(continuing[:, None, None], old, 0.0)
        points = self.seeds + displacement
        fields = self.fields(u)
        scale = courant.reshape(-1, 1, 1)
        mid = points + 0.5 * scale * self.sample(fields, points)
        traced = displacement + scale * self.sample(fields, mid)
        increments = self.fields(u - last)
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
        # Blend with freshly seeded carriers to fill holes and limit distortion.
        fresh = super().transport(u, courant, 0.0)
        mapped = torch.lerp(fresh, deposit, 0.5)
        if self.box is None:
            mapped = mapped + (u - mapped).mean((2, 3, 4), keepdim=True)
        active = scale[:, 0, 0] > 0
        self.pending = tuple(
            torch.where(active.view(-1, *([1] * (x.ndim - 1))), x, y)
            for x, y in zip((traced, carried, mapped, torch.where(continuing, age + 1, 1.0)), self.pending)
        )
        out = mapped.clone()
        for j in range(3):
            field = self.component(u, j)
            for axis in range(1, 4):
                lo, hi = field.roll(1, axis), field.roll(-1, axis)
                if self.box is not None:
                    lo.select(axis, 0).copy_(field.select(axis, 0))
                    hi.select(axis, -1).copy_(field.select(axis, -1))
                self.component(out, j).add_(courant[:, 0] * nu_over_dx * (lo + hi - 2 * field))
        return out
