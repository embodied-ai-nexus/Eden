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
        self.corners = u.new_tensor(list(itertools.product((0, 1), repeat=3)), dtype=torch.long)
        self.offsets = 0.5 * (1 - torch.eye(3, device=u.device, dtype=u.dtype))
        self.faces = []
        self.sizes = []
        self.open_edges = []
        self.extents = []
        for i in range(3):
            shape = self.component(u, i).shape[1:]
            self.sizes.append(self.corners.new_tensor(shape))
            self.extents.append(u.new_tensor(shape) + (3 if self.box is None else -1))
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
            p = points - self.offsets[i] + (2 if self.box is None else 0)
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
            fields = [F.pad(x, (2,) * 6, mode="circular") for x in fields]
        start = self.seeds.expand(u.size(0), -1, -1)
        scale = courant.view(-1, 1, 1)
        mid = start + 0.5 * scale * self.sample(fields, start)
        delta = scale * self.sample(fields, mid)
        out = torch.zeros_like(u)
        for i, d in enumerate(delta.split(self.counts, 1)):
            self.component(out, i).copy_(self.deposit(self.component(u, i), d, i, courant[:, 0] * nu_over_dx))
        return out
