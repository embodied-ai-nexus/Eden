"""Immersed free-slip boundaries. Interpolation and impulse spreading are exact transposes."""

import itertools

import torch


class Interface:
    def __init__(self, grid, points, normals):
        options = grid.options
        self.shape = grid.velocity.shape
        origin = points.new_tensor(options.origin)
        offsets = 0.5 * (1 - torch.eye(3, device=points.device, dtype=points.dtype))
        coord = ((points - origin) / grid.dx)[:, :, None, :] - offsets
        if options.interface_kernel == "peskin3":
            # Three-point immersed-boundary delta. Both the first moment and
            # the sum of squared weights are independent of the grid phase.
            base = coord.round()
            corners = points.new_tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.long)
            offset = coord - base
            root = (1 - 3 * offset.square()).sqrt().unsqueeze(-2)
            distance = (offset.unsqueeze(-2) - corners).abs()
            weights = torch.where(corners == 0, (1 + root) / 3, (5 - 3 * distance - root) / 6).prod(-1)
        else:
            base = coord.floor()
            frac = (coord - base).unsqueeze(-2)
            corners = points.new_tensor(list(itertools.product((0, 1), repeat=3)), dtype=torch.long)
            weights = torch.where(corners.bool(), frac, 1 - frac).prod(-1)
        self.weights = (weights * normals.unsqueeze(-1)).transpose(1, 2)
        ijk = base.long().unsqueeze(-2) + corners
        size = corners.new_tensor(options.resolution)
        if grid.box is None:
            ijk = ijk % size
        else:
            local = (points - origin) / grid.dx
            if ((local < 0) | (local > size)).any():
                raise ValueError("AERO boundary samples must stay inside the bounded air grid.")
            last = size - 1 + torch.eye(3, device=points.device, dtype=torch.long)
            ijk = torch.minimum(ijk.clamp_min(0), last[:, None, :])
        _, ny, nz = self.shape[-3:]
        i, j, k = ijk.unbind(-1)
        self.idx = ((i * ny + j) * nz + k).transpose(1, 2).flatten(2)

    def sample(self, u):
        samples = u.flatten(2).gather(2, self.idx).view_as(self.weights)
        return (samples * self.weights).sum((1, 3))

    def spread(self, impulse):
        values = (self.weights * impulse[:, None, :, None]).flatten(2)
        return values.new_zeros(self.shape).flatten(2).scatter_add_(2, self.idx, values).view(self.shape)


class ShellMap:
    """Barycentric normal speed B and its work-conjugate impulse B^T."""

    def __init__(self, normals, inverse_mass, faces=None):
        self.normals = normals
        self.inverse_mass = inverse_mass
        self.faces = faces
        self.diagonal = inverse_mass if faces is None else inverse_mass[:, faces].sum(-1) / 9

    def speed(self, v):
        if self.faces is not None:
            v = v[:, self.faces].mean(2)
        return (v * self.normals).sum(-1)

    def impulse(self, x):
        traction = x.unsqueeze(-1) * self.normals
        if self.faces is None:
            return traction
        result = traction.new_zeros((*self.inverse_mass.shape, 3))
        for corner in self.faces.T:
            result.index_add_(1, corner, traction, alpha=1 / 3)
        return result

    def mobility(self, x):
        if self.faces is None:
            return self.inverse_mass * x
        return self.speed(self.inverse_mass.unsqueeze(-1) * self.impulse(x))


def exchange(grid, air, points, velocity, normals, inverse_mass, faces=None):
    """Solve (B M^-1 B^T + J P J^T / m_air) lambda = J u - B v."""
    shell = ShellMap(normals, inverse_mass, faces)
    updated, x, sampled = project_interface(
        grid, air, points, normals, shell.speed(velocity), shell.diagonal, shell.mobility
    )
    impulse = shell.impulse(x)
    projected = velocity + inverse_mass.unsqueeze(-1) * impulse
    return updated, projected, impulse, sampled - shell.speed(projected)


def project_interface(grid, air, points, normals, normal_speed, mobility_diagonal, mobility):
    """Solve for normal impulses. Mobility maps impulses into changes of boundary speed."""
    mapping = Interface(grid, points, normals)
    rhs = mapping.sample(air) - normal_speed
    diagonal = mobility_diagonal + mapping.weights.square().sum((1, 3)) / grid.cell_mass

    def fluid(x):
        return grid.project(mapping.spread(x)) / grid.cell_mass

    x = torch.zeros_like(rhs)
    r = rhs
    z = r / diagonal
    p = z
    rz = (r * z).sum(-1, keepdim=True)
    # Re-evaluating the true slip from projected velocities adds roundoff.
    tol = grid.options.tolerance * (0.5 if grid.options.coupling == "strong" else 1.0)
    for iteration in range(grid.options.iterations):
        active = r.abs().amax(1, keepdim=True) > tol
        if iteration % 4 == 0 and not active.any():
            break
        ap = mobility(p) + mapping.sample(fluid(p))
        denom = (p * ap).sum(-1, keepdim=True)
        alpha = torch.where(active, rz / denom.clamp_min(torch.finfo(r.dtype).tiny), 0)
        x = x + alpha * p
        r = r - alpha * ap
        z = r / diagonal
        new = (r * z).sum(-1, keepdim=True)
        p = z + torch.where(active, new / rz.clamp_min(torch.finfo(r.dtype).tiny), 0) * p
        rz = new
    updated = air - fluid(x)
    return updated, x, mapping.sample(updated)
