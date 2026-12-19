"""Immersed free-slip boundaries. Interpolation and impulse spreading are exact transposes."""

import torch


class Interface:
    def __init__(self, grid, points, normals):
        self.shape = grid.velocity.shape
        coord = ((points - grid._origin) / grid.dx)[:, :, None, :] - grid._offsets
        base = torch.nan_to_num(coord.floor(), nan=0.0, posinf=0.0, neginf=0.0)
        frac = (coord - base).unsqueeze(-2)
        weights = torch.where(grid._corners_bool, frac, 1 - frac).prod(-1)
        self.weights = (weights * normals.unsqueeze(-1)).transpose(1, 2)
        ijk = base.long().unsqueeze(-2) + grid._corners
        if grid.box is None:
            ijk = ijk % grid._resolution
        else:
            local = (points - grid._origin) / grid.dx
            if ((local < 0) | (local > grid._resolution)).any():
                raise ValueError("AERO boundary samples must stay inside the bounded air grid.")
            ijk = torch.minimum(ijk.clamp_min(0), grid._last[:, None, :])
        _, ny, nz = self.shape[-3:]
        i, j, k = ijk.unbind(-1)
        self.idx = ((i * ny + j) * nz + k).transpose(1, 2).flatten(2)

    def sample(self, u):
        samples = u.flatten(2).gather(2, self.idx).view_as(self.weights)
        return (samples * self.weights).sum((1, 3))

    def spread(self, impulse):
        values = (self.weights * impulse[:, None, :, None]).flatten(2)
        return values.new_zeros(self.shape).flatten(2).scatter_add_(2, self.idx, values).view(self.shape)


def exchange(grid, air, points, velocity, normals, inverse_mass):
    """Project predicted velocities together in the mass metric, one scalar constraint per vertex.

    Solve (M_shell^-1 + J P J^T / m_air) lambda = J u - n.v with batched PCG.
    A fixed vertex has zero mobility. Its reaction belongs to the external support.
    """
    normal_speed = (velocity * normals).sum(-1)
    updated, x, sampled = project_interface(
        grid, air, points, normals, normal_speed, inverse_mass, lambda p: inverse_mass * p
    )
    impulse = x.unsqueeze(-1) * normals
    projected = velocity + inverse_mass.unsqueeze(-1) * impulse
    slip = sampled - (projected * normals).sum(-1)
    return updated, projected, impulse, slip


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
    tol = grid.options.tolerance
    check_interval = grid.options.check_interval
    for iteration in range(grid.options.iterations):
        active = r.abs().amax(1, keepdim=True) > tol
        if check_interval and iteration % check_interval == 0 and not active.any():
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
