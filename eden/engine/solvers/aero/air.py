"""Periodic staggered-grid incompressible flow, batched over independent environments.

Each component sits on the low face of its cell. Divergence and gradient are negative
adjoints. The pressure Poisson solve uses the eigenvalues of their discrete product.
"""

import math

import torch

from eden.engine.solvers.aero.options import AeroOptions


class MACGrid:
    def __init__(self, options: AeroOptions, batch: int, *, device, dtype):
        if min(options.resolution) < 4:
            raise ValueError(f"AERO needs at least four cells per axis, got {options.resolution}")
        self.options = options
        self.dx = options.spacing
        self.cell_mass = options.density * self.dx**3
        self.velocity = (
            torch.tensor(options.wind, device=device, dtype=dtype)
            .view(1, 3, 1, 1, 1)
            .expand(batch, 3, *options.resolution)
            .contiguous()
        )
        frequencies = [
            (torch.fft.rfftfreq if i == 2 else torch.fft.fftfreq)(n, device=device, dtype=dtype)
            for i, n in enumerate(options.resolution)
        ]
        laplacian = sum(-4 * torch.sin(math.pi * k) ** 2 for k in torch.meshgrid(*frequencies, indexing="ij"))
        laplacian[0, 0, 0] = 1
        self.inverse = self.dx**2 / laplacian
        self.inverse[0, 0, 0] = 0

    def divergence(self, velocity):
        return sum(torch.roll(u, -1, i + 1) - u for i, u in enumerate(velocity.unbind(1))) / self.dx

    def project(self, velocity):
        """Orthogonal projection onto incompressible velocities, preserving the mean flow."""
        dims = (-3, -2, -1)
        rhs = torch.fft.rfftn(self.divergence(velocity), dim=dims)
        potential = torch.fft.irfftn(rhs * self.inverse, s=self.options.resolution, dim=dims)
        gradient = torch.stack([potential - torch.roll(potential, 1, i + 1) for i in range(3)], 1)
        return velocity - gradient / self.dx

    def advance(self, dt):
        """Conservative donor-cell transport and explicit diffusion with bounded CFL substeps."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"Expected positive finite air timestep, got {dt}")
        u = self.velocity
        nu = self.options.viscosity
        # Each environment owns its CFL clock. Completed rows must also skip
        # subsequent projections so their roundoff is independent of the batch.
        remaining = u.new_full((u.shape[0],), dt)
        for _ in range(self.options.max_subcycles):
            rate = (u.abs().amax(dim=(-3, -2, -1)).sum(1) + 6 * nu / self.dx) / self.dx
            if not torch.isfinite(rate).all():
                raise FloatingPointError("Nonfinite AERO velocity")
            h = torch.minimum(remaining, 0.85 / rate.clamp_min(1e-12))
            delta = torch.zeros_like(u)
            for j in range(3):
                # Flux through the high j-face of each component's staggered control volume.
                forward = torch.roll(u, -1, j + 2)
                speed = forward[:, j]
                advector = 0.5 * (speed[:, None] + torch.stack([torch.roll(speed, 1, i + 1) for i in range(3)], 1))
                flux = advector * torch.where(advector >= 0, u, forward) - (nu / self.dx) * (forward - u)
                delta += torch.roll(flux, 1, j + 2) - flux
            step = h[:, None, None, None, None]
            u = torch.where(step > 0, self.project(u + (step / self.dx) * delta), u)
            remaining -= h
            if not (remaining > 0).any():
                return u
        raise RuntimeError("AERO CFL subcycle budget exceeded. Reduce the scene timestep or increase max_subcycles.")
