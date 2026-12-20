"""Staggered-grid incompressible flow, batched over independent environments.

Each component sits on the low face of its cell. Divergence and gradient are negative
adjoints. The pressure Poisson solve uses the eigenvalues of their discrete product.
"""

import math

import torch

from eden.engine.solvers.aero.boundaries import OpenBox, limited_slope
from eden.engine.solvers.aero.octree import Octree
from eden.engine.solvers.aero.options import AeroOptions
from eden.engine.solvers.aero.particles import FaceParticles, FlowMaps
from eden.engine.solvers.aero.sources import source_fields


class MACGrid:
    def __init__(self, options: AeroOptions, batch: int, *, device, dtype):
        if min(options.resolution) < 4:
            raise ValueError(f"AERO needs at least four cells per axis, got {options.resolution}")
        self.options = options
        self.dx = options.spacing
        self.cell_mass = options.density * self.dx**3
        shape = tuple(n + int(options.boundaries is not None) for n in options.resolution)
        self.velocity = (
            torch.tensor(options.wind, device=device, dtype=dtype)
            .view(1, 3, 1, 1, 1)
            .expand(batch, 3, *shape)
            .contiguous()
        )
        self.box = OpenBox(options, self.velocity) if options.boundaries is not None else None
        self.particles = FaceParticles(self) if options.transport == "particles" else None
        self.maps = FlowMaps(self) if options.transport == "flowmap" else None
        if self.maps is not None:
            self.particles = self.maps
        self.tree = Octree(self) if options.octree_depth else None
        self.set_sources(options.sources)
        if self.box is not None:
            self.velocity = self.box.project(self.velocity, self.target_divergence)
            return
        frequencies = [
            (torch.fft.rfftfreq if i == 2 else torch.fft.fftfreq)(n, device=device, dtype=dtype)
            for i, n in enumerate(options.resolution)
        ]
        laplacian = sum(-4 * torch.sin(math.pi * k) ** 2 for k in torch.meshgrid(*frequencies, indexing="ij"))
        laplacian[0, 0, 0] = 1
        self.inverse = self.dx**2 / laplacian
        self.inverse[0, 0, 0] = 0

    def set_sources(self, sources):
        """Replace actuators for subsequent advances, including moving nozzles."""
        sources = tuple(sources)
        if sources and self.tree is not None:
            raise ValueError("Octree projection does not support sources.")
        if sources:
            self.rate, self.drive, self.target_divergence = source_fields(self.options, sources, self.velocity)
        else:
            self.rate = self.drive = None
            self.target_divergence = 0.0
        self.sources = sources

    def reset(self, idx):
        if self.maps is not None:
            self.maps.reset(idx)
        wind = self.velocity.new_tensor(self.options.wind).view(1, 3, 1, 1, 1)
        if self.box is not None:
            wind = self.box.project(wind, self.target_divergence)
        self.velocity[idx] = wind

    def divergence(self, velocity):
        if self.box is not None:
            return self.box.divergence(velocity)
        return sum(torch.roll(u, -1, i + 1) - u for i, u in enumerate(velocity.unbind(1))) / self.dx

    def project(self, velocity):
        """Linear projection of impulses. Prescribed velocities have zero increment."""
        if self.box is not None:
            return self.box.project(velocity)
        dims = (-3, -2, -1)
        rhs = torch.fft.rfftn(self.divergence(velocity), dim=dims)
        potential = torch.fft.irfftn(rhs * self.inverse, s=self.options.resolution, dim=dims)
        gradient = torch.stack([potential - torch.roll(potential, 1, i + 1) for i in range(3)], 1)
        return velocity - gradient / self.dx

    def commit(self, velocity):
        self.velocity.copy_(velocity)
        if self.maps is not None:
            for dst, src in zip(self.maps.state, self.maps.pending):
                dst.copy_(src)
            self.maps.pending = None

    def advance(self, dt, surfaces=()):
        """Momentum transport and explicit diffusion with bounded CFL substeps."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"Expected positive finite air timestep, got {dt}")
        u = self.velocity
        if self.tree is not None:
            self.tree.protect(self.options.origin, surfaces)
        if self.maps is not None:
            self.maps.pending = self.maps.state
        nu = self.options.viscosity
        # Each environment owns its CFL clock. Completed rows must also skip
        # subsequent projections so their roundoff is independent of the batch.
        high_order = self.options.transport == "muscl"
        remaining = u.new_full((u.shape[0],), dt)
        for _ in range(self.options.max_subcycles):
            rate = (u.abs().amax(dim=(-3, -2, -1)).sum(1) + 6 * nu / self.dx) / self.dx
            if not torch.isfinite(rate).all():
                raise FloatingPointError("Nonfinite AERO velocity")
            h = torch.minimum(
                remaining, (0.45 if high_order or self.particles is not None else 0.85) / rate.clamp_min(1e-12)
            )
            step = h[:, None, None, None, None]
            projected = self._stage(u, step, nu)
            if high_order:
                projected = self._stage(projected, step, nu, initial=u)
            u = torch.where(step > 0, projected, u)
            remaining -= h
            if not (remaining > 0).any():
                return u
        raise RuntimeError("AERO CFL subcycle budget exceeded. Reduce the scene timestep or increase max_subcycles.")

    def _stage(self, u, step, nu, initial=None):
        if self.particles is not None:
            trial = self.particles.transport(u, step / self.dx, nu / self.dx)
        else:
            delta = self.box.transport(u, nu) if self.box is not None else self._periodic_transport(u, nu)
            trial = u + (step / self.dx) * delta
        if self.rate is not None:
            trial = (trial + step * self.drive) / (1 + step * self.rate)
        if initial is not None:
            # Project the combination. Moving a jet can change the prescribed
            # divergence between steps, so the old velocity may violate it.
            trial = 0.5 * (initial + trial)
        if self.tree is not None:
            trial = self.tree.project(trial)
        return self.box.project(trial, self.target_divergence) if self.box is not None else self.project(trial)

    def _periodic_transport(self, u, nu):
        delta = torch.zeros_like(u)
        for j in range(3):
            # Flux through the high j-face of each component's staggered control volume.
            forward = torch.roll(u, -1, j + 2)
            speed = forward[:, j]
            advector = 0.5 * (speed[:, None] + torch.stack([torch.roll(speed, 1, i + 1) for i in range(3)], 1))
            diff = forward - u
            left, right = u, forward
            if self.options.transport == "muscl":
                slope = 0.5 * limited_slope(torch.roll(diff, 1, j + 2), diff)
                left = u + slope
                right = forward - torch.roll(slope, -1, j + 2)
            flux = advector * torch.where(advector >= 0, left, right) - (nu / self.dx) * diff
            delta += torch.roll(flux, 1, j + 2) - flux
        return delta
