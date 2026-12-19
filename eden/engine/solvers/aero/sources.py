"""Regularized disk actuators. Fans exchange momentum only, ports also exchange volume."""

import math

import torch


def source_fields(options, sources, like):
    dx = options.spacing
    size = options.resolution
    rate = torch.zeros_like(like[:1])
    drive = torch.zeros_like(rate)
    divergence = like.new_zeros(size)
    coords = [torch.arange(n, device=like.device, dtype=like.dtype) * dx + a for n, a in zip(size, options.origin)]
    for source in sources:
        if options.boundaries is None and source.kind != "fan":
            raise ValueError("Jets and suction require an open face.")
        if source.radius < dx:
            raise ValueError("Resolve the actuator radius with at least one grid cell.")
        axis = [v / math.hypot(*source.direction) for v in source.direction]
        for x, a, n in zip(source.center, options.origin, size):
            if not a <= x < a + n * dx:
                raise ValueError("Air source center outside grid.")

        def disk(face, source=source, axis=axis):
            d = []
            for i, c in enumerate(coords):
                x = c + (0 if i == face else dx / 2) - source.center[i]
                if options.boundaries is None:
                    length = dx * size[i]
                    x = x - length * torch.round(x / length)
                d.append(x)
            offsets = torch.meshgrid(*d, indexing="ij")
            axial = sum(x * t for x, t in zip(offsets, axis))
            r2 = (sum(x.square() for x in offsets) - axial.square()).clamp_min(0)
            return torch.exp(-0.5 * (axial / dx) ** 2 - 2 * (r2 / source.radius**2) ** 2)

        if source.kind == "fan":
            for i in range(3):
                k = disk(i) * source.speed / dx
                region = (slice(None), i, *(slice(n) for n in size))
                rate[region] += k
                drive[region] += k * (source.speed * axis[i])
        else:
            weights = disk(None)
            flow = math.pi * source.radius**2 * source.speed
            volume = flow * weights / (weights.sum() * dx**3)
            divergence += volume if source.kind == "jet" else -volume
            # Jets inject directed momentum. Suction removes the local
            # momentum carried by the withdrawn volume.
            for i in range(3):
                padded = torch.cat((volume.narrow(i, 0, 1), volume, volume.narrow(i, -1, 1)), i)
                k = (padded.narrow(i, 0, size[i] + 1) + padded.narrow(i, 1, size[i] + 1)) / 2
                region = (slice(None), i, *(slice(n + int(i == j)) for j, n in enumerate(size)))
                if source.kind == "jet":
                    drive[region] += k * (source.speed * axis[i])
                else:
                    rate[region] += k
    return rate, drive, divergence
