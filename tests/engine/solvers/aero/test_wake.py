"""Advection of a translating Taylor-Green vortex and staggered-grid invariants."""

import math

import pytest
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.air import MACGrid


def vortex_error(method, device="cpu"):
    # A two-dimensional Euler solution extruded along z. Evaluate each
    # component at its own MAC locations after a quarter-period of drift.
    n = 32
    grid = MACGrid(
        AeroOptions(resolution=(n, n, 4), spacing=1 / n, viscosity=0, transport=method),
        1,
        device=device,
        dtype=torch.float64,
    )
    x = torch.arange(n, device=device, dtype=torch.float64)[:, None, None] / n
    y = x.transpose(0, 1)

    def exact(t):
        k = 2 * math.pi
        field = torch.zeros_like(grid.velocity)
        field[:, 0] = 1 + 0.25 * torch.sin(k * (x - t)) * torch.cos(k * (y + 0.5 / n))
        field[:, 1] = -0.25 * torch.cos(k * (x - t + 0.5 / n)) * torch.sin(k * y)
        return field

    grid.velocity.copy_(exact(0))
    for _ in range(32):
        grid.velocity = grid.advance(1 / 128)
    reference = exact(0.25)
    wake = reference - reference.mean((2, 3, 4), keepdim=True)
    u = grid.velocity
    torch.testing.assert_close(u.mean((2, 3, 4)), reference.mean((2, 3, 4)), atol=1e-12, rtol=0)
    assert grid.divergence(u).abs().max() < 1e-10
    return ((u - reference).norm() / wake.norm()).item(), (
        (u - u.mean((2, 3, 4), keepdim=True)).square().sum() / wake.square().sum()
    ).item()


def test_vortex_transport():
    low, _ = vortex_error("donor")
    high, energy = vortex_error("muscl")
    assert high < low / 3
    assert 0.97 < energy <= 1.001


@pytest.mark.parametrize("boundaries", [None, ("open",) * 6])
def test_muscl_clocks_and_projection(boundaries):
    opts = AeroOptions(resolution=(8, 9, 10), spacing=0.02, boundaries=boundaries, transport="muscl")
    grid = MACGrid(opts, 2, device="cpu", dtype=torch.float64)
    grid.velocity = grid.project(
        torch.randn(grid.velocity.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    )
    grid.velocity[0] *= 0.05
    grid.velocity[1] *= 2
    single = MACGrid(opts, 1, device="cpu", dtype=torch.float64)
    single.velocity.copy_(grid.velocity[:1])
    result = grid.advance(0.005)
    torch.testing.assert_close(result[:1], single.advance(0.005), atol=1e-12, rtol=0)
    assert grid.divergence(result).abs().max() < 1e-10
