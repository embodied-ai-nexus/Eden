"""Wall exchange, periodic particle transport and affine remapping checks."""

import pytest
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import ShellMap, exchange
from eden.engine.solvers.aero.rigid import project_bodies


def test_centroid_work_moment_and_off_diagonal_mobility():
    vertices = torch.tensor([[[0.0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 1]]], dtype=torch.float64)
    faces = torch.tensor([[0, 1, 2], [2, 1, 3]])
    triangles = vertices[:, faces]
    a, b, c = triangles.unbind(2)
    n = torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a), dim=-1)
    inv = vertices.new_tensor([[0, 2, 3, 4]])
    shell = ShellMap(n, inv, faces)
    p = vertices.new_tensor([[0.1, -0.2]])
    v = vertices.new_tensor([[[1, 3, 2], [2, 4, 2], [3, 1, 5], [1, 1, 2]]])
    force = shell.impulse(p)
    face_force = n * p.unsqueeze(-1)
    torch.testing.assert_close((force * v).sum(), (shell.speed(v) * p).sum())
    torch.testing.assert_close(force.sum(1), face_force.sum(1))
    torch.testing.assert_close(
        torch.linalg.cross(vertices, force).sum(1), torch.linalg.cross(triangles.mean(2), face_force).sum(1)
    )
    eye = torch.eye(2, dtype=v.dtype)
    matrix = torch.stack([shell.mobility(row[None])[0] for row in eye])
    assert matrix[0, 1] > 0
    torch.testing.assert_close(matrix, matrix.T)
    torch.testing.assert_close(matrix.diag(), shell.diagonal[0])


@pytest.mark.parametrize("mixed", [False, True])
def test_centroid_projection(mixed):
    grid = MACGrid(
        AeroOptions(resolution=(10, 9, 8), origin=(0, 0, 0), spacing=0.1, tolerance=1e-10),
        1,
        device="cpu",
        dtype=torch.float64,
    )
    u = grid.velocity
    p = u.new_tensor([[[0.3, 0.4, 0.4], [0.6, 0.5, 0.4]]])
    n = u.new_tensor([[[0, 0, 1], [0, 0, 1]]])
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]])
    v = u.new_zeros(1, 4, 3)
    v[0, 1:, 2] = 0.5
    inv = u.new_tensor([[0.0, 1, 2, 3]])
    if mixed:
        blocks = [(u.new_ones(1, 1, 1), u.new_ones(1, 1, 1), u.new_zeros(1, 1))]
        air, projected, impulse, slip = project_bodies(
            grid, u, torch.cat((p[:, :1] + 0.1, p), 1), torch.cat((n[:, :1], n), 1), blocks, shell=(v, inv), faces=faces
        )
        w = projected[-1]
    else:
        air, w, impulse, slip = exchange(grid, u, p, v, n, inv, faces)
    assert slip.shape == (1, 2 + int(mixed))
    assert slip.abs().max() < 1e-10
    assert not w[0, 0].any()
    torch.testing.assert_close(w - v, impulse[:, -4:] * inv.unsqueeze(-1))
    torch.testing.assert_close(air.sum((2, 3, 4)) * grid.cell_mass, -impulse.sum(1), atol=1e-12, rtol=1e-8)


@pytest.mark.parametrize("boundary", [None, ("open",) * 6])
def test_particle_repeatability_and_partial_reset(boundary):
    opt = AeroOptions(resolution=(9, 8, 7), spacing=0.02, transport="particles", boundaries=boundary)
    g = MACGrid(opt, 2, device="cpu", dtype=torch.float64)
    g.velocity = g.project(
        torch.randn(g.velocity.shape, dtype=g.velocity.dtype, generator=torch.Generator().manual_seed(14))
    )
    g.velocity[0] *= 0.01
    start = g.velocity.clone()
    first = g.advance(0.004)
    torch.testing.assert_close(start, g.velocity)
    assert g.divergence(first).abs().max() < 1e-10
    g.reset([1])
    second = g.advance(0.004)
    torch.testing.assert_close(first[0], second[0], atol=1e-12, rtol=0)
    assert not second[1].any()


def test_open_corner_has_one_mass_deficit():
    grid = MACGrid(
        AeroOptions(resolution=(6, 6, 6), spacing=1, transport="particles", boundaries=("open",) * 6),
        1,
        device="cpu",
        dtype=torch.float64,
    )
    particles = grid.particles
    field = torch.ones_like(particles.component(grid.velocity, 0))
    delta = torch.full_like(particles.faces[0], 0.1)
    result = particles.deposit(field, delta, 0, 0.0)
    torch.testing.assert_close(result[0, 0, 0, 0], field.new_tensor(0.9**3))
    torch.testing.assert_close(result[0, 1:, 1:, 1:], field[0, 1:, 1:, 1:])


def test_periodic_particle_momentum_and_budget():
    grid = MACGrid(
        AeroOptions(resolution=(7, 8, 9), spacing=0.1, transport="particles", max_subcycles=2),
        2,
        device="cpu",
        dtype=torch.float64,
    )
    grid.velocity = grid.project(
        torch.randn(grid.velocity.shape, dtype=grid.velocity.dtype, generator=torch.Generator().manual_seed(23))
    )
    torch.testing.assert_close(grid.advance(0.002).sum((2, 3, 4)), grid.velocity.sum((2, 3, 4)))
    with pytest.raises(RuntimeError, match="CFL"):
        grid.advance(1.0)


@pytest.mark.parametrize("boundary", [None, ("open",) * 6])
@pytest.mark.parametrize("max_subcycles", [1, 4])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_particle_nonfinite_velocity_raises_cleanly(boundary, max_subcycles, bad):
    grid = MACGrid(
        AeroOptions(
            resolution=(6, 6, 6),
            spacing=0.05,
            transport="particles",
            boundaries=boundary,
            max_subcycles=max_subcycles,
        ),
        2,
        device="cpu",
        dtype=torch.float64,
    )
    grid.velocity[0, 0, 1, 1, 1] = bad
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        grid.advance(0.002)


def test_particles_and_centroid_float32():
    for boundaries, inlet in (
        (None, (0.0, 0.0, 0.0)),
        (("inlet", "open", "wall", "wall", "wall", "wall"), (0.5, 0.0, 0.0)),
    ):
        grid = MACGrid(
            AeroOptions(
                resolution=(8, 8, 8),
                spacing=0.05,
                origin=(0.0, 0.0, 0.0),
                transport="particles",
                boundaries=boundaries,
                inlet_velocity=inlet,
                tolerance=1e-5,
            ),
            2,
            device="cpu",
            dtype=torch.float32,
        )
        u = grid.advance(0.004)
        assert torch.isfinite(u).all()
        assert grid.divergence(u).abs().max() < 1e-5
    grid = MACGrid(
        AeroOptions(resolution=(8, 8, 8), origin=(0, 0, 0), spacing=0.1, tolerance=1e-5),
        1,
        device="cpu",
        dtype=torch.float32,
    )
    u = grid.velocity
    p = u.new_tensor([[[0.3, 0.4, 0.4], [0.5, 0.5, 0.4]]])
    n = u.new_tensor([[[0, 0, 1], [0, 0, 1]]])
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]])
    v = u.new_zeros(1, 4, 3)
    v[0, 1:, 2] = 0.5
    inv = u.new_tensor([[0.0, 1, 2, 3]])
    air, w, impulse, slip = exchange(grid, u, p, v, n, inv, faces)
    assert slip.abs().max() < 1e-5
    assert grid.divergence(air).abs().max() < 1e-5
    torch.testing.assert_close(w - v, impulse * inv.unsqueeze(-1), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "boundaries,inlet",
    [
        (None, (0.0, 0.0, 0.0)),
        (("inlet", "open", "open", "inlet", "inlet", "wall"), (1.1, -0.3, 0.2)),
        (("open", "inlet", "inlet", "wall", "open", "inlet"), (-0.8, 0.4, -0.5)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_triton_deposit_and_diffuse_match_torch(boundaries, inlet, dtype):
    from eden.engine.solvers.aero._triton import HAS_TRITON, triton_deposit, triton_diffuse

    if not (HAS_TRITON and torch.cuda.is_available()):
        pytest.skip("CUDA Triton required")
    opts = AeroOptions(
        resolution=(12, 10, 9),
        spacing=0.02,
        origin=(-0.12, -0.10, -0.09),
        boundaries=boundaries,
        inlet_velocity=inlet,
        wind=(0.3, -0.2, 0.1),
        viscosity=2e-3,
        transport="particles",
    )
    g_cuda = MACGrid(opts, 3, device="cuda", dtype=dtype)
    g_cpu = MACGrid(opts, 3, device="cpu", dtype=dtype)
    assert g_cuda.particles is not None and g_cpu.particles is not None
    gen = torch.Generator().manual_seed(77)
    u_cpu = torch.randn(g_cpu.velocity.shape, dtype=dtype, generator=gen)
    u_cuda = u_cpu.cuda()
    diff = torch.tensor([0.02, 0.05, 0.0], dtype=dtype)
    atol = 1e-12 if dtype == torch.float64 else 1e-5
    rtol = 1e-12 if dtype == torch.float64 else 1e-5
    for i in range(3):
        f_cpu = g_cpu.particles.component(u_cpu, i)
        f_cuda = g_cuda.particles.component(u_cuda, i)
        # Multi-cell positive and negative displacements exercise boundary exits and periodic wrap.
        delta_cpu = torch.randn((3, f_cpu[0].numel(), 3), dtype=dtype, generator=gen) * 2.2
        mass_ref, res_ref = g_cpu.particles._deposit_torch(f_cpu, delta_cpu, i)
        inlet_val = g_cuda.box.inlet[i] if g_cuda.box is not None else 0.0
        mass_tri, mom_tri = triton_deposit(
            f_cuda,
            delta_cpu.cuda(),
            periodic=g_cuda.box is None,
            inlet_flags=g_cuda.particles._inlet_flags,
            inlet_val=inlet_val,
        )
        res_tri = mom_tri / mass_tri.clamp_min(1e-12)
        torch.testing.assert_close(mass_tri.cpu(), mass_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(res_tri.cpu(), res_ref, atol=atol, rtol=rtol)
        diff_ref = g_cpu.particles._diffuse(res_ref, i, diff.view(-1, 1, 1, 1))
        diff_tri = triton_diffuse(
            res_tri,
            diff.cuda(),
            periodic=g_cuda.box is None,
            inlet_flags=g_cuda.particles._inlet_flags,
            inlet_val=inlet_val,
        )
        torch.testing.assert_close(diff_tri.cpu(), diff_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("transport", ["particles", "flowmap"])
@pytest.mark.parametrize("boundaries", [None, ("inlet", "open", "open", "wall", "wall", "open")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_triton_full_transport_matches_cpu(transport, boundaries, dtype):
    from eden.engine.solvers.aero._triton import HAS_TRITON

    if not (HAS_TRITON and torch.cuda.is_available()):
        pytest.skip("CUDA Triton required")
    inlet = (1.1, -0.3, 0.2) if boundaries is not None else (0.0, 0.0, 0.0)
    opts = AeroOptions(
        resolution=(12, 10, 9),
        spacing=0.05,
        origin=(-0.3, -0.25, -0.225),
        boundaries=boundaries,
        inlet_velocity=inlet,
        wind=(0.3, -0.2, 0.1),
        viscosity=2e-3,
        transport=transport,
    )
    g_cpu = MACGrid(opts, 3, device="cpu", dtype=dtype)
    g_cuda = MACGrid(opts, 3, device="cuda", dtype=dtype)
    gen = torch.Generator().manual_seed(99)
    u0 = g_cpu.project(torch.randn(g_cpu.velocity.shape, dtype=dtype, generator=gen) * 0.5)
    g_cpu.velocity.copy_(u0)
    g_cuda.velocity.copy_(u0.cuda())
    for _ in range(4):
        g_cpu.commit(g_cpu.advance(0.01))
        g_cuda.commit(g_cuda.advance(0.01))
    atol = 1e-11 if dtype == torch.float64 else 1e-4
    rtol = 1e-11 if dtype == torch.float64 else 1e-4
    torch.testing.assert_close(g_cuda.velocity.cpu(), g_cpu.velocity, atol=atol, rtol=rtol)


@pytest.mark.parametrize("boundaries", [None, ("open",) * 6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_triton_nonfinite_and_huge_finite_displacements_safe(boundaries, dtype):
    from eden.engine.solvers.aero._triton import HAS_TRITON, triton_deposit, triton_sample_scalar

    if not (HAS_TRITON and torch.cuda.is_available()):
        pytest.skip("CUDA Triton required")
    opts = AeroOptions(
        resolution=(8, 8, 8),
        spacing=0.05,
        origin=(0.0, 0.0, 0.0),
        boundaries=boundaries,
        transport="particles",
        max_subcycles=1,
    )
    g = MACGrid(opts, 2, device="cuda", dtype=dtype)
    assert g.particles is not None
    f = g.particles.component(g.velocity, 0)
    n = f[0].numel()
    # Huge finite displacements (> 2^23 in FP32) plus NaN/+-Inf must never trigger GPU illegal memory access.
    delta = torch.zeros((2, n, 3), device="cuda", dtype=dtype)
    delta[0, 0, :] = 1e10
    delta[0, 1, :] = -1e10
    delta[1, 0, :] = float("nan")
    delta[1, 1, :] = float("inf")
    mass, mom = triton_deposit(
        f,
        delta,
        periodic=boundaries is None,
        inlet_flags=g.particles._inlet_flags,
        inlet_val=0.0,
    )
    torch.cuda.synchronize()
    assert mass.shape == f.shape and mom.shape == f.shape
    with pytest.raises(ValueError, match="points shape"):
        triton_sample_scalar(f, torch.zeros((2, 3, 3), device="cuda", dtype=dtype), 0, periodic=boundaries is None)
    for bad in (float("nan"), float("inf")):
        g.reset(slice(None))
        g.velocity[0, 0, 1, 1, 1] = bad
        with pytest.raises(FloatingPointError, match="Nonfinite"):
            g.advance(0.002)
