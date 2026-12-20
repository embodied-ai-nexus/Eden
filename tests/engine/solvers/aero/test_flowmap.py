"""History, adaptive topology and coarse/fine flux regression tests."""

import pytest
import torch

from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.options import AeroOptions


def grid(batch=1, **kwargs):
    opts = dict(resolution=(16, 16, 16), spacing=1.0, transport="flowmap", viscosity=0.0)
    opts.update(kwargs)
    return MACGrid(AeroOptions(**opts), batch, device="cpu", dtype=torch.float64)


def test_forward_map_commit_retry_shift_and_rebase():
    g = grid(wind=(1, 0, 0), boundaries=("open",) * 6)
    predicted = g.advance(0.1)
    assert not g.maps.state[-1].any()
    torch.testing.assert_close(predicted, g.advance(0.1))
    g.commit(predicted)
    displacement = g.maps.state[0].clone()
    torch.testing.assert_close(displacement[..., 0], torch.full_like(displacement[..., 0], 0.1))
    g.advance(0.1)
    torch.testing.assert_close(g.maps.state[0], displacement)
    assert g.maps.pending[0][..., 0].mean() > 0.15
    g.maps.shift((1, 0, 0))
    assert not g.maps.state[0][:, -1].any()
    assert g.maps.state[0][0, 0, 0] > 0.09
    for expected in (2, 3, 1):
        g.commit(g.advance(0.1))
        assert g.maps.state[-1].item() == expected


def test_independent_clocks_and_partial_reset():
    g = grid(2, resolution=(8, 9, 10))
    other = grid(resolution=(8, 9, 10))
    g.velocity.normal_(generator=torch.Generator().manual_seed(4))
    g.velocity = g.project(g.velocity)
    g.velocity[1] *= 8
    other.velocity.copy_(g.velocity[:1])
    for i in range(4):
        if i == 2:
            g.reset([1])
        g.commit(g.advance(0.06))
        other.commit(other.advance(0.06))
        torch.testing.assert_close(g.velocity[:1], other.velocity, atol=1e-12, rtol=0)
        if i >= 2:
            assert not g.velocity[1].any()


def test_octree_rebuild_balance_and_flux():
    g = grid(2, octree_depth=3, boundaries=("open",) * 6)
    u = g.velocity
    u[0, 0, 4, 4, 4] = 1
    w = g.tree.partition(u)
    assert set(w[0].unique().tolist()) >= {1, 2, 4}
    assert w[1].min() == 8
    for axis in range(3):
        assert w[0].double().log2().diff(dim=axis).abs().max() <= 1
    out = g.tree.project(u)
    assert g.tree.counts[1] == 8 and 8 < g.tree.counts[0] < 16**3
    div = g.divergence(out)[0]
    for size in (1, 2, 4, 8):
        mask = w[0] == size
        totals = torch.nn.functional.avg_pool3d((div * mask)[None], size, size)
        assert totals.abs().max() < 2e-6
    assert g.divergence(g.advance(0.1)).abs().max() < 1e-10
    assert g.tree.partition(torch.zeros_like(u)).min() == 8


def test_fully_refined_pressure_matches_mac_on_odd_box():
    g = grid(resolution=(9, 10, 11), octree_depth=3, boundaries=("wall",) + ("open",) * 5)
    u = g.velocity.normal_(generator=torch.Generator().manual_seed(5))
    projected = g.tree.project(u)
    assert g.tree.counts == [990]
    torch.testing.assert_close(projected, g.project(u), atol=1e-5, rtol=1e-5)


def test_tree_requires_open_box():
    with pytest.raises(ValueError, match="finite"):
        grid(octree_depth=1)


def test_uniform_flow_and_hanging_face_conservation():
    g = grid(octree_depth=3, boundaries=("open",) * 6, wind=(0.2, -0.3, 0.5))
    u = torch.where(g.box.free, g.velocity, 0)
    torch.testing.assert_close(g.tree.project(u), u)
    assert g.tree.counts == [8]
    u[0, 1, 6, 7, 8] += 0.3
    projected = g.tree.project(u)
    for axis in range(3):
        component = g.box.component(projected, axis)
        net = component.select(axis + 1, -1).sum() - component.select(axis + 1, 0).sum()
        assert net.isfinite()
    assert abs(g.divergence(projected).sum()) < 1e-5


def test_quiet_interface_stays_refined_and_tracks_body():
    g = grid(2, octree_depth=3, boundaries=("open",) * 6, origin=(0, 0, 0))
    positions = g.velocity.new_tensor([[[2.0, 2, 2]], [[14.0, 14, 14]]])
    g.advance(0.01, (positions,))
    w = g.tree.partition(g.velocity)
    assert (w[0, :6, :6, :6] == 1).all()
    assert w[1, 0, 0, 0] > 1
    assert w[0, -1, -1, -1] > 1
    assert w[1, -1, -1, -1] == 1
    g.advance(0.01)
    assert g.tree.counts == [8, 8]
