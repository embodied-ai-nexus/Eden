"""Check benchmark measurements against prescribed motion in SI units."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.recipes.physics._benchmark_video import frames
from examples.recipes.physics.aero_benchmarks import CASES, DT, RELEASE_DT, layers, measure, paper, trajectory, turns


def release(case):
    mesh, _ = paper(case)
    time = DT * np.arange(201)
    vertices = np.repeat(mesh.vertices[None], len(time), axis=0)
    return dict(
        time=time,
        vertices=np.asarray(vertices),
        faces=mesh.faces,
        density=0.08 * layers(mesh.vertices, mesh.faces, np.deg2rad(5))
        if case == "plane"
        else np.ones(len(mesh.faces)),
        velocity=np.zeros_like(vertices),
        contact=time > 0.25,
    )


@pytest.mark.parametrize("case", CASES)
def test_release_and_render(case):
    data = release(case)
    center, _ = trajectory(data)
    np.testing.assert_allclose(center[0], [0, 0, {"plane": 0.9375, "landing": 0.2}.get(case, 1.5)], atol=1e-10)
    assert next(frames(case, data)).size == (1920, 1080)


def test_glide_and_landing():
    plane = release("plane")
    assert measure("plane", plane)["glide_ratio"] is None
    plane["vertices"] += plane["time"][:, None, None] * [3, 4, -2]
    assert measure("plane", plane)["glide_ratio"] == pytest.approx(2.5)
    assert measure("plane", plane)["peak_pitch_deg"] == pytest.approx(5.0)
    plane["vertices"][1:] = plane["vertices"][1:] @ Rotation.from_euler("y", -20, degrees=True).as_matrix().T
    assert measure("plane", plane)["peak_pitch_deg"] == pytest.approx(25.0)
    landing = release("landing")
    assert measure("landing", landing)["first_contact_s"] == pytest.approx(0.25 + DT)
    landing["contact"][:] = False
    assert measure("landing", landing)["first_contact_s"] is None


@pytest.mark.parametrize(("angle", "regime"), [(240, "tumble"), (0, "flutter")])
def test_card_measurements(angle, regime):
    data = release("flutter")
    t = data["time"]
    pitch = angle * 2 * t + 8 * np.sin(8 * np.pi * t)
    r = Rotation.from_euler("y", -pitch[:, None], degrees=True).as_matrix()
    data["vertices"] = data["vertices"] @ r.transpose(0, 2, 1)
    data["velocity"][:, :, 2] = (-9.81 * t * 0.8)[:, None]
    data["velocity"][:, :, 0] = np.where(t < 0.2, 0.1, -0.1)[:, None]
    data["velocity"][20, :, 0] = -0.009
    assert measure("flutter", data)["release_ratio"] is None
    data["release_time"] = np.arange(11) * RELEASE_DT
    data["release_velocity"] = data["release_time"][:, None] * [0, 0, -9.81 * 0.9]
    data["release_residuals"] = np.zeros(10)
    stats = measure("flutter", data)
    assert stats["release_ratio"] == pytest.approx(0.9)
    assert stats["release_time_s"] == pytest.approx(0.05 / 103)
    assert stats["speed_ratio_50ms"] == pytest.approx(0.8)
    assert stats["net_pitch_deg"] == pytest.approx(angle)
    assert stats["regime"] == regime
    assert stats["drift_reversals"] == 1
    for key in ("time", "velocity", "vertices", "contact"):
        data[key] = data[key][::2]
    assert measure("flutter", data) == stats
    assert turns([0, 3, 1, 4, 1, 4]) == 2


def test_partial_and_invalid_runs():
    data = release("card")
    partial = {k: v if k in ("faces", "density") else v[:7] for k, v in data.items()}
    stats = measure("card", partial)
    assert stats["release_ratio"] is None and stats["regime"] is None
    assert stats["eden_minus_string"] == {}
    data["vertices"][-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        measure("card", data)


def test_longer_flight_preserves_string_window():
    data = release("flutter")
    t = DT * np.arange(321)
    pitch = np.maximum(0, t - 0.5) * 700
    data["vertices"] = data["vertices"][:1] @ Rotation.from_euler(
        "y", -pitch[:, None], degrees=True
    ).as_matrix().transpose(0, 2, 1)
    data["velocity"] = np.zeros_like(data["vertices"])
    data["time"] = t
    stats = measure("flutter", data)
    assert stats["regime"] == "transient"
    assert stats["extended"]["regime"] == "tumble"


def test_follow_preserves_world_samples_without_wrapping():
    import torch

    from eden.engine.solvers.aero import AeroOptions
    from eden.engine.solvers.aero.air import MACGrid
    from examples.recipes.physics.aero_benchmarks import follow

    air = AeroOptions(origin=(0, 0, 0), resolution=(8, 8, 8), spacing=0.01, boundaries=("open",) * 6)
    grid = MACGrid(air, 1, device="cpu", dtype=torch.float64)
    # A closed circulation through four cells is already divergence free.
    grid.velocity[0, 0, 4, 3, 4] = 1
    grid.velocity[0, 0, 4, 4, 4] = -1
    grid.velocity[0, 1, 4, 4, 4] = 1
    grid.velocity[0, 1, 3, 4, 4] = -1
    assert not grid.divergence(grid.velocity).any()
    start = grid.velocity.clone()
    follow(grid, np.array([0.05, 0.02, 0.06]))
    np.testing.assert_allclose(grid.options.origin, [0.01, -0.02, 0.02])
    torch.testing.assert_close(grid.velocity, torch.roll(start, (-1, 2, -2), dims=(2, 3, 4)))
    follow(grid, np.array([0.12, 0.02, 0.06]))
    assert not grid.velocity.any()


def test_folded_wings_have_mirrored_non_degenerate_panels():
    mesh, _ = paper("plane")
    chord = mesh.vertices @ [np.cos(np.deg2rad(5)), 0, np.sin(np.deg2rad(5))]
    assert -chord.min() + 0.9375 * np.sin(np.deg2rad(5)) == pytest.approx(0.142419, abs=0.00015)
    assert np.ptp(chord) == pytest.approx(0.297)
    assert np.ptp(mesh.vertices[:, 1]) == pytest.approx(0.174546, abs=1e-6)
    assert mesh.area_faces @ release("plane")["density"] == pytest.approx(0.0049896)
    assert mesh.euler_number == 1
    assert mesh.is_winding_consistent
    assert mesh.area_faces.min() > 0
    # Every wing triangle must have a reflected partner across the keel.
    centers = mesh.triangles_center
    reflected = centers * [1, -1, 1]
    assert np.linalg.norm(centers[:, None] - reflected, axis=2).min(axis=1).max() < 1e-10


def test_vertex_contact_rule_detects_a_crossing_corner():
    from eden.engine.solvers.mochi.contact import TRIANGLE_QUADRATURES
    from eden.engine.solvers.mochi.soft import build_soft_samples

    xyz = np.array([[0.0, 0.0, -0.0002], [1.0, 0.0, 0.001], [0.0, 1.0, 0.001]])
    face = np.array([[0, 1, 2]])
    indices, bary, weight = build_soft_samples(xyz, face, *TRIANGLE_QUADRATURES["vertex"])
    points = (xyz[indices] * bary[..., None]).sum(1)
    np.testing.assert_allclose(points, xyz)
    assert points[:, 2].min() < 0
    area = np.linalg.norm(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])) / 2
    np.testing.assert_allclose(weight, np.full(3, area / 3))
    interior, _ = TRIANGLE_QUADRATURES["P1Q3"]
    assert (interior @ xyz[:, 2]).min() > 0


def test_substep_drift_and_scored_window():
    data = release("card")
    data["drift"] = np.full(400, 0.015)
    data["drift"][1] = -0.02
    assert measure("card", data)["drift_reversals"] == 2
