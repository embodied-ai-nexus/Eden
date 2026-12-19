"""Check benchmark measurements against prescribed motion in SI units."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.recipes.physics._benchmark_video import frames
from examples.recipes.physics.aero_benchmarks import CASES, DT, measure, paper, trajectory, turns


def release(case):
    mesh, _ = paper(case)
    time = DT * np.arange(201)
    vertices = np.repeat(mesh.vertices[None], len(time), axis=0)
    return dict(
        time=time,
        vertices=np.asarray(vertices),
        faces=mesh.faces,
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
    stats = measure("flutter", data)
    assert stats["release_ratio"] == pytest.approx(0.8)
    assert stats["net_pitch_deg"] == pytest.approx(angle)
    assert stats["regime"] == regime
    assert stats["drift_reversals"] == 1
    assert turns([0, 3, 1, 4, 1, 4]) == 2


def test_partial_and_invalid_runs():
    data = release("card")
    partial = {k: v if k == "faces" else v[:7] for k, v in data.items()}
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
