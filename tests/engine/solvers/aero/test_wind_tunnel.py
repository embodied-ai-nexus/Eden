"""Fixed-plate reaction forces on independent periodic grids."""

import numpy as np
import pytest

from examples.recipes.physics.aero_wind_tunnel import DT, simulate


def test_wind_tunnel_force_balance():
    data = simulate("cpu", 4, 2.0, angles=(0, 25, -25))
    force = data["force"]
    np.testing.assert_allclose(force[:, 0], 0, atol=1e-10)
    assert force[-1, 1, 0] > 0 and force[-1, 1, 2] > 0
    np.testing.assert_allclose(force[:, 1], force[:, 2] * [1, 1, -1], atol=1e-9)
    # The plate receives the momentum removed from the driven air.
    mass = 1.2 * 1.2 * 0.4 * 0.4
    change = data["mean_velocity"][:, :1] - data["mean_velocity"]
    np.testing.assert_allclose(force * DT, mass * change, atol=1e-11)
    assert data["slip"].max() <= 1e-6
    assert data["divergence"].max() < 1e-10


def test_tunnel_replay():
    from examples.recipes.physics._aero_video import tracer_paths, tunnel_frame

    data = simulate("cpu", 2, 2.0)
    paths = tracer_paths(data)
    # Tracers on the zero-incidence grid follow the uniform ramp in +x.
    displacement = np.trapezoid(data["mean_velocity"][:, 0, 0], data["time"]) / data["dx"]
    np.testing.assert_allclose(paths[-1, 0, ..., 0] - paths[0, 0, ..., 0], displacement, atol=1e-8)
    assert tunnel_frame(data, paths, 2).size == (1920, 1080)


@pytest.mark.parametrize("model", ["car", "plane", "cow", "airplane", "dragon", "duck"])
def test_model_reaction_and_tracers(model):
    from examples.recipes.physics._aero_video import model_frame
    from examples.recipes.physics.aero_wind_tunnel import simulate_model

    data = simulate_model("cpu", 5, 2.0, model)
    np.testing.assert_allclose(np.linalg.norm(data["normals"], axis=1), 1)
    assert data["force"][-1, 0, 0] > 0
    assert data["slip"].max() < 1e-6
    assert data["divergence"].max() < 1e-10
    # Uniform driving supplies only x momentum. Check all three reaction components.
    target = np.zeros_like(data["mean_velocity"])
    target[:, 0, 0] = 1 - np.cos(np.pi * np.arange(6) / 40)
    mass = 1.2 * 0.96 * 0.56 * 0.4
    np.testing.assert_allclose(data["force"] * DT, mass * (target - data["mean_velocity"]), atol=1e-11)
    paths = data["tracers"]
    assert (paths[-1, 0, :, 0] > paths[-1, 1, :, 0]).all()
    assert model_frame(data, 5).size == (1920, 1080)


@pytest.mark.parametrize("model,extent", [("airplane", 0.43), ("dragon", 0.32), ("duck", 0.265)])
def test_genesis_mesh_and_texture(model, extent):
    from examples.recipes.physics._tunnel_models import tunnel_model

    points, normals, visual = tunnel_model(model, 0.01)
    triangles = visual["triangles"]
    assert visual["uv"].shape == (*triangles.shape[:2], 2)
    assert visual["texture"].shape[2] == 3
    assert np.ptp(visual["texture"]) > 0
    low, high = triangles.min((0, 1)), triangles.max((0, 1))
    np.testing.assert_allclose(low + high, 0, atol=1e-12)
    assert (high - low).max() == pytest.approx(extent)
    assert np.all((low - 1e-12 <= points) & (points <= high + 1e-12))
    assert points.shape == normals.shape
