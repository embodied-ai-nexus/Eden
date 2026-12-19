"""Fixed-plate reaction forces on independent periodic grids."""

import numpy as np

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
