"""Native Genesis rigid-link coupling tests for AcousticCoupler."""

import numpy as np
import pytest
import torch

from eden.engine.couplers import AcousticCoupler
from examples.recipes.physics.vibrating_asset import load, make_asset, simulate


def test_sphere_curved_edge_and_mass_compliance(tmp_path):
    """Two-way sphere contact must engage on curved interior edges and respect rigid mass compliance."""
    import genesis as gs

    path = tmp_path / "gong.glb"
    make_asset("gong", path)
    _, patch = load("gong", path)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1 / 2000, substeps=1, gravity=(0.0, 0.0, 0.0)), show_viewer=False
    )
    scene.options.profiling.show_FPS = False
    try:
        xml = tmp_path / "base.xml"
        xml.write_text(
            '<mujoco><worldbody><body name="base"><geom type="box" size=".2 .2 .01" mass="1"/></body></worldbody></mujoco>'
        )
        body = scene.add_entity(gs.morphs.MJCF(file=str(xml), default_armature=0.0))
        apex_z = float(patch.mesh.vertices[:, 2].max())
        radius = 0.017
        # Drop straight onto the central apex vertex (shared by 6 sloped faces -> bisector normal != any single face normal).
        ball = scene.add_entity(
            gs.morphs.Sphere(radius=radius, pos=(0.0, 0.0, apex_z + radius + 0.001), contype=0, conaffinity=0),
            material=gs.materials.Rigid(rho=850.0),
        )
        scene.build(n_envs=1)
        vel = torch.zeros((1, 6), device=gs.device, dtype=gs.tc_float)
        vel[0, 2] = -0.62
        ball.set_dofs_velocity(vel)
        coupler = AcousticCoupler(patch, body.links[0], damping=0.003)
        forces = []
        for _ in range(120):
            block = coupler.sphere(ball.links[0], radius)
            scene.step()
            forces.append(block.force)
        total = np.concatenate(forces)
        assert total.min() < -0.1
        # Rebound speed must not exceed incident speed (energy-dissipative impact).
        rebound_vz = ball.get_vel()[0, 2].item()
        assert 0.0 < rebound_vz < 0.62
    finally:
        scene.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native Genesis GPU regression")
@pytest.mark.parametrize("case", ["plate", "drum", "gong"])
def test_native_impact_and_idle_environment(case, tmp_path):
    path = tmp_path / f"{case}.glb"
    make_asset(case, path)
    _, patch = load(case, path)
    data = simulate(case, patch, 530, batch=2)
    f = data["force"]
    assert not f[:6000].any() and f.min() < -0.1
    assert np.isfinite(data["q"]).all() and abs(data["stereo"]).max() > 0
    body, ball = data["velocity"][-1]
    assert body < 0 and ball > -0.62
    assert np.linalg.norm(data["poses"][-1, :, :3] - np.eye(3)) > 1e-5
    if case == "gong":
        # A sloping surface sends the tip sideways.
        assert np.linalg.norm(data["centers"][-1, :2] - data["centers"][0, :2]) > 0.005
    if case == "drum":
        mass = 850.0 * 4 * np.pi * 0.017**3 / 3
        assert ball > 0
        assert mass * (ball + 0.62) == pytest.approx(-f.sum() / 48000, rel=0.01)
        assert 0.7 * body == pytest.approx(f.sum() / 48000, rel=0.01)
