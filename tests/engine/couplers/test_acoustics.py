"""Native Genesis rigid-link coupling tests for AcousticCoupler."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
import trimesh as tm
from scipy.spatial import Delaunay

from eden.engine.couplers import AcousticCoupler
from eden.engine.solvers.vibration import Asset, Region, drumhead

DT = 1 / 2000
RADIUS = 0.017


def _make_case(case, path):
    scene = tm.Scene()
    if case == "plate":
        grid = np.mgrid[-0.21:0.21:35j, -0.135:0.135:23j].reshape(2, -1).T
        mesh = tm.Trimesh(np.column_stack((grid, np.zeros(len(grid)))), Delaunay(grid).simplices, process=False)
        scene.add_geometry(mesh, geom_name="panel", node_name="panel")
        spec = Region("panel", rigidity=64.0, density=5.0)
    elif case == "gong":
        grid = drumhead(radius=0.205, rings=16)
        r = np.linalg.norm(grid.vertices, axis=1)
        z = 0.034 * (1 - (r / 0.205) ** 2) + 0.038 * np.exp(-((r / 0.054) ** 2))
        mesh = tm.Trimesh(np.column_stack((grid.vertices, z)), grid.faces, process=False)
        scene.add_geometry(mesh, geom_name="dome", node_name="dome")
        spec = Region("dome", rigidity=115.0, density=9.0)
    else:
        top = drumhead()
        mesh = tm.Trimesh(np.column_stack((top.vertices, np.zeros(len(top.vertices)))), top.faces, process=False)
        scene.add_geometry(mesh, geom_name="batter", node_name="batter")
        spec = Region("batter", tension=2400.0, density=0.35)
    scene.export(str(path))
    asset = Asset(path)
    (patch,) = asset.select(spec)
    return asset, patch


def _simulate_case(case, patch, steps, *, batch=1):
    import genesis as gs

    native = case == "plate"
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)), show_viewer=False)
    scene.options.profiling.show_FPS = False
    try:
        with TemporaryDirectory() as tmp:
            xml = Path(tmp) / "panel.xml"
            xml.write_text(
                '<mujoco><worldbody><body name="panel"><freejoint/>'
                '<geom type="box" pos="0 0 -.015" size=".21 .135 .015" mass=".7"/>'
                "</body></worldbody></mujoco>"
            )
            body = scene.add_entity(gs.morphs.MJCF(file=str(xml), align=False, default_armature=0.0))
            ball = scene.add_entity(
                gs.morphs.Sphere(
                    radius=RADIUS, pos=(0.057, -0.028, 0.145), contype=int(native), conaffinity=int(native)
                ),
                material=gs.materials.Rigid(rho=850.0),
            )
            scene.build(n_envs=batch)
        velocity = torch.zeros((batch, 6), device=gs.device, dtype=gs.tc_float)
        velocity[0, 2] = -0.62
        ball.set_dofs_velocity(velocity)
        link = body.links[0]
        binding = AcousticCoupler(patch, link, damping=0.003)
        idle = AcousticCoupler(patch, link, env=1) if batch > 1 else None
        accel, forces, coords, poses, centers, velocities = [], [], [], [], [], []
        for _ in range(steps):
            if native:
                scene.step()
                block = binding.contacts(other=ball)
                if idle:
                    idle.contacts(other=ball)
            else:
                block = binding.sphere(ball.links[0], RADIUS)
                if idle:
                    idle.sphere(ball.links[0], RADIUS)
                scene.step()
            origin, rotation = binding.pose()
            poses.append(np.column_stack([rotation, origin]))
            centers.append(ball.get_pos()[0].cpu().numpy().copy())
            velocities.append([body.get_vel(relative=False)[0, 2].item(), ball.get_vel()[0, 2].item()])
            accel.append(block.acceleration)
            forces.append(block.force)
            coords.append(block.coordinates)
        if idle and (idle.q.any() or ball.get_vel()[1].abs().max().item() > 1.0e-6):
            raise RuntimeError("The stationary environment received an impulse.")
        return {
            "force": np.concatenate(forces),
            "poses": np.array(poses),
            "centers": np.array(centers),
            "velocity": np.array(velocities),
            "q": np.vstack(coords),
            "stereo": patch.listen(np.vstack(accel)),
        }
    finally:
        scene.destroy()


def test_sphere_curved_edge_and_mass_compliance(tmp_path):
    """Two-way sphere contact must engage on curved interior edges and respect rigid mass compliance."""
    import genesis as gs

    _, patch = _make_case("gong", tmp_path / "gong.glb")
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


def test_sphere_ignores_open_boundary_overhang(tmp_path):
    """A sphere overhanging outside an open sub-patch boundary must not receive a phantom rim wrench."""
    import genesis as gs

    asset, _ = _make_case("plate", tmp_path / "plate.glb")
    part = asset.parts["panel"]
    right = part.vertices[:, 0] >= 0
    (patch,) = asset.select(Region("panel", vertices=right, rigidity=64.0, density=5.0))
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1 / 2000, substeps=1, gravity=(0.0, 0.0, 0.0)), show_viewer=False
    )
    scene.options.profiling.show_FPS = False
    try:
        xml = tmp_path / "panel.xml"
        xml.write_text(
            '<mujoco><worldbody><body name="panel"><geom type="box" size=".21 .135 .01" mass="1"/></body></worldbody></mujoco>'
        )
        body = scene.add_entity(gs.morphs.MJCF(file=str(xml), default_armature=0.0))
        # Hover over the unselected left half (x = -0.008), within radius of the x = 0 open boundary seam.
        ball = scene.add_entity(
            gs.morphs.Sphere(radius=0.017, pos=(-0.008, 0.0, 0.012), contype=0, conaffinity=0),
            material=gs.materials.Rigid(rho=850.0),
        )
        scene.build(n_envs=1)
        coupler = AcousticCoupler(patch, body.links[0])
        block = coupler.sphere(ball.links[0], 0.017)
        assert not block.force.any()
        assert not block.coordinates.any()
    finally:
        scene.destroy()


def test_coupler_back_side_nonparallel_contacts_and_validation(tmp_path):
    """Verify back-side rejection, None-contact safety, n_envs=0 coupling, and constructor checks."""
    import genesis as gs

    _, patch = _make_case("plate", tmp_path / "plate.glb")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1 / 2000, substeps=1, gravity=(0.0, 0.0, 0.0)), show_viewer=False
    )
    scene.options.profiling.show_FPS = False
    try:
        xml = tmp_path / "panel.xml"
        xml.write_text(
            '<mujoco><worldbody><body name="panel"><geom type="box" pos="0 0 -0.015" size=".21 .135 .015" mass="1"/>'
            "</body></worldbody></mujoco>"
        )
        body = scene.add_entity(gs.morphs.MJCF(file=str(xml), default_armature=0.0))
        # Sphere placed behind the resting plate (z = -0.010, plate top at z = 0 with +Z normal).
        back_ball = scene.add_entity(
            gs.morphs.Sphere(radius=0.017, pos=(0.0, 0.0, -0.010), contype=0, conaffinity=0),
            material=gs.materials.Rigid(rho=850.0),
        )
        # Native colliding sphere starting just above the plate moving downward.
        hit_ball = scene.add_entity(
            gs.morphs.Sphere(radius=0.017, pos=(0.05, 0.0, 0.019), contype=1, conaffinity=1),
            material=gs.materials.Rigid(rho=850.0),
        )
        with pytest.raises(RuntimeError, match="Build"):
            AcousticCoupler(patch, body.links[0])
        with pytest.raises(TypeError, match="Patch"):
            AcousticCoupler("not-a-patch", body.links[0])  # type: ignore[arg-type]

        scene.build(n_envs=0)
        with pytest.raises(ValueError, match="environment"):
            AcousticCoupler(patch, body.links[0], env=1)

        coupler = AcousticCoupler(patch, body.links[0], damping=0.003)
        # Before the first step, get_contacts() returns None; contacts() must step cleanly with zero drive.
        pre = coupler.contacts(other=hit_ball)
        assert not pre.force.any() and not pre.coordinates.any()

        # Sphere behind the resting plate must be rejected (no suction through the patch).
        back = coupler.sphere(back_ball.links[0], 0.017)
        assert not back.force.any() and not back.coordinates.any()

        # Drive hit_ball into the plate natively in a non-parallel (n_envs=0) scene and verify contacts().
        vel = torch.zeros(6, device=gs.device, dtype=gs.tc_float)
        vel[2] = -0.8
        hit_ball.set_dofs_velocity(vel)
        peak = 0.0
        for _ in range(25):
            scene.step()
            blk = coupler.contacts(other=hit_ball)
            peak = max(peak, float(np.abs(blk.force).max()))
        assert peak > 0.1
        assert np.abs(coupler.q).max() > 0.0
    finally:
        scene.destroy()


def test_sphere_smooth_normal_broadphase_and_argument_guards(tmp_path):
    """Verify curved penetration smooth normal, modal-energy broadphase, and argument validation."""
    import genesis as gs

    _, patch = _make_case("gong", tmp_path / "gong.glb")

    # Non-integral dt * 48000 and substeps != 1 validation.
    bad_scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.0007, substeps=2, gravity=(0.0, 0.0, 0.0)), show_viewer=False
    )
    bad_scene.options.profiling.show_FPS = False
    try:
        xml = tmp_path / "base.xml"
        xml.write_text(
            '<mujoco><worldbody><body name="base"><geom type="box" size=".2 .2 .01" mass="1"/></body></worldbody></mujoco>'
        )
        bad_body = bad_scene.add_entity(gs.morphs.MJCF(file=str(xml), default_armature=0.0))
        bad_scene.build(n_envs=1)
        with pytest.raises(ValueError, match="48 kHz"):
            AcousticCoupler(patch, bad_body.links[0])
    finally:
        bad_scene.destroy()

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1 / 2000, substeps=2, gravity=(0.0, 0.0, 0.0)), show_viewer=False
    )
    scene.options.profiling.show_FPS = False
    try:
        xml = tmp_path / "base2.xml"
        xml.write_text(
            '<mujoco><worldbody><body name="base"><geom type="box" size=".2 .2 .01" mass="1"/></body></worldbody></mujoco>'
        )
        body = scene.add_entity(gs.morphs.MJCF(file=str(xml), default_armature=0.0))
        apex_z = float(patch.mesh.vertices[:, 2].max())
        radius = 0.017
        # Place sphere center 0.5 mm BELOW rest apex (signed < 0) while dome is deflected down by 2 mm (u_curr < signed).
        pen_ball = scene.add_entity(
            gs.morphs.Sphere(radius=radius, pos=(0.0, 0.0, apex_z - 0.0005), contype=0, conaffinity=0),
            material=gs.materials.Rigid(rho=850.0),
        )
        # Place hovering sphere 0.3 mm above rest apex for modal-energy broadphase check.
        hover_ball = scene.add_entity(
            gs.morphs.Sphere(radius=radius, pos=(0.0, 0.0, apex_z + radius + 0.0003), contype=0, conaffinity=0),
            material=gs.materials.Rigid(rho=850.0),
        )
        scene.build(n_envs=1)
        coupler = AcousticCoupler(patch, body.links[0], damping=0.003)

        # substeps != 1 rejected by contacts(); invalid tip/loss/offset rejected by sphere().
        with pytest.raises(ValueError, match="substeps=1"):
            coupler.contacts()
        with pytest.raises(ValueError, match="different tip"):
            coupler.sphere(body.links[0], radius)
        with pytest.raises(ValueError, match="loss"):
            coupler.sphere(pen_ball.links[0], radius, loss=-0.1)
        with pytest.raises(ValueError, match="offset"):
            coupler.sphere(pen_ball.links[0], radius, offset=(0.0, 0.0))

        # 1. Curved penetration (signed < 0, u_curr < signed): smooth normal avoids the ~0.20 rad tilted-face kick.
        _, _, w = patch.project([0.0, 0.0, apex_z])
        coupler.q[:] = -0.002 * w / float(w @ w)
        blk = coupler.sphere(pen_ball.links[0], radius)
        scene.step()
        assert blk.force.min() < -0.1
        vel = pen_ball.get_vel()[0].cpu().numpy()
        assert vel[2] > 0.0 and np.linalg.norm(vel[:2]) < 0.01 * vel[2]

        # 2. Modal-energy broadphase: q @ w == 0 and v @ w == 0 at step start, yet two opposing modes
        # interfere constructively mid-step and must engage the hovering sphere rather than being culled.
        coupler.reset()
        active = np.flatnonzero(np.abs(w) > 1.0e-3)
        m0, m1 = int(active[0]), int(active[1])
        # Choose opposite displacements so w[m0]*q[m0] + w[m1]*q[m1] == 0, v == 0; different frequencies beat mid-step.
        amp = 0.001
        coupler.q[m0] = amp / w[m0]
        coupler.q[m1] = -amp / w[m1]
        assert abs(float(w @ coupler.q)) < 1.0e-12 and abs(float(w @ coupler.v)) < 1.0e-12
        hit = coupler.sphere(hover_ball.links[0], radius)
        assert hit.force.min() < 0.0
    finally:
        scene.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native Genesis GPU regression")
@pytest.mark.parametrize("case", ["plate", "drum", "gong"])
def test_native_impact_and_idle_environment(case, tmp_path):
    _, patch = _make_case(case, tmp_path / f"{case}.glb")
    data = _simulate_case(case, patch, 530, batch=2)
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
