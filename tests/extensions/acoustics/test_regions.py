"""Mesh-region selection, physical normalization and native Genesis impulse checks."""

import numpy as np
import pytest
import torch
import trimesh as tm
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from eden.extensions.acoustics import Asset, Region, RigidVibration
from examples.recipes.physics.vibrating_asset import load, make_asset, simulate


def test_transformed_instances_and_filters(tmp_path):
    base = tm.creation.icosphere(subdivisions=2)
    base.visual = TextureVisuals(material=PBRMaterial(name="Brass"))
    scene = tm.Scene()
    scene.add_geometry(base, geom_name="metal", node_name="bell_A")
    scene.graph.update(frame_to="bell_B", geometry="metal", matrix=tm.transformations.translation_matrix([3, 0, 0]))
    path = tmp_path / "pair.glb"
    scene.export(str(path))
    asset = Asset(path, scale=0.1)
    regions = asset.select(Region(node="bell_*", material="Brass", tension=100.0, count=6))
    assert len(regions) == 2
    for patch in regions:
        expected = 0.3 if patch.name == "bell_B" else 0.0
        assert patch.mesh.centroid[0] == pytest.approx(expected, abs=1e-7)
        np.testing.assert_allclose(patch.vectors.T @ (patch.mass[:, None] * patch.vectors), np.eye(6), atol=1e-8)
    with pytest.raises(ValueError, match="No triangles"):
        asset.select(Region(node="bell_*", material="Plastic", rigidity=1.0))


def test_masks_pins_and_scaling(tmp_path):
    path = tmp_path / "plate.glb"
    make_asset("plate", path)
    asset, plate = load("plate", path)
    part = asset.parts["panel"]
    right = part.vertices[:, 0] >= 0
    mask = right[part.faces].all(1)
    specs = [
        {"vertices": right},
        {"faces": mask},
        {"bounds": ((0.0, -0.2, -0.01), (0.3, 0.2, 0.01))},
    ]
    for selector in specs:
        (patch,) = asset.select(Region("panel", rigidity=64.0, density=5.0, **selector))
        np.testing.assert_array_equal(patch.face_ids, np.flatnonzero(mask))
        moving = patch.deform(part.vertices, np.ones_like(patch.frequency))
        np.testing.assert_array_equal(moving[~right], part.vertices[~right])
        assert np.any(moving[right] != part.vertices[right])
    (pinned,) = asset.select(Region("panel", tension=100.0, pins=~right))
    assert not pinned.vectors[pinned.weld[~right[pinned.indices]]].any()
    (dense,) = asset.select(Region("panel", rigidity=64.0, density=20.0))
    np.testing.assert_allclose(plate.frequency[:5], 2 * dense.frequency[:5], rtol=1.0e-6)
    with pytest.raises(ValueError, match="mask"):
        asset.select(Region("panel", tension=1.0, faces=np.array([True])))


def test_seam_welding_and_reflection_guards(tmp_path):
    """Coincident UV-seam vertices survive transform rounding, and reflections are handled safely."""
    # Two triangles sharing an interior diagonal whose seam copy has 1e-11 rounding jitter.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.2, 0.2, 0.0],
            [0.0, 0.2, 0.0],
            [0.1, 0.1, 0.0],
            [0.1 + 1e-11, 0.1, 0.0],  # seam duplicate of interior vertex 4
        ]
    )
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 5], [3, 0, 5]])
    scene = tm.Scene()
    scene.add_geometry(tm.Trimesh(verts, faces, process=False), geom_name="sheet", node_name="sheet")
    path = tmp_path / "seam.glb"
    scene.export(str(path))
    # Without tolerance welding, vertices 4 & 5 stay split into open edges and get pinned, leaving 0 free nodes.
    asset = Asset(path)
    (patch,) = asset.select(Region(node="sheet", tension=100.0, count=1))
    assert len(patch.mesh.vertices) == 5
    assert patch.frequency[0] > 0
    # Negative-determinant user transform must be rejected.
    reflect = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="orientation-preserving"):
        Asset(path, transform=reflect)
    # A glTF node with a reflection matrix must have its winding flipped back outward.
    mirrored = tm.Scene()
    mirrored.add_geometry(tm.creation.icosphere(subdivisions=1), geom_name="ball", node_name="ball", transform=reflect)
    mirror_path = tmp_path / "mirrored.glb"
    mirrored.export(str(mirror_path))
    m_asset = Asset(mirror_path)
    (m_patch,) = m_asset.select(Region(node="ball", tension=100.0, count=4))
    assert (m_patch.mesh.face_normals * m_patch.mesh.triangles_center).sum(axis=1).min() > 0


def test_sphere_curved_edge_and_mass_compliance(tmp_path):
    """Two-way sphere contact must engage on curved interior edges and respect rigid mass compliance."""
    import genesis as gs

    # Build a gently peaked curved dome whose apex sits on a shared vertex/edge directly under x=0, y=0.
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
        binding = RigidVibration(patch, body.links[0], damping=0.003)
        forces = []
        for _ in range(120):
            block = binding.sphere(ball.links[0], radius)
            scene.step()
            forces.append(block.force)
        total = np.concatenate(forces)
        assert total.min() < -0.1
        # Rebound speed must not exceed incident speed (energy-dissipative impact).
        rebound_vz = ball.get_vel()[0, 2].item()
        assert 0.0 < rebound_vz < 0.62
    finally:
        scene.destroy()


def test_projection_and_audio_delay(tmp_path):
    path = tmp_path / "drum.glb"
    make_asset("drum", path)
    _, p = load("drum", path)
    assert p.frequency[0] == pytest.approx(192.0, rel=0.01)
    near, n, w = p.project([0.0, 0.0, 0.1])
    np.testing.assert_allclose(near, 0.0, atol=1.0e-9)
    np.testing.assert_allclose(n, [0.0, 0.0, 1.0])
    impulse = np.zeros((500, len(w)))
    impulse[0] = w
    sound = p.listen(impulse)
    assert not sound[:80].any() and abs(sound).max() > 0
    np.testing.assert_allclose(p.listen(-impulse), -sound)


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
