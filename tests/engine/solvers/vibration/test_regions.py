"""Mesh-region selection, seam welding, projection, and monopole radiation tests."""

import numpy as np
import pytest
import trimesh as tm
from scipy.spatial import Delaunay
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from eden.engine.solvers.vibration import Asset, Region, drumhead


def _make_plate_glb(path):
    grid = np.mgrid[-0.21:0.21:35j, -0.135:0.135:23j].reshape(2, -1).T
    mesh = tm.Trimesh(np.column_stack((grid, np.zeros(len(grid)))), Delaunay(grid).simplices, process=False)
    scene = tm.Scene()
    scene.add_geometry(mesh, geom_name="panel", node_name="panel")
    scene.export(str(path))
    asset = Asset(path)
    (patch,) = asset.select(Region("panel", rigidity=64.0, density=5.0))
    return asset, patch


def _make_drum_glb(path):
    top = drumhead()
    mesh = tm.Trimesh(np.column_stack((top.vertices, np.zeros(len(top.vertices)))), top.faces, process=False)
    scene = tm.Scene()
    scene.add_geometry(mesh, geom_name="batter", node_name="batter")
    scene.export(str(path))
    asset = Asset(path)
    (patch,) = asset.select(Region("batter", tension=2400.0, density=0.35))
    return asset, patch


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
    asset, plate = _make_plate_glb(path)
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
    asset = Asset(path)
    (patch,) = asset.select(Region(node="sheet", tension=100.0, count=1))
    assert len(patch.mesh.vertices) == 5
    assert patch.frequency[0] > 0
    reflect = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="orientation-preserving"):
        Asset(path, transform=reflect)
    mirrored = tm.Scene()
    mirrored.add_geometry(tm.creation.icosphere(subdivisions=1), geom_name="ball", node_name="ball", transform=reflect)
    mirror_path = tmp_path / "mirrored.glb"
    mirrored.export(str(mirror_path))
    m_asset = Asset(mirror_path)
    (m_patch,) = m_asset.select(Region(node="ball", tension=100.0, count=4))
    assert (m_patch.mesh.face_normals * m_patch.mesh.triangles_center).sum(axis=1).min() > 0


def test_projection_and_audio_delay(tmp_path):
    path = tmp_path / "drum.glb"
    _, p = _make_drum_glb(path)
    assert p.frequency[0] == pytest.approx(192.0, rel=0.01)
    near, n, w = p.project([0.0, 0.0, 0.1])
    np.testing.assert_allclose(near, 0.0, atol=1.0e-9)
    np.testing.assert_allclose(n, [0.0, 0.0, 1.0])
    impulse = np.zeros((500, len(w)))
    impulse[0] = w
    sound = p.listen(impulse)
    assert not sound[:80].any() and abs(sound).max() > 0
    np.testing.assert_allclose(p.listen(-impulse), -sound)
    assert p.listen(np.zeros((0, len(w)))).shape == (0, 2)

    # Verify per-mode FIR listen() matches direct fractional-delay monopole quadrature.
    from eden.engine.solvers.vibration import SAMPLE_RATE
    from eden.engine.solvers.vibration.body import RHO, C

    mics = np.array([[-0.17, 0.0, 0.6], [0.17, 0.0, 0.6]])
    acc = np.zeros((400, len(w)))
    acc[3] = w
    acc[17] = -0.5 * w
    actual = p.listen(acc, microphones=mics)
    expected = np.zeros_like(actual)
    for ch, mic in enumerate(mics):
        dist = np.linalg.norm(p.mesh.vertices - mic, axis=1)
        delay = dist * (SAMPLE_RATE / C)
        bins = np.floor(delay).astype(int)
        frac = delay - bins
        strength = RHO / (4 * np.pi) * p.areas / dist
        for off, wt in ((0, 1.0 - frac), (1, frac)):
            for t_bin in np.unique(bins):
                s = int(t_bin) + off
                if s < len(acc):
                    mask = bins == t_bin
                    expected[s:, ch] += acc[: len(acc) - s] @ ((wt[mask] * strength[mask]) @ p.vectors[mask])
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_disconnected_components_materials_and_deform_validation(tmp_path):
    """Multi-component unpinned patches budget zero modes; empty/unassigned materials and deform shapes are guarded."""
    from trimesh.visual.material import MultiMaterial

    s1 = tm.creation.icosphere(subdivisions=1)
    s2 = tm.creation.icosphere(subdivisions=1).apply_translation([5.0, 0.0, 0.0])
    both = tm.util.concatenate([s1, s2])
    path = tmp_path / "two_spheres.glb"
    tm.Scene(both).export(str(path))
    asset = Asset(path)
    (one_mode,) = asset.select(Region(tension=100.0, count=1))
    assert len(one_mode.frequency) == 1 and one_mode.frequency[0] > 0
    (six_modes,) = asset.select(Region(tension=100.0, count=6))
    assert len(six_modes.frequency) == 6
    with pytest.raises(ValueError, match="shape"):
        six_modes.deform(np.zeros((10, 3)), np.zeros(6))

    # Completely unpinned flat bending plate has 3 zero modes (1, x, y); must still return full requested count.
    plate_path = tmp_path / "free_plate.glb"
    p_asset, _ = _make_plate_glb(plate_path)
    panel = p_asset.parts["panel"]
    (free_plate,) = p_asset.select(
        Region("panel", rigidity=64.0, density=5.0, pins=np.zeros(len(panel.vertices), dtype=bool), count=6)
    )
    assert len(free_plate.frequency) == 6 and free_plate.frequency[0] > 0

    # Empty MultiMaterial and -1 unassigned face_materials must not raise IndexError or wrap around.
    part = asset.parts[next(iter(asset.parts))]
    part.visual = TextureVisuals(material=MultiMaterial([]))
    with pytest.raises(ValueError, match="No triangles"):
        asset.select(Region(material="Brass", tension=100.0))
    part.visual = TextureVisuals(material=MultiMaterial([PBRMaterial(name="Wood"), PBRMaterial(name="Brass")]))
    part.visual.face_materials = np.full(len(part.faces), -1, dtype=int)
    with pytest.raises(ValueError, match="No triangles"):
        asset.select(Region(material="Brass", tension=100.0))
