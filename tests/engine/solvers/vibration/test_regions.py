"""Mesh-region selection, seam welding, projection, and monopole radiation tests."""

import numpy as np
import pytest
import trimesh as tm
from scipy.spatial import Delaunay
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from eden.engine.solvers.vibration import (
    MEMBRANE_MATERIALS,
    SHEET_MATERIALS,
    Asset,
    MembraneMaterial,
    Region,
    SheetMaterial,
    drumhead,
    get_membrane_material,
    get_sheet_material,
)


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


def test_sheet_materials_presets_cu_zn_and_region_radiation(tmp_path):
    """SheetMaterial presets, Cu-Zn alloy interpolation, Region validation, and material-aware radiation."""
    brass = get_sheet_material("brass_cuzn37")
    assert get_sheet_material("brass") is brass
    assert get_sheet_material("CuZn37") is brass
    assert get_sheet_material("b20") is SHEET_MATERIALS["bronze_b20"]
    assert brass.young_modulus == pytest.approx(107.0e9)
    assert brass.density == pytest.approx(8440.0)
    assert brass.hertz_stiffness(0.007) > 0

    # Cu-Zn alloy interpolation matches C27200 (63/37) and monotonically increases stiffness/density with Cu.
    m63 = SheetMaterial.cu_zn(0.63)
    m85 = SheetMaterial.cu_zn(0.85)
    assert m63.young_modulus == pytest.approx(107.0e9)
    assert m63.density == pytest.approx(8440.0)
    assert m85.young_modulus > m63.young_modulus and m85.density > m63.density

    with pytest.raises(ValueError, match="Available presets"):
        get_sheet_material("unobtanium")
    with pytest.raises(ValueError, match="copper_fraction"):
        SheetMaterial.cu_zn(0.40)
    with pytest.raises(ValueError, match="thickness"):
        Region(sheet="brass_cuzn37")
    with pytest.raises(ValueError, match="sheet"):
        Region(rigidity=10.0, thickness=0.001)
    with pytest.raises(ValueError, match="rigidity"):
        Region(sheet="brass_cuzn37", thickness=0.001, rigidity=10.0)
    with pytest.raises(ValueError, match="density"):
        Region(sheet="brass_cuzn37", thickness=0.001, density=5.0)

    # Region(sheet=..., thickness=...) must match explicit Kirchhoff plate rigidity & areal density identically.
    path = tmp_path / "plate.glb"
    asset, _ = _make_plate_glb(path)
    h = 0.0012
    (p_mat,) = asset.select(Region("panel", sheet="brass_cuzn37", thickness=h, count=12))
    (p_exp,) = asset.select(Region("panel", rigidity=brass.plate_rigidity(h), density=brass.areal_density(h), count=12))
    np.testing.assert_allclose(p_mat.frequency, p_exp.frequency, rtol=1e-12)
    assert p_mat.sheet is brass

    # Steel (higher E/rho) must have higher modal frequencies than CuZn37 brass at identical thickness.
    (p_steel,) = asset.select(Region("panel", sheet="steel", thickness=h, count=12))
    assert p_steel.frequency[0] > p_mat.frequency[0] * 1.3

    # Material-configured listen() applies unbaffled dipole roll-off and force-coupled shimmer when force is given.
    n = 4800
    t = np.arange(n) / 48000.0
    acc = np.sin(2.0 * np.pi * t[:, None] * p_mat.frequency[None, :]) * np.exp(-12.0 * t[:, None])
    force = np.zeros(n)
    force[10:22] = 60.0
    dry = p_exp.listen(acc)
    brass_audio = p_mat.listen(acc, force=force, seed=7)
    (p_b20,) = asset.select(Region("panel", sheet="bronze_b20", thickness=h, count=12))
    b20_audio = p_b20.listen(acc, force=force, seed=7)
    assert brass_audio.shape == dry.shape and np.isfinite(brass_audio).all()
    assert abs(brass_audio).max() > 0

    # Shimmer + unbaffled dipole raises spectral centroid far above baffled low-order modes;
    # CuZn37 yellow brass is brighter than warmer B20 cast bronze.
    freqs = np.fft.rfftfreq(n, 1.0 / 48000.0)

    def _centroid(stereo):
        pw = np.abs(np.fft.rfft(stereo.mean(1))) ** 2
        return float((freqs * pw).sum() / pw.sum())

    c_dry, c_b20, c_brass = _centroid(dry), _centroid(b20_audio), _centroid(brass_audio)
    assert c_brass > c_b20 > c_dry * 3.0

    # Baffled tonewood (shimmer=0, unbaffled=False) matches raw monopole radiation even when force is supplied.
    spruce = get_sheet_material("spruce")
    (p_spruce,) = asset.select(Region("panel", sheet=spruce, thickness=0.003, count=12))
    (p_spruce_exp,) = asset.select(
        Region("panel", rigidity=spruce.plate_rigidity(0.003), density=spruce.areal_density(0.003), count=12)
    )
    np.testing.assert_allclose(p_spruce.listen(acc, force=force), p_spruce_exp.listen(acc), rtol=1e-12)

    with pytest.raises(ValueError, match="1D force"):
        p_mat.listen(acc, force=np.zeros((n, 2)))


def test_membrane_materials_and_snare_wire_radiation(tmp_path):
    """MembraneMaterial presets, Region validation, and realistic drumhead + snare-wire radiation."""
    coated = get_membrane_material("mylar_coated")
    assert get_membrane_material("coated") is coated
    assert get_membrane_material("ambassador") is coated
    assert get_membrane_material("emperor") is MEMBRANE_MATERIALS["mylar_2ply"]
    assert get_membrane_material("calfskin").density < coated.density

    with pytest.raises(ValueError, match="Available presets"):
        get_membrane_material("rubber_duck")
    with pytest.raises(ValueError, match="not both"):
        Region(sheet="brass_cuzn37", thickness=0.001, membrane="mylar_coated", tension=1200.0)
    with pytest.raises(ValueError, match="positive tension"):
        Region(membrane="mylar_coated", tension=0.0)
    with pytest.raises(ValueError, match="thickness"):
        Region(membrane="mylar_coated", tension=1200.0, thickness=0.00025)

    path = tmp_path / "drum.glb"
    asset, _ = _make_drum_glb(path)
    (p_tom,) = asset.select(Region("batter", membrane="mylar_coated", tension=1800.0, count=16))
    (p_2ply,) = asset.select(Region("batter", membrane="mylar_2ply", tension=1800.0, count=16))
    # Thicker 2-ply head has higher areal density -> lower fundamental frequency at the same tension.
    assert p_2ply.frequency[0] < p_tom.frequency[0]

    n = 9600
    t = np.arange(n) / 48000.0
    acc = np.sin(2.0 * np.pi * t[:, None] * p_tom.frequency[None, :]) * np.exp(-15.0 * t[:, None])
    force = np.zeros(n)
    force[100:130] = 25.0
    tom_audio = p_tom.listen(acc, force=force, seed=3)
    snare_audio = p_tom.listen(acc, force=force, snare_wires=1.0, seed=3)
    assert tom_audio.shape == (n, 2) and np.isfinite(tom_audio).all()
    assert snare_audio.shape == (n, 2) and np.isfinite(snare_audio).all()

    # Engaging steel snare wires raises high-frequency (> 2 kHz) spectral energy dramatically vs bare tom head.
    freqs = np.fft.rfftfreq(n, 1.0 / 48000.0)
    hi_tom = float((np.abs(np.fft.rfft(tom_audio.mean(1))) ** 2)[freqs > 2000.0].sum())
    hi_snare = float((np.abs(np.fft.rfft(snare_audio.mean(1))) ** 2)[freqs > 2000.0].sum())
    tot_tom = float((np.abs(np.fft.rfft(tom_audio.mean(1))) ** 2).sum())
    tot_snare = float((np.abs(np.fft.rfft(snare_audio.mean(1))) ** 2).sum())
    assert (hi_snare / tot_snare) > (hi_tom / tot_tom) * 3.0

    # Center vs rim strike: FEM mode excitation shapes the radiated spectrum (rim has higher spectral centroid).
    verts = p_tom.mesh.vertices
    rads = np.linalg.norm(verts[:, :2], axis=1)
    _, _, w_center = p_tom.project(verts[int(np.argmin(rads))])
    _, _, w_rim = p_tom.project(verts[int(np.argmin(np.abs(rads - rads.max() * 0.80)))])
    acc_center = (np.sin(2.0 * np.pi * t[:, None] * p_tom.frequency[None, :]) * np.exp(-15.0 * t[:, None])) * w_center[
        None, :
    ]
    acc_rim = (np.sin(2.0 * np.pi * t[:, None] * p_tom.frequency[None, :]) * np.exp(-15.0 * t[:, None])) * w_rim[
        None, :
    ]
    center_audio = p_tom.listen(acc_center, force=force, seed=3)
    rim_audio = p_tom.listen(acc_rim, force=force, seed=3)
    pw_c = np.abs(np.fft.rfft(center_audio.mean(1))) ** 2
    pw_r = np.abs(np.fft.rfft(rim_audio.mean(1))) ** 2
    assert float((freqs * pw_r).sum() / pw_r.sum()) > float((freqs * pw_c).sum() / pw_c.sum()) * 1.15

    # Custom MembraneMaterial validates fields cleanly.
    custom = MembraneMaterial("custom_head", density=1300.0, thickness=0.00028, snare_wires=0.6)
    assert custom.areal_density == pytest.approx(1300.0 * 0.00028)
    with pytest.raises(ValueError, match="pan"):
        p_tom.listen(acc, force=force, pan=1.5)


def test_curved_shell_stiffening_vs_flat_plate(tmp_path):
    """Curved 3D cymbal shells receive Donnell-Mushtari membrane stiffening while flat plates stay unchanged."""
    n_ang, n_rad, radius = 32, 10, 0.22
    v_flat = [(0.0, 0.0, 0.0)]
    v_dome = [(0.0, 0.0, 0.042)]
    faces = []
    for j in range(1, n_rad + 1):
        s = j / n_rad
        z = 0.024 / (1.0 + (s / 0.26) ** 8.0) + 0.018 * (1.0 - s**1.8)
        for i in range(n_ang):
            th = 2.0 * np.pi * i / n_ang
            v_flat.append((radius * s * np.cos(th), radius * s * np.sin(th), 0.0))
            v_dome.append((radius * s * np.cos(th), radius * s * np.sin(th), z))
            k = 1 + (j - 1) * n_ang + i
            l = 1 + (j - 1) * n_ang + (i + 1) % n_ang
            if j == 1:
                faces.append((0, k, l))
            else:
                faces.extend([(k - n_ang, k, l), (k - n_ang, l, l - n_ang)])

    scene = tm.Scene()
    scene.add_geometry(tm.Trimesh(np.asarray(v_flat), np.asarray(faces), process=False), node_name="flat")
    scene.add_geometry(tm.Trimesh(np.asarray(v_dome), np.asarray(faces), process=False), node_name="dome")
    path = tmp_path / "shells.glb"
    scene.export(path)
    asset = Asset(path)

    pins = np.linalg.norm(asset.parts["flat"].vertices[:, :2], axis=1) < 0.02
    (p_flat,) = asset.select(Region("flat", sheet="brass_cuzn37", thickness=0.0012, pins=pins, count=24))
    (p_dome,) = asset.select(Region("dome", sheet="brass_cuzn37", thickness=0.0012, pins=pins, count=24))
    # Domed shell curvature stiffens fundamental and low-order bending modes strongly vs an identical flat disk.
    assert p_dome.frequency[0] > p_flat.frequency[0] * 2.5
    # Flat plate matches explicit rigidity/density with zero curvature term.
    brass = get_sheet_material("brass_cuzn37")
    (p_flat_exp,) = asset.select(
        Region(
            "flat",
            rigidity=brass.plate_rigidity(0.0012),
            density=brass.areal_density(0.0012),
            pins=pins,
            count=24,
        )
    )
    np.testing.assert_allclose(p_flat.frequency, p_flat_exp.frequency, rtol=1e-10)
