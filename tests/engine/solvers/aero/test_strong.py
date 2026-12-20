"""Same-substep coupling tests against live Mochi stages."""

import genesis as gs
import numpy as np
import pytest
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.coupling import Interface
from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi.materials import Shell
from eden.utils.procedural_meshes import grid_sheet_file
from examples.recipes.physics.aero_shared import add_sheet, build, settings

DT = 0.002


def scene_for(options):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, 0)),
        mochi_options=MochiOptions(
            aero=options, n_newton_iterations=16, newton_abs_tol=0.06, linear_tolerance_strategy="constant"
        ),
        show_viewer=False,
    )


def sheet_scene(budget=32, depth=0, layered=False, sampling="vertex", flow=False):
    scene = scene_for(
        AeroOptions(
            coupling="strong",
            coupling_iterations=budget,
            anderson_depth=depth,
            shell_sampling=sampling,
            transport="flowmap" if flow else "particles" if sampling == "centroid" else "donor",
            resolution=(12, 12, 12),
            spacing=0.025,
            origin=(-0.15, -0.15, -0.15),
            iterations=64,
            tolerance=1e-5,
        )
    )
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4))),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    if layered:
        density = sheet.shell_density
        np.testing.assert_allclose(density, 0.08)
        for invalid in (density[:-1], density * 0, density * np.nan):
            with pytest.raises(ValueError, match="positive"):
                sheet.set_shell_density(invalid)
        density[sheet.init_positions[sheet.elems, 0].mean(1) > 0] *= 2
        sheet.set_shell_density(density)
        density[:] = 0
    scene.build(n_envs=2)
    return scene, sheet


@pytest.mark.parametrize(
    ("depth", "sampling", "flow"),
    [(0, "vertex", False), (8, "vertex", False), (8, "centroid", False), (8, "centroid", True)],
)
def test_strong_checkpoint_and_pins(depth, sampling, flow):
    scene, sheet = sheet_scene(depth=depth, sampling=sampling, flow=flow)
    try:
        aero = scene.mochi_solver.aero
        u = aero.grid.velocity
        pins = np.flatnonzero(sheet.init_positions[:, 0] < -0.049)
        sheet.set_vertices_fixed(pins)
        u[0, 2] = 0.35
        initial = sheet.get_vertices_position().clone()
        scene.step()
        x = sheet.get_vertices_position()
        v = sheet.get_vertices_velocity()
        assert aero.sweeps[0] > 1 and aero.sweeps[1] == 1
        assert not u[1].any() and not v[1].any()
        assert x[0, :, 2].mean() > 0 and not v[0, pins].any()
        torch.testing.assert_close((x - initial) / DT, v, atol=1e-6, rtol=1e-5)
        normals = aero._normals(x)
        if sampling == "centroid":
            x = x[:, aero.faces].mean(2)
            v = v[:, aero.faces].mean(2)
        measured = Interface(aero.grid, x, normals).sample(u) - (normals * v).sum(-1)
        torch.testing.assert_close(aero.slip, measured, rtol=1e-5, atol=2e-7)
        assert measured.abs().max() <= aero.grid.options.coupling_tolerance
        saved = scene.get_state()
        if flow:
            history = [t.clone() for t in aero.grid.maps.state]
        prior = [t.clone() for t in (aero.sweeps, aero.residual, aero.impulse, u)]
        scene.step()
        expected = sheet.get_vertices_position().clone()
        u[1].fill_(0.12)
        scene.reset(state=saved, envs_idx=[0])
        if flow:
            for current, prior_map in zip(aero.grid.maps.state, history):
                torch.testing.assert_close(current[0], prior_map[0])
        for t, ref in zip((aero.sweeps, aero.residual, aero.impulse, u), prior):
            torch.testing.assert_close(t[0], ref[0])
        assert (u[1] == 0.12).all()
        scene.reset(state=saved)
        scene.step()
        torch.testing.assert_close(sheet.get_vertices_position(), expected)
    finally:
        scene.destroy()


def test_exhausted_sweeps_leave_air_and_shell_uncommitted():
    scene, sheet = sheet_scene(1)
    try:
        aero = scene.mochi_solver.aero
        aero.grid.velocity[:, 2] = 0.3
        initial = aero.grid.velocity.clone()
        x = sheet.get_vertices_position().clone()
        with pytest.raises(RuntimeError, match="did not converge"):
            scene.step()
        torch.testing.assert_close(aero.grid.velocity, initial)
        torch.testing.assert_close(sheet.get_vertices_position(), x)
        assert not aero.impulse.any() and not aero.sweeps.any()
    finally:
        scene.destroy()


def test_strong_native_plate_impulse_once(tmp_path):
    scene = scene_for(settings(tolerance=1e-5).model_copy(update={"coupling": "strong", "coupling_tolerance": 3e-4}))
    try:
        sheet = add_sheet(scene, "launch")
        (plate,), _, _ = build("launch", scene, tmp_path, batch=2)
        aero = scene.mochi_solver.aero
        sheet.set_velocity([[0, 0, 0.25]], envs_idx=[0])
        before = sheet.get_vertices_velocity().clone()
        initial = sheet.get_vertices_position().clone()
        scene.step()
        assert aero.sweeps[0] > 1 and aero.sweeps[1] == 1
        velocity = plate.get_vel()
        assert velocity[0, 2] > 0 and not velocity[1].any()
        torch.testing.assert_close(velocity * 0.0006, aero.rigid.impulse.sum(1), atol=1e-9, rtol=1e-4)
        torch.testing.assert_close(
            (sheet.get_vertices_position() - initial) / DT, sheet.get_vertices_velocity(), atol=2e-6, rtol=1e-5
        )
        # The row sums of the consistent mass matrix give total momentum.
        change = (sheet.get_vertices_velocity() - before) * aero.mass[None, :, None]
        bound = aero.mass.sum() * (aero.grid.options.coupling_tolerance + DT * 0.06)
        assert (change.sum(1) - aero.impulse.sum(1)).norm(dim=1).max() < bound
        air = aero.grid.velocity.sum((2, 3, 4)) * aero.grid.cell_mass
        torch.testing.assert_close(air, -aero.impulse.sum(1) - aero.rigid.impulse.sum(1), atol=1e-9, rtol=1e-4)
    finally:
        scene.destroy()


def test_contact_and_air_in_one_stage():
    from eden.engine.solvers.mochi.materials import Rigid

    options = AeroOptions(
        coupling="strong",
        coupling_tolerance=3e-4,
        resolution=(12, 12, 12),
        spacing=0.025,
        origin=(-0.15, -0.15, -0.15),
        iterations=64,
        tolerance=1e-5,
    )
    scene = scene_for(options)
    scene.add_entity(gs.morphs.Plane(), material=Rigid())
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4)), pos=(0, 0, 0.0002)),
        material=Shell(E=1e5, rho=95, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        sheet.set_velocity([[0, 0, -0.25]])
        initial = sheet.get_vertices_position().clone()
        scene.step()
        aero = scene.mochi_solver.aero
        assert aero.sweeps.item() > 1
        assert sheet.get_vertices_contact_force()[0, :, 2].sum() > 0
        assert aero.impulse.abs().max() > 0
        torch.testing.assert_close(
            (sheet.get_vertices_position() - initial) / DT, sheet.get_vertices_velocity(), atol=1e-6, rtol=1e-5
        )
    finally:
        scene.destroy()


def test_comparison_frame_uses_saved_trajectories():
    from examples.recipes.physics._strong_video import frame

    data = {"dt": DT}
    for mode in ("strong", "split"):
        axis = np.linspace(-0.06, 0.06, 7)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        data[mode + "_vertices"] = np.stack([x, y, x**2], axis=-1).reshape(1, 49, 3)
        data[mode + "_air"] = np.ones((1, 2, 24, 28))
        data[mode + "_stats"] = np.zeros((1, 5))
    assert frame(data, "gust", 0).size == (1920, 1080)


def test_anderson_requires_strong_coupling():
    with pytest.raises(ValueError, match="requires strong coupling"):
        AeroOptions(anderson_depth=3)


def test_anderson_mixing_does_not_cross_environments():
    from collections import deque

    from eden.engine.solvers.aero.aero_solver import _mix_load

    history = deque(maxlen=3)
    isolated = deque(maxlen=3)
    load = torch.zeros((2, 2, 3), dtype=torch.float64)
    for _ in range(6):
        # Identical residuals test regularization. One environment has converged.
        delta = torch.full_like(load, 1e-5)
        delta[1] = 0
        single = _mix_load(isolated, load[:1], delta[:1])
        load = _mix_load(history, load, delta)
        torch.testing.assert_close(load[:1], single)
        assert not load[1].any()


def test_folded_sheet_mass():
    scene, sheet = sheet_scene(layered=True)
    try:
        solver = scene.mochi_solver
        with pytest.raises(ValueError, match="before"):
            sheet.set_shell_density(sheet.shell_density)
        assert sheet.mass == pytest.approx(0.0012)
        mass = solver.aero.mass.cpu().numpy()
        np.testing.assert_allclose(solver.soft_info.verts_mass.to_numpy()[: len(mass)], mass, rtol=1e-5)
        assert mass.sum() == pytest.approx(sheet.mass)
        assert np.average(sheet.init_positions[:, 0], weights=mass) == pytest.approx(0.025 / 3)
    finally:
        scene.destroy()
