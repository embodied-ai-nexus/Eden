"""Mixed NeDO layouts share an environment index and no physics state."""

import gc
import weakref
from functools import partial

import genesis as gs
import pytest
import torch

from eden.engine.solvers.nedo import NedoBatch, NedoCloth, NedoClothGrid, NedoOptions, NedoRigid, create_nedo_scene


def _cloth(n, count, *, dt=1 / 300):
    scene = create_nedo_scene(
        nedo_options=NedoOptions(soft_contact_ke=1000, soft_contact_gap=0.01),
        sim_options=gs.options.SimOptions(dt=dt, gravity=(0, 0, -9.81)),
        show_viewer=False,
    )
    scene.add_entity(
        NedoClothGrid(dim_x=n, dim_y=n, cell_x=0.02, cell_y=0.02, pos=(-0.04, -0.04, 0.052)),
        material=NedoCloth(density=0.2, particle_radius=0.003),
        name="cloth",
    )
    for i in range(n - 3):
        scene.add_entity(
            gs.morphs.Box(size=(0.06, 0.06, 0.1), pos=(0.2 * i, 0.0, 0.0)),
            material=NedoRigid(friction=0.6, contact_ke=1000),
            name=f"box{i}",
        )
    scene.build(n_envs=count)
    return scene


FACTORIES = {"small": partial(_cloth, 4), "large": partial(_cloth, 5)}


def test_mixed_contact_and_restore():
    with NedoBatch(["small", "large", "small"], FACTORIES) as batch:
        assert batch.body_offsets == (0, 1, 3, 4)
        assert batch.particle_offsets == (0, 25, 61, 86)
        scene, lane = batch.locate(2)
        assert [ids for _, _, ids in batch.groups()] == [(0, 2), (1,)]
        assert lane == 1 and scene is batch.locate(0)[0]
        solver = scene.nedo_solver
        # The last box is clear of its cloth. Both cloth and body should respond
        # to contact in the first environment relative to this free-fall control.
        pos, _ = solver.get_bodies_pose(envs_idx=[lane])
        pos[..., 2] -= 0.2
        solver.set_bodies_pose(pos=pos, envs_idx=[lane])
        start = batch.get_bodies_pose()[0]
        batch.step()
        dx = batch.get_bodies_pose()[0] - start
        particles = batch.get_particles_pos()
        assert dx[0, 2] < dx[-1, 2]
        assert particles[:25, 2].max() > particles[-25:, 2].max()
        assert batch.get_particles_vel()[0:25, 2].max() > batch.get_particles_vel()[-25:, 2].max()
        linear, angular = batch.get_bodies_vel()
        assert linear[0, 2] < linear[-1, 2]
        assert torch.isfinite(angular).all()
        saved = batch.get_state()
        body, quat = batch.get_bodies_pose()
        batch.step()
        after = batch.get_particles_pos()
        batch.reset(torch.tensor([0, 1], device=batch.device), state=saved)
        torch.testing.assert_close(batch.get_particles_pos()[:61], particles[:61], rtol=0, atol=0)
        torch.testing.assert_close(batch.get_particles_pos()[61:], after[61:], rtol=0, atol=0)
        for actual, expected in zip(batch.get_bodies_pose(), (body, quat), strict=True):
            torch.testing.assert_close(actual[:3], expected[:3], rtol=0, atol=0)
        batch.reset(state=saved)
        batch.step()
        torch.testing.assert_close(batch.get_particles_pos(), after, atol=1e-6, rtol=0)
        forces = torch.arange(86 * 3, device=batch.device, dtype=torch.float32).reshape(-1, 3)
        batch.set_particles_external_force(forces)
        torch.testing.assert_close(solver.get_particles_external_force()[1], forces[61:])
        with pytest.raises(IndexError):
            batch.reset([1, 3])
        batch.reset()
        assert torch.count_nonzero(solver.get_particles_external_force()) == 0
        # Lane 2 now starts in contact instead of free fall. The other lanes
        # must reproduce their first step, including the lane sharing its scene.
        torch.testing.assert_close(batch.get_bodies_pose()[0][-1], start[0])
        batch.step()
        torch.testing.assert_close(batch.get_particles_pos()[:61], particles[:61], rtol=0, atol=0)
        assert not torch.equal(batch.get_particles_pos()[61:], particles[61:])
        for actual, expected in zip(batch.get_bodies_pose(), (body, quat), strict=True):
            torch.testing.assert_close(actual[:3], expected[:3], rtol=0, atol=0)


def test_layout_validation():
    with pytest.raises(ValueError, match="at least one"):
        NedoBatch([], FACTORIES)
    with pytest.raises(ValueError, match="unknown"):
        NedoBatch(["small", "unknown"], FACTORIES)


def test_checkpoint_restore_preserves_native_reset_for_every_lane():
    with NedoBatch(["small", "small"], FACTORIES) as batch:
        scene, _ = batch.locate(0)
        solver = scene.nedo_solver
        initial, _ = solver.get_bodies_pose()
        solver.set_bodies_pose(pos=initial + 0.1)
        saved = batch.get_state()
        solver.set_bodies_pose(pos=initial + 0.2)
        batch.reset([0], state=saved)
        scene.reset(envs_idx=[1])
        restored, _ = solver.get_bodies_pose()
        torch.testing.assert_close(restored[0], initial[0] + 0.1)
        torch.testing.assert_close(restored[1], initial[1])

        # A caller can also register a new native reset target after batch creation.
        solver.set_bodies_pose(pos=initial + 0.3)
        scene.reset(state=scene.get_state())
        batch.reset(state=saved)
        scene.reset()
        torch.testing.assert_close(solver.get_bodies_pose()[0], initial + 0.3)
        batch.reset()
        torch.testing.assert_close(solver.get_bodies_pose()[0], initial)


def test_checkpoint_restores_per_lane_simulation_time():
    with NedoBatch(["small", "small"], FACTORIES) as batch:
        scene, _ = batch.locate(0)
        batch.step()
        batch.reset([0])
        batch.step()
        saved = batch.get_state()
        times = scene.get_time()
        assert times.tolist() == pytest.approx([batch.dt, 2 * batch.dt])
        batch.step()
        batch.reset([0], state=saved)
        assert scene.get_time().tolist() == pytest.approx([batch.dt, 3 * batch.dt])
        batch.reset(state=saved)
        torch.testing.assert_close(scene.get_time(), times, rtol=0, atol=0)
        batch.reset()
        assert not scene.get_time().any()


def test_closing_in_a_callback_stops_dispatch():
    with NedoBatch(["small"], FACTORIES) as batch:
        scene, _ = batch.locate(0)
        scene.register_pre_step_callback(batch.close)
        scene.register_pre_step_callback(lambda: pytest.fail("Callback received a destroyed scene"))
        with pytest.raises(RuntimeError, match="closed"):
            batch.step()


def test_callback_veto_pauses_every_layout_and_callbacks_run_once():
    with NedoBatch(["small", "large"], FACTORIES) as batch:
        first, _ = batch.locate(0)
        last, _ = batch.locate(1)
        events = []

        def prepare_first():
            events.append("small")
            if events.count("small") == 2:
                last.register_pre_step_callback(lambda: events.append("new"))
            return events.count("small") == 3

        def pause_once():
            events.append("large")
            return events.count("large") == 1

        first.register_pre_step_callback(prepare_first)
        last.register_pre_step_callback(pause_once)
        assert batch.step() is False
        assert events == ["small", "large"]
        assert first.get_time().item() == last.get_time().item() == 0
        assert batch.step() is True
        assert events == ["small", "large"] * 2
        assert first.get_time().item() == last.get_time().item() == pytest.approx(batch.dt)
        # A veto by the first layout still runs the other callbacks, including the new one.
        assert batch.step() is False
        assert events == ["small", "large"] * 3 + ["new"]
        assert first.get_time().item() == last.get_time().item() == pytest.approx(batch.dt)


def test_close_releases_batch_storage_and_rejects_further_use():
    with NedoBatch(["small"], FACTORIES) as batch:
        scene = weakref.ref(batch.locate(0)[0])
        buffers = [
            weakref.ref(array)
            for state in batch._initial.states
            for solver in state.solvers.values()
            for array in solver.arrays.values()
        ]
        assert buffers
        buffers.extend(weakref.ref(steps) for steps in batch._initial.steps)
    batch.close()
    gc.collect()
    assert all(ref() is None for ref in buffers)
    assert scene() is None
    for operation in (batch.step, batch.get_state, batch.reset, batch.get_particles_pos, batch.get_bodies_pose):
        with pytest.raises(RuntimeError, match="closed"):
            operation()
    with pytest.raises(RuntimeError, match="closed"):
        batch.locate(0)
    with pytest.raises(RuntimeError, match="closed"):
        list(batch.groups())


def test_interleaved_lanes_match_independent_scenes():
    layouts = ("large", "small", "large")
    with NedoBatch(layouts, FACTORIES) as batch:
        force = torch.zeros(batch.particle_offsets[-1], 3, device=batch.device)
        for i in range(batch.n_envs):
            force[batch.particle_offsets[i], 0] = 0.001 * (i + 1)
        batch.set_particles_external_force(force)
        for _ in range(3):
            batch.step()
        for i, key in enumerate(layouts):
            particles = slice(*batch.particle_offsets[i : i + 2])
            bodies = slice(*batch.body_offsets[i : i + 2])
            scene = FACTORIES[key](0)
            try:
                solver = scene.nedo_solver
                solver.set_particles_external_force(force[particles])
                for _ in range(3):
                    scene.step(update_visualizer=False)
                torch.testing.assert_close(
                    batch.get_particles_pos()[particles], solver.get_particles_pos(), atol=1e-6, rtol=0
                )
                for actual, expected in zip(batch.get_bodies_pose(), solver.get_bodies_pose(), strict=True):
                    torch.testing.assert_close(actual[bodies], expected, atol=1e-6, rtol=0)
            finally:
                scene.destroy()
