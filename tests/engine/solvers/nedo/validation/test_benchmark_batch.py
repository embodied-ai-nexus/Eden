"""Check the batch benchmark's inputs and error handling without CUDA timing."""

import genesis as gs
import pytest
import torch

from eden.engine.solvers.nedo import NedoBatch, NedoCloth, NedoClothGrid, NedoOptions, NedoRigid, create_nedo_scene
from tests.engine.solvers.nedo.validation.benchmark_batch import _accuracy, _displacement


def test_lane_displacements_stay_distinct_for_large_runs():
    assert [_displacement(i, 16) for i in range(16)] == pytest.approx([0.0005 * (i - 8) for i in range(16)])
    offsets = torch.tensor([_displacement(i, 64) for i in range(64)], dtype=torch.float32)
    assert offsets.unique().numel() == 64
    assert offsets.abs().max() <= 0.004


def _cloth_above_two_boxes(count):
    scene = create_nedo_scene(
        nedo_options=NedoOptions(soft_contact_ke=1000, soft_contact_gap=0.01, body_contact_slots=1),
        sim_options=gs.options.SimOptions(dt=1 / 300),
        show_viewer=False,
    )
    scene.add_entity(
        NedoClothGrid(dim_x=4, dim_y=4, cell_x=0.02, cell_y=0.02, pos=(-0.04, -0.04, 0.052)),
        material=NedoCloth(density=0.2, particle_radius=0.003),
        name="cloth",
    )
    for i, x in enumerate((-0.1, 0.1)):
        scene.add_entity(gs.morphs.Box(size=(0.06, 0.06, 0.1), pos=(x, 0, 0)), material=NedoRigid(), name=f"box{i}")
    scene.build(n_envs=count)
    # The middle row now reaches two bodies with only one contact slot.
    pos, _ = scene.nedo_solver.get_bodies_pose()
    pos[..., 0] = pos.new_tensor([-0.032, 0.032])
    scene.nedo_solver.set_bodies_pose(pos=pos)
    return scene


def test_matching_finite_trajectories_still_report_last_step_overflow():
    with NedoBatch(["cloth"], {"cloth": _cloth_above_two_boxes}) as batch:
        single = _cloth_above_two_boxes(0)
        try:
            with pytest.raises(gs.GenesisException, match="body_contact_slots"):
                _accuracy(batch, [single], steps=1)
        finally:
            single.destroy()
