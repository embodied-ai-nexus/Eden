"""PickPlace must prefer a released placement and reward a grasp that can actually open."""

from __future__ import annotations

# isort: off
import eden  # noqa: F401 - initialize Eden before Torch
# isort: on

import pytest
import torch

from eden.tasks import TASK_REGISTRY
from eden.tasks.robosuite.pick_place.config import OBJECT_NAMES, target_region, target_xy
from eden.utils.geom import quat_from_euler_xyz, quat_mul
from tests.support.envs import build_env


@pytest.mark.parametrize("name", OBJECT_NAMES)
def test_placement_strictly_dominates_all_unfinished_terms(name):
    config = TASK_REGISTRY.build("robosuite_pick_place", object=name)
    terms = config.reward_options
    weights = [getattr(terms, f"{stage}_{name}").weight for stage in ("reach", "grasp", "lift", "hover")]
    assert sum(weights) == pytest.approx(0.70)
    assert getattr(terms, f"in_bin_{name}").weight == 1.0
    assert getattr(terms, f"reach_{name}").placed_key == f"in_bin_{name}"


def test_nut_assembly_keeps_its_own_reward_recipe():
    terms = TASK_REGISTRY.build("robosuite_nut_assembly").reward_options
    assert terms.grasp_square.weight == 0.35
    assert terms.lift_square.weight == 0.5
    assert terms.hover_square.weight == 0.7
    assert terms.hover_square.coef == 10.0


@pytest.mark.requires_genesis
@torch.inference_mode()
def test_side_grasp_releases_and_end_grasp_never_earns_side_bonus():
    cfg = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    cfg.env_options.num_envs = 2
    env = build_env(cfg, reset=True, eval_mode=True)
    try:
        hand = env.entities["robot_gripper"]
        can = env.entities["can"]
        manager = env.reward_manager
        reach = manager.get_term("reach_can")
        # Start in contact at the same point on the two hands. Rotate the second can
        # to present its ends instead of its sides. All subsequent motion is physical.
        hand.set_dofs_pos(torch.tensor([[0.025, 0.025], [0.040, 0.040]], device=env.device))
        roll = torch.tensor([0.0, torch.pi / 2], device=env.device)
        zero = torch.zeros_like(roll)
        mount = reach._ee_pose_w()[1]
        can.set_quat(quat_mul(mount, quat_from_euler_xyz(roll, zero, zero)), relative=True)
        can.set_pos(reach._grasp_pos_w(), relative=True)
        actions = torch.zeros((2, 7), device=env.device)
        actions[:, -1] = 1.0
        for _ in range(6):
            env.step(actions)
        assert env.metric_manager.get_value("grasping_can").bool().all()
        assert not env.metric_manager.get_value("in_bin_can").bool().any()
        side, end = manager.get_term_value("grasp_can")
        assert side > 0.95 and end == 0
        assert (manager.step_reward_rates.sum(-1) <= 0.70001).all()

        actions[:, -1] = -1.0
        for _ in range(3):
            env.step(actions)
        assert not env.metric_manager.get_value("grasping_can")[0]
        assert can.get_pos(relative=True)[0, 2] < reach._grasp_pos_w()[0, 2] - 0.04

        # Place the cans upright at their resting height to isolate the terminal reward.
        _, hi = target_region("can")
        can.set_quat(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device).repeat(2, 1), relative=True)
        can.set_pos(torch.tensor([[*target_xy("can"), hi[2] - 0.099]], device=env.device).repeat(2, 1), relative=True)
        env.step(actions)
        assert env.metric_manager.get_value("in_bin_can").bool().all()
        assert (manager.get_term_value("reach_can") == 0).all()
        torch.testing.assert_close(manager.step_reward_rates.sum(-1), torch.ones(2, device=env.device))
    finally:
        env.destroy()
