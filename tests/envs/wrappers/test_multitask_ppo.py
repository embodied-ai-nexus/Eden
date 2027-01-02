"""The grouped manipulation recipe's shared PPO input and exploration limits."""

# isort: off
import eden  # noqa: F401 - initialize Eden before Torch
# isort: on

from importlib.metadata import version

import pytest
import torch

from eden.envs import load_learner_config
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper, make_rsl_rl_runner
from examples.recipes.heterogeneous._multitask_demos import expert_action
from examples.recipes.heterogeneous.multitask_ppo import make_config


def test_multitask_recipe_rejects_an_unbalanced_batch():
    with pytest.raises(ValueError, match="even positive"):
        make_config(num_envs=3)


def test_warm_start_only_changes_exploration_and_update_settings():
    scratch, warm = make_config(), make_config(warm_start=True)
    assert scratch.runner_options.actor.distribution_cfg.init_std == 0.9
    assert warm.runner_options.actor.distribution_cfg.init_std == 0.1
    assert warm.runner_options.algorithm.desired_kl < scratch.runner_options.algorithm.desired_kl
    assert warm.runner_options.algorithm.learning_rate < scratch.runner_options.algorithm.learning_rate
    assert warm.grouping.env_scene_idx == scratch.grouping.env_scene_idx


def test_demo_closes_for_pickup_then_releases_only_the_can_at_the_destination():
    # A can at rest, a can in transit, and the two different goals over the bin.
    state = torch.zeros(4, 51)
    state[:, 21:24] = torch.tensor([[0.1, -0.1, 0.865], [0.13, 0.1, 1.0], [0.166, 0.345, 1.0], [0.166, 0.345, 1.0]])
    state[:, 26] = -1.0
    state[:, 28:30] = 0.023
    state[:, 32:35] = state[:, 21:24]
    state[:, 48] = torch.tensor([-1.0, 1.0, 1.0, 1.0])
    state[:3, 50] = 1.0
    state[3, 49] = 1.0
    actions = expert_action(state)
    assert torch.isfinite(actions).all()
    assert actions.shape == (4, 7)
    torch.testing.assert_close(actions[:, -1], torch.tensor([1.0, 1.0, -1.0, 1.0]))
    assert actions[2, 2] > 0  # withdraw while opening


@pytest.mark.requires_genesis
@pytest.mark.skipif(int(version("rsl-rl-lib").split(".")[0]) < 5, reason="Gaussian std_range requires rsl-rl >= 5")
def test_shared_runner_bounds_noise_and_previous_actions_after_config_round_trip(tmp_path):
    cfg = make_config(num_envs=4)
    path = str(tmp_path / "config.json")
    cfg.save_as_json(path, lock_config=False)
    cfg = load_learner_config(path).updated()
    assert cfg.runner_options.algorithm.entropy_coef == pytest.approx(0.0015)
    env = RslRlVecEnvWrapper.from_config(cfg)
    try:
        runner = make_rsl_rl_runner(env, log_dir=str(tmp_path))
        dist = runner.alg.actor.distribution
        # Exercise the actual distribution even if an optimizer step overshoots the limits.
        with torch.no_grad():
            dist.log_std_param.copy_(torch.tensor([-12.0, 9.0, 0.0, 1.0, 0.0, 0.0, 1.0], device=env.device))
            dist.update(torch.zeros((4, 7), device=env.device))
            torch.testing.assert_close(dist.std[0, :2], torch.tensor([0.06, 1.0], device=env.device))

            actions = torch.full((4, 7), 12.0, device=env.device)
            actions[1::2].neg_()
            samples = actions.clone()
            obs, _, _, _ = env.step(actions)
            # PPO stores the original samples for the log probabilities.
            torch.testing.assert_close(actions, samples)
            goals = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=env.device).repeat(2, 1)
            for key in ("policy", "critic"):
                assert obs[key].shape == (4, 51)
                torch.testing.assert_close(obs[key][:, -9:-2], samples.clamp(-2.5, 2.5))
                torch.testing.assert_close(obs[key][:, -2:], goals)
    finally:
        env.close()
