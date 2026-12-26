"""Exercise the optional RLinf extension against a real Eden scene."""

import pytest
import torch

from tests.envs.wrappers.conftest import ending, gym_pendulum_config


@pytest.mark.requires_genesis
def test_rlinf_auto_reset_and_timeout_bootstrap(pendulum_file, task_registry_alias, monkeypatch):
    rlinf = pytest.importorskip("rlinf.envs")
    if not hasattr(rlinf, "EnvRegistry"):
        pytest.skip("Requires the RLinf VectorEnv registry")

    from eden.utils.configs import EdenRLConfig

    defaults = gym_pendulum_config(pendulum_file)

    class Pendulum(EdenRLConfig):
        env_options: type(defaults.env_options) = defaults.env_options
        scene_options: type(defaults.scene_options) = defaults.scene_options
        action_options: type(defaults.action_options) = defaults.action_options
        observation_options: type(defaults.observation_options) = defaults.observation_options
        reward_options: type(defaults.reward_options) = defaults.reward_options
        termination_options: type(defaults.termination_options) = defaults.termination_options

    task_registry_alias(Pendulum, "rlinf_pendulum_test")
    monkeypatch.setenv("RLINF_EXT_MODULE", "examples.recipes.rl_libraries.rlinf_env")
    manifest = rlinf.EnvRegistry.get("eden")
    assert manifest.batched
    assert not rlinf.EnvRegistry.get_config_policy("eden").supports_offload
    cfg = {"auto_reset": True, "init_params": {"task": "rlinf_pendulum_test", "cpu": True}}
    env = manifest.resolve_env_cls(cfg)(cfg=cfg, num_envs=2, seed_offset=1)
    try:
        obs, _ = env.reset()
        assert obs["states"].shape == (2, 2)
        with pytest.raises(ValueError, match="num_action_chunks=1"):
            env.chunk_step(torch.ones(2, 2, 1))

        task = env.env.env
        actions = torch.ones(2, 1, 1)
        for _ in range(task.max_episode_length - 1):
            env.chunk_step(actions)
        with ending(task, [True, False]):
            observations, rewards, terminated, truncated, infos = env.chunk_step(actions)
        assert rewards.shape == (2, 1)
        assert terminated.tolist() == [[True], [False]]
        assert truncated.tolist() == [[False], [True]]
        assert observations[0]["states"].abs().sum() == 0
        assert infos[0]["final_observation"]["states"][1].abs().sum() > 0
        assert infos[0]["_final_observation"].all()
        episode = infos[0]["final_info"]["episode"]
        assert episode["episode_len"].tolist() == [task.max_episode_length] * 2
        _, _, _, _, next_info = env.chunk_step(actions)
        assert not next_info[0]["_final_info"].any()
        assert episode["episode_len"].tolist() == [task.max_episode_length] * 2
    finally:
        env.close()
