"""Exercise the optional RLinf extension against a real Eden scene."""

import pytest
import torch

from tests.envs.conftest import EnvsTraceMetric
from tests.envs.wrappers.conftest import ending, gym_pendulum_config


@pytest.mark.requires_genesis
def test_rlinf_auto_reset_and_timeout_bootstrap(registered_pendulum, monkeypatch):
    rlinf = pytest.importorskip("rlinf.envs")
    if not hasattr(rlinf, "EnvRegistry"):
        pytest.skip("Requires the RLinf VectorEnv registry")

    monkeypatch.setenv("RLINF_EXT_MODULE", "eden.envs.wrappers.rlinf_env")
    manifest = rlinf.EnvRegistry.get("eden")
    assert manifest.batched
    assert not rlinf.EnvRegistry.get_config_policy("eden").supports_offload
    cfg = {"auto_reset": True, "init_params": {"task": registered_pendulum, "cpu": True}}
    factory = manifest.resolve_env_cls(cfg)
    with pytest.raises(ValueError, match="precision"):
        factory(cfg={**cfg, "init_params": {**cfg["init_params"], "precision": "16"}}, num_envs=2)
    env = factory(cfg=cfg, num_envs=2, seed_offset=1)
    try:
        assert isinstance(env, rlinf.VectorEnv)
        obs, _ = env.reset()
        assert obs["states"].shape == (2, 2)
        assert obs["states"].dtype == torch.float32
        with pytest.raises(ValueError, match="num_action_chunks=1"):
            env.chunk_step(torch.ones(2, 2, 1))

        task = env.env
        actions = torch.ones(2, 1, 1)
        for _ in range(task.max_episode_length - 1):
            env.chunk_step(actions)
        with ending(task, [True, False]):
            observations, rewards, terminated, truncated, infos = env.chunk_step(actions)
        assert rewards.shape == (2, 1)
        assert rewards.dtype == observations[0]["states"].dtype == torch.float32
        assert infos[0]["final_observation"]["states"].dtype == torch.float32
        assert terminated.tolist() == [[True], [False]]
        assert truncated.tolist() == [[False], [True]]
        assert observations[0]["states"].abs().sum() == 0
        assert infos[0]["final_observation"]["states"][1].abs().sum() > 0
        assert infos[0]["_final_observation"].all()
        episode = infos[0]["final_info"]["episode"]
        assert "success_at_end" not in episode
        assert episode["episode_len"].tolist() == [task.max_episode_length] * 2
        _, _, _, _, next_info = env.chunk_step(actions)
        assert not next_info[0]["_final_info"].any()
        assert episode["episode_len"].tolist() == [task.max_episode_length] * 2
    finally:
        env.close()


@pytest.mark.requires_genesis
def test_rlinf_bootstraps_live_rows_and_reports_only_finished_successes(pendulum_file):
    rlinf = pytest.importorskip("rlinf.envs")
    if not hasattr(rlinf, "EnvRegistry"):
        pytest.skip("Requires the RLinf VectorEnv registry")

    from eden.envs.wrappers.rlinf_env import RlinfVecEnvWrapper
    from eden.options import MetricManagerOptions

    config = gym_pendulum_config(pendulum_file, num_envs=2)
    config.metric_options = MetricManagerOptions(metric=EnvsTraceMetric.configure())
    env = RlinfVecEnvWrapper.from_config(config)
    try:
        env.reset()
        env.env.episode_length_buf[0] = env.env.max_episode_length - 1
        actions = torch.ones(2, 1, 1)
        obs, _, _, truncated, infos = env.chunk_step(actions)
        assert truncated.tolist() == [[True], [False]]
        assert infos[0]["_final_observation"].tolist() == [True, False]
        final = infos[0]["final_observation"]["states"]
        assert obs[0]["states"][0].abs().sum() == 0 < final[0].abs().sum()
        assert final[1].abs().sum() > 0
        torch.testing.assert_close(final[1], obs[0]["states"][1])

        success = infos[0]["final_info"]["episode"]["success_at_end"]
        with ending(env.env, [False, True]):
            _, _, _, _, next_infos = env.chunk_step(actions)
        assert success.tolist() == [True, False]
        assert next_infos[0]["final_info"]["episode"]["success_at_end"].tolist() == [False, True]
    finally:
        env.close()
