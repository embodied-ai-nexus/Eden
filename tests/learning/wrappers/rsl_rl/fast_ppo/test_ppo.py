"""Tests for FastPPO options, translation, training step, and checkpoint resume."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from eden.learning.wrappers.rsl_rl.fast_ppo import RslRlFastPpoAlgorithmOptions
from eden.options.learning.rsl_rl.rl import (
    RslRlActorOptions,
    RslRlCriticOptions,
    RslRlOnPolicyRunnerOptions,
    RslRlPpoAlgorithmOptions,
)
from eden.options.learning.rsl_rl.translate import (
    detect_rsl_rl_version,
    translate_runner_dict,
    translate_runner_dict_to_v3,
    translate_runner_dict_to_v4,
)


def test_fast_ppo_options_for_inference_and_translation():
    opt = RslRlOnPolicyRunnerOptions(
        actor=RslRlActorOptions(),
        critic=RslRlCriticOptions(),
        algorithm=RslRlFastPpoAlgorithmOptions(
            learning_rate=3e-4,
            use_mixed_precision=True,
            use_cuda_graph=True,
        ),
        torch_compile_mode="default",
    )
    raw = opt.dict()
    assert raw["algorithm"]["class_name"] == "eden.learning.wrappers.rsl_rl.fast_ppo.ppo:FastPPO"
    assert raw["algorithm"]["use_mixed_precision"] is True
    assert raw["torch_compile_mode"] == "default"

    if detect_rsl_rl_version() >= (6, 0, 0):
        d6 = translate_runner_dict(raw, algorithm=opt.algorithm)
        assert d6["torch_compile_mode"] == "default"
        assert d6["algorithm"]["use_mixed_precision"] is True

    for legacy in (translate_runner_dict_to_v3(raw), translate_runner_dict_to_v4(raw)):
        assert "torch_compile_mode" not in legacy
        assert "use_mixed_precision" not in legacy.get("algorithm", {})

    replay = opt.algorithm.for_inference()
    assert type(replay) is RslRlPpoAlgorithmOptions
    assert replay.class_name == "PPO"
    assert replay.learning_rate == pytest.approx(3e-4)


def _make_fast_ppo(device: str) -> tuple[object, TensorDict]:
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    from eden.learning.wrappers.rsl_rl.fast_ppo.ppo import FastPPO

    num_envs, obs_dim, act_dim, horizon = 8, 6, 3, 4
    obs = TensorDict({"policy": torch.randn(num_envs, obs_dim, device=device)}, batch_size=[num_envs], device=device)
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(
        obs,
        obs_groups,
        "actor",
        act_dim,
        hidden_dims=[16],
        activation="elu",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"},
    ).to(device)
    critic = MLPModel(obs, obs_groups, "critic", 1, hidden_dims=[16], activation="elu").to(device)
    storage = RolloutStorage("rl", num_envs, horizon, obs, [act_dim], device)
    alg = FastPPO(
        actor=actor,
        critic=critic,
        storage=storage,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-3,
        schedule="adaptive",
        desired_kl=0.01,
        use_mixed_precision=(device == "cuda"),
        use_cuda_graph=True,
        device=device,
    )
    return alg, obs


@pytest.mark.skipif(detect_rsl_rl_version() < (6, 0, 0), reason="FastPPO needs rsl-rl-lib >= 6.0.0")
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_fast_ppo_rollout_update_and_checkpoint_resume(device: str):
    alg, obs = _make_fast_ppo(device)
    num_envs = obs.batch_size[0]

    for _ in range(3):
        with torch.inference_mode():
            for _ in range(4):
                actions = alg.act(obs)
                assert actions.shape == (num_envs, 3)
                rewards = torch.randn(num_envs, device=device)
                dones = torch.zeros(num_envs, dtype=torch.long, device=device)
                alg.process_env_step(obs, rewards, dones, {})
            alg.compute_returns(obs)
        losses, stats = alg.update()
        assert {"value", "surrogate", "entropy"} <= set(losses)
        assert "Optimizer/learning_rate" in stats

    # Save and reload into a fresh FastPPO; verify optimizer LR binding survives resume.
    ckpt = alg.save()
    alg2, obs2 = _make_fast_ppo(device)
    alg2.load(ckpt)
    if device == "cuda":
        assert alg2.optimizer.param_groups[0]["lr"] is alg2._lr_tensor
        assert alg2.optimizer.param_groups[0]["capturable"] is True
    with torch.inference_mode():
        for _ in range(4):
            alg2.act(obs2)
            alg2.process_env_step(
                obs2,
                torch.zeros(num_envs, device=device),
                torch.zeros(num_envs, dtype=torch.long, device=device),
                {},
            )
        alg2.compute_returns(obs2)
    losses2, _ = alg2.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses2.values())
    alg.release_cuda_graphs()
    alg2.release_cuda_graphs()
