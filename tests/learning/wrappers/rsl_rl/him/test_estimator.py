"""The HIM estimator with a custom trailing privileged target."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from eden.learning.wrappers.rsl_rl.him import HIMActorCritic, HIMEstimator


def test_estimator_learns_a_custom_target() -> None:
    torch.manual_seed(0)
    estimator = HIMEstimator(
        temporal_steps=5,
        num_one_step_obs=12,
        latent_dim=16,
        target_skip_dim=2,
        target_dim=10,
        learning_rate=3e-3,
    )
    history = torch.randn(32, 60)
    target = torch.sigmoid(history[:, :10] * 1.5)
    next_critic = torch.cat([torch.randn(32, 12), target], dim=-1)

    initial_loss, _ = estimator.update(history, next_critic)
    for _ in range(20):
        final_loss, _ = estimator.update(history, next_critic)
    assert final_loss < initial_loss * 0.5


def test_estimator_rejects_an_empty_target() -> None:
    with pytest.raises(ValueError, match="target_dim >= 1"):
        HIMEstimator(temporal_steps=5, num_one_step_obs=12, target_dim=0)


def test_actor_accepts_a_custom_target() -> None:
    obs = TensorDict({"policy": torch.zeros(4, 60), "critic": torch.zeros(4, 22)}, batch_size=[4])
    actor_critic = HIMActorCritic.from_groups(
        obs,
        "policy",
        "critic",
        num_actions=8,
        actor_hidden_dims=(64, 64),
        critic_hidden_dims=(64, 64),
        activation="elu",
        init_noise_std=1.0,
        target_skip_dim=2,
        target_dim=10,
    )
    assert actor_critic.act_inference(obs).shape == (4, 8)
