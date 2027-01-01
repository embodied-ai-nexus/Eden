"""Shared entry points for learning with one task or a planned batch."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Protocol, TypeAlias

import torch

import eden as en
from eden.envs.base import env_class_for_config
from eden.envs.grouped import BatchEnvOptions, GroupedEnv, GroupedRLConfig
from eden.options import EnvOptions
from eden.types import LearnerAction, LearnerStep, VecEnvObs, VecEnvReset
from eden.utils.configs import EdenRLConfig, SavedConfig
from eden.utils.random import apply_run_seed

LearnerConfig: TypeAlias = EdenRLConfig | GroupedRLConfig


class _ActionView(Protocol):
    @property
    def total_action_dim(self) -> int: ...

    @property
    def action_term_dim(self) -> list[int]: ...

    @property
    def active_terms(self) -> list[str]: ...

    @property
    def action(self) -> torch.Tensor: ...


class _ObservationView(Protocol):
    @property
    def group_term_names(self) -> dict[str, list[str]]: ...

    @property
    def group_obs_dim(self) -> dict[str, tuple[int, ...] | list[tuple[int, ...]]]: ...

    @property
    def update_intervals(self) -> dict[tuple[str, str], int]: ...

    def compute(self) -> VecEnvObs: ...


class _TerminationView(Protocol):
    @property
    def solver_errors(self) -> torch.Tensor: ...


class _RewardView(Protocol):
    @property
    def group_term_names(self) -> dict[str, list[str]]: ...

    def get_group_reward(self, group: str) -> torch.Tensor: ...


class LearnerEnv(Protocol):
    """The built, vectorized surface shared by Eden's learning wrappers.

    One row per global environment. Simulation handles and arbitrary manager methods
    stay with the individual scenes. A physics-only batch cannot supply rewards.
    """

    episode_length_buf: torch.Tensor
    common_step_counter: int

    @property
    def num_envs(self) -> int: ...

    @property
    def unwrapped(self) -> LearnerEnv: ...

    @property
    def is_built(self) -> bool: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def dt(self) -> float: ...

    @property
    def training(self) -> bool: ...

    @property
    def max_episode_length(self) -> int: ...

    @property
    def env_options(self) -> EnvOptions | BatchEnvOptions: ...

    @property
    def config(self) -> LearnerConfig: ...

    @property
    def action_manager(self) -> _ActionView: ...

    @property
    def observation_manager(self) -> _ObservationView: ...

    @property
    def termination_manager(self) -> _TerminationView: ...

    @property
    def reward_manager(self) -> _RewardView: ...

    def reset(self, envs_idx: slice | torch.Tensor | None = None, *, seed: int | None = None) -> VecEnvReset: ...
    def step(self, action: LearnerAction | None = None) -> LearnerStep: ...
    def seed(self, seed: int) -> int: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...
    def summary(self) -> str: ...
    def destroy(self) -> None: ...


def load_learner_config(path: str) -> LearnerConfig:
    """Restore a saved RL task or batch, including concrete task types and any explicit plan."""
    cfg = SavedConfig.load_from_file(path)
    if not isinstance(cfg, (EdenRLConfig, GroupedRLConfig)):
        raise TypeError(f"{path} contains {type(cfg).__name__}. Save an EdenRLConfig or GroupedRLConfig for learning.")
    cfg.check_bindings()
    return cfg


def _build_learner_env(cfg: LearnerConfig, *, seed: int | None, show_viewer: bool, eval_mode: bool) -> LearnerEnv:
    """Build once. Ownership transfers to either the context manager or the calling wrapper."""
    if not isinstance(cfg, (EdenRLConfig, GroupedRLConfig)):
        raise TypeError(f"Expected an EdenRLConfig or GroupedRLConfig for learning, got {type(cfg).__name__}.")
    if seed is not None:
        apply_run_seed(seed)
    if isinstance(cfg, GroupedRLConfig):
        env = GroupedEnv.from_config(cfg, show_viewer=show_viewer, eval_mode=eval_mode)
    else:
        env = env_class_for_config(cfg).from_config(cfg, show_viewer=show_viewer, eval_mode=eval_mode)
    try:
        env.build()
    except BaseException:
        try:
            env.destroy()
        except Exception as exc:
            en.logger.warning(f"Failed to destroy the partially built learner environment: {exc}")
        raise
    return env


@contextmanager
def make_learner_env(
    cfg: LearnerConfig, *, seed: int | None = None, show_viewer: bool = False, eval_mode: bool = False
) -> Generator[LearnerEnv, None, None]:
    """Build a learner and release its scenes on context exit, including after exceptions.

    Call reset() before the first step. A supplied seed seeds the run before construction.
    Grouped learners require headless operation. Use a library wrapper's from_config
    instead when that wrapper should own the environment.
    """
    env = _build_learner_env(cfg, seed=seed, show_viewer=show_viewer, eval_mode=eval_mode)
    try:
        yield env
    finally:
        env.destroy()
