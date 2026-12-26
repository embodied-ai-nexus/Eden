"""RLinf's batched state interface for Eden tasks.

Set RLINF_EXT_MODULE=eden.envs.wrappers.rlinf_env to let RLinf build one
scene per shard, or call RlinfVecEnvWrapper.from_config directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.envs import ActionContext, EnvConfigPolicy, VectorEnv, register_env

from eden.envs.wrappers.core import time_outs
from eden.envs.wrappers.vec_env_mixin import VecEnvMixin

if TYPE_CHECKING:
    from collections.abc import Mapping

    from eden.envs.base import RLEnvBase
    from eden.utils.configs import EdenRLConfig


class RlinfVecEnvWrapper(VecEnvMixin, VectorEnv):
    """Expose a flat policy group as RLinf states with same-step auto-reset.

    One action per chunk keeps the final observation aligned with the done
    mask. Only scenes built by from_config are destroyed by close.
    """

    supports_state_offload = False

    def __init__(self, env: RLEnvBase, *, clip_actions: float | None = None):
        self._init_vec_env(
            env,
            clip_actions=clip_actions,
            final_observations=True,
            random_episode_starts=False,
            observation_groups=("policy",),
        )
        shape = self.group_space("policy").shape
        if shape is None or len(shape) != 1:
            raise ValueError("RLinf requires a flat 'policy' group. Set concatenate_terms=True.")
        self.num_envs = env.num_envs
        self.device = self._sim_device

    @classmethod
    def from_config(
        cls,
        cfg: EdenRLConfig,
        *,
        clip_actions: float | None = None,
        seed: int | None = None,
        show_viewer: bool = False,
        eval_mode: bool = False,
    ) -> RlinfVecEnvWrapper:
        """Build an Eden task with final observations enabled for time-limit bootstrapping."""
        return cls._from_config(
            cfg,
            clip_actions=clip_actions,
            observation_groups=("policy",),
            record_final_observations=True,
            seed=seed,
            show_viewer=show_viewer,
            eval_mode=eval_mode,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None, env_ids: Any = None):
        if env_ids is not None or options:
            raise ValueError("Eden resets individual environments automatically. Use reset(seed=...) for a full reset.")
        obs, log = self._reset_env(seed)
        return self._states(obs), {"log": log}

    @staticmethod
    def _states(obs):
        # RLinf's state policy runs in float32 even for a double-precision physics worker.
        return {"states": obs["policy"].float()}

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        """Preserve device tensors. VecEnvMixin handles dtype, device and clipping."""
        return raw_chunk_actions

    def chunk_step(self, chunk_actions: Any):
        if chunk_actions.shape != (self.num_envs, 1, *self.single_action_space.shape):
            raise ValueError("Expected (num_envs, 1, action_dim). Set num_action_chunks=1 for Eden auto-reset.")
        return super().chunk_step(chunk_actions)

    def step(self, actions: Any):
        obs, reward, terminated, truncated, info = self._step_env(actions)
        states = self._states(obs)
        done = info["_episode"]
        # RLinf bootstraps the entire batch at a rollout boundary. Keep live rows intact
        # when another row resets, and leave invalid solver rows masked by VecEnvMixin.
        final_states = info["final_obs"]["policy"].float().where(done[:, None], states["states"])
        episode = {"return": info["episode"]["r"], "episode_len": info["episode"]["l"]}
        if self.env.metric_manager is not None:
            metrics, healthy = self.env.metric_manager.last_episode()
            if "Metrics/Success" in metrics:
                episode["success_at_end"] = done & healthy & metrics["Metrics/Success"].bool()
        final = {
            "final_observation": {"states": final_states},
            "_final_observation": info["_final_obs"],
            "final_info": {"episode": episode},
            "_final_info": done,
        }
        return states, reward.float(), terminated, time_outs(terminated, truncated), final

    def close(self) -> None:
        self._close_env()


def make_vec_env(cfg: Mapping[str, Any], num_envs: int, seed_offset: int = 0) -> RlinfVecEnvWrapper:
    """Build the task selected by an RLinf worker, using its shard size and seed offset."""
    if not cfg.get("auto_reset", True) or cfg.get("ignore_terminations", False):
        raise ValueError("Eden requires auto_reset=true and ignore_terminations=false.")
    if num_envs < 1:
        raise ValueError("num_envs must be positive.")

    import eden as en
    import genesis as gs
    import torch

    from eden.tasks import TASK_REGISTRY

    params = cfg["init_params"]
    precision = str(params.get("precision", "32"))
    if precision not in ("32", "64"):
        raise ValueError(f"Expected init_params.precision '32' or '64', got {precision!r}.")
    if not getattr(gs, "_initialized", False):
        en.init(backend=gs.cpu if params.get("cpu", False) else gs.gpu, precision=precision)
    elif "precision" in params and gs.tc_float != (torch.float64 if precision == "64" else torch.float32):
        raise ValueError(f"Genesis already uses {gs.tc_float}. Start a fresh worker for precision={precision}.")
    task = TASK_REGISTRY.build(params["task"], **params.get("modifiers", {}))
    task.env_options.num_envs = num_envs
    return RlinfVecEnvWrapper.from_config(
        task,
        seed=cfg.get("seed", 0) + seed_offset,
        clip_actions=params.get("clip_actions"),
        eval_mode=cfg.get("is_eval", False),
    )


def register() -> None:
    """Register the batched factory without initializing Genesis on the launcher."""
    register_env("eden", batched=True, config_policy=EnvConfigPolicy(supports_offload=False))(make_vec_env)
