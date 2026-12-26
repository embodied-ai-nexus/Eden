"""RLinf extension for state-based control of registered Eden tasks.

---
tier: recipe
capabilities: [rl.rlinf, rl.gymnasium, task.reaching, robot.yam]
hardware: cpu
optional_deps: [rlinf]
run: uv run python examples/recipes/rl_libraries/rlinf_env.py -c
---

Run this file to roll out an untrained RLinf MLP on Reacher.
Set RLINF_EXT_MODULE=examples.recipes.rl_libraries.rlinf_env in the launcher and
workers. See docs/guides/rl-libraries.md for the RLinf revision and configuration.
"""

import argparse
from typing import Any

from rlinf.envs import ActionContext, EnvConfigPolicy, VectorEnv, register_env


def register() -> None:
    """RLinf calls this hook once per process. Only environment workers initialize Genesis."""
    register_env("eden", config_policy=EnvConfigPolicy(supports_offload=False))(EdenEnv)


class EdenEnv(VectorEnv):
    """One Eden scene per RLinf shard, with same-step auto-reset and one action per control step."""

    supports_state_offload = False

    def __init__(self, cfg: Any, num_envs: int, seed_offset: int = 0):
        import genesis as gs

        import eden as en
        from eden.envs.wrappers.gymnasium_env import GymnasiumVecEnvWrapper
        from eden.tasks import TASK_REGISTRY

        if not cfg.get("auto_reset", True) or cfg.get("ignore_terminations", False):
            raise ValueError("Eden requires auto_reset=true and ignore_terminations=false.")
        params = cfg["init_params"]
        if num_envs < 1:
            raise ValueError("num_envs must be positive.")
        if not getattr(gs, "_initialized", False):
            en.init(backend=gs.cpu if params.get("cpu", False) else gs.gpu)

        task = TASK_REGISTRY.build(params["task"], **params.get("modifiers", {}))
        task.env_options.num_envs = num_envs
        self.num_envs = num_envs
        self.env = GymnasiumVecEnvWrapper.from_config(
            task,
            seed=cfg.get("seed", 0) + seed_offset,
            clip_actions=params.get("clip_actions"),
            eval_mode=cfg.get("is_eval", False),
        )
        self.device = self.env.env.device
        space = self.env.single_observation_space.spaces.get("policy")
        if space is None or space.shape is None or len(space.shape) != 1:
            self.close()
            raise ValueError("RLinf state policies require a flat, concatenated 'policy' observation group.")

    def reset(self, *, seed=None, options=None, env_ids=None):
        if env_ids is not None:
            raise ValueError("Eden auto-resets individual environments. Call reset() for a full reset.")
        obs, info = self.env.reset(seed=seed, options=options or None)
        return {"states": obs["policy"]}, info

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        """Keep tensors on device. The gymnasium wrapper handles dtype, device and clipping."""
        return raw_chunk_actions

    def chunk_step(self, chunk_actions):
        if chunk_actions.shape != (self.num_envs, 1, *self.env.single_action_space.shape):
            raise ValueError("Expected (num_envs, 1, action_dim). Set num_action_chunks=1 for Eden auto-reset.")
        return super().chunk_step(chunk_actions)

    def step(self, actions):
        from eden.envs.wrappers.core import time_outs

        obs, reward, terminated, truncated, info = self.env.step(actions)
        episode = info["episode"]
        # A failure on the last step is terminal, even when the time limit also fired.
        truncated = time_outs(terminated, truncated)
        final = {
            "final_observation": {"states": info["final_obs"]["policy"]},
            "_final_observation": info["_final_obs"],
            "final_info": {"episode": {"return": episode["r"], "episode_len": episode["l"]}},
            "_final_info": info["_episode"],
        }
        return {"states": obs["policy"]}, reward, terminated, truncated, final

    def close(self) -> None:
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--cpu", action="store_true", help="Run the scene and policy on CPU.")
    parser.add_argument("-b", "--num-envs", type=int, default=32, help="Number of parallel environments.")
    parser.add_argument("-s", "--steps", type=int, default=64, help="Number of control steps.")
    args = parser.parse_args()

    from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy

    import eden as en

    cfg = {"init_params": {"task": "reacher", "cpu": args.cpu, "clip_actions": 1.0}}
    env = EdenEnv(cfg, num_envs=4 if en.is_smoke() else args.num_envs)
    try:
        obs, _ = env.reset()
        policy = MLPPolicy(
            obs_dim=obs["states"].shape[-1],
            action_dim=env.env.single_action_space.shape[0],
            num_action_chunks=1,
            add_value_head=True,
            add_q_head=False,
        ).to(obs["states"].device)
        steps = 5 if en.is_smoke() else args.steps
        for _ in range(steps):
            actions, _ = policy.predict_action_batch(obs)
            observations, _, _, _, _ = env.chunk_step(actions)
            obs = observations[-1]
        print(f"Collected {env.num_envs * steps} transitions with an untrained RLinf policy.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
