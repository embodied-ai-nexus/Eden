"""Roll out an untrained RLinf MLP on Eden's Reacher task.

---
tier: recipe
capabilities: [rl.rlinf, task.reaching, robot.yam]
hardware: cpu
optional_deps: [rlinf]
run: uv run python examples/recipes/rl_libraries/rlinf_env.py -c
---

See docs/guides/rl-libraries.md for installation and RLinf worker configuration.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--cpu", action="store_true", help="Run the scene and policy on CPU.")
    parser.add_argument("-b", "--num-envs", type=int, default=32, help="Number of parallel environments.")
    parser.add_argument("-s", "--steps", type=int, default=64, help="Number of control steps.")
    args = parser.parse_args()

    import genesis as gs
    from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy

    import eden as en

    from eden.envs.wrappers.rlinf_env import RlinfVecEnvWrapper
    from eden.tasks import TASK_REGISTRY

    en.init(backend=gs.cpu if args.cpu else gs.gpu)
    cfg = TASK_REGISTRY.build("reacher")
    cfg.env_options.num_envs = 4 if en.is_smoke() else args.num_envs
    env = RlinfVecEnvWrapper.from_config(cfg, clip_actions=1.0, seed=0)
    try:
        obs, _ = env.reset()
        policy = MLPPolicy(
            obs_dim=obs["states"].shape[-1],
            action_dim=env.single_action_space.shape[0],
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
