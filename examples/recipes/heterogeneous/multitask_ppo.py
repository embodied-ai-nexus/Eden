"""Train one goal-conditioned PPO policy to lift a cube and place a can.

---
tier: recipe
capabilities: [scene.heterogeneous, task.manipulation, robot.franka, rl.rsl_rl]
hardware: cpu
optional_deps: []
run: uv run python examples/recipes/heterogeneous/multitask_ppo.py -c -b 8 -s 2
---

For a full run use --warm-start -b 2048 -s 200 -o logs/lift_and_place_can.
Omit --warm-start for PPO from scratch. This can plateau at grasping the can.
Import this module before loading its saved config to register the goal observation.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import eden as en

# isort: split
import genesis as gs
import torch

from eden.envs import GroupedRLConfig
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper, make_rsl_rl_runner
from eden.learning.wrappers.rsl_rl.fixed_normalization import RslRlFixedNormalizationActorOptions
from eden.managers.observation_manager import OBSERVATION_TERM_REGISTRY, ObservationTerm
from eden.options.learning.rsl_rl import RslRlGaussianDistributionOptions
from eden.tasks import TASK_REGISTRY
from eden.tasks.robosuite import custom_terms
from eden.tasks.robosuite.common import TABLE_TOP_Z

LIFT, PLACE_CAN = 0, 1
GOALS = ("lift", "place_can")
LAYOUT_GOALS = (PLACE_CAN, LIFT)  # Goal IDs deliberately differ from layout IDs.


@OBSERVATION_TERM_REGISTRY.register()
class ManipulationGoal(ObservationTerm):
    """A fixed one-hot goal per task, independent of the physical scene index."""

    goal_id: int = LIFT

    def build(self) -> None:
        if not 0 <= self.goal_id < len(GOALS):
            raise ValueError(f"Unknown goal {self.goal_id}. Expected an index into {GOALS}.")
        self._goal = torch.zeros((self.num_envs, len(GOALS)), device=self.device)
        self._goal[:, self.goal_id] = 1.0

    def compute(self) -> torch.Tensor:
        return self._goal


def make_config(
    num_envs: int = 8, *, device: str = "cpu", iterations: int = 2, warm_start: bool = False
) -> GroupedRLConfig:
    if num_envs < 2 or num_envs % 2 or iterations < 1:
        raise ValueError("Use an even positive number of rows and a positive number of iterations.")
    lift = TASK_REGISTRY.build("robosuite_lift")
    place = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    # Balance the two tasks at a maximum rate of 1 and favor lifting over the table.
    lift.reward_options.reaching.weight = 0.25
    lift.reward_options.grasping.weight = 0.10
    lift.reward_options.lifting.weight = 0.45
    lift.reward_options.centered = custom_terms.HoverOverPoint.configure(
        object_name="cube", point_xy=(0.0, 0.0), lift_height=TABLE_TOP_Z + 0.04, coef=4.0, weight=0.20
    )
    tasks = [place, lift]
    for task, goal in zip(tasks, LAYOUT_GOALS, strict=True):
        for group in (task.observation_options.policy, task.observation_options.critic):
            group.goal = ManipulationGoal.configure(goal_id=goal)

    cfg = GroupedRLConfig.from_configs(
        tasks, num_envs=num_envs, env_scene_idx=[0, 1] * (num_envs // 2), compatibility="interface"
    )
    opts = cfg.runner_options
    opts.experiment_name = "lift_and_place_can"
    opts.device = device
    opts.logger = "tensorboard"
    opts.seed = 42
    opts.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    opts.max_iterations = iterations
    opts.keep_last_checkpoints = 5
    # IK applies tanh and the gripper reads the sign. Bound both Gaussian exploration
    # and the raw previous-action feedback without clipping PPO's stored samples.
    distribution = RslRlGaussianDistributionOptions(init_std=0.1 if warm_start else 0.9, std_range=(0.06, 1.0))
    if warm_start:
        opts.actor = RslRlFixedNormalizationActorOptions(distribution_cfg=distribution)
        # Take small PPO steps to preserve the side grasp and release learned from demonstrations.
        opts.algorithm.learning_rate = 2e-5
        opts.algorithm.desired_kl = 0.003
    else:
        opts.actor.distribution_cfg = distribution
    opts.algorithm.entropy_coef = 0.0015
    opts.clip_actions = 2.5
    cfg.check_bindings()
    return cfg


def train(cfg: GroupedRLConfig, output: Path) -> None:
    cfg.save_as_json(str(output / "config.json"), lock_config=False)
    env = RslRlVecEnvWrapper.from_config(cfg)
    try:
        obs, _ = env.reset()
        goals = torch.tensor(LAYOUT_GOALS, device=env.device)[env.unwrapped.env_scene_idx]
        expected = torch.eye(len(GOALS), device=env.device)[goals]
        for key in ("policy", "critic"):
            torch.testing.assert_close(obs[key][:, -len(GOALS) :], expected)
        runner = make_rsl_rl_runner(env, log_dir=str(output))
        if isinstance(cfg.runner_options.actor, RslRlFixedNormalizationActorOptions):
            if __package__:
                from examples.recipes.heterogeneous._multitask_demos import initialize_actor
            else:
                from _multitask_demos import initialize_actor
            initialize_actor(env, runner, output)
        runner.learn(num_learning_iterations=cfg.runner_options.max_iterations, init_at_random_ep_len=True)
    finally:
        env.close()


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("-c", "--cpu", action="store_true", help="Simulate and learn on CPU.")
    parser.add_argument("-b", "--num-envs", type=int, default=8, help="Even number of rows across the two tasks.")
    parser.add_argument("-s", "--steps", type=int, default=2, help="Number of PPO iterations.")
    parser.add_argument("--warm-start", action="store_true", help="Initialize the actor from simulated demonstrations.")
    parser.add_argument("-o", "--output-dir", type=Path, help="New run directory. By default discard the smoke run.")
    args = parser.parse_args()
    if en.is_smoke():
        args.num_envs, args.steps = 8, 2
    with TemporaryDirectory() as tmp:
        output = args.output_dir or Path(tmp)
        if args.output_dir is not None:
            output.mkdir(parents=True, exist_ok=False)
        en.init(backend=gs.cpu if args.cpu else gs.gpu, log_root_path=str(output), logging_level=30)
        cfg = make_config(
            args.num_envs, device="cpu" if args.cpu else "cuda:0", iterations=args.steps, warm_start=args.warm_start
        )
        train(cfg, output)


if __name__ == "__main__":
    main()
