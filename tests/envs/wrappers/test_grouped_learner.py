"""Switch the same learner between ordinary and interleaved Eden tasks."""

import pytest
import torch

from eden.envs.base import RLEnvBase, env_class_for_config
from eden.envs.grouped import GroupedEnv, GroupedRLConfig
from eden.envs.wrappers.gymnasium_env import GymnasiumVecEnvWrapper
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper, make_rsl_rl_runner
from eden.options import BoxOptions, GroupedEntityOptions, GroupedSceneOptions, SphereOptions, VariantSamplingOptions
from eden.tasks import TASK_REGISTRY
from tests.envs.wrappers.conftest import gym_pendulum_config, rsl_rl_runner_options


@pytest.fixture
def tasks(pendulum_file):
    cfg = gym_pendulum_config(pendulum_file, num_envs=4)
    cfg.runner_options = rsl_rl_runner_options()
    cfg.scene_options.item = GroupedEntityOptions(
        default_root_pos=(1.0, 0.0, 0.5), grouped_entities=[BoxOptions(), SphereOptions(radius=0.08)]
    )
    other = cfg.updated()
    other.scene_options.wall = BoxOptions(is_fixed_base=True, default_root_pos=(3.0, 0.0, 0.5))
    return [cfg, other]


def grouped(tasks):
    return GroupedRLConfig.from_configs(tasks, env_variant_idx=[1, 0, 1, 0])


def test_same_factory_for_single_and_grouped_tasks(tasks):
    def make(cfg):
        return env_class_for_config(cfg).from_config(cfg, show_viewer=False, eval_mode=True)

    single = make(tasks[0])
    batch = make(GroupedRLConfig.from_configs(tasks))
    assert isinstance(single, RLEnvBase)
    assert isinstance(batch, GroupedEnv)
    assert not single.training and not batch.training
    assert batch.num_envs == single.num_envs == 4
    assert batch.plan.env_variant_idx == (0, 0, 1, 1)


def test_task_validates_even_an_unassigned_layout_before_learning():
    pick = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    empty = pick.updated()
    empty.scene_options.remove_entity("can")
    layouts = GroupedSceneOptions(grouped_scenes=[pick.scene_options, empty.scene_options])
    assert layouts.plan(2).env_variant_idx == (0, 1)
    with pytest.raises(ValueError, match="Missing .*'can'"):
        env_class_for_config(empty).from_config(empty)

    cfg = GroupedRLConfig.from_configs([pick, empty], num_envs=2, weights=[1, 0])
    for validate in (cfg.check_bindings, lambda: env_class_for_config(cfg).from_config(cfg)):
        with pytest.raises(ValueError, match="Missing .*'can'") as error:
            validate()
        assert "tasks[1]" in error.value.__notes__[0]
    cfg.tasks[1].scene_options.can = pick.scene_options.can.updated()
    cfg.check_bindings()
    assert GroupedEnv.from_config(cfg).plan.env_variant_idx == (0, 0)


def test_individually_valid_tasks_must_still_share_a_policy_interface():
    can = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    milk = TASK_REGISTRY.build("robosuite_pick_place", object="milk")
    can.check_bindings()
    milk.check_bindings()
    cfg = GroupedRLConfig.from_configs([can, milk])
    with pytest.raises(ValueError, match="incompatible observation_options, reward_options"):
        cfg.check_bindings()
    with pytest.raises(ValueError, match="incompatible observation_options, reward_options"):
        GroupedEnv.from_config(cfg)


@pytest.mark.parametrize("factory", [GroupedRLConfig.from_configs, GroupedEnv.from_configs])
def test_infer_one_global_size_only_when_tasks_agree(tasks, factory):
    assert factory(tasks).env_options.num_envs == 4
    tasks[1].env_options.num_envs = 2
    with pytest.raises(ValueError, match="Pass num_envs"):
        factory(tasks)
    assert factory(tasks, num_envs=8).env_options.num_envs == 8


def test_grouping_does_not_alias_the_source_task_or_selectors(tasks):
    seed = tasks[0].runner_options.seed
    decimation = tasks[1].env_options.decimation
    ids = [1, 0, 1, 0]
    cfg = GroupedRLConfig.from_configs(tasks, env_variant_idx=ids)
    cfg.runner_options.seed = 123 if seed != 123 else 456
    cfg.tasks[1].env_options.decimation *= 2
    ids[0] = 0
    assert tasks[0].runner_options.seed == seed
    assert tasks[1].env_options.decimation == decimation
    assert cfg.grouping["env_variant_idx"] == [1, 0, 1, 0]
    repeated = GroupedRLConfig.from_configs([tasks[0], tasks[0]])
    repeated.tasks[1].env_options.decimation *= 2
    assert repeated.tasks[0].env_options.decimation == tasks[0].env_options.decimation


@pytest.mark.parametrize("build", [False, True])
def test_resolving_a_locked_config_preserves_runner_locks(tasks, build):
    cfg = grouped(tasks)
    cfg.lock()
    if build:
        GroupedEnv.from_config(cfg)
    else:
        cfg.check_bindings()
    for runner in (cfg.runner_options, cfg.tasks[0].runner_options):
        with pytest.raises(RuntimeError, match="locked"):
            runner.seed = 17


@pytest.mark.requires_genesis
@pytest.mark.parametrize("field", ["num_envs", "plan"])
def test_live_batch_keeps_its_planned_topology(tasks, field):
    replacement = 7 if field == "num_envs" else GroupedEnv.from_configs(tasks).plan
    with GroupedEnv.from_config(grouped(tasks)) as batch:
        with pytest.raises(AttributeError):
            setattr(batch, field, replacement)
        assert batch.num_envs == batch.gather(lambda child: child.episode_length_buf).numel() == 4
        assert batch.plan.env_variant_idx == tuple(batch.env_variant_idx.tolist()) == (1, 0, 1, 0)
        assert batch.state_dict()["scene_plan"] == batch.plan.fingerprint


def test_editing_automatically_planned_snapshot_recompiles(tasks):
    batch = GroupedEnv.from_configs(tasks, weights=[1, 3])
    snapshot = batch.config
    assert GroupedEnv.from_config(snapshot).plan == batch.plan
    snapshot.tasks[1].scene_options.wall.size = (0.25, 1.0, 0.6)
    assert GroupedEnv.from_config(snapshot).plan != batch.plan
    snapshot.env_options.num_envs = 8
    assert GroupedEnv.from_config(snapshot).plan.env_variant_idx == (0, 0, 1, 1, 1, 1, 1, 1)
    assert batch.plan.env_variant_idx == (0, 1, 1, 1)


def test_explicit_plan_preserves_task_and_entity_sampling(tasks):
    selectors = dict(
        weights=[1, 3],
        sampling=[VariantSamplingOptions(), VariantSamplingOptions(mode="random", variant_weights={"item": [0, 1]})],
        seed=17,
        asset_revision="v2",
    )
    plan = GroupedEnv.from_configs(tasks, **selectors).plan
    cfg = GroupedRLConfig.from_configs(tasks, plan=plan, **selectors)
    selectors["weights"][0] = 7
    tasks[1].scene_options.wall.size = (0.25, 1.0, 0.6)
    batch = GroupedEnv.from_config(cfg)
    assert batch.plan == plan
    snapshot = batch.config
    assert GroupedEnv.from_config(snapshot).plan == plan
    snapshot.env_options.num_envs = 8
    with pytest.raises(ValueError, match="ScenePlan does not match"):
        GroupedEnv.from_config(snapshot)


def _wrapper(name):
    if name == "rsl_rl":
        return RslRlVecEnvWrapper, {}
    if name == "gym":
        return GymnasiumVecEnvWrapper, {}
    if name == "sb3":
        pytest.importorskip("stable_baselines3")
        from eden.envs.wrappers.sb3_env import Sb3VecEnvWrapper

        return Sb3VecEnvWrapper, {"clip_actions": 1.0}
    if name == "skrl":
        pytest.importorskip("skrl")
        from eden.envs.wrappers.skrl_env import SkrlVecEnvWrapper

        return SkrlVecEnvWrapper, {"final_observations": True}
    pytest.importorskip("rl_games")
    from eden.envs.wrappers.rl_games_env import RlGamesVecEnvWrapper

    return RlGamesVecEnvWrapper, {}


@pytest.mark.requires_genesis
@pytest.mark.parametrize("name", ["rsl_rl", "gym", "sb3", "skrl", "rl_games"])
def test_same_rollout_and_timeout_at_each_global_row(tasks, name):
    wrapper, kwargs = _wrapper(name)
    if name == "rl_games":
        from eden.options.learning.rl_games import RlGamesPpoRunnerOptions

        for task in tasks:
            task.runner_options = RlGamesPpoRunnerOptions(device="cpu")
    action = torch.tensor([[0.11], [0.22], [0.33], [0.44]])

    def rollout(cfg):
        learner = wrapper.from_config(cfg, **kwargs)
        try:
            learner.reset()
            env = learner.env
            outputs = []
            for _ in range(11):
                result = learner.step(action.numpy() if name == "sb3" else action)
                obs, rewards, done = result[:3]
                if name in ("gym", "rsl_rl"):
                    obs = obs["policy"]
                if name in ("gym", "skrl"):
                    done = done | result[3]
                outputs.append(tuple(torch.as_tensor(item).clone() for item in (obs, rewards, done)))
            assert outputs[9][2].all() and not outputs[10][2].any()
            assert env.episode_length_buf.tolist() == [1] * 4
            return outputs
        finally:
            learner.close()
            assert not learner.env.is_built

    normal = rollout(tasks[0])
    interleaved = rollout(grouped(tasks))
    for one, many in zip(normal, interleaved, strict=True):
        for expected, actual in zip(one, many, strict=True):
            torch.testing.assert_close(actual, expected)


@pytest.mark.requires_genesis
def test_grouped_config_snapshot_cannot_desynchronize_clocks(tasks):
    batch = GroupedEnv.from_config(grouped(tasks))
    snapshot = batch.config
    snapshot.tasks[1].env_options.decimation *= 2
    assert batch.config.tasks[1].env_options.decimation == tasks[1].env_options.decimation
    with pytest.raises(ValueError, match="decimation"):
        GroupedEnv.from_config(snapshot)
    snapshot.grouping["env_variant_idx"][0] = 0
    assert batch.config.grouping["env_variant_idx"] == [1, 0, 1, 0]
    with batch:
        assert [group.env.dt for group in batch.groups] == [batch.dt, batch.dt]
        assert [group.env.max_episode_length for group in batch.groups] == [batch.max_episode_length] * 2
        batch.reset()
        for _ in range(5):
            _, _, _, timeout, _ = batch.step(torch.ones(4, 1))
        assert not timeout.any()


@pytest.mark.requires_genesis
def test_grouped_recording_override_reaches_wrapper_and_children(tasks):
    batch = GroupedEnv.from_configs(tasks, num_envs=4)
    batch.env_options.record_final_observations = True
    batch.env_options.decimation *= 2
    with batch:
        assert all(group.env.dt == batch.dt == 0.02 for group in batch.groups)
        with pytest.raises(RuntimeError, match="locked"):
            batch.env_options.record_final_observations = False
        assert all(group.env.env_options.record_final_observations for group in batch.groups)
        assert batch.config.env_options.record_final_observations
        wrapper = GymnasiumVecEnvWrapper(batch, final_observations=True)
        try:
            wrapper.reset()
            batch.episode_length_buf.fill_(batch.max_episode_length - 1)
            _, _, _, timed_out, info = wrapper.step(torch.ones(4, 1))
            assert timed_out.all() and info["_final_obs"].all()
            assert info["final_obs"]["policy"].shape[0] == 4
        finally:
            wrapper.close()
    assert not any(task.env_options.record_final_observations for task in tasks)
    batch.env_options.record_final_observations = False


def test_grouped_batch_size_cannot_change_after_planning(tasks):
    batch = GroupedEnv.from_config(grouped(tasks))
    batch.env_options.num_envs += 1
    with pytest.raises(ValueError, match="planned 4 rows"):
        batch.build()
    assert not batch.is_built


@pytest.mark.requires_genesis
def test_grouped_clocks_and_final_observation_validity(tasks):
    learner = GymnasiumVecEnvWrapper.from_config(grouped(tasks), random_episode_starts=True)
    try:
        env = learner.env
        learner.reset(seed=123)
        torch.testing.assert_close(env.episode_length_buf, env.gather(lambda c: c.episode_length_buf))
        env.episode_length_buf.copy_(torch.tensor([0, 9, 3, 1]))
        assert env.gather(lambda child: child.episode_length_buf).tolist() == [0, 9, 3, 1]
        _, _, terminated, truncated, info = learner.step(torch.ones(4, 1))
        assert not terminated.any()
        assert truncated.tolist() == [False, True, False, False]
        assert info["_final_obs"].tolist() == truncated.tolist()
        assert info["final_obs"]["critic"]["dofs_pos"].shape == (4, 1)
        assert env.episode_length_buf.tolist() == [1, 0, 4, 2]
        assert "log" in info
        assert not tasks[0].env_options.record_final_observations
    finally:
        learner.close()


@pytest.mark.requires_genesis
def test_grouped_masked_reset_logs_only_the_children_that_finished(tasks, tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    learner = RslRlVecEnvWrapper.from_config(grouped(tasks))
    try:
        # CUDA's masked reset emits zero-valued metrics on steps without a reset.
        # Supply those steps to the real CPU logger with the CUDA paths marked active.
        for child in learner.unwrapped.groups:
            monkeypatch.setattr(child.env, "_masked_reset", object())
        logger = make_rsl_rl_runner(learner, log_dir=str(tmp_path)).logger
        logger.init_logging_writer()
        try:
            # Global rows [1, 3] belong to group 0, rows [0, 2] to group 1.
            for dones, left, right, other in [
                ([0, 0, 0, 0], 0.0, 0.0, 3.0),
                ([0, 1, 0, 0], 4.0, 0.0, 0.0),
                ([0, 0, 1, 0], 0.0, 8.0, 0.0),
            ]:
                log = {"group_0/return": left, "group_1/return": right, "run/other": other}
                logger.process_env_step(torch.tensor(dones), {"log": log}, {})
            logger.log(0, 0, 1, 0.1, 0.1, {}, {})
        finally:
            logger.writer.close()
        events = EventAccumulator(str(tmp_path)).Reload()
        assert events.Scalars("group_0/return")[0].value == 4.0
        assert events.Scalars("group_1/return")[0].value == 8.0
        assert events.Scalars("run/other")[0].value == 1.0
    finally:
        learner.close()


@pytest.mark.requires_genesis
def test_ppo_training_and_resume(tasks, tmp_path):
    cfg = grouped(tasks)
    learner = RslRlVecEnvWrapper.from_config(cfg)
    checkpoint = str(tmp_path / "model_1.pt")
    try:
        with torch.inference_mode():
            learner.episode_length_buf = torch.tensor([0, 3, 2, 1])
        learner.get_observations()
        torch.testing.assert_close(learner.unwrapped.gather(lambda c: c.episode_length_buf), learner.episode_length_buf)
        runner = make_rsl_rl_runner(learner, log_dir=str(tmp_path / "first"))
        runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
        runner.save(checkpoint)
        assert learner.unwrapped.common_step_counter == 8
    finally:
        learner.close()
    resumed = RslRlVecEnvWrapper.from_config(cfg)
    try:
        make_rsl_rl_runner(resumed, checkpoint=checkpoint, log_dir=str(tmp_path / "second"))
        assert [g.env.common_step_counter for g in resumed.unwrapped.groups] == [8, 8]
        saved = resumed.unwrapped.state_dict()
        with pytest.raises(ValueError, match="scene plan"):
            resumed.unwrapped.load_state_dict({**saved, "scene_plan": "wrong-plan"})
    finally:
        resumed.close()


def test_reject_mismatched_horizons(tasks):
    tasks[1].env_options.episode_length_s *= 2
    with pytest.raises(ValueError, match="episode_length_s"):
        GroupedEnv.from_config(grouped(tasks))


@pytest.mark.parametrize("enabled", [0, 1])
def test_mixed_final_observation_settings_are_order_independent(tasks, enabled):
    tasks[enabled].env_options.record_final_observations = True
    with pytest.raises(ValueError, match="record_final_observations"):
        grouped(tasks)


@pytest.mark.requires_genesis
def test_checkpoint_recognizes_script_tasks_and_checks_all_children_before_restore(tasks):
    with GroupedEnv.from_config(grouped(tasks)) as env:
        env.common_step_counter = 17
        saved = env.state_dict()
        env.common_step_counter = 0
        script = {**saved, "task_classes": ["__main__.EdenRLConfig", saved["task_classes"][1]]}
        env.load_state_dict(script)
        assert [group.env.common_step_counter for group in env.groups] == [17, 17]
        env.common_step_counter = 3
        for change in (
            {"task_classes": [saved["task_classes"][0], "other.Task"]},
            {"children": [saved["children"][0], {}]},
            {"children": [saved["children"][0], {"common_step_counter": 18}]},
        ):
            with pytest.raises(ValueError, match="Checkpoint"):
                env.load_state_dict({**saved, **change})
            assert [group.env.common_step_counter for group in env.groups] == [3, 3]


@pytest.mark.requires_genesis
def test_grouped_evaluation_mode_reaches_all_scenes(tasks):
    learner = GymnasiumVecEnvWrapper.from_config(grouped(tasks), eval_mode=True)
    try:
        assert not learner.env.training
        assert all(not child.env.training for child in learner.env.groups)
    finally:
        learner.close()


def test_physics_only_group_does_not_qualify_as_an_rl_task(tasks):
    from eden.utils.configs import EdenConfig

    with pytest.raises(TypeError, match=r"tasks\[0\].*EdenRLConfig"):
        GroupedRLConfig.from_configs([EdenConfig()], num_envs=4)
    env = GroupedEnv(
        env_options=tasks[0].env_options,
        scene_options=GroupedSceneOptions(grouped_scenes=[task.scene_options for task in tasks]),
    )
    with pytest.raises(TypeError, match="EdenRLConfig"):
        GymnasiumVecEnvWrapper(env)
