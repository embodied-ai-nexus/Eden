"""Switch the same learner between ordinary and interleaved Eden tasks."""

from typing import assert_type

import pytest
import torch

from eden.envs import LearnerConfig, LearnerEnv, LearnerStep, load_learner_config, make_learner_env
from eden.envs.base import RLEnvBase, env_class_for_config
from eden.envs.grouped import GroupedEnv, GroupedRLConfig
from eden.envs.wrappers.gymnasium_env import GymnasiumVecEnvWrapper
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper, make_rsl_rl_runner
from eden.managers.observation_manager import OBSERVATION_TERM_REGISTRY, ObservationTerm
from eden.options import (
    BoxOptions,
    GroupedEntityOptions,
    GroupedSceneOptions,
    ObservationGroupOptions,
    SphereOptions,
    VariantSamplingOptions,
)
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


@pytest.mark.requires_genesis
def test_shared_factory_named_actions_and_cleanup(tasks):
    action = torch.tensor([[0.1], [0.2], [0.3], [0.4]])

    def rollout(cfg: LearnerConfig):
        with make_learner_env(cfg, seed=42, eval_mode=True) as env:
            assert_type(env, LearnerEnv)
            assert env.is_built and not env.training
            env.reset()
            result = env.step({"hinge": action})
            assert_type(result, LearnerStep)
            obs, rewards, terminated, timeouts, _ = result
            torch.testing.assert_close(env.action_manager.action, action)
            torch.testing.assert_close(env.reward_manager.get_group_reward(group="default"), rewards)
            critic = obs["critic"]
            assert isinstance(critic, dict)
            output = critic["dofs_pos"].clone(), rewards.clone(), terminated | timeouts
        assert not env.is_built
        return output

    torch.testing.assert_close(rollout(tasks[0]), rollout(grouped(tasks)))


@pytest.mark.requires_genesis
def test_partial_named_actions_preserve_omitted_commands_in_global_order(tasks):
    for task in tasks:
        task.scene_options.other = task.scene_options.pendulum.updated(default_root_pos=(0.0, 1.0, 0.0))
        task.action_options.other = task.action_options.hinge.updated(entity_name="other")
    action = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10
    for cfg in (tasks[0], grouped(tasks)):
        with make_learner_env(cfg) as env:
            env.reset()
            env.step(action)
            env.step({"other": -action[:, 1:]})
            torch.testing.assert_close(env.action_manager.action, action * torch.tensor([1, -1]))


@pytest.mark.requires_genesis
@pytest.mark.parametrize("use_groups", [False, True])
def test_shared_factory_destroys_the_env_on_learner_failure(tasks, use_groups):
    cfg = grouped(tasks) if use_groups else tasks[0]
    with pytest.raises(RuntimeError, match="learner stopped"):
        with make_learner_env(cfg) as env:
            env.reset()
            raise RuntimeError("learner stopped")
    assert not env.is_built


@pytest.mark.requires_genesis
def test_malformed_named_action_cannot_advance_any_child(tasks):
    with make_learner_env(grouped(tasks)) as env:
        env.reset()
        with pytest.raises(KeyError, match="unknown"):
            env.step({"unknown": torch.zeros(4, 1)})
        for shape in ((2, 1), (4, 2)):
            with pytest.raises(ValueError, match="hinge"):
                env.step({"hinge": torch.zeros(shape)})
        assert env.is_built and env.common_step_counter == 0
        env.step({"hinge": torch.zeros(4, 1)})
        assert env.common_step_counter == 1


@pytest.mark.requires_genesis
@pytest.mark.parametrize("use_groups", [False, True])
def test_prebuild_edits_share_the_same_clock_spacing_and_timeout(tasks, use_groups):
    cfg = grouped(tasks) if use_groups else tasks[0]
    env = env_class_for_config(cfg).from_config(cfg)
    try:
        env.env_options.decimation = 4
        env.env_options.episode_length_s = 0.04
        env.env_options.env_spacing = (2.0, 3.0)
        env.build()
        env.reset()
        children = [g.env for g in env.groups] if isinstance(env, GroupedEnv) else [env]
        assert env.dt == 0.02 and env.max_episode_length == 2
        assert all(tuple(child.scene.env_spacing) == (2.0, 3.0) for child in children)
        assert not env.step(torch.zeros(4, 1))[3].any()
        assert env.step(torch.zeros(4, 1))[3].all()
    finally:
        env.destroy()


@pytest.mark.requires_genesis
@pytest.mark.parametrize("use_groups", [False, True])
def test_change_physics_timestep_on_config_before_construction(tasks, use_groups):
    cfg = grouped(tasks) if use_groups else tasks[0]
    cfg.env_options.sim_dt = 0.0025
    with make_learner_env(cfg) as env:
        assert env.dt == 0.005
    unbuilt = env_class_for_config(cfg).from_config(cfg)
    try:
        unbuilt.env_options.sim_dt *= 2
        with pytest.raises(ValueError, match="sim_dt"):
            unbuilt.build()
    finally:
        unbuilt.destroy()


@pytest.mark.parametrize("extension", ["json", "yaml"])
def test_learner_config_round_trip_preserves_task_types_and_explicit_plan(tmp_path, extension):
    task = TASK_REGISTRY.build("reacher")
    task.env_options.num_envs = 4
    task.scene_options.item = GroupedEntityOptions(grouped_entities=[BoxOptions(), SphereOptions(radius=0.08)])
    other = task.updated()
    other.scene_options.wall = BoxOptions(is_fixed_base=True)
    selectors = dict(
        env_variant_idx=[1, 0, 1, 0],
        sampling=[VariantSamplingOptions(), VariantSamplingOptions(mode="random")],
        seed=71,
    )
    plan = GroupedEnv.from_configs([task, other], **selectors).plan
    batch = GroupedRLConfig.from_configs([task, other], plan=plan, **selectors)
    path = str(tmp_path / f"learner.{extension}")
    for cfg in (task, batch):
        cfg.save_as_file(path)
        restored = load_learner_config(path)
        assert type(restored) is type(cfg)
        assert type(restored.runner_options) is type(task.runner_options)
        assert type(cfg).load_from_file(path) == restored
        if isinstance(restored, GroupedRLConfig):
            assert all(type(t) is type(task) for t in restored.tasks)
            assert restored.grouping["plan"] == plan
            assert GroupedEnv.from_config(restored).plan == plan
            restored.tasks[1].scene_options.wall.size = (0.5, 0.5, 0.5)
            with pytest.raises(ValueError, match="ScenePlan does not match"):
                restored.check_bindings()


def test_learner_entry_points_refuse_physics_only_configs(tmp_path):
    from eden.utils.configs import EdenConfig

    physics = EdenConfig()
    path = str(tmp_path / "config.json")
    physics.save_as_json(path)
    with pytest.raises(TypeError, match="EdenRLConfig"):
        load_learner_config(path)
    with pytest.raises(TypeError, match="EdenRLConfig"), make_learner_env(physics):
        pytest.fail("A physics-only config must never reach the learner.")


@pytest.mark.parametrize(
    "edit,match",
    [
        ({"weights": [0.0, 0.0]}, "weights"),
        ({"env_variant_idx": [0, 1, 0, 2]}, "env_variant_idx"),
        ({"max_groups": 1}, "max_groups"),
        ({"sampling": [VariantSamplingOptions()]}, "sampling"),
        ({"plan": {"version": 1}}, "plan"),
        ({"eval_mode": True}, "eval_mode"),
        ({"weigths": [1, 2]}, "weigths"),
    ],
)
def test_check_bindings_revalidates_edited_selectors_before_build(tasks, edit, match):
    cfg = GroupedRLConfig.from_configs(tasks)
    with pytest.raises(ValueError, match=match):
        cfg.grouping.update(edit)
        cfg.check_bindings()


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
            {"children": [saved["children"][0], {"common_step_counter": 17.0}]},
            {"common_step_counter": 1, "children": [{"common_step_counter": 1}, {"common_step_counter": True}]},
            {"common_step_counter": -1, "children": [{"common_step_counter": -1}] * 2},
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


@pytest.mark.requires_genesis
def test_passive_articulation_does_not_change_the_policy_contract(tasks):
    tasks[1].scene_options.door = tasks[0].scene_options.pendulum.updated(default_root_pos=(0.0, 2.0, 0.0))
    with make_learner_env(grouped(tasks)) as env:
        env.reset()
        assert env.action_manager.active_terms == ["hinge"]
        assert env.step(torch.zeros(4, 1))[1].shape == (4,)


@pytest.mark.requires_genesis
def test_grouped_ppo_warm_start_with_different_batch_size(tasks, tmp_path, eden_caplog):
    checkpoint = str(tmp_path / "model_1.pt")
    original = RslRlVecEnvWrapper.from_config(grouped(tasks))
    try:
        runner = make_rsl_rl_runner(original, log_dir=str(tmp_path / "original"))
        runner.learn(num_learning_iterations=2)
        runner.save(checkpoint)
        state = original.unwrapped.state_dict()
    finally:
        original.close()
    resized = RslRlVecEnvWrapper.from_config(GroupedRLConfig.from_configs(tasks, num_envs=8))
    try:
        make_rsl_rl_runner(resized, checkpoint=checkpoint, log_dir=str(tmp_path / "resized"))
        assert resized.unwrapped.common_step_counter == 0
        assert "scene plan" in eden_caplog.text and "warm start" in eden_caplog.text
        with pytest.raises(ValueError, match="scene plan"):
            resized.unwrapped.load_state_dict(state)
    finally:
        resized.close()


@pytest.mark.requires_genesis
def test_rl_games_warm_start_skips_only_incompatible_grouped_state(tasks, eden_caplog):
    wrapper, kwargs = _wrapper("rl_games")
    from eden.options.learning.rl_games import RlGamesPpoRunnerOptions

    for task in tasks:
        task.runner_options = RlGamesPpoRunnerOptions(device="cpu")
    learner = wrapper.from_config(grouped(tasks), **kwargs)
    try:
        env = learner.unwrapped
        env.common_step_counter = 7
        saved = learner.get_env_state()
        env.common_step_counter = 0
        other = {**saved["env"], "task_classes": ["other.Task", "other.Task"]}
        learner.set_env_state({**saved, "env": other})
        assert env.common_step_counter == 0
        assert "tasks" in eden_caplog.text and "warm start" in eden_caplog.text
        with pytest.raises(ValueError, match="Checkpoint"):
            learner.set_env_state({**saved, "env": {**saved["env"], "children": []}})
        learner.set_env_state(saved)
        assert env.common_step_counter == 7
    finally:
        learner.close()


def test_grouping_lock_and_runner_ownership(tasks):
    cfg = GroupedRLConfig.from_configs(tasks, weights=[1, 3])
    seed = cfg.tasks[0].runner_options.seed
    cfg.runner_options.seed = seed + 1
    assert cfg.tasks[0].runner_options.seed == seed
    cfg.lock()
    with pytest.raises(RuntimeError, match="locked"):
        cfg.grouping["weights"] = [3, 1]
    with pytest.raises(RuntimeError, match="locked"):
        cfg.grouping.seed = 92
    cfg.unlock()
    cfg.grouping.weights = [3, 1]
    assert GroupedEnv.from_config(cfg).plan.env_variant_idx == (0, 0, 0, 1)


def test_load_legacy_grouped_config_with_plain_selectors_and_private_batch_options():
    from eden.envs import BatchEnvOptions, GroupingOptions

    task = TASK_REGISTRY.build("reacher")
    cfg = GroupedRLConfig.from_configs([task, task], num_envs=4, weights=[1, 3])
    data = cfg._serialize()
    data["config"]["env_options"]["_option_class_"] = "_BatchOptions"
    data["config"]["grouping"] = {"weights": [1, 3]}
    restored = GroupedRLConfig.load_from_data(data)
    assert isinstance(restored.env_options, BatchEnvOptions)
    assert isinstance(restored.grouping, GroupingOptions)
    assert GroupedEnv.from_config(restored).plan == GroupedEnv.from_config(cfg).plan


def test_equal_edits_to_child_clocks_cannot_be_silently_lost(tasks):
    cfg = grouped(tasks)
    for child in cfg.tasks:
        child.env_options.decimation = 3
    with pytest.raises(ValueError, match=r"env_options.decimation"):
        cfg.check_bindings()
    cfg.env_options.decimation = 3
    cfg.check_bindings()
    assert GroupedEnv.from_config(cfg).dt == 3 * cfg.env_options.sim_dt


def test_scene_id_spelling_preserves_legacy_plan_and_changes_only_the_outer_assignment(tasks):
    legacy = GroupedEnv.from_config(grouped(tasks)).plan
    cfg = GroupedRLConfig.from_configs(tasks, env_scene_idx=[1, 0, 1, 0], plan=legacy)
    assert GroupedEnv.from_config(cfg).plan == legacy
    cfg.grouping.plan = None
    cfg.grouping.env_scene_idx = [0, 0, 1, 1]
    assert GroupedEnv.from_config(cfg).plan.env_scene_idx == (0, 0, 1, 1)
    with pytest.raises(ValueError, match="env_scene_idx"):
        GroupedRLConfig.from_configs(tasks, env_variant_idx=[1, 1, 0, 0], env_scene_idx=[0, 0, 1, 1])


@pytest.mark.requires_genesis
def test_interface_compatibility_keeps_local_rewards_and_rejects_wrong_shapes(tasks):
    tasks[1].reward_options.action.weight = 2.0
    tasks[1].curriculum_options.action_weight.weight_stages = [(0, 2.0)]
    with pytest.raises(ValueError, match="reward_options"):
        grouped(tasks).check_bindings()
    cfg = GroupedRLConfig.from_configs(tasks, env_variant_idx=[1, 0, 1, 0], compatibility="interface")
    with make_learner_env(cfg) as env:
        env.reset()
        _, reward, *_ = env.step(torch.ones(4, 1))
        assert reward[1] > 0
        torch.testing.assert_close(reward[::2], 2 * reward[1::2])
        assert env.config.grouping.compatibility == "interface"
    cfg.tasks[1].observation_options.policy.dofs_pos.history_length = 3
    with pytest.raises(ValueError, match=r"Scene 1 has incompatible observation .*Expected .*scene 0"):
        with make_learner_env(cfg):
            pytest.fail("Mismatched policy tensors must be rejected before reset.")


@pytest.mark.requires_genesis
def test_interface_compatibility_allows_two_pick_place_objects():
    configs = [TASK_REGISTRY.build("robosuite_pick_place", object=name) for name in ("can", "milk")]
    cfg = GroupedRLConfig.from_configs(configs, num_envs=4, compatibility="interface")
    with make_learner_env(cfg) as env:
        obs, _ = env.reset()
        assert obs["policy"].shape[0] == 4
        assert env.step(torch.zeros_like(env.action_manager.action))[1].shape == (4,)


@OBSERVATION_TERM_REGISTRY.register()
class GroupedObservationClock(ObservationTerm):
    """A scalar that advances every update_interval steps."""

    update_interval: int = 1

    def compute(self) -> torch.Tensor:
        ticks = self._env.common_step_counter // self.update_interval
        return torch.full((self.num_envs, 1), float(ticks), device=self.device)


@pytest.mark.requires_genesis
@pytest.mark.parametrize("swap", [False, True])
def test_concatenated_observation_intervals_follow_tensor_positions(tasks, swap):
    fast = GroupedObservationClock.configure(update_interval=1)
    slow = GroupedObservationClock.configure(update_interval=2)
    tasks[0].observation_options.policy = ObservationGroupOptions(concatenate_terms=True, fast=fast, slow=slow)
    terms = {"slow": slow, "fast": fast} if swap else {"first": fast, "second": slow}
    tasks[1].observation_options.policy = ObservationGroupOptions(concatenate_terms=True, **terms)
    cfg = GroupedRLConfig.from_configs(tasks, compatibility="interface")
    if swap:
        with pytest.raises(ValueError, match="incompatible observation update intervals"):
            with make_learner_env(cfg):
                pytest.fail("The first observation column has different refresh rates.")
    else:
        with make_learner_env(cfg) as env:
            env.reset()
            obs, *_ = env.step(torch.zeros_like(env.action_manager.action))
            torch.testing.assert_close(obs["policy"], torch.tensor([[1.0, 0.0]]).expand(4, -1))


def test_sparse_sampling_config_replays_and_locks(tasks, tmp_path):
    cfg = GroupedRLConfig.from_configs(
        tasks, sampling={1: VariantSamplingOptions(mode="random", variant_weights={"item": [0, 1]})}
    )
    plan = GroupedEnv.from_config(cfg).plan
    assert plan.layouts[0].choices == ((0,), (1,))
    assert plan.layouts[1].choices == ((1,), (1,))
    path = str(tmp_path / "sparse.json")
    cfg.save_as_json(path)
    with pytest.raises(RuntimeError, match="locked"):
        cfg.grouping.seed = 1
    restored = load_learner_config(path)
    assert GroupedEnv.from_config(restored).plan == plan
    restored.grouping.sampling = {2: VariantSamplingOptions()}
    with pytest.raises(ValueError, match="sampling scene index 2"):
        restored.check_bindings()


@pytest.mark.parametrize("by_id", [True, False])
def test_json_sampling_override_merges_into_the_existing_scene_rule(tasks, tmp_path, by_id):
    rules = [VariantSamplingOptions(mode="random", variant_weights={"item": [0, 1]}) for _ in tasks]
    cfg = GroupedRLConfig.from_configs(tasks, sampling=dict(enumerate(rules)) if by_id else rules)
    override = tmp_path / "override.json"
    override.write_text('{"grouping": {"sampling": {"1": {"variant_weights": {"item": [1, 0]}}}}}')
    changed = cfg.with_overrides_from_file(str(override))
    assert changed.grouping.sampling[1].mode == "random"
    layouts = GroupedEnv.from_config(changed).plan.layouts
    assert layouts[0].choices == ((1,), (1,))
    assert layouts[1].choices == ((0,), (0,))
    assert GroupedEnv.from_config(cfg).plan.layouts[1].choices == ((1,), (1,))


def test_sampling_list_override_replaces_rules_and_sparse_edits_check_bounds(tasks):
    cfg = GroupedRLConfig.from_configs(tasks, sampling=[VariantSamplingOptions(mode="random") for _ in tasks])
    for index in (-1, len(tasks)):
        with pytest.raises(ValueError, match=f"sampling scene index {index}"):
            cfg.with_overrides_from_dict({"grouping": {"sampling": {index: {"mode": "paired"}}}})
    changed = cfg.with_overrides_from_dict({"grouping": {"sampling": [{}, {"mode": "paired"}]}})
    assert [rule.mode for rule in changed.grouping.sampling] == ["cartesian", "paired"]


@pytest.mark.requires_genesis
@pytest.mark.parametrize("operation", ["step", "reset"])
def test_interrupted_batch_is_destroyed(tasks, operation, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with make_learner_env(grouped(tasks)) as env:
        env.reset()
        children = env.groups
        monkeypatch.setattr(children[1].env, operation, interrupt)
        with pytest.raises(KeyboardInterrupt):
            getattr(env, operation)()
        assert not env.is_built and all(not group.env.is_built for group in children)


@pytest.mark.requires_genesis
def test_recordless_grouped_checkpoint_cannot_impose_another_plans_schedule(tasks, tmp_path, eden_caplog):
    from eden.envs.wrappers.rsl_rl_env import ENV_STATE_INFOS_KEY

    path = str(tmp_path / "model_7.pt")
    source = RslRlVecEnvWrapper.from_config(grouped(tasks))
    try:
        runner = make_rsl_rl_runner(source, log_dir=str(tmp_path / "source"))
        runner.current_learning_iteration = 7
        runner.save(path)
        source.unwrapped.config.save_as_json(str(tmp_path / "config.json"))
        state = torch.load(path, weights_only=False)
        del state["infos"][ENV_STATE_INFOS_KEY]
        torch.save(state, path)
    finally:
        source.close()

    target = RslRlVecEnvWrapper.from_config(GroupedRLConfig.from_configs(tasks, num_envs=8))
    try:
        resumed = make_rsl_rl_runner(target, checkpoint=path, log_dir=str(tmp_path / "target"))
        assert resumed.current_learning_iteration == 7
        assert target.unwrapped.common_step_counter == 0
        assert "scene plan" in eden_caplog.text
    finally:
        target.close()


def test_locked_selectors_protect_nested_containers_and_release_on_copy(tasks):
    import pickle

    cfg = GroupedRLConfig.from_configs(
        tasks,
        env_scene_idx=[1, 0, 1, 0],
        sampling={1: VariantSamplingOptions(mode="random", variant_weights={"item": [0, 1]})},
    )
    expected = GroupedEnv.from_config(cfg).plan
    ids = cfg.grouping.env_scene_idx
    cfg.lock()
    with pytest.raises(RuntimeError, match="locked"):
        cfg.grouping.env_scene_idx.reverse()
    with pytest.raises(RuntimeError, match="locked"):
        cfg.grouping.sampling[1].variant_weights["item"][0] = 1
    with pytest.raises(RuntimeError, match="locked"):
        cfg.grouping.sampling.clear()
    ids.reverse()
    assert GroupedEnv.from_config(cfg).plan == expected
    saved = pickle.loads(pickle.dumps(cfg.grouping))
    with pytest.raises(RuntimeError, match="locked"):
        saved.env_scene_idx[0] = 0
    copy = cfg.updated()
    copy.grouping.sampling[1].variant_weights["item"][0] = 1
    copy.grouping.env_scene_idx.reverse()
    assert GroupedEnv.from_config(cfg).plan == expected
    cfg.unlock()
    cfg.grouping.sampling.pop(1)
    cfg.grouping.env_scene_idx.reverse()
    assert cfg.grouping.env_scene_idx == [0, 1, 0, 1]


def test_scene_id_alias_in_mapping_and_partial_config_overrides():
    task = TASK_REGISTRY.build("reacher")
    cfg = GroupedRLConfig.from_configs([task, task], num_envs=4, env_scene_idx=[1, 0, 1, 0])
    changed = cfg.with_overrides_from_dict({"grouping": {"env_scene_idx": [0, 1, 0, 1]}})
    assert changed.grouping["env_scene_idx"] == [0, 1, 0, 1]
    assert cfg.grouping.env_variant_idx == [1, 0, 1, 0]
    changed.grouping["env_scene_idx"] = [1, 1, 0, 0]
    assert GroupedEnv.from_config(changed).plan.env_scene_idx == (1, 1, 0, 0)
    assert changed.grouping.pop("env_scene_idx") == [1, 1, 0, 0]
    assert changed.grouping.env_variant_idx is None
    with pytest.raises(ValueError, match="env_scene_idx"):
        cfg.with_overrides_from_dict({"grouping": {"env_scene_idx": [1, 0], "env_variant_idx": [1, 0]}})


def test_expanding_selectors_keeps_replay_identity(tasks):
    cfg = GroupedRLConfig.from_configs(tasks, weights=[1, 3])
    expected = GroupedEnv.from_config(cfg).plan
    cfg.grouping.plan = expected
    assert GroupedEnv.from_configs(tasks, **cfg.grouping).plan == expected


@pytest.mark.requires_genesis
def test_editing_one_layouts_spacing_survives_a_grouped_snapshot(tasks):
    cfg = grouped(tasks)
    cfg.tasks[1].env_options.env_spacing = (2.0, 3.0)
    cfg.tasks[1].env_options.center_envs_at_origin = not tasks[0].env_options.center_envs_at_origin
    snapshot = GroupedEnv.from_config(cfg).config
    assert snapshot.tasks[1].env_options.center_envs_at_origin == cfg.tasks[1].env_options.center_envs_at_origin
    with GroupedEnv.from_config(snapshot) as env:
        assert tuple(env.groups[0].env.scene.env_spacing) == tuple(tasks[0].env_options.env_spacing)
        assert tuple(env.groups[1].env.scene.env_spacing) == (2.0, 3.0)
    cfg.env_options.env_spacing = (5.0, 4.0)
    assert all(tuple(task.env_options.env_spacing) == (5.0, 4.0) for task in GroupedEnv.from_config(cfg).config.tasks)
