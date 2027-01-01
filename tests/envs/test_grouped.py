"""Nested scene and entity variants in a single global Eden batch."""

import genesis as gs
import pytest
import torch
from pydantic import ValidationError

from eden.envs.base import EnvBase
from eden.envs.grouped import GroupedEnv
from eden.envs.scene_plan import ScenePlan
from eden.options import (
    BoxOptions,
    EnvOptions,
    GroupedEntityOptions,
    GroupedSceneOptions,
    PlaneOptions,
    SceneOptions,
    SensorOptions,
    SensorsOptions,
    SphereOptions,
    VariantSamplingOptions,
)
from eden.options.materials import RigidMaterialOptions
from eden.utils.configs import serialize_obj_with_metadata, to_options
from tests.envs.conftest import trace_config


def _scenes() -> list[SceneOptions]:
    cube = BoxOptions(default_root_pos=(0.0, 0.0, 0.5))
    ball = SphereOptions(radius=0.1, default_root_pos=(0.0, 0.0, 0.6))
    big = BoxOptions(size=(0.3, 0.3, 0.3), default_root_pos=(0.0, 0.0, 0.7))
    return [
        SceneOptions(plane=PlaneOptions(), item=GroupedEntityOptions(grouped_entities=[cube, ball])),
        SceneOptions(
            plane=PlaneOptions(),
            item=GroupedEntityOptions(grouped_entities=[cube, ball, big]),
            wall=BoxOptions(is_fixed_base=True, default_root_pos=(2.0, 0.0, 0.5)),
        ),
    ]


def test_scene_options_preserve_nested_types_and_balance_the_outer_rows_only():
    options = GroupedSceneOptions(grouped_scenes=_scenes())
    assert list(options.plan(5).env_variant_idx) == [0, 0, 0, 1, 1]
    assert list(options.plan(1).env_variant_idx) == [0]
    restored = to_options(serialize_obj_with_metadata(options), GroupedSceneOptions)
    assert isinstance(restored, GroupedSceneOptions)
    item = restored.grouped_scenes[1].item
    assert isinstance(item, GroupedEntityOptions)
    assert isinstance(item.grouped_entities[1], SphereOptions)


def test_invalid_assignments_fail_before_build():
    with pytest.raises(ValidationError):
        GroupedSceneOptions(grouped_scenes=[])
    with pytest.raises(ValidationError):
        GroupedSceneOptions(grouped_scenes=_scenes(), env_variant_idx=[True])
    with pytest.raises(ValueError, match="num_envs=3"):
        GroupedSceneOptions(grouped_scenes=_scenes(), env_variant_idx=[0, 1]).plan(3)
    for bad_id in (-1, 2):
        with pytest.raises(ValueError, match=r"env_variant_idx\[1\]"):
            GroupedSceneOptions(grouped_scenes=_scenes(), env_variant_idx=[0, bad_id]).plan(2)


def test_grouped_options_cannot_accidentally_build_as_a_single_scene():
    with pytest.raises(TypeError, match="GroupedEnv"):
        EnvBase(scene_options=GroupedSceneOptions(grouped_scenes=_scenes()))
    with pytest.raises(TypeError, match="EnvBase"):
        GroupedEnv(env_options=EnvOptions(num_envs=2), scene_options=_scenes()[0])


def test_native_scene_budget_counts_splits_before_build():
    options = GroupedSceneOptions(
        grouped_scenes=[_scenes()[0]],
        sampling=[VariantSamplingOptions(combinations=[{"item": 0}, {"item": 1}], weights=[4, 1])],
    )
    with pytest.raises(ValueError, match="2 native scenes, exceeding max_groups=1"):
        GroupedEnv(env_options=EnvOptions(num_envs=5), scene_options=options, max_groups=1)


@pytest.mark.requires_genesis
@pytest.mark.parametrize("partial", [False, True])
def test_first_physics_step_without_a_full_reset(partial):
    with GroupedEnv(
        env_options=EnvOptions(num_envs=4), scene_options=GroupedSceneOptions(grouped_scenes=_scenes())
    ) as batch:
        if partial:
            batch.reset(torch.tensor([0]))
        _, _, _, _, extras = batch.step()
        assert batch.is_built
        assert extras["groups"][1]["log"] is None
        assert extras["log"] == {}


@pytest.mark.requires_genesis
def test_nested_variants_follow_local_geometry_and_global_resets():
    assignment = [1, 0, 0, 1, 0, 1, 1, 0]
    batch = GroupedEnv(
        env_options=EnvOptions(num_envs=8),
        scene_options=GroupedSceneOptions(grouped_scenes=_scenes(), env_variant_idx=assignment),
    )
    with pytest.raises(RuntimeError, match="build"):
        batch.step()
    batch.build()
    try:
        with pytest.raises(RuntimeError, match="already built"):
            batch.build()
        first, second = batch.groups
        assert first.env.scene is not second.env.scene
        assert "wall" not in first.env.entities and "wall" in second.env.entities
        assert first.envs_idx.tolist() == [1, 2, 4, 7]
        assert second.envs_idx.tolist() == [0, 3, 5, 6]
        assert batch.env_variant_idx.tolist() == assignment
        assert batch.env_local_idx.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
        batch.reset()
        assert first.env.entities["item"].env_variant_idx.tolist() == [0, 0, 1, 1]
        assert second.env.entities["item"].env_variant_idx.tolist() == [0, 0, 1, 2]
        variants = batch.gather(lambda env: env.entities["item"].env_variant_idx)
        assert variants.tolist() == [0, 0, 0, 0, 1, 1, 2, 1]
        aabb = batch.gather(lambda env: env.entities["item"].get_AABB())
        widths = aabb[:, 1, 0] - aabb[:, 0, 0]
        torch.testing.assert_close(widths, widths.new_tensor([0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.3, 0.2]))

        batch.step()
        with pytest.raises(IndexError):
            batch.reset(torch.tensor([1, 8]))
        assert batch.gather(lambda env: env.episode_length_buf).tolist() == [1] * 8
        batch.reset(torch.tensor([6, 1, 5, 6]))
        assert batch.gather(lambda env: env.episode_length_buf).tolist() == [1, 0, 1, 1, 1, 0, 0, 1]
        assert batch.env_variant_idx.tolist() == assignment
        assert batch.gather(lambda env: env.entities["item"].env_variant_idx).tolist() == variants.tolist()
        batch.reset(slice(0, 8, 2))
        assert batch.gather(lambda env: env.episode_length_buf).tolist() == [0, 0, 0, 1, 0, 0, 0, 1]
        batch.reset(torch.tensor([False, False, False, True, False, False, False, False]))
        assert batch.gather(lambda env: env.episode_length_buf).tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
        with pytest.raises(ValueError, match="Scene 1"):
            batch.gather(lambda env: env.entities["item"].get_pos()[:, : len(env.entities)])
    finally:
        batch.destroy()
    batch.destroy()
    assert not batch.is_built


@pytest.mark.requires_genesis
def test_unused_scene_keeps_later_variant_ids():
    with GroupedEnv(
        env_options=EnvOptions(num_envs=3),
        scene_options=GroupedSceneOptions(grouped_scenes=_scenes(), env_variant_idx=[1, 1, 1]),
    ) as batch:
        (group,) = batch.groups
        assert group.variant_idx == group.scene_idx == 1
        assert group.log_key == "group_1"
        assert batch.env_scene_idx.tolist() == list(batch.plan.env_scene_idx) == [1, 1, 1]
        assert group.envs_idx.tolist() == [0, 1, 2]
        assert group.env.entities["item"].env_variant_idx.tolist() == [0, 1, 2]
    assert not batch.is_built


@pytest.mark.requires_genesis
def test_balanced_scene_blocks_restart_the_same_entity_bank():
    scene = _scenes()[0]
    with GroupedEnv(
        env_options=EnvOptions(num_envs=7),
        scene_options=GroupedSceneOptions(grouped_scenes=[scene, scene]),
    ) as batch:
        assert batch.env_variant_idx.tolist() == [0, 0, 0, 0, 1, 1, 1]
        assert batch.gather(lambda env: env.entities["item"].env_variant_idx).tolist() == [0, 0, 1, 1, 0, 0, 1]
        assert batch.groups[0].env.entities["item"] is not batch.groups[1].env.entities["item"]


@pytest.mark.requires_genesis
def test_failed_build_identifies_the_bad_scene_and_publishes_no_partial_batch():
    broken = SceneOptions(item=BoxOptions(), attachments_dict={"item": ("missing", "link_0")})
    batch = GroupedEnv(
        env_options=EnvOptions(num_envs=2),
        scene_options=GroupedSceneOptions(grouped_scenes=[SceneOptions(box=BoxOptions()), broken]),
    )
    with pytest.raises(ValueError, match="nonexistent entities") as error:
        batch.build()
    assert "grouped_scenes[1]" in error.value.__notes__[0]
    assert not batch.is_built
    batch.destroy()


@pytest.mark.requires_genesis
def test_cartesian_banks_use_authored_ids_poses_geometry_and_materials():
    # Both names refer to the same options. One physical child must still realize different assignments.
    bank = GroupedEntityOptions(
        grouped_entities=[
            BoxOptions(default_root_pos=(0.0, 0.0, 0.5)),
            BoxOptions(
                size=(0.2, 0.2, 0.2), default_root_pos=(0.0, 0.0, 0.7), material=RigidMaterialOptions(rho=500.0)
            ),
        ],
    )
    layout = SceneOptions(left=bank, right=bank)
    options = GroupedSceneOptions(grouped_scenes=[layout])
    plan = ScenePlan.model_validate_json(options.plan(8).model_dump_json())
    with GroupedEnv(env_options=EnvOptions(num_envs=8), scene_options=options, plan=plan) as batch:
        (group,) = batch.groups
        batch.reset()
        for name, ids in (("left", [0, 0, 0, 0, 1, 1, 1, 1]), ("right", [0, 0, 1, 1, 0, 0, 1, 1])):
            entity = group.env.entities[name]
            assert entity.env_variant_idx.tolist() == ids
            assert entity.num_variants == 2
            aabb = entity.get_AABB()
            widths = aabb[:, 1, 0] - aabb[:, 0, 0]
            torch.testing.assert_close(widths, widths.new_tensor([0.1, 0.2])[ids])
            torch.testing.assert_close(entity.get_default_root_pose()[0][:, 2], widths.new_tensor([0.5, 0.7])[ids])
            torch.testing.assert_close(entity.get_mass().reshape(-1), widths.new_tensor([0.2, 4.0])[ids])
    assert len(layout.left.grouped_entities) == 2
    assert options.plan(8) == plan


@pytest.mark.requires_genesis
def test_skewed_explicit_rows_route_between_physical_children():
    rows = [1, 0, 1, 1, 1]
    options = GroupedSceneOptions(
        grouped_scenes=[_scenes()[0]],
        sampling=[VariantSamplingOptions(combinations=[{"item": i} for i in rows])],
    )
    with GroupedEnv(env_options=EnvOptions(num_envs=5), scene_options=options) as batch:
        assert [g.variant_idx for g in batch.groups] == [0, 0]
        assert [g.log_key for g in batch.groups] == ["group_0_part_0", "group_0_part_1"]
        assert batch.env_group_idx.tolist() == [0, 1, 0, 0, 0]
        assert batch.env_local_idx.tolist() == [0, 0, 1, 2, 3]
        batch.reset()
        assert batch.gather(lambda env: env.entities["item"].env_variant_idx).tolist() == rows
        aabb = batch.gather(lambda env: env.entities["item"].get_AABB())
        torch.testing.assert_close(aabb[:, 1, 0] - aabb[:, 0, 0], aabb.new_tensor([0.2, 0.1, 0.2, 0.2, 0.2]))
        batch.step()
        batch.reset(torch.tensor([1, 3]))
        assert batch.gather(lambda env: env.episode_length_buf).tolist() == [1, 0, 1, 0, 1]


@pytest.mark.requires_genesis
def test_grouped_rl_actions_nested_observations_and_auto_resets(pendulum_file, tmp_path):
    first = trace_config(pendulum_file, str(tmp_path / "first"))
    second = trace_config(pendulum_file, str(tmp_path / "second"))
    first.env_options.record_final_observations = second.env_options.record_final_observations = True
    second.scene_options.wall = BoxOptions(is_fixed_base=True, default_root_pos=(2.0, 0.0, 0.5))
    second.sensors_options = SensorsOptions(touch=SensorOptions(sensor=gs.sensors.Contact(), attach_entity_name="wall"))
    with GroupedEnv.from_configs([first, second], num_envs=4, env_variant_idx=[1, 0, 1, 0]) as batch:
        obs, _ = batch.reset()
        assert obs["critic"]["dofs_pos"].shape[0] == 4
        left, right = batch.groups
        assert "wall" in right.env.entities and "wall" not in left.env.entities
        assert "touch" in right.env.sensors and "touch" not in left.env.sensors
        with pytest.raises(ValueError, match="dense action"):
            batch.step(torch.zeros(4, 2))
        action = torch.arange(4, device=left.env.device, dtype=torch.float32).reshape(4, 1) / 10
        obs, reward, done, timeouts, extras = batch.step(action)
        torch.testing.assert_close(batch.gather(lambda env: env.action_manager.action), action)
        assert reward.shape[0] == done.shape[0] == timeouts.shape[0] == 4
        assert len(extras["groups"]) == 2
        right.env.termination_manager.get_term("ends").ending[1] = True
        obs, _, done, _, extras = batch.step(action)
        assert done.tolist() == [False, False, True, False]
        final = extras["final_observations"]
        torch.testing.assert_close(final["policy"][2], extras["groups"][1]["final_observations"]["policy"][1])
        assert final["critic"]["dofs_vel"].shape[0] == 4
        assert batch.gather(lambda env: env.episode_length_buf).tolist() == [2, 2, 0, 2]
        torch.testing.assert_close(obs["policy"][2], right.env.obs_buf["policy"][1])
        right.env.termination_manager.get_term("ends").raise_at_step = 3
        with pytest.raises(RuntimeError, match="step 3 fails"):
            batch.step(action)
        assert not batch.is_built
    assert first.env_options.num_envs == 2


def test_incompatible_tasks_are_rejected_before_build(pendulum_file, tmp_path):
    cfg = trace_config(pendulum_file, str(tmp_path))
    other = cfg.updated()
    other.env_options.decimation += 1
    with pytest.raises(ValueError, match="decimation"):
        GroupedEnv.from_configs([cfg, other], num_envs=8)
    other = cfg.updated()
    other.env_options.record_final_observations = True
    with pytest.raises(ValueError, match="record_final_observations"):
        GroupedEnv.from_configs([cfg, other], num_envs=8)
    other = cfg.updated()
    other.action_options.pd.entity_name = "other"
    with pytest.raises(ValueError, match="incompatible action"):
        GroupedEnv.from_configs([cfg, other], num_envs=8)


@pytest.mark.requires_genesis
def test_partial_reset_reads_fresh_observations_and_advances_all_children_together(pendulum_file, tmp_path):
    configs = [trace_config(pendulum_file, str(tmp_path / str(i))) for i in range(2)]
    with GroupedEnv.from_configs(configs, num_envs=4, env_variant_idx=[0, 1, 0, 1]) as batch:
        batch.reset()
        for angle in (0.25, 0.5):
            for group in batch.groups:
                robot = group.env.entities["robot"]
                robot.set_dofs_pos(torch.full((2, 1), angle, device=group.env.device))
            # EnvBase.reset pushes an observation for every row, even for a single-row reset.
            obs, _ = batch.reset(torch.tensor([0]))
            positions = obs["critic"]["dofs_pos"].flatten()
            torch.testing.assert_close(positions, positions.new_tensor([0.0, angle, angle, angle]))
            torch.testing.assert_close(obs["policy"][1], obs["policy"][2])
            torch.testing.assert_close(obs["policy"][3], obs["policy"][2])
        torch.testing.assert_close(obs["policy"][1, 1::2], positions.new_tensor([0, 0.25, 0.5]))


@pytest.mark.requires_genesis
def test_empty_forward_and_backward_slices_skip_reset():
    options = GroupedSceneOptions(grouped_scenes=_scenes())
    with GroupedEnv(env_options=EnvOptions(num_envs=4), scene_options=options) as batch:
        batch.reset()
        batch.step()
        for selector in (slice(3, 1), slice(0, 2, -1)):
            batch.reset(selector)
            assert batch.gather(lambda env: env.episode_length_buf).tolist() == [1] * 4


@pytest.mark.requires_genesis
def test_grouped_diagnostics_name_authored_slots_after_lowering():
    stiff = (0.01, 1.0, 0.9, 0.95, 0.001, 0.5, 2.0)
    bank = GroupedEntityOptions(
        grouped_entities=[BoxOptions(), BoxOptions(), BoxOptions(default_geoms_sol_params={"*": stiff})]
    )
    scene = SceneOptions(item=bank)
    scenes = GroupedSceneOptions(
        grouped_scenes=[scene], sampling=[VariantSamplingOptions(combinations=[{"item": 2}, {"item": 0}])]
    )
    with GroupedEnv(env_options=EnvOptions(num_envs=2), scene_options=scenes) as batch:
        child = batch.groups[0].env
        assert child.scene_options == scene
        assert child.config.scene_options == scene
        item = child.entities["item"]
        targets = item._geom_field_targets("default_geoms_sol_params")
        assert [scope for _, _, scope in targets] == [
            " in scene_options.item.grouped_entities [2]",
            " in scene_options.item.grouped_entities [0]",
        ]
