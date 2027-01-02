"""``drop_object``: the single-object PickPlace / NutAssembly variants (``eden/tasks/robosuite/variants.py``)."""

from __future__ import annotations

# isort: off
import eden  # noqa: F401 - isolate the DDP rank before importing Torch
# isort: on

import pytest

from eden.options.managers.rewards import RewardGroupOptions
from eden.tasks import TASK_REGISTRY
from eden.tasks.robosuite.variants import drop_object, names_object


def test_drop_object_removes_the_entity_and_every_term_naming_it():
    config = TASK_REGISTRY.build("robosuite_pick_place")
    # A per-object term nested in a reward group must go too, not only the flat top-level ones.
    config.reward_options.shaping = RewardGroupOptions(near_milk=config.reward_options.reach_milk.clone())

    drop_object(config, "milk")

    assert "milk" not in config.scene_options.keys()
    assert config.reward_options.shaping.term_keys() == ()
    for manager in (config.reward_options, config.metric_options, config.observation_options.policy):
        assert not [key for key in manager.term_keys() if names_object(key, "milk")]
    assert [key for key in config.reward_options.term_keys() if names_object(key, "can")]  # the others stay

    with pytest.raises(KeyError, match="Entity 'milk' not found in SceneOptions"):
        drop_object(config, "milk")


def test_drop_object_raises_when_no_term_names_the_object():
    config = TASK_REGISTRY.build("robosuite_pick_place")
    config.scene_options.marker = config.scene_options.milk.clone()

    with pytest.raises(KeyError, match="no manager term names object 'marker'"):
        drop_object(config, "marker")


def test_pick_place_checks_only_the_remaining_object_bindings():
    cfg = TASK_REGISTRY.build("robosuite_pick_place")
    cfg.check_bindings()
    drop_object(cfg, "bread")
    cfg.check_bindings()
    cfg.scene_options.remove_entity("milk")
    with pytest.raises(ValueError, match="Missing .*'milk'"):
        cfg.check_bindings()


def test_pick_place_accepts_a_target_declared_on_the_scene_class():
    from eden.options import SceneOptions
    from eden.options.objects.robosuite import RobosuiteCan

    class CanScene(SceneOptions):
        can: RobosuiteCan = RobosuiteCan()

    cfg = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    scene = cfg.scene_options
    cfg.scene_options = CanScene(**{name: getattr(scene, name) for name in scene.keys()})
    cfg.check_bindings()
    cfg.scene_options.can.is_fixed_base = True
    with pytest.raises(ValueError, match="lift 'can'"):
        cfg.check_bindings()


@pytest.mark.parametrize("name", ["bin1", "bin2", "robot"])
def test_pick_place_requires_the_rig_and_bins(name):
    cfg = TASK_REGISTRY.build("robosuite_pick_place", object="milk")
    cfg.scene_options.remove_entity(name)
    with pytest.raises(ValueError, match=f"Missing .*'{name}'"):
        cfg.check_bindings()


def test_pick_place_requires_a_manipulator_in_the_robot_slot():
    cfg = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    cfg.scene_options.robot = cfg.scene_options.can.updated()
    with pytest.raises(TypeError, match="ManipulatorOptions"):
        cfg.check_bindings()


def test_pick_place_cannot_use_a_welded_composite_body_as_its_object():
    cfg = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    cfg.scene_options.remove_entity("can")
    cfg.scene_options.robot.gripper_name = "can"
    with pytest.raises(ValueError, match="lift 'can'"):
        cfg.check_bindings()


@pytest.mark.parametrize("fixed", [True, False])
def test_pick_place_object_must_be_free_to_move(fixed):
    cfg = TASK_REGISTRY.build("robosuite_pick_place", object="milk")
    if fixed:
        cfg.scene_options.milk.is_fixed_base = True
    else:
        cfg.scene_options.attachments_dict["milk"] = ("bin1", "base")
    with pytest.raises(ValueError, match="lift 'milk'"):
        cfg.check_bindings()


@pytest.mark.parametrize("bank", [False, True])
def test_pick_place_requires_collisions_for_every_target_variant(bank):
    from eden.options import BoxOptions, GroupedEntityOptions, SphereOptions

    cfg = TASK_REGISTRY.build("robosuite_pick_place", object="can")
    if bank:
        cfg.scene_options.can = GroupedEntityOptions(grouped_entities=[BoxOptions(), SphereOptions()])
        target = cfg.scene_options.can.grouped_entities[1]
    else:
        target = cfg.scene_options.can
    cfg.check_bindings()
    target.collision = False
    with pytest.raises(ValueError, match="can.*collision"):
        cfg.check_bindings()
