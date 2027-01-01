"""Scene planning without any built environments."""

import itertools
import pickle
import random
from collections import Counter

import pytest

from eden.envs.scene_plan import ScenePlan
from eden.options import BoxOptions, GroupedEntityOptions, GroupedSceneOptions, SceneOptions, VariantSamplingOptions
from eden.options.robots import PandaFrankaHand
from eden.utils.configs import serialize_obj_with_metadata, to_options


def _bank(count):
    return GroupedEntityOptions(grouped_entities=[BoxOptions(size=(i + 1, 1.0, 1.0)) for i in range(count)])


def _options(**policy):
    return GroupedSceneOptions(
        grouped_scenes=[SceneOptions(robot=_bank(2), tool=_bank(4))],
        sampling=[VariantSamplingOptions(**policy)],
    )


def test_planning_leaves_scene_inputs_serializable_for_worker_processes():
    options = _options()
    scene = options.grouped_scenes[0]
    assert pickle.loads(pickle.dumps(scene)).named_entities().keys() == {"robot", "tool"}
    expected = options.plan(8)
    assert pickle.loads(pickle.dumps(options)).plan(8) == expected


def test_planning_rejects_a_bank_added_over_a_composite_body_after_construction():
    scene = SceneOptions(robot=PandaFrankaHand())
    scene.gripper = _bank(2)
    with pytest.raises(ValueError, match=r"grouped_scenes\[0\].*'gripper'.*collides.*'robot'"):
        GroupedSceneOptions(grouped_scenes=[scene]).plan(2)


def test_cartesian_and_tagged_choices_are_independent():
    plain = _options().plan(8)
    tagged = _options(match_tags={"robot": ["a", "a"], "tool": ["a"] * 4}).plan(8)
    assert plain.layouts == tagged.layouts
    assert plain.layouts[0].choices == tuple(itertools.product(range(2), range(4)))
    assert plain.coverage()[0]["pair_counts"] == {("robot", "tool"): 8}
    assert len(plain.groups) == 1
    assert _options(mode="paired").plan(4).layouts[0].choices == ((0, 0), (0, 1), (1, 2), (1, 3))


def test_sparse_batch_covers_individual_variants_without_materializing_pairs():
    plan = _options().plan(4)
    assert plan.coverage()[0]["unused"] == {"robot": [], "tool": []}
    assert plan.coverage()[0]["selected"] == 4
    assert len(set(_options().plan(7).layouts[0].choices)) == 7
    pair = _bank(2)
    scene = SceneOptions(**{f"slot_{i}": pair for i in range(65)})
    layout = GroupedSceneOptions(grouped_scenes=[scene]).plan(3).layouts[0]
    assert layout.num_combinations == 2**65
    assert len(set(layout.choices)) == 3
    assert all(set(column) == {0, 1} for column in zip(*layout.choices, strict=True))


def test_tag_compatibility_leaves_other_banks_independent():
    scene = SceneOptions(arm=_bank(2), gripper=_bank(3), item=_bank(2))
    rule = VariantSamplingOptions(match_tags={"arm": ["a", "b"], "gripper": ["b", "b", "a"]})
    plan = GroupedSceneOptions(grouped_scenes=[scene], sampling=[rule]).plan(6)
    assert set(plan.layouts[0].choices) == {
        (arm, gripper, item) for arm, gripper in [(0, 2), (1, 0), (1, 1)] for item in (0, 1)
    }


def test_two_levels_of_weights_and_unassigned_layouts():
    options = GroupedSceneOptions(
        grouped_scenes=[SceneOptions(item=_bank(2)), SceneOptions(), SceneOptions(wall=BoxOptions())],
        weights=[3, 0, 1],
        sampling=[
            VariantSamplingOptions(combinations=[{"item": 0}, {"item": 1}], weights=[1, 2]),
            VariantSamplingOptions(),
            VariantSamplingOptions(),
        ],
    )
    plan = options.plan(12)
    assert plan.env_variant_idx == (0,) * 9 + (2,) * 3
    assert Counter(plan.layouts[0].choices) == {(0,): 3, (1,): 6}
    assert plan.coverage()[0]["counts"] == {"item": [3, 6]}
    assert plan.coverage()[1]["rows"] == 0
    assert {group.scene_idx for group in plan.groups} == {0, 2}
    assert to_options(serialize_obj_with_metadata(options), GroupedSceneOptions).plan(12) == plan


def test_seeded_replay_uses_isolated_streams_and_detects_stale_or_edited_plans():
    options = GroupedSceneOptions(
        grouped_scenes=[SceneOptions(item=_bank(3)), SceneOptions(tool=_bank(5))],
        assignment="random",
        weights=[1, 2],
        seed=143,
        sampling=[VariantSamplingOptions(mode="random") for _ in range(2)],
    )
    state = random.getstate()
    plan = options.plan(39)
    assert random.getstate() == state
    replay = ScenePlan.model_validate_json(plan.model_dump_json())
    replay.validate_for(options, 39)
    assert replay == options.plan(39)
    assert options.updated(seed=141).plan(39).env_variant_idx != plan.env_variant_idx
    # Editing the first layout does not consume the second layout's random draws.
    changed = options.updated()
    changed.grouped_scenes[0].item = _bank(5)
    assert changed.plan(39).layouts[1] == plan.layouts[1]
    for stale in (
        changed,
        options.updated(asset_revision="new"),
        options.updated(grouped_scenes=list(reversed(options.grouped_scenes))),
    ):
        with pytest.raises(ValueError, match="does not match"):
            replay.validate_for(stale, 39)
    with pytest.raises(ValueError, match="does not match"):
        replay.model_copy(update={"env_variant_idx": (0,) * 39}).validate_for(options, 39)


@pytest.mark.parametrize("mode", ["cartesian", "paired", "random"])
def test_physical_groups_reproduce_every_requested_logical_row(mode):
    for sizes in [(2, 3), (3, 4), (1, 2), (4, 4)]:
        options = GroupedSceneOptions(
            grouped_scenes=[SceneOptions(a=_bank(sizes[0]), b=_bank(sizes[1]))],
            sampling=[VariantSamplingOptions(mode=mode)],
            seed=11,
        )
        for n in [1, 2, 3, 5, 7, 12, 26]:
            plan = options.plan(n)
            actual = {}
            for group in plan.groups:
                slots = dict(group.slots)
                for i, name in enumerate(["a", "b"]):
                    axis = slots.get(name, range(sizes[i]))
                    base, extra = divmod(len(group.envs_idx), len(axis))
                    placed = [value for j, value in enumerate(axis) for _ in range(base + (j < extra))]
                    for row, value in zip(group.envs_idx, placed, strict=True):
                        assert (row, i) not in actual
                        actual[row, i] = value
            assert tuple((actual[row, 0], actual[row, 1]) for row in range(n)) == plan.layouts[0].choices


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        ({"match_tags": {"robot": ["a", "a"], "tool": ["b"] * 4}}, "No common"),
        ({"match_tags": {"robot": ["a", "b"], "missing": ["a"]}}, "missing"),
        ({"mode": "paired", "combinations": [{"tool": 0, "robot": 1}]}, "Paired"),
        ({"combinations": [{"tool": 2}]}, "exactly"),
        ({"combinations": [{"tool": 4, "robot": 0}]}, "must be in"),
        ({"weights": [1.0]}, "explicit"),
        ({"weights": [0.0], "combinations": [{"robot": 0, "tool": 0}]}, "positive"),
        ({"weights": [1.0, 1.0], "combinations": [{"robot": 0, "tool": 0}] * 2}, "Duplicate"),
    ],
)
def test_invalid_combinations_fail_before_construction(policy, message):
    with pytest.raises(ValueError, match=message):
        _options(**policy).plan(4)


def test_ambiguous_layout_options_and_empty_banks_are_rejected():
    with pytest.raises(ValueError, match="conflicts"):
        GroupedSceneOptions(grouped_scenes=[SceneOptions()], env_variant_idx=[0], weights=[1.0]).plan(1)
    with pytest.raises(ValueError, match="Empty grouped_entities"):
        GroupedSceneOptions(grouped_scenes=[SceneOptions(item=_bank(0))]).plan(1)
    with pytest.raises(ValueError, match="weights"):
        _options().updated(weights=[0.0]).plan(4)


def test_untagged_bank_keeps_cycling_across_sparse_families():
    scene = SceneOptions(arm=_bank(2), gripper=_bank(2), item=_bank(2))
    rule = VariantSamplingOptions(match_tags={"arm": ["a", "b"], "gripper": ["a", "b"]})
    layout = GroupedSceneOptions(grouped_scenes=[scene], sampling=[rule]).plan(2).layouts[0]
    assert layout.choices == ((0, 0, 0), (1, 1, 1))


def test_named_variant_weights_condition_on_compatible_choices():
    tags = {"robot": ["a", "b"], "tool": ["a", "a", "b", "b"]}
    plan = _options(
        mode="random", match_tags=tags, variant_weights={"robot": [0.0, 1.0], "tool": [1.0, 1.0, 1.0, 0.0]}
    ).plan(50)
    assert set(plan.layouts[0].choices) == {(1, 2)}
    with pytest.raises(ValueError, match="positive weight"):
        _options(mode="random", match_tags=tags, variant_weights={"robot": [1, 0], "tool": [0, 0, 1, 1]}).plan(5)
    with pytest.raises(ValueError, match="variant_weights"):
        _options(variant_weights={"robot": [1, 0]}).plan(4)
    with pytest.raises(ValueError, match="variant_weights"):
        _options(mode="random", variant_weights={"robot": [1]}).plan(4)


def test_edited_options_are_revalidated_at_planning_time():
    with pytest.raises(ValueError, match="assignment"):
        _options().updated(assignment="typo").plan(4)
    for field, value in [("mode", "typo"), ("combinations", []), ("variant_weights", {"robot": [-1, 2]})]:
        rule = VariantSamplingOptions().updated(**{field: value})
        with pytest.raises(ValueError, match=field):
            _options().updated(sampling=[rule]).plan(4)


def test_equal_fractional_remainders_use_declaration_order_at_both_levels():
    # 8 * (4, 1, 1) / 6 = (5 + 1/3, 1 + 1/3, 1 + 1/3). The first wins the tie.
    layouts = GroupedSceneOptions(grouped_scenes=[SceneOptions() for _ in range(3)], weights=[4, 1, 1])
    assert layouts.plan(8).env_variant_idx == (0,) * 6 + (1, 2)
    options = _options(
        combinations=[{"robot": 0, "tool": i} for i in range(3)],
        weights=[4, 1, 1],
    )
    assert options.plan(8).coverage()[0]["counts"]["tool"] == [6, 1, 1, 0]


def test_edited_sampling_mappings_are_resolved_before_use():
    rule = {"mode": "paired"}
    edited = _options().updated(sampling=[rule])
    plan = edited.plan(8)
    assert plan == _options(mode="paired").plan(8)
    ScenePlan.model_validate_json(plan.model_dump_json()).validate_for(edited, 8)


@pytest.mark.parametrize("keys", [(True,), (1.0,), ("01",), ("1", 1)])
def test_sparse_sampling_rejects_ambiguous_scene_ids(keys):
    with pytest.raises(ValueError, match="sampling"):
        GroupedSceneOptions(
            grouped_scenes=[SceneOptions(), SceneOptions()],
            sampling={index: VariantSamplingOptions() for index in keys},
        )
