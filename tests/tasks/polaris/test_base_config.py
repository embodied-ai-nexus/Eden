"""Tests for ``eden.tasks.polaris.base_config``: single-env and ``*_batched`` Polaris tasks under Lux."""

from __future__ import annotations

import pytest

from eden.envs.base import EnvBase, RLEnvBase, env_class_for_config
from eden.tasks import TASK_REGISTRY
from eden.utils.configs import EdenConfig


@pytest.mark.parametrize(
    "key",
    [
        "polaris_block_stack_kitchen",
        "polaris_food_bussing",
        "polaris_move_latte_cup",
        "polaris_organize_tools",
        "polaris_pan_clean",
        "polaris_tape_into_container",
    ],
)
def test_batched_task_is_an_rl_env_reusing_the_single_env_splat(key):
    batched, single = TASK_REGISTRY.build(key + "_batched"), TASK_REGISTRY.build(key)
    assert env_class_for_config(single) is EnvBase
    assert env_class_for_config(batched) is RLEnvBase
    single_splats = single.scene_options.named_splats()
    batched_splats = batched.scene_options.named_splats()
    assert batched_splats and set(batched_splats) == set(single_splats)
    for splat in batched_splats.values():
        assert splat.hides == ["plane"]
        assert splat.composite == "background"
    assert single.renderer_options.look == "demo"
    assert single.renderer_options.env_map == "splats"
    assert batched.renderer_options.env_map == "splats"


@pytest.mark.parametrize("key", ["polaris_block_stack_kitchen", "polaris_block_stack_kitchen_batched"])
def test_polaris_splat_options_survive_a_saved_config(key, tmp_path):
    """The splat hides the collision plane natively in Lux, and ``config.json`` round-trips it."""
    cfg = TASK_REGISTRY.build(key)
    cfg.save_as_json(str(tmp_path / "config.json"), lock_config=False)
    loaded = EdenConfig.load_from_file(str(tmp_path / "config.json"))
    splats = loaded.scene_options.named_splats()
    assert "background" in splats
    assert splats["background"].hides == ["plane"]
    assert splats["background"].composite == "background"
    assert splats["background"].path == cfg.scene_options.named_splats()["background"].path
    assert loaded.renderer_options.env_map == "splats"
