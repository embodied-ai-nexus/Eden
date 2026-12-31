"""Tests for the painting task configs: the camera, dynamic-texture marks decal, and each task's rules."""

import pytest

from eden.options.entities import PlanarDecalOptions
from eden.options.surfaces import DynamicTextureSurfaceOptions
from eden.tasks import TASK_REGISTRY
from eden.tasks.art import workcell
from eden.tasks.art.painting.palette import PaletteOptions
from eden.tasks.art.painting.works import WORKS

TASKS = ["art_painting_sunset", "art_painting_fuji_study", "art_painting_fuji"]


@pytest.mark.parametrize("task", TASKS)
def test_training_builds_no_camera_and_declares_sheet_marks_decal(task):
    """A camera in the training config would cost every training run though nothing renders it, so the recording
    camera comes only with ``eden inference --rec``. The paint lives on ``sheet_marks`` as a dynamic texture.
    """
    config = TASK_REGISTRY.build(task)
    assert not list(config.cameras_options.keys())

    decal = config.scene_options.sheet_marks
    spec = WORKS[config.metric_options.painting.work]
    grid = workcell.sheet_grid(spec.sheet, spec.cell)
    assert isinstance(decal, PlanarDecalOptions)
    assert isinstance(decal.surface, DynamicTextureSurfaceOptions)
    assert decal.surface.resolution == (grid.cols + 2, grid.rows + 2)

    config.add_recording_camera()
    assert config.cameras_options.rec == config.recording_camera()


@pytest.mark.parametrize("task", TASKS)
def test_the_palette_holds_the_work_s_paints(task):
    config = TASK_REGISTRY.build(task)
    palette, work = config.scene_options.palette, config.metric_options.painting.work
    assert isinstance(palette, PaletteOptions) and palette.work == work


@pytest.mark.parametrize(("task", "de_mean"), [("art_painting_sunset", 1.0), ("art_painting_fuji", 2.0)])
def test_each_task_grades_with_its_work_s_rule(task, de_mean):
    painting = TASK_REGISTRY.build(task).metric_options.painting
    assert painting.de_mean == de_mean and painting.success_threshold == painting.ssim_l
