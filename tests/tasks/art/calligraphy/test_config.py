"""Tests for the calligraphy task configs: the camera, dynamic-texture marks decal, and each task's rules."""

import pytest

from eden.options.entities import PlanarDecalOptions
from eden.options.surfaces import DynamicTextureSurfaceOptions
from eden.tasks import TASK_REGISTRY
from eden.tasks.art.calligraphy.works import WORKS

TASKS = ["art_calligraphy_dai", "art_calligraphy_san", "art_calligraphy_ei", "art_calligraphy_lettering_minimum"]


@pytest.mark.parametrize("task", TASKS)
def test_training_builds_no_camera_and_declares_sheet_marks_decal(task):
    """A camera in the training config would cost every training run though nothing renders it, so the recording
    camera comes only with ``eden inference --rec``. The ink lives on ``sheet_marks`` as a dynamic texture.
    """
    config = TASK_REGISTRY.build(task)
    assert not list(config.cameras_options.keys())

    decal = config.scene_options.sheet_marks
    work = WORKS[config.metric_options.writing.work]
    assert isinstance(decal, PlanarDecalOptions)
    assert isinstance(decal.surface, DynamicTextureSurfaceOptions)
    assert decal.surface.resolution == (work.grid.cols + 2, work.grid.rows + 2)

    config.add_recording_camera()
    assert config.cameras_options.rec == config.recording_camera()


@pytest.mark.parametrize(("task", "iou"), [("art_calligraphy_dai", 0.8), ("art_calligraphy_lettering_minimum", 0.7)])
def test_each_task_grades_with_its_work_s_rule(task, iou):
    writing = TASK_REGISTRY.build(task).metric_options.writing
    assert (writing.iou, writing.success_threshold) == (iou, iou)
