"""Tests for the whiteboard task configs: the camera, dynamic-texture ink decal, and marker options."""

import pytest

from eden.options.entities import PlanarDecalOptions
from eden.options.surfaces import DynamicTextureSurfaceOptions
from eden.tasks import TASK_REGISTRY
from eden.tasks.whiteboard.grading import BoardGrid
from eden.tasks.whiteboard.strokes import DRAWINGS

TASKS = ["whiteboard_write_text", "whiteboard_write_in_colour", "whiteboard_draw_table"]


@pytest.mark.parametrize("task", TASKS)
def test_training_builds_no_camera_and_declares_board_ink_decal(task):
    """A camera in the training config would cost every training run though nothing renders it, so the recording
    camera comes only with ``eden inference --rec``. The ink lives on ``board_ink`` as a dynamic texture.
    """
    config = TASK_REGISTRY.build(task)
    assert not list(config.cameras_options.keys())

    decal = config.scene_options.board_ink
    drawing = config.metric_options.drawing
    grid = BoardGrid.around(DRAWINGS[drawing.drawing], margin=drawing.margin, cell=drawing.cell)
    assert isinstance(decal, PlanarDecalOptions)
    assert isinstance(decal.surface, DynamicTextureSurfaceOptions)
    assert decal.surface.resolution == (grid.cols + 2, grid.rows + 2)

    config.add_recording_camera()
    assert config.cameras_options.rec == config.recording_camera()
