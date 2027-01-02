"""Shared motion inputs and archives remain compatible with legacy OT callers."""

import subprocess
import sys

import numpy as np


def test_surface_imports_without_ot_backend():
    # Other tests may already have loaded OT during collection.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from eden.extensions.retargeting import SurfacePipeline, SurfaceRetargeter, surface
from eden.extensions.retargeting.common import sources, solid
assert SurfacePipeline is surface.SurfacePipeline
assert SurfaceRetargeter is surface.SurfaceRetargeter
assert not any(k.startswith("eden.extensions.retargeting.otretarget") for k in sys.modules)
""",
        ],
        check=True,
    )


def test_legacy_motion_types_and_presets_are_shared():
    from eden.extensions.retargeting import common, otretarget
    from eden.extensions.retargeting.common import kinematics, solid, sources
    from eden.extensions.retargeting.otretarget import channels
    from eden.extensions.retargeting.otretarget import kinematics as old_kinematics
    from eden.extensions.retargeting.otretarget import sources as old_sources

    for name in common.__all__:
        assert getattr(common, name) is getattr(otretarget, name)
    assert old_kinematics.RigKinematics is kinematics.RigKinematics
    assert channels.watertight_solid is solid.watertight_solid
    for loader in ("load_grab_sequence", "load_omomo_sequence", "load_soma_bvh"):
        assert getattr(old_sources, loader) is getattr(sources, loader)


def test_common_archive_layout(tmp_path):
    from eden.extensions.retargeting.common import RetargetResult

    q = np.arange(12).reshape(3, 4)
    poses = np.tile([0, 0, 0, 1, 0, 0, 0], (3, 1))
    result = RetargetResult(q, {"body": q}, {"bottle": poses}, 30, {"depth": np.zeros(3)}, {"frames": 3})
    path = tmp_path / "track.npz"
    result.save(str(path))
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive) == {"qpos", "entity_qpos/body", "object_poses/bottle", "fps", "info/depth", "stats/frames"}
        assert archive["fps"] == 30 and archive["stats/frames"] == 3
        np.testing.assert_array_equal(archive["entity_qpos/body"], q)
        np.testing.assert_array_equal(archive["object_poses/bottle"], poses)
