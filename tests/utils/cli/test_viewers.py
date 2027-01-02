"""Tests for ``eden.utils.cli.viewers``: scene prep behind ``eden view`` / ``snap`` / ``arrange``.

A composite rig must go into the scene whole under its ``primary_name`` and expands into several actuated
bodies. Name resolution lives in ``eden.options.catalog`` and is tested in ``tests/options/test_catalog.py``.
"""

import pytest
import torch

from eden.options import ActionManagerOptions, EnvOptions, SceneOptions
from eden.options.catalog import find_entity_or_rig_options
from eden.options.entities import CompositeEntityOptions
from eden.options.robots import Droid, KukaSharpa, OliWuji
from eden.utils.cli.viewers import _viewer_scene_entities
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env


def test_composite_goes_into_the_scene_whole_under_its_primary_name():
    """Unexpanded, so the env build creates the welds; pre-expanding would drop the attachments."""
    scene, _ = _viewer_scene_entities(OliWuji, show_collision=False, fixed_base=True, hold_pose=True)
    assert list(scene) == ["robot"]
    assert isinstance(scene["robot"], CompositeEntityOptions)
    SceneOptions(**scene)  # the placement check accepts it under exactly this key


def test_composite_pins_only_the_root_body():
    """A welded child is posed by its parent link; pinning it to the world too would fight the weld."""
    scene, _ = _viewer_scene_entities(OliWuji, show_collision=False, fixed_base=True, hold_pose=True)
    subs = scene["robot"].entity_options()
    assert subs["robot"].is_fixed_base
    assert not subs["left_hand"].is_fixed_base
    assert not subs["right_hand"].is_fixed_base


def test_composite_reports_every_actuated_body():
    """One slider group and one PD controller per body — 31 + 20 + 20 for OliWuji."""
    _, dofs = _viewer_scene_entities(OliWuji, show_collision=False, fixed_base=True, hold_pose=True)
    assert {name: len(d) for name, d in dofs.items()} == {"robot": 31, "left_hand": 20, "right_hand": 20}

    _, droid_dofs = _viewer_scene_entities(Droid, show_collision=False, fixed_base=True, hold_pose=True)
    assert set(droid_dofs) == {"robot", "gripper"}


@pytest.mark.parametrize("show_collision", [False, True])
def test_viewer_knobs_reach_composite_sub_entities(show_collision):
    scene, _ = _viewer_scene_entities(OliWuji, show_collision=show_collision, fixed_base=True, hold_pose=True)
    expected = "collision" if show_collision else "visual"
    for sub in scene["robot"].entity_options().values():
        assert sub.vis_mode == expected


def test_hold_pose_adds_gravity_compensation_without_dropping_the_rigs_own_material():
    """KukaSharpa declares ``friction=0.5`` on both halves; compensation is set *on* that material."""
    scene, _ = _viewer_scene_entities(KukaSharpa, show_collision=False, fixed_base=True, hold_pose=True)
    for sub in scene["robot"].entity_options().values():
        assert sub.material.gravity_compensation == 1.0
        assert sub.material.friction == 0.5

    # ...and a rig whose sub-entities declare no material gets one.
    scene, _ = _viewer_scene_entities(OliWuji, show_collision=False, fixed_base=True, hold_pose=True)
    assert scene["robot"].entity_options()["left_hand"].material.gravity_compensation == 1.0


def test_hold_pose_off_leaves_materials_alone():
    # ``eden snap`` only takes a picture, so it must not quietly restate the rig's dynamics.
    scene, _ = _viewer_scene_entities(OliWuji, show_collision=False, fixed_base=False, hold_pose=False)
    assert scene["robot"].entity_options()["left_hand"].material is None


def test_single_entity_prep_keeps_the_obj_key_and_flat_shape():
    scene, dofs = _viewer_scene_entities(
        find_entity_or_rig_options("Oli"), show_collision=False, fixed_base=True, hold_pose=True
    )
    assert list(scene) == ["obj"]
    assert scene["obj"].is_fixed_base
    assert scene["obj"].material.gravity_compensation == 1.0
    assert list(dofs) == ["obj"]
    assert len(dofs["obj"]) == 31


def test_unarticulated_entity_reports_no_dofs():
    # A rigid mesh object gets no controller and no sliders — the passive viewer loop, and no
    # gravity compensation restated onto an object whose pose the user cannot drive anyway.
    scene, dofs = _viewer_scene_entities(
        find_entity_or_rig_options("CalvinRedBlock"), show_collision=False, fixed_base=True, hold_pose=True
    )
    assert list(scene) == ["obj"]
    assert dofs == {}
    assert scene["obj"].material is None


def test_pinning_leaves_a_free_mjcf_on_its_own_declaration():
    """Genesis cannot pin an MJCF and the entity raises on a declaration its file contradicts, so a G1 stays free."""
    scene, _ = _viewer_scene_entities(
        find_entity_or_rig_options("G1Dofs29"), show_collision=False, fixed_base=True, hold_pose=True
    )
    assert scene["obj"].is_fixed_base is False


def test_pinning_reaches_an_mjcf_its_family_rewrites_from_the_flag():
    # robosuite strips the can's root free joint for a fixture, so pinning works as it does on a URDF.
    scene, _ = _viewer_scene_entities(
        find_entity_or_rig_options("RobosuiteCan"), show_collision=False, fixed_base=True, hold_pose=True
    )
    assert scene["obj"].is_fixed_base is True


def test_arrange_rejects_composites_with_an_actionable_message():
    """``eden arrange`` owns one free-base body per scene key, so a welded rig has no meaning there."""
    from eden.utils.cli.viewers import arrange

    with pytest.raises(ValueError, match="does not support composite rigs"):
        arrange(["OliWuji"])


def test_composite_action_terms_drive_every_body():
    """The slider loop splits one flat vector per entity by span; each body must track its own target."""
    from eden.constants import ReferenceSource
    from eden.managers.terms.actions.joint_actions import ImplicitPDController

    scene, dofs_by_entity = _viewer_scene_entities(OliWuji, show_collision=False, fixed_base=True, hold_pose=True)
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(**scene),
            action_options=ActionManagerOptions(
                **{
                    f"{name}_joints": ImplicitPDController.configure(
                        entity_name=name, dofs_name=dofs, reference_source=ReferenceSource.ZERO, scale=1.0
                    )
                    for name, dofs in dofs_by_entity.items()
                }
            ),
        ),
        reset=True,
    )

    # One flat slider vector, split per entity by span, exactly as show_entity does.
    spans, total = {}, 0
    for name, dofs in dofs_by_entity.items():
        spans[name] = slice(total, total + len(dofs))
        total += len(dofs)
    reading = torch.zeros((1, total), device=env.device)
    for i, name in enumerate(dofs_by_entity):
        reading[:, spans[name]] = 0.2 * (i + 1)  # a different target per body

    action = {f"{name}_joints": reading[:, span] for name, span in spans.items()}
    for _ in range(200):
        env.step(action)

    for i, (name, dofs) in enumerate(dofs_by_entity.items()):
        entity = env.entities[name]
        _, idx = entity.find_named_dofs_idx_local(dofs, preserve_order=True)
        # Not every joint can hold its target against its limits, but each body moves toward its own.
        assert entity.get_dofs_pos(idx)[0].mean().item() == pytest.approx(0.2 * (i + 1), abs=0.1)


def test_view_splat_delegates_display_to_viewer_window_and_closes_on_exit(tmp_path, monkeypatch):
    """``view_splat`` pushes Nyx frames through ``viewer._window.show_image`` (never racing with the viewer thread
    on a raw pyglet ``ImageWindow``), exits when ``viewer.is_alive()`` turns False, and calls ``close_image``.
    """
    import sys
    import types

    import genesis as gs
    import numpy as np
    import torch

    from eden.envs.nyx_splat import NyxSplatEnvBase
    from eden.utils.cli.viewers import view_splat

    ply = tmp_path / "dummy.ply"
    ply.write_bytes(b"ply\n")

    shown: list[tuple[str, tuple[int, ...]]] = []
    closed: list[str] = []
    pose_updates: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    reads: list[None] = []
    alive_checks = iter([True, False])

    class _FakeViewerWindow:
        run_in_thread = True

        def show_image(self, title: str, image: np.ndarray) -> None:
            shown.append((title, image.shape))

        def close_image(self, title: str) -> None:
            closed.append(title)

    class _FakeViewer:
        _window = _FakeViewerWindow()
        camera_pos = (1.0, 2.0, 3.0)
        camera_lookat = (0.0, 0.0, 0.0)

        def is_alive(self) -> bool:
            return next(alive_checks, False)

    class _FakeNyxCam:
        def update_camera_pose(self, *, pos, lookat) -> None:
            pose_updates.append((pos, lookat))

        def read(self):
            reads.append(None)
            return types.SimpleNamespace(rgb=torch.zeros((1, 4, 6, 3), dtype=torch.uint8))

    class _FakeScene:
        def __init__(self, **kwargs):
            self.visualizer = types.SimpleNamespace(viewer=_FakeViewer())

        def add_entity(self, **kwargs):
            return None

        def add_sensor(self, opts):
            return _FakeNyxCam()

        def build(self, n_envs=1):
            return None

        def step(self):
            return None

    fake_npr = types.SimpleNamespace(ERenderMode=types.SimpleNamespace(FastPathTracer="fast"))

    class _FakeAsset:
        pass

    fake_nps = types.SimpleNamespace(
        LightFieldAsset=_FakeAsset,
        EnvironmentMapAsset=_FakeAsset,
        ELightFieldType=types.SimpleNamespace(GaussianField="gaussian"),
        float3=lambda a, b, c: (a, b, c),
    )
    fake_gs_nyx = types.ModuleType("gs_nyx")
    fake_gs_nyx.nyx_py_renderer = fake_npr  # type: ignore[attr-defined]
    fake_gs_nyx.nyx_py_sdk = fake_nps  # type: ignore[attr-defined]
    fake_nyx_opts_mod = types.ModuleType("gs_nyx_plugin.nyx_camera_options")
    fake_nyx_opts_mod.NyxCameraOptions = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    fake_nyx_plugin = types.ModuleType("gs_nyx_plugin")
    fake_nyx_plugin.nyx_camera_options = fake_nyx_opts_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "gs_nyx", fake_gs_nyx)
    monkeypatch.setitem(sys.modules, "gs_nyx_plugin", fake_nyx_plugin)
    monkeypatch.setitem(sys.modules, "gs_nyx_plugin.nyx_camera_options", fake_nyx_opts_mod)
    monkeypatch.setattr(gs, "init", lambda **kwargs: None)
    monkeypatch.setattr(gs, "Scene", _FakeScene)
    monkeypatch.setattr("eden.utils.cli.viewers._splat_bbox", lambda p: (np.zeros(3), 1.0))
    monkeypatch.setattr("eden.utils.splat_ply_converter.convert_to_sh3_ply", lambda p: p)
    monkeypatch.setattr("eden.envs.nyx_splat.write_nyx_camera_profile", lambda fov, tm: "profile")
    monkeypatch.setattr(NyxSplatEnvBase, "_default_constant_env_map_uri", staticmethod(lambda b: "env_map"))

    view_splat(str(ply))

    assert pose_updates == [((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))]
    assert shown == [("Eden Splat Viewer (Nyx)", (4, 6, 3))]
    assert closed == ["Eden Splat Viewer (Nyx)"]

    # Non-threaded viewer (e.g. macOS): pumps viewer.update() on the main thread and exits immediately without
    # rendering an extra Nyx frame if viewer.update() closes the window, while still closing the auxiliary window.
    updates: list[None] = []
    non_threaded_shown_before = len(shown)
    non_threaded_poses_before = len(pose_updates)
    non_threaded_reads_before = len(reads)
    non_threaded_closed_before = len(closed)

    class _NonThreadedViewerWindow(_FakeViewerWindow):
        run_in_thread = False

    class _NonThreadedViewer(_FakeViewer):
        _window = _NonThreadedViewerWindow()

        def __init__(self):
            self._alive = True

        def is_alive(self) -> bool:
            return self._alive

        def update(self) -> None:
            updates.append(None)
            self._alive = False

    class _NonThreadedScene(_FakeScene):
        def __init__(self, **kwargs):
            self.visualizer = types.SimpleNamespace(viewer=_NonThreadedViewer())

    monkeypatch.setattr(gs, "Scene", _NonThreadedScene)
    view_splat(str(ply))
    assert len(updates) == 1
    assert len(shown) == non_threaded_shown_before
    assert len(pose_updates) == non_threaded_poses_before
    assert len(reads) == non_threaded_reads_before
    assert len(closed) == non_threaded_closed_before + 1

    # Fallback ImageWindow path when no viewer window is present: updates, dispatches events, exits when closed.
    win_events: list[str] = []

    class _FakeImageWindow:
        def __init__(self, title: str):
            self.title = title
            self.is_open = True
            win_events.append("init")

        def update(self, rgb: np.ndarray) -> None:
            win_events.append(f"update:{rgb.shape}")

        def dispatch_events(self) -> None:
            win_events.append("dispatch")
            self.is_open = False

        def close(self) -> None:
            win_events.append("close")

    class _NoViewerScene(_FakeScene):
        def __init__(self, **kwargs):
            self.visualizer = types.SimpleNamespace(viewer=None)

    import genesis.vis.image_window as image_window_mod
    import pyglet

    monkeypatch.setattr(gs, "Scene", _NoViewerScene)
    monkeypatch.setattr(image_window_mod, "ImageWindow", _FakeImageWindow)
    monkeypatch.setattr(pyglet.app.platform_event_loop, "step", lambda dt: win_events.append("step"))
    view_splat(str(ply))
    assert "init" in win_events and "update:(4, 6, 3)" in win_events and "dispatch" in win_events
    assert win_events[-1] == "close"
