"""Viewer / authoring commands: view, arrange, snap, gif."""

from __future__ import annotations

import argparse
import os

import numpy as np


def view_splat(splat_path: str, multiplier: float = 1.0, env_brightness: float = 0.5) -> None:
    """Visualize a Gaussian-splat ``.ply`` or ``.spz`` file interactively with Lux."""
    import inspect
    import time

    import genesis as gs
    import lux
    from lux.splats import Splat, SplatAsset

    del env_brightness  # retained for CLI backwards compatibility; Lux renders the splat directly
    if not os.path.isfile(splat_path):
        raise FileNotFoundError(f"Splat file not found: {splat_path}")

    gs.init(backend=gs.gpu, logging_level="warning")
    asset = SplatAsset.from_file(splat_path)
    lo = asset.means.min(axis=0)
    hi = asset.means.max(axis=0)
    center = (lo + hi) * 0.5
    extent = float((hi - lo).max())
    cam_distance = max(extent * 1.2, 0.5)
    cam_pos = tuple((center + np.array([0.0, -cam_distance, 0.5 * cam_distance])).tolist())
    cam_lookat = tuple(center.tolist())
    res = (1280, 720)

    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.05), show_viewer=False)
    scene.add_entity(morph=gs.morphs.Plane(pos=(0.0, 0.0, -1000.0)))
    scene.build(n_envs=1)
    scene.step()

    slot = Splat(asset, multiplier=float(multiplier), shadow_strength=0.0)
    title = f"Eden Splat Viewer (Lux) — {os.path.basename(splat_path)}"
    print(f"viewing {splat_path}  gaussians={len(asset.means)}  center={center}  extent={extent:.3f}")

    if "splats" in inspect.signature(lux.Viewer.__init__).parameters:
        viewer = lux.Viewer(
            scene,
            res=res,
            outputs=lux.Outputs(rgb=True),
            pos=cam_pos,
            lookat=cam_lookat,
            fov=60.0,
            splats=[slot],
            title=title,
        )
        try:
            while viewer.is_open:
                viewer.update()
                time.sleep(0.016)
        except KeyboardInterrupt:
            pass
        finally:
            viewer.close()
        return

    cam = lux.Camera(res=res, pos=cam_pos, lookat=cam_lookat, fov=60.0, near=0.05, far=max(cam_distance * 10, 100.0))
    renderer = lux.Renderer(
        scene,
        [cam],
        outputs=lux.Outputs(rgb=True),
        splats=[slot],
        viewer={"res": res, "title": title},
    )
    try:
        while renderer.viewer is not None and renderer.viewer.is_open:
            renderer.render()
            time.sleep(0.016)
    except KeyboardInterrupt:
        pass
    finally:
        if renderer.viewer is not None:
            renderer.viewer.close()


def _viewer_scene_entities(options_cls, *, show_collision: bool, fixed_base: bool, hold_pose: bool):
    """Instantiate a resolved Options class for a viewer scene.

    Returns ``(scene entities keyed by scene name, actuated entity name -> its DOF names)``.

    A composite rig declares none of the per-entity viewer knobs — no ``vis_mode``,
    ``is_fixed_base`` or ``material``, and ``extra="forbid"`` rejects them — and must be placed
    under its own ``primary_name``. So the knobs go to its *sub*-entities (only the root is
    pinned; welded children stay free-base so their parent link keeps posing them) and the rig
    goes in whole, leaving the env build loop to expand it and wire the welds. Pinning skips an
    MJCF that cannot be pinned (see :func:`~eden.options.catalog.base_follows_is_fixed_base`). ``hold_pose`` gravity-compensates
    anything with DOFs so slider targets don't sag, set *on* an existing material so a rig that
    declares its own friction keeps it.
    """
    from eden.options.catalog import base_follows_is_fixed_base
    from eden.options.entities import CompositeEntityOptions
    from eden.options.materials import RigidMaterialOptions

    vis_mode = "collision" if show_collision else "visual"

    def dofs_of(opts) -> list[str]:
        return list(getattr(opts, "dofs_name", None) or [])

    def prepare(opts, *, pin: bool) -> None:
        opts.vis_mode = vis_mode
        if pin and base_follows_is_fixed_base(opts):
            opts.is_fixed_base = True
        if hold_pose and dofs_of(opts):
            if opts.material is None:
                opts.material = RigidMaterialOptions(gravity_compensation=1.0)
            elif hasattr(opts.material, "gravity_compensation"):
                opts.material.gravity_compensation = 1.0

    if issubclass(options_cls, CompositeEntityOptions):
        rig = options_cls()
        # ``entity_options()`` hands back the rig's own sub-options uncopied, so configuring
        # them here configures the rig; ``expand()`` deep-copies at build time.
        subs = rig.entity_options()
        for name, sub in subs.items():
            prepare(sub, pin=fixed_base and name == rig.primary_name)
        return {rig.primary_name: rig}, {n: dofs_of(s) for n, s in subs.items() if dofs_of(s)}

    opts = options_cls()
    prepare(opts, pin=fixed_base)
    return {"obj": opts}, ({"obj": dofs_of(opts)} if dofs_of(opts) else {})


def show_entity(entity_name: str, show_collision: bool = False):
    import eden as en
    import genesis as gs
    import torch

    from eden.constants import ReferenceSource
    from eden.envs.base import EnvBase
    from eden.managers.terms.actions.joint_actions import ImplicitPDController
    from eden.options import ActionManagerOptions, EnvOptions, SceneOptions
    from eden.options.catalog import find_entity_or_rig_options
    from eden.utils.devices.gui_slider import SliderGUI

    entity_options = find_entity_or_rig_options(entity_name)

    en.init(backend=gs.gpu, debug=True)

    # Anything with actuated DOFs — a robot, an articulated object, or every actuated part of a
    # composite rig — gets an ImplicitPDController and a slider. Plain meshes and primitives
    # fall through to the passive visualizer loop.
    scene_entities, dofs_by_entity = _viewer_scene_entities(
        entity_options, show_collision=show_collision, fixed_base=True, hold_pose=True
    )

    action_options = (
        ActionManagerOptions(
            **{
                f"{name}_joints": ImplicitPDController.configure(
                    entity_name=name,
                    dofs_name=dofs,
                    reference_source=ReferenceSource.ZERO,
                    scale=1.0,
                )
                for name, dofs in dofs_by_entity.items()
            }
        )
        if dofs_by_entity
        else None
    )

    env = EnvBase(
        env_options=EnvOptions(num_envs=1, show_world_frame=True, decimation=1),
        scene_options=SceneOptions(**scene_entities),
        action_options=action_options,
        show_viewer=True,
    )
    env.build()
    env.reset()

    if not dofs_by_entity:
        while env.viewer.is_alive():
            env.scene.visualizer.update()
        return

    # One flat slider panel over every actuated entity, remembering each one's span so the
    # reading can be split back into per-entity actions.
    labels: list[str] = []
    limits, init_pos, spans = [], [], {}
    for name, dofs in dofs_by_entity.items():
        entity = env.entities[name]
        _, dof_idx = entity.find_named_dofs_idx_local(dofs, preserve_order=True)
        lo, hi = entity.get_dofs_limit(dof_idx)
        limits.append(torch.stack([lo, hi], dim=-1)[0].cpu())
        init_pos.append(entity.get_dofs_pos(dof_idx).squeeze(0).cpu())
        # Qualify the labels only when there is more than one body to attribute them to.
        prefix = f"{name}." if len(dofs_by_entity) > 1 else ""
        spans[name] = slice(len(labels), len(labels) + len(dofs))
        labels += [f"{prefix}{dof}" for dof in dofs]

    slider = SliderGUI(
        viewer=env.viewer,
        dofs_name=labels,
        dofs_pos_limits=torch.cat(limits),
        initial_position=torch.cat(init_pos),
        reset_callback=env.reset,
    )

    while env.viewer.is_alive():
        action = slider.get_command().to(env.device)
        env.step({f"{name}_joints": action[:, span] for name, span in spans.items()})

    slider.close()


def arrange(
    entity_names: list[str],
    show_collision: bool = False,
    output_path: str | None = None,
    spacing: float = 1.0,
):
    """Interactively arrange entities with ImGui sliders (base 6-DoF + joints).

    Each entity is spawned free-base on a ground plane (an MJCF whose file declares no
    free joint stays welded, see :func:`~eden.options.catalog.base_follows_is_fixed_base`); sliders kinematically
    place the base (xyz + roll/pitch/yaw) and every articulated joint. The
    panel also offers drop-to-support-surface, overlap checking, physics settling, and
    exports the final arrangement as a ``SceneOptions`` snippet (printed on
    exit, and written to ``output_path`` if given).
    """
    import eden as en
    import genesis as gs
    from eden.entities.rigid import RigidEntity
    from eden.envs.base import EnvBase
    from eden.options import EnvOptions, SceneOptions
    from eden.options.catalog import base_follows_is_fixed_base, find_entity_or_rig_options
    from eden.options.entities import CompositeEntityOptions, PlaneOptions
    from eden.utils.gui_arrange import ArrangeGUI
    from eden.utils.misc import to_snake_case

    # Resolve options classes and derive unique scene keys (MicrowaveOptions -> microwave).
    entities_options: dict[str, tuple[str, object]] = {}
    for i, cls_name in enumerate(entity_names):
        entity_options = find_entity_or_rig_options(cls_name)
        if issubclass(entity_options, CompositeEntityOptions):
            # This command owns one free-base entity per scene key and exports a flat
            # SceneOptions snippet; placing a welded rig's parts independently breaks its welds.
            raise ValueError(
                f"'eden arrange' does not support composite rigs; '{cls_name}' is one. Arrange "
                f"its parts as individual robots, or view the assembled rig with 'eden view "
                f"{cls_name}'."
            )
        base_key = to_snake_case(cls_name.removesuffix("Options")) or "entity"
        key, n = base_key, 1
        while key in entities_options:
            key = f"{base_key}_{n}"
            n += 1
        vis_mode = "collision" if show_collision else "visual"
        opts = entity_options(vis_mode=vis_mode)
        if base_follows_is_fixed_base(opts):
            # Through the constructor, where a primitive reconciles ``fixed`` with ``is_fixed_base``.
            opts = entity_options(is_fixed_base=False, vis_mode=vis_mode)
        # Spread entities along x so they don't spawn on top of each other.
        px, py, pz = opts.default_root_pos
        opts.default_root_pos = (px + i * spacing, py, pz)
        entities_options[key] = (cls_name, opts)

    en.init(backend=gs.gpu, debug=True)

    env = EnvBase(
        # Default keybinds are disabled because the ImGui overlay supersedes them, and their
        # re-registration breaks the overlay's Rebuild Scene (genesis forces the same combination
        # for its enable_gui flow).
        env_options=EnvOptions(num_envs=1, show_world_frame=True, enable_default_keybinds=False),
        scene_options=SceneOptions(
            plane=PlaneOptions(),
            **{key: opts for key, (_, opts) in entities_options.items()},
        ),
        show_viewer=True,
    )
    env.build()
    env.reset()

    for key in entities_options:
        if not isinstance(env.entities[key], RigidEntity):
            raise ValueError(f"'eden arrange' only supports rigid entities; '{key}' is not one.")

    gui = ArrangeGUI(
        scene=env.scene,
        entities={key: (cls_name, env.entities[key]) for key, (cls_name, _) in entities_options.items()},
        output_path=output_path,
        viewer=env.viewer,
    )

    while env.viewer.is_alive():
        gui.update()
    gui.export()


def snap_entity(entity_name: str, show_collision: bool = False, output_path: str | None = None):
    import eden as en
    import genesis as gs
    import torch

    from eden.envs.base import EnvBase
    from eden.options import EnvOptions, SceneOptions
    from eden.options.camera import CameraOptions, CamerasOptions
    from eden.options.catalog import find_entity_or_rig_options

    entity_options = find_entity_or_rig_options(entity_name)

    en.init(backend=gs.gpu, debug=True)

    scene_entities, _ = _viewer_scene_entities(
        entity_options, show_collision=show_collision, fixed_base=True, hold_pose=False
    )

    env = EnvBase(
        env_options=EnvOptions(num_envs=1, show_world_frame=True),
        scene_options=SceneOptions(**scene_entities),
        cameras_options=CamerasOptions(
            camera=CameraOptions(),
        ),
        show_viewer=False,
    )
    env.build()

    cam = env.cameras["camera"]
    # Frame every body the target produced — a composite rig expands into several, and framing
    # only its root would crop the hands off.
    corners = torch.cat([e.get_AABB()[0].cpu() for e in env.entities.values()])  # (2 * n, 3)
    lo, hi = corners.min(0).values.numpy(), corners.max(0).values.numpy()
    center = (lo + hi) * 0.5  # (3,)
    extent = hi - lo  # (3,)
    cam.set_pose(
        pos=center + extent * np.array([2.0, 2.0, 1.0]),
        lookat=center,
    )
    cam.snapshot(output_path)


def mp4_to_gif(video_path: str):
    import subprocess

    gif_path = video_path.replace(".mp4", ".gif")
    subprocess.run(
        f'ffmpeg -i {video_path} -vf "fps=10,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" {gif_path}',
        shell=True,
    )


def _run_gif(args) -> None:
    mp4_to_gif(args.video_path)


def _run_view(args) -> None:
    if args.target.lower().endswith(".ply") and os.path.isfile(args.target):
        view_splat(args.target, multiplier=args.multiplier, env_brightness=args.env_brightness)
    else:
        show_entity(args.target, args.collision)


def _run_arrange(args) -> None:
    arrange(args.entities, args.collision, args.output, args.spacing)


def _run_snap(args) -> None:
    snap_entity(args.entity_name, args.collision, args.output)


def _configure_gif(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("video_path", type=str, help="Path to video file")


def _configure_view(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("target", type=str, help="Entity name, or path to a .ply gaussian splat")
    parser.add_argument("-c", "--collision", action="store_true", help="Show collision geometry (entity mode)")
    parser.add_argument(
        "-m",
        "--multiplier",
        type=float,
        default=1.0,
        help="Splat radiance scale, applied through LightFieldAsset.tint (splat mode)",
    )
    parser.add_argument(
        "--env-brightness",
        type=float,
        default=0.5,
        help="Constant-color env map brightness in [0, 1] (splat mode)",
    )


def _configure_arrange(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "entities",
        type=str,
        nargs="+",
        help="EntityOptions class names to arrange (e.g. FrankaEmikaPanda YCB003CrackerBox)",
    )
    parser.add_argument("-c", "--collision", action="store_true", help="Show collision geometry")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Also write the exported config snippet to this file",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        default=1.0,
        help="Initial x-spacing between spawned entities (default: 1.0 m)",
    )


def _configure_snap(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("entity_name", type=str, help="Name of the entity to snapshot")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="Output path for the snapshot",
        default="snapshot.png",
    )
    parser.add_argument("-c", "--collision", action="store_true", help="Show collision geometry")
