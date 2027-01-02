"""Drape a NeDO shirt or cape on a moving humanoid controlled by the Genesis rigid solver.

---
tier: recipe
capabilities: [solver.nedo, robot.oli_wuji]
hardware: gpu
run: uv run python examples/recipes/nedo/robot_garment.py
---

The Mochi T-shirt rests on the shoulders through contact alone. Use --garment cape
for a pinned collar. Neither garment pushes back on the robot.
"""

import argparse
import math
from pathlib import Path

import eden as en  # isort: skip
import genesis as gs  # isort: skip
import numpy as np
import torch
import trimesh

from eden.engine.solvers.nedo import (
    ClothMesh,
    NedoCloth,
    NedoClothGrid,
    NedoEntity,
    NedoMesh,
    NedoOptions,
    install_nedo_solver,
)
from eden.envs.base import EnvBase
from eden.options import CameraOptions, CamerasOptions, EnvOptions, SceneOptions
from eden.options.robots import OliNoHands, OliWuji
from eden.utils.assets import get_asset_path
from eden.utils.geom import transform_points

HZ = 300
SHIRT_ASSET = "objects/mochi/tshirt_3593.obj"


def shirt_mesh() -> ClothMesh:
    """Fit the shared Mochi T-shirt in Oli's waist_pitch_link frame."""
    mesh = trimesh.load(get_asset_path(SHIRT_ASSET), process=False)
    # The asset is Z-up with sleeves along X. Align the collar with Oli's neck.
    mesh.apply_translation((-0.5, 0.17, -mesh.bounds[1, 2]))
    mesh.apply_scale(0.9)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 0, 1)))
    mesh.apply_translation((-0.013, 0, 0.44))
    return ClothMesh(
        positions=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        density=0.2,
        tri_ke=280,
        tri_ka=280,
        tri_kd=0,
        edge_ke=0.0004,
        radius=0.008,
    )


def add_shirt(env: EnvBase, mesh: ClothMesh, *, robot_name: str, link_name: str | None = None) -> NedoEntity:
    """Place the shirt once at build time. All particles remain free."""
    cloth = env.scene.add_entity(
        NedoMesh(mesh=mesh),
        material=NedoCloth(),
        surface=gs.surfaces.Default(color=(0.04, 0.45, 0.78), double_sided=True),
        name="shirt",
    )

    def bind():
        robot = env.entities[robot_name]
        link = robot.get_link(link_name or robot.base_link_name)
        cloth.set_particles_pos(transform_points(cloth.get_particles_pos(), link.get_pos(), link.get_quat()))

    env.register_post_build_hook(bind)
    return cloth


def add_cape(
    env: EnvBase,
    *,
    robot_name: str,
    link_name: str | None = None,
    collar: tuple[float, float, float],
    width: float,
    length: float,
) -> NedoEntity:
    """Add before env.build(). The collar center is in the link frame (+X forward, +Z up)."""
    x, y, z = collar
    rows, cols = 36, 20
    fabric_width = 1.25 * width
    # The first edge spans the shoulders. Start the hem clear of the hips.
    cloth = env.scene.add_entity(
        NedoClothGrid(
            pos=(x, y - fabric_width / 2, z),
            euler=(0, 105, 0),
            dim_x=rows,
            dim_y=cols,
            cell_x=length / rows,
            cell_y=fabric_width / cols,
            fix_left=True,
        ),
        material=NedoCloth(tri_ke=200, tri_ka=200, particle_radius=0.008),
        surface=gs.surfaces.Default(color=(0.76, 0.045, 0.12), double_sided=True),
        name="cape",
    )

    def bind():
        robot = env.entities[robot_name]
        link = robot.get_link(link_name or robot.base_link_name)
        local = cloth.get_particles_pos()
        # Gather the extra fabric into five folds without stretching its edges.
        offset = (local[..., 1] - y) / fabric_width
        local[..., 1] = y + width * offset
        depth = math.sqrt(fabric_width**2 - width**2) / cols
        local[..., 0] -= depth * (1 + torch.cos(10 * math.pi * offset))
        cloth.set_particles_pos(transform_points(local, link.get_pos(), link.get_quat()))
        pins = torch.as_tensor(cloth.fixed_particles, device=local.device)
        anchors = local[:, pins]

        def follow():
            cloth.set_pin_targets(transform_points(anchors, link.get_pos(), link.get_quat()), particle_idx=pins)

        env.scene.nedo_solver.register_pin_target_callback(follow)

    env.register_post_build_hook(bind)
    return cloth


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--garment", choices=("shirt", "cape"), default="shirt", help="Garment to simulate.")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU.")
    parser.add_argument("-v", "--vis", action="store_true", help="Open the interactive viewer.")
    parser.add_argument("-s", "--steps", type=int, default=1800, help="Simulation steps at 300 Hz.")
    parser.add_argument("-r", "--record", action="store_true", help="Record a 30 fps video.")
    parser.add_argument("-o", "--output", type=Path, default=Path("robot_garment.mp4"), help="MP4 file for --record.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    en.init(backend=gs.cpu if args.cpu else gs.gpu)
    # Start each arm inside its sleeve, then let the position controller lower it.
    body = OliNoHands(is_fixed_base=True)
    if args.garment == "shirt":
        body.default_dofs_pos.update(left_shoulder_roll_joint=0.91, right_shoulder_roll_joint=-0.91)
    rig = OliWuji(robot=body)
    env = EnvBase(
        env_options=EnvOptions(
            num_envs=1,
            sim_dt=1 / HZ,
            decimation=1,
            enable_self_collision=False,
            show_world_frame=False,
            background_color=(0.09, 0.13, 0.18),
            ambient_light=(0.3, 0.3, 0.34),
            lights=[
                gs.lights.DirectionalLight(dir=(1, 0.55, -1), color=(1.0, 0.94, 0.88), intensity=3.5),
                gs.lights.DirectionalLight(dir=(-1, -1, -0.6), color=(0.72, 0.85, 1.0), intensity=3.0),
            ],
        ),
        scene_options=SceneOptions(robot=rig),
        cameras_options=CamerasOptions(rec=CameraOptions(cam_resolution=(960, 960), cam_fov=46, env_idx=0))
        if args.record
        else None,
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(-1.9, -1.45, 1.25), camera_lookat=(0, 0, 0.96), camera_fov=46
        ),
        show_viewer=args.vis and not en.is_smoke(),
    )
    try:
        install_nedo_solver(env.scene, NedoOptions(colliders=(rig.robot_name,), iterations=5))
        if args.garment == "shirt":
            cloth = add_shirt(env, shirt_mesh(), robot_name=rig.robot_name, link_name="waist_pitch_link")
        else:
            cloth = add_cape(
                env,
                robot_name=rig.robot_name,
                link_name="waist_pitch_link",
                collar=(-0.128, 0, 0.29),
                width=0.38,
                length=0.76,
            )
        env.build()
        robot = env.entities[rig.robot_name]
        home = robot.get_dofs_pos()
        yaw, pitch, left, right = [
            robot.dofs_name.index(name)
            for name in (
                "waist_yaw_joint",
                "waist_pitch_joint",
                "left_shoulder_pitch_joint",
                "right_shoulder_pitch_joint",
            )
        ]
        steps = min(args.steps, 3) if en.is_smoke() else args.steps
        # Batch the position commands to avoid small GPU writes in every simulation step.
        phases = math.pi * torch.arange(steps, dtype=torch.float64, device="cpu") / HZ
        targets = home.cpu().expand(steps, -1, -1).clone()
        swing = 1 - phases.cos()
        targets[:, :, yaw] += (0.62 * phases.sin()).float()[:, None]
        targets[:, :, pitch] += (0.12 * swing).float()[:, None]
        targets[:, :, left] -= (0.55 * swing).float()[:, None]
        targets[:, :, right] -= (0.38 * (1 - (2 * phases).cos())).float()[:, None]
        if args.garment == "shirt":
            rolls = [robot.dofs_name.index(f"{side}_shoulder_roll_joint") for side in ("left", "right")]
            targets[:, :, rolls] *= (0.65 + 0.35 * phases.cos()).float()[:, None, None]
        targets = targets.to(home.device)
        if args.record:
            radius, focus = (1.78, 1.12) if args.garment == "shirt" else (2.35, 0.87)
            camera = env.cameras["rec"]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            camera.start_recording(video_path=str(args.output), fps=30)
        for i in range(steps):
            robot.control_dofs_pos(targets[i])
            env.step()
            if args.record and i % (HZ // 30) == 0:
                phase = math.pi * i / HZ
                angle = 0.45 + phase / 3 if args.garment == "shirt" else math.pi + 0.95 * math.cos(phase / 3)
                camera.set_pose(
                    pos=(radius * math.cos(angle), radius * math.sin(angle), 1.2), lookat=(0, 0, focus), up=(0, 0, 1)
                )
                camera.render_rgb()
        if args.record:
            camera.stop_recording()
        if not torch.isfinite(cloth.get_particles_pos()).all():
            raise RuntimeError("Non-finite garment positions.")
    finally:
        env.destroy()
        gs.destroy()


if __name__ == "__main__":
    main()
