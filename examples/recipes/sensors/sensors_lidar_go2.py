"""Lux GPU LiDAR, Radar, and Ultrasonic sensors on a Go2 robot surrounded by obstacle rings.

---
tier: recipe
capabilities: [sensor.lidar, sensor.radar, sensor.ultrasonic, robot.go2]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/sensors/sensors_lidar_go2.py -v
---

Demonstrates how to configure Lux GPU range sensors (:class:`LidarOptions`, :class:`RadarOptions`,
:class:`UltrasonicOptions`) attached to a Go2 robot surrounded by obstacle rings, using the Eden
pipeline.

By default the LiDAR runs in *distance-only* mode (``return_points=False``), which avoids
allocating and writing a 3D point cloud. Pass ``--keep-points`` to also return ``read().points``
(and visualize the hit points in the Lux viewer when ``-v`` is passed).

Usage:
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -v                       # spherical LiDAR
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -v --pattern grid        # height-scan grid LiDAR
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -v --pattern livox       # Livox Mid-360 preset
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -v --pattern ouster      # Ouster OS1-64 preset
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -v --pattern radar       # 77 GHz FMCW radar
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -v --pattern ultrasonic  # 8-sensor bumper sonar array
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -v --keep-points         # also return xyz hit points
    uv run python examples/recipes/sensors/sensors_lidar_go2.py -c -s 50                 # CPU mode, 50 steps
"""

from argparse import ArgumentParser

import genesis as gs
import numpy as np

import eden as en
from eden.envs.base import EnvBase
from eden.options import BoxOptions, CylinderOptions, EnvOptions, PlaneOptions, PrimitiveOptions, SceneOptions
from eden.options.sensors import LidarOptions, RadarOptions, SensorOptions, SensorsOptions, UltrasonicOptions

# Obstacle layout
NUM_CYLINDERS = 8
NUM_BOXES = 6
CYLINDER_RING_RADIUS = 3.0
BOX_RING_RADIUS = 5.0


def build_obstacle_entities() -> dict[str, PrimitiveOptions]:
    """Create cylinder and box obstacles arranged in rings around the origin."""
    obstacles: dict[str, PrimitiveOptions] = {}

    for i in range(NUM_CYLINDERS):
        angle = 2 * np.pi * i / NUM_CYLINDERS
        x = CYLINDER_RING_RADIUS * np.cos(angle)
        y = CYLINDER_RING_RADIUS * np.sin(angle)
        obstacles[f"cylinder_{i}"] = CylinderOptions(
            height=1.5,
            radius=0.3,
            fixed=True,
            default_root_pos=(x, y, 0.75),
        )

    for i in range(NUM_BOXES):
        angle = 2 * np.pi * i / NUM_BOXES + np.pi / 6
        x = BOX_RING_RADIUS * np.cos(angle)
        y = BOX_RING_RADIUS * np.sin(angle)
        obstacles[f"box_{i}"] = BoxOptions(
            size=(0.5, 0.5, 2.0 * (i + 1) / NUM_BOXES),
            fixed=False,
            default_root_pos=(x, y, 1.0),
        )

    return obstacles


def build_sensor(pattern: str, *, keep_points: bool = False):
    """Build a Lux range sensor options object for the chosen sensor mode."""
    mount = dict(pos_offset=(0.3, 0.0, 0.1), euler_offset=(0.0, 0.0, 0.0))

    if pattern == "grid":
        return LidarOptions.grid(
            size=(2.0, 2.0),
            resolution=0.1,
            return_world_frame=True,
            return_points=keep_points,
            **mount,
        )
    if pattern == "livox":
        return LidarOptions.livox_mid360(
            return_world_frame=True,
            return_points=keep_points,
            return_intensity=True,
            **mount,
        )
    if pattern == "ouster":
        return LidarOptions.ouster_os1_64(
            return_world_frame=True,
            return_points=keep_points,
            **mount,
        )
    if pattern == "radar":
        return RadarOptions(fov=(120.0, 20.0), n_rays=(64, 16), **mount)
    if pattern == "ultrasonic":
        angles = np.linspace(0.0, 360.0, 8, endpoint=False)
        pos_offsets = [(0.25 * float(np.cos(np.deg2rad(a))), 0.15 * float(np.sin(np.deg2rad(a))), 0.1) for a in angles]
        euler_offsets = [(0.0, 0.0, float(a)) for a in angles]
        return UltrasonicOptions.hcsr04(pos_offsets=pos_offsets, euler_offsets=euler_offsets)
    return LidarOptions(
        fov=(360.0, 60.0),
        n_points=(128, 64),
        return_world_frame=True,
        return_points=keep_points,
        **mount,
    )


def main():
    parser = ArgumentParser()
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU instead of the GPU")
    parser.add_argument("-v", "--vis", action="store_true", help="Open the interactive viewer")
    parser.add_argument("-s", "--steps", type=int, default=100, help="Number of steps to run")
    parser.add_argument(
        "--pattern",
        type=str,
        default="spherical",
        choices=("spherical", "grid", "livox", "ouster", "radar", "ultrasonic"),
        help="Range sensor pattern / modality",
    )
    parser.add_argument(
        "--keep-points",
        action="store_true",
        help="Also return xyz hit points (disable distance-only mode for LiDAR)",
    )
    args = parser.parse_args()

    en.init(backend=gs.cpu if args.cpu else gs.gpu, debug=True)

    obstacles = build_obstacle_entities()

    env = EnvBase(
        env_options=EnvOptions(
            num_envs=4,
            env_spacing=(12.0, 12.0),
            enable_default_keybinds=False,
            show_FPS=False,
        ),
        scene_options=SceneOptions(
            floor=PlaneOptions(),
            robot=en.robots.Go2(is_fixed_base=True),
            **obstacles,
        ),
        sensors_options=SensorsOptions(
            range_sensor=SensorOptions(
                sensor=build_sensor(args.pattern, keep_points=args.keep_points),
                attach_entity_name="robot",
            ),
        ),
        show_viewer=args.vis,
    )

    env.build()
    env.reset()

    step = 0
    while step < args.steps or args.vis:
        env.step()
        step += 1
        if en.is_smoke() and step >= 5:
            break

        data = env.sensors["range_sensor"].read()
        if args.pattern == "ultrasonic":
            print(f"step {step}: distance shape={tuple(data.distance.shape)}, valid={int(data.valid.sum())}")
        elif args.pattern == "radar":
            print(
                f"step {step}: ranges shape={tuple(data.ranges.shape)}, "
                f"valid={int(data.valid.sum())}, max_snr_db={float(data.snr_db[data.valid].max()) if data.valid.any() else 0.0:.1f}"
            )
        else:
            points_shape = None if data.points is None else tuple(data.points.shape)
            print(
                f"step {step}: ranges shape={tuple(data.ranges.shape)}, "
                f"points={points_shape}, valid={int(data.valid.sum())}"
            )


if __name__ == "__main__":
    main()
