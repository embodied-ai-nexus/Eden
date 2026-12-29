# Sensors and rendering

This page covers everything an Eden environment can observe besides its own state: cameras and the renderers behind
them, Gaussian-splat backgrounds, camera overlays, video recording, and the Genesis sensors (IMU, contact, lidar,
depth, tactile and the rest). Read it when you give a policy pixels, record a rollout, or attach a sensor to a robot.

Cameras are declared in a config's `cameras_options`, sensors in its `sensors_options`, and the renderer in its
`renderer_options`. All three are built with the env, in `env.build()`; afterwards they are reachable as
`env.cameras[name]`, `env.sensors[name]` and `env.scene.visualizer`.

## Cameras

### Declaring a camera

A camera is a named [`CameraOptions`](../api/options/sensors.md) entry of `CamerasOptions`. From the vision
lift task (`eden/tasks/manipulation/lift_box_rgb/config.py`), a 128x72 wrist camera mounted on the robot's tool
flange:

```python
from eden.options.camera import CameraOptions, CamerasOptions

cameras_options = CamerasOptions(
    wrist=CameraOptions(
        cam_resolution=(128, 72),
        cam_fov=80,
        attach_entity_name="robot",
        attach_link_name="attachment",
        attach_offset=(0.070, -0.026, 0.013),
        attach_quat=(0.103966, 0.692961, 0.703320, 0.119734),  # wxyz
    ),
)
```

| Field | Default | Meaning |
|---|---|---|
| `cam_pos`, `cam_lookat`, `cam_up` | `(1.5, 0.0, 1)`, `(0.0, 0.0, 0.5)`, `(0.0, 0.0, 1.0)` | World pose of a free camera. |
| `cam_resolution` | `(720, 480)` | Image size as `(width, height)`. |
| `cam_fov` | `80.0` | Vertical field of view, in degrees. |
| `cam_intrinsic` | `None` | A 3x3 intrinsic matrix. When set, it overrides `cam_fov` and `cam_resolution` (with a warning). |
| `cam_extrinsic` | `None` | A 4x4 world-to-camera matrix. When set, it overrides `cam_pos`, `cam_lookat` and `cam_up`. |
| `cam_near`, `cam_far` | `None` | Clipping planes in meters; `None` keeps the renderer's default. |
| `model`, `lens`, `cam_aperture` | `"pinhole"`, `None`, `2.0` | Camera model (`"pinhole"`, `"fisheye"`, or deprecated `"thinlens"`), optional Genesis lens (`gs.options.ThinLens` or calibrated Kannala-Brandt `gs.options.FisheyeLens`), and aperture (for `"thinlens"`). Passing `lens=FisheyeLens(...)` selects `"fisheye"` and derives the field of view from the lens. |
| `follow_entity_name` | `""` | Follow an entity, keeping the camera's orientation. `cam_pos` / `cam_lookat` are the camera's world pose while the entity stands at its default root pose, and the camera keeps that offset from the entity's position as it moves. |
| `attach_entity_name`, `attach_link_name`, `attach_offset`, `attach_quat` | `""`, `""`, `None`, `None` | Mount the camera on a link. All four go together; the quaternion is wxyz. |
| `debug` | `False` | Draw scene debug markers (lines, arrows, spheres, frames) in this camera's frames. |
| `overlays` | `[]` | What is painted onto every RGB frame (see [Camera overlays](#camera-overlays)). |
| `lux_options` | `None` | Per-camera `LuxRendererOptions` (look, lights, samples); `None` inherits the scene's `renderer_options`. |

`follow_entity_name` and the `attach_*` fields exclude each other. An entity name that does not exist raises at build
and lists the scene's entities.

### Reading images

On a built env, a camera renders on demand:

| Method | Returns |
|---|---|
| `render_rgb()` | The RGB frame, with the camera's overlays painted on. Recorded when the camera is recording. |
| `render_depth()` | Depth. |
| `render_segm()` | Segmentation ids. |
| `render_normal()` | Surface normals. |
| `render_pointcloud(world_frame=True)` | `(points, valid_mask)`, one 3D point per pixel. |
| `render(rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False)` | The raw multi-output pass, `(rgb, depth, segmentation, normal)`. No overlays. |
| `snapshot(image_path=None)` | Writes `render_rgb()` of the first image to a PNG (default `{log_dir}/snapshot_<time>.png`). |

Every Eden camera renders every environment in one batched Lux launch and returns torch tensors on the env's device
with a leading environment dimension `(N, ...)`.

The pose can be read and moved after the build: `get_pos()`, `get_quat()`, `get_lookat()`, `get_up()`,
`get_transform()`, `set_pose(transform=None, pos=None, lookat=None, up=None)`, `set_pos(pos)`, `set_quat(quat)`,
each with an optional `envs_idx=`.

### Cameras as observations

Five observation terms read a camera by name: `rgb_image`, `depth_image`, `segmentation_image`, `normal_image` and
`pointcloud_image` (which zeroes the pixels that hit nothing, so infinite depth never reaches the policy).
`rgb_image` returns Lux's native output, `(N, H, W, 3)` `uint8`, unless you ask for a CNN-ready tensor:
`normalize=True` converts to float in `[0, 1]`, `channels_first=True` permutes to `(N, C, H, W)`. The vision lift
task feeds the wrist camera to its CNN this way:

```python
from eden import observations
from eden.options import ObservationGroupOptions
from eden.terms import ObsTerm

wrist_rgb = ObsTerm.configure(
    func=observations.rgb_image,
    params={"camera_name": "wrist", "normalize": True, "channels_first": True},
)
camera_group = ObservationGroupOptions(wrist_rgb=wrist_rgb, enable_corruption=False)
```

A group that holds a single image term keeps its `(N, C, H, W)` shape, which is how rsl_rl's CNN actor-critic
recognizes an image group. See [Observations](observations.md) for groups, noise and history.

Rendering one image per environment per step is the expensive part of a vision task: use a lightweight look
(`"unlit"`, `"lights"`, or `"rasterizer"`) and enable `rt_cores="auto"` (the default) when training from pixels with
many environments.

### Segmentation

`EnvOptions.segmentation_level` (`"entity"` by default, or `"link"`, `"geom"`) sets what one segmentation id stands
for. `env.segmentation_idx_dict` maps an id to the scene element (an `entity_idx`, or a tuple at link and geom level);
`env.entity_segmentation_ids` maps the other way, `entity_idx -> [ids]`. Use the latter to mask an entity out of a
segmentation image: at link or geom level an entity owns several ids.

## Renderer (Lux)

All Eden cameras and interactive viewers render with [Lux](https://github.com/embodied-ai-nexus/Lux)
(`LuxRendererOptions`, the default `renderer_options`), on CUDA, Metal and Genesis' CPU backend alike.

Lux ray traces Genesis scenes (rigid, kinematic/Mochi, deformable, and particle/fluid entities) on the GPU or CPU,
every environment of every camera in one launch, and writes the images straight into torch tensors.
`LuxRendererOptions.look` picks the shading:

| `look` | Shading | Use it for |
|---|---|---|
| `"rasterizer"` (default) | pyrender's metallic-roughness BRDF under `VisOptions`' lights and ambient light, shadow rays when `EnvOptions.rasterizer_shadows` | General-purpose shading matching Genesis' default `VisOptions` lights and `EnvOptions.background_color`. |
| `"lights"` | the `lights` list (`LuxLightOptions`), with `ambient`, `diffuse` and `materials` | Fast batched RL training with custom declarative lights (e.g. `materials="linear"`, `transparency=False`). |
| `"demo"` | physically based shading, an environment map (`env_map`, a sky by default) with ambient occlusion, a sun, exposure and tone mapping; `samples` renders averaged, `denoise` | Studio PBR demo recordings and Gaussian-splat IBL compositing (`env_map="splats"`). |
| `"pathtracer"` | multi-bounce Monte Carlo path tracing (`lux.shaders.PathTracer.from_scene`) with automatic glass/metal/emissive surface conversion, environment map, a sun, Uncharted2 tone mapping; `samples` renders averaged, `denoise` | Photorealistic multi-bounce path tracing (glass, metals, reflections, emissive surfaces). |
| `"unlit"` | the base colour | Fastest training look when shading is unnecessary. |

```python
from eden.options import LuxLightOptions, LuxRendererOptions

renderer_options = LuxRendererOptions(
    look="lights",
    lights=[LuxLightOptions(kind="directional", dir=(-1.0, -1.0, -1.5), intensity=1.4, shadow=True)],
    ambient=(0.05, 0.05, 0.05),
    materials="linear",
    transparency=False,
)
```

Every Eden camera supports RGB, depth (planar for pinhole/thin-lens, radial for fisheye; `cam_far` where nothing is
hit), segmentation, normals and point clouds, with free poses, link attachments, and `follow_entity_name`. Pinhole
cameras (including arbitrary `cam_intrinsic` with `fx != fy` and off-center principal points), thin-lens cameras
(`lens=ThinLens(...)` or legacy `model="thinlens"`), and fisheye cameras (`model="fisheye"` or `lens=FisheyeLens(...)`)
are supported. Cameras with the same resolution, depth convention, debug-marker flag, and look share one
`lux.Renderer`, which renders once per change of the scene however many of its outputs are read. Each camera renders
every environment, so a recording writes one video per environment.

Particle-based entities (SPH, MPM, PBD liquids) render automatically via `LuxRendererOptions.particles` (`"auto"`,
`"surface"` for reconstructed continuum meshes, or `"particles"` for fast GPU sphere clouds) and `surface_backend`
(`"gpu"` or `"cpu"`).

A camera can take its own look or lights through `CameraOptions.lux_options`. A recording camera can then render
`"demo"` or `"pathtracer"` frames while observation cameras stay on a fast look, or one camera (such as LIBERO's
`agentview`) can carry its own light rig; `eden inference --rec --rec_look demo` (or `--rec_look pathtracer`) sets it
on the `rec` camera. A `"demo"` or `"pathtracer"` frame costs `samples` renders.

`rt_cores` runs the traversal on NVIDIA RT cores through OptiX. The default, `"auto"`, uses OptiX when available on
CUDA and falls back to Lux's own traversal otherwise; `True` raises instead of falling back, `False` never tries.
`denoise=True` runs the OptiX denoiser on CUDA and Intel OIDN on Metal/CPU.

### Surfaces

What a body looks like is its `surface`, an `eden.options.surfaces` class: `DefaultSurfaceOptions`,
`PlasticSurfaceOptions`, `MetalSurfaceOptions`, `BSDFSurfaceOptions`, `GlassSurfaceOptions`,
`WaterSurfaceOptions` or `EmissionSurfaceOptions`. A Genesis `gs.surfaces.*` object is accepted too.

## Gaussian splats

A Gaussian splat gives a scene a photoreal background (a captured kitchen, a table top) while the physics runs on
simple collision geometry. Any config (`EdenConfig`, `EdenRLConfig`, or `EdenMimicConfig`) accepts
`splat_options=SplatOptions(...)` and renders the splats natively inside Lux (both cameras and the interactive
`lux.Viewer` when `show_viewer=True`) on CUDA, Metal and CPU, with no extra dependencies or per-camera overlay required.

Each splat is a [`PCDOptions`](../api/options/splat.md) entry given as a named extra of `SplatOptions`. `path` is a
`.ply` or `.spz` file, fetched from the Hugging Face dataset named by `registry` / `dataset` when it is not a local
file; `scale`, `pos` and `quat` (wxyz) place it.

From the PolaRiS port (`eden/tasks/polaris/base_config.py`), simplified:

```python
from eden.options.splat import PCDOptions, SplatOptions

splat_options = SplatOptions(
    background=PCDOptions(
        path=path,
        dataset="eden_polaris",
        assets_subdir="polaris",
        scale=scale,
        pos=pos,
        quat=quat,
        hides=["plane"],
    ),
)
```

Lux depth-composites the splat directly against the simulated meshes in every camera pass:

- `PCDOptions.hides` names collision proxy entities (such as `["plane"]` standing in for a real table) that should be
  hidden from rendering so the splat shows in their place while physics collisions remain active.
- `PCDOptions.composite` selects `"depth"` (default: 3D depth-interleaved against simulated meshes) or `"background"`
  (always behind visible non-hidden meshes — ideal for uncalibrated real-to-sim background captures).
- `LuxRendererOptions(look="demo", env_map="splats", splat_ibl_origin=...)` bakes an environment map from the scene's
  splats (`EnvironmentMaps.from_splats`) and estimates a matched directional key light (`Lighting.from_env_map`) so
  simulated robots and objects match the captured room's lighting automatically.
- `PCDOptions.attach_entity` / `attach_link` bind a splat to an entity or link so it tracks each environment's
  simulated pose automatically.
- `PCDOptions.shadow_strength` (with `shadow_radius`, `shadow_samples`, `shadow_smooth`) casts soft shadows from
  simulated meshes onto the splat surface.
- `SplatOptions.ray_traced=True` renders splats inside Lux's PBR / path-tracer ray pass (and `splat_shadows=True`
  casts shadows from splats onto meshes).
- `SplatOptions.splat_cache` (default `True`) caches sorted splat order across frames; disable it for splats that move
  every frame.

## Camera overlays

Some task state is visible in the real world but has no geometry in the scene: ink on a whiteboard, strokes of a
brush. A camera overlay paints that state onto every RGB frame the camera produces, after the renderer made it. A
background composite is an overlay too. Overlays apply in `render_rgb()`, so they reach the returned frame, the
recording, `snapshot()` and any observation that reads the camera; `render()` stays the raw pass.

An overlay is declared by registry key on `CameraOptions.overlays`, with the overlay class's `configure()`, so it
survives a saved `config.json`. From the whiteboard task (`eden/tasks/whiteboard/config.py`):

```python
from eden.entities.camera_overlays import PlanePaintOverlay

CameraOptions(
    cam_pos=(-0.30, -1.05, 1.68),
    cam_lookat=(0.45, 0.02, 1.18),
    cam_fov=42.0,
    cam_resolution=(960, 540),
    overlays=[PlanePaintOverlay.configure(metric_name="drawing", color=ink)],
)
```

Eden ships two overlays (`eden.entities.camera_overlays`):

| Overlay | Paints |
|---|---|
| `PlanePaintOverlay(metric_name, color=None, max_gap=0.002, supersample=4)` | The marks a metric term returns (a `PaintedPlaneSource`, such as the whiteboard's drawing metric) where the camera sees the plane they lie on. Shaded like the surface, so marks keep its shadows. |
| `BackgroundImageComposite(image_path, entities=[], shadow_strength=0.0)` | An image in place of the background: a real-image backdrop, or a green screen. |

Rules:

- **One background composite per camera, declared first.** The overlays after it leave its pixels alone, since
  they no longer show the sim surface an overlay locates its marks on.
- **Parameters are checked in the config.** An unknown parameter or a bad value raises when the
  `CameraOverlayOptions` is constructed, naming the overlay and its parameters.
- **A point-cloud overlay costs a second render.** `PlanePaintOverlay` needs each pixel's world point, so the camera
  renders the view's depth once more per frame (once for all its overlays).
- **`PlanePaintOverlay` needs a plain-coloured surface** under Lux's `"unlit"`, `"rasterizer"`, or `"lights"` look;
  an image-textured surface and tone-mapped looks (`"demo"`, `"pathtracer"`) are refused at build.
- **Frames rendered before the managers exist are not painted**, for instance the one the observation manager
  renders while it loads to size its terms.

### Shadows on a background

By default a composited background receives no shadows: the objects seem to float. Set `shadow_strength` (0 to 1) to
darken the background wherever the sim pass shows a shadow on the composite's `entities`; it needs at least one
entity, since the shadows are read from them.

Lux renders the view again with its lights' shadows off, once per step for all the cameras it draws, so any surface
works in every look that casts shadows (`"rasterizer"` with `EnvOptions.rasterizer_shadows=True`, `"lights"` with a
light of `shadow=True`, `"demo"`, or `"pathtracer"`). The `"demo"` look's sky lights the shadowed floor too, so its
shadows are lighter than the other looks'. Shading holds about `20 * N * H * W` bytes of temporaries per frame
(about 1 GB at 1024 envs of 224x224).

### Writing an overlay

Subclass `CameraOverlay`, declare its parameters as class attributes, register it with
`@CAMERA_OVERLAY_REGISTRY.register()`, and implement `paint(rgb, buffers, envs_idx)`. `rgb` is `(N, H, W, 3)` on the
env's device in the renderer's dtype; return the same shape and dtype, and never write into `rgb` (it may be the
renderer's own buffer). Set `_needs_segmentation = True` or `_needs_pointcloud = True` to receive those in `buffers`.
Resolve whatever the overlay reads in `build()`, which runs after the managers are built, and check parameter values in
the classmethod `check_parameters(params)`.

## Recording video

Recording belongs to Eden's `Camera`:

```python
camera = env.cameras["rec"]
camera.start_recording("rollout.mp4", fps=1.0 / env.dt)   # real-time playback
for _ in range(steps):
    env.step(actions)
    camera.render_rgb()                                   # one frame per call
camera.stop_recording()
```

The contract:

- **One frame per `render()` or `render_rgb()` call**, not per `scene.step()`. A kinematic replay that never steps
  the scene records exactly as a stepped rollout does.
- `start_recording(video_path=None, fps=60.0)` fixes the path and the frame rate for the whole video. The default
  path is `{log_dir}/video_<time>.mp4`. Playback runs at `fps` render calls per second, whatever the simulation time
  step, so pass `fps=1 / env.dt` for real time when you render once per control step. (`eden inference --rec`
  uses the default 60 fps and renders once per control step, so a task with a 50 Hz policy plays back 1.2x fast.)
- Frames are encoded on a background thread and streamed to the file, so a long recording does not fill memory.
- A camera that renders several environments writes one video per environment, `{stem}_{i}{ext}`.
- Starting a second recording raises, stopping one that was never started raises, and a recording that captured no
  frame writes no file and warns. A camera destroyed while recording finalizes its file.

!!! warning "Never use Genesis' own `start_recording`"
    Genesis' `gs.Camera.start_recording` captures inside `scene.step()`, so it records nothing for a replay script.
    Use `Camera.start_recording` / `stop_recording`. Contributors: do not inline `Camera._render()` into `render()` —
    the public methods record exactly once per call, and the inlined call would capture twice.

`eden inference --rec` records a run without any code: it calls `config.add_recording_camera()`, which adds
`config.recording_camera()` as a camera named `rec`, and records it every step to the run's log directory. The default
recording camera follows the `robot` entity from 1.5 m out; a task whose subject is elsewhere, or that paints state
through an overlay, overrides `recording_camera()`. A `rec` camera the config already declares is kept; if it lacks
the overlays of the task's own recording camera, Eden warns and names them. The recording camera is a method rather
than a `cameras_options` entry so that training runs never pay for it.

## Sensors

A sensor is a named [`SensorOptions`](../api/options/sensors.md) entry of `SensorsOptions`, wrapping either a Lux GPU
range sensor (`LidarOptions`, `RadarOptions`, `UltrasonicOptions`) or any Genesis sensor options (`gs.sensors.*`).
From `examples/recipes/sensors/sensors_imu_contact_go1.py` and `sensors_lidar_go2.py`:

```python
import genesis as gs

from eden.options.sensors import LidarOptions, RadarOptions, SensorOptions, SensorsOptions, UltrasonicOptions

sensors_options = SensorsOptions(
    imu=SensorOptions(
        sensor=gs.sensors.IMU(delay=0.01, acc_noise=(0.01, 0.01, 0.01)),
        attach_entity_name="robot",
    ),
    contact_fl=SensorOptions(
        sensor=gs.sensors.Contact(),
        attach_entity_name="robot",
        attach_link_name="FL_foot",
    ),
    lidar=SensorOptions(
        sensor=LidarOptions.livox_mid360(pos_offset=(0.3, 0.0, 0.1), return_points=False),
        attach_entity_name="robot",
    ),
    radar=SensorOptions(
        sensor=RadarOptions(pos_offset=(0.3, 0.0, 0.1)),
        attach_entity_name="robot",
    ),
    sonar=SensorOptions(
        sensor=UltrasonicOptions.hcsr04(pos_offset=(0.25, 0.0, 0.1)),
        attach_entity_name="robot",
    ),
)
```

After the build, `env.sensors[name].read()` returns the measured value (with noise, delay and jitter applied) and
`read_ground_truth()` the noiseless one. `get_pos()` / `get_quat()` give the sensor's world pose (wxyz), and
`set_pos_offset()` / `set_quat_offset()` move an attached sensor relative to its link.

| `SensorOptions` field | Meaning |
|---|---|
| `sensor` | A Lux range sensor (`LidarOptions`, `RadarOptions`, `UltrasonicOptions`) or Genesis sensor options (`gs.sensors.*`, or an Eden engine sensor). |
| `attach_entity_name`, `attach_link_name` | The entity and link the sensor rides on. Empty for a static sensor. Eden resolves them at build into the anchor link (entity's base link when `attach_link_name` is empty). |
| `track_link_names` | For Genesis sensors with a `track_link_idx` field: links to track, each `"entity"` (all its links) or `"entity/link"`. Eden writes them into `track_link_idx` as `gs.indices` selectors. |
| `filter_link_names` | For contact sensors (`Contact`, `ContactForce`, and the taxels): counterpart links to ignore, same grammar. Refused on a sensor without `filter_link_idx`. |

### Lux GPU range sensors

Prefer Eden's Lux-backed range sensors for LiDAR, radar, and ultrasonic sensing (and `CameraOptions` + `render_depth()`
for depth cameras): they trace visual meshes (plus deformables and Gaussian splats) in one batched GPU launch with
optional OptiX RT-core acceleration (`rt_cores="auto"`), evaluate lazily only when `.read()` is called (zero cost on
unread physics substeps), and run **4–17× faster** than Genesis' collision raycaster at RL batch sizes.

| Options class (`eden.options.sensors`) | Presets / modes | `read()` returns |
|---|---|---|
| `LidarOptions` | `ouster_os1_64`, `ouster_os0_128`, `velodyne_vlp16`, `hesai_xt32`, `livox_mid360`, `planar_2d`, `grid`, or custom spherical | `lux.LidarScan(ranges, points, intensity, valid, segmentation)` |
| `RadarOptions` | 77 GHz FMCW (`fov`, `n_rays`, Doppler velocity, RCS, 4th-power SNR gating) | `lux.RadarScan(ranges, azimuth, elevation, doppler_vel, rcs_db, snr_db, points, valid)` |
| `UltrasonicOptions` | `hcsr04`, `bosch_uss`; single transducer (`pos_offset`/`euler_offset`) or multi-transducer bumper array (`pos_offsets`/`euler_offsets`) | `lux.UltrasonicReading(distance, valid, hit_point, incidence_cos)` |

Lux range sensor reads return persistent GPU views refilled on each `read()` call (clone tensors to retain past scans;
`read_ground_truth()` returns cloned noiseless tensors). For `LidarOptions`, `return_points=False` and
`return_intensity=False` skip point/normal buffers for maximum RL throughput; see
`examples/recipes/sensors/sensors_lidar_go2.py`.

### Genesis sensors

Every Genesis sensor options class also works (contact, IMU, joint torque, tactile, and collision raycasters):

| Sensor (`gs.sensors.*`) | Measures |
|---|---|
| `IMU` | Linear acceleration and angular velocity of a link. |
| `Contact` | Whether a link is in contact. |
| `ContactForce` | Contact force on a link. |
| `JointTorque` | Joint torques of an entity. |
| `KinematicTaxel`, `ElastomerTaxel`, `ProximityTaxel`, `ContactProbe`, `ContactDepthProbe` | Tactile readings at probe points on a link. |
| `SurfaceDistanceProbe`, `TemperatureGrid` | Distance to surfaces; a temperature grid. |
| `Lidar`, `DepthCamera` | Genesis collision-mesh raycasters (prefer `LidarOptions` / `CameraOptions` for speed). |

Eden's own audio sensors (motor noise, contact sounds, a piano, microphones) are described in
[Engine add-ons](engine-addons.md).

### Sensors as observations

`SensorRead` concatenates sensor readings into one observation: `sensor_names` (sensor names, regular expressions or
glob patterns; `None`, the default, for every sensor), `read_ground_truth` (default `False`) and an optional
`post_process_func` applied to each reading. NamedTuple and dataclass readings (such as `LidarScan`, `RadarScan`,
`UltrasonicReading`) contribute each of their non-`None` tensors, flattened to `(num_envs, -1)` and cast to float.

```python
from eden import observations

contacts = observations.SensorRead.configure(sensor_names=["contact_*"])
```

### When sensors update

By default (`EnvOptions.update_sensors_every_substep=False`) Genesis' sensor update runs only on the **last** scene
step of a control step: the intermediate readings would be overwritten before the observation manager reads them at
the end of `env.step()`, so updating them is wasted work. For ray-casting sensors it is a large saving; the code
comment in `EnvBase._scene_step_with_sensor_gating` records about 2.3x on a depth-camera motion-tracking task at
`decimation=4`.

The skip turns itself off when any sensor sets Genesis' `delay` or `history_length`, whose buffers need a fresh sample
every simulation step. Set `update_sensors_every_substep=True` to update on every step unconditionally. Eden's audio
sensors advance their per-step state outside this loop, so they keep time either way (see
[Engine add-ons](engine-addons.md)).

## The viewer and browser recordings

`show_viewer=True` (on `EnvBase` or `from_config`) opens Lux's interactive viewer (`lux.Viewer`). Lux's viewer renders
the task's look with FXAA, Gaussian splats, debug markers, and runtime debug-view switching (`S` switches to a
headlight look, `]` and `[` cycle environments, `O` toggles orthographic projection), refreshes on every
`scene.step()`, solver setter, and `scene.visualizer.update()`, and holds stepping to `ViewerOptions.realtime_factor`
times real time. `env.viewer` is the open viewer (`scene.viewer` is `None`); it exposes `camera_pose`,
`set_camera_pose()`, `is_alive()`, `screen_ray()`, `pick()`, and `add_plugin()` for Lux `ViewerPlugin`s (including
`eden show`, `eden arrange`, `SliderGUI`, `MeshPointSelectorPlugin`, `lux.viewer.ControlPanelPlugin`, and
`lux.viewer.MouseInteractionPlugin`). These `EnvOptions` fields change what the viewer draws: `show_link_frame`,
`show_world_frame`, `show_camera_frustums`, `show_FPS` (all `False`), `enable_default_keybinds` (`True`), and
`background_color`.

`eden.extensions.visualization.viser.ViserViewer` shows a running scene in the browser through
[Viser](https://viser.studio) (the `vis` extra: `pip install 'eden-world[vis]'` / `uv sync --inexact --extra vis`;
recording needs Viser 1.1.0 or newer). It can also record a trajectory into a file anyone can replay in a browser:

```python
from eden.extensions.visualization.viser import ViserViewer

viewer = ViserViewer(env, enable_gui=False)           # host="localhost", port=8080 by default
viewer.server.initial_camera.position = (2.5, -2.5, 1.5)
viewer.server.initial_camera.look_at = (0.0, 0.0, 0.3)
try:
    viewer.start_recording("trajectory.html")
    for _ in range(200):
        env.step()
        viewer.update()
    viewer.stop_recording()
finally:
    viewer.close()
```

- `start_recording(output_path, fps=None)` captures the scene at time zero. The path must end in `.html` (a
  standalone page with the player, which you can open directly or embed in an `<iframe>`) or `.viser` (the binary
  recording, for a Viser player you host). Each `update()` advances playback by `env.dt`, or by `1 / fps` when `fps`
  is given, independent of wall-clock speed. Call the recording methods and `update()` from the simulation thread.
- `stop_recording()` saves the file atomically and returns its path; a failed save ends the recording, since Viser's
  serializer is single-use. `close()` saves an active recording and stops the server; `is_recording` reports whether
  one is open.
- A recording keeps interactive camera control and trajectory playback, not GUI callbacks or a live simulation. It is
  held in memory until saved, and its size is dominated by the meshes, not by the number of frames.

`examples/recipes/rendering/viser_recording.py -c -s 200 -o go1.html` records a Go1 headless on the CPU;
`viser_visualization.py` in the same folder shows the live viewer.

## See also

- [Physics](physics.md): time stepping and solver settings, including the Mochi solver's renderer limits.
- [Observations](observations.md): image and sensor observation groups, noise and history.
- [Scenes and terrains](scenes-and-terrains.md): splat scenes and real-to-sim assets.
- [Engine add-ons](engine-addons.md): Eden's audio sensors and how out-of-tree sensors are hosted.
- API: [camera and sensor options](../api/options/sensors.md), [splat options](../api/options/splat.md),
  [`Camera` and overlays](../api/entities.md), [engine sensors](../api/engine.md),
  [visualization](../api/extensions/visualization.md).
