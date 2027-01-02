# Motion Retargeting

Retargeting maps motion recorded on one body (a person, a MANO hand) onto a robot with different proportions and
joints. `eden retarget` runs Eden's retargeting backends as batch jobs from the shell; this page covers each
subcommand, the data it needs, what it writes, and the Python API behind it. For hand-only retargeting from
keypoints in Python (live teleoperation included), see [Dex retargeting](dex-retargeting.md).

![SMPL motion retargeted to humanoids](../assets/readme/retarget_soma.webp)

## Pick a backend

```bash
eden retarget surface --source omomo|grab|seed --src <clip-or-directory> [--objects <root>] --body-model-path <path> --out <file-or-directory>
eden retarget omniretarget --src <OMOMO .pt dir> --task-name <clip> --out <dir>
eden retarget otretarget   --source omomo|seed --src <clip(s)> --body-model-path <path> --out <dir>
eden retarget soma         --src <SMPL .npz or dir> --body-model-path <path> --out <dir>
eden retarget dex          --src <keypoints .npz or dir> --out <.pkl or dir>
eden retarget flashdex import    --source taco --raw <release> --mano-dir <dir> --dataset <dir>
eden retarget flashdex kinematic --dataset <dir> --robot xhand
```

| subcommand | backend | input | output | target |
|---|---|---|---|---|
| `surface` | Experimental batched surface solver | canonical OMOMO, raw GRAB or SOMA-rig BVH | one `.npz` per clip | G1 or Oli, with or without Wuji hands, or one fixed Wuji hand |
| `omniretarget` | `OmniRetargeter`: interaction-mesh (Laplacian) IK | one OMOMO (Holosoma) sequence, body only | `<clip>.npy`, `(T, 7 + 29)` qpos | G1, 29 DOF |
| `otretarget` | `OTRetargeter`: surface interactions carried by optimal transport, robot and objects solved together | canonical OMOMO SMPL-X sequences with objects, or SOMA-rig `.bvh` | `<rig>_<clip>.npz` (`RetargetResult`) | G1 or LimX Oli, with or without Wuji hands |
| `soma` | `SomaRetargeter`: the `eden-soma-retargeter` library | AMASS-style SMPL / SMPL-H / SMPL-X `.npz` | `.npz` with `qpos`, `dof_names`, `fps` | G1 or LimX Oli |
| `dex` | `DexRetargeter`: position optimizer | MANO keypoints `(T, 21, 3)` | `.pkl` of per-frame qpos | XHand (right) |
| `flashdex` | FlashDexRetarget kinematic pipeline | a released hand-object dataset (TACO, OakInk2, HOT3D, DexYCB) | `<dataset>/<robot>/motion.pt` | bimanual XHand or Sharpa Wave |

Rules of thumb: use `soma` for large body-only libraries (AMASS and video estimates), `otretarget` when the human
touches objects or the floor matters and you want the object moved with the robot, `omniretarget` for a quick
body-only OMOMO clip, and `flashdex` to turn hand-object datasets into training data for dexterous hands. No motion
capture at hand? [`eden pose gvhmr`](pose-estimation.md) recovers an AMASS-style SMPL-X clip from a video that
`soma` then retargets.

![Human-object demonstrations retargeted with their objects](../assets/readme/retarget_hoi_grid.webp)

## Install

Every subcommand's `--help` works without its backend; a missing backend fails with the command to install it.

| subcommand | extra |
|---|---|
| `omniretarget` | `all` (it needs `cvxpy`, which only that extra brings) |
| `otretarget` | `ot-retargeter` |
| `surface` | `surface-retargeter` for geometry and source loading, plus Triton for CUDA |
| `soma` | `soma-retargeter` (checkout only, see below) |
| `dex` | `dex-retargeter` |
| `flashdex` | `flashdexretarget` |

=== "uv (checkout)"

    ```bash
    uv sync --inexact --extra surface-retargeter
    uv sync --inexact --extra ot-retargeter
    uv sync --inexact --extra soma-retargeter
    uv sync --inexact --extra dex-retargeter
    uv sync --inexact --extra flashdexretarget
    uv sync --inexact --extra all
    ```

=== "pip"

    ```bash
    pip install 'eden-world[surface-retargeter]'
    pip install 'eden-world[ot-retargeter]'
    pip install 'eden-world[dex-retargeter]'
    pip install 'eden-world[flashdexretarget]'
    pip install 'eden-world[all]'
    ```

!!! note "`soma-retargeter` is uv-only"
    `eden-soma-retargeter` pins a `trimesh` version that conflicts with Genesis's, and only the checkout's uv
    override reconciles them, so pip cannot install this extra. Use `uv sync --inexact --extra soma-retargeter` in
    a checkout.

## Shared `--src` / `--out` conventions

`soma`, `dex` and `otretarget --source seed` accept a single file or a directory for `--src`:

- A **directory** is searched recursively. `soma` and `dex` mirror the source tree under `--out`, one output per
  input. `otretarget` writes flat `<rig>_<clip>.npz` files and refuses two clips with the same name in different
  folders.
- With a **single file**, `soma` and `dex` accept a file or a directory for `--out`.
- `soma` and `dex` refuse to write onto their own input, so `--src` equal to `--out` raises instead of overwriting
  clips.

Batch flags:

| flag | subcommands | effect |
|---|---|---|
| `--skip-existing` | `omniretarget`, `otretarget`, `soma`, `dex`, `surface` | skip a clip whose output exists, so a long batch can resume |
| `--num-frames N` | `omniretarget`, `otretarget`, `soma`, `surface` | keep the first `N` frames of each clip (quick tests) |
| `--cpu` | `otretarget`, `soma`, `surface` | run on the CPU backend instead of the GPU |

## `omniretarget`: OMOMO human motion → G1

Retargets the body motion of one OMOMO sequence onto the 29-DOF G1 with OmniRetarget's interaction-mesh IK
(Laplacian deformation, foot sticking, ground and joint-limit constraints). The manipulated object is ignored.

```bash
eden retarget omniretarget \
    --src /data/omomo_holosoma \
    --task-name sub3_largebox_003 \
    --out results/omni
```

- `--src` is the directory of OMOMO Holosoma `.pt` sequences, the files
  [`OMOMOHolosomaDataset`](motion-datasets.md#shipped-loaders) downloads.
- `--task-name` picks the sequence by file stem; a trailing `.pt` is accepted.
- The human is scaled by the G1's height over the subject's (from the dataset's `human_height`).
- The output `<out>/<task-name>.npy` has shape `(T, 7 + 29)`: `[base_pos(3), base_quat_wxyz(4), joints(29)]`.

Retargeting the object together with the body is not in the CLI; see
`examples/recipes/retargeting/omniretarget/retarget_object_interaction.py`.

## `otretarget`: humans, hands and objects onto a humanoid

OTRetarget ([arXiv 2609.36602](https://arxiv.org/abs/2609.36602)) reads the demonstration's interactions off
surfaces rather than skeletons. Dense probes on the human, the robot links and the objects measure a signed distance,
a closest point and a direction to every *channel* (the floor and each object). An entropic optimal-transport plan,
solved once per (human part, robot link group) in a T-pose, carries each robot probe's targets from the human probes
it corresponds to. A per-frame constrained IK (a trust-region SQP solved with ProxQP) then solves the robot pose and
every object pose together, at native scale: nothing is rescaled.

```bash
# OMOMO: hands, body and object onto a G1 with Wuji hands
eden retarget otretarget --source omomo \
    --src /data/eden_omomo/sequences_canonical/sub3_largebox_003 \
    --objects-dir /data/eden_omomo/objects \
    --body-model-path /data/body_models/smplx \
    --rig g1_wuji --out results/otr

# BONES-SEED: a folder of SOMA-rig BVH clips, body only, onto a LimX Oli
eden retarget otretarget --source seed --src /data/seed_bvh \
    --body-model-path /data/soma/SOMA_neutral.npz --rig oli --out results/otr
```

Inputs:

| `--source` | `--src` | `--body-model-path` | also needs |
|---|---|---|---|
| `omomo` | one canonical OMOMO sequence directory (`<clip>/human.npz` + `object.npz`) or the folder holding them | the directory with `SMPLX_NEUTRAL.npz`, `SMPLX_MALE.npz`, `SMPLX_FEMALE.npz` | `--objects-dir`: the release's `objects/` (`<name>/<name>.obj`, metres) |
| `seed` | a SOMA-rig `.bvh` or a directory of them | `SOMA_neutral.npz` from the SOMA release | |

<!-- TODO(material): say where users obtain the canonical SMPL-X OMOMO release (sequences_canonical/, objects/) that --source omomo reads; the code names it eden_omomo but no loader downloads it. -->

The SMPL-X model files are licence-gated: download them from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/).

`--rig` (default `g1_wuji`) selects the embodiment and its preset (`eden.extensions.retargeting.otretarget.PRESETS`):
`g1_wuji` and `oli_wuji` have dexterous Wuji hands, `g1` and `oli` have moulded hands and retarget the body only. A
preset holds the T-pose, the human-part ↔ robot-link groups and the style links.

Further flags:

| flag | effect |
|---|---|
| `--shard K/N` | retarget every `N`-th clip of the sorted list starting at the `K`-th, to split a library across jobs (default `0/1`) |
| `--clip-list FILE` | retarget only the clip names listed in `FILE`, one per line (applied before `--shard`); an unknown name raises |
| `--supports` | `omomo` only: add the untracked tables the object rests on as fixed plates, and write `<rig>_<clip>.supports.json` |
| `--keep-going` | on a clip that raises, write `<rig>_<clip>.error.txt`, continue, and exit non-zero at the end |

Each clip writes `<out>/<rig>_<clip>.npz` (`RetargetResult.save`), first under a temporary name so a killed job never
leaves a truncated file that `--skip-existing` would take as done. Its arrays:

- `qpos`: `(T, n_q)` rig configuration, root `[pos, quat_wxyz, joints]` then each welded hand's joints;
- `entity_qpos/<entity>`: the same split per scene entity, ready for `entity.set_qpos`;
- `object_poses/<name>`: `(T, 7)` solved `[pos, quat_wxyz]` per object;
- `fps`, `info/*` (per-frame solver diagnostics: `iterations`, `cost`, `qp_relaxed`, `penetration_mm`, ...) and
  `stats/*` (timings and problem size).

The loaders move the human vertically so its feet stand on `z = 0` (some OMOMO body fits float several centimetres
above the floor the object rests on, and OTRetarget would copy that gap onto the robot). Objects are never moved.

### From Python

The recipe README (`examples/recipes/retargeting/otretarget/README.md`) shows the API:

```python
from eden.extensions.retargeting.otretarget import PRESETS, OTRetargeter, for_body_model
from eden.extensions.retargeting.otretarget.sources import load_omomo_sequence

human, box = load_omomo_sequence(seq_dir, objects_dir, smplx_dir)
retargeter = OTRetargeter(env, OTRetargeter.configure(**PRESETS["g1_wuji"].retargeter_options()))
result = retargeter.retarget_motion(human, [box])     # robot + box solved jointly
env.entities["robot"].set_qpos(result.entity_qpos["robot"][t])
```

`env` is a built single-env scene holding the rig (the CLI builds it at `precision="64"`, the precision OTRetarget
was tuned in). For SOMA BVH input use `sources.load_soma_bvh` and `for_body_model(PRESETS[rig], "soma")`.

`OTRetargeter` is the paper's method alone; embodiment-specific stages are add-ons named in its `addons` option.
`floor_stance` keeps a legged robot's stance width on the floor and keeps planted feet from sliding; `hand_grasp`
closes dexterous fingers on held objects and corrects a hand that ends up on the wrong side of a thin part. The
presets give every rig `floor_stance`, and a rig with palms `hand_grasp`. A new embodiment needs a `RigPreset`; a new
body model needs only a `HumanSurfaceMotion` (posed vertices, faces, skinning weights, joint frames).

The recipe README lists every departure from the paper, the option behind it and the failure it fixes, plus the
interaction metrics (`eden.extensions.retargeting.otretarget.metrics.evaluate_retarget`) and a script that renders
the demonstration and the robot side by side.

## `soma`: SMPL-family motion → a humanoid

Batch-retargets AMASS-style SMPL, SMPL-H or SMPL-X clips to a floating-base robot through the
`eden-soma-retargeter` library, which fits each clip to the SOMA rig and solves IK. The library runs in a worker
subprocess without Genesis.

```bash
eden retarget soma \
    --src /data/amass/smplx \
    --body-model smplx \
    --body-model-path /data/body_models/smplx/SMPLX_NEUTRAL.npz \
    --robot unitree_g1 \
    --out results/soma
```

| flag | default | effect |
|---|---|---|
| `--body-model` | `smplx` | source model: `smpl`, `smplh` or `smplx` |
| `--body-model-path` | required | the model file (e.g. `SMPLX_NEUTRAL.npz`) or a directory of per-gender files |
| `--robot` | `unitree_g1` | `unitree_g1` or `limx_oli` |
| `--gender` | `neutral` | default gender; a clip's own `gender` field overrides it |
| `--target-fps` | `30` | rate every clip is resampled to |
| `--source-fps` | | override the clip's rate when its metadata is missing or wrong |
| `--snap-to-ground` | off | shift each clip by one constant height so the robot's lowest collision point over the clip touches `z = 0` |
| `--cpu` | off | run the fit on the CPU (default: GPU) |

Each input `.npz` must hold `poses`, `trans`, `betas` and a frame rate (`mocap_framerate` or `mocap_frame_rate`),
optionally `gender`. AMASS clips and `eden pose gvhmr` output both qualify. The SMPL-family model files are
licence-gated: download them from their project pages (SMPL, SMPL-H via MANO, SMPL-X).

Each input writes one `.npz` mirroring the source tree, with `qpos` of shape `(T, 7 + N)`
(`[x, y, z, qw, qx, qy, qz, joints...]`, Z-up, radians, joints in the robot entity's `dofs_name` order),
`dof_names` (so readers can select columns by name), `fps` and `source_path`. No shipped dataset loader reads these
files as they are; to train on them, write a small loader (see
[Writing a loader](motion-datasets.md#writing-a-loader)).

The fit targets the public 78-joint SOMA rig: `SomaRetargeter` passes `enable_procedural_transforms=False` because
the library's expanded twist-joint rig (its own default) also needs `SOMA_procedural_transforms.json` and
`SOMA_template_rig.usda`, which the public `nvidia/soma-x` assets do not ship. Both modes emit the same 78-joint
interface; the fitted rotations differ slightly. If you have those files, pass
`SomaRetargeter.configure(enable_procedural_transforms=True)`; there is no CLI flag for it.

Before building anything, the command checks the installed backend and refuses one it cannot fit with: an
`eden-soma-retargeter` older than 0.4.0 (no `enable_procedural_transforms`), or `py-soma-x` 0.1.0, which fits
near-zero rotations and reports them as a GPU problem.

In Python, `SomaRetargeter` (`eden.extensions.retargeting.soma_retargeter`) also takes `body_model="soma"` for
native SOMA arrays, `retarget_bvh(path)` for SOMA BVH files, and `retarget_motions(clips)` to solve many clips in one
batched IK. Call `close()` when done to stop the worker. `examples/recipes/retargeting/soma_retargeter/` covers
those and rendering to mp4.

## `dex`: MANO keypoints → a dexterous hand

Offline position retargeting of MANO-ordered hand keypoints onto a hand:

```bash
eden retarget dex --src /data/keypoints --preset xhand1_right_position --out results/dex
```

- Each `--src` `.npz` holds `keypoints` of shape `(T, 21, 3)` in MANO order and, optionally, a scalar `fps`
  (default 30).
- `--preset` must be a position preset; `xhand1_right_position` (the default) is the one that ships. Position
  presets match absolute keypoints, so the keypoints must already be in the robot's wrist frame.
- Each input writes a `.pkl`: `{"data": [qpos per frame], "meta_data": {"preset", "dof", "joint_names", "fps"}}`.

Video (MediaPipe) input and DexYCB-direct retargeting are covered in [Dex retargeting](dex-retargeting.md).

## `flashdex`: hand-object demos → bimanual robot hands

The kinematic half of [FlashDexRetarget](https://github.com/Holiday-Robot/FlashDexRetarget), without Isaac Sim: it
turns a released human hand-object dataset into the `motion.pt` that the `flashdexretarget` task trains a
multi-motion policy on. Two commands share one dataset directory:

```bash
# 1. a release → <dataset>/human_demo/<clip>.npz + <dataset>/objects/<id>/visual.obj
eden retarget flashdex import --source taco --raw /data/taco \
    --mano-dir /data/mano_v1_2/models --dataset /data/taco_fdr
# 2. support disks, reject rules, convex parts, MuJoCo physics IK, object URDFs and SDF grids
#    → <dataset>/xhand/{report.csv, retargeted/, motion.pt}
eden retarget flashdex kinematic --dataset /data/taco_fdr --robot xhand
```

Each robot's outputs go to `<dataset>/<robot>/`, so one import retargets to both robots (`--robot xhand`, then
`--robot sharpa`) and each keeps its own `motion.pt`; clips and objects are shared. `motion.pt` names its object
meshes relative to its own directory (`../objects/<id>`).

### Import

| `--source` | read by | `--raw` holds | notes |
|---|---|---|---|
| `taco` | `TacoDataset` | `Hand_Poses/`, `Object_Poses/`, `object_models_released/` | each hand takes the object it stays nearest to |
| `oakink2` | `OakInk2Dataset` | `anno_preview/`, `program/`, `object_repair/` | one clip per program stage; the desk is fitted over the whole recording |
| `hot3d` | `Hot3dDataset` | `dataset/<recording>/`, `_assets/assets/` | cut into segments where the hands hold objects |
| `dexycb` | `DexYCBDataset` | `<subject>/<sequence>/` (with the master camera's `labels_*.npz`), `calibration/`, `models/` | one hand per clip: needs `--sides right` or `--sides left` (`both` is refused) |

Each release is read by its [`eden.datasets` loader](motion-datasets.md#dataset-notes) with its MANO parameters
(`body_model_params`): the loader cuts the clips and picks the object each hand holds, and the import runs MANO,
levels the table and resamples to `fps` (default 60). Loader settings go under `source.dataset`. For example, to also
keep HOT3D segments where the two hands hold two objects (mode `C`):

```bash
eden retarget flashdex import --source hot3d --raw /data/hot3d --mano-dir /data/mano_v1_2/models \
    --dataset /data/hot3d_fdr --override "source: {name: hot3d, dataset: {modes: [B, C], min_frames: 45}}"
```

A one-hand segment (mode `A`) holds nothing in its idle hand, so it needs `--sides right` or `--sides left`.

The MANO models are licence-gated and never shipped: register at [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/),
download *Models & Code*, and pass its `models/` directory as `--mano-dir`.

Objects are exported from their geometry alone, which is all retargeting reads (a mesh with UVs gets trimesh's grey
placeholder texture). `--textures` also exports the release's materials and textures, for rendering `visual.obj`; it
costs every import a decode of each object's textures (a 4096² texture decodes to about 50 MB, one object at a time).

### Kinematic retargeting

The steps, in order (`eden/extensions/retargeting/flashdexretarget/pipeline.py`):

| step | does | writes (under the dataset) |
|---|---|---|
| preprocess | support disks, reject rules | `<robot>/report.csv` |
| convex | convex decomposition (CoACD or CuACD) | `objects/<id>/convex/*.obj` |
| retarget | MuJoCo physics IK | `<robot>/retargeted/<clip>.npz` |
| pack | kept clips into one file | `<robot>/motion.pt` |
| urdf | object URDFs for simulation | `objects/<id>/object.urdf` |
| sdf | object SDF grids | `objects/<id>/.sdf_cache/` |

The IK runs in CPU MuJoCo on the robot MJCFs under `hands/flashdexretarget/<robot>/` of the asset store, so
`motion.pt`'s `joint_pos` columns follow that MJCF's joint order; `motion.pt` also carries `robot`, `joint_names` and
`fps`. `--workers` sets the process count (default: half the CPU cores).

Every setting is an option in `eden.options.extensions.flashdexretarget` (`FDRImportOptions`,
`FDRKinematicRetargetingOptions` and the groups under it: `steps`, `desk`, `filters`, `convex`, `retarget`, `pack`,
`sdf`) with FlashDexRetarget's defaults. Set them from a `--config` file and repeated `--override` YAML mappings, as
with `eden train`:

```bash
# Review report.csv before running the IK
eden retarget flashdex kinematic --dataset /data/taco_fdr --override "steps: {retarget: false, pack: false}"
# GPU convex decomposition, fewer IK attempts, keep every clip
eden retarget flashdex kinematic --dataset /data/taco_fdr \
    --override "convex: {name: cuacd}" --override "retarget: {attempts: 3}" --override "filters: {enable: false}"
```

Each step is a cache, redone when anything it was made from changes:

- Convex parts are keyed on the object's `visual.obj` and the `convex` settings; an SDF grid on the mesh, `grid_n`
  and `extent`. A re-import whose release has another geometry for an object replaces its `visual.obj`, and warns.
- A retargeted clip is keyed on the robot model files, the imported clip, its support disks, its objects' convex
  parts, and the `retarget` settings other than the `quality` flags, which are rescored every run. `pack` refuses a
  clip made from other inputs. A clip whose IK fails is left out of `motion.pt`.
- `force: true` (on `convex` or `retarget`) redoes the step anyway.

Every file is written through a temporary file, so an interrupted run never leaves a truncated one. The IK model
overrides every contact's parameters (`mjENBL_OVERRIDE`, as FlashDexRetarget does), so contacts take
`retarget.contact`'s `o_solref`, `o_solimp` and `o_friction`.

The convex parts and the IK match FlashDexRetarget's own pipeline on the same inputs and settings, with two
deliberate differences: the kept IK run is smoothed by a moving average centred on each frame (one ending on it held
the hand a frame behind the object), and fingertip contact is measured to the object's surface rather than to its
nearest mesh vertex. Its Isaac-only USD conversion is replaced by the `urdf` step (convex parts collide, density
800 kg/m³ with the mass clamped to [0.05, 0.5] kg, as FlashDexRetarget authors it).

### Training on the result

The RL stage (one policy over every clip, whose completed rollouts are the physically valid trajectories) is the
`flashdexretarget` task:

```bash
eden train --task flashdexretarget --motion /data/taco_fdr/xhand/motion.pt --robot xhand
```

See [Manipulation tasks](../tasks/manipulation.md) and `eden/tasks/flashdexretarget/README.md`.

## See also

- [Dex retargeting](dex-retargeting.md): the `DexRetargeter` Python API, optimizers, and adding a hand.
- [Pose estimation](pose-estimation.md): video → SMPL-X for `soma`.
- [Motion datasets](motion-datasets.md): loaders for the human and robot motion these commands read and write.
- `examples/recipes/retargeting/`: worked scripts, including object-interaction and rendering variants the CLI omits.
- API: [retargeting](../api/extensions/retargeting.md).

## Experimental batched surface solver

Use `eden retarget surface` for a single offline clip or a directory. Both modes write the same entity and
object keys as `RetargetResult.save`. Use 30 Hz start and stop indices, including for the raw
120 Hz GRAB release. The stop index is exclusive. A long capture in which the table moves
must be split into segments with stationary support.

Use `--num-frames N` in place of `--stop` to process up to N frames from `--start`.
With `--skip-existing`, the CLI skips any existing output file without checking its contents.
With `--supports`, resume also requires the corresponding support sidecar.
Choose a new path when changing the rig or solver settings.

Surface and OTRetarget share the motion readers in `eden.extensions.retargeting.common.sources`,
the rig presets, and the `InteractionObject` and `RetargetResult` types in
`eden.extensions.retargeting.common`. Existing OT imports remain available.
The Surface path does not require the OT solver or ProxQP.

```bash
eden retarget surface --source omomo --src "$OMOMO/sequences_canonical/sub3_largebox_003" \
    --objects "$OMOMO/objects" --body-model-path "$SMPLX" --rig g1_wuji --out box.npz
eden retarget surface --source grab --src "$GRAB/grab/s1/mug_lift.npz" --start 12 --stop 162 \
    --objects "$GRAB" --body-model-path "$SMPLX" --rig oli_wuji --out mug.npz
```

### Bulk processing and standalone rigs

```bash
eden retarget surface --source omomo --src "$OMOMO/sequences_canonical" \
    --objects-dir "$OMOMO/objects" --body-model-path "$SMPLX" --rig g1_wuji \
    --clip-list clips.txt --shard 0/2 --supports --skip-existing --keep-going --out results/g1
eden retarget surface --source grab --src "$GRAB/grab" --objects "$GRAB" \
    --body-model-path "$SMPLX" --rig wuji_right --out results/right
eden retarget surface --source seed --src "$SEED" --body-model-path "$SOMA/SOMA_neutral.npz" \
    --rig oli --out results/oli
```

A directory destination writes `<rig>_<clip>.npz`. For GRAB, relative subject directories
are preserved so two subjects can perform the same action. Keep outputs outside the GRAB
input tree. A clip list contains one name per line without its extension, for example
`s7/waterbottle_shake_1` for a GRAB root or `sub11_monitor_000` for OMOMO. SEED uses
the BVH basename and rejects duplicates. The driver sorts inputs, filters the list, takes
every Nth clip starting at K for `--shard K/N`, then applies `--skip-existing`.
With `--keep-going`, a failed batch is retried one clip at a time. A failed clip gets
a sibling `.error.txt` traceback and the command exits nonzero after the remaining clips.

The driver reuses one scene and calibration cache. `--batch-size` limits loaded clips
(default 6). Directory output uses `--batch-mode mixed` for v4 on CUDA and `stable`
otherwise. A single file destination retains the direct fit unless a batch mode is
requested. Specify the same mode when comparing bulk and individual jobs.
OMOMO `--supports` adds inferred fixed collision plates and a `.supports.json` sidecar.
Use it without object scaling. These plates constrain the robot and are separate
from GRAB's tracked tabletop and its object height correction.
Use `--preserve-pickup` to keep a prescribed prop at its demonstrated initial resting
position. The optimized scaling benchmark also enables `--optimize-scale --fit-tool-height`.

Use `--human-only` to omit props for a body fit. OMOMO then needs only the human files
and body model. GRAB still needs its release root for the subject template. SEED and
`--rig wuji_left` or `--rig wuji_right` always omit objects. The standalone rigs use
SMPL-X, remove wrist translation and rotation, and align the neutral knuckles to the
unmounted robot hand. Each frame contains 20 finger coordinates. Hand-only exports do
not include a world wrist path. For hand-object fitting, use the registered Python API.

### Checking a trajectory in Genesis

Use a dedicated single-environment scene with the matching robot and joint order.
`replay_tracking` resets the scene and commands joint positions through the simulated
actuators. The default guides a floating root at each physics step. Disable guidance to
test open-loop drift. Neither setting supplies a balance controller.

```python
from eden.extensions.retargeting.surface.evaluation import replay_tracking

guided = replay_tracking(env, kin, result.qpos, result.fps)
free = replay_tracking(env, kin, result.qpos, result.fps, prescribe_root=False)
```

To test a grasp, build the scene with the support and an unactuated rigid prop, and
pass `prop=env.entities["prop"]`, `centers=xyz` and optionally `initial_quat=wxyz`.
Match the world-space center path to the simulated entity origin. Only the initial prop
pose is imposed. The result reports joint errors in degrees, root and center errors in
metres, lift and the fraction of steps in contact with each entity. Contact alone does
not establish a stable grasp.

#### Optional pickup planning after a Surface batch

`SurfacePipeline.retarget_many` runs independently of physics. To check
upright GRAB bottle pickups, construct one `BottlePickupPlanner` per
robot calibration and reuse it across batches. The planner reads one
pre-grasp pose and the initial bottle pose per selected clip. It leaves
the input results intact. It returns a list in the same order, with
`None` for clips without the named object.

```python
from eden.extensions.retargeting.surface.pickup import BottlePickupPlanner

planner = BottlePickupPlanner(pipeline.kin)
results = pipeline.retarget_many(jobs, batch_mode="mixed", batch_size=6)
# Frame 4 is a pre-grasp pose for this window of waterbottle_drink_1.
# Group other windows by their own pre-grasp frame.
pickups = planner.from_surface(results, seed_frame=4, duration=12)
```

Use `object_name` to select a different name for the same bottle.
The default `origin_offset=(0, 0, -0.008)` is in world metres for the
upright centered mesh. Supply the actual offset when the simulated body
origin differs. For already extracted poses, `planner.plan_many(seeds,
centers)` accepts arrays of shape `[B, Q]` and `[B, 3]`.

Planning batches the moving part of the trajectory on the CPU. It
evaluates the entire rig once per batch, then updates only the seven
right arm joints, reusing solutions for identical targets across time.
Measure this stage in milliseconds per selected pickup. Repeating a
stationary hold adds output frames without more IK solves. A plan alone
cannot establish whether the grip will hold. Use a separate simulation
on selected examples for that check.

#### Testing an upright bottle pickup under gravity

Use `plan_bottle_pickup` for an isolated right-handed grasp on G1 + Wuji or
Oli + Wuji. It uses a retargeted standing pose as an IK seed. Start with the
robot facing world −Y, within reach of an upright bottle on a fixed support.
The plan starts with an open hand positioned around the bottle, replaces the
right arm and hand targets, and holds the other body targets fixed. It does
not plan an approach from the side or a subsequent drinking motion.
For a plan returned by `from_surface`, use `pickup.initial_quat` as
`wxyz` and `pickup.centers[0]` as `center` below. Skip the call to
`plan_bottle_pickup` when you already have the plan.

The calibration targets the GRAB bottle (about 60 mm across, 136 mm tall,
64 g). Use the resting **simulation body origin** for `center`. On a mesh
with an off-center mass, the geometric center can be several millimetres away.
The tested scene uses 200 Hz controls, five 1 ms substeps, elliptic friction
and a 2 ms constraint time constant. Coarser contact settings can lose the
grasp even at the same control rate.

```python
from eden.extensions.retargeting.surface.pickup import plan_bottle_pickup
from eden.extensions.retargeting.surface.evaluation import replay_tracking
from eden.options import EnvOptions

# Use these options when building the dedicated single-robot scene.
options = EnvOptions(
    num_envs=1, sim_dt=0.005, sim_substeps=5,
    friction_cone="elliptic", constraint_timeconst=0.002,
)
# Supply the built scene, its RigKinematics, a standing configuration,
# and the initial position and wxyz orientation of the free bottle.
pickup = plan_bottle_pickup(kin, seed, center, duration=12)
bottle = env.entities["bottle"]
height = []

def record(step, qpos):
    height.append(float(bottle.get_pos()[0, 2]) - center[2])

stats = replay_tracking(
    env, kin, pickup.qpos, pickup.fps, prop=bottle,
    centers=pickup.centers, initial_quat=wxyz, feedback=pickup.feedback,
    observe=record,
)
print("Minimum lift over the final second (m)", min(height[-round(1 / stats["dt"]):]))
```

The controller uses the Wuji contact Jacobian to preload the wrap, curls the
little finger beneath the base after lift-off and reduces the squeeze. At
1.1 s it reads the bottle position in the measured wrist frame once. A
center more than 61 mm along wrist +Y selects a 16° tilt toward the palm.
Otherwise the wrist tilts 12°. Both trajectories share the same pickup.
Only joint commands change. After initialization no pose, velocity or force
is imposed on the bottle. The floating robot base remains guided.

`pickup.centers` scores the desired lift and `pickup.qpos` scores tracking
against the nominal path. Check the measured height and hand and support
contacts throughout the hold. The integration test in
`tests/extensions/retargeting/surface/test_pickup.py` uses a free cylinder
with a similar radius and mass and requires no GRAB assets.

### Python batches

For sustained throughput, build a dedicated one-environment scene and reuse the calibration
and object grids. The number of robot environments is independent of the number of clips.
Use a bucket of `HumanSurfaceMotion` instances with the same rest template, topology, rig,
frame rate and object meshes. Register everything in one metric z-up frame. Pad the object
trajectories to the longest clip by repeating the last valid 7-vector (xyz, wxyz).

```python
from eden.extensions.retargeting.common import PRESETS
from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.extensions.retargeting.surface import ObjectField, SurfaceMap

preset = PRESETS["g1_wuji"]
kin = RigKinematics(env, list(preset.entities))  # resets the calibration scene to neutral
mapping = SurfaceMap(kin, preset, clips[0], samples=24, device="cuda")
field = ObjectField.bake(closed_mesh, mapping.rig, resolution=80, margin=0.038)
tracks = {"prop": (mapping.rig.tensor(poses), field, False)}
result = mapping.retarget(clips, tracks, acceleration=64.0, clearance=0.002, contact_stability=20.0)
if result.failed.any():
    raise ArithmeticError("Check result.failed for numerical failures")
for i, clip in enumerate(clips):
    q = result.qpos[i, :clip.num_frames]
    per_entity = {name: q[:, cols] for name, cols in mapping.rig.entity_slices.items()}
    prop = result.object_poses["prop"][i, :clip.num_frames]
```

Each track tuple holds poses, a signed distance grid and a fixed flag. Fixed tracks such as tables
provide collision geometry. The high-level solver fits persistent contacts to movable props and
can adapt the lift to the rig's size. Pass `adapt_lift=False` to retain the original pose prior.
Use `mapping.solver.retarget_motion` with explicit `ObjectTrack` and `Anchors` for prescribed
grasps or labelled contact intervals. The grid must enclose a solid. The CLI closes open scans
with a 4 mm shell. Check thin geometry and increase the grid resolution when needed.

To transfer close body–object interactions, pass `interactions="graph"` to
`mapping.retarget` or add `--interactions graph` to `eden retarget surface`.
For whole-body motion with a movable prop and two Wuji hands, both
`mapping.retarget` and the CLI default to `v4` with object, hand, then body
priority. Other direct calls still default to `v2`. The graph uses aligned SMPL-X rest meshes and G1 or Oli
link conventions (+x forward, +z up). It tracks the lower face, forehead, ears
and chest relative to each movable object. The jaw area on a faceplate is a
virtual target. A separate set of visual surface samples checks clearance.
These are soft constraints and cannot guarantee collision-free motion.

Two successive samples within 44 mm activate a region until separation exceeds
90 mm. A 450 ms window allows a gradual approach and release. Active sequences
use stronger acceleration smoothing and a more flexible translation prior.
This can change the absolute object path. Inspect hand slip and object drift
as well as proximity. Fixed objects, standalone hands and clips with no detected
interaction keep the original fitting objective. No action or prop names are needed.

### Constrained refinement (v4)

Use `interactions="v4"` in Python or `--interactions v4` on the CLI to run the
semantic graph with contact normalization and a final joint correction.
Use `"graph"` for the v3 baseline. Both use the same calibration. With
no movable prop the grip budget and final contact repair are inactive.

Each Wuji digit has a separate weight budget, shared across links and samples.
A distal link gets 1.2 times the other links’ weight during grip polishing.
V4 caps the total per digit at four during initial grasp fitting and 3.25 during
polishing, then applies a grip multiplier of 1.45 (1.5 with `steady_grip=True`).
The longer grip filter runs automatically. Set `contact_stability=0` for slides.
V4 considers up to 64 self-collision pairs in the coupled stage.

The final pass holds the root and objects fixed. The following two paragraphs
describe the full-rate schedule, available with `keyframe_stride=1`. It checks moving props using
the existing guard points plus 320 more visual samples per link. For clips with
a sampled depth over 2 mm it tries up to four damped joint corrections. Each
clip chooses its own full or reduced step. A correction must reduce summed squared
excess depth, preserve the maximum or improve it, and add at most 0.25 mm of
excess to any frame.

If the peak still exceeds 4 mm, a second pass tries six local joint updates.
It filters the combined correction in time when temporal filtering is enabled.
The solver fades the update around frames that would regress.
After filtering, the clip must reduce summed squared excess, keep or improve
the peak and introduce no new frames above 5 mm. Individual frames can worsen
within those bounds. The 2 mm review threshold is separate from the soft
`clearance` margin. The last pass does not certify static support, self-collision
or dynamics. Recheck these after any accepted correction.

`result.checked_depth_m` contains sampled moving-object penetration per frame
in metres and `result.repaired` marks clips with any accepted correction.
Both are `None` without the final pass. A successful numerical solve can still
have residual penetration. The CLI writes `info/checked_depth_m` and
`stats/repaired` for single clips.

### V4 phase 2 and offline throughput

The full-rate repair records links with an active source anchor and sampled distance
at or below 3 mm before the first correction. It penalizes tangential motion
at the current closest point. A trial that leaves any protected link more
than 5 mm from the same prop is rejected. This preserves a link-level contact.
It does not guarantee a particular finger pad stays fixed on the surface.

`ObjectField.bake` uses nearest-triangle distance for magnitude and a winding
number test for sign. Near the classification boundary it repeats the sign
test with the full mesh. Rebuild any custom grids baked by earlier versions.
The CLI caches grids under the Eden cache directory in `surface/fields`.
It keys them by geometry, grid settings, precision and algorithm revision.
Use `--no-field-cache` to avoid writing or reading these files. The CLI and
`ObjectField.from_mesh` use a 4 mm shell for open scans by default.
Signed distance and fused CUDA kernels are shared across interaction modes.

Use a dedicated calibration scene per rig and reuse a pipeline for each
bounded group of loaded captures. This example accepts two GRAB reader
outputs and one OMOMO reader output. The OMOMO reader returns one prop.
Wrap it in a list. For human-only captures pass an empty list.

```python
from eden.extensions.retargeting import SurfacePipeline
from eden.utils.misc import get_cache_dir

pipeline = SurfacePipeline(kin, preset, device="cuda", cache_dir=get_cache_dir("surface", "fields"))
jobs = [(grab_a, objects_a), (grab_b, objects_b), (omomo, [prop])]
results = pipeline.retarget_many(jobs, batch_mode="packed", batch_size=4)
for i, ((motion, _), result) in enumerate(zip(jobs, results, strict=True)):
    assert result.qpos.shape[:2] == (1, motion.num_frames)
    if result.failed.any():
        raise ArithmeticError("Inspect the failed frame mask before exporting")
    result.to_result(kin, motion.fps).save(f"clip_{i}.npz")
```

For padded `SurfaceMap` batches, use `result.to_result(kin, fps, row=i)` to export
one clip. The conversion removes padding, splits robot configurations by entity
and includes the solver diagnostics for valid frames. Use the same rig that
produced the fit.

The pipeline defaults to v4. Stable and packed modes group by template, frame rate, ordered
object names, geometry and fixed flags. It sorts each group by length and
returns unpadded results in input order. The in-memory caches keep up to
four calibrated templates and sixteen fields by default. `clear()` releases
those references. Without a cache directory only memory caching is used.

- `batch_mode="stable"` is the v4 default. The solver parallelizes all frames
  of each clip at its native length. It processes clips individually to
  avoid differences when neighbors or padding change.
- `batch_mode="packed"` also parallelizes compatible clips. Use it to maximize
  throughput when memory permits. Near-tied samples may change the solution
  as batch shape changes. Keep the same group composition for comparisons.
  V2 and graph mode retain their original packed default on `SurfaceMap`.
- `batch_mode="mixed"` on `SurfacePipeline` lets v4 batch clips with
  different human shapes, meshes and prop names. Keep the same joint order,
  frame rate and ordered fixed/moving roles. Tables use a lower field
  resolution, so table slots are grouped separately. See Phases 5 and 6 below.
- V4 uses CUDA graph replay for repeated float32 solver updates on CUDA.
  The full-rate path captures steps inside the solve. Phase 3 also reuses
  captured steps across compatible calls.
  This includes the nine wrist updates used to recover an opposing grasp.
  Use `cuda_graphs=False` or `--no-cuda-graphs` for eager execution.
  Graph replay and the semantic interaction graph are independent options.

For performance measurements, synchronize CUDA before and after timing.
Report loading, calibration and field baking separately from warm solves.
The length grouping follows [Frax's offline retargeter](https://github.com/StanfordASL/frax/blob/main/frax/ik/retargeter.py).
Eden keeps its own surface objective, contact optimization and PyTorch kernels.

### V4 phase 3

For smoothed v4 motion the default knot spacing is `max(1, round(fps / 7.5))`,
or four frames at 30 Hz. Use `keyframe_stride=1` in Python or
`--keyframe-stride 1` with `eden retarget surface --interactions v4` to
return to phase 2. This is useful for brief contacts, fast releases and
very short sequences. Setting acceleration to zero defaults to full rate.
V2 and graph mode keep their existing schedules.

1. Detect source contacts, semantic relations, finger bends and stance on
   the original timeline. Reduce each link’s active hand samples to their
   weighted pair of robot and object centroids. This retains translation
   and approximates orientation within a link.
2. Include the first and last valid frame and distribute knots across each
   clip. Solve 14 initialization steps and 20 contact steps on the knots.
   Override these with `iterations` and `refinement`. The temporal penalty uses
   the reduced rate. Lift the fitted channels with a natural cubic spline.
   Align quaternion signs, normalize rotations and project joint limits.
3. Keep every input pose of each fixed obstacle. Recheck the coupled motion
   for twelve steps at the original frame rate, including self-collision when
   enabled. The polishing stage multiplies the object margin and grip penalty by 1.5. Both remain soft targets.
4. Gather frames with sampled penetration above 2 mm. Solve three joint
   corrections, freezing saturated joints on the second solve in each step.
   The correction penalizes tangential slip and separation beyond 3 mm
   for protected links. It allows up to 12 mm separation during the final
   check. Retain the best of the three trials by sampled depth per frame.
   Smooth that displacement with a shorter filter, fade it near regressions and
   check against the nonlinear fields again. Acceptance requires lower
   summed squared excess over 2 mm, no increase in peak depth and no new
   sampled frames above 5 mm. A failed knot flags its whole valid clip.

CUDA float32 uses fused guard and Jacobian projection kernels. Builds with
PyTorch's NVRTC kernel launcher also use shared memory for forward kinematics
on rigs under 256 links and for damped positive definite systems up to 96
variables. Other sizes use the tensor implementation. The replay cache
retains up to 12 stage programs per host thread and device on GPUs below
32 GiB, 32 programs from 32 to under 40 GiB, and 48 programs from 40 GiB up.
This lets short clips and full-length clips reuse their own graphs across
successive batches. Before capturing a new shape, it releases unused allocator blocks if reservations
exceed 60% of device memory. If pressure persists, it keeps only the three
most recent stages before adding the new one. Memory usage can exceed that threshold.
Reduce batch size for large clips. The cache copies
calibration, mesh fields and per-clip values into program-owned tensors,
then copies out the mutable results. New sizes may trigger capture. Use
stable mode for clip-by-clip comparisons and packed mode for throughput.
Keep the batch composition fixed when comparing packed results.

### V4 phase 4

Use the same rig and preset for a batch. The following call fits up to six
different object and subject trajectories simultaneously, then retries
residual penetration above 4 mm.

```python
results = pipeline.retarget_many(
    jobs, interactions="v4", batch_mode="mixed", batch_size=6, repair_passes=2
)
```

Each clip uses its own calibrated human surface, semantic vertex indices
and leg-length ratio. The solver shares robot geometry and kinematics.
Each object slot has independent voxel bounds and samples per clip,
including when the repair selects a sparse subset of frames. Thumb and
opposing finger witnesses are stored per clip. Outputs keep the original
object names, durations and list order. Phase 5 changes how mixed
batches are scheduled to keep the fitted motion independent of padding.

`repair_passes=2` also works in stable mode or on a single clip with
`eden retarget surface --interactions v4 --repair-passes 2`. It requires
the knot schedule for clips longer than two frames. Ordered grasps use two
passes by default with knots. Other fits default to one pass. The second
pass re-evaluates the active links after temporal filtering, keeping the
root, props and original grip protection fixed.
It also damps the fitted joints using the same temporal filter when
enabled. It uses the Phase 3 depth tests plus two limits per clip. The peak
joint step can increase by at most 0.003 rad. The sum of squared third
differences must stay level or fall within numerical tolerance. These checks
cover the valid prefix only and measure sampled geometry. Inspect
independent mesh distances for thin or heavily intersecting objects.

### V4 phase 5

Use the mixed call above for offline throughput. Nonlinear contact fitting
can amplify small changes in floating-point reduction order. Mixed mode
keeps the arithmetic shapes tied to clip length, including when the
final batch has just one item.

- The scheduler rounds the time dimension up to the next 5 frames for
  lengths 11 through 30, 15 for lengths 31 through 60 and 30 thereafter.
  Shorter clips keep their exact length. Padding repeats the last frame.
  Temporal losses, knots, repairs and the returned result use the valid prefix.
- The solver processes up to six real clips per tile. For longer clips the
  tile holds `max(1, min(6, 1024 // padded_frames))` clips. The requested
  `batch_size` limits the number of real jobs. Unused lanes repeat a job and
  their outputs are discarded. Use six or more to fill the GPU. Smaller
  requests still allocate the whole tile. Use stable mode to reduce memory.
  The mixed path uses per-row fields and compact opposition rows even for
  a singleton. CUDA joint repair processes independent active frames in
  blocks of 128 and discards padding before temporal blending.
- Changing the input list size, order or companions should preserve each
  clip's motion on the same rig, backend and precision. Compare like modes.
  A packed solve with variable shapes can still select different contacts.
  Bitwise reproducibility across GPU models or software versions is not guaranteed.

Two geometric cues guide v4 knot fitting. During lower-face interaction,
penetrating head guards push the object toward the front of the face.
For a broad object, seed the hand witnesses 8 mm outward along the object
normals and extend the contact plane test to palms spanning an edge.
The solver increases acceleration regularization by 50% on these clips
and uses the actual distance field during dense polish. A broad field has
two local spans above 30 cm and a middle span more than 1.6 times the
smallest. These spans include the field margin. Check the result on
rotated scans, concave objects and thin surfaces. The estimate can miss
panels or include other shapes.

On CUDA float32 the knot solver gathers the two capsule Jacobians directly
into the normal projection and reuses the head Jacobian across face guards.
Phase 5 blended 32% of the smoothing residual into the second repair
proposal. Phase 6 changes that fraction and keeps the acceptance checks.
`checked_depth_m` measures sampled link points, so verify the
visual meshes before using a trajectory for playback or simulation.

### V4 phase 6

The same mixed call uses these refinements automatically. They operate
on geometry and source contact strength without action labels.

- During dense polish, the lower-face graph compares the demonstrated
  material points with the robot patch along the head's forward axis.
  Extra weight starts at 6 mm of excess forward separation and saturates
  at 27 mm. It fades with contact confidence. Lateral error alone cannot
  trigger the extra pull. The head guards still constrain penetration.
- For a free object with positive `contact_stability`, each link with a
  demonstrated grasp can close a small gap along the nearest surface
  normal. The correction is capped at 7 mm per linearization and tapers
  to zero 22 mm beyond the clearance margin. A violation over 6 mm past
  the margin adds up to 16 mm of outward correction.
- During the final iterations, demonstrated contacts hold their fitted
  object-frame locations more firmly. The extra hold fades as the worst
  carrier penetration on that prop rises from 2 to 5 mm. Turning off
  `contact_stability` disables this hold and the new grasp normal terms.
- Stabilized motions use a stronger acceleration penalty in dense polish.
  The optional second repair blends in 55% of the temporal smoothing
  residual before testing the trial trajectory. The existing step and
  jerk checks compare the trial to the first pass on that same clip.

Mixed lists of at least twelve jobs use up to four host threads to compute
template and mesh keys. The scheduler collects the keys in submission order
before sorting each group by length. On CUDA float32, the solver reduces
floor and support-plane distances directly from the link-local samples.
Links fully outside a distance grid skip interpolation.

For evaluation, distinguish a positive gap from intersection by reporting
signed distances on the visual meshes alongside contact recall. The lower
face is a virtual patch and can be offset from the physical faceplate.

### V4 phase 7

Use the Phase 4 call above with `repair_passes=2` for the temporally
constrained repair. The default remains one pass. The two-pass knot
solver uses geometry and source contacts, without motion or object labels.

- On a broad object, the coarse fit seeds wrist and proximal abduction
  links 24 mm out along the surface normal. The remaining hand witnesses
  retain the 8 mm offset. This gives the palm space to approach the edge
  while leaving the fingertips close. Dense fitting uses actual distances.
- With grip stabilization enabled, the dense pose filter applies extra
  acceleration damping to thin props. It estimates each object-local span
  by subtracting the minimum distances on opposite grid boundaries from
  the grid extent. The gain rises linearly from zero at 30 mm to one at
  24 mm along the shortest axis. The largest of this gain and the existing
  contact gain applies. An oblique or tapered tool can still have a wide
  bounding box. This estimate depends on the object frame and resolution.
- The second pass may retry once on clips that accepted a correction and
  still have sampled penetration over 4 mm. Only affected frames are
  linearized again. The retry must reduce squared excess depth, preserve
  or improve peak depth, and create no new frames over 5 or 10 mm. It
  cannot increase peak step or squared jerk beyond numerical tolerance.
  The joint-limit solve reuses the same normal equations on free joints.
- With temporal filtering enabled, a final update reduces squared joint
  second differences on repaired clips. The solver checks each candidate
  against the moving field and restores unsafe frames. It preserves the
  peak, the protected grasp and both depth thresholds, allowing up to
  0.25 mm above the greater of the previous depth and the 2 mm tolerance.
  The assembled trajectory must still pass the peak step and jerk checks
  with no additional step allowance. Padded frames never enter the stencil.

Root and object poses stay fixed during sparse repair. These checks
apply relative to the preceding candidate within one solve. Changing the
initial fit can still increase depth, slip or joint jerk on individual
clips compared with an earlier solver version. Evaluate the visual mesh
separately and inspect contact transitions before replay.

#### Repeated strokes with a held tool

The two-pass knot solver keeps the native-rate object track through
polish. After collision repair it can restore repeated strokes that the
coarse fit and acceleration penalty attenuated. This pass requires a
floating rig with Wuji wrist links, a single moving narrow tool, at
least one second of valid data, a dominant grasp, and no active face
interaction. In the object-local distance field, the shaft at the
midpoint must be less than half the transverse width of the head. The solver
measures activity with a moving average of path length in excess of
displacement. To distinguish strokes from pickup and return, the
solver also requires three distinct reversals in one second, each
with over 2 cm of travel in both adjacent 0.2-second intervals. The
correction fades in and out inside the grasp.

The arm tracks the difference between the demonstrated and fitted
oscillations. The solver uses the wrist transform achieved after joint
limits to carry the object. Finger articulation, the opposite arm, the
base and the slow reach from the original fit are preserved, subject to
a small offset of the swinging arm when a stroke would intersect the
other hand. Added joint speed is capped at 4.2 rad/s. The solver samples
the moving field again and rejects the entire correction if a frame
still exceeds the greater of the original sampled depth and 2 mm by
more than 0.1 mm. This is a kinematic check. It does not model impact
forces or certify clearance against the environment.

For tool use, compare head travel and the direction of velocity through
the strikes, excluding pickup and return. Restoring a deliberate
reversal can increase whole-body jerk. Check finger jerk, contact slip
and peak joint steps separately.

### V4 phase 8

Use the same two-pass call shown above. The knot solver makes three
changes to the fit.

- For a demonstrated lower-face interaction, it increases the grip
  weight in the object's frame and damps the coupled trajectory. If
  the prop falls short of the face, the lower-face row gains weight too.
  Each material lock still stops at a release. The multiplier depends on
  graph strength, with no object or motion names in the decision.
- For body motion without props, pelvis-relative hip, knee, ankle,
  shoulder, elbow and wrist targets supplement the surface fit. The
  scale uses the source rest height and the calibrated robot's vertical
  extent. The acceleration penalty on the fit increases by a factor of
  2.5. The feet keep their world-space stance targets.
- For manipulation, a separate damped position solve can improve a
  free wrist. A hand with any demonstrated grasp in the clip stays out
  of this correction. Only joints exclusive to the free arm can move.
  The full proposal must reduce wrist error, pass the step and jerk
  checks, preserve capsule clearance within 0.25 mm of existing
  overlap and clear the floor. Moving patches must stay at least 5 mm
  from the sampled objects before and after the correction.

#### Retrying a trapped grasp

With `repair_passes=2`, `SurfacePipeline.retarget_many` also collects
difficult clips with one movable object and at least four frames. It
groups them for a second fit after the first batch schedule completes.
The extra work depends on the number of trapped grasps. Direct
`SurfaceMap.retarget` calls perform the primary fit only.

The pipeline tries a different approach for a broad panel at 5 mm
sampled penetration or a finger-scale object at 8 mm. It changes the
initial wrist offset, knot clearance and acceleration penalty according
to the geometry. A wrist already embedded at least 20 mm in a panel gets
a smaller offset. The final dense fit uses the original clearance setting.
For remaining intersections of at least 5 mm with the source object
origin within 20 cm of the jaw, the alternative releases the additional
face-grip weight while retaining the semantic graph.

Selection uses a whole trajectory. Squared excess depth over 3 mm
must fall by more than 10%. Peak depth may rise at most 0.4 mm, and
counts over 5 and 10 mm cannot increase. Other checks bound surface
tracking error, joint jerk, peak step and object velocity error at three
off-axis points. The alternative must have no solver failures or pair
overflows. These checks use solver samples. Evaluate independent mesh
vertices, slip and motion fidelity on the intended workload.

CUDA reuses the sparse correction program for padded blocks of 128
frames. The final trial and line search need only signed distances,
so the GPU skips gradient interpolation for these checks.

#### Object-centric motion

For a picked-up prop that needs to follow a recorded trajectory and land
on a support, use the source mode. Keep the grasped object movable in the
input. Reserve `fixed=True` for obstacles such as the table.

```python
results = pipeline.retarget_many(
    jobs,
    batch_mode="mixed",
    batch_size=6,
    interactions="v4",
    repair_passes=2,
    object_motion="source",
)
```

The CLI equivalent adds `--object-motion source` to
`eden retarget surface --interactions v4 --repair-passes 2`.
With both Wuji hands on a floating robot, ordered v4 grasps default to
bounded motion for movable props, including when scaling is enabled.
Select `object_motion="adaptive"` for a joint prop and robot fit with
balanced priority.

Source mode removes the prop's six optimization variables. Both the
coarse fit and full-rate contact refinement use the demonstrated
rotations and timing, including motion between knots. Each hand follows
its demonstrated patch centers in the object's frame while it grasps.
The fingers can release independently. The following path corrections are available.

- For automatic scale selection use `scale_object_motion="optimize"`
  or `--optimize-scale`. Use `"reach"` or `--scale-by-reach` for the
  reach heuristic and `True` or `--scale-object-motion` for a uniform
  height ratio. Choose one mode. All three work with source and bounded
  motion. Scaling is off by default.

- The solver lifts a penetrating mesh just enough to clear the floor
  or a fixed rectangular `table` and eases the correction over adjacent
  frames. It uses the rotated mesh vertices for clearance. With
  scaling off the object's origin determines whether it is above the
  tabletop. All scaling modes also check overhangs at unit scale. A slightly tilted slab is
  supported. Arbitrary scene geometry and object-to-object collisions
  require separate checks.
- An active lower-face interaction can shift the lift to reach the
  robot's face. The translation fades out as the prop returns to its
  lowest height. When the face adjustment would cancel the entire
  reference lift, the guide limits its downward correction on the
  affected lift. With pickup preservation enabled, only the initial
  vertical support offset fades out on that lift. This keeps the
  upward motion but can leave a larger gap to the face.
  Set `adapt_lift=False` or `--no-adapt-lift` to keep only
  the vertical support correction when the other options are off. A shorter robot can lose its stance
  when forced to reach the original human drinking height.
- An optional height fit can bring an overhead tool into the robot's
  reach. Set `fit_tool_height=True` to enable it independently of face
  adaptation. This option is off by default. See the strike example below.

`SurfacePipeline` and the CLI pass the meshes automatically. With
`SurfaceMap.retarget`, pass `object_meshes` mapping each object name to
a list of object-local meshes in clip order. Support clearance and
robot–object clearance are separate checks. Compare finger slip, stance
and `checked_depth_m` on the intended motions before changing modes.
An exact prop path can increase sliding or joint speeds when the reach
or finger geometry differs from the human's.

#### Scaling a moving object for a shorter robot

```python
results = pipeline.retarget_many(
    jobs,
    batch_mode="mixed",
    batch_size=6,
    object_motion="source",
    scale_object_motion="optimize",
    grasp_approach=True,
)
```

Optimization evaluates five equally spaced ratios from 1 to the height
ratio in parallel. Each moving prop gets a single ratio for the entire
clip. At about 10 Hz, a two-link arm model scores wrist reach, elbow
limits and posture, plus the translation needed to match the demonstrated
fingertip patches. The cost penalizes extra intrusion of the torso or
elbows into the prop, estimated support lift, rapid changes in elbow
bend or object correction, and deviation from the original path. It
uses the grounded root before solving for the robot. A rotated bounding
box estimates support during selection. The solver then checks the
winning path with mesh vertices and runs the normal whole-body fit once.

Ties favor less scaling. For a sustained extension, the full-rate
reach estimate below caps the selected ratio. This protects short
handoffs that contribute little to the mean cost. A cap can place the
final ratio between two candidates. Weak or absent sampled contact keeps the ratio
at 1, as does a stroke already adjusted by the dedicated tool height fit.
A short contact may fall between samples. The arm model assumes the
G1 or Oli joint convention, two hands with distal surface patches and
human shoulder, elbow and wrist landmarks on both sides. The score
approximates feasibility. It cannot predict all finger collisions,
slip, or the effect of the subsequent face and contact corrections.

Reach mode estimates the shoulder positions from the grounded root and
scaled torso. It compares each demonstrated wrist target with that arm's
shoulder-to-wrist length in the calibration pose. During a grasp, the
weight rises smoothly between 94% and 128% of arm length. The strongest
sustained demand over roughly 0.15 s selects one scale per prop for the
whole clip. Releasing a finger cannot abruptly change the scale. A small
height difference, a wide or long prop, or a handoff near or below the
table plane reduces or disables the correction. This estimates reach
before IK and cannot guarantee that a particular grasp is feasible.

The lower limit for optimization and reach mode, and the fixed ratio for height mode, use
the calibrated standing height of the robot divided by the
height of each subject's rest mesh. The ratio is capped at one. It stays
constant through a clip, including when the person crouches. For example,
a 1.36 m robot and 1.70 m subject give a scale of 0.80. An 80 cm horizontal
reach becomes 64 cm before any fixed support constraint.

The pivot follows the reference pelvis used to seed the robot, projected
onto the floor at z = 0 by default. The pivot is independent of the
subsequent IK solution. During a walk, only the prop's offset from the
robot scales. Pivot samples within 5 mm of travel along the prop path
are averaged by distance. The prop stays stationary through pauses even
if the actor leans forward. A stationary clip uses the first pelvis position.

The mesh stays full size. For a pickup within 15 mm of the floor or
fixed `table` at the lowest object origin, vertical scaling applies to
the lift from that resting pose. Otherwise it applies to height above
the floor. On a tabletop the solver limits the horizontal change to keep
the origin on the slab, easing that limit over the first 12 cm of lift.
With scaling enabled the rotated mesh bounds determine overlap with
the slab. The solver checks mesh vertices against the top plane and
tapers support over 12 cm beyond the edge. It anticipates the required
lift and limits the rate of that correction to 0.30 m/s before easing.
This assumes a single support at the lowest pose. It can lift a prop
early and does not guarantee a stable grasp or keep fingers clear of
the slab.

Set `preserve_pickup=True` with source or bounded motion to keep a prop
at its demonstrated starting location on the floor or a fixed `table`.
The first rotated mesh must be within 15 mm of the support plane and,
for a table, its origin must project inside the slab. A clip that moves over
5 mm in its first 0.1 seconds keeps its fitted path. The solver seats
the mesh vertically, preserves horizontal placement and follows the
demonstration through the first 5 mm of travel. It blends back to the
fitted path over the next 60 cm of excursion from the starting point.
A later return does not reactivate this initial constraint. A short robot
may need to reach farther during pickup. The option is off by default.

The solver measures contact on the unmodified demonstration, then scales
the path before face and overhead adaptation. Set `adapt_lift=False`
and leave `fit_tool_height=False` to isolate scaling and support correction.
The option requires a floating rig and a finite floor. It selects source
motion if no policy is specified. It preserves object orientations, timing
and fixed obstacle poses. In bounded mode the translation budget applies
after scaling and support correction.

#### Wrist continuity at clip boundaries

With temporal smoothing and a moving prop, the v4 knot solver checks
both ends of the clip on G1 and Oli with Wuji hands. A nearly aligned
wrist with large yaw can unwind abruptly even when the demonstrated
palm barely turns. When that happens in the first or last second, the
solver retries the contact fit from a nearby, better conditioned arm
pose. It accepts the entire alternate fit only if peak world wrist turn
and arm joint motion both improve at the knots for each flagged arm.
The dense pass still uses the original surface and grasp targets.
This check does not cover mid-clip flips or full-rate solves.

#### Bounded adjustments during grasp

To reduce finger slip and penetration during a grasp, change the v4
example above to `object_motion="bounded", max_object_shift=0.020`.
On the CLI use `--object-motion bounded --max-object-shift 0.020`.
The limit is a **Euclidean distance in metres** from the source-mode
result, after scaling, support correction and any enabled face or overhead adaptation. Set it to
zero to reproduce source mode. The solver keeps the rotations, timing and
fixed obstacles unchanged. During contact it estimates shared finger
motion in object coordinates, checks surface clearance and smooths the
translation over the clip. The allowance tapers to zero near placement
and is zero without a demonstrated grasp. The added translation can
change by at most 0.24 m/s (8 mm per frame at 30 Hz). The solver limits
the jerk of the resulting path over each clip. If the final collision
check finds a higher peak, more squared penetration or more frames past
5 or 10 mm on its samples, it keeps the supported path for that prop.
Independent mesh samples can still show regressions.

A translation cannot correct opposing finger motion or resolve every
collision.

#### Object, hand, then body

For whole-body demonstrations with movable objects, G1 + Wuji and
Oli + Wuji now use `priority="object_hand_body"` by default in v4.
This also applies when requesting bounded translations. The CLI flag
is `--priority object-hand-body`. Fixed obstacles alone do not activate it.
Ordered grasp fits use the two-pass schedule by default when the knot
stride exceeds one. Setting `repair_passes=1` keeps the prescribed object
path and skips the second clearance pass and alternative collision fit.
A full-rate solve still defaults to one pass.

```python
results = pipeline.retarget_many(
    jobs,
    batch_mode="mixed",
    batch_size=6,
    repair_passes=2,
    adapt_lift=False,
)
```

1. **Object.** Establish the path with the source and support rules above.
   To disable the default grasp translation, set `object_motion="source"`.
   The grasp correction takes the resulting prop poses as fixed inputs.
   Jointly optimized `adaptive` motion is incompatible with this order.
2. **Hand.** For each hand, use demonstrated thumb and finger contacts to
   identify an uninterrupted grasp. If the hand moves away from its target
   in object coordinates, look for an opposing grip in that same interval.
   Follow it with the wrist and fingers at full frame rate. Account for the
   table and floor during pickup, then refine finger clearance by moving
   the wrist. Ease into and out of the correction within the grasp.
3. **Body.** Start from the body fit. Only the holding arm and its fingers
   may yield to a better grip. The base, trunk and legs keep their original
   motion. A closer elbow pose cannot override a successful correction.

This is a conservative recovery pass for floating rigs with two named
wrists and digit links. It tries the worst missed grasp for each hand and
prop, with at least 0.1 seconds of hand error above 30 mm at 30 Hz.
It retains the current motion without a suitable reference, during a large
demonstrated change of grip, or if the candidate fails the contact,
clearance or temporal checks. It cannot recover an out-of-reach handle
by moving the feet. Inspect contact through pickup and release as well as
during the main action. Geometric contact alone does not establish that
friction and forces can support the object.

When temporal filtering is enabled and the scene has a single moving
object, `smooth_grasps=True` also checks a smoother version of each
recovered grasp. The arm and fingers follow moving surface points in
object coordinates. A candidate must preserve the grip and clearance
checks, keep peak joint speed, peak four-frame RMS jerk and total
jerk energy from increasing, and preserve contacts within 20 mm. Mean and median travel per frame are
checked on the original contacting pairs, both at the original material
points and at the candidate's nearest points. The same limits apply to
the pairs touching an edited frame. The solver also tries tapering the
correction at the edges of the edit and rechecks the result against the
wrist recovery before keeping that taper.

A second pass refines the transitions where the correction starts or
ends inside a recording. It holds the accepted pose outside the grasp,
penalizes movement into the object along the surface normal, and tests
cosine tapers over approximately 0.13 to 0.27 seconds on each side of
a transition. It can repair just the entry or just the exit. Padding
and recording boundaries never count as transitions.

The pass computes the third joint difference on four consecutive frames.
Within approximately 0.13 seconds of **each** transition, neither the
peak nor the sum of squared jerk may increase. The total across these
windows must decrease. The pass checks slip again against the accepted
motion, preserves contacts within 5 mm and the set of contacts within
20 mm, and rejects an increase in moving-object penetration on any
checked link at any valid frame. For candidate poses that pass these
checks, it also compares the deepest visual vertex on each hand link.
The map stores these vertices in blocks of 256 and evaluates only edited
frames against the object's distance grid. Individual point speeds may
still rise. Grid resolution and the space between vertices limit the
precision of these checks.

To compare against wrist recovery alone, use `smooth_grasps=False` or
`--no-smooth-grasps`. Setting `acceleration=0` also skips this extra pass.

#### Whole-body contact refinement

Ordered v4 fits use all three refinement passes by default with bounded
object motion, one moving prop, a floating robot with both wrists, and
positive acceleration and contact stability. Use `grasp_approach=False`
or `--no-grasp-approach` to disable final refinement. Object scaling and
tool-height fitting remain independent options.

The passes keep the object trajectory fixed. Each candidate must pass
the existing motion and contact checks. CUDA skips distance queries for
clips that are ineligible or already accepted a step in the current pass.
To run just the first pass, use `--whole-body-refinement` or the following call.

```python
results = pipeline.retarget_many(
    jobs,
    batch_mode="mixed",
    batch_size=6,
    whole_body_refinement=True,
)
```

The pass fits a smaller object-relative displacement of the contacting
hand surfaces while pushing embedded samples out along the local surface
normal. Both ankle poses constrain the solve. Horizontal pelvis motion is
limited to 5 mm, with compensating leg, torso and arm motion. Pelvis height
and orientation stay fixed. This is a stance correction without footstep
planning or dynamical balance testing.

An initial trial estimates which frames have little clearance. A smooth
taper reduces the correction nearby. Each of three step sizes is checked
over the complete clip. Acceptance requires the measured peak depth,
integrated squared depth, counts above 5 and 10 mm, total joint jerk energy
and peak jerk to stay at or below their original values within numerical
precision. Peak joint step has 0.0008 rad of slack. The solver allows
0.25 mm of clearance slack for fixed geometry, the floor and enabled
self-collision checks. It limits both tracked ankle patch centres to
0.75 mm of travel relative to their original positions.

The slip check uses summed travel over demonstrated hand contacts within
20 mm on consecutive frames. It checks the same material points and the
newly selected witnesses. A lower total can coexist with more slip on
individual fingers. The collision checks use samples, so inspect deep
contacts on the actual mesh before using a motion for control.

This option requires ordered priority, positive temporal filtering and
positive contact stability. It skips multiple moving props, short clips
under four frames, rigs without both tracked ankle rolls and failed or
overflowing trajectories. Use `grasp_approach=False` alone for a baseline. With
bounded object motion, the pass preserves the already adjusted path.

#### Persistent grasp constraints and collision recovery

Use `persistent_grasps=True` in `retarget_many` or add
`--persistent-grasps` to `eden retarget surface`. This option includes
whole-body refinement. To compare the two passes, enable
`whole_body_refinement=True` in both runs and toggle `persistent_grasps`.

The extra pass fixes the object, pelvis and leg trajectories. For each
demonstrated hand link it attaches a material point when the robot comes
within 6 mm of the object. The lock survives small gaps, including a
switch in which vertex is closest. A missing demonstration contact, a
gap beyond 22 mm or the end of a valid clip clears the lock. If the
demonstrated patch moves in object coordinates, the constraint weakens
between 10 mm and 35 mm of travel from the onset.

An upper-body solve uses separate Jacobians for the attached point and
the current deepest collision. The proposed motion uses a blend of the
onset and local contact targets. Larger corrections are allowed for deep
collisions. A smooth temporal envelope limits the step near obstacles.
For each full trajectory, the solver checks the original guard metrics
and the number of frames beyond 20 mm, plus an aggregate error for the
attached points. It keeps the first acceptable step size. The previous
whole-body result is the fallback. Each pass permits a small joint-step
and clearance tolerance, so always inspect the motion on the target rig.

Clips eligible for the compact approach pass or an active tool stroke
keep their specialized solver inputs. The other clips get a final
upper-body pass. It estimates sliding along the surface over a
local window of up to 0.75 seconds on either side of each frame. It
tracks the same link-local vertex through that window, even if the
nearest vertex changes. It stops at a release or a gap of 20 mm and
reduces the weight if the demonstrated hand moves relative to the prop.
The normal constraints handle penetration separately. After smoothing
and clipping to joint limits, the solver predicts which contact is
still deepest and redistributes its correction over available joints.

The solver accepts a complete clip only after rechecking joint motion,
stance, active contacts, clearance and sampled penetration. It compares
travel using the original vertices and the new nearest vertices. These
checks bound aggregate motion at solver samples. An individual digit
can still slip and a denser mesh can reveal deeper intersections.

With a prescribed source or bounded path and two repair passes, persistent
grasps also recover a slipping tool. The detector looks for a narrow
shaft, a transverse head and repeated strokes during one demonstrated
single-hand grasp. It does not use object names. A handoff or release
ends the hold. A stationary lift alone does not activate the pass.

The solver picks one low-penetration frame with opposing finger contact,
then carries the wrist relative to the tool and reuses the finger closure.
It blends the pickup into the existing strokes. For sustained slip it
can also refit the airborne stroke sequence. The support plane constrains
the wrist at pickup. The solver leaves the tool path, floating base and
opposite arm fixed. It compares the whole proposal with the previous fit
on sampled grip error, material travel, penetration, clearance, peak
step and joint jerk. The limits permit up to 0.003 rad of additional
peak step, 0.2 mm of peak clearance loss and 0.05 mm of RMS clearance
loss. The previous trajectory is used if the checks fail.

With all three passes enabled, a second check
can use the torso or the free arm for a difficult lift from a table.
For a compact prop with one continuous lift, the solver detects fast
finger motion relative to the surface and poor opposition at lift-off.
It transports the last airborne grip back through the lift and fades
out by set-down. A release or second lift disables this proposal.

If grip slip averages more than 0.32 m/s during the
first 0.45 seconds after the prop clears the table by 10 mm, the solver
can instead carry a settled grasp from just before lift-off. It tracks
the wrist pose relative to
the prop and preserves finger closure through ascent. The constraint
fades within about a second so the hand can adjust near the mouth.
A shorter retry gives the torso more freedom. Further retries can relax
the orientation constraint at nearby grasp poses. All candidates leave
the object path unchanged and must pass the existing grasp, collision,
joint step and jerk checks. This recovery runs automatically with the
compact-prop approach pass and requires a continuous one-handed lift
from a table.

For a striking tool held throughout the window, the check looks for
more than 10 mm of early overlap with the surroundings. It raises the
hands clear of the support and can use the spine to follow a slipping
overhead stroke. The solver keeps the prop and floating base fixed.
Table recovery must reduce peak overlap by more than 3 mm. It allows
up to 4 mm of extra summed finger travel, capped by the clearance
improvement. Joint jerk energy must not increase. The squared peak
jerk comparison allows two parts per million for numerical roundoff.
These checks use sampled geometry and do not guarantee force closure.

The whole-body passes share a CUDA graph on supported float32 workloads. Inputs are
refreshed for every batch. Set `cuda_graphs=False` to use eager execution.
The additional hold is a kinematic constraint. It does not enforce force
closure or perform a dynamics rollout.

Use `priority="balanced"` or `--priority balanced` to disable grasp
recovery. Without an explicit motion policy this restores joint fitting.
Use `interactions="v2"` for the older direct solver. Standalone hands,
rigs without paired Wuji wrists, and body-only clips keep their existing
defaults.

#### Finger placement during pickup

Set `grasp_approach=True` or pass `--grasp-approach` to include both
of the preceding passes and then refine the reaching arm and fingers.
To isolate finger placement, set `persistent_grasps=True` and toggle
`grasp_approach` between `True` and `False`.

This pass targets one moving object with estimated local spans from
35 to 140 mm on all three axes. It selects the hand with the longest
demonstrated thumb and finger contact. Nearby frames of that hold
supply reference finger positions in object coordinates. A reach can
use up to 140 ms of future evidence before contact. Separate holds have
separate references. The pass reduces the influence of the reference
when the human changes grip and skips clips without reliable contact.

The solver iterates between a joint update and temporal filtering, with
extra smoothing for the fingers. It limits movement near supports and
checks the entire clip for grip error, contact travel, sampled collisions,
peak joint step, RMS jerk and peak jerk. If no proposed motion passes,
the prior fit is kept. The object path, pelvis and legs stay fixed.
These geometric checks cannot establish a stable grasp under gravity.
For inactive objects in a mixed batch the result is unchanged.

#### Final collision recovery and grip stabilization

The full `grasp_approach` route runs two checks after pickup and tool
recovery. Both hold the fitted object poses, floating base and planted
leg joints fixed. A failed or overflowing clip keeps its previous motion.

1. For penetration above 10 mm, the solver estimates an escape direction
   from nearby link-center normals over time in the object frame. It
   projects residual penetration onto free joints after accounting for
   joint limits. A candidate must remove deep frames and cannot increase
   either the 10 mm or 20 mm count on the sampled guards. This pass allows
   a limited increase in total hand travel to escape an embedded grasp.
2. Grip stabilization requires repeated sliding during demonstrated finger
   contact. A frame counts when the same digit link moves faster than
   20 mm/s relative to the prop on both adjacent intervals. The clip
   needs about 0.15 seconds of such frames (at least two). Wrist motion,
   isolated spikes and broken contacts cannot trigger the pass by themselves.
   The solver moves material points toward their local mean over the hold.
   Total travel must fall by more than 0.3% on both the original and new
   nearest points. Two additional partial steps (30% and 8%) also require
   lower median travel on the original finger contact pairs, taking the
   worse of the two point measurements per pair.

Both passes estimate local step limits from clearance and finger contact.
A temporal filter spreads a tight limit to neighbouring frames. Acceptance
applies to the whole clip and checks joint step, RMS and peak jerk,
clearance, contact loss and collision depth. These checks use the solver's
own samples. A denser mesh check can still find deeper contact, and
individual fingers may slide even when total travel improves.

For a compact prop on a table, a Wuji hand can miss the pickup while
the human keeps a full grip. The final arm fit checks for a sustained
thumb gap above 15 mm with no opposing finger and unusually large
index-to-middle finger spread. It looks for a later pose in the same
uninterrupted hold where the thumb and at least two opposing fingers
are within 5 mm of the prop. It uses that hand's own pose and the
human surface targets in object coordinates to refit the arm and
fingers through pickup. The table, prop, torso and legs stay fixed.
The solver accepts the entire correction only if it gains wrapped
frames, keeps existing wraps and passes clearance, travel, joint
motion and penetration checks. This geometric test cannot guarantee
a stable grasp under gravity.

Set `persistent_grasps=True, grasp_approach=False` to retain persistent
holds without the compact-prop approach or these final passes.

#### Repeated strikes with a handheld tool

For a hammer swing, use `interactions="v4"`, `repair_passes=2` and
`object_motion="source"` or `"bounded"`. When a narrow shaft and a wider
head move through repeated reversals in a sustained one-handed grasp,
the final pass drives the wrist from the fitted tool path at every
frame. It tries grips from the swing and the surrounding grasp, then
compares the feasible paths by slip, joint jerk and penetration. It
penalizes third differences of joint positions during arm IK and applies
a shorter position correction at the grasp center so that smoothing
does not erase the strikes. The arm blends back to normal finger motion
at the edges of the grasp. Within 30 mm of a support the previous hand
fit is preserved. This final pass leaves the tool, floating base, spine and
other arm alone. It requires one movable object and a floating rig with
both Wuji wrists.

The solver checks motion over the entire clip, including transitions.
The new grip must reduce weighted hand motion in tool coordinates by
at least 15%. The solver limits peak joint speed to 6.5 rad/s and RMS
joint jerk to 120 rad/s³. It checks squared penetration, peak depth
and frame counts above 5 and 10 mm on the same collision samples.
An unreachable stroke can retain the previous fit. Compare the hand
in tool coordinates during the strikes. A low motion jerk alone can
also result from a wrist staying still while the tool swings.

#### Overhead reach

A short robot can leave the floor trying to reach a tool above its head.
If the task allows changing the absolute height of the swing, opt in to
height fitting before solving for the body.

```python
results = pipeline.retarget_many(
    jobs,
    batch_mode="mixed",
    batch_size=6,
    interactions="v4",
    repair_passes=2,
    object_motion="bounded",
    fit_tool_height=True,
    max_object_shift=0.020,
)
```

To reproduce the bounded grasp benchmark, add
`scale_object_motion="optimize"` to the call above. Scaling and height
fitting are opt-in.

The CLI switch is `--fit-tool-height`. Use a floor and a single moving
tool. The solver estimates the raised wrist height from the standing
shoulder height and the shoulder-to-wrist distance in the calibrated
T-pose. It acts only on repeated strikes in one grasp whose peak tool
origin exceeds that estimate by more than 12 cm. It lowers the peak
toward wrist height by at most 45% of the lift. A constant offset on the
upper 30% of a sustained lift preserves relative motion there. The shift
fades out at lower heights and grasp boundaries. The reference keeps the
recorded horizontal coordinates and rotations.

This change can be tens of centimetres. In bounded mode, the 20 mm
allowance in the example applies **after** the height fit. Compare with
`object_motion="source"` and the same height setting to measure that
allowance. Leave height fitting disabled when the target must remain at
a fixed height. For support correction alone use source mode with both
`adapt_lift=False` and `fit_tool_height=False`. Check feet, hand clearance
and the impact location in the scene. A kinematic fit cannot establish
physical balance or tool forces.

When processing a long library, size the template and field caches for
the working set or use smaller input lists to avoid repeated calibration.

For body-only clips omit the tracks and select a body preset. For a standalone hand use
`wuji_hand_preset("right")` or its left counterpart with `with_mount=False`. Align its
rest frame, register the motion and the object in wrist coordinates for a fixed wrist, and
pass `floor=None`. The high-level humanoid conventions target G1 and Oli with Wuji hands.

The first fit estimates body and hand posture. The second adds object contact, thumb opposition
and self-collision. For Wuji fingers with matching SMPL-X joints, a soft bend target follows the
angle between adjacent phalanges. The thumb uses surface correspondence and opposition.
During polishing, the solver fits a local object-frame center for each near-contact patch.
For sustained holds, pass `steady_grip=True` or add `--steady-grip`. This increases
the requested grip weight by 50% (20 to 30 by default). Three confidence-weighted passes, each
with a 1.25 s radius, smooth the grip target within each uninterrupted contact.
The effective support extends up to 3.75 s in each direction. This can suppress
short intentional shifts and increase joint steps or penetration. Check these metrics
before using the option for moving grasps. The default uses a single 0.75 s radius pass.
A release or padding ends the interval. For deliberate sliding use `contact_stability=0`
or `--contact-stability 0`. The default clearance of 0.002 m is a soft margin. At a thin
edge the solver can use a supporting plane through the closest surface to the patch center
to keep a penetrating tip from getting pushed out through the opposite face.

The acceleration projection is frame-rate scaled. It filters joints, base and free objects,
then filters only corrections in the last grip steps to avoid smoothing back into the prop. Quaternion signs are aligned
before filtering. The projection acts independently on each valid prefix and uses dense time
matrices, so memory grows quadratically with clip length. It needs future frames. Do not concatenate
independently solved windows and assume continuity across boundaries.

Check `valid`, `failed`, `pair_overflow`, joint-rate peaks and held-out contact errors.
At most 24 active capsule pairs are resolved per frame and iteration. Collisions are sampled soft
penalties. Position limits are enforced, velocity and acceleration limits are not. Assess balance,
support and grasp stability separately before physical execution.
