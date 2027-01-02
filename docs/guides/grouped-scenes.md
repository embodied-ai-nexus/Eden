# Grouped scenes

A batch can vary in two ways. `GroupedSceneOptions` lists **complete layouts**. Within
each layout, `GroupedEntityOptions` lists compatible variants for one named entity.
A `ScenePlan` assigns a layout and a tuple of entity IDs to every global environment
before Eden allocates a solver.

For example, the open floor below allows two left objects and two right objects.
The walled floor adds a third right object. The batch has **4 + 6 = 10** possible
combinations. The wall exists only in the second layout.

## Run the example

```bash
uv run python examples/recipes/heterogeneous/grouped_scenes.py --cpu
```

The recipe simulates all ten combinations in two native scenes. This shorter version
also shows how to inspect coverage before initializing Genesis.

```python
import eden as en
import genesis as gs

from eden.envs.grouped import GroupedEnv
from eden.options import (
    BoxOptions, EnvOptions, GroupedEntityOptions, GroupedSceneOptions,
    PlaneOptions, SceneOptions, SphereOptions, VariantSamplingOptions,
)

left = GroupedEntityOptions(
    default_root_pos=(-0.3, 0.0, 0.5),
    grouped_entities=[BoxOptions(), SphereOptions(radius=0.08)],
)
right = left.updated(default_root_pos=(0.3, 0.0, 0.5))
large = BoxOptions(size=(0.2, 0.2, 0.2))
scenes = GroupedSceneOptions(
    grouped_scenes=[
        SceneOptions(floor=PlaneOptions(), left=left, right=right),
        SceneOptions(
            floor=PlaneOptions(),
            left=left,
            right=right.updated(grouped_entities=[*right.grouped_entities, large]),
            wall=BoxOptions(is_fixed_base=True, size=(1.5, 0.1, 0.5),
                            default_root_pos=(0.0, 0.5, 0.25)),
        ),
    ],
    weights=[2, 3],
)
plan = scenes.plan(num_envs=10)
assert [row["selected"] for row in plan.coverage()] == [4, 6]
assert len(plan.groups) == 2
print(plan.layouts[1].names, plan.layouts[1].choices)

en.init(backend=gs.cpu)
with GroupedEnv(env_options=EnvOptions(num_envs=10), scene_options=scenes,
                plan=plan, max_groups=2) as batch:
    batch.reset()
    batch.step()
    print(batch.gather(lambda env: env.entities["right"].env_variant_idx))
    batch.reset(slice(0, 10, 2))
```

Layouts can reuse the same options. Each build works on a copy and resolves entity
names, attachments and sensors inside its child environment. Declare a separate
layout when membership or topology changes. A rigid mesh can share a bank with
primitives if it satisfies the [entity requirements](entities.md). Arbitrary solver
or topology changes within one bank are unsupported.

## Control the assignment

**Across layouts**, balanced assignment gives each layout the same share by default.
`weights` divides the batch in proportion to the given values, with largest
remainders and ties resolved in declaration order. Use `assignment="random"` for
seeded draws with replacement. For exact membership, supply `env_scene_idx`
instead of weights or random assignment. The list contains one layout ID per global
row, for example `[1, 0, 1, 0]`. A layout with no rows keeps its ID and costs no build.

**Within a layout**, each named bank contributes one axis. The default Cartesian
policy balances the batch over legal tuples in declaration order, last axis fastest.
When the product exceeds the available rows, the planner decodes only selected
tuples. It cycles through each independent axis to cover individual variants first.
Small batches can still miss pairs. Inspect `plan.coverage()` for allowed and selected
tuple counts, per-bank counts, unused IDs and the number of distinct pairs.

To customize just one layout, pass a mapping such as
`sampling={1: VariantSamplingOptions(mode="random")}`. Unlisted layouts use the
default Cartesian policy. You can also pass one `VariantSamplingOptions` per layout in a list.
The example below fixes two pairs in the open layout. In the walled layout, only
objects with matching tags can pair. The two right objects tagged `"a"` both remain
eligible for the left object tagged `"a"`.

```python
constrained = scenes.updated(
    sampling=[
        VariantSamplingOptions(
            combinations=[{"left": 0, "right": 1}, {"left": 1, "right": 0}],
            weights=[3, 1],
        ),
        VariantSamplingOptions(
            match_tags={"left": ["a", "b"], "right": ["a", "b", "a"]},
        ),
    ],
)
print(constrained.plan(10).coverage())
```

| Setting | Meaning |
| --- | --- |
| `combinations` | Declare allowed tuples using every bank name. Supply one unweighted tuple per assigned row for exact replay in ascending global row order. Repeated tuples are accepted only in this exact form. |
| `weights` on a sampling rule | Weight the explicit tuples. Balanced allocation gives integer quotas. Random mode draws tuples with replacement. |
| `match_tags` | Require a common tag across the named banks. Untagged banks stay independent. Mutually exclusive with explicit tuples. |
| `mode="paired"` | Align the balanced blocks of each bank. Equal-sized banks use matching indices. |
| `mode="random"` | Draw with replacement. Optional `variant_weights={"right": [1, 2, 1]}` weights a bank, with uniform weights on omitted banks. Tags condition the joint distribution on compatibility. |

## Inspect physical builds and global rows

Genesis distributes a bank in balanced contiguous blocks. Eden reuses that order
when it already matches the plan. Otherwise Eden can reorder rows and repeat
morphs in native banks. Tuples whose counts differ by at most one can share a
build. A skewed distribution can require several builds for one layout. A large
number of distinct selected tuples can still cost substantial memory within a build.
Inspect `plan.groups` before building. `max_groups` caps native scene count, with
an error before any scene allocation.

| Lookup | Meaning |
| --- | --- |
| `batch.env_scene_idx[i]`, `plan.env_scene_idx[i]` | Declared layout ID for global row `i`. The original `env_variant_idx` spelling still works. |
| `batch.groups[g].scene_idx` | Layout ID for physical child `g`. Several children can share a layout. |
| `batch.env_group_idx[i]`, `batch.env_local_idx[i]` | Physical child index and native row within that child |
| `batch.groups[g].envs_idx` | Global row IDs in child `g`'s native order |
| `batch.groups[g].env.entities[name].env_variant_idx` | Original bank IDs in child order, even if native slots repeat |
| `batch.gather(read)` | A tensor in global order when all children supply compatible rows |

## Replay and reset

```python
from eden.envs.scene_plan import ScenePlan

saved = plan.model_dump_json()
restored = ScenePlan.model_validate_json(saved)
restored.validate_for(scenes, num_envs=10)
```

Pass `plan=restored` to the next batch. The seed controls independent streams for
layout allocation and each layout's sampling. Saving the resolved rows also
preserves the choices without drawing again. Eden checks the row count and a
fingerprint covering options, declaration order and realized assignments. Bump
`asset_revision` when replacing asset contents at the same path. Save the task
configuration and any physics or training state separately.

A partial reset accepts global row indices, a boolean mask or a slice. Only selected
rows restart their episodes. As in `EnvBase.reset`, a nonempty reset pushes one
observation frame for every row, including rows in untouched children. An empty
selection skips the reset. Resets and RL auto-resets preserve layout and entity IDs.
To change membership, destroy the batch and build a new plan.

## Use task configurations

Author layouts independently with `SceneOptions`. For learning, group complete
tasks. Each task owns its scene, including any nested `GroupedEntityOptions`.
The task's `check_bindings()` method checks what it needs from the scene.
For example, a layout without a can is valid for physics, but a PickPlace task
configured to move the can requires that object to be present, free to move
and able to collide with the gripper. Each variant of a grouped target needs
`collision=True`.
Use `TASK_REGISTRY.build("robosuite_pick_place", object="can")` to select the
can together with its observations, rewards, placement events and success metrics.

Eden checks every declared task before allocating a scene, including tasks
assigned zero rows. Run `cfg.check_bindings()` to check the task requirements
and planning settings before building. Eden checks tensor dimensions and
joint order as it builds the active children.

Use `GroupedEnv.from_configs([open_cfg, walled_cfg], num_envs=10, weights=[2, 3])`
as the context manager for complete Eden task configs. Each child keeps its
managers, cameras, sensors and events. Both compatibility modes require the same
environment class, clock and final-observation setting. An unused articulated
prop such as a door can exist in just one layout.

**Strict compatibility** is the default. Eden compares action, observation,
command, reward and termination definitions, including term parameters and
order. This catches accidental changes to scales and targets before building.

**Interface compatibility** lets each task define its own commands, rewards,
terminations and observations. Use it when the same policy can interpret
the tensors in each layout. For example, these tasks use different objects
and reward terms in the same observation and action positions.

```python
from eden.envs import GroupedRLConfig
from eden.tasks import TASK_REGISTRY

tasks = [
    TASK_REGISTRY.build("robosuite_pick_place", object=name)
    for name in ("can", "milk")
]
cfg = GroupedRLConfig.from_configs(tasks, num_envs=8, compatibility="interface")
```

Eden checks action term names, widths and joint order, observation group
names, nested keys, shapes, term dtypes and update intervals, and reward group
names. Terms inside a concatenated observation can have different names.
Their dimensions, dtypes and refresh intervals must match in tensor order.
Keep the units, coordinate frames and meaning of each position consistent.
Inspect each child's managers for its specific term names.

`step(action)` scatters global action rows and returns observations, rewards, done
flags and timeouts in global order. Recorded terminal observations appear in
`extras["final_observations"]`. Child-specific diagnostics remain in
`extras["groups"]` in physical order. A child failure during build, step or reset
tears down the batch to avoid continuing with different simulation clocks.

Use separate batches for incompatible policy interfaces. Eden does not pad
observations or remap actions across scenes.

## Switch a learner between one scene and many

The Python wrappers for rsl_rl, rl_games, Gymnasium, Stable-Baselines3 and skrl
accept either a single `EdenRLConfig` or a `GroupedRLConfig`. This CPU example
adds a wall to four of eight Reacher environments. Set `use_groups = False`
to run the original task with the same learner.

```python
from tempfile import TemporaryDirectory

import eden as en
import genesis as gs
from eden.envs import GroupedRLConfig
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper, make_rsl_rl_runner
from eden.options import BoxOptions
from eden.tasks import TASK_REGISTRY

en.init(backend=gs.cpu)
open_cfg = TASK_REGISTRY.build("reacher")
open_cfg.env_options.num_envs = 8
open_cfg.runner_options.device = "cpu"
open_cfg.runner_options.logger = "tensorboard"
walled_cfg = open_cfg.updated()
walled_cfg.scene_options.wall = BoxOptions(
    is_fixed_base=True, default_root_pos=(1.2, 0.0, 0.3), size=(0.1, 1.0, 0.6)
)

use_groups = True
cfg = GroupedRLConfig.from_configs([open_cfg, walled_cfg]) if use_groups else open_cfg
env = RslRlVecEnvWrapper.from_config(cfg)
try:
    with TemporaryDirectory() as log_dir:
        runner = make_rsl_rl_runner(env, log_dir=log_dir)
        runner.learn(num_learning_iterations=1)
finally:
    env.close()
```

Use a persistent log directory to keep checkpoints. `GroupedRLConfig.from_configs`
copies the tasks and selectors. The first task supplies the runner defaults.
Both `from_configs` methods use the tasks' common `num_envs` as the global row
count. Pass `num_envs=` to change that total or when the task sizes differ.
Use `weights=[1, 3]` to assign two rows to the open task and six to the walled
one. Pass `plan=` for strict replay and `max_groups=` to cap the native scenes.

### Write a custom learner

Use the same `cfg` from the example above. The factory builds a `LearnerEnv`
and releases its scenes when the context exits, including on exceptions.
Call `reset()` before the first step.

```python
import torch
from eden.envs import LearnerConfig, LearnerEnv, load_learner_config, make_learner_env

def zero_action(env: LearnerEnv) -> torch.Tensor:
    return torch.zeros_like(env.action_manager.action)

def rollout(cfg: LearnerConfig):
    with make_learner_env(cfg, seed=42) as env:
        obs, info = env.reset()
        obs, reward, terminated, truncated, extras = env.step(zero_action(env))
        return reward.mean(), terminated | truncated

cfg.save_as_json("learner.json", lock_config=False)
mean_reward, done = rollout(load_learner_config("learner.json"))
```

The `LearnerEnv` protocol guarantees tensor rewards and termination and timeout
flags. An observation group can be a tensor or a dictionary of tensors.
Pass a dense action tensor or a dictionary keyed by action term. Each supplied
term takes one row per environment in global order. Omitted terms keep their
previous commands. Solver errors and writable episode counters use the same
row order. Child log keys use the declared layout ID. For example, layout 1
keeps `group_1/` when layout 0 receives no rows. A split layout produces
`group_1_part_0/`, `group_1_part_1/` and so on. Read `child.log_key` for the prefix.

With matching task classes and scene plan, a training checkpoint restores the
schedule counters. If either changes, rsl_rl and rl_games warn and keep the
new run's schedule while loading compatible policy weights. A grouped rsl_rl
runner also keeps its current schedule when an older checkpoint has no
environment state, since the task list and scene plan cannot be verified. Direct
`batch.load_state_dict(state)` still requires an exact match. Malformed
checkpoint state raises an error.

### Edit and replay a learner configuration

Set `num_envs` and `sim_dt` on `cfg.env_options` before constructing either
environment. Set shared options such as `decimation`, `episode_length_s`,
`env_spacing` and `record_final_observations` there too. With the lower-level
`env_class_for_config(cfg).from_config(cfg)` API you can still edit these latter
options on the unbuilt environment before calling `build()`. By default,
`GroupedRLConfig` leaves `env_spacing` and `center_envs_at_origin` at `None`
so each layout keeps its own settings. Set either field on `cfg.env_options`
to override it for every layout.

An RL batch's `batch.config` returns an independent snapshot. Keep the original
scene options for physics-only batches. The grouped config owns a separate copy
of the runner defaults. Make shared clock edits on `cfg.env_options`. Conflicting
edits to the task copies raise an error. Use `cfg.grouping.weights` and
`cfg.grouping.sampling` to edit the selectors before locking the config.
Use `cfg.grouping.env_scene_idx` for explicit layout IDs, including in dictionary
overrides. A partial `sampling` override keyed by scene ID updates just those
rules, even if the original config uses a list. A list override replaces all
rules. Locking also protects nested selector lists and dictionaries from
in-place edits. Use `cfg.updated()` to make an independent, editable copy.

Save either kind of learner config as JSON or YAML and use
`load_learner_config` to restore it and check its bindings.
Eden recomputes automatic plans when constructing a new batch. An explicit
replay plan still requires the same layouts and size. To replan, remove it
with `snapshot.grouping.plan = None` and update any explicit
`env_scene_idx` list to match the new row count.

### Training considerations

With adaptive motion sampling, rsl_rl PPO updates each physical scene's
curriculum after each policy update. Motion metrics use the same group prefixes.
Use the same scene plan and motion settings on every distributed rank so the
curriculum reductions run in the same order. FlashSAC needs final observations
for timeouts and rejects adaptive motion training in any child.

This path supports headless Python training. Access entities, cameras and
task-specific managers through `batch.groups[i].env`. Callbacks that assume one
physical scene need to select a child or run once per group.
