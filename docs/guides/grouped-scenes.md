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
seeded draws with replacement. For exact membership, supply `env_variant_idx`
instead of weights or random assignment. The list contains one layout ID per global
row, for example `[1, 0, 1, 0]`. A layout with no rows keeps its ID and costs no build.

**Within a layout**, each named bank contributes one axis. The default Cartesian
policy balances the batch over legal tuples in declaration order, last axis fastest.
When the product exceeds the available rows, the planner decodes only selected
tuples. It cycles through each independent axis to cover individual variants first.
Small batches can still miss pairs. Inspect `plan.coverage()` for allowed and selected
tuple counts, per-bank counts, unused IDs and the number of distinct pairs.

To customize this policy, pass one `VariantSamplingOptions` per layout in `sampling`.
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
| `batch.env_variant_idx[i]` | Declared layout ID for global row `i` |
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

Use `GroupedEnv.from_configs([open_cfg, walled_cfg], num_envs=10, weights=[2, 3])`
as the context manager for complete Eden task configs. Each child keeps its
managers, cameras, sensors and events. A shared dense policy requires the same
environment class, simulation clock, final-observation setting and matching action,
observation, command, reward and termination definitions. Eden also checks built
action and observation dimensions and named joint order. The caller is responsible
for consistent physical units and frame conventions across assets.

`step(action)` scatters global action rows and returns observations, rewards, done
flags and timeouts in global order. Recorded terminal observations appear in
`extras["final_observations"]`. Child-specific diagnostics remain in
`extras["groups"]` in physical order. A child failure during build, step or reset
tears down the batch to avoid continuing with different simulation clocks.

Use separate batches for incompatible policy interfaces. Eden does not pad
observations or remap actions across scenes.

## Switch a learner between one scene and many

The Python wrappers for rsl_rl, rl_games, Gymnasium, Stable-Baselines3 and skrl
accept either a single `EdenRLConfig` or a `GroupedRLConfig`. For example, given
two compatible RL tasks with rsl_rl runner options and the same episode horizon,
choose the configuration before building the wrapper.

```python
from eden.envs.grouped import GroupedRLConfig
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper, make_rsl_rl_runner

cfg = open_cfg
if use_groups:
    cfg = GroupedRLConfig.from_configs(
        [open_cfg, walled_cfg], num_envs=10, weights=[2, 3]
    )

env = RslRlVecEnvWrapper.from_config(cfg)
try:
    runner = make_rsl_rl_runner(env)
    runner.learn(num_learning_iterations=2)
finally:
    env.close()
```

The batch size counts global rows. The first task supplies the default runner
options. Each task can include its own `GroupedEntityOptions` banks. Use the same
assignment arguments as `GroupedEnv.from_configs`, including `plan` for replay
and `max_groups` to cap the number of native scenes.

`batch.config` returns an independent snapshot. To change a task, edit the
snapshot and construct a new batch. For a shared clock or terminal-observation
override, set `batch.env_options` before `build()`. Each child receives the
same control interval, episode horizon and recording flag. These options stay
locked until `destroy()`. Changing the number of rows requires a new plan.

For custom learners, type the built environment as `LearnerEnv` from
`eden.envs.wrappers.core`. Observations, dense actions, solver errors and writable
episode counters use global row order. Child log keys have a `group_0/`,
`group_1/`, … prefix in `extras["log"]`. A grouped training checkpoint
restores schedule counters for the same task classes and scene plan.

With adaptive motion sampling, rsl_rl PPO updates each physical scene's
curriculum after each policy update. Motion metrics use the same group prefixes.
Use the same scene plan and motion settings on every distributed rank so the
curriculum reductions run in the same order. FlashSAC needs final observations
for timeouts and rejects adaptive motion training in any child.

This path supports headless Python training. Access entities, cameras and
task-specific managers through `batch.groups[i].env`. Callbacks that assume one
physical scene need to select a child or run once per group.
