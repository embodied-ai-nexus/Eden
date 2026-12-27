# Vibrating strings and bridge audio

Pluck a string with a Genesis link and hear the force at its fixed end.
The audio comes from two transverse components of the string tension.
There is no note trigger, synthesizer or sample library.

For runnable 3D examples combining strings, soundboards and native Genesis rigid bodies, see
[Vibrating asset regions on Genesis links](vibration-regions.md) (`examples/recipes/physics/vibrating_asset.py`)
and [3D instruments, soundboards and cavities](resonance.md) (`examples/recipes/physics/instruments.py`).

## Drive a string bank from a scene

The solver accelerates string integration with Quadrants (`@qd.kernel`) on both CUDA and CPU
(reusing the Quadrants runtime initialized by `eden.init()` / `genesis.init()`, with no Triton
dependency) and falls back cleanly to a pure-PyTorch reference path when Quadrants is not active
on the solver's device. Construct the bank after building the scene.
The following example assumes one environment and a 2 ms step. The tip offset is in the authored
link frame (`relative=True`). For a different step size, choose an integer number of samples per
step so the audio clock stays aligned.

```python
from eden.engine.solvers.vibration import LinkTip, String, VibrationSolver

bank = VibrationSolver([String(220), String(330, origin=(0, 0.042, 0))], device=gs.device)
tip = LinkTip(robot.get_link("pick"), radius=0.009, offset=(0, 0, -0.058))
before = tip.center()
scene.step()
force = bank.advance(96, start=before, end=tip.center(), radius=tip.radius)
```

`advance` returns a float32 tensor with shape
`(batch, samples, strings, 2)`. Concatenate blocks along the sample axis
and pass one environment's NumPy array to
`eden.engine.solvers.vibration.render_bridge`, then call `write_wav`.
Filtering the full recording preserves filter history. The stereo pickup
mixes Z with 0.35 times Y, pans by string order, filters between 35 and
8500 Hz and normalizes once at WAV export. Use the raw forces for
comparisons across takes. The mix does not predict sound pressure.

Use one solver per bank, with `batch` matching the scene. Set the same
local anchors in all environments. After resetting environments, call
`bank.reset(envs)` for the same indices and sample fresh start poses.
Keep the audio and motion clocks in the caller. No global Genesis hooks
or scene modifications are installed.

## Record string motion and pick reaction

To sample the displacement field during a step, replace the `advance` call above with

```python
trace = bank.advance(96, start=before, end=tip.center(), radius=tip.radius, trace_stride=12)
force = trace.bridge
offsets = trace.displacement  # (batch, 8, strings, 2, intervals + 1), metres
pick_force = trace.reaction.sum(dim=2).mean(dim=1)  # (batch, 2), newtons
```

Choose a positive stride that divides the block length. The first frame follows
one stride and the last captures the final state. Both pinned endpoints are
included. Each frame stores Y and Z offsets from the resting string.

The transverse reaction on the pick includes friction. `trace.normal_load`
reports the summed compressive load on interior nodes in newtons, with shape
`(batch, samples, strings)`. Both forces are averaged over the substeps of each
audio sample. The caller decides whether to apply feedback to the link.
Omit `trace_stride` to skip the extra outputs and return just the bridge tensor.

## Numerical model and limits

Each string lies along X. Its tension is linear density times the square
of twice the speaking length times the nominal frequency. The solver uses
a small-deflection stiff-string equation in each transverse direction.
Second differences give the tension force, repeated second differences
give bending, and velocity and velocity curvature model frequency-dependent
loss. Pinned endpoints have zero displacement and bending moment.
Symplectic Euler runs at 144 kHz by default. The stability check includes
the highest discrete bending and tension frequencies and contact spring.
Increase `oversample` if the step is too large. Higher bending stiffness
can move partials away from integer multiples of the nominal pitch.

On GPU, one warp per string holds the string state in on-chip shared memory across all audio
substeps; on CPU, one LLVM-compiled thread per string runs across environments and strings. The
spherical tip's centre moves linearly between successive poses. Contact uses a unilateral
distributed spring (`stiffness` in N/m², `damping` in N·s/m² per metre of string
length so forces stay independent of `intervals`) and semi-implicit regularized
Coulomb friction at nodes to avoid stick-slip chatter. On CUDA, `advance` skips
the host-syncing finiteness check on tip positions by default so stepping stays
asynchronous and CUDA-graph compatible (pass `check_finite=True` to enable it).
Keep the node spacing smaller than the pick diameter and resolve the tip trajectory.
A coarse grid can miss contact. The pick has prescribed motion, with no automatic
reaction on the robot. Strings have fixed tension and do not interact with
one another. Longitudinal motion, a resonant soundboard, the air cavity and
microphone radiation are outside this model.

The design follows the separation between vibration and acoustic rendering
in [STRING's harp example](https://github.com/ExcitedButter/String/blob/ed8d6f8c0fc610da7dc59f6700e1335e4e1eefd9/String_World/FEM/README.md#playing-the-harp).
