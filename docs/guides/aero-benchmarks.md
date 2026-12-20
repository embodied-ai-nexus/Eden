# Paper flight and landing benchmarks

Run the four Mochi shells in initially still air. Each movie shows the
deforming mesh, a side view of its centre of mass and a trace of the measured
motion. The camera follows the falling cards and the airplane. The landing
camera stays fixed on the floor.

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case all --video
```

Choose `plane`, `card`, `flutter` or `landing` for a single run. The default
is `card`. Use `--record` on a compute node and `--replay` with the same case
and output directory on a machine with FFmpeg and libx264. The default
directory is `renders/aero`. The NPZ contains times, vertex positions and
velocities in SI units, triangle indices and a floor contact flag. The `sweeps` and `residuals`
arrays store iteration counts and maximum interface errors (m/s) for
each physics step, starting with the first step after release. JSON
includes the reference values and signed differences. Use `--steps 10` for
a short release test. One sample spans 5 ms. The cards take four 1.25 ms steps per sample.
The airplane and landing take two 2.5 ms steps. All cases save positions
and velocities every 2.5 ms, including the initial state.

## Reading the comparison

The following measurements come from one double-precision run per case on
Babel and published STRING results at commit `6f8f6c6`. The STRING checkout
lacked the folded OBJ and build files for a new run. These are reference
observations. The tests check measurement logic independently of the
observed trajectories.

| Experiment | Eden | STRING |
| --- | --- | --- |
| [Unclipped E1 airplane](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s5/ledger.md#L7-L18) | Glide ratio 0.981 | 0.809 |
| [V5 square card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | Release 0.8438, net pitch +5.4°, flutter | 0.8827, +276°, tumble |
| [V5 wide card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L189-L201) | Release 0.8689, net pitch +23.7°, flutter | 0.8388, +17.4°, flutter |
| [V6(a) landing](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | First force at 0.5675 s, minimum clearance +0.106 mm | First pair at 0.56372 s, no reported penetration |

### Launch

The [E1 release](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/app/config/aero/launch_e1.json) starts 0.9375 m above
the floor with the nose up 5° and velocity (2.789, 0, 0.244) m/s. A tapered
shell approximates the [folded plane](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/asset/aero/plane_a4.json) with a
20 mm keel, 297 mm length, 174.54 mm span and 4.9896 g mass. It omits the
separate paper layers and has a different mass distribution. The tapered mesh uses fewer
vertices near the nose to separate the air samples. Its two wings share a
keel and have mirrored triangles. This allows strong coupling from launch
to floor crossing without relaxing the 0.002 m/s convergence criterion.

The plane pitches up, stalls and moves back. Its 0.801 m net horizontal
displacement divided by 0.817 m of height loss gives the glide ratio.
The run ends when the first vertex crosses the floor at 1.3025 s or after
3 s. STRING's [flight metric](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/plane/check_glide.py) uses a contact
margin. Both glide ratios fall short of its target of 3.

### Card motion

Both cards start at rest at 1.5 m, pitched −10°, with a 50 mm chord,
a 50 or 125 mm span and 200 g/m² areal mass. The [V5 analysis](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/aero_v6.py#L503-L551)
divides downward centre speed at 50 ms by free-fall speed. At 5 ms intervals
we unwrap the pitch of the chord between the two edge centroids. An absolute
net turn of at least 180° counts as tumbling. Otherwise flutter requires
two pitch reversals exceeding 2° and at least one horizontal drift reversal
after excluding speeds at or below 0.01 m/s.

The comparison ends at 0.5 s. Both cards continue to 0.8 s, reported
separately under `extended`. The wide card meets the flutter criterion
in the first window. The square card also flutters and misses the
published tumble. STRING reports different outcomes across repeats.
Tightening the coupling tolerance from 0.002 to 0.0001 m/s
on Babel gave 0.8409 for the square and 0.8659 for the wide card.
Both still fluttered.

The cards use 0.25 mm stock at 800 kg/m³, Young's modulus 3.5 GPa and
Poisson ratio 0.3. Their triangles span 6.25 mm along the grid axes before
rotation. The previous 12.5 mm mesh and 6.25 mm air cells gave release
ratios of 0.6989 and 0.6870. The updated mesh, material, timestep and
3 mm cells reduce both errors, but neither ratio falls within STRING's
±0.005 band. Air resolution and vertex spacing interact because the air
solver enforces normal velocity at the vertices. A finer air grid
alone leaves more space between constraints. Treat these as discretization
studies. Grid convergence remains unverified.

### Landing and numerical limits

A level 297 × 210 mm sheet falls 200 mm onto a Mochi plane. Its 1 mm
effective shell preserves the 80 g/m² areal mass and nominal bending
stiffness of 0.1 mm paper, with lower in-plane stiffness. The lower air
wall is half a cell (15 mm) below the plane. Five faces are open.

Mochi's default interior triangle samples can miss a corner crossing the
floor. This case uses `boundary_element_type="vertex"`, which divides
each triangle's area equally among its corners. The contact ramp begins
at 0.15 mm with a 0.05 mm smoothing half-width. The first nonzero force
appears 3.78 ms after STRING's first reported floor pair. The events use
different criteria. The clearance is the minimum signed vertex height
across the full run. No post-step clamping is applied. This test does
not measure air leakage or the pressure plateau.

### Air window and coupling

All cases use [strong coupling](aero-strong.md). The airplane and landing
use Anderson mixing with eight previous loads. The cards use Aitken
relaxation. Each step must converge within 180 sweeps. The summary
reports the worst residual and maximum sweep count over the run.

The airplane (10 mm cells) and cards fly in initially still air with
open boundaries. A moving window follows the shell in whole-cell
increments. It preserves overlapping face velocities in world space,
fills new cells with still air and projects the result to restore
incompressibility. The finite window discards the distant wake. The
landing grid stays fixed. These differences from STRING's adaptive
air discretization limit quantitative agreement.
