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
velocities in SI units, triangle indices and a floor contact flag. JSON
includes the reference values and signed differences. Use `--steps 10` for
a short release test. One sample spans two 2.5 ms physics steps.

## Reading the comparison

The following measurements come from one double-precision run per case on
Babel and published STRING results at commit `6f8f6c6`. The STRING checkout
lacked the folded OBJ and build files for a new run. These are reference
observations. The tests check measurement logic independently of the
observed trajectories.

| Experiment | Eden | STRING |
| --- | --- | --- |
| [Unclipped E1 airplane](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s5/ledger.md#L7-L18) | Glide ratio 0.890 | 0.809 |
| [V5 square card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | Release 0.6989, net pitch −11.8°, transient | 0.8827, +276°, tumble |
| [V5 wide card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L189-L201) | Release 0.6870, net pitch −14.0°, transient | 0.8388, +17.4°, flutter |
| [V6(a) landing](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | First force at 0.5375 s, maximum penetration 0.59 mm | First pair at 0.56372 s, no reported penetration |

### Launch

The [E1 release](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/app/config/aero/launch_e1.json) starts 0.9375 m above
the floor with the nose up 5° and velocity (2.789, 0, 0.244) m/s. A tapered
shell approximates the [folded plane](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/asset/aero/plane_a4.json) with a
20 mm keel, 297 mm length, 174.54 mm span and 4.9896 g mass. It omits the
separate paper layers and has a different mass distribution. The plane uses
split coupling because the strong iteration failed to converge at launch.

The plane pitches up, stalls and moves back. Its 0.695 m net horizontal
displacement divided by 0.780 m of height loss gives the glide ratio.
The run ends when the first vertex crosses the floor at 1.6525 s or after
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

The regime comparison ends at 0.5 s. The wide card continues to 0.8 s,
reported separately under `extended`. By then the wide card flutters with
three pitch turns and three drift reversals. STRING also observed different regimes
across runs. Both Eden releases are slower than STRING's. In a preliminary
run with 12.5 mm cells and a wider box the ratios were 0.5582 and 0.5713.
The default 6.25 mm cells improve agreement, but the change in box size
and sparse shell sampling preclude a grid convergence claim.

### Landing and numerical limits

A horizontal 297 × 210 mm sheet of 80 g/m² paper falls 200 mm onto a
Mochi plane. The first nonzero contact force occurs about 26 ms before
STRING's first reported floor pair. Those events use different contact
criteria. The lower air wall sits one 30 mm cell below the contact plane
to accommodate penetration. The other five faces are open. This case
measures contact timing and minimum vertex clearance only. It does not
test STRING's air leakage or pressure plateau criteria.

All flights use open grids. The plane uses 37.5 mm cells. The cards and
landing use [strong coupling](aero-strong.md) with a 0.002 m/s tolerance.
The 1 mm effective shells preserve mass. For flat paper the modulus scales
with the cube of the original-to-effective thickness ratio to preserve
nominal bending stiffness, changing in-plane stiffness. The folded proxy
uses 5 MPa. These approximations and the uniform grid limit quantitative
agreement with STRING.
