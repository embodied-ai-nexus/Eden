# 3D instruments, soundboards and cavities

Simulate vibrating 3D instruments (`drums`, `guitar`, and `bass` from `Kashu7100/eden_assets`)
alongside FEM soundboards, membranes, and acoustic air cavities with synchronized 48 kHz stereo audio.

## Play three 3D instruments

```bash
uv run python examples/recipes/physics/instruments.py --case drums -r
uv run python examples/recipes/physics/instruments.py --case guitar -r
uv run python examples/recipes/physics/instruments.py --case bass -r
```

The recipe fetches the authored 3D instrument assets under `objects/instruments/` in
`Kashu7100/eden_assets` via `eden.utils.assets.get_asset_path`:

- **`drums`**: loads `drums.urdf`, `active.glb`, and `instrument.json`, binds all eight percussion
  surfaces (`kick`, `snare`, `highTom`, `midTom`, `floorTom`, `ride`, `crash`, `hat`) to the kit link
  with `AcousticCoupler`, strikes each patch with a moving sphere, and mixes stereo audio. Drumheads
  default to coated PET Mylar (`--head-material mylar_coated`; presets `mylar_coated`, `mylar_clear`,
  `mylar_2ply`, `calfskin`) with nonlinear tension pitch glide, maple-shell warmth, and snare-wire
  coupling on the snare; cymbals default to CuZn37 yellow brass (`--cymbal-material brass_cuzn37`) and
  can be switched to any `SheetMaterial` preset (`bronze_b20`, `bronze_b8`, `steel`, `titanium`,
  `aluminum`) or any custom Cu-Zn alloy via `--cu-fraction 0.625`. Pass `-v` to inspect the kit in the
  Genesis viewer.
- **`guitar` / `bass`**: loads the authored string parameters and `link_to_string` frames from
  `instrument.json`, sweeps a spherical pick across each string with `VibrationSolver.advance(..., trace_stride=12)`,
  reports bridge forces and link-frame pick reactions, and renders 48 kHz stereo audio via `render_bridge`.
- Pass `-r` to write the normalized 48 kHz stereo WAV under `renders/instruments/`.

For live mouse interaction (click/drag to strike drums or strum strings, right-drag to orbit,
`M`/`H` to swap cymbal/drumhead materials live, with low-latency `ffplay`/`aplay` stereo audio):

```bash
uv run python examples/recipes/physics/interactive_instruments.py --case drums
uv run python examples/recipes/physics/interactive_instruments.py --case guitar
uv run python examples/recipes/physics/interactive_instruments.py --case bass
```

## Drive a surface from Python

```python
import numpy as np

from eden.engine.solvers.vibration import Cavity, drumhead, render_body, solve_modes, write_wav

modes = solve_modes(drumhead(tension=2400), Cavity(volume=0.014, port_area=0.002, neck_length=0.04))
force = np.zeros((48000, 1))
force[:73, 0] = -3 * np.sin(np.linspace(0, np.pi, 73))
response = render_body(modes, [[0.10, 0]], force, damping=0.006)
write_wav("strike.wav", response.stereo)
```

Coordinates are in metres from the center. Use `soundboard()` for a clamped orthotropic plate with
bicubic Hermite elements, `drumhead()` for a tensioned membrane with linear triangles and a fixed rim,
or `mesh_plate()` for a planar triangulated polygon with an optional soundhole.
Omit the cavity for a free rear surface or set `port_area=0` for a sealed box. The cavity stores energy
in proportion to the square of total volume change, including the port's air slug. The coupled
eigenproblem includes pressure feedback on the surface and inertia of the slug.

The default reduction retains up to 72 modes. Each damped mode advances exactly under a constant
force per 48 kHz sample. Append silence to capture ringdown and propagation delay. A baffled
Rayleigh integral and a rear port monopole 12 cm behind the center feed two virtual microphones.
The pressure model is approximate. There is no exterior scattering, room response or radiation loading.

This is a small-motion model with prescribed strikes and one-way string input. The cavity assumes
spatially uniform pressure, most accurate below the first internal standing wave. Refine the mesh
and raise the mode count to check convergence for high notes. Dense assembly and full audio-rate
modal storage target short clips.

For custom time stepping, `eden.engine.solvers.vibration.modal_transition(frequency, damping)`
returns the coefficients `(a, b, c, d, g)` for mass-normalized modes. Supply frequencies in Hz
and a damping ratio between zero and one. For a held modal force `f`, advance one 48 kHz sample
with the simultaneous update `q, v = a*q + b*v + g*f, c*q + d*v + b*f`.

### Nonlinear stick contact

```python
from eden.engine.solvers.vibration import Cavity, drumhead, render_body, solve_modes, strike

modes = solve_modes(drumhead(), Cavity(0.013, 0), rear=drumhead(tension=1700), depth=0.15, count=120)
point = [0.095, 0.0]
hit = strike(modes, point, 48000, speed=1.0, mass=0.004)
response = render_body(modes, [point], hit.force[:, None])
lower_center = response.coordinates @ modes.rear.at([[0, 0]])[0]
```

The tip is a free effective mass moving along the surface normal. Its repulsive Hertz force
depends on the evolving overlap to the power 3/2 and a rate loss. Each 48 kHz step solves
one scalar equation for the endpoint overlap using the exact modal response to a held force.
The stick receives the opposite impulse. Use the same damping for contact and audio replay.
The strike starts from rest with the given incident speed. Gravity,
rotation, tangential friction and hand forces are omitted.
