# Vibrating asset regions on Genesis links

Assign vibration to a triangle mesh or a patch within a mesh. The asset follows the pose
of a native Genesis link. Only selected vertices receive additional displacement.

## Try the examples

```bash
uv run python examples/recipes/physics/vibrating_asset.py --part snare --mode sphere -r
uv run python examples/recipes/physics/vibrating_asset.py --part crash --mode sphere -r
uv run python examples/recipes/physics/vibrating_asset.py --part snare --mode native -r
uv run python examples/recipes/physics/vibrating_asset.py --input path/to/asset.glb --node panel -r
```

By default, the recipe downloads `objects/instruments/drums/` (`drums.urdf`, `active.glb`, and
`instrument.json`) from the `Kashu7100/eden_assets` dataset via `eden.utils.assets.get_asset_path`.
Pass `-r` to save the normalized 48 kHz stereo WAV and NPZ trace (`force`, `q`, `stereo`, `frequency`),
`-v` to open the Genesis viewer, or `-c` to run on CPU.

| Part | Mode | Interaction |
| --- | --- | --- |
| `snare` / `kick` / `highTom` / `midTom` / `floorTom` | `sphere` | Two-way 48 kHz Hertz contact between the moving sphere and tensioned drumhead. |
| `crash` / `ride` / `hat` | `sphere` | Two-way 48 kHz Hertz contact against a center-pinned bending cymbal plate. |
| Any part (or `--input` GLB) | `native` | Genesis solves the rigid collision; `AcousticCoupler.contacts()` drives the modal surface. |

Each preset uses a 0.5 ms rigid step (`24` samples per step at 48 kHz), a 12 mm sphere, and zero
gravity. Pass `--input <asset.glb> --node <wildcard>` to run the same coupling loop on any custom
triangle asset.

## Select a region on your asset

```python
from eden.engine.couplers import AcousticCoupler
from eden.engine.solvers.vibration import Asset, Region

asset = Asset("drum.glb")
print(list(asset.parts))
head, = asset.select(Region(node="batter", tension=2400, density=0.35, count=48))
print(head.frequency[:5])
```

Use triangle files supported by trimesh, such as GLB, OBJ or STL. The loader bakes the scene hierarchy (fixing winding if a node carries a reflection), then
applies a scalar `scale` and an optional orientation-preserving 4 by 4 `transform` into the
**authored link frame**. Coincident UV-seam vertices are welded within a relative spatial
tolerance so transform rounding does not create internal pinned edges. Supply lengths in metres.
Match the collision proxy to this frame. Choose a mesh with consistent outward winding, no
degenerate triangles and sufficient interior vertices.
The API also works for curved surfaces. The recipe's built-in drum-kit parts assume the
authored node names, scale, placement and normals from `instrument.json`. Use the Python API
for other assets.

Combine filters by intersection. Node and material use case-sensitive shell wildcards. Masks
use the original indices on each loaded node, before welding coincident positions. For example,
on the steel plate asset the following selects the right half.

```python
plate_asset = Asset("plate.glb")
panel = plate_asset.parts["panel"]
right = panel.vertices[:, 0] >= 0
patch, = plate_asset.select(Region(node="panel", vertices=right, rigidity=64, density=5))
```

- `vertices` requires all three vertices of a face. `faces` accepts one boolean per face.
  `bounds=((xmin, ymin, zmin), (xmax, ymax, zmax))` selects by triangle centroid.
- `material="Brass*"` matches imported material names. Vertex colors alone have no material name.
- By default, the perimeter is fixed, including holes. A boolean vertex mask in `pins` replaces
  this rule. Pin shared edges if neighboring faces should stay rigid.
- Specify tension in N/m, flexural rigidity in N m, or both, and areal density in kg/m²—or pass
  a `SheetMaterial` (e.g. `"brass_cuzn37"`, `"bronze_b20"`, `"bronze_b8"`, `"steel"`, `"aluminum"`,
  `"titanium"`, `"spruce"`, or `SheetMaterial.cu_zn(0.625)`) with `thickness` in metres for metal/wood
  plates, or a `MembraneMaterial` (e.g. `"mylar_coated"`, `"mylar_clear"`, `"mylar_2ply"`, `"calfskin"`)
  with `tension` in N/m for drumheads with viscoelastic damping, nonlinear pitch glide, and optional
  snare-wire radiation.
  Each matching node gives an independent patch. Choose disjoint patches to avoid duplicating loads.

## Choose one coupling path per contact pair

Bind after the scene is built. Use one binding per patch and environment. Keep `dt * 48000`
integral and set `substeps=1` for native contact sampling.

```python
import numpy as np

binding = AcousticCoupler(head, body.links[0], env=0)
blocks = []
for _ in range(2000):
    scene.step()
    block = binding.contacts(other=ball, tolerance=0.003)
    blocks.append(block.acceleration)

stereo = head.listen(np.vstack(blocks))
xyz = binding.world_vertices(asset.parts["batter"].vertices)
```

Here `body` and `ball` are native entities and `asset` is the drum asset above.
The binding reads forces on the correct side of the link, transforms them into local coordinates
and projects the normal component onto nearby triangles. The solver already handled the rigid
impulse. This path is one-way and ignores contacts farther than the tolerance in metres.

For **two-way** interaction, disable Genesis collision between the tip and target, for example
using disjoint collision masks. Replace the loop body with the following.

```python
block = binding.sphere(ball.links[0], radius=0.017)
scene.step()
blocks.append(block.acceleration)
```

The sphere center can be offset in the tip link's authored frame with `offset=(x, y, z)`.
At each rigid step the adapter projects the tip onto the rest surface using a cached BVH
query (handling smooth outward normals across curved interior edges and vertices) and predicts
relative normal motion using both links' linear and angular velocities plus their linear mass
compliance. Each audio sample solves a repulsive Hertz contact including modal displacement
and velocity. The averaged force and its opposite are applied at one world point, giving both
links the corresponding moments. Use small rigid steps relative to the impact duration. This
split update handles one tip on the outward face of a patch. It omits friction and continuous
collision detection. Call `binding.reset()` when resetting its environment.

## Scope and cost

The surface uses lumped mass, a triangular stiffness operator and a squared Laplacian for
approximate bending. Closed surfaces discard the constant mode. This models small normal
motion and omits volumetric elasticity, tangential deformation and inertial coupling from
large rotations. The modal solve and contact adapter run on CPU, including synchronization
with GPU links. Use a decimated simulation mesh for large assets. Microphones are fixed in
the link frame and receive delayed monopole contributions. Room acoustics, scattering,
cavity feedback and Doppler shifts are outside this example.
