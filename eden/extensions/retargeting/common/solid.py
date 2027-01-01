"""Build a closed collision surface for an open scan."""

from __future__ import annotations

import os

import igl
import numpy as np
import trimesh


def watertight_solid(mesh: trimesh.Trimesh, voxel: float, cache: bool = True) -> trimesh.Trimesh:
    """A closed surface around the solid an open or fragmented scan stands for.

    Space within ``voxel`` of the scan is a shell (a single-sheet wall gets that thickness); free space reachable
    from outside the bounding box without crossing the shell is outside, so the cavity of an open bin stays free
    space, while space the shell encloses (the inside of a closed box) is solid. The surface is the zero level of
    ``distance - voxel`` over outside and shell space and ``-distance`` inside, extracted by marching cubes on a grid
    of spacing ``voxel``: closed, and ``voxel`` outside the scanned surface. The result is cached by mesh content.
    """
    import hashlib

    from scipy import ndimage

    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    key = hashlib.sha1(vertices.tobytes() + faces.tobytes() + np.float64(voxel).tobytes()).hexdigest()[:20]
    path = None
    if cache:
        from eden.utils.misc import get_cache_dir

        folder = get_cache_dir("otretarget", "watertight")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{key}.npz")
        if os.path.exists(path):
            data = np.load(path)
            return trimesh.Trimesh(data["vertices"], data["faces"], process=False)
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:  # pragma: no cover - exercised only without the optional dependency
        raise ImportError(
            "watertight_solid extracts the closed surface with scikit-image: install it with `pip install "
            "scikit-image` (the `surface-retargeter` or `ot-retargeter` extra of Eden)."
        ) from exc
    pad = 4.0 * voxel
    lo = vertices.min(axis=0) - pad
    shape = np.ceil((vertices.max(axis=0) + pad - lo) / voxel).astype(int) + 1
    axes = [lo[k] + voxel * np.arange(shape[k]) for k in range(3)]
    tree = igl.AABB()
    tree.init(vertices, faces)
    # Slab by slab along x: the full node array of a 1.7 m lamp at 4 mm is 12 M points (300 MB in float64).
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), axis=-1).reshape(-1, 2)
    distance = np.empty(shape, dtype=np.float32)
    for i, x in enumerate(axes[0]):
        slab = np.concatenate([np.full((len(yz), 1), x), yz], axis=1)
        distance[i] = np.sqrt(tree.squared_distance(vertices, faces, slab)[0]).reshape(shape[1], shape[2])
    free = distance >= voxel
    labels, _ = ndimage.label(free)
    rim = np.concatenate([labels[[0, -1]].ravel(), labels[:, [0, -1]].ravel(), labels[:, :, [0, -1]].ravel()])
    outside = np.isin(labels, np.unique(rim[rim > 0]))
    field = np.where(outside | ~free, distance - voxel, -distance)
    verts, tris, _, _ = marching_cubes(field, level=0.0, spacing=(voxel, voxel, voxel))
    solid = trimesh.Trimesh(verts + lo, tris, process=True)
    solid.fix_normals()
    # Closed means no boundary edge: every edge on an even number of faces. Marching cubes puts an edge on four
    # faces where two cells touch only along it, which ``is_watertight`` (exactly two) refuses but which encloses.
    _, uses = np.unique(np.sort(solid.edges, axis=1), axis=0, return_counts=True)
    if (uses % 2).any():
        raise RuntimeError(
            f"watertight_solid: the extracted surface of a {len(faces)}-face mesh has {int((uses % 2).sum())} boundary "
            f"edges at voxel={voxel}; a surface strictly inside the grid has none -- report the mesh."
        )
    if path is not None:
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, vertices=solid.vertices, faces=solid.faces)
        os.replace(tmp, path)
    return solid
