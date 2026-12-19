"""Wind tunnel models from procedural solids and the installed Genesis assets."""

from importlib.resources import files

import numpy as np
import trimesh
from scipy.spatial import cKDTree

# Textured OBJ, longest dimension in metres. The Genesis assets are y-up.
GENESIS_MESHES = {
    "airplane": ("Airplane/airplane.obj", 0.43),
    "dragon": ("dragon/dragon.obj", 0.32),
    "duck": ("duck/duck.obj", 0.265),
}


def genesis_mesh(model):
    """Center each OBJ at its bounding box midpoint and face it into the wind."""
    filename, size = GENESIS_MESHES[model]
    path = files("genesis").joinpath("assets", "meshes", filename)
    mesh = trimesh.load_mesh(str(path), process=False)
    x, y, z = (mesh.vertices - mesh.bounds.mean(0)).T
    # Dragon faces -x in the source. The duck and airplane face +z.
    axes = (x, -z, y) if model == "dragon" else (-z, -x, y)
    mesh.vertices = np.column_stack(axes) * (size / mesh.extents.max())
    return mesh


def model_parts(model):
    """Return procedural solids authored in millimetres, symmetric about y=0."""
    parts = []

    def add(mesh, color):
        mesh.apply_scale(0.001)
        mesh.visual.face_colors = trimesh.visual.color.hex_to_rgba(color)
        parts.append(mesh)

    def oval(center, radii, color):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.vertices = mesh.vertices * radii + center
        add(mesh, color)

    def hull(sections, color):
        # Loft convex bodywork through rounded transverse sections.
        t = np.arange(24) * np.pi / 12
        ring = np.stack([np.cos(t), np.sin(t)], 1)
        ring = np.sign(ring) * np.sqrt(np.abs(ring))
        vertices = []
        for x, w, bottom, top in sections:
            yz = ring * [w, (top - bottom) / 2] + [0, (top + bottom) / 2]
            vertices.extend(np.column_stack((np.full(len(t), x), yz)))
        add(trimesh.convex.convex_hull(np.array(vertices)), color)

    dark, glass, ivory, orange = "#202738", "#265776", "#f3f1dd", "#ff8141"
    if model == "car":
        red = "#f34b3f"
        hull([(-174, 47, -29, -6), (-135, 68, -34, 7), (85, 68, -34, 12), (168, 61, -29, 8)], red)
        hull([(-87, 57, 1, 5), (-22, 48, 1, 47), (68, 47, 1, 46), (129, 55, 1, 7)], glass)
        hull([(-26, 42, 43, 46), (0, 46, 42, 51), (68, 41, 43, 47)], red)
        oval((-172, 0, -21), (4, 32, 7), dark)
        for side in (-1, 1):
            oval((-166, side * 42, -7), (11, 13, 5), ivory)
            oval((166, side * 42, 0), (4, 15, 5), "#860d19")
            for x in (-108, 105):
                for radius, y, color in [(32, 63, dark), (20, 74, "#b9c9da"), (9, 76, dark)]:
                    wheel = trimesh.creation.cylinder(radius=radius, height=22 if radius == 32 else 4, sections=32)
                    wheel.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
                    add(wheel.apply_translation((x, y * side, -28)), color)
    elif model == "plane":
        hull([(-185, 4, -1, 7), (-143, 23, -20, 24), (15, 24, -23, 24), (182, 5, 5, 16)], ivory)
        oval((-82, 0, 20), (52, 19, 19), glass)
        for side in (-1, 1):
            for x, span, width, sweep, z, color in [(-25, 206, 104, 46, -6, ivory), (142, 79, 51, 23, 15, orange)]:
                vertices = []
                for fraction in (0, 1):
                    for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                        chord = width * (1 - 0.55 * fraction)
                        s = chord * np.cos(t)
                        vertices.append(
                            [
                                x + sweep * fraction + 0.5 * s,
                                side * span * fraction,
                                z + 12 * fraction - 0.09 * s + 0.10 * chord * np.sin(t),
                            ]
                        )
                add(trimesh.convex.convex_hull(np.array(vertices)), color)
        hull([(90, 4, 9, 12), (157, 4, 10, 77), (181, 3, 11, 77)], orange)
    elif model == "cow":
        oval((24, 0, 12), (116, 53, 66), ivory)
        oval((-66, 0, 37), (56, 44, 54), ivory)
        oval((-121, 0, 47), (50, 41, 49), ivory)
        oval((-158, 0, 26), (31, 42, 25), "#f2a09b")
        oval((54, 0, -42), (37, 24, 22), "#f2a09b")
        for side in (-1, 1):
            oval((-183, side * 16, 32), (6, 7, 5), dark)
            oval((-142, side * 35, 62), (9, 7, 9), dark)
            oval((-104, side * 48, 76), (17, 26, 10), dark)
            oval((-115, side * 23, 94), (8, 8, 18), "#f1cc88")
            for x in (-51, 99):
                oval((x, side * 28, -53), (16, 15, 61), ivory)
                oval((x - 3, side * 28, -105), (18, 16, 12), dark)
        oval((137, 0, -1), (8, 7, 57), ivory)
        oval((140, 0, -57), (10, 9, 18), dark)
        for part in parts[:3]:
            x, y, z = part.triangles_center.T * 1000
            spots = np.sin(x / 21 + np.cos(z / 13)) + np.cos(z / 22 + y**2 / 900)
            part.visual.face_colors[spots > 0.28] = trimesh.visual.color.hex_to_rgba(dark)
    else:
        raise ValueError(f"Unknown tunnel model {model}")
    return parts


def surface_samples(surface, dx, *, symmetric):
    """Thin surface samples to avoid redundant constraints within a grid cell."""
    points, faces = trimesh.sample.sample_surface(surface, 20000, seed=0)
    normals = surface.face_normals[faces]
    if symmetric:
        positive = points[:, 1] >= dx / 2
        points, normals = points[positive], normals[positive]
    tree = cKDTree(points)
    selected = []
    blocked = np.zeros(len(points), dtype=bool)
    for i, point in enumerate(points):
        if not blocked[i]:
            selected.append(i)
            blocked[tree.query_ball_point(point, dx)] = True

    if not symmetric:
        return points[selected], normals[selected]

    def mirror(a):
        return np.concatenate([a[selected], a[selected] * [1, -1, 1]])

    return mirror(points), mirror(normals)


def tunnel_model(model, dx):
    """Use the same geometry for airflow and replay, preserving the OBJ texture coordinates."""
    if model in GENESIS_MESHES:
        mesh = genesis_mesh(model)
        points, normals = surface_samples(mesh, dx, symmetric=False)
        visual = {
            "triangles": mesh.triangles,
            "uv": mesh.visual.uv[mesh.faces],
            "texture": np.asarray(mesh.visual.material.image.convert("RGB")),
        }
    else:
        parts = model_parts(model)
        points, normals = surface_samples(trimesh.boolean.union(parts, engine="manifold"), dx, symmetric=True)
        visual = {
            "triangles": np.concatenate([p.triangles for p in parts]),
            "colors": np.concatenate([p.visual.face_colors[:, :3] for p in parts]),
        }
    return points, normals, visual
