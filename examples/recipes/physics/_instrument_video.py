"""Headless orthographic rendering of the deformed GLB meshes with a CPU depth buffer."""

import subprocess
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import trimesh as tm
from numba import njit
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING or __package__:
    from examples.recipes.physics._instrument_assets import deformation
else:
    from _instrument_assets import deformation

FPS = 50
PAPER = "#F5EFDF"
MUTED = "#A0B1BC"
MINT = "#81E5C2"
AMBER = "#FFC56D"


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def encode(path, images):
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(path.with_suffix(".wav")),
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        str(path.with_suffix(".mp4")),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        with proc.stdin as stream:
            for frame in images:
                stream.write(frame.tobytes())
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)


@njit
def raster(image, depth, vertices, faces, colors):
    for a, b, c in faces:
        x, y, z = vertices[a]
        u, v, w = vertices[b]
        r, s, t = vertices[c]
        det = (u - x) * (s - y) - (v - y) * (r - x)
        if abs(det) < 1.0e-9:
            continue
        for j in range(max(0, int(min(y, v, s))), min(len(image), int(max(y, v, s)) + 1)):
            for i in range(max(0, int(min(x, u, r))), min(image.shape[1], int(max(x, u, r)) + 1)):
                beta = ((i - x) * (s - y) - (j - y) * (r - x)) / det
                gamma = ((j - y) * (u - x) - (i - x) * (v - y)) / det
                alpha = 1 - beta - gamma
                if min(alpha, beta, gamma) < -1.0e-7:
                    continue
                h = alpha * z + beta * w + gamma * t
                if h > depth[j, i]:
                    depth[j, i] = h
                    for k in range(3):
                        image[j, i, k] = alpha * colors[a, k] + beta * colors[b, k] + gamma * colors[c, k]


def frames(path, modes):
    case = path.name
    drum = case == "drum"
    with np.load(path.with_suffix(".npz")) as trace:
        data = dict(trace)
    scene = tm.load_scene(path.with_suffix(".glb"), process=False)
    parts = scene.geometry
    surfaces, peak, gain = deformation(parts, modes, data)
    total = len(data["q"])
    origin, scale = {"drum": ([0, 0, -0.073], 2060), "harp": ([0, 0.331, 0], 1160), "guitar": ([0, 0.215, 0], 1180)}[
        case
    ]
    vertices = []
    colors = []
    spans = {}
    faces = []
    start = 0
    for name, part in parts.items():
        vertices.append(part.vertices)
        colors.append(part.visual.vertex_colors[:, :3].astype(float))
        faces.append(part.faces + start)
        spans[name] = slice(start, start + len(part.vertices))
        start += len(part.vertices)
    rest = np.vstack(vertices)
    base = np.vstack(colors)
    faces = np.vstack(faces)
    normals = np.vstack([part.vertex_normals for part in parts.values()])
    y, x = np.ogrid[:1080, :1920]
    glow = np.exp(-(((x - 700) / 720) ** 2) - ((y - 505) / 400) ** 2)
    bg = np.asarray([13, 21, 32] + glow[:, :, None] * [31, 44, 51], dtype=np.uint8)
    bg[:, 1400:] = [18, 30, 43]
    sound = np.max(abs(data["stereo"]), axis=1)
    sound_peak = float(sound.max())
    wave = (
        np.maximum.reduceat(sound, np.linspace(0, len(sound), 1661, dtype=int)[:-1]) / sound_peak
        if sound_peak > 1e-8
        else np.zeros(1660)
    )
    title = {"drum": "Double-headed drum", "harp": "Eight-string harp", "guitar": "Acoustic guitar"}[case]
    for i, index in enumerate(data["indices"]):
        canvas = bg.copy()
        depth = np.full(bg.shape[:2], -np.inf)
        pos = rest.copy()
        color = base.copy()
        for name, motion in surfaces.items():
            u = motion[i]
            span = spans[name]
            pos[span, 2] += u * gain * (-1 if name == "resonant" else 1)
            weight = abs(u[:, None] / peak) ** 0.42
            color[span] += weight * (np.where(u[:, None] > 0, [255, 95, 24], [0, 197, 219]) - color[span])
            mesh = parts[name]
            mesh.vertices = pos[span].copy()
            normals[span] = mesh.vertex_normals
        if drum:
            point = data["points"][int(i >= total // 2)]
            pos[spans["stick"]] += np.r_[point, data["height"][index]]
        else:
            for j, shape in enumerate(data["shape"][i]):
                part = spans[f"string{j}"]
                pos[part, ::2] += np.repeat(shape.T, 8, axis=0) * 4
                color[part] = [255, 250, 201] if abs(shape).max() < 0.0001 else [95, 255, 236]
        angle = 0.22 + 0.15 * np.sin(i / total * 2 * np.pi)
        elevation = 0.73 if drum else 0.94
        right = np.array([np.sin(angle), np.cos(angle), 0.0])
        view = np.array([right[1] * np.cos(elevation), -right[0] * np.cos(elevation), np.sin(elevation)])
        camera = np.stack([right, np.cross(right, view), view], axis=1)
        projected = (pos - origin) @ camera * scale + [695, 530, 0]
        n = normals @ camera
        diffuse = np.maximum(0, n @ [-0.39, -0.56, 0.73])
        specular = np.maximum(0, n @ [-0.21, -0.30, 0.93]) ** 35
        shaded = color * (0.53 + 0.57 * diffuse[:, None]) + specular[:, None] * 58
        raster(canvas, depth, projected, faces, np.clip(shaded, 0, 255))
        if drum:
            # A second camera looks directly at the lower head.
            lower = spans["resonant"]
            raster(
                canvas, depth, pos[lower] * [1010, 1010, -1010] + [1660, 407, 0], parts["resonant"].faces, color[lower]
            )
        image = Image.fromarray(canvas)
        draw = ImageDraw.Draw(image)

        def label(x, y, text, size=27, ink=PAPER, canvas_draw=draw):
            canvas_draw.text((x, y), text, font=font(size), fill=ink, anchor="lm")

        label(92, 65, "EDEN    /    VIBRATION + ACOUSTICS", 24, MINT)
        label(90, 128, title, 56)
        label(1450, 73, f"{i / 50:.2f} s    /    48 kHz stereo", 26, MUTED)
        if drum:
            label(1450, 165, "Resonant head", 36)
            label(1450, 632, "Center strike" if i < total // 2 else "Off-center strike", 32, AMBER)
            f = data["force"][i * 960 : (i + 1) * 960]
            label(1450, 692, f"Peak force    {abs(f).max():.2f} N")
        else:
            label(1450, 178, "Bridge forces", 34)
            force = abs(data["force"][i * 960 : (i + 1) * 960]).max(0)
            for j, val in enumerate(force):
                top = 250 + j * 54
                label(1450, top, f"{j + 1}", 25, MUTED)
                draw.rounded_rectangle((1498, top - 7, 1840, top + 7), 7, fill="#304256")
                draw.rounded_rectangle((1498, top - 7, 1499 + 340 * min(1, val / 3) ** 0.45, top + 7), 7, fill=MINT)
            label(1450, 705, "Strings    4x motion", 25, AMBER)
        label(1450, 777, f"Surface    {gain:.1f}x motion", 25, MUTED)
        label(1450, 837, f"Air    {abs(data['internal'][index]):.3f} Pa", 27)
        draw.rectangle((0, 910, 1919, 1079), fill="#0d1520")
        col = int(1660 * (i + 1) / total)
        for k, a in enumerate(wave):
            h = 1 + 54 * a**0.56
            draw.line((130 + k, 990 - h, 130 + k, 990 + h), fill=MINT if k < col else "#41596A")
        draw.line((130 + col, 928, 130 + col, 1052), fill=AMBER, width=3)
        yield image


def render(path, modes):
    encode(path, frames(path, modes))
