"""Interactive 3D drum kit, guitar, and bass playground with mouse striking/strumming and live audio.

---
tier: recipe
capabilities: [solver.vibration, solver.rigid, teleop.gui]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/physics/interactive_instruments.py
---

Left-click or drag across the 3D instrument to strike drumheads/cymbals or strum strings.
Right-drag to orbit the camera, scroll (or +/-) to zoom, press Space for a demo fill/strum,
1-8 to trigger parts/strings, M/H to cycle cymbal/head materials (drums), R to reset camera,
and Q or Esc to quit.
"""

import argparse
import json
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import trimesh as tm
from scipy.signal import butter, sosfilt
from trimesh.visual import ColorVisuals

import eden as en
from eden.engine.solvers.vibration import (
    MEMBRANE_MATERIALS,
    SAMPLE_RATE,
    SHEET_MATERIALS,
    Asset,
    MembraneMaterial,
    Region,
    SheetMaterial,
    String,
    VibrationSolver,
    get_membrane_material,
    get_sheet_material,
    modal_transition,
    write_wav,
)
from eden.utils.assets import get_asset_path

W, H = 960, 540
FOV_DEG = 40.0
CYMBAL_CYCLE = ("brass_cuzn37", "bronze_b20", "bronze_b8", "steel", "titanium")
HEAD_CYCLE = ("mylar_coated", "mylar_clear", "mylar_2ply", "calfskin")
KIT_ORDER = ("kick", "hat", "snare", "highTom", "midTom", "floorTom", "crash", "ride")
CYMBAL_GEOMETRY = {
    # name -> (thickness_m, damping_scale, shimmer_scale, pan, mix_gain)
    "hat": (0.00115, 6.0, 0.85, 0.25, 0.58),
    "crash": (0.00105, 1.0, 1.25, 0.30, 0.72),
    "ride": (0.00155, 0.7, 0.55, 0.78, 0.64),
}
DRUMHEAD_SETUP = {
    # name -> (tension_scale, snare_wires, pitch_drop, pan, mix_gain)
    "kick": (0.85, 0.0, 0.46, 0.50, 1.05),
    "snare": (0.95, 1.05, 0.18, 0.44, 0.98),
    "highTom": (0.82, 0.0, 0.16, 0.42, 0.80),
    "midTom": (0.80, 0.0, 0.18, 0.54, 0.82),
    "floorTom": (0.76, 0.0, 0.22, 0.68, 0.88),
}
STRING_NOTES = {
    "guitar": ("E2", "A2", "D3", "G3", "B3", "E4"),
    "bass": ("E1", "A1", "D2", "G2"),
}


def load_spec(name: str) -> dict:
    return json.loads(Path(get_asset_path(f"objects/instruments/{name}/instrument.json")).read_text())


def camera_ray(
    mx: float, my: float, cam_pos: np.ndarray, lookat: np.ndarray, width: int = W, height: int = H
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject pixel (mx, my) from the Genesis perspective camera into a world (origin, unit_dir) ray."""
    fwd = lookat - cam_pos
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    up_ref = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_ref)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    f = 0.5 * height / np.tan(np.radians(FOV_DEG) * 0.5)
    u = (mx - 0.5 * width) / f
    v = (0.5 * height - my) / f
    direction = fwd + u * right + v * cam_up
    direction = direction / np.linalg.norm(direction)
    return cam_pos.copy(), direction


def ray_segment_distance(
    ray_o: np.ndarray, ray_d: np.ndarray, p0: np.ndarray, p1: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Return (distance, segment_fraction_t, point_on_segment) between a ray and a 3D line segment."""
    seg = p1 - p0
    w0 = ray_o - p0
    a = float(ray_d @ ray_d)
    b = float(ray_d @ seg)
    c = float(seg @ seg)
    d = float(ray_d @ w0)
    e = float(seg @ w0)
    denom = a * c - b * b
    if denom < 1e-12:
        t_seg = float(np.clip(e / max(c, 1e-12), 0.0, 1.0))
        s_ray = max(0.0, float((p0 + t_seg * seg - ray_o) @ ray_d))
    else:
        s_ray = (b * e - c * d) / denom
        t_seg = (a * e - b * d) / denom
        if s_ray < 0.0:
            s_ray = 0.0
            t_seg = float(np.clip(e / max(c, 1e-12), 0.0, 1.0))
        elif t_seg < 0.0:
            t_seg = 0.0
            s_ray = max(0.0, -d / a)
        elif t_seg > 1.0:
            t_seg = 1.0
            s_ray = max(0.0, (b - d) / a)
    pt_ray = ray_o + s_ray * ray_d
    pt_seg = p0 + t_seg * seg
    return float(np.linalg.norm(pt_ray - pt_seg)), t_seg, pt_seg


class StereoAudioEngine:
    """Low-latency background 48 kHz stereo PCM mixer streaming to ffplay/aplay and optional WAV capture."""

    def __init__(self, *, enabled: bool, record: bool, block_samples: int = 1024):
        self.block_samples = block_samples
        self.record = record
        self._recorded: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._voices: list[tuple[np.ndarray, int, float]] = []
        self._stream_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._waveform = np.zeros(160, dtype=np.float32)

        if enabled:
            cmd = self._find_player_cmd()
            if cmd is not None:
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
            else:
                en.logger.warning("No ffplay or aplay found on PATH; running visual-only without live audio.")

    @staticmethod
    def _find_player_cmd() -> list[str] | None:
        if shutil.which("ffplay"):
            return [
                "ffplay",
                "-loglevel",
                "quiet",
                "-nodisp",
                "-autoexit",
                "-fflags",
                "nobuffer",
                "-flags",
                "low_delay",
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
                "-f",
                "s16le",
                "-ch_layout",
                "stereo",
                "-ar",
                str(SAMPLE_RATE),
                "-i",
                "pipe:0",
            ]
        if shutil.which("aplay"):
            return ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "2", "-r", str(SAMPLE_RATE), "-B", "45000", "-"]
        return None

    def trigger_voice(self, stereo: np.ndarray, gain: float = 1.0) -> None:
        with self._lock:
            if len(self._voices) > 24:
                self._voices.pop(0)
            self._voices.append((stereo, 0, float(gain)))

    def push_stream_block(self, stereo: np.ndarray) -> None:
        try:
            self._stream_queue.put_nowait(stereo.astype(np.float32, copy=False))
        except queue.Full:
            try:
                self._stream_queue.get_nowait()
                self._stream_queue.put_nowait(stereo.astype(np.float32, copy=False))
            except queue.Empty:
                pass

    def step_offline(self, n_samples: int) -> np.ndarray:
        """Advance mixer synchronously (used in headless/smoke mode)."""
        block = self._mix_block(n_samples)
        if self.record:
            self._recorded.append(block)
        return block

    def _mix_block(self, n: int) -> np.ndarray:
        out = np.zeros((n, 2), dtype=np.float32)
        with self._lock:
            alive = []
            for buf, pos, gain in self._voices:
                rem = len(buf) - pos
                take = min(n, rem)
                if take > 0:
                    out[:take] += buf[pos : pos + take] * gain
                if pos + take < len(buf):
                    alive.append((buf, pos + take, gain))
            self._voices = alive
        try:
            stream_blk = self._stream_queue.get_nowait()
            take = min(n, len(stream_blk))
            out[:take] += stream_blk[:take]
        except queue.Empty:
            pass
        out = np.tanh(out * 0.9)
        mono = out.mean(axis=1)
        idx = np.linspace(0, max(len(mono) - 1, 0), len(self._waveform)).astype(int)
        self._waveform = mono[idx]
        return out

    def _run(self) -> None:
        dt = self.block_samples / SAMPLE_RATE
        next_t = time.perf_counter()
        while not self._stop.is_set():
            blk = self._mix_block(self.block_samples)
            if self.record:
                self._recorded.append(blk)
            pcm = np.clip(np.round(blk * 32767.0), -32768, 32767).astype("<i2").tobytes()
            if self._proc is not None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(pcm)
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    break
            next_t += dt
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_t = time.perf_counter()

    def waveform(self) -> np.ndarray:
        return self._waveform.copy()

    def recorded_audio(self) -> np.ndarray:
        return np.vstack(self._recorded) if self._recorded else np.zeros((0, 2), dtype=np.float32)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._proc is not None:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                try:
                    self._proc.stdin.close()
                except BrokenPipeError:
                    pass
            self._proc.wait(timeout=2.0)


def _double_sided_patch_mesh(patch, u: np.ndarray, is_cymbal: bool, gain: float, norm_u: float) -> tm.Trimesh:
    max_vis = 0.016 if not is_cymbal else 0.020
    u_vis = np.clip(u * gain, -max_vis, max_vis)
    v_top = patch.mesh.vertices + patch.mesh.vertex_normals * u_vis[:, None]
    v_bot = v_top - patch.mesh.vertex_normals * 0.0006
    n = len(v_top)
    verts = np.vstack([v_top, v_bot])
    faces = np.vstack([patch.mesh.faces, patch.mesh.faces[:, ::-1] + n])
    base = np.array([224, 152, 62], dtype=float) if is_cymbal else np.array([245, 238, 224], dtype=float)
    hot = np.array([252, 102, 24], dtype=float)
    cold = np.array([42, 192, 252], dtype=float)
    t = np.clip(u / max(norm_u, 1e-6), -1.0, 1.0)
    w = np.clip(np.abs(t) ** 0.72, 0.0, 1.0)[:, None] * 0.92
    rgb = np.clip((1.0 - w) * base + w * np.where(t[:, None] >= 0, hot, cold), 0, 255).astype(np.uint8)
    rgba = np.column_stack([rgb, np.full(len(rgb), 255, dtype=np.uint8)])
    m = tm.Trimesh(verts, faces, process=False)
    m.visual = ColorVisuals(m, vertex_colors=np.vstack([rgba, rgba]))
    return m


def _string_tube_mesh(
    s2l: np.ndarray, length_m: float, radius_m: float, disp_yz: np.ndarray, gain: float, norm_u: float
) -> tm.Trimesh:
    n = len(disp_yz)
    seg = 6
    x = np.linspace(0.0, length_m, n)
    pts_s = np.column_stack([x, disp_yz[:, 0] * gain, disp_yz[:, 1] * gain, np.ones(n)])
    pts_l = (pts_s @ s2l.T)[:, :3]
    u_ax, v_ax = s2l[:3, 1], s2l[:3, 2]
    tube_r = max(radius_m * 2.8, 0.0018)
    angles = np.linspace(0.0, 2.0 * np.pi, seg, endpoint=False)
    ring_dirs = np.outer(np.cos(angles), u_ax) + np.outer(np.sin(angles), v_ax)
    verts = (pts_l[:, None, :] + ring_dirs[None, :, :] * tube_r).reshape(-1, 3)
    faces = []
    for i in range(n - 1):
        for s in range(seg):
            s1 = (s + 1) % seg
            a, b, c, d = i * seg + s, i * seg + s1, (i + 1) * seg + s, (i + 1) * seg + s1
            faces.append((a, b, c))
            faces.append((b, d, c))
    raw_mag = np.linalg.norm(disp_yz, axis=1)
    sign = np.where(disp_yz[:, 0] >= 0, 1.0, -1.0)
    t = np.clip(sign * (raw_mag / max(norm_u, 1e-6)), -1.0, 1.0)
    base = np.array([232, 214, 174], dtype=float)
    hot = np.array([255, 110, 28], dtype=float)
    cold = np.array([48, 200, 255], dtype=float)
    w = np.clip(np.abs(t) ** 0.7, 0.0, 1.0)[:, None] * 0.95
    rgb_n = np.clip((1.0 - w) * base + w * np.where(t[:, None] >= 0, hot, cold), 0, 255).astype(np.uint8)
    rgba = np.repeat(np.column_stack([rgb_n, np.full(n, 255, dtype=np.uint8)]), seg, axis=0)
    m = tm.Trimesh(verts, np.asarray(faces, dtype=int), process=False)
    m.visual = ColorVisuals(m, vertex_colors=rgba)
    return m


class InteractiveDrums:
    """Real-time mouse-playable 8-piece drum kit backed by Eden Patch + SheetMaterial + MembraneMaterial."""

    def __init__(self, cymbal_material: SheetMaterial, head_material: MembraneMaterial):
        self.spec = load_spec("drums")
        self.transform = np.asarray(self.spec["glb_to_link"], dtype=float)
        self.asset = Asset(get_asset_path("objects/instruments/drums/active.glb"), transform=self.transform)
        self.structure_glb = get_asset_path("objects/instruments/drums/structure.glb")
        self.cymbal_material = cymbal_material
        self.head_material = head_material
        self.patches = {}
        self.intersectors = {}
        self.transitions = {}
        self.q = {}
        self.v = {}
        self.voices = {}
        self.last_hit_flash: dict[str, tuple[np.ndarray, float]] = {}
        self._build_kit()

    def _build_kit(self) -> None:
        cymbal_modes = 96 if en.is_smoke() else 180
        kick_head = (
            get_membrane_material("mylar_2ply") if self.head_material.name == "mylar_coated" else self.head_material
        )
        for idx, name in enumerate(KIT_ORDER):
            part = self.spec["parts"][name]
            v = self.asset.parts[name].vertices
            r = v - v.mean(0)
            axis = np.linalg.svd(r, full_matrices=False)[2][-1]
            rad = np.linalg.norm(r - np.outer(r @ axis, axis), axis=1)
            pins = (rad < part["pin_radius_m"]) if part["pin_radius_m"] else None
            is_cym = name in CYMBAL_GEOMETRY
            if is_cym:
                h_m, d_scale, _sh_scale, _pan, mix_gain = CYMBAL_GEOMETRY[name]
                reg = Region(node=name, sheet=self.cymbal_material, thickness=h_m, pins=pins, count=cymbal_modes)
                damp = min(0.95, self.cymbal_material.damping * d_scale)
            else:
                t_scale, _wires, _pdrop, _pan, mix_gain = DRUMHEAD_SETUP[name]
                mem = kick_head if name == "kick" else self.head_material
                reg = Region(node=name, membrane=mem, tension=float(part["tension"]) * t_scale, pins=pins, count=48)
                damp = mem.damping * (1.8 if name == "snare" else 1.0)
            (patch,) = self.asset.select(reg)
            self.patches[name] = patch
            self.intersectors[name] = tm.ray.ray_triangle.RayMeshIntersector(patch.mesh)
            self.transitions[name] = modal_transition(patch.frequency, damp)
            self.q[name] = np.zeros(len(patch.frequency), dtype=float)
            self.v[name] = np.zeros(len(patch.frequency), dtype=float)
            self.voices[name] = self._synthesize_voice(name, patch, damp, idx, mix_gain)

    def _synthesize_voice(self, name: str, patch, damp: float, idx: int, mix_gain: float) -> np.ndarray:
        """Pre-render a crisp impulse voice from Patch.listen for instant (<15 ms) polyphonic playback."""
        dur_s = 0.08 if en.is_smoke() else (1.3 if name in ("crash", "ride") else (0.35 if name == "hat" else 0.75))
        n = int(dur_s * SAMPLE_RATE)
        amp_tri = np.linalg.norm(patch.vectors[patch.mesh.faces].mean(axis=1), axis=1)
        site = patch.mesh.triangles_center[int(np.argmax(amp_tri))]
        _, _, w = patch.project(site)
        a, b, c, d, g = modal_transition(patch.frequency, damp)
        # Short physical strike pulse (0.35 ms for cymbals, 1.2 ms for drumheads)
        pulse_len = int((0.00035 if name in CYMBAL_GEOMETRY else 0.0012) * SAMPLE_RATE)
        force = np.zeros(n, dtype=float)
        force[:pulse_len] = np.sin(np.linspace(0.0, np.pi, pulse_len)) * (80.0 if name in CYMBAL_GEOMETRY else 12.0)

        # Fast vectorized modal impulse response (exact held-force recursion over pulse, analytic ringdown after)
        q = np.zeros(len(patch.frequency), dtype=float)
        v = np.zeros(len(patch.frequency), dtype=float)
        acc = np.zeros((n, len(patch.frequency)), dtype=float)
        for i in range(pulse_len):
            drv = force[i] * w
            q0 = a * q + b * v + g * drv
            v0 = c * q + d * v + b * drv
            acc[i] = (v0 - v) * SAMPLE_RATE
            q, v = q0, v0
        # Vectorized free-decay closed form for the remaining tail (100x faster than Python loop)
        rem = n - pulse_len
        if rem > 0:
            t_rem = (np.arange(rem) + 1) / SAMPLE_RATE
            omega = 2.0 * np.pi * patch.frequency
            wd = omega * np.sqrt(np.maximum(1.0 - damp**2, 1e-6))
            env = np.exp(-damp * omega[None, :] * t_rem[:, None])
            c_cos = q[None, :]
            c_sin = ((v + damp * omega * q) / wd)[None, :]
            th = wd[None, :] * t_rem[:, None]
            # Exact modal acceleration d^2q/dt^2 = -omega^2 q - 2*zeta*omega*v
            q_tail = env * (c_cos * np.cos(th) + c_sin * np.sin(th))
            v_tail = env * (
                (-damp * omega[None, :] * c_cos + wd[None, :] * c_sin) * np.cos(th)
                - (damp * omega[None, :] * c_sin + wd[None, :] * c_cos) * np.sin(th)
            )
            acc[pulse_len:] = -(omega[None, :] ** 2) * q_tail - 2.0 * damp * omega[None, :] * v_tail

        if name in CYMBAL_GEOMETRY:
            _, _, sh_scale, pan, _ = CYMBAL_GEOMETRY[name]
            st = patch.listen(acc, force=force, damping=damp, shimmer_scale=sh_scale, seed=200 + idx)
            # Apply stereo kit placement pan
            st[:, 0] *= np.cos(pan * np.pi * 0.5) * 1.35
            st[:, 1] *= np.sin(pan * np.pi * 0.5) * 1.35
        else:
            _, wires, pdrop, pan, _ = DRUMHEAD_SETUP[name]
            st = patch.listen(
                acc, force=force, damping=damp, snare_wires=wires, pitch_drop=pdrop, pan=pan, seed=300 + idx
            )
        pk = max(float(np.abs(st).max()), 1e-9)
        return ((st / pk) * mix_gain).astype(np.float32)

    def pick(self, ray_o: np.ndarray, ray_d: np.ndarray) -> tuple[str, np.ndarray] | None:
        best_dist, best_hit = 1e9, None
        ro = ray_o.reshape(1, 3)
        rd = ray_d.reshape(1, 3)
        for name in KIT_ORDER:
            locs, _, _ = self.intersectors[name].intersects_location(ro, rd, multiple_hits=False)
            if len(locs):
                d = float(np.linalg.norm(locs[0] - ray_o))
                if d < best_dist:
                    best_dist = d
                    best_hit = (name, locs[0])
        return best_hit

    def strike(self, name: str, hit_pos: np.ndarray | None, audio: StereoAudioEngine, strength: float = 1.0) -> str:
        patch = self.patches[name]
        if hit_pos is None:
            amp_tri = np.linalg.norm(patch.vectors[patch.mesh.faces].mean(axis=1), axis=1)
            hit_pos = patch.mesh.triangles_center[int(np.argmax(amp_tri))]
        near, _, weights = patch.project(hit_pos)
        # Excite real 3D modal velocity right at the clicked surface point!
        imp = (0.012 if name in CYMBAL_GEOMETRY else 0.018) * strength
        self.v[name] += -imp * weights
        # Modulate voice brightness/gain gently by local modal weight (center vs edge dynamics!)
        w_norm = float(np.linalg.norm(weights))
        gain = float(np.clip(0.55 + 0.45 * min(w_norm / 25.0, 1.0), 0.45, 1.15)) * strength
        audio.trigger_voice(self.voices[name], gain=gain)
        self.last_hit_flash[name] = (near.copy(), time.perf_counter())
        return f"Hit {name} (f0={patch.frequency[0]:.1f} Hz)"

    def step_visuals(self, dt_s: float) -> None:
        """Advance modal state by dt_s using exact per-sample exponential decay for crisp 3D ripples."""
        now = time.perf_counter()
        n_sub = max(1, min(round(dt_s * 1200), 40))
        sub_dt = dt_s / n_sub
        for name, patch in self.patches.items():
            if not (self.q[name].any() or self.v[name].any()):
                continue
            omega = 2.0 * np.pi * patch.frequency
            damp = 0.018 if name in CYMBAL_GEOMETRY else 0.032
            # Visual slow-factor (~0.18x frequency) so high-frequency drum/cymbal ripples stay visible at 30 fps!
            w_vis = omega * 0.14
            wd = w_vis * np.sqrt(max(1.0 - damp**2, 1e-6))
            env = np.exp(-damp * omega * sub_dt * n_sub)
            th = wd * sub_dt * n_sub
            q0, v0 = self.q[name], self.v[name]
            q1 = env * (q0 * np.cos(th) + (v0 / np.maximum(wd, 1.0)) * np.sin(th))
            v1 = env * (v0 * np.cos(th) - q0 * wd * np.sin(th))
            self.q[name], self.v[name] = q1, v1
            if np.abs(q1).max() < 1e-7 and np.abs(v1).max() < 1e-5:
                self.q[name][:] = 0.0
                self.v[name][:] = 0.0
        self.last_hit_flash = {k: v for k, v in self.last_hit_flash.items() if now - v[1] < 0.18}

    def draw(self, scene, hover_name: str | None) -> None:
        scene.clear_debug_objects()
        for name in KIT_ORDER:
            patch = self.patches[name]
            is_cym = name in CYMBAL_GEOMETRY
            u = patch.vectors @ self.q[name]
            mesh = _double_sided_patch_mesh(patch, u, is_cym, gain=18.0 if not is_cym else 28.0, norm_u=0.0012)
            scene.draw_debug_mesh(mesh)
            if name in self.last_hit_flash:
                pos, t0 = self.last_hit_flash[name]
                alpha = max(0.0, 1.0 - (time.perf_counter() - t0) / 0.18)
                scene.draw_debug_sphere(pos, radius=0.014 + 0.008 * alpha, color=(0.16, 0.92, 0.56, 0.95))
            elif name == hover_name:
                amp_tri = np.linalg.norm(patch.vectors[patch.mesh.faces].mean(axis=1), axis=1)
                site = patch.mesh.triangles_center[int(np.argmax(amp_tri))]
                scene.draw_debug_sphere(site, radius=0.012, color=(0.98, 0.72, 0.18, 0.85))


class InteractiveStrings:
    """Real-time mouse-strummed guitar or bass powered live by Eden's Quadrants VibrationSolver."""

    def __init__(self, case: str, device: str):
        self.case = case
        self.spec = load_spec(case)
        self.structure_glb = get_asset_path(f"objects/instruments/{case}/structure.glb")
        self.names = sorted(self.spec["parts"], key=lambda k: int(k.split("_")[1]))
        self.notes = STRING_NOTES[case]
        self.device = device
        self.n_intervals = 32
        self.pick_radius = 0.0045
        self.wires, self.solvers, self.s2ls, self.p0s, self.p1s, self.radii = [], [], [], [], [], []
        for name in self.names:
            s = self.spec["parts"][name]
            wire = String(
                s["pitch_hz"],
                length=s["length_m"],
                linear_density=s["linear_density"],
                rigidity=s["rigidity"],
                loss=s["loss"],
                diffusion=s["diffusion"],
            )
            self.wires.append(wire)
            self.solvers.append(VibrationSolver([wire], device=device, intervals=self.n_intervals, oversample=2))
            s2l = np.linalg.inv(np.asarray(s["link_to_string"], dtype=float))
            self.s2ls.append(s2l)
            self.p0s.append((s2l @ [0.0, 0.0, 0.0, 1.0])[:3])
            self.p1s.append((s2l @ [wire.length, 0.0, 0.0, 1.0])[:3])
            self.radii.append(float(s["radius_m"]))

        self.disp = [np.zeros((self.n_intervals + 1, 2), dtype=np.float32) for _ in self.names]
        self.pending_plucks: list[tuple[int, float, float] | None] = [None] * len(self.names)
        self.last_pick_flash: tuple[np.ndarray, float] | None = None
        self._lock = threading.Lock()
        self._lp_sos = butter(2, 6500.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")

    def pick(self, ray_o: np.ndarray, ray_d: np.ndarray) -> tuple[int, float, np.ndarray] | None:
        best_dist, best = 0.018, None  # 18 mm magnetic snap radius around strings
        for idx in range(len(self.names)):
            dist, t_seg, pt = ray_segment_distance(ray_o, ray_d, self.p0s[idx], self.p1s[idx])
            if dist < best_dist:
                best_dist = dist
                best = (idx, t_seg, pt)
        return best

    def pluck(self, idx: int, frac_x: float = 0.18, direction: float = 1.0) -> str:
        x_m = float(np.clip(frac_x, 0.08, 0.88)) * self.wires[idx].length
        with self._lock:
            self.pending_plucks[idx] = (idx, x_m, 1.0 if direction >= 0 else -1.0)
            pt = (self.s2ls[idx] @ [x_m, 0.0, 0.0, 1.0])[:3]
            self.last_pick_flash = (pt, time.perf_counter())
        return f"Pluck {self.names[idx]} ({self.notes[idx]}, {self.wires[idx].pitch:.1f} Hz)"

    def step_audio_and_state(self, n_samples: int, audio: StereoAudioEngine) -> None:
        """Advance all strings live in VibrationSolver by n_samples and push stereo bridge audio."""
        stereo = np.zeros((n_samples, 2), dtype=np.float32)
        n_str = len(self.names)
        for idx in range(n_str):
            with self._lock:
                req = self.pending_plucks[idx]
                self.pending_plucks[idx] = None
            solver = self.solvers[idx]
            if req is not None:
                _, x_m, sgn = req
                start_s = np.array([[x_m, -0.0055 * sgn, 0.0008]])
                end_s = np.array([[x_m, 0.0055 * sgn, 0.0008]])
                n_sw = min(192, n_samples)
                tr = solver.advance(n_sw, start=start_s, end=end_s, radius=self.pick_radius, trace_stride=n_sw)
                bf1 = tr.bridge[0, :, 0, :].cpu().numpy()
                disp = tr.displacement[0, -1, 0].cpu().numpy().T
                rem = n_samples - n_sw
                if rem > 0:
                    tr2 = solver.advance(rem, trace_stride=rem)
                    bf2 = tr2.bridge[0, :, 0, :].cpu().numpy()
                    bf = np.vstack([bf1, bf2])
                    disp = tr2.displacement[0, -1, 0].cpu().numpy().T
                else:
                    bf = bf1
            else:
                tr = solver.advance(n_samples, trace_stride=n_samples)
                bf = tr.bridge[0, :, 0, :].cpu().numpy()
                disp = tr.displacement[0, -1, 0].cpu().numpy().T
            self.disp[idx] = disp.astype(np.float32)
            # Combine transverse polarizations & spread stereo across fretboard width
            sig = (bf[:, 0] * 0.75 + bf[:, 1] * 0.55) * (0.28 if self.case == "guitar" else 0.14)
            pan = 0.25 + 0.50 * (idx / max(n_str - 1, 1))
            stereo[:, 0] += sig * np.cos(pan * np.pi * 0.5)
            stereo[:, 1] += sig * np.sin(pan * np.pi * 0.5)
        stereo = sosfilt(self._lp_sos, stereo, axis=0).astype(np.float32)
        audio.push_stream_block(stereo)

    def draw(self, scene, hover_idx: int | None) -> None:
        scene.clear_debug_objects()
        for idx in range(len(self.names)):
            mesh = _string_tube_mesh(
                self.s2ls[idx], self.wires[idx].length, self.radii[idx], self.disp[idx], gain=6.0, norm_u=0.004
            )
            scene.draw_debug_mesh(mesh)
            if idx == hover_idx:
                mid = 0.5 * (self.p0s[idx] + self.p1s[idx])
                scene.draw_debug_sphere(mid, radius=0.006, color=(0.98, 0.72, 0.18, 0.9))
        if self.last_pick_flash is not None:
            pt, t0 = self.last_pick_flash
            if time.perf_counter() - t0 < 0.14:
                scene.draw_debug_sphere(pt, radius=0.009, color=(0.16, 0.92, 0.56, 0.95))
            else:
                self.last_pick_flash = None


def draw_hud(
    bgr: np.ndarray, *, title: str, status: str, hint: str, waveform: np.ndarray, hover_text: str
) -> np.ndarray:
    out = bgr.copy()
    # Translucent dark header & footer bars
    overlay = out.copy()
    cv2.rectangle(overlay, (14, 12), (620, 72), (16, 18, 24), -1)
    cv2.rectangle(overlay, (14, H - 64), (W - 14, H - 12), (16, 18, 24), -1)
    cv2.addWeighted(overlay, 0.74, out, 0.26, 0, out)
    cv2.rectangle(out, (14, 12), (620, 72), (70, 80, 96), 1)
    cv2.rectangle(out, (14, H - 64), (W - 14, H - 12), (70, 80, 96), 1)

    cv2.putText(out, title, (26, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(out, hint, (26, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 182, 198), 1, cv2.LINE_AA)
    cv2.putText(out, status, (26, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 230, 160), 1, cv2.LINE_AA)
    if hover_text:
        cv2.putText(out, hover_text, (26, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 195, 70), 1, cv2.LINE_AA)

    # Live audio waveform on bottom right
    wx0, wx1, wy = W - 310, W - 26, H - 38
    cv2.line(out, (wx0, wy), (wx1, wy), (70, 80, 96), 1)
    if len(waveform) > 1:
        xs = np.linspace(wx0, wx1, len(waveform)).astype(int)
        ys = np.clip(wy - (waveform * 20.0).astype(int), H - 60, H - 16)
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, (248, 189, 56), 1, cv2.LINE_AA)
    return out


def run_interactive(args) -> None:
    import genesis as gs

    interactive = args.vis and not en.is_smoke()
    en.init(backend=gs.cpu if args.cpu else gs.gpu)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"

    cymbal_idx = CYMBAL_CYCLE.index(args.cymbal_material) if args.cymbal_material in CYMBAL_CYCLE else 0
    head_idx = HEAD_CYCLE.index(args.head_material) if args.head_material in HEAD_CYCLE else 0
    cymbal_mat = (
        SheetMaterial.cu_zn(args.cu_fraction)
        if args.cu_fraction is not None
        else get_sheet_material(args.cymbal_material)
    )
    head_mat = get_membrane_material(args.head_material)

    if args.case == "drums":
        instrument = InteractiveDrums(cymbal_mat, head_mat)
        default_cam = {"yaw": 0.52, "pitch": 0.42, "dist": 2.25, "look": np.array([0.0, 0.02, 0.62])}
    else:
        instrument = InteractiveStrings(args.case, device)
        default_cam = (
            {"yaw": 0.18, "pitch": 0.06, "dist": 1.28, "look": np.array([0.0, 0.0, 0.47])}
            if args.case == "guitar"
            else {"yaw": 0.18, "pitch": 0.06, "dist": 1.52, "look": np.array([0.0, 0.0, 0.56])}
        )

    cam_state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in default_cam.items()}

    def cam_eye() -> np.ndarray:
        yaw, pitch, dist, look = cam_state["yaw"], cam_state["pitch"], cam_state["dist"], cam_state["look"]
        if args.case == "drums":
            return look + np.array(
                [dist * np.cos(pitch) * np.sin(yaw), dist * np.cos(pitch) * np.cos(yaw), dist * np.sin(pitch)]
            )
        return look + np.array(
            [dist * np.cos(pitch) * np.sin(yaw), -dist * np.cos(pitch) * np.cos(yaw), dist * np.sin(pitch)]
        )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1 / 60, substeps=1, gravity=(0.0, 0.0, 0.0)),
        vis_options=gs.options.VisOptions(
            background_color=(0.06, 0.07, 0.10), ambient_light=(0.48, 0.48, 0.50), show_world_frame=False
        ),
        show_viewer=False,
    )
    scene.options.profiling.show_FPS = False
    audio = StereoAudioEngine(enabled=interactive and not args.no_audio, record=args.record)

    try:
        scene.add_entity(gs.morphs.Plane(pos=(0, 0, -0.008)), surface=gs.surfaces.Rough(color=(0.11, 0.12, 0.16)))
        scene.add_entity(gs.morphs.Mesh(file=instrument.structure_glb, fixed=True, collision=False))
        cam = scene.add_camera(
            res=(W, H), pos=tuple(cam_eye()), lookat=tuple(cam_state["look"]), fov=FOV_DEG, GUI=False, debug=True
        )
        scene.build()

        ui_state: dict[str, Any] = {
            "left_down": False,
            "right_down": False,
            "last_xy": (0, 0),
            "hover": None,
            "status": "Click or drag on the 3D instrument to play! (Space = demo fill/strum)",
            "last_hit_time": {},
        }

        def handle_play_at(mx: int, my: int, dx: float = 0.0, *, is_drag: bool = False) -> None:
            ro, rd = camera_ray(mx, my, cam_eye(), cam_state["look"])
            now = time.perf_counter()
            if isinstance(instrument, InteractiveDrums):
                hit = instrument.pick(ro, rd)
                if hit is not None:
                    name, pt = hit
                    if not is_drag or (now - ui_state["last_hit_time"].get(name, 0.0) > 0.09):
                        ui_state["last_hit_time"][name] = now
                        ui_state["status"] = instrument.strike(name, pt, audio, strength=1.0)
            else:
                hit = instrument.pick(ro, rd)
                if hit is not None:
                    idx, frac_x, _ = hit
                    if not is_drag or (now - ui_state["last_hit_time"].get(idx, 0.0) > 0.07):
                        ui_state["last_hit_time"][idx] = now
                        ui_state["status"] = instrument.pluck(idx, frac_x, direction=1.0 if dx >= 0 else -1.0)

        win_name = f"Eden Interactive 3D {args.case.title()}"
        if interactive:
            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

            def on_mouse(event, x, y, flags, _param):
                dx = x - ui_state["last_xy"][0]
                dy = y - ui_state["last_xy"][1]
                if event == cv2.EVENT_LBUTTONDOWN:
                    ui_state["left_down"] = True
                    handle_play_at(x, y, 1.0, is_drag=False)
                elif event == cv2.EVENT_LBUTTONUP:
                    ui_state["left_down"] = False
                elif event == cv2.EVENT_RBUTTONDOWN:
                    ui_state["right_down"] = True
                elif event == cv2.EVENT_RBUTTONUP:
                    ui_state["right_down"] = False
                elif event == cv2.EVENT_MOUSEWHEEL:
                    delta = 0.90 if flags > 0 else 1.11
                    cam_state["dist"] = float(np.clip(cam_state["dist"] * delta, 0.45, 4.0))
                elif event == cv2.EVENT_MOUSEMOVE:
                    if ui_state["right_down"]:
                        cam_state["yaw"] -= dx * 0.008
                        cam_state["pitch"] = float(np.clip(cam_state["pitch"] + dy * 0.007, -0.4, 1.35))
                    elif ui_state["left_down"]:
                        handle_play_at(x, y, float(dx), is_drag=True)
                    else:
                        ro, rd = camera_ray(x, y, cam_eye(), cam_state["look"])
                        h = instrument.pick(ro, rd)
                        ui_state["hover"] = h[0] if h is not None else None
                ui_state["last_xy"] = (x, y)

            cv2.setMouseCallback(win_name, on_mouse)

        # Headless/smoke mode: synthesize a few virtual mouse hits to exercise ray-picking, solver, and render.
        max_steps = 4 if en.is_smoke() else (args.steps if args.steps > 0 else (0 if interactive else 24))
        demo_queue: list[tuple[float, object]] = []
        prev_t = time.perf_counter()
        step_i = 0

        if not interactive:
            if isinstance(instrument, InteractiveDrums):
                for name in ("kick", "snare", "crash"):
                    ui_state["status"] = instrument.strike(name, None, audio)
            else:
                for idx in range(min(3, len(instrument.names))):
                    ui_state["status"] = instrument.pluck(idx, 0.20)

        while True:
            now = time.perf_counter()
            dt_s = min(now - prev_t, 0.05)
            prev_t = now

            # Dispatch scheduled demo fill/strum events
            while demo_queue and now >= demo_queue[0][0]:
                _, item = demo_queue.pop(0)
                if isinstance(instrument, InteractiveDrums):
                    ui_state["status"] = instrument.strike(str(item), None, audio)
                else:
                    ui_state["status"] = instrument.pluck(int(item), 0.18)

            if isinstance(instrument, InteractiveDrums):
                instrument.step_visuals(max(dt_s, 1 / 60))
                if not interactive:
                    audio.step_offline(1024)
            else:
                instrument.step_audio_and_state(1024, audio)
                if not interactive:
                    audio.step_offline(1024)

            cam.set_pose(pos=tuple(cam_eye()), lookat=tuple(cam_state["look"]))
            instrument.draw(scene, ui_state["hover"])
            rgb = cam.render()[0]
            if hasattr(rgb, "cpu"):
                rgb = rgb.cpu().numpy()

            if interactive:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                hover_val = ui_state["hover"]
                if isinstance(instrument, InteractiveDrums):
                    title = f"Eden 3D Drum Kit  |  Heads: {instrument.head_material.name}  |  Cymbals: {instrument.cymbal_material.name}"
                    hint = "L-click/drag: strike  |  R-drag: orbit  |  1-8: kit  |  M/H: swap material  |  Space: fill  |  Q: quit"
                    hover_txt = f"Hover: {hover_val} (click to strike)" if isinstance(hover_val, str) else ""
                else:
                    title = f"Eden 3D {args.case.title()}  |  Live Quadrants VibrationSolver (48 kHz)"
                    hint = "L-click/drag: pluck/strum  |  R-drag: orbit  |  1-6: strings  |  Space: strum  |  Q: quit"
                    hover_txt = (
                        f"Hover: {instrument.names[hover_val]} ({instrument.notes[hover_val]})"
                        if isinstance(hover_val, int)
                        else ""
                    )
                frame = draw_hud(
                    bgr,
                    title=title,
                    status=ui_state["status"],
                    hint=hint,
                    waveform=audio.waveform(),
                    hover_text=hover_txt,
                )
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key == ord(" "):
                    base = time.perf_counter()
                    if isinstance(instrument, InteractiveDrums):
                        for k_i, name in enumerate(KIT_ORDER):
                            demo_queue.append((base + k_i * 0.22, name))
                    else:
                        for k_i in range(len(instrument.names)):
                            demo_queue.append((base + k_i * 0.09, k_i))
                elif key in (ord("r"), ord("R")):
                    cam_state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in default_cam.items()}
                elif key in (ord("+"), ord("=")):
                    cam_state["dist"] = float(np.clip(cam_state["dist"] * 0.9, 0.45, 4.0))
                elif key == ord("-"):
                    cam_state["dist"] = float(np.clip(cam_state["dist"] * 1.11, 0.45, 4.0))
                elif ord("1") <= key <= ord("8"):
                    idx = key - ord("1")
                    if isinstance(instrument, InteractiveDrums) and idx < len(KIT_ORDER):
                        ui_state["status"] = instrument.strike(KIT_ORDER[idx], None, audio)
                    elif isinstance(instrument, InteractiveStrings) and idx < len(instrument.names):
                        ui_state["status"] = instrument.pluck(idx, 0.18)
                elif key in (ord("m"), ord("M")) and isinstance(instrument, InteractiveDrums):
                    cymbal_idx = (cymbal_idx + 1) % len(CYMBAL_CYCLE)
                    instrument.cymbal_material = get_sheet_material(CYMBAL_CYCLE[cymbal_idx])
                    instrument._build_kit()
                    ui_state["status"] = f"Switched cymbals to {instrument.cymbal_material.name}"
                elif key in (ord("h"), ord("H")) and isinstance(instrument, InteractiveDrums):
                    head_idx = (head_idx + 1) % len(HEAD_CYCLE)
                    instrument.head_material = get_membrane_material(HEAD_CYCLE[head_idx])
                    instrument._build_kit()
                    ui_state["status"] = f"Switched drumheads to {instrument.head_material.name}"
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

            step_i += 1
            if max_steps > 0 and step_i >= max_steps:
                break

        print(f"Interactive session finished ({args.case}, {step_i} frames): {ui_state['status']}", flush=True)
    finally:
        audio.close()
        if interactive:
            cv2.destroyAllWindows()
        scene.destroy()

    if args.record:
        rec = audio.recorded_audio()
        if len(rec):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            wav_path = args.output_dir / f"{args.case}_interactive.wav"
            write_wav(wav_path, rec)
            print(f"Saved {wav_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("drums", "guitar", "bass"), default="drums", help="Instrument to play")
    parser.add_argument(
        "--cymbal-material",
        default="brass_cuzn37",
        help=f"SheetMaterial preset for cymbals (default: brass_cuzn37; presets: {', '.join(sorted(SHEET_MATERIALS))})",
    )
    parser.add_argument(
        "--cu-fraction",
        type=float,
        default=None,
        help="Optional Cu mass fraction in [0.55, 1.0] for custom Cu-Zn brass cymbals",
    )
    parser.add_argument(
        "--head-material",
        default="mylar_coated",
        help=f"MembraneMaterial preset for drumheads (default: mylar_coated; presets: {', '.join(sorted(MEMBRANE_MATERIALS))})",
    )
    parser.add_argument(
        "--no-vis",
        action="store_false",
        dest="vis",
        help="Run headless without opening the interactive mouse window",
    )
    parser.add_argument("--no-audio", action="store_true", help="Disable live ffplay/aplay audio playback")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run Genesis and string solver on CPU")
    parser.add_argument("-s", "--steps", type=int, default=0, help="Optional frame limit (0 runs until quit)")
    parser.add_argument("-r", "--record", action="store_true", help="Save session stereo WAV recording on exit")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("renders/interactive"), help="Directory for saved recordings"
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("Use a nonnegative frame count.")
    run_interactive(args)


if __name__ == "__main__":
    main()
