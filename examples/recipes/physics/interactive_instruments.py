"""Interactive 60 FPS 3D instrument playground (drums, strings, bowed, tuned percussion, winds & brass).

---
tier: recipe
capabilities: [solver.vibration, solver.rigid, teleop.gui]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/physics/interactive_instruments.py
---

Left-click or drag across the 3D instrument (or bottom quick pads) to strike drumheads/cymbals,
pluck/strum guitar/bass strings, draw a live bow across violin/cello strings, strike tuned
percussion bars/timpani, or blow into aero-coupled woodwinds & brass (flute, clarinet, oboe,
trumpet, french_horn, trombone) with live two-way 3D MACGrid airflow & bell exhaust plumes.
Right-drag to orbit, scroll (+/-) to zoom, Space for a demo phrase, 1-8 / A-K for notes/parts,
W for 3D aero crosswind (winds/brass), O for high-jet overblow/fortissimo, V for vibrato/tremolo,
P for pizzicato/pedal/hand-stop, [ / ] for timpani pedal or brass lip partial, M/H for materials,
R to reset camera, and Q or Esc to quit.
"""

import argparse
import json
import math
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import torch
import trimesh as tm
from scipy.signal import butter, lfilter, sosfilt

import eden as en
from eden.engine.couplers import AeroWindCoupler
from eden.engine.solvers.vibration import (
    MALLET_MATERIALS,
    MEMBRANE_MATERIALS,
    SAMPLE_RATE,
    SHEET_MATERIALS,
    AeroFlowState,
    Asset,
    BowContact,
    BowedStringSolver,
    FingerContact,
    MembraneMaterial,
    Region,
    SheetMaterial,
    String,
    TunedPercussionSolver,
    VibrationSolver,
    WindInstrumentSolver,
    get_membrane_material,
    get_sheet_material,
    write_wav,
)
from eden.utils.assets import get_asset_path

W, H = 960, 560
FOV_DEG = 40.0
CYMBAL_CYCLE = ("brass_cuzn37", "bronze_b20", "bronze_b8", "steel", "titanium")
HEAD_CYCLE = ("mylar_coated", "mylar_clear", "mylar_2ply", "calfskin")
MALLET_CYCLE = ("brass", "acrylic", "rubber_hard", "yarn_medium", "felt_soft")
TUNED_PERCUSSION_CASES = ("glockenspiel", "marimba", "vibraphone", "timpani")
WIND_BRASS_CASES = ("flute", "clarinet", "oboe", "trumpet", "french_horn", "trombone")
KIT_ORDER = ("kick", "hat", "snare", "highTom", "midTom", "floorTom", "crash", "ride")
CYMBAL_GEOMETRY = {
    # name -> (thickness_m, damping_scale, shimmer_scale, pan, mix_gain)
    "hat": (0.00115, 6.0, 0.85, 0.25, 0.72),
    "crash": (0.00105, 1.0, 1.25, 0.30, 0.88),
    "ride": (0.00155, 0.7, 0.55, 0.78, 0.78),
}
DRUMHEAD_SETUP = {
    # name -> (tension_scale, snare_wires, pitch_drop, pan, mix_gain)
    "kick": (0.85, 0.0, 0.46, 0.50, 1.15),
    "snare": (0.95, 1.05, 0.18, 0.44, 1.10),
    "highTom": (0.82, 0.0, 0.16, 0.42, 0.90),
    "midTom": (0.80, 0.0, 0.18, 0.54, 0.92),
    "floorTom": (0.76, 0.0, 0.22, 0.68, 0.98),
}
STRING_NOTES = {
    "guitar": ("E2", "A2", "D3", "G3", "B3", "E4"),
    "bass": ("E1", "A1", "D2", "G2"),
}


def load_spec(name: str) -> dict:
    return json.loads(Path(get_asset_path(f"objects/instruments/{name}/instrument.json")).read_text())


def project_points(pts_w: np.ndarray, K: np.ndarray, T_ext: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points using Genesis camera intrinsics K and extrinsics T_ext."""
    p_cam = pts_w @ T_ext[:3, :3].T + T_ext[:3, 3]
    z = np.maximum(p_cam[:, 2], 1e-4)
    uv = (p_cam @ K.T)[:, :2] / z[:, None]
    return uv, p_cam[:, 2]


def unproject_ray(mx: float, my: float, K_inv: np.ndarray, T_ext: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unproject pixel (mx, my) into a world (origin, unit_dir) ray using exact Genesis camera matrices."""
    p_c = K_inv @ np.array([mx, my, 1.0], dtype=float)
    R_cw = T_ext[:3, :3].T
    origin = -R_cw @ T_ext[:3, 3]
    direction = R_cw @ p_c
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    return origin, direction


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
    """Dedicated 48 kHz stereo PCM audio thread streaming to ffplay/aplay with optional WAV capture."""

    def __init__(
        self,
        *,
        enabled: bool,
        record: bool,
        stream_callback: Callable[[int], np.ndarray] | None = None,
        block_samples: int = 512,
    ):
        self.block_samples = block_samples
        self.record = record
        self._stream_callback = stream_callback
        self._recorded: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._voices: list[tuple[np.ndarray, int, float]] = []
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._waveform = np.zeros(160, dtype=np.float32)
        self.backend_name = "OFF"

        if enabled:
            cmd = self._find_player_cmd()
            if cmd is not None:
                self.backend_name = f"{cmd[0]} (48 kHz stereo)"
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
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
                "error",
                "-nodisp",
                "-autoexit",
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
                "-fflags",
                "nobuffer",
                "-flags",
                "low_delay",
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
        if self._stream_callback is not None:
            out += self._stream_callback(n)
        out = np.tanh(out * 1.15)
        mono = out.mean(axis=1)
        idx = np.linspace(0, max(len(mono) - 1, 0), len(self._waveform)).astype(int)
        self._waveform = mono[idx]
        return out

    def _run(self) -> None:
        dt = self.block_samples / SAMPLE_RATE
        # Prime the sound server with 2 silent blocks (~42 ms) so playback opens cleanly with low latency.
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(np.zeros((self.block_samples * 2, 2), dtype="<i2").tobytes())
                self._proc.stdin.flush()
            except BrokenPipeError:
                self._report_player_error()
                return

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
                    self._report_player_error()
                    break
            next_t += dt
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_t = time.perf_counter()

    def _report_player_error(self) -> None:
        self.backend_name = "ERROR (closed)"
        if self._proc is not None and self._proc.stderr is not None:
            err = self._proc.stderr.read().decode(errors="replace").strip()
            if err:
                en.logger.warning(f"Audio player exited: {err}")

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
            try:
                self._proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class InteractiveDrums:
    """Real-time 60 FPS mouse-playable 8-piece drum kit with live position-dependent FEM modal synthesis."""

    def __init__(self, cymbal_material: SheetMaterial, head_material: MembraneMaterial):
        self.spec = load_spec("drums")
        self.transform = np.asarray(self.spec["glb_to_link"], dtype=float)
        self.asset = Asset(get_asset_path("objects/instruments/drums/active.glb"), transform=self.transform)
        self.structure_glb = get_asset_path("objects/instruments/drums/structure.glb")
        self.active_glb = get_asset_path("objects/instruments/drums/active.glb")
        self.cymbal_material = cymbal_material
        self.head_material = head_material
        self.patches: dict[str, Any] = {}
        self.intersectors: dict[str, Any] = {}
        self.rim_loops: dict[str, np.ndarray] = {}
        self.part_geom: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self.q: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.cymbal_bases: dict[str, dict[str, Any]] = {}
        self.drum_stems: dict[str, dict[str, Any]] = {}
        self.hit_events: dict[str, tuple[np.ndarray, float]] = {}
        self._build_kit()

    def _build_kit(self) -> None:
        cymbal_modes = 96 if en.is_smoke() else 180
        kick_head = (
            get_membrane_material("mylar_2ply") if self.head_material.name == "mylar_coated" else self.head_material
        )
        for idx, name in enumerate(KIT_ORDER):
            part = self.spec["parts"][name]
            v = self.asset.parts[name].vertices
            center = v.mean(0)
            r = v - center
            axis = np.linalg.svd(r, full_matrices=False)[2][-1]
            rad = np.linalg.norm(r - np.outer(r @ axis, axis), axis=1)
            max_rad = max(float(rad.max()), 1e-4)
            self.part_geom[name] = (center, axis, max_rad)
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
            # Extract ordered outer rim polygon for crisp 60 FPS hover/ripple outlines
            self.rim_loops[name] = self._extract_rim_loop(patch.mesh)
            self.q[name] = np.zeros(len(patch.frequency), dtype=float)
            self.v[name] = np.zeros(len(patch.frequency), dtype=float)
            if is_cym:
                self.cymbal_bases[name] = self._build_cymbal_basis(name, patch, damp, idx, mix_gain)
            else:
                self.drum_stems[name] = self._build_drum_stems(name, patch, damp, idx, mix_gain)

    @staticmethod
    def _extract_rim_loop(mesh: tm.Trimesh) -> np.ndarray:
        """Return ordered 3D points along the outer perimeter of a circular drumhead or cymbal."""
        v = mesh.vertices
        center = v.mean(axis=0)
        r = v - center
        _, _, vt = np.linalg.svd(r, full_matrices=False)
        u_ax, v_ax = vt[0], vt[1]
        proj = np.column_stack([r @ u_ax, r @ v_ax])
        radii = np.linalg.norm(proj, axis=1)
        rim_mask = radii >= radii.max() * 0.94
        rim_pts = v[rim_mask]
        ang = np.arctan2(proj[rim_mask, 1], proj[rim_mask, 0])
        order = np.argsort(ang)
        return rim_pts[order]

    def radial_fraction(self, name: str, pos: np.ndarray) -> float:
        """Normalized radial distance in [0, 1] from the center of a cymbal or drumhead."""
        center, axis, max_rad = self.part_geom[name]
        rel = pos - center
        perp = rel - float(rel @ axis) * axis
        return float(np.clip(np.linalg.norm(perp) / max_rad, 0.0, 1.0))

    def strike_zone(self, name: str, r_frac: float) -> str:
        """Human-readable acoustic strike zone for HUD display."""
        if name in CYMBAL_GEOMETRY:
            if r_frac < 0.28:
                return "bell"
            if r_frac < 0.72:
                return "bow"
            return "edge"
        if r_frac < 0.30:
            return "center"
        if r_frac < 0.68:
            return "mid"
        return "rim"

    def _build_cymbal_basis(self, name: str, patch, damp: float, idx: int, mix_gain: float) -> dict[str, Any]:
        """Precompute curved-shell FEM basis + allpass-dispersed bronze shimmer stems (~2.5 ms/strike)."""
        _, _, sh_scale, pan, _ = CYMBAL_GEOMETRY[name]
        sheet = self.cymbal_material
        dur_s = 0.08 if en.is_smoke() else (0.36 if name == "hat" else (1.55 if name == "ride" else 1.45))
        n = int(dur_s * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / np.float32(SAMPLE_RATE)
        t64 = t.astype(np.float64)

        freqs = patch.frequency.astype(np.float64)
        omega = 2.0 * np.pi * freqs
        # Boxy "tin-can" midrange (850-1900 Hz) damps fast and radiates weakly on real thin unbaffled cymbals,
        # while the warm dark 220-650 Hz flexural swell rings cleanly underneath the HF shimmer.
        box_damp = 1.0 + 4.5 * np.exp(-(((freqs - 1300.0) / 520.0) ** 2))
        zeta_m = np.minimum(0.38, damp * box_damp * (1.0 + 0.40 * (freqs / 6000.0) ** 2))
        wd = omega * np.sqrt(np.maximum(1.0 - zeta_m**2, 1e-6))
        rad_eff = np.sqrt(np.sum((patch.areas[:, None] * patch.vectors) ** 2, axis=0))
        rad_eff /= max(float(rad_eff.max()), 1e-12)
        anti_can = 1.0 - 0.86 * np.exp(-(((freqs - 1300.0) / 560.0) ** 2))
        dipole_hz = 220.0 if name == "ride" else (280.0 if name == "crash" else 900.0)
        hp_rad = (freqs**2) / (freqs**2 + dipole_hz**2)
        env = np.exp(-(zeta_m * omega)[None, :].astype(np.float32) * t[:, None])
        H_mat = (
            env
            * np.sin(wd[None, :].astype(np.float32) * t[:, None])
            * (rad_eff * hp_rad * anti_can)[None, :].astype(np.float32)
        )

        rng = np.random.default_rng(700 + idx)
        lo_hz, hi_hz = sheet.shimmer_band_hz
        c_scale = float(np.sqrt(sheet.young_modulus / sheet.density) / np.sqrt(105e9 / 8470.0))

        def _dispersed_band(f0: float, f1: float) -> np.ndarray:
            ns = rng.standard_normal((n, 2))
            ns[:, 1] = 0.30 * ns[:, 0] + np.sqrt(1.0 - 0.30**2) * ns[:, 1]
            y = sosfilt(butter(3, [f0, min(f1, 18500.0)], btype="bandpass", fs=SAMPLE_RATE, output="sos"), ns, axis=0)
            # Cascaded prime-delay allpass dispersion adds metallic bronze sheen with zero comb/can peaks
            for d_ap, g_ap in ((13, 0.48), (31, -0.44), (73, 0.40), (139, -0.34)):
                a_c = np.zeros(d_ap + 1, dtype=np.float64)
                a_c[0] = 1.0
                a_c[-1] = g_ap
                y = lfilter(a_c[::-1], a_c, y, axis=0)
            y /= max(float(np.sqrt(np.mean(y**2))), 1e-12)
            return y.astype(np.float32)

        # Alloy-shaped 3-band shimmer: metallic presence, rich brilliance, silky air
        f_p0 = max(2100.0, lo_hz * 0.85)
        f_p1 = min(5600.0, max(f_p0 + 1800.0, lo_hz * 1.95))
        f_b0 = max(4400.0, f_p1 * 0.82)
        f_b1 = min(10200.0, hi_hz * 0.78)
        f_a0 = max(8400.0, f_b1 * 0.85)
        f_a1 = min(16800.0, hi_hz * 1.08)
        s_pres = _dispersed_band(f_p0, f_p1)
        s_bril = _dispersed_band(f_b0, f_b1)
        s_air = _dispersed_band(f_a0, f_a1)

        # Dense beaten bronze micro-partials blended softly inside presence/brilliance for authentic metallic grain
        n_p = 16 if en.is_smoke() else 140
        fp_arr = np.exp(rng.uniform(np.log(f_p0 * 1.05), np.log(min(f_b1 * 1.05, 11500.0)), size=n_p))
        df_arr = rng.uniform(1.0, 5.2, size=n_p)
        p_pan = rng.uniform(0.16, 0.84, size=n_p)
        p_ph = rng.uniform(0.0, 2.0 * np.pi, size=(n_p, 2))
        shimmer_p = np.zeros((n, 2), dtype=np.float32)
        for fp, df, pp, p0 in zip(fp_arr, df_arr, p_pan, p_ph):
            w_p = np.float32(0.55) * np.sin(np.float32(2.0 * np.pi * fp) * t + np.float32(p0[0])) + np.float32(
                0.45
            ) * np.sin(np.float32(2.0 * np.pi * (fp + df)) * t + np.float32(p0[1]))
            shimmer_p[:, 0] += w_p * np.float32(1.0 - pp)
            shimmer_p[:, 1] += w_p * np.float32(pp)
        shimmer_p /= np.float32(max(float(np.sqrt(np.mean(shimmer_p**2))), 1e-12))

        # Complex forged bell dome (15 glassy inharmonic modes in 2.6-8.5 kHz, avoiding tin-can pure tones)
        bell_f0 = (2750.0 if name == "ride" else (2450.0 if name == "crash" else 3750.0)) * c_scale
        bell_ratios = (1.000, 1.006, 1.19, 1.35, 1.49, 1.504, 1.73, 1.92, 2.14, 2.156, 2.39, 2.62, 2.88, 3.14, 3.48)
        bell_lr = np.zeros((n, 2), dtype=np.float64)
        bell_tau_base = 0.080 if name == "hat" else (0.58 if name == "ride" else 0.36)
        for k_i, rat in enumerate(bell_ratios):
            fb = bell_f0 * rat
            if fb > 15500.0:
                continue
            tau_b = bell_tau_base / (rat**0.85)
            amp_b = 1.0 / (rat**0.72)
            ph = rng.uniform(0.0, 2.0 * np.pi)
            pp = 0.34 + 0.32 * ((k_i % 5) / 4.0)
            sig = amp_b * np.sin(2.0 * np.pi * fb * t64 + ph) * np.exp(-t64 / tau_b)
            bell_lr[:, 0] += sig * (1.0 - pp)
            bell_lr[:, 1] += sig * pp
        bell_lr *= (1.0 - np.exp(-t64 / 0.0006))[:, None]
        bell_lr /= max(float(np.abs(bell_lr).max()), 1e-12)

        # Crisp wooden stick-bead transient + focused bow articulation ping
        pn = rng.standard_normal(n)
        stick_wood = 0.75 * sosfilt(
            butter(2, [3200.0, 8800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), pn
        ) * np.exp(-t64 / 0.0020) + 0.42 * sosfilt(
            butter(2, [7500.0, 14800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), pn
        ) * np.exp(-t64 / 0.0012)
        stick_wood /= max(float(np.abs(stick_wood).max()), 1e-12)

        bow_f0 = (2350.0 if name == "ride" else 2150.0) * c_scale
        bow_ping = np.zeros(n, dtype=np.float64)
        for rat, rel_a, tb in ((1.0, 0.8, 0.048), (1.38, 1.0, 0.036), (1.89, 0.75, 0.025), (2.41, 0.55, 0.018)):
            bow_ping += (
                rel_a * np.sin(2.0 * np.pi * bow_f0 * rat * t64 + rng.uniform(0.0, 2.0 * np.pi)) * np.exp(-t64 / tb)
            )
        bow_ping = bow_ping / max(float(np.abs(bow_ping).max()), 1e-12) * 0.65 + stick_wood * 0.85
        bow_ping /= max(float(np.abs(bow_ping).max()), 1e-12)

        return {
            "H_mat": H_mat,
            "t": t,
            "s_pres": s_pres,
            "s_bril": s_bril,
            "s_air": s_air,
            "shimmer_p": shimmer_p,
            "bell_lr": bell_lr.astype(np.float32),
            "stick_wood": stick_wood.astype(np.float32),
            "bow_ping": bow_ping.astype(np.float32),
            "shimmer_gain": float(sheet.shimmer * sh_scale),
            "pan": float(pan),
            "mix_gain": float(mix_gain),
        }

    def _synthesize_cymbal_hit(self, name: str, weights: np.ndarray, r_frac: float) -> np.ndarray:
        """Synthesize position-dependent studio cymbal from curved-shell FEM modes in ~2.5 ms."""
        b = self.cymbal_bases[name]
        t = b["t"]

        # 1. Exact 3D curved-shell FEM modal body (warm dark flexural swell + live shimmer modulation)
        modal_mono = b["H_mat"] @ weights.astype(np.float32)
        modal_pk = modal_mono / np.float32(max(float(np.abs(modal_mono).max()), 1e-9))

        # Acoustic sideband modulation: HF bronze shimmer ripples with the live 3D curved-shell FEM plate motion
        mod_depth = np.float32(0.16 if name == "hat" else (0.14 + 0.28 * r_frac))
        fem_mod = np.float32(1.0) + mod_depth * np.clip(modal_pk * np.float32(2.2), np.float32(-0.85), np.float32(0.85))

        # 2. Multi-band stereo shimmer envelopes (crisp closed/semi-open hat; blooming bronze crash/ride)
        if name == "hat":
            atk = 0.0005 + 0.0022 * r_frac
            tau_p, tau_b, tau_a = 0.072 + 0.068 * r_frac, 0.060 + 0.055 * r_frac, 0.045 + 0.040 * r_frac
        elif name == "ride":
            atk = 0.0009 + 0.015 * (r_frac**1.6)
            tau_p, tau_b, tau_a = 0.38 + 0.44 * r_frac, 0.30 + 0.36 * r_frac, 0.18 + 0.24 * r_frac
        else:
            atk = 0.0012 + 0.022 * (r_frac**1.5)
            tau_p, tau_b, tau_a = 0.34 + 0.56 * r_frac, 0.26 + 0.44 * r_frac, 0.17 + 0.30 * r_frac

        rise = np.float32(1.0) - np.exp(-t / np.float32(atk))
        e_p = rise * np.exp(-t / np.float32(tau_p)) * fem_mod
        e_b = rise * np.exp(-t / np.float32(tau_b)) * fem_mod
        e_a = rise * np.exp(-t / np.float32(tau_a)) * fem_mod

        sh_pres = (np.float32(0.72) * b["s_pres"] + np.float32(0.28) * b["shimmer_p"]) * e_p[:, None]
        sh_bril = (np.float32(0.76) * b["s_bril"] + np.float32(0.24) * b["shimmer_p"]) * e_b[:, None]
        sh_air = b["s_air"] * e_a[:, None]

        if name == "hat":
            wash = np.float32(0.35) * sh_pres + np.float32(0.62) * sh_bril + np.float32(0.42) * sh_air
        else:
            wash = (
                np.float32(0.54 + 0.22 * r_frac) * sh_pres
                + np.float32(0.64 + 0.18 * r_frac) * sh_bril
                + np.float32(0.28 + 0.18 * r_frac) * sh_air
            )
        wash /= np.float32(max(float(np.abs(wash).max()), 1e-9))

        # 3. Peak-normalized layer balance (body sits softly beneath HF sheen so it never rings like a tin can)
        delay_samp = 16
        modal_r = np.empty_like(modal_pk)
        modal_r[:delay_samp] = 0.0
        modal_r[delay_samp:] = modal_pk[:-delay_samp]
        bow_zone = float(np.exp(-(((r_frac - 0.54) / 0.24) ** 2)))
        if name == "hat":
            w_body = np.float32(0.06 + 0.06 * r_frac)
            w_bell = np.float32(0.32 * max(0.0, 1.0 - 1.85 * r_frac) ** 1.5)
            w_bow = np.float32(0.25 * bow_zone)
            w_wash = np.float32(0.78 + 0.48 * r_frac)
            w_tip = np.float32(0.85 - 0.35 * r_frac)
        elif name == "ride":
            w_body = np.float32(0.16 + 0.20 * r_frac)
            w_bell = np.float32(1.05 * max(0.0, 1.0 - 1.65 * r_frac) ** 1.5)
            w_bow = np.float32(0.72 * bow_zone)
            w_wash = np.float32((0.26 + 0.92 * (r_frac**1.25)) * min(1.3, max(0.6, b["shimmer_gain"] * 1.4)))
            w_tip = np.float32(0.95 - 0.55 * r_frac)
        else:
            w_body = np.float32(0.14 + 0.22 * r_frac)
            w_bell = np.float32(0.82 * max(0.0, 1.0 - 1.75 * r_frac) ** 1.5)
            w_bow = np.float32(0.42 * bow_zone)
            w_wash = np.float32((0.40 + 1.08 * (r_frac**1.15)) * min(1.3, max(0.7, b["shimmer_gain"])))
            w_tip = np.float32(0.75 - 0.45 * r_frac)

        st = np.empty((len(t), 2), dtype=np.float32)
        st[:, 0] = (
            modal_pk * w_body
            + b["bell_lr"][:, 0] * w_bell
            + b["bow_ping"] * w_bow
            + wash[:, 0] * w_wash
            + b["stick_wood"] * w_tip
        )
        st[:, 1] = (
            modal_r * w_body
            + b["bell_lr"][:, 1] * w_bell
            + b["bow_ping"] * w_bow
            + wash[:, 1] * w_wash
            + b["stick_wood"] * w_tip
        )

        pan = b["pan"]
        st[:, 0] *= np.float32(np.cos(pan * np.pi * 0.5) * 1.35)
        st[:, 1] *= np.float32(np.sin(pan * np.pi * 0.5) * 1.35)
        st = np.tanh(st / np.float32(max(float(np.abs(st).max()), 1e-9)) * np.float32(1.22))
        pk = max(float(np.abs(st).max()), 1e-9)
        return (st / np.float32(pk)) * np.float32(b["mix_gain"])

    def _build_drum_stems(self, name: str, patch, damp: float, idx: int, mix_gain: float) -> dict[str, Any]:
        """Precompute filtered stick-attack and snare-wire stems for ~4 ms position-dependent drumhead hits."""
        _, wires, pdrop, pan, _ = DRUMHEAD_SETUP[name]
        mem = patch.membrane
        dur_s = 0.08 if en.is_smoke() else 0.72
        n = int(dur_s * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / np.float32(SAMPLE_RATE)
        f0 = float(patch.frequency[0])
        n_modes = min(24, len(patch.frequency))
        ratios = (patch.frequency[:n_modes] / max(f0, 1.0)).astype(np.float32)
        decay_tau = float(np.clip(1.0 / (2.0 * np.pi * max(f0, 25.0) * damp * 0.55), 0.06, 0.55))

        rng = np.random.default_rng(300 + idx)
        lo_atk, hi_atk = mem.attack_band_hz
        n_c = rng.standard_normal(n)
        click_center = sosfilt(butter(2, [lo_atk, hi_atk], btype="bandpass", fs=SAMPLE_RATE, output="sos"), n_c)
        click_center = (click_center * np.exp(-t.astype(np.float64) / 0.0045)).astype(np.float32)
        click_center /= max(float(np.abs(click_center).max()), 1e-12)

        n_e = rng.standard_normal(n)
        e_lo = min(hi_atk * 0.75, 2200.0)
        e_hi = min(max(hi_atk * 1.9, 6500.0), 14000.0)
        click_edge = sosfilt(butter(2, [e_lo, e_hi], btype="bandpass", fs=SAMPLE_RATE, output="sos"), n_e)
        click_edge = (click_edge * np.exp(-t.astype(np.float64) / 0.0032)).astype(np.float32)
        click_edge /= max(float(np.abs(click_edge).max()), 1e-12)

        w_mid = w_hi = None
        if wires > 0.0:
            wn = rng.standard_normal((n, 2))
            wn[:, 1] = 0.45 * wn[:, 0] + np.sqrt(1.0 - 0.45**2) * wn[:, 1]
            w_mid = sosfilt(butter(2, [950.0, 4800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), wn, axis=0)
            w_hi = sosfilt(butter(2, [4500.0, 13500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), wn, axis=0)
            w_mid = (w_mid / max(float(np.abs(w_mid).max()), 1e-12)).astype(np.float32)
            w_hi = (w_hi / max(float(np.abs(w_hi).max()), 1e-12)).astype(np.float32)

        return {
            "t": t,
            "f0": f0,
            "n_modes": n_modes,
            "ratios": ratios,
            "detune": (1.0 + np.concatenate([[0.0], rng.uniform(-0.007, 0.007, size=n_modes - 1)])).astype(np.float32),
            "decay_tau": decay_tau,
            "pitch_drop": float(pdrop),
            "pitch_tau_s": float(mem.pitch_tau_s),
            "hf_rolloff_hz": float(mem.hf_rolloff_hz),
            "shell_boost": float(mem.shell_boost),
            "attack_gain": float(mem.attack_gain),
            "wires_w": float(wires),
            "click_center": click_center,
            "click_edge": click_edge,
            "w_mid": w_mid,
            "w_hi": w_hi,
            "pan": float(pan),
            "mix_gain": float(mix_gain),
        }

    def _synthesize_drum_hit(self, name: str, weights: np.ndarray, r_frac: float) -> np.ndarray:
        """Synthesize position-dependent drumhead sound from exact FEM mode projection weights in ~4 ms."""
        s = self.drum_stems[name]
        t = s["t"]
        f0 = s["f0"]
        ratios = s["ratios"]
        w_abs = np.abs(weights[: s["n_modes"]]).astype(np.float32)
        w_rel = w_abs / np.float32(max(float(w_abs.max()), 1e-12))

        # Center hits deflect deeply (strong pitch glide); rim hits are stiffer (pitch-stable, bright overtones)
        drop_eff = np.float32(s["pitch_drop"] * (1.0 - 0.65 * r_frac))
        tau_p = np.float32(s["pitch_tau_s"])
        phase_base = np.float32(2.0 * np.pi * f0) * (t + drop_eff * tau_p * (np.float32(1.0) - np.exp(-t / tau_p)))

        # Center strikes excite axisymmetric (0,1) strongly; off-center/rim hits excite azimuthal (1,1),(2,1)... modes!
        tau_exp = np.float32(1.05 - 0.35 * r_frac)
        amp_exp = np.float32(0.70 - 0.35 * r_frac)
        decay_tau = np.float32(s["decay_tau"] * (1.05 - 0.25 * r_frac))
        active = np.where((w_rel >= 0.015) & (f0 * ratios <= s["hf_rolloff_hz"] * 1.65))[0]
        body = np.zeros_like(t)
        if len(active):
            r_act = ratios[active]
            det_act = s["detune"][active]
            amps = w_rel[active] / (r_act**amp_exp)
            taus = decay_tau / (r_act**tau_exp)
            # Vectorized sum over only the excited FEM modes (~4 at center, ~16 at rim)
            phases = (r_act * det_act)[:, None] * phase_base[None, :]
            envs = np.exp(-t[None, :] / taus[:, None])
            body = (amps[:, None] * np.sin(phases) * envs).sum(axis=0)

        if s["shell_boost"] > 0.0:
            shell_w = np.float32(s["shell_boost"] * (1.0 - 0.55 * r_frac))
            body += (
                shell_w
                * np.sin(np.float32(2.0 * np.pi * 1.92 * f0) * t)
                * np.exp(-t / np.float32(s["decay_tau"] * 0.65))
            )
            # Air-column-coupled bottom resonant head (warmer, singing two-headed maple tom / snare swell)
            res_ratio = np.float32(1.36 if s["wires_w"] > 0.0 else 1.075)
            t_res = np.maximum(t - np.float32(0.0014), np.float32(0.0))
            res_env = (
                (t >= np.float32(0.0014)).astype(np.float32)
                * (np.float32(1.0) - np.exp(-t_res / np.float32(0.0045)))
                * np.exp(-t_res / np.float32(s["decay_tau"] * 1.22))
            )
            body += np.float32(shell_w * 0.85) * np.sin(phase_base * res_ratio) * res_env
        body *= np.float32(1.0) - np.exp(-t / np.float32(0.0011))
        body /= np.float32(max(float(np.abs(body).max()), 1e-9))

        click = (
            s["click_center"] * np.float32(1.0 - 0.70 * r_frac) + s["click_edge"] * np.float32(0.25 + 1.05 * r_frac)
        ) * np.float32(s["attack_gain"])
        sig_l = body + click
        sig_r = body + click

        if s["wires_w"] > 0.0 and s["w_mid"] is not None and s["w_hi"] is not None:
            # Center hits push the air column hardest into the bottom snare wires; edge hits are brighter & drier
            t_w = np.maximum(t - np.float32(0.0018), np.float32(0.0))
            w_rise = (t >= np.float32(0.0018)).astype(np.float32) * (
                np.float32(1.0) - np.exp(-t_w / np.float32(0.0025))
            )
            buzz = np.float32(0.72) + np.float32(0.28) * np.abs(np.sin(phase_base * np.float32(0.5)))
            wire_scale = np.float32(s["wires_w"] * (1.20 - 0.55 * r_frac))
            env_m = w_rise * np.exp(-t_w / np.float32(0.105 * (1.0 - 0.25 * r_frac))) * buzz
            env_h = w_rise * np.exp(-t_w / np.float32(0.075 * (1.0 - 0.20 * r_frac))) * buzz
            sig_l = (
                sig_l
                + (np.float32(0.65) * s["w_mid"][:, 0] * env_m + np.float32(0.55) * s["w_hi"][:, 0] * env_h)
                * wire_scale
            )
            sig_r = (
                sig_r
                + (np.float32(0.65) * s["w_mid"][:, 1] * env_m + np.float32(0.55) * s["w_hi"][:, 1] * env_h)
                * wire_scale
            )

        pan = s["pan"]
        st = np.empty((len(t), 2), dtype=np.float32)
        st[:, 0] = sig_l * np.float32(np.cos(pan * np.pi * 0.5))
        st[:, 1] = sig_r * np.float32(np.sin(pan * np.pi * 0.5))
        st = np.tanh(st / np.float32(max(float(np.abs(st).max()), 1e-9)) * np.float32(1.25))
        # Subtle 4-tap wooden studio room early reflections glue the kit into a cohesive acoustic space
        st = self._add_studio_room(st, wet=0.14 if name != "kick" else 0.07)
        pk = max(float(np.abs(st).max()), 1e-9)
        return (st / np.float32(pk)) * np.float32(s["mix_gain"])

    @staticmethod
    def _add_studio_room(st: np.ndarray, *, wet: float = 0.12) -> np.ndarray:
        """Fast 4-tap stereo early-reflection wooden room sheen (<0.2 ms)."""
        n = len(st)
        out = st.copy()
        for delay_ms, g_l, g_r in ((6.8, 0.45, 0.25), (12.4, 0.22, 0.40), (19.6, 0.28, 0.18), (28.5, 0.14, 0.22)):
            d = int(delay_ms * 1e-3 * SAMPLE_RATE)
            if d < n:
                out[d:, 0] += st[:-d, 1] * np.float32(wet * g_l)
                out[d:, 1] += st[:-d, 0] * np.float32(wet * g_r)
        return out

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
            # Default pad/key hit: realistic bow (r~0.55) for cymbals, near-center (r~0.12) for drumheads
            center, axis, max_rad = self.part_geom[name]
            verts = patch.mesh.vertices
            rel = verts - center
            rads = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1) / max_rad
            target_r = 0.55 if name in CYMBAL_GEOMETRY else 0.12
            hit_pos = verts[int(np.argmin(np.abs(rads - target_r)))]
        near, _, weights = patch.project(hit_pos)
        r_frac = self.radial_fraction(name, near)
        zone = self.strike_zone(name, r_frac)
        imp = (0.015 if name in CYMBAL_GEOMETRY else 0.022) * strength
        self.v[name] += -imp * weights
        if name in CYMBAL_GEOMETRY:
            voice = self._synthesize_cymbal_hit(name, weights, r_frac)
        else:
            voice = self._synthesize_drum_hit(name, weights, r_frac)
        audio.trigger_voice(voice, gain=strength)
        self.hit_events[name] = (near.copy(), time.perf_counter())
        return f"Hit {name} [{zone}, r={r_frac:.2f}] (f0={patch.frequency[0]:.1f} Hz)"

    def step_visuals(self, dt_s: float) -> None:
        now = time.perf_counter()
        for name, patch in self.patches.items():
            if not (self.q[name].any() or self.v[name].any()):
                continue
            omega = 2.0 * np.pi * patch.frequency
            damp = 0.016 if name in CYMBAL_GEOMETRY else 0.028
            w_vis = omega * 0.14
            wd = w_vis * np.sqrt(max(1.0 - damp**2, 1e-6))
            env = np.exp(-damp * omega * dt_s)
            th = wd * dt_s
            q0, v0 = self.q[name], self.v[name]
            q1 = env * (q0 * np.cos(th) + (v0 / np.maximum(wd, 1.0)) * np.sin(th))
            v1 = env * (v0 * np.cos(th) - q0 * wd * np.sin(th))
            self.q[name], self.v[name] = q1, v1
            if np.abs(q1).max() < 1e-7 and np.abs(v1).max() < 1e-5:
                self.q[name][:] = 0.0
                self.v[name][:] = 0.0
        self.hit_events = {k: v for k, v in self.hit_events.items() if now - v[1] < 0.35}

    def draw_overlay(self, bgr: np.ndarray, K: np.ndarray, T_ext: np.ndarray, hover_name: str | None) -> np.ndarray:
        """Fast 60 FPS 3D-projected modal vibration overlay directly on the photorealistic Genesis backdrop."""
        out = bgr.copy()
        now = time.perf_counter()

        for name in KIT_ORDER:
            patch = self.patches[name]
            q_vec = self.q[name]
            active = bool(q_vec.any())
            if active:
                u = patch.vectors @ q_vec
                u_abs = np.abs(u)
                u_max = float(u_abs.max())
                if u_max > 1.5e-5:
                    # Project deformed 3D surface points with significant modal displacement
                    is_cym = name in CYMBAL_GEOMETRY
                    gain = 22.0 if not is_cym else 32.0
                    verts = patch.mesh.vertices + patch.mesh.vertex_normals * np.clip(u * gain, -0.02, 0.02)[:, None]
                    uv, _ = project_points(verts, K, T_ext)
                    # Draw glowing translucent modal wave overlay on active vertices
                    mask = u_abs > 0.12 * u_max
                    pts_2d = np.round(uv[mask]).astype(int)
                    vals = np.clip(u[mask] / max(u_max, 1e-5), -1.0, 1.0)
                    heat = out.copy()
                    for (px, py), val in zip(pts_2d[::2], vals[::2]):
                        if 0 <= px < W and 0 <= py < H:
                            # BGR: orange (+u) vs sky-cyan (-u)
                            color = (24, 115, 250) if val >= 0 else (250, 195, 45)
                            cv2.circle(heat, (int(px), int(py)), 5 if abs(val) > 0.5 else 3, color, -1, cv2.LINE_AA)
                    alpha = min(0.62, u_max * 650.0)
                    cv2.addWeighted(heat, alpha, out, 1.0 - alpha, 0, out)

            # Expanding shockwave ring & impact point flash on strike
            if name in self.hit_events:
                pos, t0 = self.hit_events[name]
                age = (now - t0) / 0.35
                uv_hit, _ = project_points(pos.reshape(1, 3), K, T_ext)
                hx, hy = round(float(uv_hit[0, 0])), round(float(uv_hit[0, 1]))
                if 0 <= hx < W and 0 <= hy < H:
                    ring_r = int(8 + age * 44)
                    col = (120, 245, 110) if age < 0.4 else (80, 200, 255)
                    cv2.circle(out, (hx, hy), ring_r, col, 2, cv2.LINE_AA)
                    if age < 0.45:
                        cv2.circle(out, (hx, hy), max(3, int(9 * (1.0 - age))), (120, 255, 130), -1, cv2.LINE_AA)

            # Crisp hover rim highlight
            if name == hover_name:
                uv_rim, _ = project_points(self.rim_loops[name], K, T_ext)
                poly = np.round(uv_rim).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [poly], True, (60, 205, 255), 2, cv2.LINE_AA)
        return out


class InteractiveStrings:
    """Real-time 60 FPS mouse-strummed guitar or bass powered live in the 48 kHz audio thread."""

    def __init__(self, case: str, device: str):
        self.case = case
        self.spec = load_spec(case)
        self.structure_glb = get_asset_path(f"objects/instruments/{case}/structure.glb")
        self.active_glb = None  # Strings are drawn live over the photorealistic guitar/bass body
        self.names = sorted(self.spec["parts"], key=lambda k: int(k.split("_")[1]))
        self.notes = STRING_NOTES[case]
        self.device = device
        self.n_intervals = 32
        self.pick_radius = 0.0045
        self.wires, self.solvers, self.s2ls, self.p0s, self.p1s = [], [], [], [], []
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

        self.disp = [np.zeros((self.n_intervals + 1, 2), dtype=np.float32) for _ in self.names]
        self.active = [False] * len(self.names)
        self.pending_plucks: list[tuple[float, float] | None] = [None] * len(self.names)
        self.last_pick_flash: tuple[np.ndarray, float] | None = None
        self._lock = threading.Lock()
        self._lp_sos = butter(2, 6500.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2, 2), dtype=float)

    def pick(self, ray_o: np.ndarray, ray_d: np.ndarray) -> tuple[int, float, np.ndarray] | None:
        best_dist, best = 0.022, None
        for idx in range(len(self.names)):
            dist, t_seg, pt = ray_segment_distance(ray_o, ray_d, self.p0s[idx], self.p1s[idx])
            if dist < best_dist:
                best_dist = dist
                best = (idx, t_seg, pt)
        return best

    def pluck(self, idx: int, frac_x: float = 0.18, direction: float = 1.0) -> str:
        # Snap pick x to the nearest interior finite-difference node so narrow picks always engage.
        node_idx = max(2, min(self.n_intervals - 2, round(frac_x * self.n_intervals)))
        x_m = node_idx * (self.wires[idx].length / self.n_intervals)
        with self._lock:
            self.pending_plucks[idx] = (x_m, 1.0 if direction >= 0 else -1.0)
            self.active[idx] = True
            pt = (self.s2ls[idx] @ [x_m, 0.0, 0.0, 1.0])[:3]
            self.last_pick_flash = (pt, time.perf_counter())
        return f"Pluck {self.names[idx]} ({self.notes[idx]}, x={frac_x:.2f}, {self.wires[idx].pitch:.1f} Hz)"

    def audio_callback(self, n_samples: int) -> np.ndarray:
        """Runs directly in the 48 kHz audio thread for glitch-free, zero-dropout real-time strings."""
        stereo = np.zeros((n_samples, 2), dtype=np.float32)
        n_str = len(self.names)
        gain = 0.32 if self.case == "guitar" else 0.16
        for idx in range(n_str):
            with self._lock:
                req = self.pending_plucks[idx]
                self.pending_plucks[idx] = None
                is_active = self.active[idx]
            if req is None and not is_active:
                continue
            solver = self.solvers[idx]
            if req is not None:
                x_m, sgn = req
                start_s = np.array([[x_m, -0.0055 * sgn, 0.0008]])
                end_s = np.array([[x_m, 0.0055 * sgn, 0.0008]])
                n_sw = min(192, n_samples)
                tr1 = solver.advance(n_sw, start=start_s, end=end_s, radius=self.pick_radius, trace_stride=n_sw)
                bf1 = tr1.bridge[0, :, 0, :].cpu().numpy()
                disp = tr1.displacement[0, -1, 0].cpu().numpy().T
                rem = n_samples - n_sw
                if rem > 0:
                    tr2 = solver.advance(rem, trace_stride=rem)
                    bf = np.vstack([bf1, tr2.bridge[0, :, 0, :].cpu().numpy()])
                    disp = tr2.displacement[0, -1, 0].cpu().numpy().T
                else:
                    bf = bf1
            else:
                tr = solver.advance(n_samples, trace_stride=n_samples)
                bf = tr.bridge[0, :, 0, :].cpu().numpy()
                disp = tr.displacement[0, -1, 0].cpu().numpy().T
            self.disp[idx] = disp.astype(np.float32)
            if float(np.abs(bf).max()) < 1.0e-4 and float(np.abs(disp).max()) < 1.0e-6:
                self.active[idx] = False
                self.disp[idx][:] = 0.0
                continue
            sig = (bf[:, 0] * 0.78 + bf[:, 1] * 0.58) * gain
            pan = 0.25 + 0.50 * (idx / max(n_str - 1, 1))
            stereo[:, 0] += sig * np.cos(pan * np.pi * 0.5)
            stereo[:, 1] += sig * np.sin(pan * np.pi * 0.5)
        filtered, self._lp_zi = sosfilt(self._lp_sos, stereo, axis=0, zi=self._lp_zi)
        return filtered.astype(np.float32)

    def draw_overlay(self, bgr: np.ndarray, K: np.ndarray, T_ext: np.ndarray, hover_idx: int | None) -> np.ndarray:
        """Fast 60 FPS 3D-projected vibrating strings directly over the photorealistic guitar/bass body."""
        out = bgr.copy()
        for idx in range(len(self.names)):
            disp = self.disp[idx]
            n = len(disp)
            x = np.linspace(0.0, self.wires[idx].length, n)
            gain = 7.5
            pts_s = np.column_stack([x, disp[:, 0] * gain, disp[:, 1] * gain, np.ones(n)])
            pts_w = (pts_s @ self.s2ls[idx].T)[:, :3]
            uv, _ = project_points(pts_w, K, T_ext)
            poly = np.round(uv).astype(np.int32).reshape(-1, 1, 2)
            amp = float(np.linalg.norm(disp, axis=1).max())
            if idx == hover_idx:
                cv2.polylines(out, [poly], False, (60, 210, 255), 3, cv2.LINE_AA)
            elif amp > 2e-4:
                t = min(amp / 0.004, 1.0)
                col = (int(190 * (1 - t) + 35 * t), int(215 * (1 - t) + 145 * t), int(235 * (1 - t) + 255 * t))
                cv2.polylines(out, [poly], False, col, 2 + int(t > 0.35), cv2.LINE_AA)
            else:
                cv2.polylines(out, [poly], False, (180, 200, 220), 1, cv2.LINE_AA)

        if self.last_pick_flash is not None:
            pt, t0 = self.last_pick_flash
            age = (time.perf_counter() - t0) / 0.22
            if age < 1.0:
                uv_p, _ = project_points(pt.reshape(1, 3), K, T_ext)
                px, py = round(float(uv_p[0, 0])), round(float(uv_p[0, 1]))
                cv2.circle(out, (px, py), int(6 + age * 14), (110, 250, 130), 2, cv2.LINE_AA)
            else:
                self.last_pick_flash = None
        return out


class InteractiveBowed:
    """Real-time 60 FPS mouse-bowed violin or cello powered live in the 48 kHz audio thread."""

    SCALE_KEYS: ClassVar[dict[int, float]] = {
        ord("a"): 0.0,
        ord("s"): 2.0,
        ord("d"): 4.0,
        ord("f"): 5.0,
        ord("g"): 7.0,
        ord("h"): 9.0,
        ord("j"): 11.0,
        ord("k"): 12.0,
    }

    def __init__(self, case: str):
        self.case = case
        self.spec = load_spec(case)
        self.structure_glb = get_asset_path(f"objects/instruments/{case}/structure.glb")
        self.active_glb = None
        self.solver = BowedStringSolver(case, radiation="corpus", seed=7)
        self.names = [s["name"] for s in self.spec["strings"]]
        self.notes = tuple(self.names)
        self.p_bridge = [np.asarray(s["bridge_xyz"], dtype=float) for s in self.spec["strings"]]
        self.p_nut = [np.asarray(s["nut_xyz"], dtype=float) for s in self.spec["strings"]]
        self.scale_len = float(self.solver.spec.scale_length)

        self._lock = threading.Lock()
        self.active_string = 2  # A4 on violin, D3 on cello
        self.bow_frac = 0.11  # default playing point from bridge
        self.bow_vel = 0.0
        self.bow_force = 0.0
        self.bow_active = False
        self.bow_auto_until = 0.0
        self.bow_x_offset = 0.0  # visual sliding offset of 3D wooden bow along X (m)
        self.finger_semi: float | None = None
        self.vibrato = True
        self._bow_phase = 0.0
        self._vib_phase = 0.0
        self._demo_notes: list[tuple[float, float, int, float, float, float, bool]] = []
        self._demo_start = 0.0
        self.profiles = [np.zeros(33, dtype=np.float32) for _ in range(4)]

    def _base_force(self, s_idx: int, bow_frac: float) -> float:
        """Schelleng-matched optimal singing bow force (N) for string ``s_idx`` at fraction ``bow_frac``."""
        z_str = self.solver.spec.strings[s_idx].impedance
        # Lighter force over fingerboard (sul tasto), firmer near bridge (sul ponticello)
        f_nom = (1.15 if self.case == "violin" else 0.95) * z_str
        return float(np.clip(f_nom * ((0.11 / max(bow_frac, 0.045)) ** 0.55), 0.18, 2.2))

    def pick(self, ray_o: np.ndarray, ray_d: np.ndarray) -> tuple[int, float, np.ndarray] | None:
        best_dist = 0.028 if self.case == "violin" else 0.045
        best = None
        for idx in range(4):
            dist, t_seg, pt = ray_segment_distance(ray_o, ray_d, self.p_bridge[idx], self.p_nut[idx])
            if dist < best_dist:
                best_dist = dist
                best = (idx, t_seg, pt)
        return best

    def zone_label(self, frac_from_bridge: float) -> str:
        if frac_from_bridge < 0.085:
            return "sul ponticello"
        if frac_from_bridge < 0.24:
            return "bow zone"
        if frac_from_bridge < 0.34:
            return "sul tasto"
        semi = -12.0 * math.log2(max(frac_from_bridge, 0.12))
        return f"finger +{semi:.1f}st"

    def interact(self, s_idx: int, frac_from_bridge: float, dx: float, *, is_drag: bool) -> str:
        """Mouse press/drag on string ``s_idx``: bow zone drives speed/tone, upper board stops pitch."""
        now = time.perf_counter()
        with self._lock:
            self._demo_notes.clear()
            self.active_string = s_idx
            self.bow_active = True
            self.bow_auto_until = now + 0.24
            if frac_from_bridge < 0.34:
                # Bowing zone (sul ponticello -> normal -> sul tasto)
                self.bow_frac = float(np.clip(frac_from_bridge, 0.045, 0.26))
                if is_drag and abs(dx) > 0.5:
                    target_v = float(np.clip(dx * 0.032, -0.45, 0.45))
                    if abs(target_v) < 0.14:
                        target_v = math.copysign(0.18, target_v)
                    self.bow_vel = 0.55 * self.bow_vel + 0.45 * target_v
                elif not is_drag:
                    self.bow_vel = 0.24 if self.bow_vel <= 0.0 else -0.24
                self.bow_force = self._base_force(s_idx, self.bow_frac)
                zone = self.zone_label(self.bow_frac)
                semi_str = f" +{self.finger_semi:.1f}st" if self.finger_semi is not None else ""
                return f"Bow {self.names[s_idx]}{semi_str} [{zone}] v={self.bow_vel:+.2f} m/s"
            # Fingerboard zone: continuous finger stopping + smooth auto-bow
            semi = float(np.clip(-12.0 * math.log2(max(frac_from_bridge, 0.20)), 0.0, 15.0))
            self.finger_semi = semi if semi > 0.25 else None
            self.bow_frac = 0.11
            if abs(self.bow_vel) < 0.14:
                self.bow_vel = 0.23
            self.bow_force = self._base_force(s_idx, self.bow_frac)
            f_note = self.solver.spec.strings[s_idx].pitch * (2.0 ** (semi / 12.0))
            return f"Stop {self.names[s_idx]} +{semi:.1f} st ({f_note:.1f} Hz){' [vib]' if self.vibrato else ''}"

    def release_bow(self) -> None:
        with self._lock:
            self.bow_active = False

    def bow_open(self, s_idx: int, semi: float | None = None, duration: float = 0.55) -> str:
        """Trigger a smooth timed bow stroke on string ``s_idx`` (used by pads, 1-4, and scale keys)."""
        now = time.perf_counter()
        with self._lock:
            self._demo_notes.clear()
            self.active_string = s_idx
            self.finger_semi = semi
            self.bow_frac = 0.11
            self.bow_vel = -0.23 if self.bow_vel > 0.0 else 0.23
            self.bow_force = self._base_force(s_idx, self.bow_frac)
            self.bow_active = False
            self.bow_auto_until = now + duration
        f_hz = self.solver.spec.strings[s_idx].pitch * (2.0 ** ((semi or 0.0) / 12.0))
        lbl = f"+{semi:.0f}st " if semi else ""
        return f"Bow {self.names[s_idx]} {lbl}({f_hz:.1f} Hz)"

    def pluck_pizz(self, s_idx: int) -> str:
        with self._lock:
            self._demo_notes.clear()
            self.active_string = s_idx
            self.bow_active = False
            self.bow_auto_until = 0.0
            self.solver.pluck(s_idx, fraction=0.22, velocity=0.45)
        return f"Pizzicato {self.names[s_idx]} ({self.solver.spec.strings[s_idx].pitch:.1f} Hz)"

    def start_demo(self) -> str:
        """Queue a live bowed musical phrase (violin A-major singing line or cello Bach arpeggio)."""
        now = time.perf_counter()
        if self.case == "violin":
            seq = [
                # (t0, t1, string, semitones, bow_vel, bow_frac, vibrato)
                (0.00, 0.55, 2, 0.0, 0.24, 0.11, False),  # A4
                (0.56, 1.08, 2, 2.0, -0.24, 0.11, False),  # B4
                (1.09, 1.62, 2, 4.0, 0.25, 0.105, False),  # C#5
                (1.63, 2.55, 2, 5.0, -0.24, 0.11, True),  # D5 (vibrato)
                (2.58, 3.25, 3, 0.0, 0.22, 0.06, False),  # E5 (sul ponticello!)
                (3.28, 4.15, 2, 0.0, -0.22, 0.14, True),  # A4 (warm sul tasto)
            ]
        else:
            seq = [
                (0.00, 0.44, 0, 0.0, 0.20, 0.11, False),  # C2
                (0.45, 0.84, 1, 0.0, -0.22, 0.105, False),  # G2
                (0.85, 1.32, 2, 2.0, 0.23, 0.10, True),  # E3
                (1.33, 1.72, 2, 0.0, -0.21, 0.105, False),  # D3
                (1.73, 2.18, 2, 2.0, 0.22, 0.10, False),  # E3
                (2.19, 2.58, 1, 0.0, -0.21, 0.11, False),  # G2
                (2.59, 3.55, 3, 0.0, 0.22, 0.10, True),  # A3 (vibrato)
            ]
        with self._lock:
            self._demo_notes = seq
            self._demo_start = now
        return f"Playing live bowed {self.case} phrase..."

    def audio_callback(self, n_samples: int) -> np.ndarray:
        """Runs directly in the 48 kHz audio thread (~1 ms per 21 ms block with Quadrants!)."""
        dt = n_samples / SAMPLE_RATE
        now = time.perf_counter()
        bow_contacts: list[BowContact] = []
        finger_contacts: list[FingerContact] = []

        with self._lock:
            demo_hit = None
            if self._demo_notes:
                t_rel = now - self._demo_start
                for note in self._demo_notes:
                    if note[0] <= t_rel <= note[1]:
                        demo_hit = (note, t_rel)
                        break
                if t_rel > self._demo_notes[-1][1] + 0.1:
                    self._demo_notes.clear()

            if demo_hit is not None:
                (t0, t1, s_idx, semi, vb, bf, vib), t_rel = demo_hit
                env = min(1.0, (t_rel - t0) / 0.05) * min(1.0, (t1 - t_rel) / 0.04)
                self.active_string = s_idx
                self.bow_frac = bf
                self.bow_vel = vb * max(env, 0.2)
                self.bow_force = self._base_force(s_idx, bf) * env
                self.finger_semi = semi if semi > 0.0 else None
                self._vib_phase += 2.0 * math.pi * (5.5 if self.case == "violin" else 5.0) * dt
                bow_contacts.append(BowContact(s_idx, self.bow_vel, self.bow_force, bf * self.scale_len))
                if semi > 0.0:
                    semi_eff = semi + (0.20 * math.sin(self._vib_phase) if vib and (t_rel - t0) > 0.12 else 0.0)
                    pos_nut = self.scale_len * (1.0 - 2.0 ** (-semi_eff / 12.0))
                    finger_contacts.append(FingerContact(s_idx, pos_nut, 3.0))
                self.bow_x_offset = float(np.clip(self.bow_x_offset + self.bow_vel * dt * 0.6, -0.18, 0.18))
            elif self.bow_active or now < self.bow_auto_until:
                s_idx = self.active_string
                # Gentle natural bow oscillation when holding click still without fast mouse drag
                self._bow_phase += dt
                vb = self.bow_vel
                if self.bow_active and abs(vb) < 0.12:
                    vb = 0.22 * math.sin(self._bow_phase * 2.4)
                fb = self._base_force(s_idx, self.bow_frac)
                if not self.bow_active:
                    rem = max(0.0, self.bow_auto_until - now)
                    fb *= min(1.0, rem / 0.06)
                bow_contacts.append(BowContact(s_idx, vb, fb, self.bow_frac * self.scale_len))
                if self.finger_semi is not None and self.finger_semi > 0.05:
                    self._vib_phase += 2.0 * math.pi * (5.5 if self.case == "violin" else 5.0) * dt
                    semi_eff = self.finger_semi + (0.18 * math.sin(self._vib_phase) if self.vibrato else 0.0)
                    pos_nut = self.scale_len * (1.0 - 2.0 ** (-semi_eff / 12.0))
                    finger_contacts.append(FingerContact(s_idx, pos_nut, 3.0))
                self.bow_x_offset = float(np.clip(self.bow_x_offset + vb * dt * 0.6, -0.18, 0.18))
            else:
                self.bow_vel *= 0.88
                self.bow_x_offset *= 0.94

            stereo = self.solver.step(n_samples, bow_contacts=bow_contacts, finger_contacts=finger_contacts)
            for i in range(4):
                self.profiles[i] = self.solver.string_profile(i, 33)
        return stereo

    def draw_overlay(self, bgr: np.ndarray, K: np.ndarray, T_ext: np.ndarray, hover_idx: int | None) -> np.ndarray:
        """Draw the 4 arched vibrating strings, glowing fingerboard stop dot, and animated 3D wooden bow."""
        out = bgr.copy()
        now = time.perf_counter()
        with self._lock:
            profs = [p.copy() for p in self.profiles]
            act_s = self.active_string
            b_frac = self.bow_frac
            b_off = self.bow_x_offset
            b_on = self.bow_active or now < self.bow_auto_until or bool(self._demo_notes)
            f_semi = self.finger_semi

        for idx in range(4):
            p0, p1 = self.p_bridge[idx], self.p_nut[idx]
            ts = np.linspace(0.0, 1.0, len(profs[idx]))[:, None]
            pts = p0[None, :] * (1.0 - ts) + p1[None, :] * ts
            # Vibrate laterally along X (bowing plane)
            gain = 14.0 if self.case == "violin" else 10.0
            pts[:, 0] += np.clip(profs[idx] * gain, -0.008, 0.008)
            uv, _ = project_points(pts, K, T_ext)
            poly = np.round(uv).astype(np.int32).reshape(-1, 1, 2)
            amp = float(np.abs(profs[idx]).max())
            if idx == hover_idx:
                cv2.polylines(out, [poly], False, (60, 210, 255), 3, cv2.LINE_AA)
            elif amp > 6e-5 or (b_on and idx == act_s):
                glow = min(amp / 0.0008, 1.0)
                col = (
                    int(195 * (1 - glow) + 45 * glow),
                    int(215 * (1 - glow) + 175 * glow),
                    int(235 * (1 - glow) + 255 * glow),
                )
                cv2.polylines(out, [poly], False, col, 2 + int(glow > 0.3), cv2.LINE_AA)
            else:
                cv2.polylines(out, [poly], False, (190, 205, 220), 1, cv2.LINE_AA)

        # Draw active left-hand fingertip marker on the fingerboard
        if f_semi is not None and f_semi > 0.05:
            frac_br = 2.0 ** (-f_semi / 12.0)
            p_fin = self.p_bridge[act_s] * (1.0 - frac_br) + self.p_nut[act_s] * frac_br
            uv_f, _ = project_points(p_fin.reshape(1, 3), K, T_ext)
            fx, fy = round(float(uv_f[0, 0])), round(float(uv_f[0, 1]))
            cv2.circle(out, (fx, fy), 7, (255, 220, 70), -1, cv2.LINE_AA)
            cv2.circle(out, (fx, fy), 10, (255, 240, 160), 1, cv2.LINE_AA)

        # Draw live animated 3D pernambuco bow & white horsehair ribbon gliding across the active string!
        p_contact = self.p_bridge[act_s] * (1.0 - b_frac) + self.p_nut[act_s] * b_frac
        bow_half = 0.24 if self.case == "violin" else 0.34
        y_pull = -0.006 if b_on else -0.022
        hair_l = p_contact + np.array([-bow_half + b_off, y_pull, 0.0])
        hair_r = p_contact + np.array([bow_half + b_off, y_pull, 0.0])
        stick_off = np.array([0.0, -0.009, 0.011 if self.case == "violin" else 0.016])
        uv_b, _ = project_points(np.vstack([hair_l, hair_r, hair_l + stick_off, hair_r + stick_off]), K, T_ext)
        p_hl, p_hr, p_sl, p_sr = [tuple(np.round(pt).astype(int)) for pt in uv_b]
        # Horsehair ribbon (ivory white) + pernambuco wood stick (rich reddish brown) + frog cap
        cv2.line(out, p_hl, p_hr, (242, 244, 248) if b_on else (150, 155, 165), 2, cv2.LINE_AA)
        cv2.line(out, p_sl, p_sr, (48, 82, 165), 4, cv2.LINE_AA)
        cv2.line(out, p_hl, p_sl, (28, 28, 32), 4, cv2.LINE_AA)
        cv2.line(out, p_hr, p_sr, (235, 238, 242), 2, cv2.LINE_AA)
        if b_on:
            uv_c, _ = project_points(p_contact.reshape(1, 3), K, T_ext)
            cx, cy = round(float(uv_c[0, 0])), round(float(uv_c[0, 1]))
            cv2.circle(out, (cx, cy), 5, (80, 255, 170), -1, cv2.LINE_AA)
        return out


class InteractiveTunedPercussion:
    """Real-time 48 kHz tuned percussion (glockenspiel, marimba, vibraphone, timpani) with 3D strike picking."""

    SCALE_KEYS: ClassVar[dict[int, int]] = {
        ord("a"): 0,
        ord("s"): 2,
        ord("d"): 4,
        ord("f"): 5,
        ord("g"): 7,
        ord("h"): 9,
        ord("j"): 11,
        ord("k"): 12,
    }

    def __init__(self, case: str):
        self.case = case
        self.is_timpani = case == "timpani"
        self.structure_glb = get_asset_path(f"objects/instruments/{case}/structure.glb")
        self.active_glb: str | None = None
        spec = load_spec(case)
        self.bars_meta: list[dict[str, Any]] = spec["bars"]
        self.solver = TunedPercussionSolver(case)
        self.names = [b["name"] for b in self.bars_meta]
        self.p0 = [np.asarray(b["p0_xyz"], dtype=float) for b in self.bars_meta]
        self.p1 = [np.asarray(b["p1_xyz"], dtype=float) for b in self.bars_meta]
        self.centers = [np.asarray(b["center_xyz"], dtype=float) for b in self.bars_meta]
        self.widths = [float(b.get("width_m", 0.04)) for b in self.bars_meta]
        self.radii = [float(b.get("radius_m", 0.35)) for b in self.bars_meta]

        default_m = self.solver.spec.default_mallet
        self.mallet_idx = MALLET_CYCLE.index(default_m) if default_m in MALLET_CYCLE else 0
        self.tremolo_on = case == "vibraphone"
        self.sustain_on = True
        self.active_kettle = 0
        self.kettle_semi = [0.0] * len(self.bars_meta)
        self.base_pitches = self.solver.pitches.copy()
        self._lock = threading.Lock()
        self._impacts: list[dict[str, Any]] = []
        self._bar_glow = np.zeros(len(self.bars_meta), dtype=float)
        # (t_sec, bar_idx, pos, velocity, pitch_semi_or_None)
        self._demo_events: list[tuple[float, int, float, float, float | None]] = []
        self._demo_start = 0.0
        self._demo_idx = 0

        if self.is_timpani:
            self.pad_bar_indices = list(range(len(self.bars_meta)))
        else:
            major = (0, 2, 4, 5, 7, 9, 11, 12)
            self.pad_bar_indices = [min(s, len(self.bars_meta) - 1) for s in major]

    @property
    def mallet_name(self) -> str:
        return MALLET_CYCLE[self.mallet_idx]

    def cycle_mallet(self) -> str:
        self.mallet_idx = (self.mallet_idx + 1) % len(MALLET_CYCLE)
        m = MALLET_MATERIALS[self.mallet_name]
        return f"Mallet: {m.name} (contact={m.contact_ms:.2f} ms)"

    def toggle_tremolo(self) -> str:
        with self._lock:
            self.tremolo_on = not self.tremolo_on
        return f"Vibraphone motor tremolo {'ON (5.4 Hz)' if self.tremolo_on else 'OFF'}"

    def toggle_sustain(self) -> str:
        with self._lock:
            self.sustain_on = not self.sustain_on
        return f"Sustain pedal {'DOWN (ring)' if self.sustain_on else 'UP (damped)'}"

    def bend_timpani_pedal(self, delta_semi: float) -> str:
        if not self.is_timpani:
            return ""
        with self._lock:
            k = self.active_kettle
            self.kettle_semi[k] = float(np.clip(self.kettle_semi[k] + delta_semi, -4.0, 5.0))
            new_hz = float(self.base_pitches[k]) * (2.0 ** (self.kettle_semi[k] / 12.0))
            self.solver.set_pitch(k, new_hz)
        return f"Timpano {self.names[k]} pedal: {self.kettle_semi[k]:+.1f} st ({new_hz:.1f} Hz)"

    def pick(self, ray_o: np.ndarray, ray_d: np.ndarray) -> tuple[int, float, np.ndarray] | None:
        if abs(ray_d[2]) < 1e-6:
            return None
        best_t = float("inf")
        best: tuple[int, float, np.ndarray] | None = None
        if self.is_timpani:
            for idx, (c, r) in enumerate(zip(self.centers, self.radii, strict=True)):
                t = float((c[2] - ray_o[2]) / ray_d[2])
                if t <= 0.0 or t >= best_t:
                    continue
                pt = ray_o + t * ray_d
                dist = math.hypot(float(pt[0] - c[0]), float(pt[1] - c[1]))
                if dist <= r * 1.03:
                    best_t = t
                    best = (idx, float(np.clip(dist / max(r, 1e-4), 0.0, 0.95)), pt)
            return best
        for idx, (p0, p1, c, w) in enumerate(zip(self.p0, self.p1, self.centers, self.widths, strict=True)):
            t = float((c[2] - ray_o[2]) / ray_d[2])
            if t <= 0.0 or t >= best_t:
                continue
            pt = ray_o + t * ray_d
            if abs(float(pt[0] - c[0])) <= 0.56 * w:
                span_y = float(p1[1] - p0[1])
                y_frac = float((pt[1] - p0[1]) / max(abs(span_y), 1e-6))
                if -0.04 <= y_frac <= 1.04:
                    best_t = t
                    best = (idx, float(np.clip(y_frac, 0.02, 0.98)), pt)
        return best

    def zone_label(self, pos: float) -> str:
        if self.is_timpani:
            if pos < 0.25:
                return "center (muffled)"
            if 0.55 <= pos <= 0.82:
                return "playing zone"
            if pos > 0.82:
                return "rim (bright)"
            return "mid-head"
        if 0.36 <= pos <= 0.64:
            return "center (pure)"
        if (0.15 <= pos <= 0.30) or (0.70 <= pos <= 0.85):
            return "nodal pin (muted)"
        return "end (bright)"

    def strike(
        self, bar_idx: int, pos: float | None = None, hit_pt: np.ndarray | None = None, velocity: float = 0.92
    ) -> str:
        if pos is None:
            pos = 0.72 if self.is_timpani else 0.50
        if hit_pt is None:
            if self.is_timpani:
                hit_pt = self.centers[bar_idx] + np.array([0.0, -pos * self.radii[bar_idx], 0.0])
            else:
                hit_pt = self.p0[bar_idx] * (1.0 - pos) + self.p1[bar_idx] * pos
        with self._lock:
            self._demo_events.clear()
            self.active_kettle = bar_idx
            self.solver.strike(bar_idx, position=pos, impulse=velocity, mallet=self.mallet_name)
            self._bar_glow[bar_idx] = 1.0
            self._impacts.append({"pt": hit_pt.copy(), "t": 0.0, "bar": bar_idx})
            hz = float(self.solver.pitches[bar_idx])
        return f"Strike {self.names[bar_idx]} ({hz:.1f} Hz) [{self.zone_label(pos)}]  |  mallet={self.mallet_name}"

    def start_demo(self) -> str:
        now = time.perf_counter()
        if self.case == "glockenspiel":
            notes = [0, 4, 7, 12, 16, 19, 24, 19, 16, 12, 14, 17, 21, 24, 28, 31]
            ev: list[tuple[float, int, float, float, float | None]] = [
                (i * 0.14, n, 0.50, 0.88, None) for i, n in enumerate(notes)
            ]
            ev.append((len(notes) * 0.14 + 0.10, 12, 0.224, 0.85, None))
            ev.append((len(notes) * 0.14 + 0.45, 12, 0.50, 0.95, None))
        elif self.case == "marimba":
            notes = [0, 7, 12, 16, 19, 23, 19, 16, 12, 14, 17, 21, 24, 19, 12, 0]
            ev = [(i * 0.15, n, 0.50 if i % 4 != 3 else 0.08, 0.92, None) for i, n in enumerate(notes)]
        elif self.case == "vibraphone":
            ev = [
                (0.00, 0, 0.50, 0.90, None),
                (0.18, 7, 0.50, 0.82, None),
                (0.36, 11, 0.50, 0.85, None),
                (0.54, 14, 0.50, 0.85, None),
                (0.72, 16, 0.50, 0.88, None),
                (1.65, 19, 0.50, 0.82, None),
                (1.85, 23, 0.50, 0.85, None),
                (2.05, 24, 0.50, 0.92, None),
            ]
        else:
            ev = [
                (0.00, 0, 0.72, 0.95, 0.0),
                (0.36, 1, 0.72, 0.90, 0.0),
                (0.72, 2, 0.72, 0.90, 0.0),
                (1.08, 3, 0.72, 0.96, 0.0),
                (1.48, 0, 0.08, 0.88, 0.0),
                (1.92, 0, 0.72, 1.00, 0.0),
            ]
            for step_k in range(1, 17):
                ev.append((2.05 + step_k * 0.07, 0, -1.0, 0.0, step_k * (5.0 / 16.0)))
            ev.append((3.45, 0, 0.72, 0.95, 0.0))
        with self._lock:
            self._demo_events = ev
            self._demo_start = now
            self._demo_idx = 0
        return f"Playing live {self.case} demo phrase..."

    def audio_callback(self, n_samples: int) -> np.ndarray:
        now = time.perf_counter()
        with self._lock:
            if self._demo_events:
                t_rel = now - self._demo_start
                while self._demo_idx < len(self._demo_events) and t_rel >= self._demo_events[self._demo_idx][0]:
                    _, b_i, pos, vel, semi = self._demo_events[self._demo_idx]
                    self._demo_idx += 1
                    if semi is not None and self.is_timpani:
                        self.kettle_semi[b_i] = semi
                        new_hz = float(self.base_pitches[b_i]) * (2.0 ** (semi / 12.0))
                        self.solver.set_pitch(b_i, new_hz)
                        self.active_kettle = b_i
                    if vel > 0.0 and pos >= 0.0:
                        self.solver.strike(b_i, position=pos, impulse=vel, mallet=self.mallet_name)
                        self._bar_glow[b_i] = 1.0
                        pt = (
                            self.centers[b_i] + np.array([0.0, -pos * self.radii[b_i], 0.0])
                            if self.is_timpani
                            else self.p0[b_i] * (1.0 - pos) + self.p1[b_i] * pos
                        )
                        self._impacts.append({"pt": pt.copy(), "t": 0.0, "bar": b_i})
                if self._demo_idx >= len(self._demo_events):
                    self._demo_events.clear()
            return self.solver.step(n_samples, sustain_pedal=self.sustain_on, motor_on=self.tremolo_on)

    def step_visuals(self, dt: float) -> None:
        with self._lock:
            self._bar_glow *= math.exp(-dt * (2.2 if self.case == "vibraphone" else 3.8))
            for imp in self._impacts:
                imp["t"] += dt
            self._impacts = [imp for imp in self._impacts if imp["t"] < 0.42]

    def draw_overlay(self, bgr: np.ndarray, K: np.ndarray, T_ext: np.ndarray, hover_idx: int | None) -> np.ndarray:
        out = bgr.copy()
        with self._lock:
            glows = self._bar_glow.copy()
            impacts = [{"pt": imp["pt"].copy(), "t": imp["t"]} for imp in self._impacts]
            k_pitches = [float(self.solver.pitches[i]) for i in range(len(self.bars_meta))] if self.is_timpani else []
            act_k = self.active_kettle

        if self.is_timpani:
            angs = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
            for idx, (c, r) in enumerate(zip(self.centers, self.radii, strict=True)):
                g = float(glows[idx])
                if g > 0.04 or idx == hover_idx or idx == act_k:
                    ring_w = np.column_stack(
                        [c[0] + r * np.cos(angs), c[1] + r * np.sin(angs), np.full_like(angs, c[2])]
                    )
                    uv, _ = project_points(ring_w, K, T_ext)
                    poly = np.round(uv).astype(np.int32).reshape(-1, 1, 2)
                    if idx == hover_idx:
                        cv2.polylines(out, [poly], True, (60, 215, 255), 2, cv2.LINE_AA)
                        sw = np.column_stack(
                            [c[0] + 0.72 * r * np.cos(angs), c[1] + 0.72 * r * np.sin(angs), np.full_like(angs, c[2])]
                        )
                        uv_s, _ = project_points(sw, K, T_ext)
                        cv2.polylines(
                            out,
                            [np.round(uv_s).astype(np.int32).reshape(-1, 1, 2)],
                            True,
                            (90, 235, 165),
                            1,
                            cv2.LINE_AA,
                        )
                    elif g > 0.04:
                        cv2.polylines(out, [poly], True, (50, int(170 + 80 * g), 255), 2 + int(g > 0.4), cv2.LINE_AA)
                uv_c, _ = project_points(c.reshape(1, 3), K, T_ext)
                lx, ly = round(float(uv_c[0, 0])), round(float(uv_c[0, 1]))
                lbl = f"{self.names[idx]} ({k_pitches[idx]:.1f}Hz)"
                col = (90, 235, 255) if idx == act_k else (215, 222, 232)
                cv2.putText(out, lbl, (lx - 42, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (18, 20, 26), 3, cv2.LINE_AA)
                cv2.putText(out, lbl, (lx - 42, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        else:
            for idx, (p0, p1, w) in enumerate(zip(self.p0, self.p1, self.widths, strict=True)):
                g = float(glows[idx])
                if g <= 0.05 and idx != hover_idx:
                    continue
                hw = 0.5 * w
                corners = np.array(
                    [
                        [p0[0] - hw, p0[1], p0[2] + 0.001],
                        [p0[0] + hw, p0[1], p0[2] + 0.001],
                        [p1[0] + hw, p1[1], p1[2] + 0.001],
                        [p1[0] - hw, p1[1], p1[2] + 0.001],
                    ],
                    dtype=float,
                )
                uv, _ = project_points(corners, K, T_ext)
                poly = np.round(uv).astype(np.int32).reshape(-1, 1, 2)
                if g > 0.05:
                    fill = out.copy()
                    cv2.fillPoly(fill, [poly], (45, 185, 255) if self.case != "vibraphone" else (255, 210, 75))
                    cv2.addWeighted(fill, min(0.45, 0.45 * g), out, 1.0 - min(0.45, 0.45 * g), 0, out)
                if idx == hover_idx:
                    cv2.polylines(out, [poly], True, (60, 225, 255), 2, cv2.LINE_AA)
                    for sn in (0.224, 0.776):
                        pn = p0 * (1.0 - sn) + p1 * sn
                        uv_n, _ = project_points(pn.reshape(1, 3), K, T_ext)
                        cv2.circle(
                            out, (round(float(uv_n[0, 0])), round(float(uv_n[0, 1]))), 4, (70, 90, 255), -1, cv2.LINE_AA
                        )

        for imp in impacts:
            uv_i, _ = project_points(imp["pt"].reshape(1, 3), K, T_ext)
            ix, iy = round(float(uv_i[0, 0])), round(float(uv_i[0, 1]))
            rad_px = max(4, round(6 + imp["t"] * 68))
            cv2.circle(out, (ix, iy), rad_px, (60, 210, 255), 2, cv2.LINE_AA)
        return out


class InteractiveWindBrass:
    """Real-time 48 kHz woodwind/brass playground with live two-way 3D MACGrid aero coupling."""

    SCALE_KEYS: ClassVar[dict[int, int]] = {
        ord("a"): 0,
        ord("s"): 2,
        ord("d"): 4,
        ord("f"): 5,
        ord("g"): 7,
        ord("h"): 9,
        ord("j"): 11,
        ord("k"): 12,
    }

    def __init__(self, case: str):
        self.case = case
        self.structure_glb = get_asset_path(f"objects/instruments/{case}/structure.glb")
        self.active_glb: str | None = None
        spec = load_spec(case)
        self.mp_pos = np.asarray(spec["mouthpiece_xyz"], dtype=float)
        self.mp_dir = np.asarray(spec["mouthpiece_dir"], dtype=float)
        self.bell_pos = np.asarray(spec["bell_xyz"], dtype=float)
        self.bell_dir = np.asarray(spec["bell_dir"], dtype=float)
        self.bell_radius = float(spec.get("bell_radius_m", 0.06))
        self.keys_meta: list[dict[str, Any]] = spec.get("keys", [])
        self.valves_meta: list[dict[str, Any]] = spec.get("valves", [])
        self.slide_p0 = np.asarray(spec["slide_p0_xyz"], dtype=float) if "slide_p0_xyz" in spec else None
        self.slide_p1 = np.asarray(spec["slide_p1_xyz"], dtype=float) if "slide_p1_xyz" in spec else None

        self.solver = WindInstrumentSolver(case, use_quadrants=True)
        self.coupler = AeroWindCoupler(
            self.solver,
            mouthpiece_pos=self.mp_pos,
            mouthpiece_dir=self.mp_dir,
            bell_pos=self.bell_pos,
            bell_dir=self.bell_dir,
            dt=1.0 / 30.0,
            spacing=0.075,
            margin=0.22,
            bell_radius=self.bell_radius,
            nozzle_gain=4.0,
            device="cpu",
        )
        self._aero_tick = 0
        self._cmd_jet = 0.0

        # Build a 2D slice of 3D probe points in the instrument's Y=0 midplane for live aero arrow overlay!
        x_lo = float(min(self.mp_pos[0], self.bell_pos[0]) - 0.14)
        x_hi = float(max(self.mp_pos[0], self.bell_pos[0]) + 0.22)
        z_mid = float(0.5 * (self.mp_pos[2] + self.bell_pos[2]))
        xs = np.linspace(x_lo, x_hi, 14)
        zs = np.linspace(z_mid - 0.16, z_mid + 0.16, 7)
        gx, gz = np.meshgrid(xs, zs, indexing="xy")
        self._slice_pts = np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()])
        self._slice_vels = np.zeros_like(self._slice_pts, dtype=np.float32)

        # Build quick-play notes / pads
        if self.keys_meta:
            self.pad_notes = [(k["name"], float(k["pitch_hz"])) for k in self.keys_meta[:8]]
        elif case == "trumpet":
            self.pad_notes = [
                ("Bb3", 233.08),
                ("C4", 261.63),
                ("D4", 293.66),
                ("Eb4", 311.13),
                ("F4", 349.23),
                ("G4", 392.00),
                ("A4", 440.00),
                ("Bb4", 466.16),
            ]
        elif case == "french_horn":
            self.pad_notes = [
                ("F2", 87.31),
                ("C3", 130.81),
                ("F3", 174.61),
                ("A3", 220.00),
                ("C4", 261.63),
                ("D4", 293.66),
                ("F4", 349.23),
                ("G4", 392.00),
            ]
        else:
            self.pad_notes = [
                ("E2", 82.41),
                ("Bb2", 116.54),
                ("F3", 174.61),
                ("G3", 196.00),
                ("A3", 220.00),
                ("Bb3", 233.08),
                ("C4", 261.63),
                ("D4", 293.66),
            ]

        self._lock = threading.Lock()
        self.blowing = False
        self.auto_until = 0.0
        self.jet_boost = 1.0
        self.crosswind_on = False
        self.vibrato_on = case in ("flute", "oboe")
        if self.vibrato_on:
            self.solver.set_vibrato(0.16, 5.4)
        self.valves = [False, False, False]
        self.partial = self.solver.spec.default_partial
        self.slide_semi = 0.0
        self.hand_stopped = False
        self._target_jet = 0.0
        self._live_flow = AeroFlowState()
        self._active_key: int | None = None
        # (t0, t1, pitch_hz, jet_mul, slide_semi_or_None)
        self._demo_notes: list[tuple[float, float, float, float, float | None]] = []
        self._demo_start = 0.0

    def _nominal_jet(self) -> float:
        return self.solver.spec.nominal_jet_speed * self.jet_boost

    def toggle_crosswind(self) -> str:
        with self._lock:
            self.crosswind_on = not self.crosswind_on
        return f"3D MACGrid crosswind {'ON (9.5 m/s)' if self.crosswind_on else 'OFF'}"

    def toggle_boost(self) -> str:
        with self._lock:
            self.jet_boost = 1.95 if self.jet_boost < 1.3 else 1.0
        if self.case == "flute":
            lbl = "HIGH (2nd-octave jet overblow!)" if self.jet_boost > 1.3 else "NORMAL (1st octave)"
        else:
            lbl = "FORTISSIMO (blazing brassiness!)" if self.jet_boost > 1.3 else "MEZZO-FORTE"
        return f"Aero blowing jet: {lbl}"

    def toggle_vibrato(self) -> str:
        with self._lock:
            self.vibrato_on = not self.vibrato_on
            self.solver.set_vibrato(0.18 if self.vibrato_on else 0.0, 5.4)
        return f"Vibrato {'ON' if self.vibrato_on else 'OFF'}"

    def toggle_hand_stop(self) -> str:
        if self.case != "french_horn":
            return ""
        with self._lock:
            self.hand_stopped = not self.hand_stopped
            self.solver.set_hand_stop(self.hand_stopped)
            hz = self.solver.pitch_hz
        return f"Horn hand-stop {'STOPPED (+1st muted)' if self.hand_stopped else 'OPEN'} ({hz:.1f} Hz)"

    def step_partial(self, delta: int) -> str:
        if self.solver.spec.family != "brass":
            return ""
        with self._lock:
            self.partial = int(np.clip(self.partial + delta, 2, 8))
            if self.case == "trombone":
                hz = self.solver.set_slide(self.slide_semi, partial=self.partial)
            else:
                hz = self.solver.set_valves(*self.valves, partial=self.partial)
        return f"Brass lip partial #{self.partial} ({hz:.1f} Hz)"

    def play_note(self, idx: int, duration: float = 0.85) -> str:
        idx = int(np.clip(idx, 0, len(self.pad_notes) - 1))
        name, hz = self.pad_notes[idx]
        now = time.perf_counter()
        with self._lock:
            self._demo_notes.clear()
            self._active_key = idx
            self.solver.set_pitch(hz)
            self._target_jet = self._nominal_jet()
            self.auto_until = now + duration
        return f"Blow {self.case} {name} ({hz:.1f} Hz)  |  jet={self._target_jet:.1f} m/s"

    def play_scale_semitone(self, semi: int, duration: float = 0.80) -> str:
        base_hz = self.solver.spec.default_pitch_hz
        hz = float(
            np.clip(base_hz * (2.0 ** (semi / 12.0)), self.solver.spec.min_pitch_hz, self.solver.spec.max_pitch_hz)
        )
        now = time.perf_counter()
        with self._lock:
            self._demo_notes.clear()
            self.solver.set_pitch(hz)
            self._target_jet = self._nominal_jet()
            self.auto_until = now + duration
        return f"Blow {self.case} +{semi}st ({hz:.1f} Hz)  |  jet={self._target_jet:.1f} m/s"

    def pick(self, ray_o: np.ndarray, ray_d: np.ndarray) -> tuple[int, float, np.ndarray] | None:
        """Pick keys (woodwinds), valves (trumpet/horn), or continuous slide (trombone)."""
        if self.keys_meta:
            best_d = 0.085
            best: tuple[int, float, np.ndarray] | None = None
            for idx, km in enumerate(self.keys_meta):
                pt = np.asarray(km["xyz"], dtype=float)
                t = max(0.0, float((pt - ray_o) @ ray_d))
                d = float(np.linalg.norm((ray_o + t * ray_d) - pt))
                if d < best_d:
                    best_d = d
                    best = (idx, 0.5, pt)
            if best is not None:
                return best
        if self.valves_meta:
            best_d = 0.085
            best = None
            for idx, vm in enumerate(self.valves_meta):
                pt = np.asarray(vm["xyz"], dtype=float)
                t = max(0.0, float((pt - ray_o) @ ray_d))
                d = float(np.linalg.norm((ray_o + t * ray_d) - pt))
                if d < best_d:
                    best_d = d
                    best = (idx, 0.5, pt)
            if best is not None:
                return best
        if self.slide_p0 is not None and self.slide_p1 is not None:
            dist, t_seg, pt = ray_segment_distance(ray_o, ray_d, self.slide_p0, self.slide_p1)
            if dist < 0.14:
                return (0, t_seg, pt)
        # Generous fallback around instrument body so clicking/dragging anywhere nearby plays immediately
        dist, t_seg, pt = ray_segment_distance(ray_o, ray_d, self.mp_pos, self.bell_pos)
        if dist < 0.24:
            return (-1, t_seg, pt)
        return None

    def zone_label(self, hit_idx: int, frac: float) -> str:
        if self.keys_meta and 0 <= hit_idx < len(self.keys_meta):
            return f"key {self.keys_meta[hit_idx]['name']}"
        if self.valves_meta and 0 <= hit_idx < len(self.valves_meta):
            return f"valve {self.valves_meta[hit_idx]['name']} (-{self.valves_meta[hit_idx]['drop_semitones']}st)"
        if self.case == "trombone" and hit_idx == 0:
            return f"slide pos {1.0 + frac * 6.0:.1f} (-{frac * 6.0:.1f}st)"
        return f"embouchure/body (x={frac:.2f})"

    def interact(self, hit_idx: int, frac: float, my_norm: float, *, is_drag: bool) -> str:
        """Left-click/drag plays live: vertical cursor controls aero jet speed, horizontal controls keys/slide."""
        now = time.perf_counter()
        # Higher cursor (smaller my_norm) = stronger aero blowing jet!
        jet_scale = float(np.clip(1.85 - 1.35 * my_norm, 0.72, 2.15))
        u_jet = self.solver.spec.nominal_jet_speed * jet_scale
        with self._lock:
            self._demo_notes.clear()
            self.blowing = True
            self.auto_until = now + 0.85
            self._target_jet = u_jet
            if self.keys_meta and 0 <= hit_idx < len(self.keys_meta):
                self._active_key = hit_idx
                hz = float(self.keys_meta[hit_idx]["pitch_hz"])
                self.solver.set_pitch(hz)
                return f"Blow {self.keys_meta[hit_idx]['name']} ({hz:.1f} Hz)  |  jet={u_jet:.1f} m/s"
            if self.valves_meta and 0 <= hit_idx < len(self.valves_meta) and not is_drag:
                self.valves[hit_idx] = not self.valves[hit_idx]
                hz = self.solver.set_valves(*self.valves, partial=self.partial)
                v_str = "".join(str(i + 1) for i, v in enumerate(self.valves) if v) or "open"
                return f"Valves [{v_str}] partial #{self.partial} ({hz:.1f} Hz)  |  jet={u_jet:.1f} m/s"
            if self.case == "trombone" and hit_idx == 0:
                self.slide_semi = float(np.clip(frac * 6.0, 0.0, 6.0))
                hz = self.solver.set_slide(self.slide_semi, partial=self.partial)
                return f"Trombone slide pos {1.0 + self.slide_semi:.1f} ({hz:.1f} Hz)  |  jet={u_jet:.1f} m/s"
            hz = self.solver.pitch_hz
        return f"Blow {self.case} ({hz:.1f} Hz)  |  jet={u_jet:.1f} m/s"

    def release_breath(self) -> None:
        with self._lock:
            self.blowing = False

    def start_demo(self) -> str:
        now = time.perf_counter()
        if self.case == "flute":
            # Concert flute melody + physical 2x aero jet octave overblow on final note!
            seq = [
                (0.00, 0.55, 523.25, 1.00, None),
                (0.58, 1.00, 587.33, 1.00, None),
                (1.03, 1.50, 659.25, 1.05, None),
                (1.53, 2.20, 783.99, 1.08, None),
                (2.26, 2.95, 440.00, 1.00, None),  # A4 (1st octave)
                (2.96, 3.85, 440.00, 2.10, None),  # SAME fingering, 2x aero jet -> A5 overblow!
            ]
        elif self.case == "clarinet":
            seq = [
                (0.00, 0.62, 293.66, 1.00, None),
                (0.65, 1.12, 349.23, 1.00, None),
                (1.15, 1.68, 440.00, 1.04, None),
                (1.71, 2.45, 587.33, 1.08, None),
                (2.50, 3.25, 440.00, 0.96, None),
            ]
        elif self.case == "oboe":
            seq = [
                (0.00, 0.65, 440.00, 1.00, None),
                (0.68, 1.15, 493.88, 1.02, None),
                (1.18, 1.72, 523.25, 1.04, None),
                (1.75, 2.35, 587.33, 1.06, None),
                (2.40, 3.25, 440.00, 0.98, None),
            ]
        elif self.case == "trumpet":
            seq = [
                (0.00, 0.55, 466.16, 0.85, None),  # pp warm
                (0.58, 0.98, 466.16, 1.25, None),  # mf bright
                (1.01, 1.48, 587.33, 1.32, None),  # D5
                (1.51, 2.35, 698.46, 1.55, None),  # F5 blazing fortissimo!
            ]
        elif self.case == "french_horn":
            seq = [
                (0.00, 0.65, 174.61, 1.00, None),
                (0.68, 1.22, 261.63, 1.05, None),
                (1.25, 1.85, 349.23, 1.12, None),
                (1.88, 2.85, 392.00, 1.18, None),
            ]
        else:
            # Trombone bold Bb3 + smooth telescopic slide glissando down to F3 and back!
            seq = [
                (0.00, 0.65, 233.08, 1.10, 0.0),
                (0.65, 1.85, 174.61, 1.18, 5.0),
                (1.85, 2.85, 233.08, 1.25, 0.0),
            ]
        with self._lock:
            self._demo_notes = seq
            self._demo_start = now
        return f"Playing aero-coupled {self.case} demo..."

    def _eval_breath_cmd(self, now: float) -> float:
        """Compute instantaneous breath jet target (must be called under ``self._lock``)."""
        jet_cmd = 0.0
        if self._demo_notes:
            t_rel = now - self._demo_start
            for t0, t1, hz, j_mul, sl in self._demo_notes:
                if t0 <= t_rel <= t1:
                    env = min(1.0, (t_rel - t0) / 0.05) * min(1.0, (t1 - t_rel) / 0.06)
                    jet_cmd = self.solver.spec.nominal_jet_speed * j_mul * max(env, 0.15)
                    if sl is not None and self.case == "trombone":
                        frac = (t_rel - t0) / max(t1 - t0, 1e-4)
                        if 0.1 < t0 < 1.5:
                            self.slide_semi = 5.0 * frac
                        elif t0 >= 1.5:
                            self.slide_semi = 5.0 * (1.0 - frac)
                        else:
                            self.slide_semi = 0.0
                        self.solver.set_slide(self.slide_semi, partial=4)
                    else:
                        self.solver.set_pitch(hz)
                    break
            if t_rel > self._demo_notes[-1][1] + 0.15:
                self._demo_notes.clear()
        elif self.blowing or now < self.auto_until:
            jet_cmd = self._target_jet
            if not self.blowing:
                rem = max(0.0, self.auto_until - now)
                jet_cmd *= min(1.0, rem / 0.08)
        self._cmd_jet = jet_cmd
        return jet_cmd

    def step_visuals(self, dt: float) -> None:
        """Advance the real 3D MACGrid aero solver at 30 Hz (~1.2 ms/step) with zero UI stutter."""
        self._aero_tick += 1
        if self._aero_tick % 2 != 0:
            return
        now = time.perf_counter()
        with self._lock:
            jet_cmd = self._eval_breath_cmd(now)
            cw = 9.5 if self.crosswind_on else 0.0
            bell_exh = float(self.solver.bell_exhaust_speed)

        # Advance Eden's real 3D MACGrid outside the audio lock (nozzle_gain=4 -> 1-2 CFL subcycles!)
        self.coupler.set_mouth_jet(jet_cmd)
        self.coupler.set_crosswind(cw, direction=(0.0, 1.0, 0.0))
        self.coupler._last_bell_exhaust = 0.65 * self.coupler._last_bell_exhaust + 0.35 * bell_exh
        mp_pos, mp_dir, bell_pos, bell_dir = self.coupler._world_ports()
        self.coupler._sync_sources(mp_pos, mp_dir, bell_pos, bell_dir)
        self.coupler.grid.commit(self.coupler.grid.advance(min(max(dt * 2.0, 1.0 / 60.0), 1.0 / 25.0)))
        flow = self.coupler._sample_mouth_flow(mp_pos, mp_dir)
        vels = self.coupler.sample_flow_vectors(self._slice_pts, cache=True) * float(self.coupler.nozzle_gain)

        with self._lock:
            self._live_flow = flow
            self._slice_vels = vels

    def audio_callback(self, n_samples: int) -> np.ndarray:
        """Runs in the 48 kHz audio thread: fuses instant player breath with live 3D MACGrid flow."""
        now = time.perf_counter()
        with self._lock:
            jet_cmd = self._eval_breath_cmd(now)
            mac = self._live_flow
            if jet_cmd > 0.1:
                # Instant crisp attack from breath command, modulated smoothly by live 3D MACGrid flow
                u_eff = 0.62 * jet_cmd + 0.38 * min(mac.jet_speed, 1.35 * jet_cmd)
            else:
                # Natural acoustic tail carried by decaying residual MACGrid airflow
                u_eff = min(mac.jet_speed, 0.35 * self.solver.spec.nominal_jet_speed)
            flow = AeroFlowState(
                jet_speed=u_eff,
                cross_speed=mac.cross_speed,
                vorticity=mac.vorticity,
                air_density=mac.air_density,
                speed_of_sound=mac.speed_of_sound,
            )
            return self.solver.step(n_samples, aero=flow)

    def draw_overlay(self, bgr: np.ndarray, K: np.ndarray, T_ext: np.ndarray, hover_idx: int | None) -> np.ndarray:
        """Render live 3D MACGrid airflow arrows (mouth jet + bell exhaust plume) and interactive controls."""
        out = bgr.copy()
        with self._lock:
            vels = self._slice_vels.copy()
            flow = self._live_flow
            act_k = self._active_key
            valves = list(self.valves)
            slide_s = self.slide_semi

        # 1. Live 3D MACGrid velocity vector arrows (cyan jet -> warm orange bell plume -> violet crosswind!)
        speeds = np.linalg.norm(vels, axis=1)
        active = np.flatnonzero(speeds > 0.25)
        if len(active):
            p0s = self._slice_pts[active]
            v_act = vels[active]
            sp_act = speeds[active]
            # Scale arrow length smoothly with log(1 + speed) so both subtle wakes and 20 m/s jets stay crisp
            scale = (0.018 * np.log1p(sp_act)) / np.maximum(sp_act, 1e-4)
            p1s = p0s + v_act * scale[:, None]
            uv0, _ = project_points(p0s, K, T_ext)
            uv1, _ = project_points(p1s, K, T_ext)
            bell_x = float(self.bell_pos[0])
            for i_a, (u0, u1, sp) in enumerate(zip(uv0, uv1, sp_act, strict=True)):
                x0, y0 = round(float(u0[0])), round(float(u0[1]))
                x1, y1 = round(float(u1[0])), round(float(u1[1]))
                if x0 == x1 and y0 == y1:
                    continue
                is_plume = float(p0s[i_a, 0]) >= bell_x - 0.04
                t_c = min(1.0, float(sp) / 14.0)
                if is_plume:
                    col = (40, int(155 + 95 * t_c), 255)  # Warm golden-orange bell exhaust plume!
                elif abs(float(v_act[i_a, 1])) > 0.45 * float(sp):
                    col = (240, 120, 210)  # Violet aero crosswind shear!
                else:
                    col = (255, int(195 + 55 * t_c), int(60 + 90 * t_c))  # Cyan-blue breath jet!
                cv2.arrowedLine(out, (x0, y0), (x1, y1), col, 1 + int(t_c > 0.45), cv2.LINE_AA, tipLength=0.32)

        # 2. Highlight mouthpiece & bell acoustic ports
        uv_ports, _ = project_points(np.vstack([self.mp_pos, self.bell_pos]), K, T_ext)
        mx, my = round(float(uv_ports[0, 0])), round(float(uv_ports[0, 1]))
        bx, by = round(float(uv_ports[1, 0])), round(float(uv_ports[1, 1]))
        if flow.jet_speed > 0.5:
            cv2.circle(out, (mx, my), 7 + round(min(flow.jet_speed * 0.4, 10)), (255, 225, 80), 2, cv2.LINE_AA)
        if self.solver.bell_exhaust_speed > 0.4:
            cv2.circle(
                out, (bx, by), 10 + round(min(self.solver.bell_exhaust_speed * 2.2, 16)), (55, 195, 255), 2, cv2.LINE_AA
            )

        # 3. Interactive key / valve / slide markers
        if self.keys_meta:
            pts = np.array([k["xyz"] for k in self.keys_meta], dtype=float)
            uvs, _ = project_points(pts, K, T_ext)
            for idx, (u, v) in enumerate(uvs):
                ix, iy = round(float(u)), round(float(v))
                if idx == hover_idx:
                    cv2.circle(out, (ix, iy), 8, (60, 225, 255), 2, cv2.LINE_AA)
                elif idx == act_k and flow.jet_speed > 0.5:
                    cv2.circle(out, (ix, iy), 6, (50, 210, 255), -1, cv2.LINE_AA)
        elif self.valves_meta:
            pts = np.array([v["xyz"] for v in self.valves_meta], dtype=float)
            uvs, _ = project_points(pts, K, T_ext)
            for idx, (u, v) in enumerate(uvs):
                ix, iy = round(float(u)), round(float(v))
                if valves[idx]:
                    cv2.circle(out, (ix, iy), 8, (50, 195, 255), -1, cv2.LINE_AA)
                if idx == hover_idx:
                    cv2.circle(out, (ix, iy), 11, (60, 230, 255), 2, cv2.LINE_AA)
        elif self.slide_p0 is not None and self.slide_p1 is not None:
            p_cur = self.slide_p0 + (slide_s / 6.0) * (self.slide_p1 - self.slide_p0)
            uv_s, _ = project_points(np.vstack([self.slide_p0, self.slide_p1, p_cur]), K, T_ext)
            cv2.line(
                out,
                (round(float(uv_s[0, 0])), round(float(uv_s[0, 1]))),
                (round(float(uv_s[1, 0])), round(float(uv_s[1, 1]))),
                (90, 195, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.circle(out, (round(float(uv_s[2, 0])), round(float(uv_s[2, 1]))), 7, (50, 215, 255), -1, cv2.LINE_AA)
        return out


def compute_pad_rects(labels: list[str]) -> list[tuple[int, int, int, int, str]]:
    """Compute clickable quick-play pad rectangles along the bottom HUD bar."""
    n = len(labels)
    x0, x1 = 16, W - 260
    y0, y1 = H - 44, H - 14
    gap = 6
    pw = max(40, (x1 - x0 - gap * (n - 1)) // max(n, 1))
    return [(x0 + i * (pw + gap), y0, x0 + i * (pw + gap) + pw, y1, lbl) for i, lbl in enumerate(labels)]


def draw_hud(
    bgr: np.ndarray,
    *,
    title: str,
    status: str,
    hint: str,
    waveform: np.ndarray,
    hover_text: str,
    pads: list[tuple[int, int, int, int, str]],
    active_pad: int | None,
    fps: float,
    audio_label: str,
) -> np.ndarray:
    out = bgr.copy()
    overlay = out.copy()
    cv2.rectangle(overlay, (14, 10), (W - 14, 64), (14, 16, 22), -1)
    cv2.rectangle(overlay, (14, H - 82), (W - 14, H - 8), (14, 16, 22), -1)
    cv2.addWeighted(overlay, 0.76, out, 0.24, 0, out)
    cv2.rectangle(out, (14, 10), (W - 14, 64), (65, 75, 92), 1)
    cv2.rectangle(out, (14, H - 82), (W - 14, H - 8), (65, 75, 92), 1)

    cv2.putText(out, title, (26, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(out, hint, (26, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 178, 196), 1, cv2.LINE_AA)
    meta = f"{fps:4.0f} FPS  |  {audio_label}"
    (tw, _), _ = cv2.getTextSize(meta, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(out, meta, (W - 24 - tw, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 235, 165), 1, cv2.LINE_AA)

    info_line = f"{status}   {hover_text}" if hover_text else status
    cv2.putText(out, info_line, (24, H - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 235, 165), 1, cv2.LINE_AA)

    # Clickable quick-play pads
    for idx, (x0, y0, x1, y1, lbl) in enumerate(pads):
        hl = idx == active_pad
        fill = (65, 110, 160) if hl else (30, 36, 48)
        border = (90, 205, 255) if hl else (80, 92, 110)
        cv2.rectangle(out, (x0, y0), (x1, y1), fill, -1)
        cv2.rectangle(out, (x0, y0), (x1, y1), border, 1)
        cv2.putText(out, lbl, (x0 + 6, y1 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 245, 252), 1, cv2.LINE_AA)

    # Live stereo audio waveform on bottom right
    wx0, wx1, wy = W - 246, W - 24, H - 30
    cv2.line(out, (wx0, wy), (wx1, wy), (70, 82, 100), 1)
    if len(waveform) > 1:
        xs = np.linspace(wx0, wx1, len(waveform)).astype(int)
        ys = np.clip(wy - (waveform * 22.0).astype(int), H - 54, H - 10)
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
        instrument: (
            InteractiveDrums | InteractiveStrings | InteractiveBowed | InteractiveTunedPercussion | InteractiveWindBrass
        ) = InteractiveDrums(cymbal_mat, head_mat)
        default_cam = {"yaw": 0.52, "pitch": 0.42, "dist": 2.25, "look": np.array([0.0, 0.02, 0.62])}
        pad_labels = [f"{i + 1}:{n[:5]}" for i, n in enumerate(KIT_ORDER)]
    elif args.case in ("violin", "cello"):
        instrument = InteractiveBowed(args.case)
        default_cam = (
            {"yaw": 0.14, "pitch": 0.06, "dist": 0.88, "look": np.array([0.0, 0.0, 0.30])}
            if args.case == "violin"
            else {"yaw": 0.14, "pitch": 0.06, "dist": 1.92, "look": np.array([0.0, 0.0, 0.72])}
        )
        pad_labels = [f"{i + 1}:{note}" for i, note in enumerate(instrument.notes)]
    elif args.case in TUNED_PERCUSSION_CASES:
        instrument = InteractiveTunedPercussion(args.case)
        cam_presets = {
            "glockenspiel": {"yaw": 0.03, "pitch": 0.78, "dist": 0.94, "look": np.array([0.0, 0.02, 0.08])},
            "marimba": {"yaw": 0.03, "pitch": 0.64, "dist": 1.82, "look": np.array([0.0, 0.02, 0.64])},
            "vibraphone": {"yaw": 0.03, "pitch": 0.64, "dist": 1.70, "look": np.array([0.0, 0.02, 0.64])},
            "timpani": {"yaw": 0.0, "pitch": 0.56, "dist": 3.05, "look": np.array([0.0, 0.02, 0.58])},
        }
        default_cam = cam_presets[args.case]
        pad_labels = [f"{i + 1}:{instrument.names[bi]}" for i, bi in enumerate(instrument.pad_bar_indices)]
    elif args.case in WIND_BRASS_CASES:
        instrument = InteractiveWindBrass(args.case)
        wind_cams = {
            "flute": {"yaw": 0.06, "pitch": 0.22, "dist": 0.96, "look": np.array([0.02, 0.0, 0.32])},
            "clarinet": {"yaw": 0.06, "pitch": 0.22, "dist": 0.98, "look": np.array([0.02, 0.0, 0.32])},
            "oboe": {"yaw": 0.06, "pitch": 0.22, "dist": 0.96, "look": np.array([0.02, 0.0, 0.32])},
            "trumpet": {"yaw": 0.06, "pitch": 0.16, "dist": 0.86, "look": np.array([0.02, 0.0, 0.32])},
            "french_horn": {"yaw": 0.06, "pitch": 0.16, "dist": 0.96, "look": np.array([0.02, 0.0, 0.35])},
            "trombone": {"yaw": 0.06, "pitch": 0.18, "dist": 1.38, "look": np.array([0.06, 0.0, 0.36])},
        }
        default_cam = wind_cams[args.case]
        pad_labels = [f"{i + 1}:{nm}" for i, (nm, _hz) in enumerate(instrument.pad_notes)]
    else:
        instrument = InteractiveStrings(args.case, device)
        default_cam = (
            {"yaw": 0.16, "pitch": 0.06, "dist": 1.32, "look": np.array([0.0, 0.0, 0.47])}
            if args.case == "guitar"
            else {"yaw": 0.16, "pitch": 0.06, "dist": 1.56, "look": np.array([0.0, 0.0, 0.56])}
        )
        pad_labels = [f"{i + 1}:{note}" for i, note in enumerate(instrument.notes)]
    pads = compute_pad_rects(pad_labels)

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

    audio: StereoAudioEngine | None = None
    try:
        scene.add_entity(gs.morphs.Plane(pos=(0, 0, -0.008)), surface=gs.surfaces.Rough(color=(0.11, 0.12, 0.16)))
        scene.add_entity(gs.morphs.Mesh(file=instrument.structure_glb, fixed=True, collision=False))
        if instrument.active_glb is not None:
            scene.add_entity(gs.morphs.Mesh(file=instrument.active_glb, fixed=True, collision=False))
        cam = scene.add_camera(
            res=(W, H), pos=tuple(cam_eye()), lookat=tuple(cam_state["look"]), fov=FOV_DEG, GUI=False
        )
        scene.build()

        # Render initial photorealistic Genesis backdrop BEFORE opening live audio so audio starts with zero lag!
        def render_backdrop() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            cam.set_pose(pos=tuple(cam_eye()), lookat=tuple(cam_state["look"]))
            rgb = cam.render()[0]
            if hasattr(rgb, "cpu"):
                rgb = rgb.cpu().numpy()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            K = np.asarray(cam.intrinsics, dtype=float)
            T_ext = np.asarray(cam.extrinsics, dtype=float)
            return bgr, K, np.linalg.inv(K), T_ext

        bg_bgr, K_mat, K_inv, T_ext = render_backdrop()

        if isinstance(
            instrument, (InteractiveStrings, InteractiveBowed, InteractiveTunedPercussion, InteractiveWindBrass)
        ):
            # Warm up real-time audio solver once before starting the live audio thread.
            instrument.audio_callback(1024)
            stream_cb = instrument.audio_callback
        else:
            stream_cb = None
        audio = StereoAudioEngine(
            enabled=interactive and not args.no_audio,
            record=args.record,
            stream_callback=stream_cb,
        )

        ui_state: dict[str, Any] = {
            "left_down": False,
            "right_down": False,
            "last_xy": (0, 0),
            "hover": None,
            "hover_pad": None,
            "cam_dirty": False,
            "last_cam_render": time.perf_counter(),
            "status": "Click or drag on the 3D instrument (or bottom pads) to play! Space = demo fill/strum",
            "last_hit_time": {},
        }

        def trigger_index(idx: int) -> None:
            assert audio is not None
            if isinstance(instrument, InteractiveDrums) and 0 <= idx < len(KIT_ORDER):
                ui_state["status"] = instrument.strike(KIT_ORDER[idx], None, audio)
            elif isinstance(instrument, InteractiveBowed) and 0 <= idx < len(instrument.names):
                ui_state["status"] = instrument.bow_open(idx)
            elif isinstance(instrument, InteractiveTunedPercussion) and 0 <= idx < len(instrument.pad_bar_indices):
                ui_state["status"] = instrument.strike(instrument.pad_bar_indices[idx])
            elif isinstance(instrument, InteractiveWindBrass) and 0 <= idx < len(instrument.pad_notes):
                ui_state["status"] = instrument.play_note(idx)
            elif isinstance(instrument, InteractiveStrings) and 0 <= idx < len(instrument.names):
                ui_state["status"] = instrument.pluck(idx, 0.20)

        def check_pad_at(mx: int, my: int) -> int | None:
            for i, (x0, y0, x1, y1, _lbl) in enumerate(pads):
                if x0 <= mx <= x1 and y0 <= my <= y1:
                    return i
            return None

        def handle_play_at(mx: int, my: int, dx: float = 0.0, *, is_drag: bool = False) -> None:
            assert audio is not None
            now = time.perf_counter()
            pad_i = check_pad_at(mx, my)
            if pad_i is not None:
                key = ("pad", pad_i)
                if not is_drag or (now - ui_state["last_hit_time"].get(key, 0.0) > 0.11):
                    ui_state["last_hit_time"][key] = now
                    trigger_index(pad_i)
                return
            ro, rd = unproject_ray(mx, my, K_inv, T_ext)
            if isinstance(instrument, InteractiveDrums):
                hit = instrument.pick(ro, rd)
                if hit is not None:
                    name, pt = hit
                    if not is_drag or (now - ui_state["last_hit_time"].get(name, 0.0) > 0.09):
                        ui_state["last_hit_time"][name] = now
                        ui_state["status"] = instrument.strike(name, pt, audio, strength=1.0)
            elif isinstance(instrument, InteractiveBowed):
                hit = instrument.pick(ro, rd)
                if hit is not None:
                    idx, frac_br, _ = hit
                    ui_state["status"] = instrument.interact(idx, frac_br, dx, is_drag=is_drag)
            elif isinstance(instrument, InteractiveTunedPercussion):
                hit = instrument.pick(ro, rd)
                if hit is not None:
                    idx, pos, pt = hit
                    if not is_drag or (now - ui_state["last_hit_time"].get(idx, 0.0) > 0.085):
                        ui_state["last_hit_time"][idx] = now
                        ui_state["status"] = instrument.strike(idx, pos, pt)
            elif isinstance(instrument, InteractiveWindBrass):
                hit = instrument.pick(ro, rd)
                if hit is not None:
                    idx, frac, _ = hit
                    ui_state["status"] = instrument.interact(idx, frac, my / max(H, 1), is_drag=is_drag)
                elif is_drag and instrument.blowing:
                    # Keep blowing smoothly if cursor drifts vertically while swelling dynamics!
                    ui_state["status"] = instrument.interact(-1, 0.5, my / max(H, 1), is_drag=True)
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
                    if isinstance(instrument, InteractiveBowed):
                        instrument.release_bow()
                    elif isinstance(instrument, InteractiveWindBrass):
                        instrument.release_breath()
                elif event == cv2.EVENT_RBUTTONDOWN:
                    ui_state["right_down"] = True
                elif event == cv2.EVENT_RBUTTONUP:
                    ui_state["right_down"] = False
                    ui_state["cam_dirty"] = True
                elif event == cv2.EVENT_MOUSEWHEEL:
                    delta = 0.90 if flags > 0 else 1.11
                    cam_state["dist"] = float(np.clip(cam_state["dist"] * delta, 0.45, 4.0))
                    ui_state["cam_dirty"] = True
                elif event == cv2.EVENT_MOUSEMOVE:
                    if ui_state["right_down"]:
                        cam_state["yaw"] -= dx * 0.008
                        cam_state["pitch"] = float(np.clip(cam_state["pitch"] + dy * 0.007, -0.4, 1.35))
                        ui_state["cam_dirty"] = True
                    elif ui_state["left_down"]:
                        handle_play_at(x, y, float(dx), is_drag=True)
                    else:
                        ui_state["hover_pad"] = check_pad_at(x, y)
                        if ui_state["hover_pad"] is None:
                            ro, rd = unproject_ray(x, y, K_inv, T_ext)
                            h = instrument.pick(ro, rd)
                            if h is None:
                                ui_state["hover"] = None
                                ui_state["hover_zone"] = ""
                            elif isinstance(instrument, InteractiveDrums):
                                ui_state["hover"] = h[0]
                                ui_state["hover_zone"] = instrument.strike_zone(
                                    h[0], instrument.radial_fraction(h[0], h[1])
                                )
                            elif isinstance(instrument, (InteractiveBowed, InteractiveTunedPercussion)):
                                ui_state["hover"] = h[0]
                                ui_state["hover_zone"] = instrument.zone_label(h[1])
                            elif isinstance(instrument, InteractiveWindBrass):
                                ui_state["hover"] = h[0]
                                ui_state["hover_zone"] = instrument.zone_label(h[0], h[1])
                            else:
                                ui_state["hover"] = h[0]
                                ui_state["hover_zone"] = f"x={h[1]:.2f}"
                        else:
                            ui_state["hover"] = None
                            ui_state["hover_zone"] = ""
                ui_state["last_xy"] = (x, y)

            cv2.setMouseCallback(win_name, on_mouse)

        max_steps = 4 if en.is_smoke() else (args.steps if args.steps > 0 else (0 if interactive else 24))
        demo_queue: list[tuple[float, int]] = []
        prev_t = time.perf_counter()
        fps_smooth = 60.0
        step_i = 0

        if not interactive:
            for idx in range(min(3, len(pads))):
                trigger_index(idx)

        while True:
            now = time.perf_counter()
            dt_s = max(1e-4, min(now - prev_t, 0.05))
            prev_t = now
            fps_smooth = 0.85 * fps_smooth + 0.15 * min(120.0, 1.0 / dt_s)

            # Re-render photorealistic Genesis backdrop ONLY when the camera actually moved
            if ui_state["cam_dirty"] and (not ui_state["right_down"] or now - ui_state["last_cam_render"] > 0.10):
                bg_bgr, K_mat, K_inv, T_ext = render_backdrop()
                ui_state["cam_dirty"] = False
                ui_state["last_cam_render"] = now

            while demo_queue and now >= demo_queue[0][0]:
                _, item_idx = demo_queue.pop(0)
                trigger_index(item_idx)

            if isinstance(instrument, (InteractiveDrums, InteractiveTunedPercussion, InteractiveWindBrass)):
                instrument.step_visuals(max(dt_s, 1 / 60))
            if not interactive:
                audio.step_offline(1024)

            hover_val = ui_state["hover"]
            if isinstance(instrument, InteractiveDrums):
                frame = instrument.draw_overlay(bg_bgr, K_mat, T_ext, hover_val if isinstance(hover_val, str) else None)
            else:
                frame = instrument.draw_overlay(bg_bgr, K_mat, T_ext, hover_val if isinstance(hover_val, int) else None)

            if interactive:
                hz = ui_state.get("hover_zone", "")
                if isinstance(instrument, InteractiveDrums):
                    title = f"Eden 3D Drum Kit  |  Heads: {instrument.head_material.name}  |  Cymbals: {instrument.cymbal_material.name}"
                    hint = "L-click/drag: strike (bell/bow/edge or center/rim)  |  R-drag: orbit  |  1-8: kit  |  M/H: material  |  Space: fill  |  Q: quit"
                    hover_txt = f"[Hover: {hover_val} ({hz})]" if isinstance(hover_val, str) else ""
                elif isinstance(instrument, InteractiveBowed):
                    vib_s = "ON" if instrument.vibrato else "OFF"
                    title = f"Eden 3D {args.case.title()}  |  Live 48 kHz Helmholtz Bowing  |  Vibrato: {vib_s}"
                    hint = "L-drag: bow / stop fingerboard  |  A-K: scale  |  V: vibrato  |  P: pizz  |  1-4: strings  |  Space: melody  |  Q: quit"
                    hover_txt = f"[Hover: {instrument.names[hover_val]} ({hz})]" if isinstance(hover_val, int) else ""
                elif isinstance(instrument, InteractiveTunedPercussion):
                    extra = (
                        f"Motor: {'ON' if instrument.tremolo_on else 'OFF'}  |  Pedal: {'DOWN' if instrument.sustain_on else 'UP'}"
                        if args.case == "vibraphone"
                        else (
                            f"Active: {instrument.names[instrument.active_kettle]} ({instrument.kettle_semi[instrument.active_kettle]:+.1f}st)"
                            if args.case == "timpani"
                            else f"Bars: {len(instrument.names)}"
                        )
                    )
                    title = f"Eden 3D {args.case.title()}  |  Mallet: {instrument.mallet_name}  |  {extra}"
                    if args.case == "timpani":
                        hint = "L-click/drag: strike (zone/center/rim)  |  [ / ]: foot pedal pitch  |  M: mallet  |  1-4: kettles  |  Space: fanfare  |  Q: quit"
                    elif args.case == "vibraphone":
                        hint = "L-click/drag: strike/gliss (center/node/end)  |  M: mallet  |  V: motor  |  P: pedal  |  A-K/1-8: scale  |  Space: jazz chord  |  Q: quit"
                    else:
                        hint = "L-click/drag: strike/gliss (center/node/end)  |  M: mallet  |  A-K/1-8: scale  |  Space: demo  |  R: reset cam  |  Q: quit"
                    hover_txt = f"[Hover: {instrument.names[hover_val]} ({hz})]" if isinstance(hover_val, int) else ""
                elif isinstance(instrument, InteractiveWindBrass):
                    fl = instrument._live_flow
                    cw_s = "ON" if instrument.crosswind_on else "OFF"
                    title = (
                        f"Eden 3D {args.case.replace('_', ' ').title()}  |  Live 3D MACGrid Aero: "
                        f"jet={fl.jet_speed:4.1f} m/s  bell={instrument.solver.bell_exhaust_speed:3.1f} m/s  "
                        f"vort={fl.vorticity:4.0f}/s  crosswind={cw_s}"
                    )
                    if args.case == "trombone":
                        hint = "L-drag slide: glissando + jet  |  W: crosswind  |  O: ff boost  |  [ / ]: partial  |  1-8: notes  |  Space: demo  |  Q: quit"
                    elif args.case == "french_horn":
                        hint = "L-click valves / drag: blow  |  W: crosswind  |  O: ff  |  P: hand-stop  |  [ / ]: partial  |  Space: horn call  |  Q: quit"
                    elif args.case == "trumpet":
                        hint = "L-click valves / drag: blow  |  W: crosswind  |  O: ff brassy  |  [ / ]: partial  |  1-8: notes  |  Space: fanfare  |  Q: quit"
                    else:
                        hint = "L-click/drag keys: play + jet  |  W: crosswind  |  O: overblow/ff  |  V: vibrato  |  A-K/1-8: scale  |  Space: demo  |  Q: quit"
                    hover_txt = f"[Hover: {hz}]" if hz else ""
                else:
                    title = f"Eden 3D {args.case.title()}  |  Live 48 kHz Quadrants VibrationSolver"
                    hint = "L-click/drag: pluck/strum  |  R-drag: orbit  |  1-6: strings  |  Space: strum  |  Q: quit"
                    hover_txt = (
                        f"[Hover: {instrument.names[hover_val]} ({instrument.notes[hover_val]}, {hz})]"
                        if isinstance(hover_val, int)
                        else ""
                    )
                pad_hl = ui_state["hover_pad"] if isinstance(ui_state["hover_pad"], int) else None
                frame = draw_hud(
                    frame,
                    title=title,
                    status=ui_state["status"],
                    hint=hint,
                    waveform=audio.waveform(),
                    hover_text=hover_txt,
                    pads=pads,
                    active_pad=pad_hl,
                    fps=fps_smooth,
                    audio_label=audio.backend_name,
                )
                cv2.imshow(win_name, frame)
                # 12 ms wait (~60-80 Hz) gives instant mouse response without pegging CPU!
                key = cv2.waitKey(12) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key == ord(" "):
                    if isinstance(instrument, (InteractiveBowed, InteractiveTunedPercussion, InteractiveWindBrass)):
                        ui_state["status"] = instrument.start_demo()
                    else:
                        base = time.perf_counter()
                        gap = 0.22 if isinstance(instrument, InteractiveDrums) else 0.085
                        for k_i in range(len(pads)):
                            demo_queue.append((base + k_i * gap, k_i))
                elif key in (ord("r"), ord("R")):
                    cam_state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in default_cam.items()}
                    ui_state["cam_dirty"] = True
                elif key in (ord("+"), ord("=")):
                    cam_state["dist"] = float(np.clip(cam_state["dist"] * 0.9, 0.45, 4.0))
                    ui_state["cam_dirty"] = True
                elif key == ord("-"):
                    cam_state["dist"] = float(np.clip(cam_state["dist"] * 1.11, 0.45, 4.0))
                    ui_state["cam_dirty"] = True
                elif ord("1") <= key <= ord("8"):
                    trigger_index(key - ord("1"))
                elif isinstance(instrument, InteractiveBowed) and key in InteractiveBowed.SCALE_KEYS:
                    semi = InteractiveBowed.SCALE_KEYS[key]
                    ui_state["status"] = instrument.bow_open(instrument.active_string, semi if semi > 0.0 else None)
                elif isinstance(instrument, InteractiveBowed) and key in (ord("v"), ord("V")):
                    instrument.vibrato = not instrument.vibrato
                    ui_state["status"] = f"Vibrato {'ON' if instrument.vibrato else 'OFF'}"
                elif isinstance(instrument, InteractiveBowed) and key in (ord("p"), ord("P")):
                    s_i = hover_val if isinstance(hover_val, int) else instrument.active_string
                    ui_state["status"] = instrument.pluck_pizz(s_i)
                elif isinstance(instrument, InteractiveWindBrass) and key in (ord("w"), ord("W")):
                    ui_state["status"] = instrument.toggle_crosswind()
                elif isinstance(instrument, InteractiveWindBrass) and key in (ord("o"), ord("O")):
                    ui_state["status"] = instrument.toggle_boost()
                elif isinstance(instrument, InteractiveWindBrass) and key in (ord("v"), ord("V")):
                    ui_state["status"] = instrument.toggle_vibrato()
                elif (
                    isinstance(instrument, InteractiveWindBrass)
                    and args.case == "french_horn"
                    and key in (ord("p"), ord("P"))
                ):
                    ui_state["status"] = instrument.toggle_hand_stop()
                elif isinstance(instrument, InteractiveWindBrass) and key in (ord("["), ord(",")):
                    ui_state["status"] = instrument.step_partial(-1)
                elif isinstance(instrument, InteractiveWindBrass) and key in (ord("]"), ord(".")):
                    ui_state["status"] = instrument.step_partial(1)
                elif isinstance(instrument, InteractiveWindBrass) and key in InteractiveWindBrass.SCALE_KEYS:
                    ui_state["status"] = instrument.play_scale_semitone(InteractiveWindBrass.SCALE_KEYS[key])
                elif isinstance(instrument, InteractiveTunedPercussion) and key in (ord("m"), ord("M")):
                    ui_state["status"] = instrument.cycle_mallet()
                elif (
                    isinstance(instrument, InteractiveTunedPercussion)
                    and args.case == "vibraphone"
                    and key in (ord("v"), ord("V"))
                ):
                    ui_state["status"] = instrument.toggle_tremolo()
                elif (
                    isinstance(instrument, InteractiveTunedPercussion)
                    and args.case == "vibraphone"
                    and key in (ord("p"), ord("P"))
                ):
                    ui_state["status"] = instrument.toggle_sustain()
                elif (
                    isinstance(instrument, InteractiveTunedPercussion)
                    and instrument.is_timpani
                    and key in (ord("["), ord(","))
                ):
                    ui_state["status"] = instrument.bend_timpani_pedal(-0.5)
                elif (
                    isinstance(instrument, InteractiveTunedPercussion)
                    and instrument.is_timpani
                    and key in (ord("]"), ord("."))
                ):
                    ui_state["status"] = instrument.bend_timpani_pedal(0.5)
                elif (
                    isinstance(instrument, InteractiveTunedPercussion)
                    and not instrument.is_timpani
                    and key in InteractiveTunedPercussion.SCALE_KEYS
                ):
                    semi = InteractiveTunedPercussion.SCALE_KEYS[key]
                    ui_state["status"] = instrument.strike(min(semi, len(instrument.names) - 1))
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
        if audio is not None:
            audio.close()
        if interactive:
            cv2.destroyAllWindows()
        scene.destroy()

    if args.record and audio is not None:
        rec = audio.recorded_audio()
        if len(rec):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            wav_path = args.output_dir / f"{args.case}_interactive.wav"
            write_wav(wav_path, rec)
            print(f"Saved {wav_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case",
        choices=(
            "drums",
            "guitar",
            "bass",
            "violin",
            "cello",
            "glockenspiel",
            "marimba",
            "vibraphone",
            "timpani",
            "flute",
            "clarinet",
            "oboe",
            "trumpet",
            "french_horn",
            "trombone",
        ),
        default="drums",
        help="Instrument to play",
    )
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
