"""Interactive 60 FPS 3D drum kit, guitar, and bass playground with mouse striking/strumming and live audio.

---
tier: recipe
capabilities: [solver.vibration, solver.rigid, teleop.gui]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/physics/interactive_instruments.py
---

Left-click or drag across the 3D instrument (or bottom quick pads) to strike drumheads/cymbals
or pluck/strum strings. Right-drag to orbit the camera, scroll (or +/-) to zoom, press Space for
a demo fill/strum, 1-8 to trigger parts/strings, M/H to cycle cymbal/head materials (drums),
R to reset camera, and Q or Esc to quit.
"""

import argparse
import json
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import trimesh as tm
from scipy.signal import butter, sosfilt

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
    write_wav,
)
from eden.utils.assets import get_asset_path

W, H = 960, 560
FOV_DEG = 40.0
CYMBAL_CYCLE = ("brass_cuzn37", "bronze_b20", "bronze_b8", "steel", "titanium")
HEAD_CYCLE = ("mylar_coated", "mylar_clear", "mylar_2ply", "calfskin")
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
        block_samples: int = 1024,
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
        """Precompute per-mode FEM impulse radiation basis H (N, M) for ~4 ms position-dependent synthesis."""
        _, _, sh_scale, pan, _ = CYMBAL_GEOMETRY[name]
        sheet = self.cymbal_material
        dur_s = 0.08 if en.is_smoke() else (0.36 if name == "hat" else 1.15)
        n = int(dur_s * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / np.float32(SAMPLE_RATE)

        freqs = patch.frequency.astype(np.float64)
        omega = 2.0 * np.pi * freqs
        # High-frequency alloy viscoelastic damping + acoustic radiation efficiency of each FEM mode
        zeta_m = np.minimum(0.45, damp * (1.0 + 0.55 * (freqs / 7500.0) ** 2))
        wd = omega * np.sqrt(np.maximum(1.0 - zeta_m**2, 1e-6))
        rad_eff = np.sqrt(np.sum((patch.areas[:, None] * patch.vectors) ** 2, axis=0))
        rad_eff /= max(float(rad_eff.max()), 1e-12)
        # 2nd-order unbaffled plate acoustic dipole rolloff (attenuates low <600 Hz "gong" modes like a real cymbal)
        dipole_hz = float(np.clip(343.0 / (2.0 * max(self.part_geom[name][2], 0.04)), 220.0, 2200.0)) * 1.45
        hf_rad = ((freqs**2) / (freqs**2 + dipole_hz**2)) * (0.20 + 0.80 * np.minimum(freqs / 2600.0, 1.0))

        # Matrix H_mat[t, m]: damped sinusoidal acoustic impulse response for every FEM mode m
        env = np.exp(-(zeta_m * omega)[None, :].astype(np.float32) * t[:, None])
        H_mat = (
            env * np.sin(wd[None, :].astype(np.float32) * t[:, None]) * (rad_eff * hf_rad)[None, :].astype(np.float32)
        )

        # Pre-compute dense hammered metallic shimmer stems (beating partial pairs across alloy shimmer band)
        # so the cymbal rings like hammered brass/bronze rather than bandpass white noise!
        rng = np.random.default_rng(200 + idx)
        lo_hz, hi_hz = sheet.shimmer_band_hz
        mid_split = float(np.clip(np.sqrt(lo_hz * hi_hz) * 1.15, lo_hz + 500.0, hi_hz - 500.0))
        t64 = t.astype(np.float64)
        tau_s = float(np.clip(1.0 / (2.0 * np.pi * (dipole_hz / 5.0) * damp), 0.04, 1.4))

        def _hammered_bank(f_lo: float, f_hi: float, n_pairs: int) -> np.ndarray:
            f_hi = max(f_hi, f_lo + 300.0)
            f_base = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi), size=n_pairs))
            df = rng.uniform(0.8, 4.2, size=n_pairs)
            pan_p = rng.uniform(0.18, 0.82, size=n_pairs)
            ph = rng.uniform(0.0, 2.0 * np.pi, size=(n_pairs, 2))
            buf = np.zeros((n, 2), dtype=np.float32)
            # Chunked vectorized synthesis keeps startup fast (<35 ms per cymbal)
            for fp, d_f, pp, p0 in zip(f_base, df, pan_p, ph):
                w1 = np.sin(np.float32(2.0 * np.pi * fp) * t + np.float32(p0[0]))
                w2 = np.sin(np.float32(2.0 * np.pi * (fp + d_f)) * t + np.float32(p0[1]))
                s_p = np.float32(0.62) * w1 + np.float32(0.48) * w2
                buf[:, 0] += s_p * np.float32(1.0 - pp)
                buf[:, 1] += s_p * np.float32(pp)
            buf /= np.float32(max(float(np.sqrt(np.mean(buf**2))), 1e-12))
            return buf

        n_bank = 16 if en.is_smoke() else 128
        metal_mid = _hammered_bank(lo_hz * 0.85, mid_split, n_bank)
        metal_hi = _hammered_bank(mid_split * 0.85, min(hi_hz * 0.96, 14500.0), n_bank)

        # Subtle ultra-high airy sizzle stem (blends chaotic micro-shimmer on edge crashes & hi-hat chik)
        noise = rng.standard_normal((n, 2))
        noise[:, 1] = 0.35 * noise[:, 0] + np.sqrt(1.0 - 0.35**2) * noise[:, 1]
        air_lo = 4200.0 if name == "hat" else max(mid_split * 0.92, 5000.0)
        air_hi = sosfilt(
            butter(3, [air_lo, min(hi_hz, 16000.0)], btype="bandpass", fs=SAMPLE_RATE, output="sos"),
            noise,
            axis=0,
        )
        air_hi = (air_hi / max(float(np.sqrt(np.mean(air_hi**2))), 1e-12)).astype(np.float32)

        # High-Q metallic bell overtone cluster scaled by sheet wave speed (crisp bell PING vs edge crash wash)
        c_scale = float(np.sqrt(sheet.young_modulus / sheet.density) / np.sqrt(105e9 / 8470.0))
        bell_base = (2450.0 if name == "ride" else (2100.0 if name == "crash" else 3100.0)) * c_scale
        bell_sig = np.zeros(n, dtype=np.float64)
        bell_decay = 0.45 if name == "hat" else 1.0
        for mult, rel_a, tau_b in ((1.0, 1.0, 0.42), (1.47, 0.65, 0.31), (2.13, 0.42, 0.22), (2.89, 0.24, 0.14)):
            bell_sig += rel_a * np.sin(2.0 * np.pi * bell_base * mult * t64) * np.exp(-t64 / (tau_b * bell_decay))
        bell_sig = (bell_sig / max(float(np.abs(bell_sig).max()), 1e-12)).astype(np.float32)

        # Crisp wood-tip stick contact transient (bright & tight on bell/bow, softer on edge)
        ping_n = rng.standard_normal(n)
        stick_ping = sosfilt(butter(2, [4200.0, 13500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"), ping_n)
        stick_ping = (stick_ping * np.exp(-t64 / 0.0038)).astype(np.float32)
        stick_ping /= max(float(np.abs(stick_ping).max()), 1e-12)

        nl_sos = butter(
            2, [min(lo_hz * 0.75, 2200.0), min(hi_hz, 15000.0)], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        )
        return {
            "H_mat": H_mat,
            "freqs": freqs.astype(np.float32),
            "t": t,
            "metal_mid": metal_mid,
            "metal_hi": metal_hi,
            "air_hi": air_hi,
            "nl_sos": nl_sos,
            "bell_sig": bell_sig,
            "stick_ping": stick_ping,
            "tau_s": tau_s,
            "shimmer_gain": float(sheet.shimmer * sh_scale),
            "shimmer_atk_s": max(float(sheet.shimmer_attack_ms) * 1e-3, 2e-4),
            "pan": float(pan),
            "mix_gain": float(mix_gain),
        }

    def _synthesize_cymbal_hit(self, name: str, weights: np.ndarray, r_frac: float) -> np.ndarray:
        """Synthesize position-dependent cymbal sound from exact 3D curved-shell FEM modes in ~5 ms."""
        b = self.cymbal_bases[name]
        freqs = b["freqs"]
        t = b["t"]

        # Bell strikes highlight stiff upper bell modes; edge strikes excite dense lower bow/edge flexural modes
        hp_cut = np.float32(1200.0 * (1.0 - r_frac) ** 1.6 + 180.0)
        f_contact = np.float32(13000.0 - 5000.0 * r_frac)
        mode_shape = ((freqs**2) / (freqs**2 + hp_cut**2)) / (np.float32(1.0) + (freqs / f_contact) ** 2)
        w_eff = (weights.astype(np.float32) * mode_shape).astype(np.float32)
        # Single BLAS GEMV (N, M) @ (M,) -> exact position-projected curved-shell FEM modal radiation!
        modal_mono = b["H_mat"] @ w_eff
        m_rms = max(float(np.sqrt(np.mean(modal_mono**2))), 1e-9)
        modal_norm = modal_mono / np.float32(m_rms)

        # True nonlinear von Karman cascade directly from the simulated FEM waveform (sum/difference frequencies!)
        nl_sig = sosfilt(
            b["nl_sos"],
            (np.float32(0.55) * (modal_norm**2) + np.float32(0.45) * (modal_norm**3)).astype(np.float64),
        ).astype(np.float32)
        nl_sig /= np.float32(max(float(np.sqrt(np.mean(nl_sig**2))), 1e-9))

        # Natural stereo width via subtle 0.35 ms overhead mic delay + panning
        delay_samp = 16
        modal_l = modal_norm
        modal_r = np.empty_like(modal_norm)
        modal_r[:delay_samp] = 0.0
        modal_r[delay_samp:] = modal_norm[:-delay_samp]
        nl_r = np.empty_like(nl_sig)
        nl_r[:delay_samp] = 0.0
        nl_r[delay_samp:] = nl_sig[:-delay_samp]

        # Radial nonlinear bloom: bell has crisp metallic PING + tiny wash; edge blooms into hammered metallic crash!
        edge_nl = float(0.16 + 1.85 * (r_frac**1.7))
        shimmer_w = b["shimmer_gain"] * edge_nl
        atk_s = b["shimmer_atk_s"] * (0.25 + 1.45 * r_frac)
        tau_mid = b["tau_s"] * (0.45 + 0.78 * r_frac)
        tau_hi = tau_mid * (0.62 - 0.12 * r_frac)
        rise = np.float32(1.0) - np.exp(-t / np.float32(atk_s))
        env_mid = rise * np.exp(-t / np.float32(tau_mid))
        env_hi = rise * np.exp(-t / np.float32(tau_hi))
        # Dense 512-partial hammered metallic bank + airy top sizzle on outer edge crashes & hi-hat pair
        air_w = np.float32((0.55 + 0.55 * r_frac) if name == "hat" else (0.16 + 0.54 * r_frac))
        wash_l = (
            np.float32(0.50) * b["metal_mid"][:, 0] * env_mid
            + np.float32(0.46) * b["metal_hi"][:, 0] * env_hi
            + air_w * b["air_hi"][:, 0] * env_hi
        ) * np.float32(shimmer_w)
        wash_r = (
            np.float32(0.50) * b["metal_mid"][:, 1] * env_mid
            + np.float32(0.46) * b["metal_hi"][:, 1] * env_hi
            + air_w * b["air_hi"][:, 1] * env_hi
        ) * np.float32(shimmer_w)

        nl_w = np.float32((0.35 + 0.55 * r_frac) * b["shimmer_gain"])
        bell_w = np.float32(1.10 * max(0.0, 1.0 - 1.55 * r_frac) ** 1.4)
        ping_w = np.float32(1.15 - 0.80 * r_frac)
        modal_w = np.float32(0.95 - 0.20 * r_frac)
        st = np.empty((len(t), 2), dtype=np.float32)
        st[:, 0] = modal_l * modal_w + nl_sig * nl_w + b["bell_sig"] * bell_w + wash_l + b["stick_ping"] * ping_w
        st[:, 1] = modal_r * modal_w + nl_r * nl_w + b["bell_sig"] * bell_w + wash_r + b["stick_ping"] * ping_w

        pan = b["pan"]
        st[:, 0] *= np.float32(np.cos(pan * np.pi * 0.5) * 1.35)
        st[:, 1] *= np.float32(np.sin(pan * np.pi * 0.5) * 1.35)
        st = np.tanh(st / np.float32(max(float(np.abs(st).max()), 1e-9)) * np.float32(1.26))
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
        pk = max(float(np.abs(st).max()), 1e-9)
        return (st / np.float32(pk)) * np.float32(s["mix_gain"])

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
        instrument: InteractiveDrums | InteractiveStrings = InteractiveDrums(cymbal_mat, head_mat)
        default_cam = {"yaw": 0.52, "pitch": 0.42, "dist": 2.25, "look": np.array([0.0, 0.02, 0.62])}
        pad_labels = [f"{i + 1}:{n[:5]}" for i, n in enumerate(KIT_ORDER)]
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

        if isinstance(instrument, InteractiveStrings):
            # Warm up Quadrants string kernel once before starting the real-time audio thread.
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

            if isinstance(instrument, InteractiveDrums):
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
