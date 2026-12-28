"""Quadrants (@qd.kernel) accelerators for stiff-string vibration on CUDA and CPU.

Provides two zero-copy PyTorch kernels compiled through Quadrants (the same
runtime Genesis already initializes, with no Triton dependency):

- ``_step_warp`` (GPU): one warp per ``(batch, string)`` keeping the full string
  state in on-chip ``SharedArray`` across all audio substeps, with warp-shuffle
  reductions for pick reaction forces.
- ``_step_portable`` (CPU): one thread per ``(batch, string)``, parallelized
  across strings and environments via LLVM.

Both kernels share the same ``@qd.func`` contact law, match
:meth:`eden.engine.solvers.vibration.solver.VibrationSolver._reference`
algebraically, and execute with zero host-device synchronization.
"""

import sys
from typing import Any

import torch

_KERNELS: dict[str, Any] | None = None
_QD_CUDA_DEVICE: tuple[int, int] | None = None
_MAX_NDARRAY_ELEMENTS = (1 << 31) - 1


def _active_cuda_device_index(prog: Any) -> int:
    """Best-effort CUDA device index bound to the active Quadrants runtime ``prog``."""
    if _QD_CUDA_DEVICE is not None and _QD_CUDA_DEVICE[0] == id(prog):
        return _QD_CUDA_DEVICE[1]
    gs = sys.modules.get("genesis")
    if gs is not None and getattr(gs, "_initialized", False):
        gs_dev = getattr(gs, "device", None)
        if isinstance(gs_dev, torch.device) and gs_dev.type == "cuda":
            return 0 if gs_dev.index is None else gs_dev.index
    return torch.cuda.current_device()


def can_use_quadrants(device: torch.device) -> bool:
    """Read-only check: return True when Quadrants is initialized on ``device``."""
    dev = device.type
    if dev not in ("cpu", "cuda") or "quadrants" not in sys.modules:
        return False
    import quadrants as qd
    from quadrants.lang import impl

    prog = impl.get_runtime()._prog
    if prog is None:
        return False
    arch = impl.current_cfg().arch
    if dev == "cuda":
        if arch not in (qd.cuda, qd.amdgpu):
            return False
        idx = torch.cuda.current_device() if device.index is None else device.index
        return idx == _active_cuda_device_index(prog)
    return arch in (qd.x64, qd.arm64)


def ensure_quadrants(device: torch.device) -> bool:
    """Ensure Quadrants is ready on ``device``, lazily initializing GPU (CUDA/ROCm) if uninitialized."""
    global _QD_CUDA_DEVICE
    if can_use_quadrants(device):
        return True
    if device.type != "cuda":
        return False
    import quadrants as qd
    from quadrants.lang import impl

    if impl.get_runtime()._prog is not None:
        return False
    arch = qd.amdgpu if getattr(torch.version, "hip", None) is not None else qd.cuda
    idx = torch.cuda.current_device() if device.index is None else device.index
    with torch.cuda.device(idx):
        qd.init(arch=arch, log_level=qd.ERROR)
    _QD_CUDA_DEVICE = (id(impl.get_runtime()._prog), idx)
    return can_use_quadrants(device)


def _get_kernels() -> dict[str, Any]:
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    import quadrants as qd

    @qd.func
    def _contact_accel(
        dx: qd.f32,
        dy: qd.f32,
        dz: qd.f32,
        vy: qd.f32,
        vz: qd.f32,
        sx: qd.f32,
        sy: qd.f32,
        sz: qd.f32,
        radius: qd.f32,
        k: qd.f32,
        d: qd.f32,
        mu: qd.f32,
        dt: qd.f32,
    ):
        """Return transverse contact acceleration (ay, az) and compressive load at one node."""
        cy_pick = qd.f32(0.0)
        cz_pick = qd.f32(0.0)
        load = qd.f32(0.0)
        r = qd.max(qd.sqrt(dx * dx + dy * dy + dz * dz), qd.f32(1e-12))
        if r < radius:
            nx = dx / r
            ny = dy / r
            nz = dz / r
            vn = -sx * nx + (vy - sy) * ny + (vz - sz) * nz
            load = qd.max(k * (radius - r) - d * vn, qd.f32(0.0))
            tx = -sx - vn * nx
            ty = vy - sy - vn * ny
            tz = vz - sz - vn * nz
            slip = qd.sqrt(tx * tx + ty * ty + tz * tz + qd.f32(1e-6))
            fric = load * mu
            # Semi-implicit tangential friction prevents explicit stick-slip chatter.
            drag = fric / (slip + dt * fric)
            cy_pick = load * ny - drag * ty
            cz_pick = load * nz - drag * tz
        return cy_pick, cz_pick, load

    @qd.kernel
    def _step_portable(
        state: qd.types.ndarray(),  # (B, S, 4, N)
        coefficients: qd.types.ndarray(),  # (S, 12)
        tips: qd.types.ndarray(),  # (B, 2, 3)
        radius: qd.f32,
        out: qd.types.ndarray(),  # (B, samples, S, 2)
        samples: qd.i32,
        dt: qd.f32,
        reaction: qd.types.ndarray(),  # (B, samples, S, 2)
        normal_load: qd.types.ndarray(),  # (B, samples, S)
        displacement: qd.types.ndarray(),  # (B, frames, S, 2, N)
        node_mass: qd.types.ndarray(),  # (S,)
        scratch: qd.types.ndarray(),  # (B, S, 2, N)
        trace_stride: qd.i32,
        TRACE: qd.template(),
        SUB: qd.template(),
        CONTACT: qd.template(),
    ):
        B = state.shape[0]
        COUNT = state.shape[1]
        N = state.shape[3]
        for pid in range(B * COUNT):
            b = pid // COUNT
            s = pid % COUNT
            p0 = coefficients[s, 0]
            p1 = coefficients[s, 1]
            p2 = coefficients[s, 2]
            dx_grid = coefficients[s, 3]
            wave = coefficients[s, 4]
            bend = coefficients[s, 5]
            loss = coefficients[s, 6]
            visc = coefficients[s, 7]
            k = coefficients[s, 8]
            d = coefficients[s, 9]
            mu = coefficients[s, 10]
            scale = coefficients[s, 11] / float(SUB)
            weight = node_mass[s] / float(SUB) if qd.static(TRACE) else qd.f32(0.0)

            tx0 = qd.f32(0.0)
            ty0 = qd.f32(0.0)
            tz0 = qd.f32(0.0)
            sx = qd.f32(0.0)
            sy = qd.f32(0.0)
            sz = qd.f32(0.0)
            if qd.static(CONTACT):
                tx0 = tips[b, 0, 0]
                ty0 = tips[b, 0, 1]
                tz0 = tips[b, 0, 2]
                inv_dur = qd.f32(1.0) / (qd.cast(samples * SUB, qd.f32) * dt)
                sx = (tips[b, 1, 0] - tx0) * inv_dur
                sy = (tips[b, 1, 1] - ty0) * inv_dur
                sz = (tips[b, 1, 2] - tz0) * inv_dur

            # Enforce pinned zero endpoints.
            state[b, s, 0, 0] = 0.0
            state[b, s, 0, N - 1] = 0.0
            state[b, s, 1, 0] = 0.0
            state[b, s, 1, N - 1] = 0.0
            state[b, s, 2, 0] = 0.0
            state[b, s, 2, N - 1] = 0.0
            state[b, s, 3, 0] = 0.0
            state[b, s, 3, N - 1] = 0.0
            scratch[b, s, 0, 0] = 0.0
            scratch[b, s, 0, N - 1] = 0.0
            scratch[b, s, 1, 0] = 0.0
            scratch[b, s, 1, N - 1] = 0.0

            for sample in range(samples):
                fy = qd.f32(0.0)
                fz = qd.f32(0.0)
                ry_sum = qd.f32(0.0)
                rz_sum = qd.f32(0.0)
                p_sum = qd.f32(0.0)
                for j in range(SUB):
                    fy += state[b, s, 0, 1]
                    fz += state[b, s, 1, 1]
                    for i in range(1, N - 1):
                        scratch[b, s, 0, i] = state[b, s, 0, i - 1] + state[b, s, 0, i + 1] - 2.0 * state[b, s, 0, i]
                        scratch[b, s, 1, i] = state[b, s, 1, i - 1] + state[b, s, 1, i + 1] - 2.0 * state[b, s, 1, i]
                    t = qd.cast(sample * SUB + j, qd.f32) * dt
                    cx = tx0 + t * sx
                    cy_tip = ty0 + t * sy
                    cz_tip = tz0 + t * sz
                    prev_vy = qd.f32(0.0)
                    prev_vz = qd.f32(0.0)
                    curr_vy = state[b, s, 2, 1]
                    curr_vz = state[b, s, 3, 1]
                    for i in range(1, N - 1):
                        next_vy = state[b, s, 2, i + 1]
                        next_vz = state[b, s, 3, i + 1]
                        c_y = scratch[b, s, 0, i]
                        c_z = scratch[b, s, 1, i]
                        lap_cy = scratch[b, s, 0, i - 1] + scratch[b, s, 0, i + 1] - 2.0 * c_y
                        lap_cz = scratch[b, s, 1, i - 1] + scratch[b, s, 1, i + 1] - 2.0 * c_z
                        lap_vy = prev_vy + next_vy - 2.0 * curr_vy
                        lap_vz = prev_vz + next_vz - 2.0 * curr_vz
                        ay = wave * c_y - bend * lap_cy - loss * curr_vy + visc * lap_vy
                        az = wave * c_z - bend * lap_cz - loss * curr_vz + visc * lap_vz
                        if qd.static(CONTACT):
                            cy_pick, cz_pick, load = _contact_accel(
                                p0 + qd.cast(i, qd.f32) * dx_grid - cx,
                                p1 + state[b, s, 0, i] - cy_tip,
                                p2 + state[b, s, 1, i] - cz_tip,
                                curr_vy,
                                curr_vz,
                                sx,
                                sy,
                                sz,
                                radius,
                                k,
                                d,
                                mu,
                                dt,
                            )
                            ay += cy_pick
                            az += cz_pick
                            if qd.static(TRACE):
                                ry_sum -= cy_pick
                                rz_sum -= cz_pick
                                p_sum += load
                        new_vy = curr_vy + dt * ay
                        new_vz = curr_vz + dt * az
                        state[b, s, 2, i] = new_vy
                        state[b, s, 3, i] = new_vz
                        state[b, s, 0, i] += dt * new_vy
                        state[b, s, 1, i] += dt * new_vz
                        prev_vy = curr_vy
                        prev_vz = curr_vz
                        curr_vy = next_vy
                        curr_vz = next_vz
                out[b, sample, s, 0] = fy * scale
                out[b, sample, s, 1] = fz * scale
                if qd.static(TRACE):
                    if qd.static(CONTACT):
                        reaction[b, sample, s, 0] = weight * ry_sum
                        reaction[b, sample, s, 1] = weight * rz_sum
                        normal_load[b, sample, s] = weight * p_sum
                    if (sample + 1) % trace_stride == 0:
                        frame = sample // trace_stride
                        for i in range(N):
                            displacement[b, frame, s, 0, i] = state[b, s, 0, i]
                            displacement[b, frame, s, 1, i] = state[b, s, 1, i]

    @qd.kernel
    def _step_warp(
        state: qd.types.ndarray(),  # (B, S, 4, N)
        coefficients: qd.types.ndarray(),  # (S, 12)
        tips: qd.types.ndarray(),  # (B, 2, 3)
        radius: qd.f32,
        out: qd.types.ndarray(),  # (B, samples, S, 2)
        samples: qd.i32,
        dt: qd.f32,
        reaction: qd.types.ndarray(),  # (B, samples, S, 2)
        normal_load: qd.types.ndarray(),  # (B, samples, S)
        displacement: qd.types.ndarray(),  # (B, frames, S, 2, N)
        node_mass: qd.types.ndarray(),  # (S,)
        trace_stride: qd.i32,
        WARP: qd.template(),
        MAX_N: qd.template(),
        TRACE: qd.template(),
        SUB: qd.template(),
        CONTACT: qd.template(),
    ):
        B = state.shape[0]
        COUNT = state.shape[1]
        N = state.shape[3]
        W = qd.static(WARP)
        qd.loop_config(block_dim=W)
        for gid in range(B * COUNT * W):
            pid = gid // W
            tid = gid % W
            b = pid // COUNT
            s = pid % COUNT

            y_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)
            z_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)
            vy_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)
            vz_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)
            cy_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)
            cz_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)
            nvy_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)
            nvz_sh = qd.simt.block.SharedArray((MAX_N,), qd.f32)

            idx = tid
            while idx < N:
                interior = (idx > 0) and (idx < N - 1)
                y_sh[idx] = state[b, s, 0, idx] if interior else qd.f32(0.0)
                z_sh[idx] = state[b, s, 1, idx] if interior else qd.f32(0.0)
                vy_sh[idx] = state[b, s, 2, idx] if interior else qd.f32(0.0)
                vz_sh[idx] = state[b, s, 3, idx] if interior else qd.f32(0.0)
                cy_sh[idx] = 0.0
                cz_sh[idx] = 0.0
                idx += W
            qd.simt.block.sync()

            p0 = coefficients[s, 0]
            p1 = coefficients[s, 1]
            p2 = coefficients[s, 2]
            dx_grid = coefficients[s, 3]
            wave = coefficients[s, 4]
            bend = coefficients[s, 5]
            loss = coefficients[s, 6]
            visc = coefficients[s, 7]
            k = coefficients[s, 8]
            d = coefficients[s, 9]
            mu = coefficients[s, 10]
            scale = coefficients[s, 11] / float(SUB)
            weight = node_mass[s] / float(SUB) if qd.static(TRACE) else qd.f32(0.0)

            tx0 = qd.f32(0.0)
            ty0 = qd.f32(0.0)
            tz0 = qd.f32(0.0)
            sx = qd.f32(0.0)
            sy = qd.f32(0.0)
            sz = qd.f32(0.0)
            if qd.static(CONTACT):
                tx0 = tips[b, 0, 0]
                ty0 = tips[b, 0, 1]
                tz0 = tips[b, 0, 2]
                inv_dur = qd.f32(1.0) / (qd.cast(samples * SUB, qd.f32) * dt)
                sx = (tips[b, 1, 0] - tx0) * inv_dur
                sy = (tips[b, 1, 1] - ty0) * inv_dur
                sz = (tips[b, 1, 2] - tz0) * inv_dur

            for sample in range(samples):
                fy = qd.f32(0.0)
                fz = qd.f32(0.0)
                ry = qd.f32(0.0)
                rz = qd.f32(0.0)
                pressure = qd.f32(0.0)
                for j in range(SUB):
                    if tid == 1:
                        fy += y_sh[1]
                        fz += z_sh[1]
                    idx = tid
                    while idx < N:
                        if idx > 0 and idx < N - 1:
                            cy_sh[idx] = y_sh[idx - 1] + y_sh[idx + 1] - 2.0 * y_sh[idx]
                            cz_sh[idx] = z_sh[idx - 1] + z_sh[idx + 1] - 2.0 * z_sh[idx]
                        idx += W
                    qd.simt.block.sync()
                    t = qd.cast(sample * SUB + j, qd.f32) * dt
                    cx = tx0 + t * sx
                    cy_tip = ty0 + t * sy
                    cz_tip = tz0 + t * sz
                    idx = tid
                    while idx < N:
                        if idx > 0 and idx < N - 1:
                            cy = cy_sh[idx]
                            cz = cz_sh[idx]
                            lap_cy = cy_sh[idx - 1] + cy_sh[idx + 1] - 2.0 * cy
                            lap_cz = cz_sh[idx - 1] + cz_sh[idx + 1] - 2.0 * cz
                            vy = vy_sh[idx]
                            vz = vz_sh[idx]
                            lap_vy = vy_sh[idx - 1] + vy_sh[idx + 1] - 2.0 * vy
                            lap_vz = vz_sh[idx - 1] + vz_sh[idx + 1] - 2.0 * vz
                            ay = wave * cy - bend * lap_cy - loss * vy + visc * lap_vy
                            az = wave * cz - bend * lap_cz - loss * vz + visc * lap_vz
                            if qd.static(CONTACT):
                                cy_pick, cz_pick, load = _contact_accel(
                                    p0 + qd.cast(idx, qd.f32) * dx_grid - cx,
                                    p1 + y_sh[idx] - cy_tip,
                                    p2 + z_sh[idx] - cz_tip,
                                    vy,
                                    vz,
                                    sx,
                                    sy,
                                    sz,
                                    radius,
                                    k,
                                    d,
                                    mu,
                                    dt,
                                )
                                ay += cy_pick
                                az += cz_pick
                                if qd.static(TRACE):
                                    ry -= cy_pick
                                    rz -= cz_pick
                                    pressure += load
                            nvy_sh[idx] = vy + dt * ay
                            nvz_sh[idx] = vz + dt * az
                        idx += W
                    qd.simt.block.sync()
                    idx = tid
                    while idx < N:
                        if idx > 0 and idx < N - 1:
                            nvy = nvy_sh[idx]
                            nvz = nvz_sh[idx]
                            vy_sh[idx] = nvy
                            vz_sh[idx] = nvz
                            y_sh[idx] += dt * nvy
                            z_sh[idx] += dt * nvz
                        idx += W
                    qd.simt.block.sync()
                if tid == 1:
                    out[b, sample, s, 0] = fy * scale
                    out[b, sample, s, 1] = fz * scale
                if qd.static(TRACE):
                    if qd.static(CONTACT):
                        ry_tot = qd.simt.subgroup.reduce_add(ry)
                        rz_tot = qd.simt.subgroup.reduce_add(rz)
                        p_tot = qd.simt.subgroup.reduce_add(pressure)
                        if tid == 0:
                            reaction[b, sample, s, 0] = weight * ry_tot
                            reaction[b, sample, s, 1] = weight * rz_tot
                            normal_load[b, sample, s] = weight * p_tot
                    if (sample + 1) % trace_stride == 0:
                        frame = sample // trace_stride
                        idx = tid
                        while idx < N:
                            displacement[b, frame, s, 0, idx] = y_sh[idx]
                            displacement[b, frame, s, 1, idx] = z_sh[idx]
                            idx += W
            idx = tid
            while idx < N:
                state[b, s, 0, idx] = y_sh[idx]
                state[b, s, 1, idx] = z_sh[idx]
                state[b, s, 2, idx] = vy_sh[idx]
                state[b, s, 3, idx] = vz_sh[idx]
                idx += W

    _KERNELS = {"portable": _step_portable, "warp": _step_warp}
    return _KERNELS


def integrate(state, coefficients, tips, radius, out, oversample, dt, trace, trace_stride, node_mass, scratch, dummies):
    """Run the matching Quadrants kernel (warp-shared on GPU, portable on CPU)."""
    import quadrants as qd
    from quadrants.lang import impl

    has_trace = trace is not None
    rx = trace.reaction if has_trace else dummies[0]
    nl = trace.normal_load if has_trace else dummies[1]
    disp = trace.displacement if has_trace else dummies[2]
    if max(out.numel(), disp.numel()) > _MAX_NDARRAY_ELEMENTS:
        raise ValueError(
            f"Requested output tensor ({max(out.numel(), disp.numel())} elements) exceeds Quadrants 32-bit ndarray "
            "indexing limit (2^31 - 1). Reduce samples, batch size, or increase trace_stride."
        )
    kernels = _get_kernels()
    stride = trace_stride or 0
    contact = radius > 0
    if state.is_cuda:
        nodes = state.shape[3]
        max_n = 65 if nodes <= 65 else (129 if nodes <= 129 else 257)
        warp = 64 if impl.current_cfg().arch == qd.amdgpu else 32
        with torch.cuda.device(state.device):
            kernels["warp"](
                state,
                coefficients,
                tips,
                float(radius),
                out,
                out.shape[1],
                float(dt),
                rx,
                nl,
                disp,
                node_mass,
                stride,
                warp,
                max_n,
                has_trace,
                oversample,
                contact,
            )
    else:
        kernels["portable"](
            state,
            coefficients,
            tips,
            float(radius),
            out,
            out.shape[1],
            float(dt),
            rx,
            nl,
            disp,
            node_mass,
            scratch,
            stride,
            has_trace,
            oversample,
            contact,
        )
