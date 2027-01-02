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
MAX_NDARRAY_ELEMENTS = (1 << 31) - 1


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
    if max(out.numel(), disp.numel()) > MAX_NDARRAY_ELEMENTS:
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


_BOWED_KERNELS: dict[str, Any] | None = None


def get_bowed_kernels() -> dict[str, Any]:
    """Compile and cache the Quadrants bowed-string waveguide and SVF corpus kernels."""
    global _BOWED_KERNELS
    if _BOWED_KERNELS is not None:
        return _BOWED_KERNELS

    import quadrants as qd

    @qd.func
    def _rosin_qd(dv: qd.f64, load: qd.f64) -> qd.f64:
        res = qd.f64(0.0)
        u = qd.abs(dv)
        if load > 0.0:
            if u <= 1.2 * load:
                res = dv
            else:
                lo = qd.f64(0.0)
                hi = u
                for _ in range(18):
                    x = 0.5 * (lo + hi)
                    mu = 0.35 + 0.45 * qd.exp(-10.0 * x) + 0.40 * qd.exp(-100.0 * x)
                    if x + load * mu > u:
                        hi = x
                    else:
                        lo = x
                mag = u - 0.5 * (lo + hi)
                res = mag if dv >= 0.0 else -mag
        return res

    @qd.kernel
    def _step_bowed_qd(
        up: qd.types.ndarray(dtype=qd.f64, ndim=2),
        down: qd.types.ndarray(dtype=qd.f64, ndim=2),
        lp_state: qd.types.ndarray(dtype=qd.f64, ndim=1),
        ap_x: qd.types.ndarray(dtype=qd.f64, ndim=1),
        ap_y: qd.types.ndarray(dtype=qd.f64, ndim=1),
        rough: qd.types.ndarray(dtype=qd.f64, ndim=1),
        rng_state: qd.types.ndarray(dtype=qd.u32, ndim=1),
        params: qd.types.ndarray(dtype=qd.f64, ndim=2),
        int_params: qd.types.ndarray(dtype=qd.i32, ndim=2),
        bow_ctrl: qd.types.ndarray(dtype=qd.f64, ndim=2),
        fin_ctrl: qd.types.ndarray(dtype=qd.f64, ndim=2),
        out_bridge: qd.types.ndarray(dtype=qd.f64, ndim=2),
        out_slip: qd.types.ndarray(dtype=qd.f64, ndim=1),
        out_work: qd.types.ndarray(dtype=qd.f64, ndim=1),
        n_samples: qd.i32,
        t_start: qd.i32,
        bridge_denom: qd.f64,
    ):
        for _ in range(1):
            t_cur = t_start
            inv_total = 1.0 / qd.cast(qd.max(n_samples * 2, 1), qd.f64)
            for samp in range(n_samples):
                bf0 = qd.f64(0.0)
                bf1 = qd.f64(0.0)
                bf2 = qd.f64(0.0)
                bf3 = qd.f64(0.0)
                slip_acc = qd.f64(0.0)
                work_acc = qd.f64(0.0)
                for sub in range(2):
                    frac = qd.cast(samp * 2 + sub + 1, qd.f64) * inv_total
                    t_idx = t_cur & 4095
                    for s in range(4):
                        n_up = int_params[s, 0]
                        n_dn = int_params[s, 1]
                        retain = params[s, 3]
                        lp_a = params[s, 4]
                        ap_c = params[s, 5]
                        w_in = up[s, (t_cur - n_up) & 4095]
                        lp_y = (1.0 - lp_a) * w_in + lp_a * lp_state[s]
                        lp_state[s] = lp_y
                        ap_out = ap_c * lp_y + ap_x[s] - ap_c * ap_y[s]
                        ap_x[s] = lp_y
                        ap_y[s] = ap_out
                        down[s, (t_cur + n_dn) & 4095] = -retain * ap_out

                    for s in range(4):
                        cpm = params[s, 1]
                        z_str = params[s, 2]
                        n_up = int_params[s, 0]
                        max_x = qd.cast(n_up - 2, qd.f64)

                        ff = fin_ctrl[s, 0] + frac * (fin_ctrl[s, 1] - fin_ctrl[s, 0])
                        if ff > 0.0:
                            xf_m = fin_ctrl[s, 2] + frac * (fin_ctrl[s, 3] - fin_ctrl[s, 2])
                            uf = qd.min(max_x, qd.max(1.0, xf_m * cpm))
                            kf = qd.cast(qd.floor(uf), qd.i32)
                            bf = qd.sqrt(qd.max(0.0, uf - qd.cast(kf, qd.f64)))
                            af = 1.0 - bf
                            nf = af * af + bf * bf
                            iu0 = (t_cur - kf) & 4095
                            id0 = (t_cur + kf) & 4095
                            iu1 = (t_cur - kf - 1) & 4095
                            id1 = (t_cur + kf + 1) & 4095
                            v_inc_f = af * (up[s, iu0] + down[s, id0]) + bf * (up[s, iu1] + down[s, id1])
                            df = -v_inc_f * ff / (nf * ff + 0.012)
                            up[s, iu0] += af * df
                            down[s, id0] += af * df
                            up[s, iu1] += bf * df
                            down[s, id1] += bf * df

                        fb = bow_ctrl[s, 2] + frac * (bow_ctrl[s, 3] - bow_ctrl[s, 2])
                        if fb > 0.0:
                            vb = bow_ctrl[s, 0] + frac * (bow_ctrl[s, 1] - bow_ctrl[s, 0])
                            xb_m = bow_ctrl[s, 4] + frac * (bow_ctrl[s, 5] - bow_ctrl[s, 4])
                            ub = qd.min(max_x, qd.max(1.0, xb_m * cpm))
                            kb = qd.cast(qd.floor(ub), qd.i32)
                            bb = ub - qd.cast(kb, qd.f64)
                            ab = 1.0 - bb
                            nb = ab * ab + bb * bb
                            r = rng_state[s]
                            r ^= r << 13
                            r ^= r >> 17
                            r ^= r << 5
                            rng_state[s] = r
                            rnd = qd.cast(r, qd.f64) * (1.0 / 2147483648.0) - 1.0
                            rough[s] += 0.22 * (rnd - rough[s])
                            v_eff = vb * (1.0 + 0.025 * rough[s])

                            iu0 = (t_cur - kb) & 4095
                            id0 = (t_cur + kb) & 4095
                            iu1 = (t_cur - kb - 1) & 4095
                            id1 = (t_cur + kb + 1) & 4095
                            v_inc = ab * (up[s, iu0] + down[s, id0]) + bb * (up[s, iu1] + down[s, id1])
                            dv = v_eff - v_inc
                            delta = _rosin_qd(dv, nb * fb / (2.0 * z_str)) / nb
                            up[s, iu0] += ab * delta
                            down[s, id0] += ab * delta
                            up[s, iu1] += bb * delta
                            down[s, id1] += bb * delta
                            v_str = v_inc + nb * delta
                            trac = 2.0 * z_str * delta
                            slip_acc += qd.abs(trac * (vb - v_str))
                            work_acc += qd.abs(trac * vb)

                    f_blocked = qd.f64(0.0)
                    for s in range(4):
                        f_blocked += 2.0 * params[s, 2] * down[s, t_idx]
                    v_bridge = f_blocked / bridge_denom
                    for s in range(4):
                        d_val = down[s, t_idx]
                        up[s, t_idx] = v_bridge - d_val
                        f_s = params[s, 2] * (2.0 * d_val - v_bridge)
                        if s == 0:
                            bf0 += f_s
                        elif s == 1:
                            bf1 += f_s
                        elif s == 2:
                            bf2 += f_s
                        else:
                            bf3 += f_s
                    t_cur += 1

                out_bridge[samp, 0] = 0.5 * bf0
                out_bridge[samp, 1] = 0.5 * bf1
                out_bridge[samp, 2] = 0.5 * bf2
                out_bridge[samp, 3] = 0.5 * bf3
                out_slip[samp] = 0.5 * slip_acc
                out_work[samp] = 0.5 * work_acc

    @qd.kernel
    def _corpus_svf_qd(
        drive: qd.types.ndarray(dtype=qd.f64, ndim=1),
        g: qd.types.ndarray(dtype=qd.f64, ndim=1),
        d: qd.types.ndarray(dtype=qd.f64, ndim=1),
        gl: qd.types.ndarray(dtype=qd.f64, ndim=1),
        gr: qd.types.ndarray(dtype=qd.f64, ndim=1),
        ic1: qd.types.ndarray(dtype=qd.f64, ndim=1),
        ic2: qd.types.ndarray(dtype=qd.f64, ndim=1),
        out: qd.types.ndarray(dtype=qd.f64, ndim=2),
        n_samples: qd.i32,
        n_modes: qd.i32,
    ):
        for _ in range(1):
            for i in range(n_samples):
                u = drive[i]
                acc_l = qd.f64(0.0)
                acc_r = qd.f64(0.0)
                for m in range(n_modes):
                    gm = g[m]
                    v3 = u - ic2[m]
                    v1 = d[m] * (ic1[m] + gm * v3)
                    v2 = ic2[m] + gm * v1
                    ic1[m] = 2.0 * v1 - ic1[m]
                    ic2[m] = 2.0 * v2 - ic2[m]
                    acc_l += v1 * gl[m]
                    acc_r += v1 * gr[m]
                out[i, 0] = acc_l
                out[i, 1] = acc_r

    _BOWED_KERNELS = {"step": _step_bowed_qd, "corpus": _corpus_svf_qd}
    return _BOWED_KERNELS


_WIND_KERNELS: dict[str, Any] | None = None


def _get_wind_kernels() -> dict[str, Any]:
    """Lazily compile Quadrants CPU kernels for real-time woodwind & brass waveguides."""
    global _WIND_KERNELS
    if _WIND_KERNELS is not None:
        return _WIND_KERNELS
    import quadrants as qd

    @qd.func
    def _read_ring_qd(buf: qd.types.ndarray(dtype=qd.f64, ndim=1), idx_f: qd.f64, mask: qd.i32) -> qd.f64:
        i0 = qd.cast(qd.floor(idx_f), qd.i32)
        frac = idx_f - qd.cast(i0, qd.f64)
        return (1.0 - frac) * buf[i0 & mask] + frac * buf[(i0 + 1) & mask]

    @qd.kernel
    def _step_wind_qd(
        p_fwd: qd.types.ndarray(dtype=qd.f64, ndim=1),
        p_bwd: qd.types.ndarray(dtype=qd.f64, ndim=1),
        jet_buf: qd.types.ndarray(dtype=qd.f64, ndim=1),
        state: qd.types.ndarray(dtype=qd.f64, ndim=1),
        rng_state: qd.types.ndarray(dtype=qd.u32, ndim=1),
        params: qd.types.ndarray(dtype=qd.f64, ndim=1),
        ctrl: qd.types.ndarray(dtype=qd.f64, ndim=1),
        out_rad: qd.types.ndarray(dtype=qd.f64, ndim=1),
        out_exhaust: qd.types.ndarray(dtype=qd.f64, ndim=1),
        n_samples: qd.i32,
        t_start: qd.i32,
        exciter_kind: qd.i32,
    ):
        """2x-oversampled (96 kHz) digital waveguide woodwind/brass exciter + bore kernel.

        exciter_kind: 0=flute (jet-edge), 1=clarinet (single-reed cyl),
                      2=oboe (double-reed cone), 3=brass (2nd-order lip valve + flared bell).
        """
        for _ in range(1):
            t_cur = t_start
            inv_total = 1.0 / qd.cast(qd.max(n_samples * 2, 1), qd.f64)
            dt_sub = 1.0 / 96000.0

            # Unpack fixed bore/exciter parameters
            r_bell = params[0]
            a_bell = params[1]
            a_cone = params[2]
            r_emb = params[3]
            reed_off = params[4]
            reed_slope = params[5]
            lip_q = params[6]
            lip_drive = params[7]
            lip_y0 = params[8]
            lip_gain = params[9]
            beta_brass = params[10]
            rad_leak = params[11]
            breath_gain = params[12]
            jet_gain = params[13]
            delay_slew = params[14]

            # Unpack control start/end targets for click-free linear block ramping
            pm0 = ctrl[0]
            pm1 = ctrl[1]
            dh0 = ctrl[2]
            dh1 = ctrl[3]
            dj0 = ctrl[4]
            dj1 = ctrl[5]
            wl0 = ctrl[6]
            wl1 = ctrl[7]
            turb0 = ctrl[8]
            turb1 = ctrl[9]
            uj0 = ctrl[10]
            uj1 = ctrl[11]

            # Persistent filter & mechanical states
            bell_lp = state[0]
            cone_lp = state[1]
            dc_lp = state[2]
            prev_pf = state[3]
            lip_y = state[4]
            lip_v = state[5]
            d_cur = state[6]
            noise_lp = state[7]
            noise_hp = state[8]
            prev_rad = state[9]

            for samp in range(n_samples):
                rad_acc = qd.f64(0.0)
                exh_acc = qd.f64(0.0)
                for sub in range(2):
                    frac = qd.cast(samp * 2 + sub + 1, qd.f64) * inv_total
                    pm = pm0 + frac * (pm1 - pm0)
                    d_tgt = dh0 + frac * (dh1 - dh0)
                    d_jet = dj0 + frac * (dj1 - dj0)
                    w_lip = wl0 + frac * (wl1 - wl0)
                    turb = turb0 + frac * (turb1 - turb0)
                    u_jet = uj0 + frac * (uj1 - uj0)

                    d_cur += delay_slew * (d_tgt - d_cur)
                    t_idx = t_cur & 4095

                    # PRNG bandpass-shaped aero turbulence / breath noise
                    r = rng_state[0]
                    r ^= r << 13
                    r ^= r >> 17
                    r ^= r << 5
                    rng_state[0] = r
                    rnd = qd.cast(r, qd.f64) * (1.0 / 2147483648.0) - 1.0
                    noise_lp += 0.24 * (rnd - noise_lp)
                    noise_hp += 0.045 * (noise_lp - noise_hp)
                    n_breath = (noise_lp - noise_hp) * turb * breath_gain

                    # 1. Read forward wave arriving at bell / open end
                    pf_raw = _read_ring_qd(p_fwd, qd.cast(t_cur, qd.f64) - d_cur, 4095)

                    # 2. Nonlinear brass wave steepening ("cuivre" brightening at fortissimo)
                    dp_f = pf_raw - prev_pf
                    prev_pf = pf_raw
                    pf = pf_raw
                    if beta_brass > 0.0:
                        pf = pf_raw + beta_brass * qd.tanh(pf_raw * dp_f * 8.0) * 0.42

                    # 3. Bell low-pass reflection + high-pass acoustic radiation
                    bell_lp += a_bell * (pf - bell_lp)
                    p_rad = (pf - bell_lp) + rad_leak * bell_lp
                    if beta_brass > 0.0:
                        # Radiated fortissimo brass shock-wave brilliance ("cuivre") out of the flared bell
                        p_rad = p_rad + 0.55 * beta_brass * qd.tanh(pf_raw * dp_f * 20.0)
                    elif exciter_kind == 2:
                        # Conical double-reed bell radiation asymmetry enriches even + odd harmonics without shifting reed DC
                        p_rad = p_rad + 0.65 * pf * pf

                    if exciter_kind == 0 or exciter_kind == 1:
                        # Open-end inverting reflection (flute open-open & clarinet closed-open)
                        p_bwd[t_idx] = -r_bell * bell_lp
                    else:
                        # Conical / flared spherical-wave reflection: zero DC + zero-phase-error AC harmonics
                        cone_lp += a_cone * (bell_lp - cone_lp)
                        p_bwd[t_idx] = r_bell * (bell_lp - cone_lp)

                    # 4. Read backward wave returning to mouthpiece / embouchure
                    pb = _read_ring_qd(p_bwd, qd.cast(t_cur, qd.f64) - d_cur, 4095)
                    p_out_fwd = qd.f64(0.0)

                    if exciter_kind == 0:
                        # Flute: Coltman/Verge air-jet delay line across labium edge
                        jet_in = pb * 0.85 + n_breath * 0.35
                        jet_buf[t_cur & 1023] = qd.tanh(jet_in * 1.4)
                        xj = _read_ring_qd(jet_buf, qd.cast(t_cur, qd.f64) - d_jet, 1023)
                        # Asymmetric labium offset (+0.15) produces realistic even + odd flute harmonics
                        xc = qd.min(1.18, qd.max(-1.18, xj * 1.35 + 0.15))
                        jet_exc = pm * jet_gain * (xc - 0.68 * xc * xc * xc - 0.148)
                        raw_f = -r_emb * pb + jet_exc + n_breath * (0.45 + 0.55 * pm)
                        dc_lp += 0.0025 * (raw_f - dc_lp)
                        p_out_fwd = qd.tanh((raw_f - dc_lp) * 1.1) / 1.1
                        p_rad = p_rad + 0.38 * (jet_exc + n_breath * 0.85)
                    elif exciter_kind == 1 or exciter_kind == 2:
                        # Clarinet (single reed) / Oboe (double reed): MSW nonlinear Bernoulli valve
                        pm_eff = pm * (1.0 + 0.14 * n_breath)
                        dp = pb - pm_eff
                        r_reed = qd.min(1.0, qd.max(-1.0, reed_off + reed_slope * dp))
                        raw_f = pm_eff + r_reed * dp + n_breath * 0.18 * pm
                        p_out_fwd = qd.tanh(raw_f * 0.92) / 0.92
                    else:
                        # Brass: 2nd-order frequency-normalized outward-striking lip reed + Bernoulli slit flow
                        pb_ac = pb - dc_lp
                        dc_lp += 0.0015 * (pb - dc_lp)
                        dp = pm - 0.72 * pb_ac
                        lip_a = (w_lip * w_lip) * (dp * lip_drive - lip_y) - (w_lip / lip_q) * lip_v
                        lip_v += dt_sub * lip_a
                        lip_y += dt_sub * lip_v
                        if lip_y < -lip_y0:
                            lip_y = -lip_y0 + 0.25 * (lip_y + lip_y0)
                            lip_v *= 0.60
                        lip_y = qd.min(1.4, qd.max(-1.4, lip_y))
                        y_open = qd.max(0.0, lip_y + lip_y0)
                        sgn = 1.0 if dp >= 0.0 else -1.0
                        u_lip = lip_gain * y_open * sgn * qd.sqrt(qd.abs(dp) + 1.0e-5)
                        raw_f = r_emb * pb_ac + u_lip + n_breath * 0.16 * pm
                        p_out_fwd = qd.tanh(raw_f * 0.88) / 0.88

                    p_fwd[t_idx] = p_out_fwd
                    # Subtle radiation DC-block + accumulate to 48 kHz
                    prev_rad += 0.003 * (p_rad - prev_rad)
                    rad_acc += p_rad - prev_rad
                    # Instantaneous bell exhaust particle velocity estimate (steady aero + acoustic flux)
                    exh_acc += 0.22 * u_jet + 1.6 * qd.abs(p_rad - prev_rad)
                    t_cur += 1

                out_rad[samp] = 0.5 * rad_acc
                out_exhaust[samp] = 0.5 * exh_acc

            state[0] = bell_lp
            state[1] = cone_lp
            state[2] = dc_lp
            state[3] = prev_pf
            state[4] = lip_y
            state[5] = lip_v
            state[6] = d_cur
            state[7] = noise_lp
            state[8] = noise_hp
            state[9] = prev_rad

    _WIND_KERNELS = {"step": _step_wind_qd, "corpus": get_bowed_kernels()["corpus"]}
    return _WIND_KERNELS
