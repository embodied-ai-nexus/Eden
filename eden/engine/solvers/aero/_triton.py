"""Optional CUDA Triton kernels for AERO transport, particle deposition, and diffusion.

Every kernel is algebraically identical to the pure-PyTorch reference path in
``particles.py`` and ``boundaries.py``, executes with zero host synchronization,
and eliminates large transient scatter/stencil buffers on CUDA devices.
"""

import importlib
from typing import Any

import torch

try:
    triton: Any = importlib.import_module("triton")
    tl: Any = importlib.import_module("triton.language")
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def can_use_triton(tensor: torch.Tensor) -> bool:
    return HAS_TRITON and tensor.is_cuda


if HAS_TRITON:

    @triton.jit
    def _limited_slope(bwd, fwd):
        centered = 0.5 * (bwd + fwd)
        bound = 2.0 * tl.minimum(tl.abs(bwd), tl.abs(fwd))
        return tl.where(bwd * fwd > 0.0, tl.maximum(tl.minimum(centered, bound), -bound), 0.0)

    @triton.jit
    def _mod_pos(idx, n):
        """Euclidean modulo into [0, n) for any int64 index."""
        r = idx % n
        return tl.where(r < 0, r + n, r)

    @triton.jit
    def _load_6_neighbors(
        field_ptr,
        base_b,
        ix,
        iy,
        iz,
        nx,
        ny,
        nz,
        sf_x,
        sf_y,
        sf_z,
        inlet_v,
        mask,
        PERIODIC: tl.constexpr,
        INLET_X0: tl.constexpr,
        INLET_X1: tl.constexpr,
        INLET_Y0: tl.constexpr,
        INLET_Y1: tl.constexpr,
        INLET_Z0: tl.constexpr,
        INLET_Z1: tl.constexpr,
    ):
        if PERIODIC:
            ix_lo = tl.where(ix == 0, nx - 1, ix - 1)
            ix_hi = tl.where(ix == nx - 1, 0, ix + 1)
            iy_lo = tl.where(iy == 0, ny - 1, iy - 1)
            iy_hi = tl.where(iy == ny - 1, 0, iy + 1)
            iz_lo = tl.where(iz == 0, nz - 1, iz - 1)
            iz_hi = tl.where(iz == nz - 1, 0, iz + 1)
        else:
            ix_lo = tl.maximum(ix - 1, 0)
            ix_hi = tl.minimum(ix + 1, nx - 1)
            iy_lo = tl.maximum(iy - 1, 0)
            iy_hi = tl.minimum(iy + 1, ny - 1)
            iz_lo = tl.maximum(iz - 1, 0)
            iz_hi = tl.minimum(iz + 1, nz - 1)

        vx_lo = tl.load(field_ptr + base_b + ix_lo * sf_x + iy * sf_y + iz * sf_z, mask=mask, other=0.0)
        vx_hi = tl.load(field_ptr + base_b + ix_hi * sf_x + iy * sf_y + iz * sf_z, mask=mask, other=0.0)
        vy_lo = tl.load(field_ptr + base_b + ix * sf_x + iy_lo * sf_y + iz * sf_z, mask=mask, other=0.0)
        vy_hi = tl.load(field_ptr + base_b + ix * sf_x + iy_hi * sf_y + iz * sf_z, mask=mask, other=0.0)
        vz_lo = tl.load(field_ptr + base_b + ix * sf_x + iy * sf_y + iz_lo * sf_z, mask=mask, other=0.0)
        vz_hi = tl.load(field_ptr + base_b + ix * sf_x + iy * sf_y + iz_hi * sf_z, mask=mask, other=0.0)

        if not PERIODIC:
            if INLET_X0:
                vx_lo = tl.where(ix == 0, inlet_v, vx_lo)
            if INLET_X1:
                vx_hi = tl.where(ix == nx - 1, inlet_v, vx_hi)
            if INLET_Y0:
                vy_lo = tl.where(iy == 0, inlet_v, vy_lo)
            if INLET_Y1:
                vy_hi = tl.where(iy == ny - 1, inlet_v, vy_hi)
            if INLET_Z0:
                vz_lo = tl.where(iz == 0, inlet_v, vz_lo)
            if INLET_Z1:
                vz_hi = tl.where(iz == nz - 1, inlet_v, vz_hi)

        return vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi

    @triton.jit
    def _trilinear_sample(
        u_ptr,
        base_c,
        qx,
        qy,
        qz,
        nx_c,
        ny_c,
        nz_c,
        su_x,
        su_y,
        su_z,
        mask,
        PERIODIC: tl.constexpr,
    ):
        """Trilinear sample of one staggered component at continuous lattice coords (qx, qy, qz)."""
        # Keep float->int64 conversion exact and overflow-free (even for huge finite floats).
        fin = (tl.abs(qx) < 1e7) & (tl.abs(qy) < 1e7) & (tl.abs(qz) < 1e7)
        sx = tl.where(fin, qx, 0.0)
        sy = tl.where(fin, qy, 0.0)
        sz = tl.where(fin, qz, 0.0)
        if PERIODIC:
            bx_f = tl.floor(sx)
            by_f = tl.floor(sy)
            bz_f = tl.floor(sz)
            fx = sx - bx_f
            fy = sy - by_f
            fz = sz - bz_f
            x0 = _mod_pos(bx_f.to(tl.int64), nx_c)
            y0 = _mod_pos(by_f.to(tl.int64), ny_c)
            z0 = _mod_pos(bz_f.to(tl.int64), nz_c)
            x1 = tl.where(x0 + 1 == nx_c, 0, x0 + 1)
            y1 = tl.where(y0 + 1 == ny_c, 0, y0 + 1)
            z1 = tl.where(z0 + 1 == nz_c, 0, z0 + 1)
        else:
            max_x = tl.full((), nx_c - 1, sx.dtype)
            max_y = tl.full((), ny_c - 1, sy.dtype)
            max_z = tl.full((), nz_c - 1, sz.dtype)
            cx = tl.maximum(tl.minimum(sx, max_x), 0.0)
            cy = tl.maximum(tl.minimum(sy, max_y), 0.0)
            cz = tl.maximum(tl.minimum(sz, max_z), 0.0)
            bx_f = tl.floor(cx)
            by_f = tl.floor(cy)
            bz_f = tl.floor(cz)
            fx = cx - bx_f
            fy = cy - by_f
            fz = cz - bz_f
            x0 = bx_f.to(tl.int64)
            y0 = by_f.to(tl.int64)
            z0 = bz_f.to(tl.int64)
            x1 = tl.minimum(x0 + 1, nx_c - 1)
            y1 = tl.minimum(y0 + 1, ny_c - 1)
            z1 = tl.minimum(z0 + 1, nz_c - 1)

        ox0 = base_c + x0 * su_x
        ox1 = base_c + x1 * su_x
        oy0 = y0 * su_y
        oy1 = y1 * su_y
        oz0 = z0 * su_z
        oz1 = z1 * su_z
        c000 = tl.load(u_ptr + ox0 + oy0 + oz0, mask=mask, other=0.0)
        c001 = tl.load(u_ptr + ox0 + oy0 + oz1, mask=mask, other=0.0)
        c010 = tl.load(u_ptr + ox0 + oy1 + oz0, mask=mask, other=0.0)
        c011 = tl.load(u_ptr + ox0 + oy1 + oz1, mask=mask, other=0.0)
        c100 = tl.load(u_ptr + ox1 + oy0 + oz0, mask=mask, other=0.0)
        c101 = tl.load(u_ptr + ox1 + oy0 + oz1, mask=mask, other=0.0)
        c110 = tl.load(u_ptr + ox1 + oy1 + oz0, mask=mask, other=0.0)
        c111 = tl.load(u_ptr + ox1 + oy1 + oz1, mask=mask, other=0.0)
        c00 = c000 + fz * (c001 - c000)
        c01 = c010 + fz * (c011 - c010)
        c10 = c100 + fz * (c101 - c100)
        c11 = c110 + fz * (c111 - c110)
        c0 = c00 + fy * (c01 - c00)
        c1 = c10 + fy * (c11 - c10)
        val = c0 + fx * (c1 - c0)
        return tl.where(fin, val, qx + qy + qz)

    @triton.jit
    def _scatter_affine(
        mass_ptr,
        mom_ptr,
        b_off,
        ix,
        iy,
        iz,
        nx,
        ny,
        nz,
        v,
        gx,
        gy,
        gz,
        dx,
        dy,
        dz,
        mask,
        PERIODIC: tl.constexpr,
    ):
        """Scatter a particle's affine velocity profile onto up to 8 surrounding MAC faces."""
        # Sanitize floor before int64 cast; |d| < 1e7 is False for NaN, +-Inf, and blown-up floats.
        bx_f = tl.where(tl.abs(dx) < 1e7, tl.floor(dx), 0.0)
        by_f = tl.where(tl.abs(dy) < 1e7, tl.floor(dy), 0.0)
        bz_f = tl.where(tl.abs(dz) < 1e7, tl.floor(dz), 0.0)

        fx = dx - bx_f
        fy = dy - by_f
        fz = dz - bz_f

        wx0 = 1.0 - tl.abs(fx)
        wx1 = 1.0 - tl.abs(1.0 - fx)
        wy0 = 1.0 - tl.abs(fy)
        wy1 = 1.0 - tl.abs(1.0 - fy)
        wz0 = 1.0 - tl.abs(fz)
        wz1 = 1.0 - tl.abs(1.0 - fz)

        if PERIODIC:
            x0 = _mod_pos(ix + bx_f.to(tl.int64), nx)
            y0 = _mod_pos(iy + by_f.to(tl.int64), ny)
            z0 = _mod_pos(iz + bz_f.to(tl.int64), nz)
            x1 = tl.where(x0 + 1 == nx, 0, x0 + 1)
            y1 = tl.where(y0 + 1 == ny, 0, y0 + 1)
            z1 = tl.where(z0 + 1 == nz, 0, z0 + 1)
        else:
            nx_f = tl.full((), nx, bx_f.dtype)
            ny_f = tl.full((), ny, by_f.dtype)
            nz_f = tl.full((), nz, bz_f.dtype)
            rx0 = ix + tl.maximum(tl.minimum(bx_f, nx_f), -nx_f - 1.0).to(tl.int64)
            ry0 = iy + tl.maximum(tl.minimum(by_f, ny_f), -ny_f - 1.0).to(tl.int64)
            rz0 = iz + tl.maximum(tl.minimum(bz_f, nz_f), -nz_f - 1.0).to(tl.int64)
            rx1 = rx0 + 1
            ry1 = ry0 + 1
            rz1 = rz0 + 1
            wx0 = tl.where((rx0 >= 0) & (rx0 < nx), wx0, 0.0)
            wx1 = tl.where((rx1 >= 0) & (rx1 < nx), wx1, 0.0)
            wy0 = tl.where((ry0 >= 0) & (ry0 < ny), wy0, 0.0)
            wy1 = tl.where((ry1 >= 0) & (ry1 < ny), wy1, 0.0)
            wz0 = tl.where((rz0 >= 0) & (rz0 < nz), wz0, 0.0)
            wz1 = tl.where((rz1 >= 0) & (rz1 < nz), wz1, 0.0)
            x0 = tl.maximum(tl.minimum(rx0, nx - 1), 0)
            x1 = tl.maximum(tl.minimum(rx1, nx - 1), 0)
            y0 = tl.maximum(tl.minimum(ry0, ny - 1), 0)
            y1 = tl.maximum(tl.minimum(ry1, ny - 1), 0)
            z0 = tl.maximum(tl.minimum(rz0, nz - 1), 0)
            z1 = tl.maximum(tl.minimum(rz1, nz - 1), 0)

        v0 = v - 0.5 * (gx * fx + gy * fy + gz * fz)
        hx = 0.5 * gx
        hy = 0.5 * gy
        hz = 0.5 * gz
        n_yz = ny * nz

        for cx in tl.static_range(2):
            xx = x0 if cx == 0 else x1
            wx = wx0 if cx == 0 else wx1
            vx = v0 if cx == 0 else v0 + hx
            ox = b_off + xx * n_yz
            for cy in tl.static_range(2):
                yy = y0 if cy == 0 else y1
                wxy = wx * (wy0 if cy == 0 else wy1)
                vxy = vx if cy == 0 else vx + hy
                oxy = ox + yy * nz
                for cz in tl.static_range(2):
                    zz = z0 if cz == 0 else z1
                    w = wxy * (wz0 if cz == 0 else wz1)
                    val = vxy if cz == 0 else vxy + hz
                    off = oxy + zz
                    m_c = mask & (w != 0.0)
                    tl.atomic_add(mass_ptr + off, w, mask=m_c)
                    tl.atomic_add(mom_ptr + off, w * val, mask=m_c)

    @triton.jit
    def _sample_vec3_kernel(
        u_ptr,
        pts_ptr,
        out_ptr,
        total,
        n_pts,
        nx,
        ny,
        nz,
        su_b,
        su_c,
        su_x,
        su_y,
        su_z,
        sp_b,
        sp_n,
        sp_c,
        PERIODIC: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = pid < total
        b = pid // n_pts
        m = pid - b * n_pts
        base_p = b * sp_b + m * sp_n
        px = tl.load(pts_ptr + base_p, mask=mask, other=0.0)
        py = tl.load(pts_ptr + base_p + sp_c, mask=mask, other=0.0)
        pz = tl.load(pts_ptr + base_p + 2 * sp_c, mask=mask, other=0.0)
        base_b = b * su_b
        nx0 = nx if PERIODIC else nx + 1
        ny1 = ny if PERIODIC else ny + 1
        nz2 = nz if PERIODIC else nz + 1
        u0 = _trilinear_sample(u_ptr, base_b, px, py - 0.5, pz - 0.5, nx0, ny, nz, su_x, su_y, su_z, mask, PERIODIC)
        u1 = _trilinear_sample(
            u_ptr, base_b + su_c, px - 0.5, py, pz - 0.5, nx, ny1, nz, su_x, su_y, su_z, mask, PERIODIC
        )
        u2 = _trilinear_sample(
            u_ptr, base_b + 2 * su_c, px - 0.5, py - 0.5, pz, nx, ny, nz2, su_x, su_y, su_z, mask, PERIODIC
        )
        base_o = pid * 3
        tl.store(out_ptr + base_o, u0, mask=mask)
        tl.store(out_ptr + base_o + 1, u1, mask=mask)
        tl.store(out_ptr + base_o + 2, u2, mask=mask)

    @triton.jit
    def _sample_scalar_kernel(
        field_ptr,
        pts_ptr,
        out_ptr,
        total,
        n_pts,
        nx_c,
        ny_c,
        nz_c,
        sf_b,
        sf_x,
        sf_y,
        sf_z,
        sp_b,
        sp_n,
        sp_c,
        COMP: tl.constexpr,
        PERIODIC: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = pid < total
        b = pid // n_pts
        m = pid - b * n_pts
        base_p = b * sp_b + m * sp_n
        px = tl.load(pts_ptr + base_p, mask=mask, other=0.0)
        py = tl.load(pts_ptr + base_p + sp_c, mask=mask, other=0.0)
        pz = tl.load(pts_ptr + base_p + 2 * sp_c, mask=mask, other=0.0)
        qx = px if COMP == 0 else px - 0.5
        qy = py if COMP == 1 else py - 0.5
        qz = pz if COMP == 2 else pz - 0.5
        val = _trilinear_sample(field_ptr, b * sf_b, qx, qy, qz, nx_c, ny_c, nz_c, sf_x, sf_y, sf_z, mask, PERIODIC)
        tl.store(out_ptr + pid, val, mask=mask)

    @triton.jit
    def _advect_deposit_kernel(
        u_ptr,
        courant_ptr,
        mass_ptr,
        mom_ptr,
        total,
        nx,
        ny,
        nz,
        su_b,
        su_c,
        su_x,
        su_y,
        su_z,
        inlet_val: tl.float64,
        COMP: tl.constexpr,
        PERIODIC: tl.constexpr,
        INLET_X0: tl.constexpr,
        INLET_X1: tl.constexpr,
        INLET_Y0: tl.constexpr,
        INLET_Y1: tl.constexpr,
        INLET_Z0: tl.constexpr,
        INLET_Z1: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused midpoint trace + 6-neighbor limited slope + 8-corner trilinear affine scatter."""
        pid = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = pid < total
        lx = nx if PERIODIC else nx + (1 if COMP == 0 else 0)
        ly = ny if PERIODIC else ny + (1 if COMP == 1 else 0)
        lz = nz if PERIODIC else nz + (1 if COMP == 2 else 0)
        l_yz = ly * lz
        l_xyz = lx * l_yz
        b = pid // l_xyz
        rem = pid - b * l_xyz
        ix = rem // l_yz
        rem2 = rem - ix * l_yz
        iy = rem2 // lz
        iz = rem2 - iy * lz

        base_b = b * su_b
        base_f = base_b + COMP * su_c
        v = tl.load(u_ptr + base_f + ix * su_x + iy * su_y + iz * su_z, mask=mask, other=0.0)
        c_b = tl.load(courant_ptr + b, mask=mask, other=0.0)

        # Midpoint trace in registers from seed (ix + ox, iy + oy, iz + oz).
        px0 = ix.to(v.dtype) + (0.0 if COMP == 0 else 0.5)
        py0 = iy.to(v.dtype) + (0.0 if COMP == 1 else 0.5)
        pz0 = iz.to(v.dtype) + (0.0 if COMP == 2 else 0.5)
        nx0 = nx if PERIODIC else nx + 1
        ny1 = ny if PERIODIC else ny + 1
        nz2 = nz if PERIODIC else nz + 1
        u0_s = (
            v
            if COMP == 0
            else _trilinear_sample(
                u_ptr, base_b, px0, py0 - 0.5, pz0 - 0.5, nx0, ny, nz, su_x, su_y, su_z, mask, PERIODIC
            )
        )
        u1_s = (
            v
            if COMP == 1
            else _trilinear_sample(
                u_ptr, base_b + su_c, px0 - 0.5, py0, pz0 - 0.5, nx, ny1, nz, su_x, su_y, su_z, mask, PERIODIC
            )
        )
        u2_s = (
            v
            if COMP == 2
            else _trilinear_sample(
                u_ptr, base_b + 2 * su_c, px0 - 0.5, py0 - 0.5, pz0, nx, ny, nz2, su_x, su_y, su_z, mask, PERIODIC
            )
        )
        half_c = 0.5 * c_b
        mx = px0 + half_c * u0_s
        my = py0 + half_c * u1_s
        mz = pz0 + half_c * u2_s
        dx = c_b * _trilinear_sample(
            u_ptr, base_b, mx, my - 0.5, mz - 0.5, nx0, ny, nz, su_x, su_y, su_z, mask, PERIODIC
        )
        dy = c_b * _trilinear_sample(
            u_ptr, base_b + su_c, mx - 0.5, my, mz - 0.5, nx, ny1, nz, su_x, su_y, su_z, mask, PERIODIC
        )
        dz = c_b * _trilinear_sample(
            u_ptr, base_b + 2 * su_c, mx - 0.5, my - 0.5, mz, nx, ny, nz2, su_x, su_y, su_z, mask, PERIODIC
        )

        inlet_v = tl.full((), inlet_val, v.dtype)
        vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi = _load_6_neighbors(
            u_ptr,
            base_f,
            ix,
            iy,
            iz,
            lx,
            ly,
            lz,
            su_x,
            su_y,
            su_z,
            inlet_v,
            mask,
            PERIODIC,
            INLET_X0,
            INLET_X1,
            INLET_Y0,
            INLET_Y1,
            INLET_Z0,
            INLET_Z1,
        )
        gx = _limited_slope(v - vx_lo, vx_hi - v)
        gy = _limited_slope(v - vy_lo, vy_hi - v)
        gz = _limited_slope(v - vz_lo, vz_hi - v)
        _scatter_affine(mass_ptr, mom_ptr, b * l_xyz, ix, iy, iz, lx, ly, lz, v, gx, gy, gz, dx, dy, dz, mask, PERIODIC)

    @triton.jit
    def _deposit_kernel(
        field_ptr,
        delta_ptr,
        mass_ptr,
        mom_ptr,
        total,
        nx,
        ny,
        nz,
        sf_b,
        sf_x,
        sf_y,
        sf_z,
        sd_b,
        sd_n,
        sd_c,
        inlet_val: tl.float64,
        PERIODIC: tl.constexpr,
        INLET_X0: tl.constexpr,
        INLET_X1: tl.constexpr,
        INLET_Y0: tl.constexpr,
        INLET_Y1: tl.constexpr,
        INLET_Z0: tl.constexpr,
        INLET_Z1: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = pid < total
        n_yz = ny * nz
        n_xyz = nx * n_yz
        b = pid // n_xyz
        rem = pid - b * n_xyz
        ix = rem // n_yz
        rem2 = rem - ix * n_yz
        iy = rem2 // nz
        iz = rem2 - iy * nz

        base_b = b * sf_b
        v = tl.load(field_ptr + base_b + ix * sf_x + iy * sf_y + iz * sf_z, mask=mask, other=0.0)
        inlet_v = tl.full((), inlet_val, v.dtype)
        vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi = _load_6_neighbors(
            field_ptr,
            base_b,
            ix,
            iy,
            iz,
            nx,
            ny,
            nz,
            sf_x,
            sf_y,
            sf_z,
            inlet_v,
            mask,
            PERIODIC,
            INLET_X0,
            INLET_X1,
            INLET_Y0,
            INLET_Y1,
            INLET_Z0,
            INLET_Z1,
        )
        gx = _limited_slope(v - vx_lo, vx_hi - v)
        gy = _limited_slope(v - vy_lo, vy_hi - v)
        gz = _limited_slope(v - vz_lo, vz_hi - v)

        base_d = b * sd_b + rem * sd_n
        dx = tl.load(delta_ptr + base_d, mask=mask, other=0.0)
        dy = tl.load(delta_ptr + base_d + sd_c, mask=mask, other=0.0)
        dz = tl.load(delta_ptr + base_d + 2 * sd_c, mask=mask, other=0.0)
        _scatter_affine(mass_ptr, mom_ptr, b * n_xyz, ix, iy, iz, nx, ny, nz, v, gx, gy, gz, dx, dy, dz, mask, PERIODIC)

    @triton.jit
    def _diffuse_kernel(
        field_ptr,
        out_ptr,
        diff_ptr,
        diff_scalar: tl.float64,
        total,
        nx,
        ny,
        nz,
        sf_b,
        sf_x,
        sf_y,
        sf_z,
        inlet_val: tl.float64,
        DIFF_IS_TENSOR: tl.constexpr,
        PERIODIC: tl.constexpr,
        INLET_X0: tl.constexpr,
        INLET_X1: tl.constexpr,
        INLET_Y0: tl.constexpr,
        INLET_Y1: tl.constexpr,
        INLET_Z0: tl.constexpr,
        INLET_Z1: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = pid < total
        n_yz = ny * nz
        n_xyz = nx * n_yz
        b = pid // n_xyz
        rem = pid - b * n_xyz
        ix = rem // n_yz
        rem2 = rem - ix * n_yz
        iy = rem2 // nz
        iz = rem2 - iy * nz

        base_b = b * sf_b
        v = tl.load(field_ptr + base_b + ix * sf_x + iy * sf_y + iz * sf_z, mask=mask, other=0.0)
        inlet_v = tl.full((), inlet_val, v.dtype)
        vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi = _load_6_neighbors(
            field_ptr,
            base_b,
            ix,
            iy,
            iz,
            nx,
            ny,
            nz,
            sf_x,
            sf_y,
            sf_z,
            inlet_v,
            mask,
            PERIODIC,
            INLET_X0,
            INLET_X1,
            INLET_Y0,
            INLET_Y1,
            INLET_Z0,
            INLET_Z1,
        )
        lap = (vx_hi - v) - (v - vx_lo) + (vy_hi - v) - (v - vy_lo) + (vz_hi - v) - (v - vz_lo)
        coeff = tl.load(diff_ptr + b, mask=mask, other=0.0) if DIFF_IS_TENSOR else tl.full((), diff_scalar, v.dtype)
        tl.store(out_ptr + pid, v + coeff * lap, mask=mask)

    @triton.jit
    def _axis_flux(
        u_ptr,
        base_b,
        base_v,
        v0,
        coord_a,
        coord_b,
        coord_c,
        len_a,
        n_i,
        s_a,
        s_b,
        s_c,
        su_c,
        inlet_v,
        wind_v,
        nu_v,
        mask,
        AXIS: tl.constexpr,
        COMP: tl.constexpr,
        MUSCL: tl.constexpr,
        INLET_LO: tl.constexpr,
        INLET_HI: tl.constexpr,
        OPEN_LO: tl.constexpr,
        OPEN_HI: tl.constexpr,
    ):
        """Flux difference (flux_hi - flux_lo) of component COMP along flux axis AXIS.

        `coord_a` is the coordinate along AXIS (stride `s_a`, length `len_a`).
        `coord_b` and `coord_c` are the other two axes (with `coord_b` chosen as COMP's axis
        when `COMP != AXIS`, having cell count `n_i`).
        """
        am1 = tl.maximum(coord_a - 1, 0)
        ap1 = tl.minimum(coord_a + 1, len_a - 1)
        off_bc = coord_b * s_b + coord_c * s_c
        vm1 = tl.load(u_ptr + base_v + am1 * s_a + off_bc, mask=mask, other=0.0)
        vp1 = tl.load(u_ptr + base_v + ap1 * s_a + off_bc, mask=mask, other=0.0)
        if INLET_LO:
            vm1 = tl.where(coord_a == 0, inlet_v, vm1)
        if INLET_HI:
            vp1 = tl.where(coord_a == len_a - 1, inlet_v, vp1)
        if MUSCL:
            am2 = tl.maximum(coord_a - 2, 0)
            ap2 = tl.minimum(coord_a + 2, len_a - 1)
            vm2 = tl.load(u_ptr + base_v + am2 * s_a + off_bc, mask=mask, other=0.0)
            vp2 = tl.load(u_ptr + base_v + ap2 * s_a + off_bc, mask=mask, other=0.0)
        else:
            vm2 = v0
            vp2 = v0

        base_ua = base_b + AXIS * su_c
        if COMP == AXIS:
            sm1 = tl.load(u_ptr + base_ua + am1 * s_a + off_bc, mask=mask, other=0.0)
            sp1 = tl.load(u_ptr + base_ua + ap1 * s_a + off_bc, mask=mask, other=0.0)
            adv_lo = 0.5 * (sm1 + v0)
            adv_hi = 0.5 * (v0 + sp1)
        else:
            bm = tl.maximum(coord_b - 1, 0)
            bp = tl.minimum(coord_b, n_i - 1)
            off_c = coord_c * s_c
            s00 = tl.load(u_ptr + base_ua + coord_a * s_a + bm * s_b + off_c, mask=mask, other=0.0)
            s01 = tl.load(u_ptr + base_ua + coord_a * s_a + bp * s_b + off_c, mask=mask, other=0.0)
            s10 = tl.load(u_ptr + base_ua + (coord_a + 1) * s_a + bm * s_b + off_c, mask=mask, other=0.0)
            s11 = tl.load(u_ptr + base_ua + (coord_a + 1) * s_a + bp * s_b + off_c, mask=mask, other=0.0)
            adv_lo = 0.5 * (s00 + s01)
            adv_hi = 0.5 * (s10 + s11)

        diff_lo = v0 - vm1
        diff_hi = vp1 - v0
        if MUSCL:
            s_m1 = tl.where(coord_a >= 2, 0.5 * _limited_slope(vm1 - vm2, diff_lo), 0.0)
            s_0 = tl.where((coord_a >= 1) & (coord_a <= len_a - 2), 0.5 * _limited_slope(diff_lo, diff_hi), 0.0)
            s_p1 = tl.where(coord_a <= len_a - 3, 0.5 * _limited_slope(diff_hi, vp2 - vp1), 0.0)
            lo_ext = wind_v if OPEN_LO else vm1
            hi_ext = wind_v if OPEN_HI else vp1
            left_lo = tl.where(coord_a == 0, lo_ext, vm1 + s_m1)
            right_lo = v0 - s_0
            left_hi = v0 + s_0
            right_hi = tl.where(coord_a == len_a - 1, hi_ext, vp1 - s_p1)
        else:
            left_lo = vm1
            right_lo = v0
            left_hi = v0
            right_hi = vp1
        flux_lo = adv_lo * tl.where(adv_lo >= 0.0, left_lo, right_lo) - nu_v * diff_lo
        flux_hi = adv_hi * tl.where(adv_hi >= 0.0, left_hi, right_hi) - nu_v * diff_hi
        return flux_hi - flux_lo

    @triton.jit
    def _open_transport_kernel(
        u_ptr,
        delta_ptr,
        total,
        nx,
        ny,
        nz,
        su_b,
        su_c,
        su_x,
        su_y,
        su_z,
        inlet_i: tl.float64,
        wind_i: tl.float64,
        nu_over_dx: tl.float64,
        COMP: tl.constexpr,
        MUSCL: tl.constexpr,
        INLET_X0: tl.constexpr,
        INLET_X1: tl.constexpr,
        INLET_Y0: tl.constexpr,
        INLET_Y1: tl.constexpr,
        INLET_Z0: tl.constexpr,
        INLET_Z1: tl.constexpr,
        OPEN_X0: tl.constexpr,
        OPEN_X1: tl.constexpr,
        OPEN_Y0: tl.constexpr,
        OPEN_Y1: tl.constexpr,
        OPEN_Z0: tl.constexpr,
        OPEN_Z1: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = pid < total
        lx = nx + (1 if COMP == 0 else 0)
        ly = ny + (1 if COMP == 1 else 0)
        lz = nz + (1 if COMP == 2 else 0)
        l_yz = ly * lz
        l_xyz = lx * l_yz
        b = pid // l_xyz
        rem = pid - b * l_xyz
        ix = rem // l_yz
        rem2 = rem - ix * l_yz
        iy = rem2 // lz
        iz = rem2 - iy * lz

        base_b = b * su_b
        base_v = base_b + COMP * su_c
        v0 = tl.load(u_ptr + base_v + ix * su_x + iy * su_y + iz * su_z, mask=mask, other=0.0)
        inlet_v = tl.full((), inlet_i, v0.dtype)
        wind_v = tl.full((), wind_i, v0.dtype)
        nu_v = tl.full((), nu_over_dx, v0.dtype)

        # Axis j = 0 (x): pass COMP's axis as coord_b when COMP != 0.
        acc = -_axis_flux(
            u_ptr,
            base_b,
            base_v,
            v0,
            ix,
            iz if COMP == 2 else iy,
            iy if COMP == 2 else iz,
            lx,
            nz if COMP == 2 else ny,
            su_x,
            su_z if COMP == 2 else su_y,
            su_y if COMP == 2 else su_z,
            su_c,
            inlet_v,
            wind_v,
            nu_v,
            mask,
            0,
            COMP,
            MUSCL,
            INLET_X0,
            INLET_X1,
            OPEN_X0,
            OPEN_X1,
        )
        # Axis j = 1 (y): pass COMP's axis as coord_b when COMP != 1.
        acc -= _axis_flux(
            u_ptr,
            base_b,
            base_v,
            v0,
            iy,
            iz if COMP == 2 else ix,
            ix if COMP == 2 else iz,
            ly,
            nz if COMP == 2 else nx,
            su_y,
            su_z if COMP == 2 else su_x,
            su_x if COMP == 2 else su_z,
            su_c,
            inlet_v,
            wind_v,
            nu_v,
            mask,
            1,
            COMP,
            MUSCL,
            INLET_Y0,
            INLET_Y1,
            OPEN_Y0,
            OPEN_Y1,
        )
        # Axis j = 2 (z): pass COMP's axis as coord_b when COMP != 2.
        acc -= _axis_flux(
            u_ptr,
            base_b,
            base_v,
            v0,
            iz,
            iy if COMP == 1 else ix,
            ix if COMP == 1 else iy,
            lz,
            ny if COMP == 1 else nx,
            su_z,
            su_y if COMP == 1 else su_x,
            su_x if COMP == 1 else su_y,
            su_c,
            inlet_v,
            wind_v,
            nu_v,
            mask,
            2,
            COMP,
            MUSCL,
            INLET_Z0,
            INLET_Z1,
            OPEN_Z0,
            OPEN_Z1,
        )
        tl.store(delta_ptr + base_v + ix * su_x + iy * su_y + iz * su_z, acc, mask=mask)


def triton_sample_vec3(
    u: torch.Tensor, points: torch.Tensor, size: tuple[int, int, int], *, periodic: bool
) -> torch.Tensor:
    """Trilinearly sample all three staggered MAC velocity components at world-cell points."""
    assert HAS_TRITON
    u_c = u.contiguous()
    b, n_pts, _ = points.shape
    if points.size(0) != u_c.size(0):
        raise ValueError(f"Batch mismatch between velocity ({u_c.size(0)}) and points ({points.size(0)}).")
    total = b * n_pts
    out = torch.empty((b, n_pts, 3), device=u.device, dtype=u.dtype)
    block = 256
    grid = ((total + block - 1) // block,)
    nx, ny, nz = size
    su_b, su_c, su_x, su_y, su_z = u_c.stride()
    sp_b, sp_n, sp_c = points.stride()
    _sample_vec3_kernel[grid](
        u_c,
        points,
        out,
        total,
        n_pts,
        nx,
        ny,
        nz,
        su_b,
        su_c,
        su_x,
        su_y,
        su_z,
        sp_b,
        sp_n,
        sp_c,
        PERIODIC=periodic,
        BLOCK_SIZE=block,
    )
    return out


def triton_sample_scalar(field: torch.Tensor, points: torch.Tensor, comp: int, *, periodic: bool) -> torch.Tensor:
    """Trilinearly sample one staggered MAC component at world-cell points."""
    assert HAS_TRITON
    b, nx_c, ny_c, nz_c = field.shape
    n_pts = points.size(1)
    expected = nx_c * ny_c * nz_c
    if points.size(0) != b or n_pts != expected:
        raise ValueError(f"triton_sample_scalar expected points shape ({b}, {expected}, 3), got {tuple(points.shape)}.")
    total = b * n_pts
    out = torch.empty((b, nx_c, ny_c, nz_c), device=field.device, dtype=field.dtype)
    block = 256
    grid = ((total + block - 1) // block,)
    sf_b, sf_x, sf_y, sf_z = field.stride()
    sp_b, sp_n, sp_c = points.stride()
    _sample_scalar_kernel[grid](
        field,
        points,
        out,
        total,
        n_pts,
        nx_c,
        ny_c,
        nz_c,
        sf_b,
        sf_x,
        sf_y,
        sf_z,
        sp_b,
        sp_n,
        sp_c,
        COMP=comp,
        PERIODIC=periodic,
        BLOCK_SIZE=block,
    )
    return out


def triton_advect_deposit(
    u: torch.Tensor,
    courant: torch.Tensor,
    comp: int,
    size: tuple[int, int, int],
    *,
    periodic: bool,
    inlet_flags: tuple[bool, bool, bool, bool, bool, bool],
    inlet_val: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused midpoint trace + 6-neighbor limited slope + 8-corner trilinear scatter."""
    assert HAS_TRITON
    u_c = u.contiguous()
    b = u_c.size(0)
    nx, ny, nz = size
    lx = nx if periodic else nx + int(comp == 0)
    ly = ny if periodic else ny + int(comp == 1)
    lz = nz if periodic else nz + int(comp == 2)
    total = b * lx * ly * lz
    mass = torch.zeros((b, lx, ly, lz), device=u.device, dtype=u.dtype)
    momentum = torch.zeros_like(mass)
    block = 256
    grid = ((total + block - 1) // block,)
    su_b, su_c, su_x, su_y, su_z = u_c.stride()
    _advect_deposit_kernel[grid](
        u_c,
        courant.reshape(-1).contiguous(),
        mass,
        momentum,
        total,
        nx,
        ny,
        nz,
        su_b,
        su_c,
        su_x,
        su_y,
        su_z,
        float(inlet_val),
        COMP=comp,
        PERIODIC=periodic,
        INLET_X0=inlet_flags[0],
        INLET_X1=inlet_flags[1],
        INLET_Y0=inlet_flags[2],
        INLET_Y1=inlet_flags[3],
        INLET_Z0=inlet_flags[4],
        INLET_Z1=inlet_flags[5],
        BLOCK_SIZE=block,
    )
    return mass, momentum


def triton_deposit(
    field: torch.Tensor,
    delta: torch.Tensor,
    *,
    periodic: bool,
    inlet_flags: tuple[bool, bool, bool, bool, bool, bool],
    inlet_val: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 6-neighbor limited slope + 8-corner trilinear affine scatter into (mass, momentum)."""
    assert HAS_TRITON
    b, nx, ny, nz = field.shape
    total = b * nx * ny * nz
    mass = torch.zeros((b, nx, ny, nz), device=field.device, dtype=field.dtype)
    momentum = torch.zeros_like(mass)
    block = 256
    grid = ((total + block - 1) // block,)
    sf_b, sf_x, sf_y, sf_z = field.stride()
    sd_b, sd_n, sd_c = delta.stride()
    _deposit_kernel[grid](
        field,
        delta,
        mass,
        momentum,
        total,
        nx,
        ny,
        nz,
        sf_b,
        sf_x,
        sf_y,
        sf_z,
        sd_b,
        sd_n,
        sd_c,
        float(inlet_val),
        PERIODIC=periodic,
        INLET_X0=inlet_flags[0],
        INLET_X1=inlet_flags[1],
        INLET_Y0=inlet_flags[2],
        INLET_Y1=inlet_flags[3],
        INLET_Z0=inlet_flags[4],
        INLET_Z1=inlet_flags[5],
        BLOCK_SIZE=block,
    )
    return mass, momentum


def triton_diffuse(
    field: torch.Tensor,
    diffusion: torch.Tensor | float,
    *,
    periodic: bool,
    inlet_flags: tuple[bool, bool, bool, bool, bool, bool],
    inlet_val: float,
) -> torch.Tensor:
    """Fused 6-neighbor explicit Laplacian diffusion."""
    assert HAS_TRITON
    b, nx, ny, nz = field.shape
    total = b * nx * ny * nz
    out = torch.empty((b, nx, ny, nz), device=field.device, dtype=field.dtype)
    block = 256
    grid = ((total + block - 1) // block,)
    sf_b, sf_x, sf_y, sf_z = field.stride()
    diff_is_tensor = isinstance(diffusion, torch.Tensor)
    diff_ptr: Any = diffusion.reshape(-1).contiguous() if diff_is_tensor else field
    diff_scalar = 0.0 if diff_is_tensor else float(diffusion)
    _diffuse_kernel[grid](
        field,
        out,
        diff_ptr,
        diff_scalar,
        total,
        nx,
        ny,
        nz,
        sf_b,
        sf_x,
        sf_y,
        sf_z,
        float(inlet_val),
        DIFF_IS_TENSOR=diff_is_tensor,
        PERIODIC=periodic,
        INLET_X0=inlet_flags[0],
        INLET_X1=inlet_flags[1],
        INLET_Y0=inlet_flags[2],
        INLET_Y1=inlet_flags[3],
        INLET_Z0=inlet_flags[4],
        INLET_Z1=inlet_flags[5],
        BLOCK_SIZE=block,
    )
    return out


def triton_open_transport(
    u: torch.Tensor,
    size: tuple[int, int, int],
    faces: tuple[str, str, str, str, str, str],
    inlet: tuple[float, float, float],
    wind: tuple[float, float, float],
    nu_over_dx: float,
    *,
    muscl: bool,
) -> torch.Tensor:
    """Fused 3-axis conservative donor/MUSCL flux divergence on an OpenBox MAC grid."""
    assert HAS_TRITON
    u_contig = u.contiguous()
    delta = torch.zeros_like(u_contig)
    b = u_contig.size(0)
    nx, ny, nz = size
    su_b, su_c, su_x, su_y, su_z = u_contig.stride()
    inlet_flags = tuple(face == "inlet" for face in faces)
    open_flags = tuple(face == "open" for face in faces)
    block = 256
    for comp in range(3):
        total = b * (nx + int(comp == 0)) * (ny + int(comp == 1)) * (nz + int(comp == 2))
        grid = ((total + block - 1) // block,)
        _open_transport_kernel[grid](
            u_contig,
            delta,
            total,
            nx,
            ny,
            nz,
            su_b,
            su_c,
            su_x,
            su_y,
            su_z,
            float(inlet[comp]),
            float(wind[comp]),
            float(nu_over_dx),
            COMP=comp,
            MUSCL=muscl,
            INLET_X0=inlet_flags[0],
            INLET_X1=inlet_flags[1],
            INLET_Y0=inlet_flags[2],
            INLET_Y1=inlet_flags[3],
            INLET_Z0=inlet_flags[4],
            INLET_Z1=inlet_flags[5],
            OPEN_X0=open_flags[0],
            OPEN_X1=open_flags[1],
            OPEN_Y0=open_flags[2],
            OPEN_Y1=open_flags[3],
            OPEN_Z0=open_flags[4],
            OPEN_Z1=open_flags[5],
            BLOCK_SIZE=block,
        )
    return delta
