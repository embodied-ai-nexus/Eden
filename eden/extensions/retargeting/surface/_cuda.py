"""Fused interpolation and contact reduction for the CUDA path."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _value(grid, x, y, z, Y: tl.constexpr, Z: tl.constexpr):
    i = x.to(tl.int32)
    j = y.to(tl.int32)
    k = z.to(tl.int32)
    dx = x - i
    dy = y - j
    dz = z - k
    base = (i * Y + j) * Z + k
    val = tl.full(x.shape, 0.0, tl.float32)
    for a in tl.static_range(2):
        for b in tl.static_range(2):
            ptr = grid + base + (a * Y + b) * Z
            yz = (1.0 - dz) * tl.load(ptr) + dz * tl.load(ptr + 1)
            val += yz * (dx if a else 1.0 - dx) * (dy if b else 1.0 - dy)
    return val


@triton.jit
def _dot3(matrix, x, y, z, stride: tl.constexpr):
    return x * tl.load(matrix) + y * tl.load(matrix + stride) + z * tl.load(matrix + 2 * stride)


@triton.jit
def _support(G, A, Z, FLOOR, D, I, LINKS: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    p = G + ((row % LINKS) * K + i) * 3
    dot = tl.load(p, i < K, 0.0) * tl.load(A + 3 * row)
    dot += tl.load(p + 1, i < K, 0.0) * tl.load(A + 3 * row + 1)
    dot += tl.load(p + 2, i < K, 0.0) * tl.load(A + 3 * row + 2)
    if Z is not None:
        dot = (dot + tl.load(Z + row)) - FLOOR
    val, idx = tl.min(tl.where(i < K, dot, float("inf")), axis=0, return_indices=True)
    tl.store(D + row, val)
    tl.store(I + row, idx)


def support(guards, direction, z=None, floor=0.0):
    """Minimize each link's signed plane distance without tiling guards over time."""
    links, k = guards.shape[:2]
    value = direction.new_empty(direction.shape[:2])
    which = torch.empty_like(value, dtype=torch.long)
    with torch.cuda.device(direction.device):
        _support[(value.numel(),)](
            guards.contiguous(),
            direction.contiguous(),
            None if z is None else z.contiguous(),
            floor,
            value,
            which,
            links,
            k,
            triton.next_power_of_2(k),
        )
    return value, which


@triton.jit
def _deepest(
    P,
    G,
    LO,
    HI,
    D,
    I,
    N,
    C,
    R,
    O,
    Q,
    CLIPS,
    ROWS_PER_CLIP: tl.constexpr,
    ROWS_PER_FRAME: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    X: tl.constexpr,
    Y: tl.constexpr,
    Z: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if ROWS_PER_CLIP:
        if CLIPS is None:
            clip = row // ROWS_PER_CLIP
        else:
            clip = tl.load(CLIPS + row // ROWS_PER_FRAME)
        G = G + clip.to(tl.int64) * (4 * X * Y * Z)
        LO = LO + clip * 3
        HI = HI + clip * 3
    i = tl.arange(0, BLOCK)
    if L:
        # Rigid link guards repeat across time. Transform them in registers,
        # without allocating two [frames,links,guards,3] world/local clouds.
        pts = P + 3 * ((row % L) * K + i)
    else:
        pts = P + 3 * (row * K + i)
    a = tl.load(pts, i < K, 0.0)
    b = tl.load(pts + 1, i < K, 0.0)
    c = tl.load(pts + 2, i < K, 0.0)
    if L:
        r = R + row * 9
        t = row // L
        u = (_dot3(r, a, b, c, 1) + tl.load(C + row * 3)) - tl.load(O + t * 3)
        v = (_dot3(r + 3, a, b, c, 1) + tl.load(C + row * 3 + 1)) - tl.load(O + t * 3 + 1)
        w = (_dot3(r + 6, a, b, c, 1) + tl.load(C + row * 3 + 2)) - tl.load(O + t * 3 + 2)
        q = Q + t * 9
        a = _dot3(q, u, v, w, 3)
        b = _dot3(q + 1, u, v, w, 3)
        c = _dot3(q + 2, u, v, w, 3)
    u = (a - tl.load(LO)) / (tl.load(HI) - tl.load(LO))
    v = (b - tl.load(LO + 1)) / (tl.load(HI + 1) - tl.load(LO + 1))
    w = (c - tl.load(LO + 2)) / (tl.load(HI + 2) - tl.load(LO + 2))
    valid = (i < K) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0) & (w >= 0.0) & (w <= 1.0)
    # For distant links every guard is outside the field. Keep the
    # all-miss tie at index zero and the same border gradient without
    # interpolating hundreds of masked samples.
    if tl.max(valid.to(tl.int32), axis=0) == 0:
        tl.store(D + row, -float("inf"))
        if N is not None:
            tl.store(I + row, 0)
            for channel in tl.static_range(3):
                tl.store(N + row * 3 + channel, tl.load(G + (channel + 1) * X * Y * Z))
        return
    x = tl.minimum(tl.maximum(tl.where(valid, u, 0.0) * (X - 1), 0.0), X - 1.0001)
    y = tl.minimum(tl.maximum(tl.where(valid, v, 0.0) * (Y - 1), 0.0), Y - 1.0001)
    z = tl.minimum(tl.maximum(tl.where(valid, w, 0.0) * (Z - 1), 0.0), Z - 1.0001)
    d = tl.where(valid, _value(G, x, y, z, Y, Z), float("inf"))
    if N is None:
        tl.store(D + row, -tl.min(d, axis=0))
    else:
        minimum, idx = tl.min(d, axis=0, return_indices=True)
        tl.store(D + row, -minimum)
        tl.store(I + row, idx)
        sx = tl.sum(tl.where(i == idx, x, 0.0), 0)
        sy = tl.sum(tl.where(i == idx, y, 0.0), 0)
        sz = tl.sum(tl.where(i == idx, z, 0.0), 0)
        for channel in tl.static_range(3):
            g = _value(G + (channel + 1) * X * Y * Z, sx, sy, sz, Y, Z)
            tl.store(N + row * 3 + channel, g)


def deepest(points, field, transform=None, *, clips=None, depth_only=False):
    if transform is None:
        shape = points.shape[:-2]
        transforms = (None,) * 4
        links = 0
    else:
        shape = transform[0].shape[:2]
        links = shape[1]
        transforms = tuple(x.contiguous() for x in transform)
    k = points.shape[-2]
    d = points.new_empty(shape)
    idx = None if depth_only else torch.empty_like(d, dtype=torch.long)
    n = None if depth_only else points.new_empty((*shape, 3))
    batched = field.grid.ndim == 5
    if (
        batched
        and clips is not None
        and (clips.shape != (shape[0],) or clips.device != points.device or clips.dtype != torch.long)
    ):
        raise ValueError("Sparse distance reduction expects one grid index per frame on the same device.")
    if batched and clips is None and shape[0] % len(field.grid):
        raise ValueError("Each grid must have an equal number of frame rows.")
    with torch.cuda.device(points.device):
        _deepest[(d.numel(),)](
            points.contiguous(),
            field.grid.contiguous(),
            field.low.contiguous(),
            field.high.contiguous(),
            d,
            idx,
            n,
            *transforms,
            clips.contiguous() if batched and clips is not None else None,
            (d.numel() // len(field.grid) if clips is None else 1) if batched else 0,
            d.numel() // shape[0],
            links,
            k,
            *field.grid.shape[-3:],
            triton.next_power_of_2(k),
        )
    return d, idx, None if depth_only else torch.nn.functional.normalize(n, dim=-1)


@triton.jit
def _capsule_gaps(A, B, PAIRS, RADII, OUT, COUNT, L: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):
    # Fused equivalent of segment_closest_points for the broad phase.
    # Only a scalar per candidate survives, including for point capsules.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < COUNT
    pair = (idx % P) * 2
    i = tl.load(PAIRS + pair, valid, 0).to(tl.int32)
    j = tl.load(PAIRS + pair + 1, valid, 0).to(tl.int32)
    a0 = ((idx // P) * L + i) * 3
    b0 = ((idx // P) * L + j) * 3
    a = 0.0
    e = 0.0
    f = 0.0
    c = 0.0
    b = 0.0
    for axis in tl.static_range(3):
        u = tl.load(A + a0 + axis, valid, 0.0)
        v = tl.load(A + b0 + axis, valid, 0.0)
        d1 = tl.load(B + a0 + axis, valid, 0.0) - u
        d2 = tl.load(B + b0 + axis, valid, 0.0) - v
        a += d1 * d1
        e += d2 * d2
        f += d2 * (u - v)
        c += d1 * (u - v)
        b += d1 * d2
    eps = 1.0e-12
    denom = a * e - b * b
    s = tl.where(denom > eps, tl.clamp((b * f - c * e) / tl.maximum(denom, eps), 0.0, 1.0), 0.0)
    t = tl.where(e > eps, (b * s + f) / tl.maximum(e, eps), 0.0)
    tc = tl.clamp(t, 0.0, 1.0)
    s = tl.where(
        (t != tc) | (e <= eps), tl.where(a > eps, tl.clamp((b * tc - c) / tl.maximum(a, eps), 0.0, 1.0), 0.0), s
    )
    norm = 0.0
    for axis in tl.static_range(3):
        u = tl.load(A + a0 + axis, valid, 0.0)
        v = tl.load(A + b0 + axis, valid, 0.0)
        x = u + s * (tl.load(B + a0 + axis, valid, 0.0) - u)
        y = v + tc * (tl.load(B + b0 + axis, valid, 0.0) - v)
        norm += (x - y) * (x - y)
    gap = tl.sqrt(norm) - tl.load(RADII + i) - tl.load(RADII + j)
    tl.store(OUT + idx, gap, valid)


def capsule_gaps(a, b, pairs, radius):
    gap = a.new_empty((len(a), len(pairs)))
    with torch.cuda.device(a.device):
        _capsule_gaps[(triton.cdiv(gap.numel(), 256),)](
            a.contiguous(),
            b.contiguous(),
            pairs.contiguous(),
            radius.contiguous(),
            gap,
            gap.numel(),
            a.shape[1],
            len(pairs),
            256,
            enable_fp_fusion=False,
        )
    return gap


_SOLVE = r"""
// Damped normal equations are positive definite. One block owns an
// augmented matrix. Pivot rows remain immutable while the trailing
// submatrix and the right hand side are updated together.
extern "C" __global__ void solve_spd(const float* A, const float* b, float* out, int* info, int n) {
    __shared__ float a[96][97];
    const int t = threadIdx.x, lane=t%32, warp=t/32;
    const int base = blockIdx.x*n;
    for (int i = warp; i<n; i+=blockDim.x/32) {
        for (int j=lane; j<n; j+=32) a[i][j] = A[(base+i)*n+j];
    }
    if(t<n) a[t][n] = b[base+t];
    if(t==0) info[blockIdx.x]=0;
    __syncthreads();
    for(int k=0;k<n;k++){
        const float pivot=a[k][k];
        if(t==0 && !(pivot>0.f)) info[blockIdx.x]=k+1;
        const float inv=1.f/pivot;
        for(int i=k+1+warp;i<n;i+=blockDim.x/32){
            const float m=a[i][k]*inv;
            for(int j=k+1+lane; j<=n; j+=32) a[i][j] -= m*a[k][j];
        }
        __syncthreads();
    }
    for(int k=n-1;k>=0;k--){
        const float v=a[k][n]/a[k][k];
        if(t==k) out[base+t]=v;
        if(t<k) a[t][n] -= a[t][k]*v;
        __syncthreads();
    }
}
"""


@lru_cache
def _spd_kernel(device):
    return torch.cuda._compile_kernel(_SOLVE, "solve_spd")


def spd(A, b):
    n = A.shape[-1]
    if (
        not 0 < n <= 96
        or A.shape != (len(A), n, n)
        or b.shape != (len(A), n)
        or not A.is_cuda
        or A.device != b.device
        or A.dtype != torch.float32
        or b.dtype != A.dtype
    ):
        raise ValueError("Expected CUDA float32 A[B,N,N], b[B,N] with 1 <= N <= 96.")
    x = A.new_empty((len(A), n))
    info = torch.empty(len(A), device=A.device, dtype=torch.int32)
    with torch.cuda.device(A.device):
        _spd_kernel(A.device)(grid=(len(A), 1, 1), block=(512, 1, 1), args=[A.contiguous(), b.contiguous(), x, info, n])
    return x, info


_CHAINS = r"""
// Binary lifting of local rigid transforms. Each thread owns one link;
// the last thread supplies an identity for paths that terminate early.
extern "C" __global__ void lift(const float *local, const float *shift, const float *R0,
        const float *p0, const long long *joint, const long long *ancestor,
        const float *world, const float *q, float *pos, float *rot,
        int L, int J, int levels, int nq) {
    __shared__ float buffer[12][256];
    int i=threadIdx.x, t=blockIdx.x;
    if(i>L) return;
    int j=i<L ? joint[i] : J;
    float x[12];
    #pragma unroll
    for(int a=0;a<3;a++){
        #pragma unroll
        for(int b=0;b<4;b++){
            float v=0;
            if(i==L) v=(a==b);
            else if(j==J) v=b==3?p0[3*i+a]:R0[9*i+3*a+b];
            else {
                if(b==3) v=p0[3*i+a];
                #pragma unroll
                for(int k=0;k<3;k++){
                    float y = b==3?shift[(t*J+j)*3+k]:local[(t*J+j)*9+3*k+b];
                    v+=R0[9*i+3*a+k]*y;
                }
            }
            x[4*a+b]=v;
        }
    }
    for(int h=0;h<levels;h++){
        int u=ancestor[h*(L+1)+i];
        __syncthreads();
        #pragma unroll
        for(int k=0;k<12;k++) buffer[k][i]=x[k];
        __syncthreads();
        #pragma unroll
        for(int a=0;a<3;a++){
            #pragma unroll
            for(int b=0;b<4;b++){
                float v=(b==3?buffer[4*a+3][u]:0.f);
                #pragma unroll
                for(int k=0;k<3;k++) v+=buffer[4*a+k][u]*buffer[4*k+b][i];
                x[4*a+b]=v;
            }
        }
    }
    if(i>=L) return;
    #pragma unroll
    for(int a=0;a<3;a++){
        #pragma unroll
        for(int b=0;b<4;b++){
            float v=x[4*a+b];
            if(nq){
                v=(b==3?q[t*nq+a]:0.f);
                #pragma unroll
                for(int k=0;k<3;k++) v+=world[9*t+3*a+k]*x[4*k+b];
            }
            if(b==3) pos[(t*L+i)*3+a]=v;
            else rot[(t*L+i)*9+3*a+b]=v;
        }
    }
}
"""


@lru_cache
def _chain_kernel(device):
    return torch.cuda._compile_kernel(_CHAINS, "lift")


def lift(rig, q, local, shift, world):
    n, count = len(q), len(rig.R0)
    p = q.new_empty((n, count, 3))
    R = q.new_empty((n, count, 3, 3))
    parents = torch.stack(rig.ancestors) if rig.ancestors else rig.joint_of
    args = [
        local.contiguous(),
        shift.contiguous(),
        rig.R0.contiguous(),
        rig.p0.contiguous(),
        rig.joint_of,
        parents,
        world.contiguous(),
        q.contiguous(),
        p,
        R,
        count,
        len(rig.links),
        len(rig.ancestors),
        rig.nq if rig.floating else 0,
    ]
    with torch.cuda.device(q.device):
        _chain_kernel(q.device)(grid=(n, 1, 1), block=(count + 1, 1, 1), args=args)
    return p, R


@triton.jit
def _normal_rows(
    JV,
    JW,
    P,
    N,
    O,
    D: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    L: tl.constexpr,
    ROWS: tl.constexpr,
    HEAD: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(P + row * 3)
    y = tl.load(P + row * 3 + 1)
    z = tl.load(P + row * 3 + 2)
    a = tl.load(N + row * 3)
    b = tl.load(N + row * 3 + 1)
    c = tl.load(N + row * 3 + 2)
    source = row
    if ROWS > L:
        link = row % ROWS
        source = (row // ROWS) * L + tl.where(link < L, link, HEAD)
    j = source * 3 * D + col
    vx = tl.load(JV + j, col < D, 0.0)
    vy = tl.load(JV + j + D, col < D, 0.0)
    vz = tl.load(JV + j + 2 * D, col < D, 0.0)
    wx = tl.load(JW + j, col < D, 0.0)
    wy = tl.load(JW + j + D, col < D, 0.0)
    wz = tl.load(JW + j + 2 * D, col < D, 0.0)
    v = a * (vx - y * wz + z * wy) + b * (vy - z * wx + x * wz) + c * (vz - x * wy + y * wx)
    tl.store(O + row * W + col, tl.where(col < D, v, 0.0), col < W)


def normal_rows(jv, jw, offset, normal, width, *, head=None):
    # Project the point Jacobian onto a normal without materializing [N,L,3,D].
    n, links, _, dim = jv.shape
    rows = offset.shape[1]
    if rows < links or (rows != links and (head is None or not 0 <= head < links)):
        raise ValueError("Extra contact rows require a valid head patch index.")
    out = jv.new_empty(n, rows, width)
    with torch.cuda.device(jv.device):
        _normal_rows[(n * rows,)](
            jv.contiguous(),
            jw.contiguous(),
            offset.contiguous(),
            normal.contiguous(),
            out,
            dim,
            width,
            triton.next_power_of_2(width),
            links,
            rows,
            head,
            num_warps=2,
        )
    return out


@triton.jit
def _point_velocity(V, W, C, P, link, pair, col, D: tl.constexpr):
    x = tl.load(P + 3 * pair) - tl.load(C + 3 * link)
    y = tl.load(P + 3 * pair + 1) - tl.load(C + 3 * link + 1)
    z = tl.load(P + 3 * pair + 2) - tl.load(C + 3 * link + 2)
    j = link * 3 * D + col
    vx = tl.load(V + j, col < D, 0.0)
    vy = tl.load(V + j + D, col < D, 0.0)
    vz = tl.load(V + j + 2 * D, col < D, 0.0)
    wx = tl.load(W + j, col < D, 0.0)
    wy = tl.load(W + j + D, col < D, 0.0)
    wz = tl.load(W + j + 2 * D, col < D, 0.0)
    return vx - (y * wz - z * wy), vy - (z * wx - x * wz), vz - (x * wy - y * wx)


@triton.jit
def _pair_rows(V, W, C, X, Y, I, J, N, O, L: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    base = (row // K) * L
    i = base + tl.load(I + row).to(tl.int32)
    j = base + tl.load(J + row).to(tl.int32)
    ax, ay, az = _point_velocity(V, W, C, X, i, row, col, D)
    bx, by, bz = _point_velocity(V, W, C, Y, j, row, col, D)
    v = tl.load(N + row * 3) * (ax - bx) + tl.load(N + row * 3 + 1) * (ay - by) + tl.load(N + row * 3 + 2) * (az - bz)
    tl.store(O + row * D + col, v, col < D)


def pair_rows(jv, jw, c, x, y, i, j, normal):
    """Gather and project both capsule Jacobians without expanding pair tensors."""
    n, links, _, dim = jv.shape
    count = i.shape[1]
    out = jv.new_empty(n, count, dim)
    with torch.cuda.device(jv.device):
        _pair_rows[(n * count,)](
            jv.contiguous(),
            jw.contiguous(),
            c.contiguous(),
            x.contiguous(),
            y.contiguous(),
            i.contiguous(),
            j.contiguous(),
            normal.contiguous(),
            out,
            links,
            count,
            dim,
            triton.next_power_of_2(dim),
            num_warps=2,
        )
    return out
