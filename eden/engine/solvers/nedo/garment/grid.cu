// SPDX-License-Identifier: Apache-2.0
// Adapted from zhojyu/nedo 7fdfb8c. See garment/LICENSE.
// NVRTC provides CUDA's vector types and device intrinsics without host headers.
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int64_t = long long;

extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(unsigned long long, unsigned int);
extern "C" __global__ void set_condition(unsigned long long handle, const int* flag) {
    cudaGraphSetConditional(handle, *flag);
}

namespace grid {
    static __device__ __forceinline__ uint16_t rd_h(float v) {
        uint16_t r;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
        return r;
    }
    static __device__ __forceinline__ uint16_t ru_h(float v) {
        uint16_t r;
        asm("cvt.rp.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
        return r;
    }
    static __device__ __forceinline__ float h_to_f(uint16_t h) {
        float r;
        asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
        return r;
    }
    static __device__ __forceinline__ float sqrt_approx(float x) {
        float r;
        asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    }
    static __device__ __forceinline__ float div_full(float a, float b) {
        float r;
        asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
        return r;
    }

    static __device__ __forceinline__ bool in_adj8(int v, const int4* __restrict__ adj8, int row) {
        int4 a0 = __ldg(adj8 + row * 2);
        if (v == a0.x || v == a0.y || v == a0.z || v == a0.w) return true;
        int4 a1 = __ldg(adj8 + row * 2 + 1);
        return v == a1.x || v == a1.y || v == a1.z || v == a1.w;
    }

    static __device__ __forceinline__ bool is_filtered(
        int src, int other, uint64_t b0, uint64_t b1,
        const int* __restrict__ flt_off, const int* __restrict__ flt_col
    ) {
        uint32_t u = (uint32_t)other;
        if ((b0 & (1ULL << (u & 63u))) == 0ULL) return false;
        uint32_t h = (u * 2654435761u) >> 26u;
        if ((b1 & (1ULL << (h & 63u))) == 0ULL) return false;
        int lo = __ldg(flt_off + src);
        int hi = __ldg(flt_off + src + 1);
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            int val = __ldg(flt_col + mid);
            if (val < other) lo = mid + 1;
            else if (val > other) hi = mid;
            else return true;
        }
        return false;
    }

    static __device__ __forceinline__ int map_strip_idx(int strip_start, int strip_prefix, int idx) {
        int g = 0;
        #pragma unroll
        for (int shift = 4; shift >= 0; --shift) {
            int probe = g + (1 << shift);
            int bound = __shfl_sync(0xFFFFFFFFu, strip_prefix, probe - 1);
            if (bound <= idx) g = probe;
        }
        int prev = __shfl_sync(0xFFFFFFFFu, strip_prefix, max(g - 1, 0));
        if (g == 0) prev = 0;
        int st = __shfl_sync(0xFFFFFFFFu, strip_start, g);
        return st + (idx - prev);
    }

    static __device__ __forceinline__ uint32_t dist_bucket(float d2, float radius) {
        // Conservative lower bounds for the 16 distance buckets.
        const float d = sqrtf(fmaxf(d2, 0.0f));
        const float r = radius * 1.002f;
        static const float fracs[16] = {
            0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
            0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
        };
        int b = 0;
        if (d >= fracs[b + 8] * r + 2.0e-5f) b += 8;
        if (d >= fracs[b + 4] * r + 2.0e-5f) b += 4;
        if (d >= fracs[b + 2] * r + 2.0e-5f) b += 2;
        if (d >= fracs[b + 1] * r + 2.0e-5f) b += 1;
        return (uint32_t)b;
    }

    static __device__ __forceinline__ float dot_rn(float ax, float ay, float az, float bx, float by, float bz) {
        return fmaf(ax, bx, fmaf(ay, by, __fmul_rn(az, bz)));
    }

    static __device__ __forceinline__ float point_seg_sq_exact(float3 p, float3 a, float3 b) {
        float dx = __fsub_rn(b.x, a.x), dy = __fsub_rn(b.y, a.y), dz = __fsub_rn(b.z, a.z);
        float denom = dot_rn(dx, dy, dz, dx, dy, dz);
        float t = (denom > 0.0f) ? fminf(1.0f, fmaxf(0.0f,
            div_full(dot_rn(__fsub_rn(p.x, a.x), __fsub_rn(p.y, a.y), __fsub_rn(p.z, a.z), dx, dy, dz), denom))) : 0.0f;
        float x = __fsub_rn(p.x, fmaf(t, dx, a.x));
        float y = __fsub_rn(p.y, fmaf(t, dy, a.y));
        float z = __fsub_rn(p.z, fmaf(t, dz, a.z));
        return dot_rn(x, y, z, x, y, z);
    }

    static __device__ __noinline__ float tri_dist_exact_lt(float3 p, float3 a, float3 b, float3 c, float radius) {
        float ux = __fsub_rn(b.x, a.x), uy = __fsub_rn(b.y, a.y), uz = __fsub_rn(b.z, a.z);
        float vx = __fsub_rn(c.x, a.x), vy = __fsub_rn(c.y, a.y), vz = __fsub_rn(c.z, a.z);
        float nx = __fsub_rn(__fmul_rn(uy, vz), __fmul_rn(uz, vy));
        float ny = __fsub_rn(__fmul_rn(uz, vx), __fmul_rn(ux, vz));
        float nz = __fsub_rn(__fmul_rn(ux, vy), __fmul_rn(uy, vx));
        float area = dot_rn(nx, ny, nz, nx, ny, nz);
        float rx = __fsub_rn(p.x, a.x), ry = __fsub_rn(p.y, a.y), rz = __fsub_rn(p.z, a.z);
        float v = div_full(dot_rn(
            __fsub_rn(__fmul_rn(ry, vz), __fmul_rn(rz, vy)),
            __fsub_rn(__fmul_rn(rz, vx), __fmul_rn(rx, vz)),
            __fsub_rn(__fmul_rn(rx, vy), __fmul_rn(ry, vx)), nx, ny, nz), area);
        float w = div_full(dot_rn(
            __fsub_rn(__fmul_rn(uy, rz), __fmul_rn(uz, ry)),
            __fsub_rn(__fmul_rn(uz, rx), __fmul_rn(ux, rz)),
            __fsub_rn(__fmul_rn(ux, ry), __fmul_rn(uy, rx)), nx, ny, nz), area);
        bool inside = (area > 0.0f) && (v >= 0.0f) && (w >= 0.0f) && (__fsub_rn(__fsub_rn(1.0f, v), w) >= 0.0f);
        float best = 1.0e38f;
        if (inside) {
            float x = __fsub_rn(p.x, __fadd_rn(__fadd_rn(a.x, __fmul_rn(v, ux)), __fmul_rn(w, vx)));
            float y = __fsub_rn(p.y, __fadd_rn(__fadd_rn(a.y, __fmul_rn(v, uy)), __fmul_rn(w, vy)));
            float z = __fsub_rn(p.z, __fadd_rn(__fadd_rn(a.z, __fmul_rn(v, uz)), __fmul_rn(w, vz)));
            best = dot_rn(x, y, z, x, y, z);
        }
        best = fminf(best, point_seg_sq_exact(p, a, b));
        best = fminf(best, point_seg_sq_exact(p, a, c));
        best = fminf(best, point_seg_sq_exact(p, b, c));
        return (sqrt_approx(best) < radius) ? best : -1.0f;
    }

    // Returns exact squared distance >= 0 if within radius, or -1.0f if outside radius.
    static __device__ __forceinline__ float tri_within_radius_d2(
        float3 p, float3 a, float3 b, float3 c, float radius, float r2
    ) {
        float3 ab = make_float3(b.x - a.x, b.y - a.y, b.z - a.z);
        float3 ac = make_float3(c.x - a.x, c.y - a.y, c.z - a.z);
        float3 ap = make_float3(p.x - a.x, p.y - a.y, p.z - a.z);
        float nx = ab.y * ac.z - ab.z * ac.y;
        float ny = ab.z * ac.x - ab.x * ac.z;
        float nz = ab.x * ac.y - ab.y * ac.x;
        float nn = fmaf(nx, nx, fmaf(ny, ny, nz * nz));
        float d_plane = fmaf(ap.x, nx, fmaf(ap.y, ny, ap.z * nz));
        if (nn > 0.0f && d_plane * d_plane >= r2 * nn * 1.0005f) return -1.0f;

        float3 bp = make_float3(p.x - b.x, p.y - b.y, p.z - b.z);
        float3 cp = make_float3(p.x - c.x, p.y - c.y, p.z - c.z);
        float d1 = fmaf(ab.x, ap.x, fmaf(ab.y, ap.y, ab.z * ap.z));
        float d2 = fmaf(ac.x, ap.x, fmaf(ac.y, ap.y, ac.z * ap.z));
        float d3 = fmaf(ab.x, bp.x, fmaf(ab.y, bp.y, ab.z * bp.z));
        float d4 = fmaf(ac.x, bp.x, fmaf(ac.y, bp.y, ac.z * bp.z));
        float d5 = fmaf(ab.x, cp.x, fmaf(ab.y, cp.y, ab.z * cp.z));
        float d6 = fmaf(ac.x, cp.x, fmaf(ac.y, cp.y, ac.z * cp.z));
        float vc = d1 * d4 - d3 * d2;
        float vb = d5 * d2 - d1 * d6;
        float va = d3 * d6 - d5 * d4;
        float e43 = d4 - d3, e56 = d5 - d6;

        bool rA  = (d1 <= 0.0f) & (d2 <= 0.0f);
        bool rB  = (d3 >= 0.0f) & (d4 <= d3);
        bool rAB = (vc <= 0.0f) & (d1 >= 0.0f) & (d3 <= 0.0f);
        bool rC  = (d6 >= 0.0f) & (d5 <= d6);
        bool rAC = (vb <= 0.0f) & (d2 >= 0.0f) & (d6 <= 0.0f);
        bool rBC = (va <= 0.0f) & (e43 >= 0.0f) & (e56 >= 0.0f);

        float3 orig = bp;
        float3 dir  = make_float3(c.x - b.x, c.y - b.y, c.z - b.z);
        float num   = e43;
        float den   = e43 + e56;
        if (rAC) { orig = ap; dir = ac; num = d2; den = d2 - d6; }
        if (rC)  { orig = cp; num = 0.0f; den = 1.0f; }
        if (rAB) { orig = ap; dir = ab; num = d1; den = d1 - d3; }
        if (rB)  { orig = bp; num = 0.0f; den = 1.0f; }
        if (rA)  { orig = ap; num = 0.0f; den = 1.0f; }

        float d2_out;
        if (rA | rB | rC | rAB | rAC | rBC) {
            float t = (den != 0.0f) ? (num / den) : 0.0f;
            float dx = fmaf(-t, dir.x, orig.x);
            float dy = fmaf(-t, dir.y, orig.y);
            float dz = fmaf(-t, dir.z, orig.z);
            d2_out = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        } else if (nn > 0.0f) {
            d2_out = (d_plane * d_plane) / nn;
        } else {
            return tri_dist_exact_lt(p, a, b, c, radius);
        }
        if (d2_out < r2 * 0.9995f) return d2_out;
        if (d2_out > r2 * 1.0005f) return -1.0f;
        return tri_dist_exact_lt(p, a, b, c, radius);
    }

    static __device__ __forceinline__ float diff_product(float a, float b, float c, float d) {
        float cd = __fmul_rn(c, d);
        return __fadd_rn(fmaf(a, b, -cd), fmaf(-c, d, cd));
    }

    static __device__ __noinline__ bool seg_dist_exact_lt(
        float3 p0, float3 p1, float3 c0, float3 c1,
        int src, int dst, float max_ext, float radius, float eps
    ) {
        float cell = __fadd_rn(__fmul_rn(__fadd_rn(radius, max_ext), 1.001f), 1.0e-6f);
        auto key_of = [cell](float3 a, float3 b) {
            int kx = ((int)floorf(div_full(__fmul_rn(__fadd_rn(fminf(a.x, b.x), fmaxf(a.x, b.x)), 0.5f), cell))) & 63;
            int ky = ((int)floorf(div_full(__fmul_rn(__fadd_rn(fminf(a.y, b.y), fmaxf(a.y, b.y)), 0.5f), cell))) & 63;
            int kz = ((int)floorf(div_full(__fmul_rn(__fadd_rn(fminf(a.z, b.z), fmaxf(a.z, b.z)), 0.5f), cell))) & 63;
            return kx + 64 * ky + 4096 * kz;
        };
        int ka = key_of(p0, p1), kb = key_of(c0, c1);
        bool flip = (ka > kb) || (ka == kb && src > dst);
        float3 p = flip ? c0 : p0, q = flip ? c1 : p1;
        float3 c = flip ? p0 : c0, d = flip ? p1 : c1;
        float3 u = make_float3(__fsub_rn(q.x, p.x), __fsub_rn(q.y, p.y), __fsub_rn(q.z, p.z));
        float3 v = make_float3(__fsub_rn(d.x, c.x), __fsub_rn(d.y, c.y), __fsub_rn(d.z, c.z));
        float3 r = make_float3(__fsub_rn(p.x, c.x), __fsub_rn(p.y, c.y), __fsub_rn(p.z, c.z));
        float a = dot_rn(u.x, u.y, u.z, u.x, u.y, u.z);
        float e = dot_rn(v.x, v.y, v.z, v.x, v.y, v.z);
        float f = dot_rn(v.x, v.y, v.z, r.x, r.y, r.z);
        float c_dot = dot_rn(u.x, u.y, u.z, r.x, r.y, r.z);
        float b = dot_rn(u.x, u.y, u.z, v.x, v.y, v.z);
        float denom = diff_product(a, e, b, b);
        float s = (denom > 0.0f) ? fminf(1.0f, fmaxf(0.0f, div_full(diff_product(b, f, c_dot, e), denom))) : 0.0f;
        float t = div_full(__fadd_rn(__fmul_rn(b, s), f), e);
        if (t < 0.0f) s = fminf(1.0f, fmaxf(0.0f, div_full(-c_dot, a)));
        else if (t > 1.0f) s = fminf(1.0f, fmaxf(0.0f, div_full(__fsub_rn(b, c_dot), a)));
        t = fminf(1.0f, fmaxf(0.0f, t));
        if (e <= eps) s = fminf(1.0f, fmaxf(0.0f, div_full(-c_dot, a)));
        if (a <= eps) { s = 0.0f; t = fminf(1.0f, fmaxf(0.0f, div_full(f, e))); }
        if (e <= eps) t = 0.0f;
        float dx = fmaf(t, v.x, fmaf(-s, u.x, -r.x));
        float dy = fmaf(t, v.y, fmaf(-s, u.y, -r.y));
        float dz = fmaf(t, v.z, fmaf(-s, u.z, -r.z));
        return sqrt_approx(dot_rn(dx, dy, dz, dx, dy, dz)) < radius;
    }

    static __device__ __forceinline__ float seg_dist_sq_fast(
        float3 p, float3 u, float a, float inv_a, float3 c, float3 d, float eps
    ) {
        float3 v = make_float3(d.x - c.x, d.y - c.y, d.z - c.z);
        float3 r = make_float3(p.x - c.x, p.y - c.y, p.z - c.z);
        float e = fmaf(v.x, v.x, fmaf(v.y, v.y, v.z * v.z));
        float f = fmaf(v.x, r.x, fmaf(v.y, r.y, v.z * r.z));
        float c_dot = fmaf(u.x, r.x, fmaf(u.y, r.y, u.z * r.z));
        float b = fmaf(u.x, v.x, fmaf(u.y, v.y, u.z * v.z));
        float denom = diff_product(a, e, b, b);
        float s = (denom > 0.0f) ? __saturatef(diff_product(b, f, c_dot, e) / denom) : 0.0f;
        float t;
        if (e > eps) {
            float t_num = fmaf(b, s, f);
            if (t_num <= 0.0f) {
                t = 0.0f;
                s = (a > eps) ? __saturatef(-c_dot * inv_a) : 0.0f;
            } else if (t_num >= e) {
                t = 1.0f;
                s = (a > eps) ? __saturatef((b - c_dot) * inv_a) : 0.0f;
            } else {
                t = t_num / e;
            }
        } else {
            t = 0.0f;
            s = (a > eps) ? __saturatef(-c_dot * inv_a) : 0.0f;
        }
        if (a <= eps) {
            s = 0.0f;
            t = (e > eps) ? __saturatef(f / e) : 0.0f;
        }
        float dx = fmaf(t, v.x, fmaf(-s, u.x, -r.x));
        float dy = fmaf(t, v.y, fmaf(-s, u.y, -r.y));
        float dz = fmaf(t, v.z, fmaf(-s, u.z, -r.z));
        return fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    }
}  // namespace grid

extern "C" __global__ void reset_pack(
    float3* x, float4* pos4, int* counts_both, int* scalars, int V, int nb2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < V) {
        const float* xd = (const float*)x;
        pos4[i] = make_float4(__ldg(xd + i * 3), __ldg(xd + i * 3 + 1), __ldg(xd + i * 3 + 2), 0.0f);
    }
    if (i < nb2) counts_both[i] = 0;
    if (i < 40) scalars[i] = 0;
}

extern "C" __global__ void prep_count_t0(
    float4* pos4, int* faces, int* edges, uint32_t* f_hx_raw, uint2* f_hyz_raw, uint32_t* e_hx_raw, uint2*
    e_hyz_raw, int* counts_both, int* f_keys, int* f_ranks, int* e_keys, int* e_ranks, int* f_large_id, float3*
    f_large_ctr, int* e_large_id, float3* e_large_ctr, int* scalars, int nf, int ne, int nb, float f_thr, float
    e_thr, float f_inv_c0, float e_inv_c0, int side0, int f_split, int e_split) {
    int lane = threadIdx.x & 31;
    int tg = blockIdx.x;
    int f_blocks = (nf + 255) >> 8;
    bool is_f = (tg < f_blocks);
    int i = (is_f ? tg : (tg - f_blocks)) * 256 + threadIdx.x;
    int N = is_f ? nf : ne;
    float ext = 0.0f;
    if (i < N) {
        const float4* p4 = pos4;
        float lx, hx, ly, hy, lz, hz;
        if (is_f) {
            const int* pr = faces + i * 3;
            float4 a = __ldg(p4 + __ldg(pr)), b = __ldg(p4 + __ldg(pr + 1)), c = __ldg(p4 + __ldg(pr + 2));
            lx = fminf(a.x, fminf(b.x, c.x)); hx = fmaxf(a.x, fmaxf(b.x, c.x));
            ly = fminf(a.y, fminf(b.y, c.y)); hy = fmaxf(a.y, fmaxf(b.y, c.y));
            lz = fminf(a.z, fminf(b.z, c.z)); hz = fmaxf(a.z, fmaxf(b.z, c.z));
            f_hx_raw[i] = (uint32_t)grid::rd_h(lx) | ((uint32_t)grid::ru_h(hx) << 16);
            f_hyz_raw[i] = make_uint2(
                (uint32_t)grid::rd_h(ly) | ((uint32_t)grid::ru_h(hy) << 16),
                (uint32_t)grid::rd_h(lz) | ((uint32_t)grid::ru_h(hz) << 16));
        } else {
            int2 e = __ldg(((const int2*)edges) + i);
            float4 a = __ldg(p4 + e.x), b = __ldg(p4 + e.y);
            lx = fminf(a.x, b.x); hx = fmaxf(a.x, b.x);
            ly = fminf(a.y, b.y); hy = fmaxf(a.y, b.y);
            lz = fminf(a.z, b.z); hz = fmaxf(a.z, b.z);
            e_hx_raw[i] = (uint32_t)grid::rd_h(lx) | ((uint32_t)grid::ru_h(hx) << 16);
            e_hyz_raw[i] = make_uint2(
                (uint32_t)grid::rd_h(ly) | ((uint32_t)grid::ru_h(hy) << 16),
                (uint32_t)grid::rd_h(lz) | ((uint32_t)grid::ru_h(hz) << 16));
        }
        ext = fmaxf(hx - lx, fmaxf(hy - ly, hz - lz));
        float cx = 0.5f * (lx + hx), cy = 0.5f * (ly + hy), cz = 0.5f * (lz + hz);
        float thr = is_f ? f_thr : e_thr;
        if (ext <= thr) {
            float inv_cell = is_f ? f_inv_c0 : e_inv_c0;
            int dst_split = is_f ? f_split : e_split;
            int is_body = (dst_split >= 0 && i >= dst_split) ? 1 : 0;
            int mask = side0 - 1;
            int kx = ((int)floorf(cx * inv_cell)) & mask;
            int ky = ((int)floorf(cy * inv_cell)) & mask;
            int kz = ((int)floorf(cz * inv_cell)) & mask;
            int key = is_body * (side0 * side0 * side0) + kx + side0 * (ky + side0 * kz);
            if (is_f) { f_keys[i] = key; f_ranks[i] = atomicAdd(counts_both + key, 1); }
            else { e_keys[i] = key; e_ranks[i] = atomicAdd(counts_both + nb + key, 1); }
        } else {
            int slot = atomicAdd(scalars + (is_f ? 6 : 7), 1);
            if (is_f) {
                f_large_id[slot] = i;
                f_large_ctr[slot] = make_float3(cx, cy, cz);
            } else {
                e_large_id[slot] = i;
                e_large_ctr[slot] = make_float3(cx, cy, cz);
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) ext = fmaxf(ext, __shfl_down_sync(0xFFFFFFFFu, ext, offset));
    if (lane == 0) atomicMax(scalars + (is_f ? 0 : 1), __float_as_int(ext));
}

extern "C" __global__ void count_t1(
    int* scalars, int* counts_both, int* f_keys, int* f_ranks, int* e_keys, int* e_ranks, int* f_large_id, float3*
    f_large_ctr, int* e_large_id, float3* e_large_ctr, int nb, float radius, int side0, int f_split, int e_split) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int n_lf = scalars[6], n_le = scalars[7];
    int stride = gridDim.x * blockDim.x;
    int s0_vol = side0 * side0 * side0;
    const int s1 = 16;
    const int s1_vol = 4096;
    const int mask = 15;
    if (n_lf > 0) {
        float bound = __int_as_float(scalars[0]);
        float inv_cell = 1.0f / ((radius + 0.5f * bound) * 0.675f * 1.001f + 1.0e-6f);
        int base_off = (f_split >= 0 ? 2 : 1) * s0_vol;
        for (int k = gid; k < n_lf; k += stride) {
            int i = f_large_id[k];
            const float* ctr = (const float*)f_large_ctr + k * 3;
            int is_body = (f_split >= 0 && i >= f_split) ? 1 : 0;
            int kx = ((int)floorf(ctr[0] * inv_cell)) & mask;
            int ky = ((int)floorf(ctr[1] * inv_cell)) & mask;
            int kz = ((int)floorf(ctr[2] * inv_cell)) & mask;
            int key = base_off + is_body * s1_vol + kx + s1 * (ky + s1 * kz);
            f_keys[i] = key;
            f_ranks[i] = atomicAdd(counts_both + key, 1);
        }
    }
    if (n_le > 0) {
        float bound = __int_as_float(scalars[1]);
        float inv_cell = 1.0f / ((radius + bound) * 0.675f * 1.001f + 1.0e-6f);
        int base_off = (e_split >= 0 ? 2 : 1) * s0_vol;
        for (int k = gid; k < n_le; k += stride) {
            int i = e_large_id[k];
            const float* ctr = (const float*)e_large_ctr + k * 3;
            int is_body = (e_split >= 0 && i >= e_split) ? 1 : 0;
            int kx = ((int)floorf(ctr[0] * inv_cell)) & mask;
            int ky = ((int)floorf(ctr[1] * inv_cell)) & mask;
            int kz = ((int)floorf(ctr[2] * inv_cell)) & mask;
            int key = base_off + is_body * s1_vol + kx + s1 * (ky + s1 * kz);
            e_keys[i] = key;
            e_ranks[i] = atomicAdd(counts_both + nb + key, 1);
        }
    }
}

extern "C" __global__ void scatter_both(
    int* faces, int* edges, int* offsets_both, int* f_keys, int* f_ranks, uint32_t* f_hx_raw, uint2* f_hyz_raw,
    int4* f_meta, uint32_t* f_hx, uint2* f_hyz, int* e_keys, int* e_ranks, uint32_t* e_hx_raw, uint2* e_hyz_raw,
    int4* e_meta, uint32_t* e_hx, uint2* e_hyz, int nf, int ne, int nb) {
    int tg = blockIdx.x;
    int f_blocks = (nf + 255) >> 8;
    bool is_f = (tg < f_blocks);
    int i = (is_f ? tg : (tg - f_blocks)) * 256 + threadIdx.x;
    int N = is_f ? nf : ne;
    if (i >= N) return;
    if (is_f) {
        int dst = offsets_both[f_keys[i]] + f_ranks[i];
        const int* pr = faces + i * 3;
        f_meta[dst] = make_int4(__ldg(pr), __ldg(pr + 1), __ldg(pr + 2), i);
        f_hx[dst] = f_hx_raw[i];
        f_hyz[dst] = f_hyz_raw[i];
    } else {
        int e_base = offsets_both[nb];
        int dst = (offsets_both[nb + e_keys[i]] - e_base) + e_ranks[i];
        int2 ev = __ldg(((const int2*)edges) + i);
        e_meta[dst] = make_int4(ev.x, ev.y, i, 0);
        e_hx[dst] = e_hx_raw[i];
        e_hyz[dst] = e_hyz_raw[i];
    }
}

constexpr int GRID_BITS = GRID_SIDE == 64 ? 6 : 5;
constexpr int GRID_VOLUME = GRID_SIDE * GRID_SIDE * GRID_SIDE;

extern "C" __global__ void broad_vt(
    int nrows, float4* pos4, int* scalars, int* offsets, int4* f_meta, uint32_t* p_hx, uint2* p_hyz, int* adj8,
    uint64_t* bloom0, uint64_t* bloom1, int* flt_off, int* flt_col, int* cand_src, int* cand_dst, int cand_cap,
    float radius, float threshold, int use_adj8, int has_res, int src_split, int dst_split) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    __shared__ int s_dst[4 * 64];
    const int wbase = warp_in_blk * 64;
    const int src = gid >> 5;
    if (src >= nrows) return;

    const float4 pv4 = __ldg(pos4 + src);
    const float px = pv4.x, py = pv4.y, pz = pv4.z;
    const float r_aabb = radius + 1.0e-6f;
    const float r_aabb_sq = r_aabb * r_aabb;

    const uint64_t b0 = has_res ? __ldg(bloom0 + src) : 0ULL;
    const uint64_t b1 = (b0 != 0ULL) ? __ldg(bloom1 + src) : 0ULL;
    const int4* adj_p = (const int4*)adj8;
    const int* off = offsets;
    const int4* meta = f_meta;
    const uint32_t* hx_p = p_hx;
    const uint2* hyz_p = p_hyz;

    const int groups = (dst_split >= 0) ? 4 : 2;
    const float max_ext = __int_as_float(scalars[0]);
    int buf_n = 0;

    for (int group = 0; group < groups; ++group) {
        int tier = (dst_split >= 0) ? (group >> 1) : group;
        int part = (dst_split >= 0) ? (group & 1) : 0;
        int s = tier ? 16 : GRID_SIDE;
        int vol = tier ? 4096 : GRID_VOLUME;
        int g_off = tier ? ((dst_split >= 0 ? 2 : 1) * GRID_VOLUME + part * 4096) : (part * GRID_VOLUME);
        if (__ldg(off + g_off + vol) <= __ldg(off + g_off)) continue;
        if (dst_split >= 0 && part == 1 && src >= src_split) continue;

        int mask = s - 1;
        float bound = tier ? max_ext : threshold;
        float cell = (radius + 0.5f * bound) * 0.675f * 1.001f + 1.0e-6f;
        float inv_cell = 1.0f / cell;
        float margin = (radius + 0.5f * bound) * 1.0001f + 1.0e-7f;

        int x0 = (int)floorf((px - margin) * inv_cell), x1 = (int)floorf((px + margin) * inv_cell);
        int y0 = (int)floorf((py - margin) * inv_cell), y1 = (int)floorf((py + margin) * inv_cell);
        int z0 = (int)floorf((pz - margin) * inv_cell), z1 = (int)floorf((pz + margin) * inv_cell);

        int sx = min(x1 - x0 + 1, s), sy = min(y1 - y0 + 1, s), sz = min(z1 - z0 + 1, s);
        int fx0 = x0 & mask, x_end0 = min(fx0 + sx, s), x_wrap = max(fx0 + sx - s, 0);

        int s_start = 0, s_len = 0, half_lane = lane >> 1, seg = lane & 1;
        if (half_lane < sy * sz) {
            int dy = half_lane % sy, dz = half_lane / sy;
            int yz_base = g_off + ((((z0 + dz) & mask) << (tier ? 4 : GRID_BITS)) + ((y0 + dy) & mask)) * s;
            if (seg == 0) { s_start = __ldg(off + yz_base + fx0); s_len = __ldg(off + yz_base + x_end0) - s_start; }
            else if (x_wrap > 0) { s_start = __ldg(off + yz_base); s_len = __ldg(off + yz_base + x_wrap) - s_start; }
        }
        int prefix = s_len;
        #pragma unroll
        for (int shift = 1; shift < 32; shift <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, prefix, shift);
            if (lane >= shift) prefix += n;
        }
        int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);

        for (int base = 0; base < total; base += 32) {
            int idx = base + lane;
            bool ok = (idx < total);
            int j = grid::map_strip_idx(s_start, prefix, ok ? idx : 0);
            if (ok) {
                uint32_t hx = __ldg(hx_p + j);
                float lx = grid::h_to_f((uint16_t)(hx & 0xFFFFu)), ux = grid::h_to_f((uint16_t)(hx >> 16));
                if (px + r_aabb < lx || px - r_aabb > ux) ok = false;
                else {
                    uint2 hyz = __ldg(hyz_p + j);
                    float ly = grid::h_to_f((uint16_t)(hyz.x & 0xFFFFu)), uy = grid::h_to_f((uint16_t)(hyz.x >> 16));
                    float lz = grid::h_to_f((uint16_t)(hyz.y & 0xFFFFu)), uz = grid::h_to_f((uint16_t)(hyz.y >> 16));
                    if (py + r_aabb < ly || py - r_aabb > uy || pz + r_aabb < lz || pz - r_aabb > uz) ok = false;
                    else {
                        float gx = fmaxf(fmaxf(lx - px, px - ux), 0.0f);
                        float gy = fmaxf(fmaxf(ly - py, py - uy), 0.0f);
                        float gz = fmaxf(fmaxf(lz - pz, pz - uz), 0.0f);
                        if (fmaf(gx, gx, fmaf(gy, gy, gz * gz)) >= r_aabb_sq) ok = false;
                    }
                }
            }
            if (ok) {
                int4 fm = __ldg(meta + j);
                int v0 = fm.x, v1 = fm.y, v2 = fm.z;
                if (src == v0 || src == v1 || src == v2) ok = false;
                else if (use_adj8 && (
                    grid::in_adj8(v0, adj_p, src) ||
                    grid::in_adj8(v1, adj_p, src) ||
                    grid::in_adj8(v2, adj_p, src))) ok = false;
                else if (b0 != 0ULL && grid::is_filtered(src, fm.w, b0, b1, flt_off, flt_col)) ok = false;
            }
            unsigned ok_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok_mask) {
                int k = __popc(ok_mask);
                int r = __popc(ok_mask & ((1u << lane) - 1u));
                if (ok) s_dst[wbase + buf_n + r] = j;
                buf_n += k;
                if (buf_n >= 32) {
                    int slot_base = 0;
                    if (lane == 0) slot_base = atomicAdd(scalars + 2, 32);
                    slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
                    if (slot_base + lane < cand_cap) {
                        cand_src[slot_base + lane] = src;
                        cand_dst[slot_base + lane] = s_dst[wbase + lane];
                    }
                    buf_n -= 32;
                    if (lane < buf_n) s_dst[wbase + lane] = s_dst[wbase + 32 + lane];
                }
            }
        }
    }
    if (buf_n > 0) {
        int slot_base = 0;
        if (lane == 0) slot_base = atomicAdd(scalars + 2, buf_n);
        slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
        if (lane < buf_n && slot_base + lane < cand_cap) {
            cand_src[slot_base + lane] = src;
            cand_dst[slot_base + lane] = s_dst[wbase + lane];
        }
    }
}

extern "C" __global__ void broad_ee(
    int nrows, int nb, float4* pos4, int* scalars, int* offsets, int4* e_meta, uint32_t* p_hx, uint2* p_hyz, int*
    adj8, uint64_t* bloom0, uint64_t* bloom1, int* flt_off, int* flt_col, int* cand_src, int* cand_dst, int
    cand_cap, float radius, float threshold, int use_adj8, int has_res, int src_split, int dst_split) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    __shared__ int s_dst[4 * 64];
    const int wbase = warp_in_blk * 64;
    const int row = gid >> 5;
    if (row >= nrows) return;

    const int* off = offsets + nb;
    const int e_base = offsets[nb];
    const int4* meta = e_meta;
    const uint32_t* hx_p = p_hx;
    const uint2* hyz_p = p_hyz;

    const int4 qm = __ldg(meta + row);
    const int ea = qm.x, eb = qm.y, src = qm.z;
    const float4* p4 = pos4;
    const float4 pa = __ldg(p4 + ea), pb = __ldg(p4 + eb);
    const float qlx = fminf(pa.x, pb.x), qhx_f = fmaxf(pa.x, pb.x);
    const float qly = fminf(pa.y, pb.y), qhy_f = fmaxf(pa.y, pb.y);
    const float qlz = fminf(pa.z, pb.z), qhz_f = fmaxf(pa.z, pb.z);

    const float r_aabb = radius + 1.0e-6f;
    const float r_aabb_sq = r_aabb * r_aabb;

    const uint64_t b0 = has_res ? __ldg(bloom0 + src) : 0ULL;
    const uint64_t b1 = (b0 != 0ULL) ? __ldg(bloom1 + src) : 0ULL;
    const int4* adj_p = (const int4*)adj8;

    const int groups = (dst_split >= 0) ? 4 : 2;
    const float max_ext = __int_as_float(scalars[1]);
    int buf_n = 0;

    for (int group = 0; group < groups; ++group) {
        int tier = (dst_split >= 0) ? (group >> 1) : group;
        int part = (dst_split >= 0) ? (group & 1) : 0;
        int s = tier ? 16 : GRID_SIDE;
        int vol = tier ? 4096 : GRID_VOLUME;
        int g_off = tier ? ((dst_split >= 0 ? 2 : 1) * GRID_VOLUME + part * 4096) : (part * GRID_VOLUME);
        int g_end = __ldg(off + g_off + vol) - e_base;
        if (g_end <= (__ldg(off + g_off) - e_base) || row >= g_end) continue;
        if (dst_split >= 0 && part == 1 && src >= src_split) continue;

        int mask = s - 1;
        float bound = tier ? max_ext : threshold;
        float cell = (radius + bound) * 0.675f * 1.001f + 1.0e-6f;
        float inv_cell = 1.0f / cell;
        float margin = (radius + 0.5f * bound) * 1.0001f + 1.0e-7f;

        int x0 = (int)floorf((qlx - margin) * inv_cell), x1 = (int)floorf((qhx_f + margin) * inv_cell);
        int y0 = (int)floorf((qly - margin) * inv_cell), y1 = (int)floorf((qhy_f + margin) * inv_cell);
        int z0 = (int)floorf((qlz - margin) * inv_cell), z1 = (int)floorf((qhz_f + margin) * inv_cell);

        int sx = min(x1 - x0 + 1, s), sy = min(y1 - y0 + 1, s), sz = min(z1 - z0 + 1, s);
        int fx0 = x0 & mask, x_end0 = min(fx0 + sx, s), x_wrap = max(fx0 + sx - s, 0);

        int s_start = 0, s_len = 0, half_lane = lane >> 1, seg = lane & 1;
        if (half_lane < sy * sz) {
            int dy = half_lane % sy, dz = half_lane / sy;
            int yz_base = g_off + ((((z0 + dz) & mask) << (tier ? 4 : GRID_BITS)) + ((y0 + dy) & mask)) * s;
            if (seg == 0) {
                s_start = max(__ldg(off + yz_base + fx0) - e_base, row + 1);
                s_len = max((__ldg(off + yz_base + x_end0) - e_base) - s_start, 0);
            } else if (x_wrap > 0) {
                s_start = max(__ldg(off + yz_base) - e_base, row + 1);
                s_len = max((__ldg(off + yz_base + x_wrap) - e_base) - s_start, 0);
            }
        }
        int prefix = s_len;
        #pragma unroll
        for (int shift = 1; shift < 32; shift <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, prefix, shift);
            if (lane >= shift) prefix += n;
        }
        int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);

        for (int base = 0; base < total; base += 32) {
            int idx = base + lane;
            bool ok = (idx < total);
            int j = grid::map_strip_idx(s_start, prefix, ok ? idx : 0);
            if (ok) {
                uint32_t hx = __ldg(hx_p + j);
                float lx = grid::h_to_f((uint16_t)(hx & 0xFFFFu)), ux = grid::h_to_f((uint16_t)(hx >> 16));
                if (qhx_f + r_aabb < lx || qlx - r_aabb > ux) ok = false;
                else {
                    uint2 hyz = __ldg(hyz_p + j);
                    float ly = grid::h_to_f((uint16_t)(hyz.x & 0xFFFFu)), uy = grid::h_to_f((uint16_t)(hyz.x >> 16));
                    float lz = grid::h_to_f((uint16_t)(hyz.y & 0xFFFFu)), uz = grid::h_to_f((uint16_t)(hyz.y >> 16));
                    if (qhy_f + r_aabb < ly || qly - r_aabb > uy || qhz_f + r_aabb < lz || qlz - r_aabb > uz) ok = false;
                    else {
                        float gx = fmaxf(fmaxf(lx - qhx_f, qlx - ux), 0.0f);
                        float gy = fmaxf(fmaxf(ly - qhy_f, qly - uy), 0.0f);
                        float gz = fmaxf(fmaxf(lz - qhz_f, qlz - uz), 0.0f);
                        if (fmaf(gx, gx, fmaf(gy, gy, gz * gz)) >= r_aabb_sq) ok = false;
                    }
                }
            }
            if (ok) {
                int4 cm = __ldg(meta + j);
                int c0 = cm.x, c1 = cm.y;
                if (ea == c0 || ea == c1 || eb == c0 || eb == c1) ok = false;
                else if (use_adj8 && (
                    grid::in_adj8(c0, adj_p, ea) || grid::in_adj8(c1, adj_p, ea) ||
                    grid::in_adj8(c0, adj_p, eb) || grid::in_adj8(c1, adj_p, eb))) ok = false;
                else if (b0 != 0ULL && grid::is_filtered(src, cm.z, b0, b1, flt_off, flt_col)) ok = false;
            }
            unsigned ok_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok_mask) {
                int k = __popc(ok_mask);
                int r = __popc(ok_mask & ((1u << lane) - 1u));
                if (ok) s_dst[wbase + buf_n + r] = j;
                buf_n += k;
                if (buf_n >= 32) {
                    int slot_base = 0;
                    if (lane == 0) slot_base = atomicAdd(scalars + 3, 32);
                    slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
                    if (slot_base + lane < cand_cap) {
                        cand_src[slot_base + lane] = row;
                        cand_dst[slot_base + lane] = s_dst[wbase + lane];
                    }
                    buf_n -= 32;
                    if (lane < buf_n) s_dst[wbase + lane] = s_dst[wbase + 32 + lane];
                }
            }
        }
    }
    if (buf_n > 0) {
        int slot_base = 0;
        if (lane == 0) slot_base = atomicAdd(scalars + 3, buf_n);
        slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
        if (lane < buf_n && slot_base + lane < cand_cap) {
            cand_src[slot_base + lane] = row;
            cand_dst[slot_base + lane] = s_dst[wbase + lane];
        }
    }
}

extern "C" __global__ void narrow_vt(
    float4* pos4, int4* f_meta, int* cand_src, int* cand_dst, int* scalars, int cand_cap, int* out_src, int*
    out_dst, int out_cap, float radius) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int s_bcnt[16];
    if (threadIdx.x < 16) s_bcnt[threadIdx.x] = 0;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int n_cand = min(scalars[2], cand_cap);
    const int n_warps = (gridDim.x * blockDim.x) >> 5;
    const int warp_id = gid >> 5;
    const int total_chunks = (n_cand + 31) >> 5;
    const int c_per_warp = (total_chunks + n_warps - 1) / n_warps;
    const int c_start = warp_id * c_per_warp;
    const int c_end = min(c_start + c_per_warp, total_chunks);
    const float4* p4 = pos4;
    const int4* meta = f_meta;
    const float r2 = radius * radius;
    for (int chunk = c_start; chunk < c_end; ++chunk) {
        int i = (chunk << 5) + lane;
        bool ok = (i < n_cand);
        int src = ok ? __ldg(cand_src + i) : -1;
        int j   = ok ? __ldg(cand_dst + i) : 0;
        int src0 = __shfl_sync(0xFFFFFFFFu, src, 0);
        bool all_same = (__all_sync(0xFFFFFFFFu, !ok || src == src0) != 0);
        float4 pv;
        if (all_same) {
            if (lane == 0 && src0 >= 0) pv = __ldg(p4 + src0);
            pv.x = __shfl_sync(0xFFFFFFFFu, pv.x, 0);
            pv.y = __shfl_sync(0xFFFFFFFFu, pv.y, 0);
            pv.z = __shfl_sync(0xFFFFFFFFu, pv.z, 0);
        } else if (ok) {
            pv = __ldg(p4 + src);
        }
        int dst = 0;
        uint32_t bkt = 0u;
        if (ok) {
            int4 fm = __ldg(meta + j);
            dst = fm.w;
            float4 pa = __ldg(p4 + fm.x), pb = __ldg(p4 + fm.y), pc = __ldg(p4 + fm.z);
            float d2 = grid::tri_within_radius_d2(
                make_float3(pv.x, pv.y, pv.z),
                make_float3(pa.x, pa.y, pa.z),
                make_float3(pb.x, pb.y, pb.z),
                make_float3(pc.x, pc.y, pc.z),
                radius, r2);
            ok = (d2 >= 0.0f);
            if (ok) bkt = grid::dist_bucket(d2, radius);
        }
        unsigned hit_mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (hit_mask) {
            int n_hits = __popc(hit_mask);
            int r = __popc(hit_mask & ((1u << lane) - 1u));
            int slot_base = 0;
            if (lane == 0) slot_base = atomicAdd(scalars + 4, n_hits);
            slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
            if (ok && slot_base + r < out_cap) {
                out_src[slot_base + r] = src;
                out_dst[slot_base + r] = (int)(((uint32_t)dst & 0x0FFFFFFFu) | (bkt << 28u));
                atomicAdd(&s_bcnt[bkt], 1);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 && s_bcnt[threadIdx.x] > 0) {
        atomicAdd(scalars + 8 + threadIdx.x, s_bcnt[threadIdx.x]);
    }
}

extern "C" __global__ void narrow_ee(
    float4* pos4, int4* e_meta, int* cand_src, int* cand_dst, int* scalars, int cand_cap, int* out_src, int*
    out_dst, int out_cap, float radius, float eps) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int s_bcnt[16];
    if (threadIdx.x < 16) s_bcnt[threadIdx.x] = 0;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int n_cand = min(scalars[3], cand_cap);
    const int n_warps = (gridDim.x * blockDim.x) >> 5;
    const int warp_id = gid >> 5;
    const int total_chunks = (n_cand + 31) >> 5;
    const int c_per_warp = (total_chunks + n_warps - 1) / n_warps;
    const int c_start = warp_id * c_per_warp;
    const int c_end = min(c_start + c_per_warp, total_chunks);
    const float4* p4 = pos4;
    const int4* meta = e_meta;
    const float r2 = radius * radius;
    const float max_ext = __int_as_float(scalars[1]);
    for (int chunk = c_start; chunk < c_end; ++chunk) {
        int i = (chunk << 5) + lane;
        bool ok = (i < n_cand);
        int row = ok ? __ldg(cand_src + i) : -1;
        int j   = ok ? __ldg(cand_dst + i) : 0;
        int row0 = __shfl_sync(0xFFFFFFFFu, row, 0);
        bool all_same = (__all_sync(0xFFFFFFFFu, !ok || row == row0) != 0);
        float3 p0, p1, u;
        float a = 0.0f, inv_a = 0.0f;
        int src = 0;
        if (all_same) {
            if (lane == 0 && row0 >= 0) {
                int4 qm = __ldg(meta + row0);
                src = qm.z;
                float4 pa0 = __ldg(p4 + qm.x), pa1 = __ldg(p4 + qm.y);
                p0 = make_float3(pa0.x, pa0.y, pa0.z); p1 = make_float3(pa1.x, pa1.y, pa1.z);
                u = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
                a = fmaf(u.x, u.x, fmaf(u.y, u.y, u.z * u.z));
                inv_a = (a > eps) ? (1.0f / a) : 0.0f;
            }
            src  = __shfl_sync(0xFFFFFFFFu, src, 0);
            p0.x = __shfl_sync(0xFFFFFFFFu, p0.x, 0); p0.y = __shfl_sync(0xFFFFFFFFu, p0.y, 0); p0.z = __shfl_sync(0xFFFFFFFFu, p0.z, 0);
            p1.x = __shfl_sync(0xFFFFFFFFu, p1.x, 0); p1.y = __shfl_sync(0xFFFFFFFFu, p1.y, 0); p1.z = __shfl_sync(0xFFFFFFFFu, p1.z, 0);
            u.x  = __shfl_sync(0xFFFFFFFFu, u.x, 0);  u.y  = __shfl_sync(0xFFFFFFFFu, u.y, 0);  u.z  = __shfl_sync(0xFFFFFFFFu, u.z, 0);
            a    = __shfl_sync(0xFFFFFFFFu, a, 0);    inv_a = __shfl_sync(0xFFFFFFFFu, inv_a, 0);
        } else if (ok) {
            int4 qm = __ldg(meta + row);
            src = qm.z;
            float4 pa0 = __ldg(p4 + qm.x), pa1 = __ldg(p4 + qm.y);
            p0 = make_float3(pa0.x, pa0.y, pa0.z); p1 = make_float3(pa1.x, pa1.y, pa1.z);
            u = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
            a = fmaf(u.x, u.x, fmaf(u.y, u.y, u.z * u.z));
            inv_a = (a > eps) ? (1.0f / a) : 0.0f;
        }
        int dst = 0;
        uint32_t bkt = 0u;
        if (ok) {
            int4 cm = __ldg(meta + j);
            dst = cm.z;
            float4 pb0 = __ldg(p4 + cm.x), pb1 = __ldg(p4 + cm.y);
            float3 c0 = make_float3(pb0.x, pb0.y, pb0.z), c1 = make_float3(pb1.x, pb1.y, pb1.z);
            float d2 = grid::seg_dist_sq_fast(p0, u, a, inv_a, c0, c1, eps);
            if (d2 < r2 * 0.9995f) {
                ok = true;
            } else if (d2 > r2 * 1.0005f) {
                ok = false;
            } else {
                ok = grid::seg_dist_exact_lt(p0, p1, c0, c1, src, dst, max_ext, radius, eps);
            }
            if (ok) {
                // When edge length^2 <= eps (e.g. fine tet meshes), seg_dist_sq_fast matches grid's
                // endpoint fallback for inclusion, while DAT/Energy use true geometric distance.
                // Compute true geometric d2 for the conservative distance bucket lower bound.
                float3 v = make_float3(c1.x - c0.x, c1.y - c0.y, c1.z - c0.z);
                float e_len2 = fmaf(v.x, v.x, fmaf(v.y, v.y, v.z * v.z));
                float d2_bkt = d2;
                if (a <= eps || e_len2 <= eps) {
                    float inv_a_g = (a > 1.0e-24f) ? (1.0f / a) : 0.0f;
                    float d2_g = grid::seg_dist_sq_fast(p0, u, a, inv_a_g, c0, c1, 1.0e-24f);
                    if (d2_g < d2_bkt) d2_bkt = d2_g;
                }
                bkt = grid::dist_bucket(d2_bkt, radius);
            }
        }
        unsigned hit_mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (hit_mask) {
            int n_hits = __popc(hit_mask);
            int r = __popc(hit_mask & ((1u << lane) - 1u));
            int slot_base = 0;
            if (lane == 0) slot_base = atomicAdd(scalars + 5, n_hits);
            slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
            if (ok && slot_base + r < out_cap) {
                int lo = min(src, dst), hi = max(src, dst);
                out_src[slot_base + r] = lo;
                out_dst[slot_base + r] = (int)(((uint32_t)hi & 0x0FFFFFFFu) | (bkt << 28u));
                atomicAdd(&s_bcnt[bkt], 1);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 && s_bcnt[threadIdx.x] > 0) {
        atomicAdd(scalars + 24 + threadIdx.x, s_bcnt[threadIdx.x]);
    }
}
