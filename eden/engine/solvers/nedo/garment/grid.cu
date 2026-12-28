// SPDX-License-Identifier: Apache-2.0
// Adapted from zhojyu/nedo 7fdfb8c.
// NVRTC provides CUDA's vector types and device intrinsics without host headers.
using uint32_t = unsigned int;
using uint64_t = unsigned long long;

extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(unsigned long long, unsigned int);
extern "C" __global__ void set_condition(unsigned long long handle, const int* flag) {
    cudaGraphSetConditional(handle, *flag);
}

namespace grid {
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

}  // namespace grid

constexpr int GRID_BITS = GRID_SIDE == 64 ? 6 : 5;
constexpr int GRID_VOLUME = GRID_SIDE * GRID_SIDE * GRID_SIDE;

// EE=0 queries vertices against faces. EE=1 queries sorted edges against later edges.
template<int EE>
__global__ void broad(
    int nrows, int nb, int nf, const float3* positions, int* scalars, int* offsets, int4* meta, float2* x_bounds, float4* yz_bounds,
    int* adj8, uint64_t* bloom0, uint64_t* bloom1, int* flt_off, int* flt_col, int* cand_src, int* cand_dst,
    int cand_cap, float radius, float threshold, int use_adj8, int has_res, int src_split, int dst_split) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    __shared__ int s_dst[4 * 64];
    const int wbase = (threadIdx.x >> 5) * 64;
    if ((gid >> 5) >= nrows) return;
    const int row = (gid >> 5) + EE * nf;
    const int* off = offsets + EE * nb;
    const int first = EE ? row + 1 : 0;
    const int4 qm = EE ? __ldg(meta + row) : make_int4(row, row, row, row);
    const int ea = qm.x, eb = qm.y, src = qm.w;
    const float3 pa = positions[ea], pb = positions[eb];
    const float qlx = fminf(pa.x, pb.x), qhx_f = fmaxf(pa.x, pb.x);
    const float qly = fminf(pa.y, pb.y), qhy_f = fmaxf(pa.y, pb.y);
    const float qlz = fminf(pa.z, pb.z), qhz_f = fmaxf(pa.z, pb.z);

    const float r_aabb = radius + 1.0e-6f;
    const float r_aabb_sq = r_aabb * r_aabb;

    const uint64_t b0 = has_res ? __ldg(bloom0 + src) : 0ULL;
    const uint64_t b1 = (b0 != 0ULL) ? __ldg(bloom1 + src) : 0ULL;
    const int4* adj_p = (const int4*)adj8;

    const int groups = (dst_split >= 0) ? 4 : 2;
    const float max_ext = __int_as_float(scalars[EE]);
    int buf_n = 0;

    for (int group = 0; group < groups; ++group) {
        int tier = (dst_split >= 0) ? (group >> 1) : group;
        int part = (dst_split >= 0) ? (group & 1) : 0;
        int s = tier ? 16 : GRID_SIDE;
        int vol = tier ? 4096 : GRID_VOLUME;
        int g_off = tier ? ((dst_split >= 0 ? 2 : 1) * GRID_VOLUME + part * 4096) : (part * GRID_VOLUME);
        int g_end = __ldg(off + g_off + vol);
        if (g_end <= __ldg(off + g_off) || first >= g_end) continue;
        if (dst_split >= 0 && part == 1 && src >= src_split) continue;

        int mask = s - 1;
        float bound = tier ? max_ext : threshold;
        float cell = (radius + (EE ? bound : 0.5f * bound)) * 0.675f * 1.001f + 1.0e-6f;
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
                s_start = max(__ldg(off + yz_base + fx0), first);
                s_len = max(__ldg(off + yz_base + x_end0) - s_start, 0);
            } else if (x_wrap > 0) {
                s_start = max(__ldg(off + yz_base), first);
                s_len = max(__ldg(off + yz_base + x_wrap) - s_start, 0);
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
                float2 x = __ldg(x_bounds + j);
                float gx = fmaxf(fmaxf(x.x - qhx_f, qlx - x.y), 0.0f);
                if (gx >= r_aabb) ok = false;
                else {
                    float4 yz = __ldg(yz_bounds + j);
                    float gy = fmaxf(fmaxf(yz.x - qhy_f, qly - yz.y), 0.0f);
                    float gz = fmaxf(fmaxf(yz.z - qhz_f, qlz - yz.w), 0.0f);
                    ok = fmaf(gx, gx, fmaf(gy, gy, gz * gz)) < r_aabb_sq;
                }
            }
            if (ok) {
                int4 cm = __ldg(meta + j);
                int c0 = cm.x, c1 = cm.y;
                if (ea == c0 || ea == c1 || eb == c0 || eb == c1 || (!EE && ea == cm.z)) ok = false;
                else if (use_adj8 && (
                    grid::in_adj8(c0, adj_p, ea) || grid::in_adj8(c1, adj_p, ea) ||
                    (EE && (grid::in_adj8(c0, adj_p, eb) || grid::in_adj8(c1, adj_p, eb))) ||
                    (!EE && grid::in_adj8(cm.z, adj_p, ea)))) ok = false;
                else if (b0 != 0ULL && grid::is_filtered(src, cm.w, b0, b1, flt_off, flt_col)) ok = false;
            }
            unsigned ok_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok_mask) {
                int k = __popc(ok_mask);
                int r = __popc(ok_mask & ((1u << lane) - 1u));
                if (ok) s_dst[wbase + buf_n + r] = j;
                buf_n += k;
                if (buf_n >= 32) {
                    int slot_base = 0;
                    if (lane == 0) slot_base = atomicAdd(scalars + 2 + EE, 32);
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
        if (lane == 0) slot_base = atomicAdd(scalars + 2 + EE, buf_n);
        slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
        if (lane < buf_n && slot_base + lane < cand_cap) {
            cand_src[slot_base + lane] = row;
            cand_dst[slot_base + lane] = s_dst[wbase + lane];
        }
    }
}
