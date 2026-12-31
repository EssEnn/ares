// A prototype (#444): the many-row expert kernels of MXFP4 matrices with products of bytes, int8
// (MODE 0) or FP8 (E4M3, MODE 1, class 8.9 on), on `mma.m16n8k32` in place of f16 on `m16n8k16`.
// The plan, the loops and the epilogues are those of expertrows_gate_up.cuh and
// expertrows_down.cuh; read those first.
//
// - **The weights.** An MXFP4 block has a power of two for 32 values, and an `mma` has values of
//   four blocks of a chunk of 128 (gate and up) or of two blocks of 64 (down). So the blocks of a
//   chunk take the largest scale among them and the codes of the others are shifted down: int8 codes
//   are 8 * level (96 at most), exact up to three powers of two below the largest; FP8 up to six.
//   In Mistral 5 Nano's experts at most 5 blocks of 100 000 are further below.
// - **The rows** (ares_er_b_quantize_*) are bytes made of the f16 rows: int8 with a scale for every
//   128 values, or E4M3 of twice the f16 value, which lies in [1, 2) for the largest of the row.
// - **The hidden values** are bytes too, in the places the f16 ones have, with the scale for 64
//   values the f16 form has: a power of two for FP8, the largest / 127 for int8.
#include "common.cuh"
#include "expertrows_mm.cuh"
#include "mm.cuh"

namespace ares_er_b {

constexpr uint32_t TABLE = 16 * 16;

static __host__ __device__ __forceinline__ size_t pitch_of(uint32_t n_embd) {
    return static_cast<size_t>(n_embd) + (n_embd / 32 + 63) / 64 * 64;
}

static __device__ __forceinline__ uint32_t e4m3x2(float hi, float lo) {
#if __CUDA_ARCH__ >= 890
    unsigned short c;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c) : "f"(hi), "f"(lo));
    return c;
#else
    return 0;
#endif
}

// For a shift of 0 to 15: the bytes of the levels 0, 1, 2, 3 and 4, 6, 8, 12 and of their negatives.
template <int MODE>
static __device__ __forceinline__ void init(uint8_t* table) {
    constexpr float LEVELS[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const uint32_t s = threadIdx.x;
    if (s >= 16) {
        return;
    }
    const float d = __uint_as_float((127 - s) << 23);
    uint32_t w[4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (MODE == 0) {
            uint32_t p = 0, n = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int v = __float2int_rn(LEVELS[4 * h + j] * 8.0f * d);
                p |= static_cast<uint32_t>(v & 0xFF) << (8 * j);
                n |= static_cast<uint32_t>(-v & 0xFF) << (8 * j);
            }
            w[h] = p, w[2 + h] = n;
        } else {
            w[h] = e4m3x2(LEVELS[4 * h + 1] * d, LEVELS[4 * h] * d) |
                   (e4m3x2(LEVELS[4 * h + 3] * d, LEVELS[4 * h + 2] * d) << 16);
            w[2 + h] = w[h] | 0x80808080u;
        }
    }
    reinterpret_cast<uint4*>(table)[s] = make_uint4(w[0], w[1], w[2], w[3]);
}

// What a code of the table times the scale of its block, `ares_e8m0_half`, is to be multiplied by.
template <int MODE>
constexpr float UNIT = MODE == 0 ? 0.125f : 1.0f;

static __device__ __forceinline__ uint4 levels(const uint8_t* table, uint32_t shift) {
    return ares_er_lds128(table + 16 * min(shift, 15u));
}

// The sum of a chunk's products: exact in i32, or in f16.
template <int MODE>
struct Sum;

template <>
struct Sum<0> {
    int c[4];
    template <bool FIRST>
    __device__ __forceinline__ void add(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
        if (FIRST) {
            const uint32_t a[4] = {a0, a1, a2, a3};
            ares_mma_s8_k32(c, a, b0, b1, ARES_MM_MAGIC_BITS);
        } else {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __device__ __forceinline__ void flush(float (&acc)[4], const float (&dw)[2], float2 dx) const {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float u = fmaf(__int_as_float(c[e]), dw[e >> 1], -ARES_MM_MAGIC * dw[e >> 1]);
            acc[e] = fmaf(u, (e & 1) ? dx.y : dx.x, acc[e]);
        }
    }
};

#if __CUDA_ARCH__ >= 890
template <>
struct Sum<1> {
    uint32_t d[2];
    template <bool FIRST>
    __device__ __forceinline__ void add(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
        if (FIRST) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
                         : "=r"(d[0]), "=r"(d[1])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
        } else {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                         : "+r"(d[0]), "+r"(d[1])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __device__ __forceinline__ void flush(float (&acc)[4], const float (&dw)[2], float2 dx) const {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const float lo = __half2float(__ushort_as_half(static_cast<unsigned short>(d[r] & 0xFFFF)));
            const float hi = __half2float(__ushort_as_half(static_cast<unsigned short>(d[r] >> 16)));
            acc[2 * r] = fmaf(lo, dw[r] * dx.x, acc[2 * r]);
            acc[2 * r + 1] = fmaf(hi, dw[r] * dx.y, acc[2 * r + 1]);
        }
    }
};
#endif

// The f16 rows as bytes: eight chunks of 128 values a block, a warp each.
template <int MODE>
static __device__ __forceinline__ void quantize(const __half* __restrict__ xh, uint8_t* __restrict__ out, uint32_t n_embd,
                                                uint32_t n_rows) {
    const uint32_t lane = threadIdx.x & 31, at = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t chunks = n_embd / 128, row = at / chunks, c = at % chunks;
    if (row >= n_rows) {
        return;
    }
    const uint2 two = reinterpret_cast<const uint2*>(xh + static_cast<size_t>(row) * ares_er_act_pitch(n_embd) + 128 * c)[lane];
    const uint32_t h[4] = {two.x & 0xFFFF, two.x >> 16, two.y & 0xFFFF, two.y >> 16};
    float v[4], top = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = __half2float(__ushort_as_half(static_cast<unsigned short>(h[j])));
        top = fmaxf(top, fabsf(v[j]));
    }
    uint8_t* const to = out + row * pitch_of(n_embd);
    uint32_t w = 0;
    if (MODE == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        }
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            w |= static_cast<uint32_t>(__float2int_rn(v[j] * inv) & 0xFF) << (8 * j);
        }
        if (lane == 0) {
            reinterpret_cast<float*>(to + n_embd)[c] = top * (1.0f / 127.0f);
        }
    } else {
        w = e4m3x2(2.0f * v[1], 2.0f * v[0]) | (e4m3x2(2.0f * v[3], 2.0f * v[2]) << 16);
    }
    reinterpret_cast<uint32_t*>(to + 128 * c)[lane] = w;
}

template <int MODE, int NB, int STAGES>
static __device__ __forceinline__ void gate_up(
    const uint64_t* __restrict__ expert_addr, uint32_t up_offset, uint8_t* plan_bytes, const uint8_t* __restrict__ xb,
    const float* __restrict__ xscale, uint8_t* __restrict__ hidden, float* __restrict__ hscale, uint32_t n_embd, uint32_t n_ff,
    uint32_t n_experts, uint32_t n_pairs, uint32_t act, float clamp) {
    using M = EngMmMXFP4;
    const bool gated = act == ARES_ACT_SWIGLU;
    constexpr uint32_t NMAX = 8 * NB;
    // The codes of the rows, then a scale for each.
    constexpr uint32_t STAGE_BYTES = NMAX * (128 + 4);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const tab = smem;
    uint8_t* const stages = smem + TABLE;
    uint32_t* const rows_sm = reinterpret_cast<uint32_t*>(stages + STAGES * STAGE_BYTES);
    float* const redmax = reinterpret_cast<float*>(rows_sm + NMAX);

    const AresErPlan plan(plan_bytes, n_experts, n_pairs, NMAX);
    if (blockIdx.x >= plan.header()->n_items) {
        return;
    }
    const AresErItem item = plan.items()[blockIdx.x];
    const uint64_t addr = expert_addr[item.expert];
    if (addr == 0) {
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            atomicAdd(&plan.header()->missing_pairs, item.count);
            plan.missing()[item.expert] = 1;
        }
        return;
    }

    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t g = lane >> 2, t = lane & 3;
    const uint32_t count = item.count, nb_act = (count + 7) >> 3, tile = blockIdx.y, n_chunks = n_embd >> 7;
    const size_t pitch = pitch_of(n_embd);

    for (uint32_t i = threadIdx.x; i < NMAX; i += ARES_ER_THREADS) {
        rows_sm[i] = i < count ? plan.pair_row()[item.first + i] : 0;
    }
    init<MODE>(tab);
    __syncthreads();

    // The eight lanes that read at a time have two rows and four threads: 128 bytes side by side.
    auto issue = [&](uint32_t chunk, uint32_t stage) {
        uint8_t* const dst = stages + stage * STAGE_BYTES;
        for (uint32_t idx = threadIdx.x; idx < NMAX * 8; idx += ARES_ER_THREADS) {
            const uint32_t r = idx >> 3, q = idx & 7;
            const bool live = r < count;
            const uint8_t* const src = xb + static_cast<size_t>(rows_sm[r]) * pitch + chunk * 128 + 16 * q;
            ares_er_cp16(dst + r * 128 + 16 * (q ^ (r & 1)), live ? src : xb, live ? 16 : 0);
        }
        if (MODE == 0 && threadIdx.x < NMAX) {
            const uint32_t r = threadIdx.x;
            const uint8_t* const src = xb + static_cast<size_t>(rows_sm[r]) * pitch + n_embd + 4 * chunk;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(ares_er_smem_addr(dst + NMAX * 128 + 4 * r)), "l"(src));
        }
    };

    const uint8_t* const gate = reinterpret_cast<const uint8_t*>(addr);
    const uint8_t* const up = gate + up_offset;
    const size_t row_bytes = static_cast<size_t>(n_embd / M::BLOCK_VALUES) * M::BLOCK_BYTES;
    const uint32_t row0 = tile * 64 + warp * 16;
    const uint8_t* const wrow[4] = {
        gate + (row0 + g) * row_bytes,
        gate + (row0 + g + 8) * row_bytes,
        up + (row0 + g) * row_bytes,
        up + (row0 + g + 8) * row_bytes,
    };

    float acc_g[NB][4] = {}, acc_u[NB][4] = {};
#pragma unroll
    for (uint32_t s = 0; s < STAGES - 1; s++) {
        if (s < n_chunks) {
            issue(s, s);
        }
        ares_er_cp_commit();
    }
    typename M::Raw raw[4];
#pragma unroll
    for (int s = 0; s < 4; s++) {
        raw[s] = M::load(wrow[s], t >> 1, t & 1);
    }

    for (uint32_t c = 0; c < n_chunks; c++) {
        ares_er_cp_wait<STAGES - 2>();
        __syncthreads();
        if (c + STAGES - 1 < n_chunks) {
            issue(c + STAGES - 1, (c + STAGES - 1) % STAGES);
        }
        ares_er_cp_commit();

        typename M::Raw next[4];
        if (c + 1 < n_chunks) {
            const uint32_t sb = 4 * (c + 1) + t;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                next[s] = M::load(wrow[s], sb >> 1, sb & 1);
            }
        }
        // The largest scale of the quad's four blocks, for each of the four rows.
        const uint32_t own = raw[0].e | (raw[1].e << 8) | (raw[2].e << 16) | (raw[3].e << 24);
        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, own, 1);
        const uint32_t o2 = __shfl_xor_sync(0xffffffffu, own, 2);
        const uint32_t o3 = __shfl_xor_sync(0xffffffffu, own, 3);
        float dw[4];
        uint32_t w[4][8];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const uint32_t e = max(max(raw[s].e, (o1 >> (8 * s)) & 0xFF), max((o2 >> (8 * s)) & 0xFF, (o3 >> (8 * s)) & 0xFF));
            dw[s] = ares_e8m0_half(e) * UNIT<MODE>;
            const uint4 l = levels(tab, e - raw[s].e);
            const uint32_t q[4] = {raw[s].q0.x, raw[s].q0.y, raw[s].q1.x, raw[s].q1.y};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int2 v = ares_table16_with(q[i], l.x, l.y, l.z, l.w);
                w[s][i] = static_cast<uint32_t>(v.x);
                w[s][4 + i] = static_cast<uint32_t>(v.y);
            }
        }
        const uint8_t* const stage = stages + (c % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
            Sum<MODE> sg, su;
#pragma unroll
            for (int l = 0; l < 2; l++) {
                const uint4 b = ares_er_lds128(stage + (nb * 8 + g) * 128 + 16 * ((2 * t + l) ^ (g & 1)));
                const int i = 4 * l;
                if (l == 0) {
                    sg.template add<true>(w[0][i], w[1][i], w[0][i + 1], w[1][i + 1], b.x, b.y);
                    su.template add<true>(w[2][i], w[3][i], w[2][i + 1], w[3][i + 1], b.x, b.y);
                } else {
                    sg.template add<false>(w[0][i], w[1][i], w[0][i + 1], w[1][i + 1], b.x, b.y);
                    su.template add<false>(w[2][i], w[3][i], w[2][i + 1], w[3][i + 1], b.x, b.y);
                }
                sg.template add<false>(w[0][i + 2], w[1][i + 2], w[0][i + 3], w[1][i + 3], b.z, b.w);
                su.template add<false>(w[2][i + 2], w[3][i + 2], w[2][i + 3], w[3][i + 3], b.z, b.w);
            }
            const float2 dx = MODE == 0 ? *reinterpret_cast<const float2*>(stage + NMAX * 128 + 4 * (nb * 8 + 2 * t))
                                        : make_float2(0.5f, 0.5f);
            sg.flush(acc_g[nb], {dw[0], dw[1]}, dx);
            su.flush(acc_u[nb], {dw[2], dw[3]}, dx);
        }
        if (c + 1 < n_chunks) {
#pragma unroll
            for (int s = 0; s < 4; s++) {
                raw[s] = next[s];
            }
        }
    }
    ares_er_cp_wait<0>();

    {
        const float3 by = make_float3(1.0f, 1.0f, 1.0f);
        float s[2 * NB];
#pragma unroll
        for (int i = 0; i < 2 * NB; i++) {
            const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
            s[i] = col < count ? xscale[rows_sm[col]] : 0.0f;
        }
        if (gated) {
            ares_er_hidden<NB, true>(acc_g, acc_u, s, by, nb_act, clamp);
        } else {
            ares_er_hidden<NB, false>(acc_g, acc_u, s, by, nb_act, clamp);
        }
    }
    for (uint32_t half = 0; half < (gated ? 1u : 2u); half++) {
        if (half != 0) {
            __syncthreads();
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    acc_g[nb][i] = acc_u[nb][i];
                }
            }
        }
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
            if (nb < nb_act) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const uint32_t col = nb * 8 + 2 * t + e;
                    float m = fmaxf(fabsf(acc_g[nb][e]), fabsf(acc_g[nb][2 + e]));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
                    if (g == 0) {
                        redmax[warp * NMAX + col] = m;
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
            if (nb < nb_act) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const uint32_t col = nb * 8 + 2 * t + e;
                    if (col < count) {
                        const float m = fmaxf(fmaxf(redmax[col], redmax[NMAX + col]), fmaxf(redmax[2 * NMAX + col], redmax[3 * NMAX + col]));
                        const uint32_t pos = item.first + col;
                        float inv, scale;
                        uint32_t two;
                        if (MODE == 0) {
                            inv = m > 0.0f ? 127.0f / m : 0.0f, scale = m * (1.0f / 127.0f);
                            two = static_cast<uint32_t>(__float2int_rn(acc_g[nb][e] * inv) & 0xFF) |
                                  (static_cast<uint32_t>(__float2int_rn(acc_g[nb][2 + e] * inv) & 0xFF) << 8);
                        } else {
                            int ex = 0;
                            if (m > 0.0f && isfinite(m)) {
                                frexpf(m, &ex);
                                ex = max(-100, min(100, ex));
                            }
                            inv = ldexpf(1.0f, 1 - ex), scale = ldexpf(1.0f, ex - 1);
                            two = e4m3x2(acc_g[nb][2 + e] * inv, acc_g[nb][e] * inv);
                        }
                        *reinterpret_cast<uint16_t*>(hidden + static_cast<size_t>(pos) * n_ff + row0 + half * (n_ff >> 1) + 2 * g) =
                            static_cast<uint16_t>(two);
                        if (warp == 0 && g == 0) {
                            hscale[static_cast<size_t>(tile + half * (n_ff >> 7)) * n_pairs + pos] = isfinite(m) ? scale : m;
                        }
                    }
                }
            }
        }
    }
}

template <int MODE, int NB, int STAGES>
static __device__ __forceinline__ void down(
    const uint64_t* __restrict__ expert_addr, uint32_t down_offset, uint8_t* plan_bytes, const uint8_t* __restrict__ hidden,
    const float* __restrict__ hscale, const float* __restrict__ factors, unsigned long long* __restrict__ sum, uint32_t n_ff,
    uint32_t n_embd, uint32_t n_experts, uint32_t n_pairs) {
    using M = EngMmMXFP4;
    constexpr uint32_t NMAX = 8 * NB, STAGE_BYTES = NMAX * 64;
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint8_t* const tab = dyn_smem;
    uint8_t* const smem = dyn_smem + TABLE;
    uint32_t* const rows_sm = reinterpret_cast<uint32_t*>(smem + STAGES * STAGE_BYTES);
    float* const weight_sm = reinterpret_cast<float*>(rows_sm + NMAX);

    const AresErPlan plan(plan_bytes, n_experts, n_pairs, NMAX);
    if (blockIdx.x >= plan.header()->n_items) {
        return;
    }
    const AresErItem item = plan.items()[blockIdx.x];
    const uint64_t addr = expert_addr[item.expert];
    const uint32_t tile = blockIdx.y, count = item.count;
    if (addr == 0) {
        return;
    }
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t g = lane >> 2, t = lane & 3;
    const uint32_t nb_act = (count + 7) >> 3, n_blocks = n_ff >> 6;
    for (uint32_t i = threadIdx.x; i < NMAX; i += ARES_ER_THREADS) {
        const uint32_t row = i < count ? plan.pair_row()[item.first + i] : 0;
        rows_sm[i] = row;
        weight_sm[i] = i < count ? ldexpf(plan.pair_weight()[item.first + i], ares_er_sum_shift(factors[row])) : 0.0f;
    }
    init<MODE>(tab);
    __syncthreads();

    auto issue = [&](uint32_t b, uint32_t stage) {
        uint8_t* const dst = smem + stage * STAGE_BYTES;
        for (uint32_t idx = threadIdx.x; idx < NMAX * 4; idx += ARES_ER_THREADS) {
            const uint32_t r = idx >> 2, q = idx & 3;
            const bool live = r < count;
            const uint8_t* const src = hidden + static_cast<size_t>(item.first + r) * n_ff + 64 * b + 16 * q;
            ares_er_cp16(dst + r * 64 + 16 * q, live ? src : hidden, live ? 16 : 0);
        }
    };

    const uint8_t* const matrix = reinterpret_cast<const uint8_t*>(addr) + down_offset;
    const size_t row_bytes = static_cast<size_t>(n_ff / M::BLOCK_VALUES) * M::BLOCK_BYTES;
    const uint32_t row0 = tile * 64 + warp * 16;
    const uint8_t* const wrow[2] = {matrix + (row0 + g) * row_bytes, matrix + (row0 + g + 8) * row_bytes};

    float acc[NB][4] = {};
#pragma unroll
    for (uint32_t s = 0; s < STAGES - 1; s++) {
        if (s < n_blocks) {
            issue(s, s);
        }
        ares_er_cp_commit();
    }
    typename M::Raw raw[2];
    float2 scale[NB];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        raw[s] = M::load(wrow[s], 0, t >> 1);
    }
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
        const uint32_t col = nb * 8 + 2 * t;
        scale[nb] = make_float2(col < count ? hscale[item.first + col] : 0.0f, col + 1 < count ? hscale[item.first + col + 1] : 0.0f);
    }

    for (uint32_t b = 0; b < n_blocks; b++) {
        ares_er_cp_wait<STAGES - 2>();
        __syncthreads();
        if (b + STAGES - 1 < n_blocks) {
            issue(b + STAGES - 1, (b + STAGES - 1) % STAGES);
        }
        ares_er_cp_commit();

        typename M::Raw next[2];
        float2 next_scale[NB];
        if (b + 1 < n_blocks) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                next[s] = M::load(wrow[s], b + 1, t >> 1);
            }
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                const uint32_t col = nb * 8 + 2 * t;
                const float* const hs = hscale + static_cast<size_t>(b + 1) * n_pairs + item.first + col;
                next_scale[nb] = make_float2(col < count ? hs[0] : 0.0f, col + 1 < count ? hs[1] : 0.0f);
            }
        }
        const uint32_t other = __shfl_xor_sync(0xffffffffu, raw[0].e | (raw[1].e << 8), 2);
        float dw[2];
        uint32_t w[2][4];
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const uint32_t e = max(raw[s].e, (other >> (8 * s)) & 0xFF);
            dw[s] = ares_e8m0_half(e) * UNIT<MODE>;
            const uint4 l = levels(tab, e - raw[s].e);
            const uint32_t by = 4 * (t & 1);
            // The run's sixteen values, then in the order of the hidden ones: j beside j + 8.
            const uint32_t v0 = static_cast<uint32_t>(ares_table16_with(raw[s].q0.x >> by, l.x, l.y, l.z, l.w).x);
            const uint32_t v1 = static_cast<uint32_t>(ares_table16_with(raw[s].q0.y >> by, l.x, l.y, l.z, l.w).x);
            const uint32_t v2 = static_cast<uint32_t>(ares_table16_with(raw[s].q1.x >> by, l.x, l.y, l.z, l.w).x);
            const uint32_t v3 = static_cast<uint32_t>(ares_table16_with(raw[s].q1.y >> by, l.x, l.y, l.z, l.w).x);
            w[s][0] = __byte_perm(v0, v2, 0x5140), w[s][1] = __byte_perm(v0, v2, 0x7362);
            w[s][2] = __byte_perm(v1, v3, 0x5140), w[s][3] = __byte_perm(v1, v3, 0x7362);
        }
        const uint8_t* const stage = smem + (b % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
            if (nb < static_cast<int>(nb_act)) {
                const uint4 p = ares_er_lds128(stage + (nb * 8 + g) * 64 + 16 * t);
                Sum<MODE> of;
                of.template add<true>(w[0][0], w[1][0], w[0][1], w[1][1], p.x, p.y);
                of.template add<false>(w[0][2], w[1][2], w[0][3], w[1][3], p.z, p.w);
                of.flush(acc[nb], dw, scale[nb]);
            }
        }
        if (b + 1 < n_blocks) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                raw[s] = next[s];
            }
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                scale[nb] = next_scale[nb];
            }
        }
    }
    ares_er_cp_wait<0>();

#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
        if (nb < static_cast<int>(nb_act)) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const uint32_t col = nb * 8 + 2 * t + e;
                if (col < count) {
                    const float w = weight_sm[col];
                    unsigned long long* const dst = sum + static_cast<size_t>(rows_sm[col]) * n_embd + row0 + g;
                    atomicAdd(dst, ares_er_fixed(acc[nb][e] * w));
                    atomicAdd(dst + 8, ares_er_fixed(acc[nb][2 + e] * w));
                }
            }
        }
    }
}

}  // namespace ares_er_b

#define ARES_ER_B_TILE(MODE, NB, UP_STAGES)                                                                                    \
    extern "C" __global__ void __launch_bounds__(ARES_ER_THREADS) ares_er_b_gate_up_##MODE##_n##NB(                            \
        const uint64_t* expert_addr, uint32_t up_offset, uint8_t* plan, const uint8_t* xb, const float* xscale,                \
        uint8_t* hidden, float* hscale, uint32_t n_embd, uint32_t n_ff, uint32_t n_experts, uint32_t n_pairs, uint32_t act,    \
        float clamp) {                                                                                                         \
        ares_er_b::gate_up<MODE, NB, UP_STAGES>(expert_addr, up_offset, plan, xb, xscale, hidden, hscale, n_embd, n_ff,        \
                                                n_experts, n_pairs, act, clamp);                                               \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(ARES_ER_THREADS) ares_er_b_down_##MODE##_n##NB(                               \
        const uint64_t* expert_addr, uint32_t down_offset, uint8_t* plan, const uint8_t* hidden, const float* hscale,          \
        const float* factors, unsigned long long* sum, uint32_t n_ff, uint32_t n_embd, uint32_t n_experts, uint32_t n_pairs) { \
        ares_er_b::down<MODE, NB, 4>(expert_addr, down_offset, plan, hidden, hscale, factors, sum, n_ff, n_embd, n_experts,    \
                                     n_pairs);                                                                                 \
    }
#define ARES_ER_B_KERNELS(MODE)                                                                                  \
    ARES_ER_B_TILE(MODE, 1, 3)                                                                                   \
    ARES_ER_B_TILE(MODE, 2, 3)                                                                                   \
    ARES_ER_B_TILE(MODE, 4, 3)                                                                                   \
    ARES_ER_B_TILE(MODE, 8, 3)                                                                                   \
    ARES_KERNEL ares_er_b_quantize_##MODE(const __half* xh, uint8_t* out, uint32_t n_embd, uint32_t n_rows) {   \
        ares_er_b::quantize<MODE>(xh, out, n_embd, n_rows);                                                     \
    }
ARES_ER_B_KERNELS(0)
#if __CUDA_ARCH__ >= 890
ARES_ER_B_KERNELS(1)
#endif
