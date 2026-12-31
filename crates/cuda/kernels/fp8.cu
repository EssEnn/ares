// A prototype (#444, tier 2): a prompt's products of NVFP4 matrices on the FP8 instruction of the
// tensor cores of class 8.9, `mma.m16n8k32` of E4M3 on both sides with f16 sums. Twice the values a
// cycle of the f16 instruction that these matrices take today.
//
// - **The weights** are read as the file stores them. The instruction has no scales, and those of
//   NVFP4 change every 16 values where a step of it has 32. So the scale is folded into the code: a
//   weight is the E4M3 number nearest to level * scale. Exact for the levels 0.5, 1, 2 and 4;
//   1.5, 3 and 6 times a scale of four bits have up to six bits and are rounded to four.
// - **The activations** are E4M3 numbers of the row divided by a power of two, the largest in
//   [1, 2): normal down to 1/64, steps of 1/512 below. TERMS = 2 adds a second row of what the
//   first leaves, at half the rate.
// - **The sums** are f16 over 64 values of K, then added to f32: at most 64 * 336 * 2 = 43008.
//
// The tile is that of ares_mm_f16 (mm.cuh): 128 weight rows by 128 rows of activations, 64 values of
// K a step, two stages in shared memory. Basalt and Basalt-Ada (the FP4 codes widened to E4M3) gave
// the idea; no code is taken from them.
// MODE 0 is int8 instead, for comparison: the four scales of a block become one, the largest, and
// the weights int8 codes of it (127 is its level 6); the activations have a scale for the same 64
// values. The sums are exact in i32 and each takes two multiply-adds, as many instructions as adding
// the f16 sums to f32 does.
#include "mm.cuh"
#include "mm_types.cuh"
#include "mm_types_more.cuh"

namespace ares_fp8 {

constexpr int I = 128, J = 128, WM = 4, WN = 2, NT = WM * WN * 32;
constexpr int MT = I / WM / 16, NTL = J / WN / 8;
constexpr int PITCH = 80;  // 64 codes and 16 bytes, so that the rows of an ldmatrix meet no bank twice
constexpr uint32_t A_TILE = I * PITCH, B_TILE = J * PITCH, STAGE = A_TILE + B_TILE;
constexpr uint32_t TABLE = 2 * STAGE, SCALES = TABLE + 128 * 8, RAW = SCALES + 2 * (I + J) * 4;
// The file's blocks of 256 values of every weight row, for two such groups: 144 bytes a row, nine copies
// of 16 bytes. Loading the words of a block into registers from 128 rows held the kernel to 0.6 of
// what it does without those loads.
constexpr uint32_t GROUP_BYTES = 4 * 36, BYTES = RAW + 2 * I * GROUP_BYTES;
constexpr int BLOCK_BYTES = 36;
constexpr float UNIT = 8.0f;  // the weights are held at an eighth: 2688 becomes 336

static __device__ __forceinline__ size_t pitch_of(uint32_t n_in) {
    return (((n_in + 63) / 64 + 1) | 1) * static_cast<size_t>(64);
}
static __device__ __forceinline__ size_t factors_at(uint32_t n_in, uint32_t rows) {
    return rows * pitch_of(n_in);
}

static __device__ __forceinline__ uint32_t to_e4m3x2(float hi, float lo) {
    unsigned short c;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c) : "f"(hi), "f"(lo));
    return c;
}

template <bool ACCUM>
static __device__ __forceinline__ void mma(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if (ACCUM) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d[0]), "+r"(d[1])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
                     : "=r"(d[0]), "=r"(d[1])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
    }
}

static __device__ __forceinline__ void mma_i8_add(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The eight magnitudes of the levels times each of the 128 scales, as E4M3.
// For int8 the scale and its inverse.
template <int MODE>
static __device__ __forceinline__ void init(uint8_t* table, uint32_t tid) {
    constexpr float LEVELS[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    for (uint32_t s = tid; s < 128; s += NT) {
        const float half = ares_ue4m3_half(s), d = half * (1.0f / UNIT);
        if constexpr (MODE == 0) {
            reinterpret_cast<float2*>(table)[s] = make_float2(half, half > 0.0f ? 1.0f / half : 0.0f);
        } else {
        uint32_t w[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            w[h] = to_e4m3x2(LEVELS[4 * h + 1] * d, LEVELS[4 * h] * d) |
                   (to_e4m3x2(LEVELS[4 * h + 3] * d, LEVELS[4 * h + 2] * d) << 16);
        }
        reinterpret_cast<uint2*>(table)[s] = make_uint2(w[0], w[1]);
        }
    }
}

struct Raw {
    uint32_t scales;
    uint4 q;
};

template <int MODE>
static __device__ __forceinline__ void product(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ax,
                                               float* __restrict__ y, uint32_t n_in, uint32_t n_out, uint32_t n_batch,
                                               uint32_t group, float factor) {
    constexpr int TERMS = MODE == 2 ? 2 : 1;
    constexpr bool INT = MODE == 0;
    ares_check_smem(BYTES);
    uint8_t* const sm = ares_dyn_smem;
    uint8_t* const table = sm + TABLE;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
    const uint32_t g = lane >> 2, t = lane & 3;
    // Rows of terms: 8 of the first, then the same 8 of the second.
    const uint32_t rows = TERMS == 1 ? n_batch : (n_batch + 7) / 8 * 16;
    uint32_t wt, bt;
    ares_mm_tile((n_out + I - 1) / I, (rows + J - 1) / J, group, wt, bt);
    const uint32_t row0 = wt * I, col0 = bt * J, steps = n_in / 64;
    init<MODE>(table, tid);

    float acc[MT][NTL / TERMS][4] = {};
    uint32_t sums[MT][NTL][2];
    int whole[MT][NTL][4];
    // Of a stage: a scale for each weight row, then for each row of activations.
    float* const scales = reinterpret_cast<float*>(sm + SCALES);

    // Thread tid takes the 32 values `tid % 2` of the step of weight row tid / 2.
    const uint32_t r = tid / 2, item = tid % 2;
    const uint8_t* b_src[2];
    uint32_t b_dst[2];
    bool b_on[2];
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const uint32_t at = tid + u * NT, c = at / 4, s = at % 4;
        b_src[u] = ax + min(col0 + c, rows - 1) * pitch_of(n_in) + 16 * s;
        b_dst[u] = A_TILE + c * PITCH + 16 * s;
        b_on[u] = col0 + c < rows;
    }
    // Asks for what the block of step `step` has beyond the blocks before it in its group.
    const auto fetch = [&](uint32_t step) {
        const uint32_t b = step % 4, first = b == 0 ? 0 : 2 * b + 1, count = b == 0 ? 3 : 2;
        for (uint32_t i = tid; i < count * I; i += NT) {
            const uint32_t row = i / count, at = 16 * (first + i % count);
            const uint8_t* const src = w + static_cast<size_t>(min(row0 + row, n_out - 1)) * steps * BLOCK_BYTES + static_cast<size_t>(step / 4) * GROUP_BYTES + at;
            ares_cp_async16(sm + RAW + ((step / 4 & 1) * I + row) * GROUP_BYTES + at, src, 16u);
        }
    };
    const auto load = [&](uint32_t step) {
        const uint32_t* const block = reinterpret_cast<const uint32_t*>(sm + RAW + ((step / 4 & 1) * I + r) * GROUP_BYTES + step % 4 * BLOCK_BYTES);
        const uint32_t* const q = block + 1 + 4 * item;
        Raw raw;
        raw.scales = block[0];
        raw.q = make_uint4(q[0], q[1], q[2], q[3]);
        return raw;
    };
    const auto store = [&](const Raw& raw, uint32_t stage) {
        const uint32_t q[4] = {raw.q.x, raw.q.y, raw.q.z, raw.q.w};
        uint8_t* const to = sm + stage * STAGE + r * PITCH + 32 * item;
        // A NaN's code, 0x7f, is zero.
        const uint32_t x = raw.scales & 0x7F7F7F7Fu, codes = x & ~((((x + 0x01010101u) >> 7) & 0x01010101u) * 0x7Fu);
        float2 largest = make_float2(0.0f, 0.0f);
        if (INT) {
            const uint32_t m = max(max(codes & 0xFF, (codes >> 8) & 0xFF), max((codes >> 16) & 0xFF, codes >> 24));
            largest = reinterpret_cast<const float2*>(table)[m];
            if (item == 0) {
                scales[stage * (I + J) + r] = largest.x * (12.0f / 127.0f);
            }
        }
#pragma unroll
        for (int run = 0; run < 2; run++) {
            const uint32_t code = (codes >> (8 * (2 * item + run))) & 0x7F;
            uint2 m;
            uint32_t n0, n1;
            if (INT) {
                // The magnitudes of the levels in 1/256 of a code, two in a word, rounded.
                const float ratio = reinterpret_cast<const float2*>(table)[code].x * largest.y;
                const uint32_t one = static_cast<uint32_t>(ratio * (256.0f * 127.0f / 12.0f) + 0.5f);
                const uint32_t l0 = one * 0x00010000u + 0x00800080u, l1 = one * 0x00030002u + 0x00800080u;
                const uint32_t l2 = one * 0x00060004u + 0x00800080u, l3 = one * 0x000C0008u + 0x00800080u;
                m = make_uint2(__byte_perm(l0, l1, 0x7531), __byte_perm(l2, l3, 0x7531));
                n0 = (0x80808080u - m.x) ^ 0x80808080u, n1 = (0x80808080u - m.y) ^ 0x80808080u;
            } else {
                m = reinterpret_cast<const uint2*>(table)[code];
                n0 = m.x | 0x80808080u, n1 = m.y | 0x80808080u;
            }
            const int2 a = ares_table16_with(q[2 * run], m.x, m.y, n0, n1);
            const int2 b = ares_table16_with(q[2 * run + 1], m.x, m.y, n0, n1);
            // The first eight values are the low halves of the bytes, the next the high.
            *reinterpret_cast<uint4*>(to + 16 * run) = make_uint4(a.x, b.x, a.y, b.y);
        }
    };
    const auto copy = [&](uint32_t step, uint32_t stage) {
#pragma unroll
        for (int u = 0; u < 2; u++) {
            ares_cp_async16(sm + stage * STAGE + b_dst[u], b_src[u] + 64 * step, b_on[u] ? 16u : 0u);
        }
        if (INT && tid < J) {
            const float* const s = reinterpret_cast<const float*>(ax + factors_at(n_in, rows)) + static_cast<size_t>(min(col0 + tid, rows - 1)) * steps + step;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(ares_smem_addr(scales + stage * (I + J) + I + tid)), "l"(s));
        }
    };

    fetch(0);
    fetch(1);
    copy(0, 0);
    ares_cp_commit();
    ares_cp_wait_all();
    __syncthreads();
    store(load(0), 0);
    for (uint32_t step = 0; step < steps; step++) {
        const uint32_t stage = step & 1;
        ares_cp_wait_all();
        __syncthreads();
        if (step + 1 < steps) {
            copy(step + 1, stage ^ 1);
        }
        if (step + 2 < steps) {
            fetch(step + 2);
        }
        ares_cp_commit();
        const uint8_t* const a_base = sm + stage * STAGE;
        const uint8_t* const b_base = a_base + A_TILE;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            uint32_t a[MT][4], b[NTL][2];
#pragma unroll
            for (int m = 0; m < MT; m++) {
                ares_ldmatrix_x4(a[m], a_base + (wm * 32 + m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * PITCH + k * 32 + (lane >> 4) * 16);
            }
#pragma unroll
            for (int n = 0; n < NTL / 2; n++) {
                uint32_t v[4];
                ares_ldmatrix_x4(v, b_base + (wn * 64 + n * 16 + (lane & 7) + ((lane >> 4) & 1) * 8) * PITCH + k * 32 + ((lane >> 3) & 1) * 16);
                b[2 * n][0] = v[0], b[2 * n][1] = v[1], b[2 * n + 1][0] = v[2], b[2 * n + 1][1] = v[3];
            }
#pragma unroll
            for (int n = 0; n < NTL; n++) {
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    if (INT) {
                        if (k == 0) {
                            ares_mma_s8_k32(whole[m][n], a[m], b[n][0], b[n][1], ARES_MM_MAGIC_BITS);
                        } else {
                            mma_i8_add(whole[m][n], a[m], b[n][0], b[n][1]);
                        }
                    } else if (k == 0) {
                        mma<false>(sums[m][n], a[m], b[n][0], b[n][1]);
                    } else {
                        mma<true>(sums[m][n], a[m], b[n][0], b[n][1]);
                    }
                }
            }
            if (k == 0 && step + 1 < steps) {
                store(load(step + 1), stage ^ 1);
            }
        }
#pragma unroll
        for (int n = 0; n < NTL; n++) {
#pragma unroll
            for (int m = 0; m < MT; m++) {
                if (INT) {
                    const float* const of = scales + stage * (I + J);
                    const float2 dx = *reinterpret_cast<const float2*>(of + I + wn * 64 + n * 8 + 2 * t);
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float dw = of[wm * 32 + m * 16 + g + (e >> 1) * 8];
                        const float u = fmaf(__int_as_float(whole[m][n][e]), dw, -ARES_MM_MAGIC * dw);
                        acc[m][n / TERMS][e] = fmaf(u, (e & 1) ? dx.y : dx.x, acc[m][n / TERMS][e]);
                    }
                } else {
                    ares_flush_f16(acc[m][n / TERMS], sums[m][n]);
                }
            }
        }
    }

    const float* const row_scale = reinterpret_cast<const float*>(ax + factors_at(n_in, rows));
#pragma unroll
    for (int n = 0; n < NTL / TERMS; n++) {
        const uint32_t c0 = (col0 + wn * 64) / TERMS + n * 8 + 2 * t;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const uint32_t c = c0 + (e & 1);
            const float by = INT ? factor : c < n_batch ? row_scale[c] * factor * UNIT : 0.0f;
#pragma unroll
            for (int m = 0; m < MT; m++) {
                const uint32_t row = row0 + wm * 32 + m * 16 + g + (e >> 1) * 8;
                if (row < n_out && c < n_batch) {
                    y[static_cast<size_t>(c) * n_out + row] = acc[m][n][e] * by;
                }
            }
        }
    }
}

// A block a row.
template <int TERMS>
static __device__ __forceinline__ void quantize(const float* __restrict__ x, uint8_t* __restrict__ out, uint32_t n_in,
                                                uint32_t n_batch) {
    __shared__ uint32_t peak[32];
    const uint32_t row = blockIdx.x;
    const float4* const from = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * n_in);
    constexpr uint32_t M = 0x7FFFFFFFu;
    // By the bits, in which a NaN is above infinity and infinity above every number.
    uint32_t top = 0;
    for (uint32_t i = threadIdx.x; i < n_in / 4; i += blockDim.x) {
        const float4 v = from[i];
        top = max(top, max(max(__float_as_uint(v.x) & M, __float_as_uint(v.y) & M), max(__float_as_uint(v.z) & M, __float_as_uint(v.w) & M)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        top = max(top, __shfl_xor_sync(0xffffffffu, top, o));
    }
    if ((threadIdx.x & 31) == 0) {
        peak[threadIdx.x >> 5] = top;
    }
    __syncthreads();
    top = 0;
    for (uint32_t i = 0; i < blockDim.x / 32; i++) {
        top = max(top, peak[i]);
    }
    const float largest = __uint_as_float(top);
    int e = 0;
    if (largest > 0.0f && isfinite(largest)) {
        frexpf(largest, &e);
        e = max(-100, min(100, e - 1));
    }
    const float down = ldexpf(1.0f, -e), up = ldexpf(1.0f, e);
    const uint32_t rows = TERMS == 1 ? n_batch : (n_batch + 7) / 8 * 16;
    const auto value = [](uint32_t c) {
        const uint32_t exp = (c >> 3) & 0xF, man = c & 7;
        const float v = exp == 0 ? static_cast<float>(man) * (1.0f / 512.0f) : __uint_as_float(((exp + 120) << 23) | (man << 20));
        return (c & 0x80) != 0 ? -v : v;
    };
    for (uint32_t i = threadIdx.x; i < n_in / 4; i += blockDim.x) {
        const float4 v = from[i];
        float left[4] = {v.x * down, v.y * down, v.z * down, v.w * down};
#pragma unroll
        for (int term = 0; term < TERMS; term++) {
            const uint32_t c = to_e4m3x2(left[1], left[0]) | (to_e4m3x2(left[3], left[2]) << 16);
            const uint32_t at = TERMS == 1 ? row : row / 8 * 16 + 8 * term + row % 8;
            reinterpret_cast<uint32_t*>(out + at * pitch_of(n_in))[i] = c;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                left[j] -= value((c >> (8 * j)) & 0xFF);
            }
        }
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<float*>(out + factors_at(n_in, rows))[row] = isfinite(largest) ? up : __uint_as_float(0x7FC00000u);
    }
}

// int8 codes with a scale for every 64 values: a warp a group, eight in a block.
static __device__ __forceinline__ void quantize_i8(const float* __restrict__ x, uint8_t* __restrict__ out, uint32_t n_in,
                                                   uint32_t n_batch) {
    const uint32_t lane = threadIdx.x & 31, at = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t groups = n_in / 64, row = at / groups, k = at % groups;
    if (row >= n_batch) {
        return;
    }
    const float2 v = reinterpret_cast<const float2*>(x + static_cast<size_t>(row) * n_in + 64 * k)[lane];
    uint32_t top = max(__float_as_uint(v.x) & 0x7FFFFFFFu, __float_as_uint(v.y) & 0x7FFFFFFFu);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        top = max(top, __shfl_xor_sync(0xffffffffu, top, o));
    }
    const float largest = __uint_as_float(top), inv = largest > 0.0f ? 127.0f / largest : 0.0f;
    const int a = __float2int_rn(v.x * inv), b = __float2int_rn(v.y * inv);
    reinterpret_cast<uint16_t*>(out + row * pitch_of(n_in) + 64 * k)[lane] = static_cast<uint16_t>((a & 0xFF) | ((b & 0xFF) << 8));
    if (lane == 0) {
        reinterpret_cast<float*>(out + factors_at(n_in, n_batch))[static_cast<size_t>(row) * groups + k] =
            isfinite(largest) ? largest * (1.0f / 127.0f) : __uint_as_float(0x7FC00000u);
    }
}

}  // namespace ares_fp8

#define ARES_FP8_KERNELS(MODE)                                                                                           \
    extern "C" __global__ void __launch_bounds__(ares_fp8::NT, 1) ares_fp8_product_##MODE(                              \
        const uint8_t* w, const uint8_t* act, float* y, uint32_t n_in, uint32_t n_out, uint32_t n_batch, uint32_t group, \
        float factor) {                                                                                                  \
        ares_fp8::product<MODE>(w, act, y, n_in, n_out, n_batch, group, factor);                                        \
    }                                                                                                                    \
    ARES_KERNEL ares_fp8_quantize_##MODE(const float* x, uint8_t* out, uint32_t n_in, uint32_t n_batch) {               \
        if constexpr (MODE == 0) {                                                                                       \
            ares_fp8::quantize_i8(x, out, n_in, n_batch);                                                                \
        } else {                                                                                                         \
            ares_fp8::quantize<MODE>(x, out, n_in, n_batch);                                                             \
        }                                                                \
    }
ARES_FP8_KERNELS(0)
ARES_FP8_KERNELS(1)
ARES_FP8_KERNELS(2)
