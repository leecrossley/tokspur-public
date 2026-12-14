// Lossless planar weight pack v3 (tokspur-pack-v3) Metal 3.2 kernels.
// Each kernel uses its own operand precision and reduction order.
// Pack certification checks scales and FP16 weight conversion. The GPU reports invalid route indices and propagates nonfinite activations to the output checks.
#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include "simdgroup_gemm_m32.h"

using namespace metal;

constant uint planar_encoding [[function_constant(0)]]; // 7 (Q5_1), 8 (Q8_0), 12 (Q4_K), 13 (Q5_K)

// Extracted independently from the retained narrow-row prototype. Only the
// union kernels change channel rows per SIMD group; operands and the ascending
// reduction within each represented output retain their existing order.
#ifndef TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS
#define TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS 0
#endif
#if TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS != 0 && TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS != 1
#error TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS must be 0 or 1
#endif
constant uint planar_union_gate_rows = TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS ? 1u : 2u;
constant uint planar_union_down_rows = TOKSPUR_PRIVATE_VERIFY_NARROW_ROWS ? 2u : 4u;
static_assert(4u % planar_union_gate_rows == 0u && 4u % planar_union_down_rows == 0u, "union tiles must divide the four-row matrix alignment");

#ifndef TOKSPUR_PRIVATE_PLANAR_COLUMN32
#define TOKSPUR_PRIVATE_PLANAR_COLUMN32 0
#endif

#ifndef TOKSPUR_PRIVATE_PLANAR_GU_STAGE64
#define TOKSPUR_PRIVATE_PLANAR_GU_STAGE64 0
#endif
#if TOKSPUR_PRIVATE_PLANAR_GU_STAGE64 && !TOKSPUR_PRIVATE_PLANAR_COLUMN32
#error TOKSPUR_PRIVATE_PLANAR_GU_STAGE64 requires TOKSPUR_PRIVATE_PLANAR_COLUMN32
#endif

namespace planar_v3_detail {

struct PlanarUnionArgs {
    uint experts, selected, tokens, hidden;
    uint channels, reserved0, reserved1, reserved2;
};
static_assert(sizeof(PlanarUnionArgs) == 32, "planar union args ABI");

struct PlanarSmallMoeArgs {
    uint columns, rows, experts, selected;
    uint tokens, use_union, reserved0, reserved1;
    ulong planar_expert_bytes, qs_offset, qh_offset, sm_offset, dm_offset;
    ulong input_stride_bytes, output_stride_bytes;
};
static_assert(sizeof(PlanarSmallMoeArgs) == 88, "planar small MoE args ABI");

struct PlanarNaxMoeArgs {
    uint columns, rows, experts, selected;
    uint tokens, maximum_tasks, write_bf16_gathered, reserved0;
    ulong planar_expert_bytes, qs_offset, qh_offset, sm_offset, dm_offset;
    ulong input_stride_bytes, output_stride_bytes;
};
static_assert(sizeof(PlanarNaxMoeArgs) == 88, "planar NAX MoE args ABI");

static inline float sigmoid_f32(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + exp(-x)) : exp(x) / (1.0f + exp(x));
}

static inline uint route_index_v3(device const uint* ids, device const uint* map, uint expert, uint at,
                                  uint tokens, uint selected, device atomic_uint* error) {
    const uint rid = map[ulong(expert) * tokens + at];
    if (rid >= tokens * selected || ids[rid] != expert) {
        atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return UINT_MAX;
    }
    return rid;
}

static inline half4x4 decode16_planar_v3(device const uchar* exp_base, uint out_row, uint ci,
                                         uint blocks_per_row, ulong qs_offset, ulong qh_offset,
                                         ulong sm_offset, ulong dm_offset, bool live_col) {
    half4x4 result(0);
    if (!live_col) return result;

    if (planar_encoding == 12u || planar_encoding == 13u) {
        const uint sb = ci >> 4u;
        const ulong blk = ulong(out_row) * blocks_per_row + sb;
        const uint il16 = ci & 15u;
        const uint grp = il16 >> 1u;
        const uint pair = grp >> 1u;
        const uint shift = (grp & 1u) * 4u;
        const uint half32 = il16 & 1u;

        const half2 dm = reinterpret_cast<device const half2*>(exp_base + dm_offset)[blk];
        const float d = float(dm.x), dmin = float(dm.y);
        device const uchar* sm = exp_base + sm_offset + blk * 16ul;
        const float dl = d * float(sm[grp]);
        const float ml = dmin * float(sm[8u + grp]);

        const uint4 q4 = reinterpret_cast<device const uint4*>(exp_base + qs_offset + blk * 128ul)[pair * 2u + half32];
        const uint4 qh4 = (planar_encoding == 13u)
            ? reinterpret_cast<device const uint4*>(exp_base + qh_offset + blk * 32ul)[half32]
            : uint4(0u);

        #pragma unroll
        for (ushort w = 0; w < 4; ++w) {
            uchar4 qb = (as_type<uchar4>(q4[w]) >> uchar4(shift)) & uchar4(15u);
            if (planar_encoding == 13u) {
                qb |= ((as_type<uchar4>(qh4[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
            }
            result[w] = half4(float4(qb) * dl - ml);
        }
    } else if (planar_encoding == 7u) {
        const uint b_idx = ci >> 1u;
        const uint half32 = ci & 1u;
        const ulong blk = ulong(out_row) * blocks_per_row + b_idx;

        const half2 dm = reinterpret_cast<device const half2*>(exp_base + dm_offset)[blk];
        const float d = float(dm.x), m = float(dm.y);
        const uint4 q4 = reinterpret_cast<device const uint4*>(exp_base + qs_offset)[blk];
        const uint qh = reinterpret_cast<device const uint*>(exp_base + qh_offset)[blk] >> (half32 * 16u);
        const uint shift = half32 * 4u;

        #pragma unroll
        for (ushort w = 0; w < 4; ++w) {
            const uint qh4 = qh >> (uint(w) * 4u);
            const uchar4 hb = uchar4(qh4 & 1u, (qh4 >> 1u) & 1u, (qh4 >> 2u) & 1u, (qh4 >> 3u) & 1u) << uchar4(4u);
            const uchar4 qb = ((as_type<uchar4>(q4[w]) >> uchar4(shift)) & uchar4(15u)) | hb;
            result[w] = half4(float4(qb) * d + m);
        }
    } else if (planar_encoding == 8u) {
        const uint b_idx = ci >> 1u;
        const uint half32 = ci & 1u;
        const ulong blk = ulong(out_row) * blocks_per_row + b_idx;

        const half dh = reinterpret_cast<device const half*>(exp_base + dm_offset)[blk];
        const ushort abs_sc = as_type<ushort>(dh) & 0x7fffu;
        const uint4 q4 = reinterpret_cast<device const uint4*>(exp_base + qs_offset)[blk * 2ul + half32];
        if (abs_sc >= 0x0400u && abs_sc < 0x6000u) {
            result[0] = half4(as_type<char4>(q4.x)) * dh;
            result[1] = half4(as_type<char4>(q4.y)) * dh;
            result[2] = half4(as_type<char4>(q4.z)) * dh;
            result[3] = half4(as_type<char4>(q4.w)) * dh;
        } else if (abs_sc != 0u) {
            const float d = float(dh);
            #pragma unroll
            for (ushort w = 0; w < 4; ++w) {
                result[w] = half4(float4(as_type<char4>(q4[w])) * d);
            }
        }
    }
    return result;
}

#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
// Decode the current 32-input group for one output column per lane, sharing its stored scale and packed Q5_1 codes across both halves.
static inline void decode32_planar_v3(device const uchar* exp_base, uint out_row, uint group32,
    uint blocks_per_row, ulong qs_offset, ulong qh_offset, ulong sm_offset, ulong dm_offset,
    bool live_col, thread half4x4& lo, thread half4x4& hi) {
    lo = half4x4(0);
    hi = half4x4(0);
    if (!live_col) return;

    if (planar_encoding == 12u || planar_encoding == 13u) {
        const uint sb = group32 >> 3u;
        const ulong blk = ulong(out_row) * blocks_per_row + sb;
        const uint grp = group32 & 7u;
        const uint pair = grp >> 1u;
        const uint shift = (grp & 1u) * 4u;
        const half2 dm = reinterpret_cast<device const half2*>(exp_base + dm_offset)[blk];
        const float d = float(dm.x), dmin = float(dm.y);
        device const uchar* sm = exp_base + sm_offset + blk * 16ul;
        const float dl = d * float(sm[grp]);
        const float ml = dmin * float(sm[8u + grp]);
        device const uint4* qs = reinterpret_cast<device const uint4*>(exp_base + qs_offset + blk * 128ul);
        const uint4 qlo = qs[pair * 2u], qhi = qs[pair * 2u + 1u];
        device const uint4* qh = reinterpret_cast<device const uint4*>(exp_base + qh_offset + blk * 32ul);
        const uint4 hlo = planar_encoding == 13u ? qh[0] : uint4(0u);
        const uint4 hhi = planar_encoding == 13u ? qh[1] : uint4(0u);
        #pragma unroll
        for (ushort w = 0; w < 4; ++w) {
            uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(shift)) & uchar4(15u);
            uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(shift)) & uchar4(15u);
            if (planar_encoding == 13u) {
                q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
            }
            lo[w] = half4(float4(q0) * dl - ml);
            hi[w] = half4(float4(q1) * dl - ml);
        }
    } else if (planar_encoding == 7u) {
        const ulong blk = ulong(out_row) * blocks_per_row + group32;
        const half2 dm = reinterpret_cast<device const half2*>(exp_base + dm_offset)[blk];
        const float d = float(dm.x), m = float(dm.y);
        const uint4 q4 = reinterpret_cast<device const uint4*>(exp_base + qs_offset)[blk];
        const uint qh = reinterpret_cast<device const uint*>(exp_base + qh_offset)[blk];
        #pragma unroll
        for (ushort w = 0; w < 4; ++w) {
            const uint h0 = qh >> (uint(w) * 4u), h1 = qh >> (16u + uint(w) * 4u);
            const uchar4 b0 = uchar4(h0 & 1u, (h0 >> 1u) & 1u, (h0 >> 2u) & 1u, (h0 >> 3u) & 1u) << uchar4(4u);
            const uchar4 b1 = uchar4(h1 & 1u, (h1 >> 1u) & 1u, (h1 >> 2u) & 1u, (h1 >> 3u) & 1u) << uchar4(4u);
            const uchar4 q0 = (as_type<uchar4>(q4[w]) & uchar4(15u)) | b0;
            const uchar4 q1 = (as_type<uchar4>(q4[w]) >> uchar4(4u)) | b1;
            lo[w] = half4(float4(q0) * d + m);
            hi[w] = half4(float4(q1) * d + m);
        }
    } else if (planar_encoding == 8u) {
        const ulong blk = ulong(out_row) * blocks_per_row + group32;
        const half dh = reinterpret_cast<device const half*>(exp_base + dm_offset)[blk];
        const ushort abs_sc = as_type<ushort>(dh) & 0x7fffu;
        const uint4 q0 = reinterpret_cast<device const uint4*>(exp_base + qs_offset)[blk * 2ul];
        const uint4 q1 = reinterpret_cast<device const uint4*>(exp_base + qs_offset)[blk * 2ul + 1ul];
        if (abs_sc >= 0x0400u && abs_sc < 0x6000u) {
            #pragma unroll
            for (ushort w = 0; w < 4; ++w) {
                lo[w] = half4(as_type<char4>(q0[w])) * dh;
                hi[w] = half4(as_type<char4>(q1[w])) * dh;
            }
        } else if (abs_sc != 0u) {
            const float d = float(dh);
            #pragma unroll
            for (ushort w = 0; w < 4; ++w) {
                lo[w] = half4(float4(as_type<char4>(q0[w])) * d);
                hi[w] = half4(float4(as_type<char4>(q1[w])) * d);
            }
        }
    }
}
#endif

static inline void unpack_q4k_u8_pair_v3(uint2 q_u2, uint2 qh_u2, uint grp0, uint grp1,
                                         thread uchar4& q0_lo, thread uchar4& q0_hi,
                                         thread uchar4& q1_lo, thread uchar4& q1_hi) {
    const uchar4 b0 = as_type<uchar4>(q_u2.x);
    const uchar4 b1 = as_type<uchar4>(q_u2.y);
    q0_lo = b0 & uchar4(15u);
    q1_lo = b0 >> uchar4(4u);
    q0_hi = b1 & uchar4(15u);
    q1_hi = b1 >> uchar4(4u);
    if (planar_encoding == 13u) {
        const uchar4 h0 = as_type<uchar4>(qh_u2.x);
        const uchar4 h1 = as_type<uchar4>(qh_u2.y);
        q0_lo |= ((h0 >> uchar4(grp0)) & uchar4(1u)) << uchar4(4u);
        q1_lo |= ((h0 >> uchar4(grp1)) & uchar4(1u)) << uchar4(4u);
        q0_hi |= ((h1 >> uchar4(grp0)) & uchar4(1u)) << uchar4(4u);
        q1_hi |= ((h1 >> uchar4(grp1)) & uchar4(1u)) << uchar4(4u);
    }
}

static inline float dot8_u8_f32_v3(uchar4 q_lo, uchar4 q_hi, float4 x_lo, float4 x_hi) {
    float acc = 0.0f;
    acc += float(q_lo.x) * x_lo.x;
    acc += float(q_lo.y) * x_lo.y;
    acc += float(q_lo.z) * x_lo.z;
    acc += float(q_lo.w) * x_lo.w;
    acc += float(q_hi.x) * x_hi.x;
    acc += float(q_hi.y) * x_hi.y;
    acc += float(q_hi.z) * x_hi.z;
    acc += float(q_hi.w) * x_hi.w;
    return acc;
}

} // namespace planar_v3_detail

// Deduplicates up to 8 * 16 = 128 routes into U unique experts and writes indirect dispatch grids:
// Four SIMD groups times the selected channel rows per group form each grid tile.
// meta[0..2] = {gate_tiles, U, 1}, meta[3..5] = {down_tiles, U, 1}, meta[6] = U.
kernel void planar_moe_build_union_m8(device const uint* indices [[buffer(0)]],
                                      device uint* meta [[buffer(1)]],
                                      constant planar_v3_detail::PlanarUnionArgs& a [[buffer(2)]],
                                      device atomic_uint* error [[buffer(7)]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    if (tid >= 32u) return;
    if (!a.experts || a.experts > 512u || a.experts % 2u != 0u ||
        !a.selected || a.selected > 16u || a.selected > a.experts ||
        !a.tokens || a.tokens > 8u || !a.hidden || !a.channels) {
        if (!lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        if (lane < 8u) meta[lane] = 0u;
        return;
    }

    const uint total = a.tokens * a.selected;
    uint any_oob = 0u;
    for (uint flat = lane; flat < total; flat += 32u) {
        if (indices[flat] >= a.experts) any_oob = 1u;
    }
    if (simd_or(any_oob) != 0u) {
        if (!lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        if (lane < 8u) meta[lane] = 0u;
        return;
    }

    device uint* u_experts = meta + 8u;
    device uint* u_counts = meta + 136u;
    device uint* u_tokens = meta + 264u;
    device uint* u_routes = meta + 1288u;

    const uint m_cap = (a.tokens <= 4u) ? 4u : 8u;
    uint U = 0u;
    // One mask per expert per 32 routes. Only the experts present in this
    // batch are read. Atomic clears may coincide when several lanes share one.
    threadgroup atomic_uint occurrences[512][4];
    const uint blocks = (total + 31u) / 32u;
    const uint lane_bit = 1u << lane;
    for (uint flat = lane; flat < total; flat += 32u) {
        const uint expert = indices[flat];
        for (uint block = 0; block < blocks; ++block)
            atomic_store_explicit(&occurrences[expert][block], 0u, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint flat = lane; flat < total; flat += 32u)
        atomic_fetch_or_explicit(&occurrences[indices[flat]][flat / 32u], lane_bit, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint block = 0; block < blocks; ++block) {
        const uint flat = 32u * block + lane;
        const bool live = flat < total;
        const uint expert = live ? indices[flat] : 0u;
        uint rank = 0;
        if (live) {
            for (uint before = 0; before < block; ++before)
                rank += popcount(atomic_load_explicit(&occurrences[expert][before], memory_order_relaxed));
            const uint peers = atomic_load_explicit(&occurrences[expert][block], memory_order_relaxed);
            rank += popcount(peers & (lane_bit - 1u));
        }
        // The first occurrence and every m_cap-th repeat each start a new
        // record. Compact leaders in flat-route order, including overflow records.
        const uint leader = uint(live && rank % m_cap == 0u);
        const uint record = U + simd_prefix_exclusive_sum(leader);
        U += simd_sum(leader);
        if (!leader) continue;

        uint count = 0;
        for (uint b = block; b < blocks && count < m_cap; ++b) {
            uint mask = atomic_load_explicit(&occurrences[expert][b], memory_order_relaxed);
            if (b == block) mask &= ~(lane_bit - 1u);
            while (mask && count < m_cap) {
                const uint source = b * 32u + ctz(mask);
                u_tokens[record * 8u + count] = source / a.selected;
                u_routes[record * 8u + count] = source;
                ++count;
                mask &= mask - 1u;
            }
        }
        u_experts[record] = expert;
        u_counts[record] = count;
        // Preserve the original metadata in inactive slots, too.
        for (uint k = count; k < 8u; ++k) {
            u_tokens[record * 8u + k] = flat / a.selected;
            u_routes[record * 8u + k] = flat;
        }
    }
    if (!lane) {
        meta[0] = (a.hidden + 4u * planar_union_gate_rows - 1u) / (4u * planar_union_gate_rows);
        meta[1] = U;
        meta[2] = 1u;
        meta[3] = (a.channels + 4u * planar_union_down_rows - 1u) / (4u * planar_union_down_rows);
        meta[4] = U;
        meta[5] = 1u;
        meta[6] = U;
        meta[7] = 0u;
    }
}

// Deduplicates up to 16 * 16 = 256 routes into U <= 256 4-route records (8-slot stride) and writes indirect dispatch grids.
kernel void planar_moe_build_union_m16(device const uint* indices [[buffer(0)]],
                                       device uint* meta [[buffer(1)]],
                                       constant planar_v3_detail::PlanarUnionArgs& a [[buffer(2)]],
                                       device atomic_uint* error [[buffer(7)]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
    if (tid >= 32u) return;
    if (!a.experts || a.experts > 512u || a.experts % 2u != 0u ||
        !a.selected || a.selected > 16u || a.selected > a.experts ||
        !a.tokens || a.tokens > 16u || !a.hidden || !a.channels) {
        if (!lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        if (lane < 8u) meta[lane] = 0u;
        return;
    }

    const uint total = a.tokens * a.selected;
    uint any_oob = 0u;
    for (uint flat = lane; flat < total; flat += 32u) {
        if (indices[flat] >= a.experts) any_oob = 1u;
    }
    if (simd_or(any_oob) != 0u) {
        if (!lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        if (lane < 8u) meta[lane] = 0u;
        return;
    }

    device uint* u_experts = meta + 8u;
    device uint* u_counts = meta + 264u;
    device uint* u_tokens = meta + 520u;
    device uint* u_routes = meta + 2568u;

    const uint m_cap = 4u;
    uint U = 0u;
    threadgroup atomic_uint occurrences[512][8];
    const uint blocks = (total + 31u) / 32u;
    const uint lane_bit = 1u << lane;
    for (uint flat = lane; flat < total; flat += 32u) {
        const uint expert = indices[flat];
        for (uint block = 0; block < blocks; ++block)
            atomic_store_explicit(&occurrences[expert][block], 0u, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint flat = lane; flat < total; flat += 32u)
        atomic_fetch_or_explicit(&occurrences[indices[flat]][flat / 32u], lane_bit, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint block = 0; block < blocks; ++block) {
        const uint flat = 32u * block + lane;
        const bool live = flat < total;
        const uint expert = live ? indices[flat] : 0u;
        uint rank = 0;
        if (live) {
            for (uint before = 0; before < block; ++before)
                rank += popcount(atomic_load_explicit(&occurrences[expert][before], memory_order_relaxed));
            const uint peers = atomic_load_explicit(&occurrences[expert][block], memory_order_relaxed);
            rank += popcount(peers & (lane_bit - 1u));
        }
        const uint leader = uint(live && rank % m_cap == 0u);
        const uint record = U + simd_prefix_exclusive_sum(leader);
        U += simd_sum(leader);
        if (!leader) continue;

        uint count = 0;
        for (uint b = block; b < blocks && count < m_cap; ++b) {
            uint mask = atomic_load_explicit(&occurrences[expert][b], memory_order_relaxed);
            if (b == block) mask &= ~(lane_bit - 1u);
            while (mask && count < m_cap) {
                const uint source = b * 32u + ctz(mask);
                u_tokens[record * 8u + count] = source / a.selected;
                u_routes[record * 8u + count] = source;
                ++count;
                mask &= mask - 1u;
            }
        }
        u_experts[record] = expert;
        u_counts[record] = count;
        for (uint k = count; k < 8u; ++k) {
            u_tokens[record * 8u + k] = flat / a.selected;
            u_routes[record * 8u + k] = flat;
        }
    }
    if (!lane) {
        meta[0] = (a.hidden + 4u * planar_union_gate_rows - 1u) / (4u * planar_union_gate_rows);
        meta[1] = U;
        meta[2] = 1u;
        meta[3] = (a.channels + 4u * planar_union_down_rows - 1u) / (4u * planar_union_down_rows);
        meta[4] = U;
        meta[5] = 1u;
        meta[6] = U;
        meta[7] = 0u;
    }
}

// Dedicated m = 1 direct co-located gate + up + SwiGLU kernel (zero threadgroup SRAM, zero barriers,
// 1 output hidden row = 2 gate/up rows per simdgroup, 4 output rows per 128-thread group).
kernel void planar_moe_gate_up_swiglu_m1(device const uchar* pair_lo [[buffer(0)]],
                                         device const uchar* pair_hi [[buffer(1)]],
                                         device const float* input [[buffer(2)]],
                                         device float* expert_hidden [[buffer(3)]],
                                         device const uint* indices [[buffer(4)]],
                                         constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(5)]],
                                         device atomic_uint* error [[buffer(7)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    if (a.tokens != 1u || a.use_union != 0u || !a.selected || a.selected > 16u ||
        !a.experts || a.experts > 512u || a.experts % 2u != 0u ||
        !a.columns || a.columns % block_cols != 0u || !a.rows || a.rows % 4u != 0u ||
        a.input_stride_bytes % 4u != 0u || a.output_stride_bytes % 4u != 0u) {
        if (!tid && !group.x && !group.y) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    constexpr ushort kRows = 2;
    const uint first_row = (group.x * 4u + uint(sg)) * uint(kRows);
    if (group.y >= a.selected || first_row >= a.rows) return;
    const uint active_rows = min(uint(kRows), a.rows - first_row);

    const uint expert = indices[group.y];
    if (expert >= a.experts) {
        if (!lane) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            device float* out = reinterpret_cast<device float*>(
                reinterpret_cast<device uchar*>(expert_hidden) + ulong(group.y) * a.output_stride_bytes);
            for (uint r = 0u; r < active_rows; ++r) out[first_row + r] = 0.0f;
        }
        return;
    }

    const uint half_experts = a.experts >> 1u;
    device const uchar* half_base = (expert < half_experts) ? pair_lo : pair_hi;
    const uint local_e = (expert < half_experts) ? expert : (expert - half_experts);
    device const uchar* gate_exp = half_base + ulong(2u * local_e) * a.planar_expert_bytes;
    device const uchar* up_exp = gate_exp + a.planar_expert_bytes;

    const uint blocks_per_row = a.columns / block_cols;

    float sum_g[kRows] = {0.0f};
    float sum_u[kRows] = {0.0f};

    if (planar_encoding == 12u || planar_encoding == 13u) {
        const ushort ix = lane >> 4u;
        const ushort sub16 = lane & 15u;
        const ushort pair = sub16 >> 2u;
        const ushort ir = sub16 & 3u;
        const uint grp0 = uint(pair) * 2u;
        const uint grp1 = grp0 + 1u;

        for (uint sb0 = 0u; sb0 < blocks_per_row; sb0 += 2u) {
            const uint sblocks = min(2u, blocks_per_row - sb0);
            if (ix < sblocks) {
                const uint col_base0 = (sb0 + uint(ix)) * 256u + uint(pair) * 64u + uint(ir) * 8u;
                const float4 x0_lo = float4(*reinterpret_cast<device const packed_float4*>(input + col_base0));
                const float4 x0_hi = float4(*reinterpret_cast<device const packed_float4*>(input + col_base0 + 4u));
                const float4 x1_lo = float4(*reinterpret_cast<device const packed_float4*>(input + col_base0 + 32u));
                const float4 x1_hi = float4(*reinterpret_cast<device const packed_float4*>(input + col_base0 + 36u));

                const float sum_x0 = (x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w) + (x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w);
                const float sum_x1 = (x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w) + (x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w);
                const float x0[8] = {x0_lo.x, x0_lo.y, x0_lo.z, x0_lo.w, x0_hi.x, x0_hi.y, x0_hi.z, x0_hi.w};
                const float x1[8] = {x1_lo.x, x1_lo.y, x1_lo.z, x1_lo.w, x1_hi.x, x1_hi.y, x1_hi.z, x1_hi.w};

                #pragma unroll
                for (ushort r = 0; r < kRows; ++r) {
                    if (r < active_rows) {
                        const ulong blk_base = ulong(first_row + uint(r)) * blocks_per_row + sb0;
                        const ulong blk = blk_base + uint(ix);

                        const half2 gdm = reinterpret_cast<device const half2*>(gate_exp + a.dm_offset)[blk];
                        const half2 udm = reinterpret_cast<device const half2*>(up_exp + a.dm_offset)[blk];
                        const float gd = float(gdm.x), gm = float(gdm.y);
                        const float ud = float(udm.x), um = float(udm.y);

                        const ushort gsc01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul)[pair];
                        const ushort gmn01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul + 8ul)[pair];
                        const ushort usc01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul)[pair];
                        const ushort umn01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul + 8ul)[pair];

                        const uint2 gq_u2 = reinterpret_cast<device const uint2*>(gate_exp + a.qs_offset + blk_base * 128ul)[lane];
                        const uint2 uq_u2 = reinterpret_cast<device const uint2*>(up_exp + a.qs_offset + blk_base * 128ul)[lane];
                        const uint2 gqh_u2 = (planar_encoding == 13u)
                            ? reinterpret_cast<device const uint2*>(gate_exp + a.qh_offset + blk * 32ul)[ir]
                            : uint2(0u);
                        const uint2 uqh_u2 = (planar_encoding == 13u)
                            ? reinterpret_cast<device const uint2*>(up_exp + a.qh_offset + blk * 32ul)[ir]
                            : uint2(0u);

                        float g_dot0 = 0.0f, g_dot1 = 0.0f;
                        float u_dot0 = 0.0f, u_dot1 = 0.0f;
                        #pragma unroll
                        for (ushort w = 0; w < 2; ++w) {
                            const uint gqw = gq_u2[w];
                            const uint uqw = uq_u2[w];
                            const uint ghw = gqh_u2[w];
                            const uint uhw = uqh_u2[w];
                            #pragma unroll
                            for (ushort b = 0; b < 4; ++b) {
                                const ushort idx = w * 4u + b;
                                const uint gb = (gqw >> (8u * b)) & 0xffu;
                                const uint ub = (uqw >> (8u * b)) & 0xffu;
                                uint gq0 = gb & 15u, gq1 = gb >> 4u;
                                uint uq0 = ub & 15u, uq1 = ub >> 4u;
                                if (planar_encoding == 13u) {
                                    const uint ghb = (ghw >> (8u * b)) & 0xffu;
                                    const uint uhb = (uhw >> (8u * b)) & 0xffu;
                                    gq0 |= ((ghb >> grp0) & 1u) << 4u;
                                    gq1 |= ((ghb >> grp1) & 1u) << 4u;
                                    uq0 |= ((uhb >> grp0) & 1u) << 4u;
                                    uq1 |= ((uhb >> grp1) & 1u) << 4u;
                                }
                                g_dot0 += float(gq0) * x0[idx];
                                g_dot1 += float(gq1) * x1[idx];
                                u_dot0 += float(uq0) * x0[idx];
                                u_dot1 += float(uq1) * x1[idx];
                            }
                        }
                        sum_g[r] += (gd * float(gsc01 & 0xffu) * g_dot0 - gm * float(gmn01 & 0xffu) * sum_x0) +
                                    (gd * float(gsc01 >> 8u) * g_dot1 - gm * float(gmn01 >> 8u) * sum_x1);
                        sum_u[r] += (ud * float(usc01 & 0xffu) * u_dot0 - um * float(umn01 & 0xffu) * sum_x0) +
                                    (ud * float(usc01 >> 8u) * u_dot1 - um * float(umn01 >> 8u) * sum_x1);
                    }
                }
            }
        }
    } else if (planar_encoding == 8u) {
        const ushort ib4 = lane >> 3u;
        uint k_blk = 0u;
        for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
            const float4 x4 = float4(reinterpret_cast<device const packed_float4*>(input + k_blk * 32u)[lane]);
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                if (r < active_rows) {
                    const ulong blk_base = ulong(first_row + uint(r)) * blocks_per_row + k_blk;
                    const ulong blk_lane = blk_base + uint(ib4);
                    const half gd_h = reinterpret_cast<device const half*>(gate_exp + a.dm_offset)[blk_lane];
                    const half ud_h = reinterpret_cast<device const half*>(up_exp + a.dm_offset)[blk_lane];
                    const float gd_f = float(gd_h), ud_f = float(ud_h);
                    const char4 gq4 = reinterpret_cast<device const char4*>(gate_exp + a.qs_offset + blk_base * 32ul)[lane];
                    const char4 uq4 = reinterpret_cast<device const char4*>(up_exp + a.qs_offset + blk_base * 32ul)[lane];
                    sum_g[r] += dot(float4(gq4) * gd_f, x4);
                    sum_u[r] += dot(float4(uq4) * ud_f, x4);
                }
            }
        }
        for (; k_blk < blocks_per_row; ++k_blk) {
            const float xv = input[k_blk * 32u + lane];
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                if (r < active_rows) {
                    const ulong blk = ulong(first_row + uint(r)) * blocks_per_row + k_blk;
                    const half gd_h = reinterpret_cast<device const half*>(gate_exp + a.dm_offset)[blk];
                    const half ud_h = reinterpret_cast<device const half*>(up_exp + a.dm_offset)[blk];
                    const float gd_f = float(gd_h), ud_f = float(ud_h);
                    const char gq = reinterpret_cast<device const char*>(gate_exp + a.qs_offset + blk * 32ul)[lane];
                    const char uq = reinterpret_cast<device const char*>(up_exp + a.qs_offset + blk * 32ul)[lane];
                    sum_g[r] += (float(gq) * gd_f) * xv;
                    sum_u[r] += (float(uq) * ud_f) * xv;
                }
            }
        }
    }

    device float* out = reinterpret_cast<device float*>(
        reinterpret_cast<device uchar*>(expert_hidden) + ulong(group.y) * a.output_stride_bytes);
    #pragma unroll
    for (ushort r = 0; r < kRows; ++r) {
        const float g_tot = simd_sum(sum_g[r]);
        const float u_tot = simd_sum(sum_u[r]);
        if (r < active_rows && !lane) {
            out[first_row + r] = (g_tot * planar_v3_detail::sigmoid_f32(g_tot)) * u_tot;
        }
    }
}

namespace planar_v3_detail {

template <ushort MCap, ushort MaxTokens = MCap, uint MaxRecords = 128u>
static inline void planar_moe_gate_up_swiglu_union_impl(
    device const uchar* pair_lo,
    device const uchar* pair_hi,
    device const float* input,
    device float* expert_hidden,
    device const uint* meta,
    constant PlanarSmallMoeArgs& a,
    device atomic_uint* error,
    uint2 group,
    ushort sg,
    ushort lane,
    ushort tid
) {
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    if (!a.tokens || a.tokens > MaxTokens || !a.selected || a.selected > 16u || !a.experts || a.experts > 512u ||
        a.experts % 2u != 0u || !a.columns || a.columns % block_cols != 0u || !a.rows || a.rows % 4u != 0u ||
        a.use_union != 1u || a.input_stride_bytes % 4u != 0u || a.output_stride_bytes % 4u != 0u) {
        if (!tid && !group.x && !group.y) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint U = meta[6];
    if (group.y >= U || U > MaxRecords) return;
    const uint expert = meta[8u + group.y];
    const uint n = meta[8u + MaxRecords + group.y];
    if (expert >= a.experts || n == 0u || n > min(uint(MaxTokens), 8u)) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    device const uint* tok_meta = meta + 8u + 2u * MaxRecords + group.y * 8u;
    device const uint* flat_meta = meta + 8u + 10u * MaxRecords + group.y * 8u;
    for (uint k = 0u; k < n; ++k) {
        if (tok_meta[k] >= a.tokens || flat_meta[k] >= a.tokens * a.selected) {
            if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            return;
        }
    }

    constexpr ushort kRows = planar_union_gate_rows;
    const uint first_row = (group.x * 4u + uint(sg)) * uint(kRows);
    const bool sg_live = first_row < a.rows;
    const uint active_rows = sg_live ? uint(kRows) : 0u;

    const uint half_experts = a.experts >> 1u;
    device const uchar* half_base = (expert < half_experts) ? pair_lo : pair_hi;
    const uint local_e = (expert < half_experts) ? expert : (expert - half_experts);
    device const uchar* gate_exp = half_base + ulong(2u * local_e) * a.planar_expert_bytes;
    device const uchar* up_exp = gate_exp + a.planar_expert_bytes;

    const uint blocks_per_row = a.columns / block_cols;
    const ulong in_stride_f32 = a.input_stride_bytes / sizeof(float);

    if (MCap == 1u || n == 1u) {
        float sum_g0[kRows] = {0.0f};
        float sum_u0[kRows] = {0.0f};
        const uint tok0 = tok_meta[0];
        const uint flat0 = flat_meta[0];
        if (sg_live) {
            device const float* x_src = input + ulong(tok0) * in_stride_f32;
            if (planar_encoding == 12u || planar_encoding == 13u) {
                const ushort ix = lane >> 4u;
                const ushort sub16 = lane & 15u;
                const ushort pair = sub16 >> 2u;
                const ushort ir = sub16 & 3u;
                const uint grp0 = uint(pair) * 2u;
                const uint grp1 = grp0 + 1u;

                for (uint sb0 = 0u; sb0 < blocks_per_row; sb0 += 2u) {
                    const uint sblocks = min(2u, blocks_per_row - sb0);
                    if (ix < sblocks) {
                        const uint col_base0 = (sb0 + uint(ix)) * 256u + uint(pair) * 64u + uint(ir) * 8u;
                        const float4 x0_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0));
                        const float4 x0_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0 + 4u));
                        const float4 x1_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0 + 32u));
                        const float4 x1_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0 + 36u));
                        const float sum_x0 = (x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w) + (x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w);
                        const float sum_x1 = (x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w) + (x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w);

                        #pragma unroll
                        for (ushort r = 0; r < kRows; ++r) {
                            if (r < active_rows) {
                                const uint prow = first_row + uint(r);
                                const ulong blk_base = ulong(prow) * blocks_per_row + sb0;
                                const ulong blk = blk_base + uint(ix);

                                const half2 gdm = reinterpret_cast<device const half2*>(gate_exp + a.dm_offset)[blk];
                                const half2 udm = reinterpret_cast<device const half2*>(up_exp + a.dm_offset)[blk];
                                const float gd_f = float(gdm.x), gm_f = float(gdm.y);
                                const float ud_f = float(udm.x), um_f = float(udm.y);

                                const ushort gsc01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul)[pair];
                                const ushort gmn01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul + 8ul)[pair];
                                const ushort usc01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul)[pair];
                                const ushort umn01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul + 8ul)[pair];

                                const uint2 gq_u2 = reinterpret_cast<device const uint2*>(gate_exp + a.qs_offset + blk_base * 128ul)[lane];
                                const uint2 uq_u2 = reinterpret_cast<device const uint2*>(up_exp + a.qs_offset + blk_base * 128ul)[lane];
                                const uint2 gqh_u2 = (planar_encoding == 13u)
                                    ? reinterpret_cast<device const uint2*>(gate_exp + a.qh_offset + blk * 32ul)[ir]
                                    : uint2(0u);
                                const uint2 uqh_u2 = (planar_encoding == 13u)
                                    ? reinterpret_cast<device const uint2*>(up_exp + a.qh_offset + blk * 32ul)[ir]
                                    : uint2(0u);

                                uchar4 gq0_lo, gq0_hi, gq1_lo, gq1_hi;
                                uchar4 uq0_lo, uq0_hi, uq1_lo, uq1_hi;
                                unpack_q4k_u8_pair_v3(gq_u2, gqh_u2, grp0, grp1, gq0_lo, gq0_hi, gq1_lo, gq1_hi);
                                unpack_q4k_u8_pair_v3(uq_u2, uqh_u2, grp0, grp1, uq0_lo, uq0_hi, uq1_lo, uq1_hi);
                                const float g_dot0 = dot8_u8_f32_v3(gq0_lo, gq0_hi, x0_lo, x0_hi);
                                const float g_dot1 = dot8_u8_f32_v3(gq1_lo, gq1_hi, x1_lo, x1_hi);
                                const float u_dot0 = dot8_u8_f32_v3(uq0_lo, uq0_hi, x0_lo, x0_hi);
                                const float u_dot1 = dot8_u8_f32_v3(uq1_lo, uq1_hi, x1_lo, x1_hi);
                                sum_g0[r] += (gd_f * float(gsc01 & 0xffu) * g_dot0 - gm_f * float(gmn01 & 0xffu) * sum_x0) +
                                             (gd_f * float(gsc01 >> 8u) * g_dot1 - gm_f * float(gmn01 >> 8u) * sum_x1);
                                sum_u0[r] += (ud_f * float(usc01 & 0xffu) * u_dot0 - um_f * float(umn01 & 0xffu) * sum_x0) +
                                             (ud_f * float(usc01 >> 8u) * u_dot1 - um_f * float(umn01 >> 8u) * sum_x1);
                            }
                        }
                    }
                }
            } else if (planar_encoding == 8u) {
                const ushort ib4 = lane >> 3u;
                uint k_blk = 0u;
                for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
                    const float4 x4 = float4(reinterpret_cast<device const packed_float4*>(x_src + k_blk * 32u)[lane]);
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                            const ulong blk_lane = blk_base + uint(ib4);
                            const half gd_h = reinterpret_cast<device const half*>(gate_exp + a.dm_offset)[blk_lane];
                            const half ud_h = reinterpret_cast<device const half*>(up_exp + a.dm_offset)[blk_lane];
                            const float gd_f = float(gd_h), ud_f = float(ud_h);
                            const char4 gq4 = reinterpret_cast<device const char4*>(gate_exp + a.qs_offset + blk_base * 32ul)[lane];
                            const char4 uq4 = reinterpret_cast<device const char4*>(up_exp + a.qs_offset + blk_base * 32ul)[lane];
                            sum_g0[r] += dot(float4(gq4) * gd_f, x4);
                            sum_u0[r] += dot(float4(uq4) * ud_f, x4);
                        }
                    }
                }
                for (; k_blk < blocks_per_row; ++k_blk) {
                    const float xv = x_src[k_blk * 32u + lane];
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk = ulong(prow) * blocks_per_row + k_blk;
                            const half gd_h = reinterpret_cast<device const half*>(gate_exp + a.dm_offset)[blk];
                            const half ud_h = reinterpret_cast<device const half*>(up_exp + a.dm_offset)[blk];
                            const float gd_f = float(gd_h), ud_f = float(ud_h);
                            const char gq = reinterpret_cast<device const char*>(gate_exp + a.qs_offset + blk * 32ul)[lane];
                            const char uq = reinterpret_cast<device const char*>(up_exp + a.qs_offset + blk * 32ul)[lane];
                            sum_g0[r] += (float(gq) * gd_f) * xv;
                            sum_u0[r] += (float(uq) * ud_f) * xv;
                        }
                    }
                }
            }
            device float* out = reinterpret_cast<device float*>(
                reinterpret_cast<device uchar*>(expert_hidden) + ulong(flat0) * a.output_stride_bytes);
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                const float g_tot = simd_sum(sum_g0[r]);
                const float u_tot = simd_sum(sum_u0[r]);
                if (r < active_rows && !lane) {
                    out[first_row + r] = (g_tot * sigmoid_f32(g_tot)) * u_tot;
                }
            }
        }
        return;
    }

    for (ushort m_base = 0; m_base < ushort(n); m_base += MCap) {
        const ushort m_cnt = min(MCap, ushort(ushort(n) - m_base));
        uint t_idx[MCap], f_idx[MCap];
        #pragma unroll
        for (ushort m = 0; m < MCap; ++m) {
            const ushort idx = (m < m_cnt) ? (m_base + m) : m_base;
            t_idx[m] = tok_meta[idx];
            f_idx[m] = flat_meta[idx];
        }

        if (sg_live) {
            float sum_g[MCap][kRows] = {{0.0f}};
            float sum_u[MCap][kRows] = {{0.0f}};
            if (planar_encoding == 12u || planar_encoding == 13u) {
                const ushort ix = lane >> 4u;
                const ushort sub16 = lane & 15u;
                const ushort pair = sub16 >> 2u;
                const ushort ir = sub16 & 3u;
                const uint grp0 = uint(pair) * 2u;
                const uint grp1 = grp0 + 1u;

                for (uint sb0 = 0u; sb0 < blocks_per_row; sb0 += 2u) {
                    const uint sblocks = min(2u, blocks_per_row - sb0);
                    if (ix < sblocks) {
                        float g_dl0[kRows], g_dl1[kRows], g_ml0[kRows], g_ml1[kRows];
                        float u_dl0[kRows], u_dl1[kRows], u_ml0[kRows], u_ml1[kRows];
                        uchar4 gq0_lo[kRows], gq0_hi[kRows], gq1_lo[kRows], gq1_hi[kRows];
                        uchar4 uq0_lo[kRows], uq0_hi[kRows], uq1_lo[kRows], uq1_hi[kRows];

                        #pragma unroll
                        for (ushort r = 0; r < kRows; ++r) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + sb0;
                            const ulong blk = blk_base + uint(ix);

                            const half2 gdm = reinterpret_cast<device const half2*>(gate_exp + a.dm_offset)[blk];
                            const half2 udm = reinterpret_cast<device const half2*>(up_exp + a.dm_offset)[blk];
                            const float gd_f = float(gdm.x), gm_f = float(gdm.y);
                            const float ud_f = float(udm.x), um_f = float(udm.y);

                            const ushort gsc01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul)[pair];
                            const ushort gmn01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul + 8ul)[pair];
                            const ushort usc01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul)[pair];
                            const ushort umn01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul + 8ul)[pair];

                            g_dl0[r] = gd_f * float(gsc01 & 0xffu);
                            g_dl1[r] = gd_f * float(gsc01 >> 8u);
                            g_ml0[r] = gm_f * float(gmn01 & 0xffu);
                            g_ml1[r] = gm_f * float(gmn01 >> 8u);
                            u_dl0[r] = ud_f * float(usc01 & 0xffu);
                            u_dl1[r] = ud_f * float(usc01 >> 8u);
                            u_ml0[r] = um_f * float(umn01 & 0xffu);
                            u_ml1[r] = um_f * float(umn01 >> 8u);

                            const uint2 gq_u2 = reinterpret_cast<device const uint2*>(gate_exp + a.qs_offset + blk_base * 128ul)[lane];
                            const uint2 uq_u2 = reinterpret_cast<device const uint2*>(up_exp + a.qs_offset + blk_base * 128ul)[lane];
                            const uint2 gqh_u2 = (planar_encoding == 13u)
                                ? reinterpret_cast<device const uint2*>(gate_exp + a.qh_offset + blk * 32ul)[ir]
                                : uint2(0u);
                            const uint2 uqh_u2 = (planar_encoding == 13u)
                                ? reinterpret_cast<device const uint2*>(up_exp + a.qh_offset + blk * 32ul)[ir]
                                : uint2(0u);
                            unpack_q4k_u8_pair_v3(gq_u2, gqh_u2, grp0, grp1, gq0_lo[r], gq0_hi[r], gq1_lo[r], gq1_hi[r]);
                            unpack_q4k_u8_pair_v3(uq_u2, uqh_u2, grp0, grp1, uq0_lo[r], uq0_hi[r], uq1_lo[r], uq1_hi[r]);
                        }

                        const uint col_base0 = (sb0 + uint(ix)) * 256u + uint(pair) * 64u + uint(ir) * 8u;
                        #pragma unroll
                        for (ushort m = 0; m < MCap; ++m) {
                            if (m < m_cnt) {
                                device const float* x_src = input + ulong(t_idx[m]) * in_stride_f32 + col_base0;
                                const float4 x0_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src));
                                const float4 x0_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + 4u));
                                const float4 x1_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src + 32u));
                                const float4 x1_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + 36u));
                                const float sum_x0 = (x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w) + (x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w);
                                const float sum_x1 = (x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w) + (x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w);
                                #pragma unroll
                                for (ushort r = 0; r < kRows; ++r) {
                                    if (r < active_rows) {
                                        const float g_dot0 = dot8_u8_f32_v3(gq0_lo[r], gq0_hi[r], x0_lo, x0_hi);
                                        const float g_dot1 = dot8_u8_f32_v3(gq1_lo[r], gq1_hi[r], x1_lo, x1_hi);
                                        const float u_dot0 = dot8_u8_f32_v3(uq0_lo[r], uq0_hi[r], x0_lo, x0_hi);
                                        const float u_dot1 = dot8_u8_f32_v3(uq1_lo[r], uq1_hi[r], x1_lo, x1_hi);
                                        sum_g[m][r] += (g_dl0[r] * g_dot0 - g_ml0[r] * sum_x0) + (g_dl1[r] * g_dot1 - g_ml1[r] * sum_x1);
                                        sum_u[m][r] += (u_dl0[r] * u_dot0 - u_ml0[r] * sum_x0) + (u_dl1[r] * u_dot1 - u_ml1[r] * sum_x1);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (planar_encoding == 8u) {
                uint k_blk = 0u;
                const ushort ib4 = lane >> 3u;
                for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
                    const uint b_cur = k_blk + uint(ib4);
                    float4 gw4[kRows], uw4[kRows];
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        const uint prow = first_row + uint(r);
                        const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                        const ulong blk_lane = ulong(prow) * blocks_per_row + b_cur;
                        const half gd_h = reinterpret_cast<device const half*>(gate_exp + a.dm_offset)[blk_lane];
                        const half ud_h = reinterpret_cast<device const half*>(up_exp + a.dm_offset)[blk_lane];
                        const float gd_f = float(gd_h), ud_f = float(ud_h);
                        const char4 gq4 = reinterpret_cast<device const char4*>(gate_exp + a.qs_offset + blk_base * 32ul)[lane];
                        const char4 uq4 = reinterpret_cast<device const char4*>(up_exp + a.qs_offset + blk_base * 32ul)[lane];
                        gw4[r] = float4(gq4) * gd_f;
                        uw4[r] = float4(uq4) * ud_f;
                    }
                    #pragma unroll
                    for (ushort m = 0; m < MCap; ++m) {
                        if (m < m_cnt) {
                            device const float* x_src = input + ulong(t_idx[m]) * in_stride_f32;
                            const float4 x4 = float4(reinterpret_cast<device const packed_float4*>(x_src + k_blk * 32u)[lane]);
                            #pragma unroll
                            for (ushort r = 0; r < kRows; ++r) {
                                if (r < active_rows) {
                                    sum_g[m][r] += dot(gw4[r], x4);
                                    sum_u[m][r] += dot(uw4[r], x4);
                                }
                            }
                        }
                    }
                }
                for (; k_blk < blocks_per_row; ++k_blk) {
                    float gw[kRows], uw[kRows];
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        const uint prow = first_row + uint(r);
                        const ulong blk = ulong(prow) * blocks_per_row + k_blk;
                        const half gd_h = reinterpret_cast<device const half*>(gate_exp + a.dm_offset)[blk];
                        const half ud_h = reinterpret_cast<device const half*>(up_exp + a.dm_offset)[blk];
                        const float gd_f = float(gd_h), ud_f = float(ud_h);
                        const char gq = reinterpret_cast<device const char*>(gate_exp + a.qs_offset + blk * 32ul)[lane];
                        const char uq = reinterpret_cast<device const char*>(up_exp + a.qs_offset + blk * 32ul)[lane];
                        gw[r] = float(gq) * gd_f;
                        uw[r] = float(uq) * ud_f;
                    }
                    #pragma unroll
                    for (ushort m = 0; m < MCap; ++m) {
                        if (m < m_cnt) {
                            device const float* x_src = input + ulong(t_idx[m]) * in_stride_f32;
                            const float xv = x_src[k_blk * 32u + lane];
                            #pragma unroll
                            for (ushort r = 0; r < kRows; ++r) {
                                if (r < active_rows) {
                                    sum_g[m][r] += gw[r] * xv;
                                    sum_u[m][r] += uw[r] * xv;
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (ushort m = 0; m < MCap; ++m) {
                if (m < m_cnt) {
                    device float* out = reinterpret_cast<device float*>(
                        reinterpret_cast<device uchar*>(expert_hidden) + ulong(f_idx[m]) * a.output_stride_bytes);
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        const float g_tot = simd_sum(sum_g[m][r]);
                        const float u_tot = simd_sum(sum_u[m][r]);
                        if (r < active_rows && !lane) {
                            out[first_row + r] = (g_tot * sigmoid_f32(g_tot)) * u_tot;
                        }
                    }
                }
            }
        }
    }
}

template <ushort MCap, ushort MaxTokens = MCap, uint MaxRecords = 128u>
static inline void planar_moe_down_union_impl(
    device const uchar* down_weights,
    device const float* expert_hidden,
    device float* expert_down,
    device const uint* meta,
    constant PlanarSmallMoeArgs& a,
    device atomic_uint* error,
    uint2 group,
    ushort sg,
    ushort lane,
    ushort tid
) {
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    if ((planar_encoding != 7u && planar_encoding != 8u && planar_encoding != 12u && planar_encoding != 13u) ||
        !a.tokens || a.tokens > MaxTokens || !a.selected || a.selected > 16u || !a.experts || a.experts > 512u ||
        !a.columns || a.columns % block_cols != 0u || !a.rows || a.rows % 4u != 0u ||
        a.use_union != 1u || a.input_stride_bytes % 4u != 0u || a.output_stride_bytes % 4u != 0u) {
        if (!tid && !group.x && !group.y) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint U = meta[6];
    if (group.y >= U || U > MaxRecords) return;
    const uint expert = meta[8u + group.y];
    const uint n = meta[8u + MaxRecords + group.y];
    if (expert >= a.experts || n == 0u || n > min(uint(MaxTokens), 8u)) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    device const uint* flat_meta = meta + 8u + 10u * MaxRecords + group.y * 8u;
    for (uint k = 0u; k < n; ++k) {
        if (flat_meta[k] >= a.tokens * a.selected) {
            if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            return;
        }
    }

    constexpr ushort kRows = planar_union_down_rows;
    const uint first_row = (group.x * 4u + uint(sg)) * uint(kRows);
    const bool sg_live = first_row < a.rows;
    const uint active_rows = sg_live ? uint(kRows) : 0u;

    device const uchar* down_exp = down_weights + ulong(expert) * a.planar_expert_bytes;
    const uint blocks_per_row = a.columns / block_cols;
    const ulong in_stride_f32 = a.input_stride_bytes / sizeof(float);

    if (MCap == 1u || n == 1u) {
        float sums0[kRows] = {0.0f};
        const uint flat0 = flat_meta[0];
        if (sg_live) {
            device const float* x_src = expert_hidden + ulong(flat0) * in_stride_f32;
            uint k_blk = 0u;
            if (planar_encoding == 12u || planar_encoding == 13u) {
                const ushort ix = lane >> 4u;
                const ushort sub16 = lane & 15u;
                const ushort pair = sub16 >> 2u;
                const ushort ir = sub16 & 3u;
                const uint grp0 = uint(pair) * 2u;
                const uint grp1 = grp0 + 1u;

                for (uint sb0 = 0u; sb0 < blocks_per_row; sb0 += 2u) {
                    const uint sblocks = min(2u, blocks_per_row - sb0);
                    if (ix < sblocks) {
                        const uint col_base0 = (sb0 + uint(ix)) * 256u + uint(pair) * 64u + uint(ir) * 8u;
                        const float4 x0_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0));
                        const float4 x0_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0 + 4u));
                        const float4 x1_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0 + 32u));
                        const float4 x1_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + col_base0 + 36u));
                        const float sum_x0 = (x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w) + (x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w);
                        const float sum_x1 = (x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w) + (x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w);

                        #pragma unroll
                        for (ushort r = 0; r < kRows; ++r) {
                            if (r < active_rows) {
                                const uint prow = first_row + uint(r);
                                const ulong blk_base = ulong(prow) * blocks_per_row + sb0;
                                const ulong blk = blk_base + uint(ix);

                                const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk];
                                const float d_f = float(dm.x), m_f = float(dm.y);
                                const ushort sc01 = reinterpret_cast<device const ushort*>(down_exp + a.sm_offset + blk * 16ul)[pair];
                                const ushort mn01 = reinterpret_cast<device const ushort*>(down_exp + a.sm_offset + blk * 16ul + 8ul)[pair];

                                const uint2 q_u2 = reinterpret_cast<device const uint2*>(down_exp + a.qs_offset + blk_base * 128ul)[lane];
                                const uint2 qh_u2 = (planar_encoding == 13u)
                                    ? reinterpret_cast<device const uint2*>(down_exp + a.qh_offset + blk * 32ul)[ir]
                                    : uint2(0u);
                                uchar4 q0_lo, q0_hi, q1_lo, q1_hi;
                                unpack_q4k_u8_pair_v3(q_u2, qh_u2, grp0, grp1, q0_lo, q0_hi, q1_lo, q1_hi);
                                const float dot0 = dot8_u8_f32_v3(q0_lo, q0_hi, x0_lo, x0_hi);
                                const float dot1 = dot8_u8_f32_v3(q1_lo, q1_hi, x1_lo, x1_hi);
                                sums0[r] += (d_f * float(sc01 & 0xffu) * dot0 - m_f * float(mn01 & 0xffu) * sum_x0) +
                                            (d_f * float(sc01 >> 8u) * dot1 - m_f * float(mn01 >> 8u) * sum_x1);
                            }
                        }
                    }
                }
            } else if (planar_encoding == 7u) {
                const ushort ib8 = lane >> 2u;
                const ushort l4 = lane & 3u;
                const ushort j_base = l4 * 4u;
                for (; k_blk + 8u <= blocks_per_row; k_blk += 8u) {
                    const uint x_col = (k_blk + uint(ib8)) * 32u + uint(j_base);
                    const float4 x_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src + x_col));
                    const float4 x_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + x_col + 16u));
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                            const ulong blk_lane = blk_base + uint(ib8);
                            const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk_lane];
                            const float d = float(dm.x), mv = float(dm.y);
                            const uint q4b = reinterpret_cast<device const uint*>(down_exp + a.qs_offset + blk_base * 16ul)[lane];
                            const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk_lane];
                            const uint qh_lo = qh >> j_base;
                            const uint qh_hi = qh >> (16u + j_base);
                            const float4 q_lo(float((q4b & 15u) | ((qh_lo & 1u) << 4u)),
                                              float(((q4b >> 8u) & 15u) | (((qh_lo >> 1u) & 1u) << 4u)),
                                              float(((q4b >> 16u) & 15u) | (((qh_lo >> 2u) & 1u) << 4u)),
                                              float(((q4b >> 24u) & 15u) | (((qh_lo >> 3u) & 1u) << 4u)));
                            const float4 q_hi(float(((q4b >> 4u) & 15u) | ((qh_hi & 1u) << 4u)),
                                              float(((q4b >> 12u) & 15u) | (((qh_hi >> 1u) & 1u) << 4u)),
                                              float(((q4b >> 20u) & 15u) | (((qh_hi >> 2u) & 1u) << 4u)),
                                              float(((q4b >> 28u) & 15u) | (((qh_hi >> 3u) & 1u) << 4u)));
                            sums0[r] += dot(d * q_lo + mv, x_lo) + dot(d * q_hi + mv, x_hi);
                        }
                    }
                }
                const ushort ib4 = lane >> 3u;
                const ushort l8 = lane & 7u;
                for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
                    const uint x_blk = (k_blk + uint(ib4)) * 32u;
                    const float2 x01 = float2(reinterpret_cast<device const packed_float2*>(x_src + x_blk)[l8]);
                    const float2 x23 = float2(reinterpret_cast<device const packed_float2*>(x_src + x_blk + 16u)[l8]);
                    const float4 x4(x01.x, x01.y, x23.x, x23.y);
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                            const ulong blk_lane = blk_base + uint(ib4);
                            const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk_lane];
                            const float d = float(dm.x), mv = float(dm.y);
                            const ushort q2 = reinterpret_cast<device const ushort*>(down_exp + a.qs_offset + blk_base * 16ul)[lane];
                            const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk_lane];
                            const ushort j0 = l8 * 2u;
                            const ushort j1 = j0 + 1u;
                            const uint q_idx0 = (uint(q2 & 0x000fu)) | (((qh >> j0) & 1u) << 4u);
                            const uint q_idx1 = (uint((q2 >> 8u) & 0x000fu)) | (((qh >> j1) & 1u) << 4u);
                            const uint q_idx2 = (uint((q2 >> 4u) & 0x000fu)) | (((qh >> (16u + j0)) & 1u) << 4u);
                            const uint q_idx3 = (uint((q2 >> 12u) & 0x000fu)) | (((qh >> (16u + j1)) & 1u) << 4u);
                            const float4 w4(d * float(q_idx0) + mv,
                                            d * float(q_idx1) + mv,
                                            d * float(q_idx2) + mv,
                                            d * float(q_idx3) + mv);
                            sums0[r] += dot(w4, x4);
                        }
                    }
                }
                const uint shift_tail = 4u * (uint(lane) / 16u);
                const uint j_tail = uint(lane) % 16u;
                for (; k_blk < blocks_per_row; ++k_blk) {
                    const float xv = x_src[k_blk * 32u + lane];
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk = ulong(prow) * blocks_per_row + k_blk;
                            const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk];
                            const float d = float(dm.x), mv = float(dm.y);
                            const uchar qb = (down_exp + a.qs_offset + blk * 16ul)[j_tail];
                            const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk];
                            const uint q = ((uint(qb) >> shift_tail) & 15u) | (((qh >> lane) & 1u) << 4u);
                            sums0[r] += (d * float(q) + mv) * xv;
                        }
                    }
                }
            } else {
                const ushort ib4 = lane >> 3u;
                for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
                    const float4 x4 = float4(reinterpret_cast<device const packed_float4*>(x_src + k_blk * 32u)[lane]);
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                            const ulong blk_lane = blk_base + uint(ib4);
                            const half dh = reinterpret_cast<device const half*>(down_exp + a.dm_offset)[blk_lane];
                            const float d = float(dh);
                            const char4 q4 = reinterpret_cast<device const char4*>(down_exp + a.qs_offset + blk_base * 32ul)[lane];
                            sums0[r] += dot(float4(q4) * d, x4);
                        }
                    }
                }
                for (; k_blk < blocks_per_row; ++k_blk) {
                    const float xv = x_src[k_blk * 32u + lane];
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk = ulong(prow) * blocks_per_row + k_blk;
                            const half dh = reinterpret_cast<device const half*>(down_exp + a.dm_offset)[blk];
                            const float d = float(dh);
                            const char qc = reinterpret_cast<device const char*>(down_exp + a.qs_offset + blk * 32ul)[lane];
                            sums0[r] += (float(qc) * d) * xv;
                        }
                    }
                }
            }
            device float* out = reinterpret_cast<device float*>(
                reinterpret_cast<device uchar*>(expert_down) + ulong(flat0) * a.output_stride_bytes);
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                const float tot = simd_sum(sums0[r]);
                if (r < active_rows && !lane) {
                    out[first_row + r] = tot;
                }
            }
        }
        return;
    }

    for (ushort m_base = 0; m_base < ushort(n); m_base += MCap) {
        const ushort m_cnt = min(MCap, ushort(ushort(n) - m_base));
        uint f_idx[MCap];
        #pragma unroll
        for (ushort m = 0; m < MCap; ++m) {
            f_idx[m] = flat_meta[(m < m_cnt) ? (m_base + m) : m_base];
        }

        if (sg_live) {
            float sums[MCap][kRows] = {{0.0f}};
            uint k_blk = 0u;
            if (planar_encoding == 12u || planar_encoding == 13u) {
                const ushort ix = lane >> 4u;
                const ushort sub16 = lane & 15u;
                const ushort pair = sub16 >> 2u;
                const ushort ir = sub16 & 3u;
                const uint grp0 = uint(pair) * 2u;
                const uint grp1 = grp0 + 1u;

                for (uint sb0 = 0u; sb0 < blocks_per_row; sb0 += 2u) {
                    const uint sblocks = min(2u, blocks_per_row - sb0);
                    if (ix < sblocks) {
                        float dl0[kRows], dl1[kRows], ml0[kRows], ml1[kRows];
                        uchar4 q0_lo[kRows], q0_hi[kRows], q1_lo[kRows], q1_hi[kRows];

                        #pragma unroll
                        for (ushort r = 0; r < kRows; ++r) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + sb0;
                            const ulong blk = blk_base + uint(ix);

                            const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk];
                            const float d_f = float(dm.x), m_f = float(dm.y);
                            const ushort sc01 = reinterpret_cast<device const ushort*>(down_exp + a.sm_offset + blk * 16ul)[pair];
                            const ushort mn01 = reinterpret_cast<device const ushort*>(down_exp + a.sm_offset + blk * 16ul + 8ul)[pair];

                            dl0[r] = d_f * float(sc01 & 0xffu);
                            dl1[r] = d_f * float(sc01 >> 8u);
                            ml0[r] = m_f * float(mn01 & 0xffu);
                            ml1[r] = m_f * float(mn01 >> 8u);

                            const uint2 q_u2 = reinterpret_cast<device const uint2*>(down_exp + a.qs_offset + blk_base * 128ul)[lane];
                            const uint2 qh_u2 = (planar_encoding == 13u)
                                ? reinterpret_cast<device const uint2*>(down_exp + a.qh_offset + blk * 32ul)[ir]
                                : uint2(0u);
                            unpack_q4k_u8_pair_v3(q_u2, qh_u2, grp0, grp1, q0_lo[r], q0_hi[r], q1_lo[r], q1_hi[r]);
                        }

                        const uint col_base0 = (sb0 + uint(ix)) * 256u + uint(pair) * 64u + uint(ir) * 8u;
                        #pragma unroll
                        for (ushort m = 0; m < MCap; ++m) {
                            if (m < m_cnt) {
                                device const float* x_src = expert_hidden + ulong(f_idx[m]) * in_stride_f32 + col_base0;
                                const float4 x0_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src));
                                const float4 x0_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + 4u));
                                const float4 x1_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src + 32u));
                                const float4 x1_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + 36u));
                                const float sum_x0 = (x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w) + (x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w);
                                const float sum_x1 = (x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w) + (x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w);
                                #pragma unroll
                                for (ushort r = 0; r < kRows; ++r) {
                                    if (r < active_rows) {
                                        const float dot0 = dot8_u8_f32_v3(q0_lo[r], q0_hi[r], x0_lo, x0_hi);
                                        const float dot1 = dot8_u8_f32_v3(q1_lo[r], q1_hi[r], x1_lo, x1_hi);
                                        sums[m][r] += (dl0[r] * dot0 - ml0[r] * sum_x0) + (dl1[r] * dot1 - ml1[r] * sum_x1);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (planar_encoding == 7u) {
                const ushort ib8 = lane >> 2u;
                const ushort l4 = lane & 3u;
                const ushort j_base = l4 * 4u;
                for (; k_blk + 8u <= blocks_per_row; k_blk += 8u) {
                    const uint x_col = (k_blk + uint(ib8)) * 32u + uint(j_base);
                    const uint b_cur = k_blk + uint(ib8);
                    if (MCap <= 2u) {
                        float4 x_lo[MCap], x_hi[MCap];
                        #pragma unroll
                        for (ushort m = 0; m < MCap; ++m) {
                            if (m < m_cnt) {
                                device const float* x_src = expert_hidden + ulong(f_idx[m]) * in_stride_f32 + x_col;
                                x_lo[m] = float4(*reinterpret_cast<device const packed_float4*>(x_src));
                                x_hi[m] = float4(*reinterpret_cast<device const packed_float4*>(x_src + 16u));
                            }
                        }
                        #pragma unroll
                        for (ushort r = 0; r < kRows; ++r) {
                            if (r < active_rows) {
                                const uint prow = first_row + uint(r);
                                const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                                const ulong blk_lane = ulong(prow) * blocks_per_row + b_cur;

                                const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk_lane];
                                const float d = float(dm.x), mv = float(dm.y);
                                const uint q4b = reinterpret_cast<device const uint*>(down_exp + a.qs_offset + blk_base * 16ul)[lane];
                                const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk_lane];
                                const uint qh_lo = qh >> j_base;
                                const uint qh_hi = qh >> (16u + j_base);
                                const float4 q_lo(float((q4b & 15u) | ((qh_lo & 1u) << 4u)),
                                                  float(((q4b >> 8u) & 15u) | (((qh_lo >> 1u) & 1u) << 4u)),
                                                  float(((q4b >> 16u) & 15u) | (((qh_lo >> 2u) & 1u) << 4u)),
                                                  float(((q4b >> 24u) & 15u) | (((qh_lo >> 3u) & 1u) << 4u)));
                                const float4 q_hi(float(((q4b >> 4u) & 15u) | ((qh_hi & 1u) << 4u)),
                                                  float(((q4b >> 12u) & 15u) | (((qh_hi >> 1u) & 1u) << 4u)),
                                                  float(((q4b >> 20u) & 15u) | (((qh_hi >> 2u) & 1u) << 4u)),
                                                  float(((q4b >> 28u) & 15u) | (((qh_hi >> 3u) & 1u) << 4u)));
                                const float4 wl = d * q_lo + mv;
                                const float4 wh = d * q_hi + mv;

                                #pragma unroll
                                for (ushort m = 0; m < MCap; ++m) {
                                    if (m < m_cnt) {
                                        sums[m][r] += dot(wl, x_lo[m]) + dot(wh, x_hi[m]);
                                    }
                                }
                            }
                        }
                    } else {
                        float4 wl_r[kRows], wh_r[kRows];
                        #pragma unroll
                        for (ushort r = 0; r < kRows; ++r) {
                            if (r < active_rows) {
                                const uint prow = first_row + uint(r);
                                const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                                const ulong blk_lane = ulong(prow) * blocks_per_row + b_cur;

                                const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk_lane];
                                const float d = float(dm.x), mv = float(dm.y);
                                const uint q4b = reinterpret_cast<device const uint*>(down_exp + a.qs_offset + blk_base * 16ul)[lane];
                                const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk_lane];
                                const uint qh_lo = qh >> j_base;
                                const uint qh_hi = qh >> (16u + j_base);
                                const float4 q_lo(float((q4b & 15u) | ((qh_lo & 1u) << 4u)),
                                                  float(((q4b >> 8u) & 15u) | (((qh_lo >> 1u) & 1u) << 4u)),
                                                  float(((q4b >> 16u) & 15u) | (((qh_lo >> 2u) & 1u) << 4u)),
                                                  float(((q4b >> 24u) & 15u) | (((qh_lo >> 3u) & 1u) << 4u)));
                                const float4 q_hi(float(((q4b >> 4u) & 15u) | ((qh_hi & 1u) << 4u)),
                                                  float(((q4b >> 12u) & 15u) | (((qh_hi >> 1u) & 1u) << 4u)),
                                                  float(((q4b >> 20u) & 15u) | (((qh_hi >> 2u) & 1u) << 4u)),
                                                  float(((q4b >> 28u) & 15u) | (((qh_hi >> 3u) & 1u) << 4u)));
                                wl_r[r] = d * q_lo + mv;
                                wh_r[r] = d * q_hi + mv;
                            }
                        }
                        #pragma unroll
                        for (ushort m = 0; m < MCap; ++m) {
                            if (m < m_cnt) {
                                device const float* x_src = expert_hidden + ulong(f_idx[m]) * in_stride_f32 + x_col;
                                const float4 x_lo = float4(*reinterpret_cast<device const packed_float4*>(x_src));
                                const float4 x_hi = float4(*reinterpret_cast<device const packed_float4*>(x_src + 16u));
                                #pragma unroll
                                for (ushort r = 0; r < kRows; ++r) {
                                    if (r < active_rows) sums[m][r] += dot(wl_r[r], x_lo) + dot(wh_r[r], x_hi);
                                }
                            }
                        }
                    }
                }
                const ushort ib4 = lane >> 3u;
                const ushort l8 = lane & 7u;
                for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
                    const uint x_blk = (k_blk + uint(ib4)) * 32u;
                    const uint b_cur = k_blk + uint(ib4);
                    const ushort j0 = l8 * 2u;
                    const ushort j1 = j0 + 1u;
                    float4 w4_r[kRows];
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                            const ulong blk_lane = ulong(prow) * blocks_per_row + b_cur;

                            const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk_lane];
                            const float d = float(dm.x), mv = float(dm.y);
                            const ushort q2 = reinterpret_cast<device const ushort*>(down_exp + a.qs_offset + blk_base * 16ul)[lane];
                            const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk_lane];
                            const uint q_idx0 = (uint(q2 & 0x000fu)) | (((qh >> j0) & 1u) << 4u);
                            const uint q_idx1 = (uint((q2 >> 8u) & 0x000fu)) | (((qh >> j1) & 1u) << 4u);
                            const uint q_idx2 = (uint((q2 >> 4u) & 0x000fu)) | (((qh >> (16u + j0)) & 1u) << 4u);
                            const uint q_idx3 = (uint((q2 >> 12u) & 0x000fu)) | (((qh >> (16u + j1)) & 1u) << 4u);
                            w4_r[r] = float4(d * float(q_idx0) + mv,
                                             d * float(q_idx1) + mv,
                                             d * float(q_idx2) + mv,
                                             d * float(q_idx3) + mv);
                        }
                    }
                    #pragma unroll
                    for (ushort m = 0; m < MCap; ++m) {
                        if (m < m_cnt) {
                            device const float* x_src = expert_hidden + ulong(f_idx[m]) * in_stride_f32 + x_blk;
                            const float2 x01 = float2(reinterpret_cast<device const packed_float2*>(x_src)[l8]);
                            const float2 x23 = float2(reinterpret_cast<device const packed_float2*>(x_src + 16u)[l8]);
                            const float4 x4(x01.x, x01.y, x23.x, x23.y);
                            #pragma unroll
                            for (ushort r = 0; r < kRows; ++r) {
                                if (r < active_rows) sums[m][r] += dot(w4_r[r], x4);
                            }
                        }
                    }
                }
                const uint shift_tail = 4u * (uint(lane) / 16u);
                const uint j_tail = uint(lane) % 16u;
                for (; k_blk < blocks_per_row; ++k_blk) {
                    float xv[MCap];
                    #pragma unroll
                    for (ushort m = 0; m < MCap; ++m) {
                        if (m < m_cnt) {
                            xv[m] = expert_hidden[ulong(f_idx[m]) * in_stride_f32 + k_blk * 32u + uint(lane)];
                        }
                    }
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk = ulong(prow) * blocks_per_row + k_blk;
                            const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk];
                            const float d = float(dm.x), mv = float(dm.y);
                            const uchar qb = (down_exp + a.qs_offset + blk * 16ul)[j_tail];
                            const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk];
                            const uint q = ((uint(qb) >> shift_tail) & 15u) | (((qh >> lane) & 1u) << 4u);
                            const float w1 = d * float(q) + mv;
                            #pragma unroll
                            for (ushort m = 0; m < MCap; ++m) {
                                if (m < m_cnt) sums[m][r] += w1 * xv[m];
                            }
                        }
                    }
                }
            } else {
                const ushort ib4 = lane >> 3u;
                for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
                    float4 x4[MCap];
                    #pragma unroll
                    for (ushort m = 0; m < MCap; ++m) {
                        if (m < m_cnt) {
                            device const float* x_src = expert_hidden + ulong(f_idx[m]) * in_stride_f32 + k_blk * 32u;
                            x4[m] = float4(reinterpret_cast<device const packed_float4*>(x_src)[lane]);
                        }
                    }
                    const uint b_cur = k_blk + uint(ib4);
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk_base = ulong(prow) * blocks_per_row + k_blk;
                            const ulong blk_lane = ulong(prow) * blocks_per_row + b_cur;
                            const half dh = reinterpret_cast<device const half*>(down_exp + a.dm_offset)[blk_lane];
                            const float d = float(dh);
                            const char4 q4 = reinterpret_cast<device const char4*>(down_exp + a.qs_offset + blk_base * 32ul)[lane];
                            const float4 w4 = float4(q4) * d;
                            #pragma unroll
                            for (ushort m = 0; m < MCap; ++m) {
                                if (m < m_cnt) sums[m][r] += dot(w4, x4[m]);
                            }
                        }
                    }
                }
                for (; k_blk < blocks_per_row; ++k_blk) {
                    float xv[MCap];
                    #pragma unroll
                    for (ushort m = 0; m < MCap; ++m) {
                        if (m < m_cnt) {
                            xv[m] = expert_hidden[ulong(f_idx[m]) * in_stride_f32 + k_blk * 32u + uint(lane)];
                        }
                    }
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        if (r < active_rows) {
                            const uint prow = first_row + uint(r);
                            const ulong blk = ulong(prow) * blocks_per_row + k_blk;
                            const half dh = reinterpret_cast<device const half*>(down_exp + a.dm_offset)[blk];
                            const float d = float(dh);
                            const char qc = reinterpret_cast<device const char*>(down_exp + a.qs_offset + blk * 32ul)[lane];
                            const float w1 = float(qc) * d;
                            #pragma unroll
                            for (ushort m = 0; m < MCap; ++m) {
                                if (m < m_cnt) sums[m][r] += w1 * xv[m];
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (ushort m = 0; m < MCap; ++m) {
                if (m < m_cnt) {
                    device float* out = reinterpret_cast<device float*>(
                        reinterpret_cast<device uchar*>(expert_down) + ulong(f_idx[m]) * a.output_stride_bytes);
                    #pragma unroll
                    for (ushort r = 0; r < kRows; ++r) {
                        const float tot = simd_sum(sums[m][r]);
                        if (r < active_rows && !lane) {
                            out[first_row + r] = tot;
                        }
                    }
                }
            }
        }
    }
}

} // namespace planar_v3_detail

kernel void planar_moe_gate_up_swiglu_m4(device const uchar* pair_lo [[buffer(0)]],
                                         device const uchar* pair_hi [[buffer(1)]],
                                         device const float* input [[buffer(2)]],
                                         device float* expert_hidden [[buffer(3)]],
                                         device const uint* meta [[buffer(4)]],
                                         constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(5)]],
                                         device atomic_uint* error [[buffer(7)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    const uint n_est = (a.tokens >= 1u && a.tokens <= 4u && a.use_union == 1u && group.y < meta[6]) ? meta[136u + group.y] : 4u;
    if (n_est == 1u) {
        planar_v3_detail::planar_moe_gate_up_swiglu_union_impl<1, 4>(
            pair_lo, pair_hi, input, expert_hidden, meta, a, error, group, sg, lane, tid);
    } else {
        planar_v3_detail::planar_moe_gate_up_swiglu_union_impl<2, 4>(
            pair_lo, pair_hi, input, expert_hidden, meta, a, error, group, sg, lane, tid);
    }
}

kernel void planar_moe_gate_up_swiglu_m8(device const uchar* pair_lo [[buffer(0)]],
                                         device const uchar* pair_hi [[buffer(1)]],
                                         device const float* input [[buffer(2)]],
                                         device float* expert_hidden [[buffer(3)]],
                                         device const uint* meta [[buffer(4)]],
                                         constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(5)]],
                                         device atomic_uint* error [[buffer(7)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    const uint n_est = (a.tokens >= 1u && a.tokens <= 8u && a.use_union == 1u && group.y < meta[6]) ? meta[136u + group.y] : 8u;
    if (n_est == 1u) {
        planar_v3_detail::planar_moe_gate_up_swiglu_union_impl<1, 8>(
            pair_lo, pair_hi, input, expert_hidden, meta, a, error, group, sg, lane, tid);
    } else {
        planar_v3_detail::planar_moe_gate_up_swiglu_union_impl<2, 8>(
            pair_lo, pair_hi, input, expert_hidden, meta, a, error, group, sg, lane, tid);
    }
}

kernel void planar_moe_gate_up_swiglu_m16(device const uchar* pair_lo [[buffer(0)]],
                                          device const uchar* pair_hi [[buffer(1)]],
                                          device const float* input [[buffer(2)]],
                                          device float* expert_hidden [[buffer(3)]],
                                          device const uint* meta [[buffer(4)]],
                                          constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(5)]],
                                          device atomic_uint* error [[buffer(7)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]],
                                          ushort tid [[thread_index_in_threadgroup]]) {
    const uint n_est = (a.tokens >= 1u && a.tokens <= 16u && a.use_union == 1u && group.y < meta[6]) ? meta[264u + group.y] : 16u;
    if (n_est == 1u) {
        planar_v3_detail::planar_moe_gate_up_swiglu_union_impl<1, 16, 256u>(
            pair_lo, pair_hi, input, expert_hidden, meta, a, error, group, sg, lane, tid);
    } else if (n_est == 2u) {
        planar_v3_detail::planar_moe_gate_up_swiglu_union_impl<2, 16, 256u>(
            pair_lo, pair_hi, input, expert_hidden, meta, a, error, group, sg, lane, tid);
    } else {
        planar_v3_detail::planar_moe_gate_up_swiglu_union_impl<4, 16, 256u>(
            pair_lo, pair_hi, input, expert_hidden, meta, a, error, group, sg, lane, tid);
    }
}

// Dedicated m = 1 direct planar Q5_1 / Q8_0 down projection (zero threadgroup SRAM, zero barriers,
// 1 output row per simdgroup, 4 output rows per 128-thread group, 128-byte coalesced 8-block Q5_1 loads).
kernel void planar_moe_down_m1(device const uchar* down_weights [[buffer(0)]],
                               device const float* expert_hidden [[buffer(1)]],
                               device float* expert_down [[buffer(2)]],
                               device const uint* indices [[buffer(3)]],
                               constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(4)]],
                               device atomic_uint* error [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    if ((planar_encoding != 7u && planar_encoding != 8u && planar_encoding != 12u && planar_encoding != 13u) ||
        a.tokens != 1u || a.use_union != 0u || !a.selected || a.selected > 16u || !a.experts || a.experts > 512u ||
        !a.columns || a.columns % block_cols != 0u || !a.rows || a.rows % 4u != 0u ||
        a.input_stride_bytes % 4u != 0u || a.output_stride_bytes % 4u != 0u) {
        if (!tid && !group.x && !group.y) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    constexpr ushort kRows = 4;
    const uint first_row = (group.x * 4u + uint(sg)) * uint(kRows);
    if (group.y >= a.selected || first_row >= a.rows) return;
    const uint active_rows = min(uint(kRows), a.rows - first_row);

    const uint expert = indices[group.y];
    if (expert >= a.experts) {
        if (!lane) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            device float* out = reinterpret_cast<device float*>(
                reinterpret_cast<device uchar*>(expert_down) + ulong(group.y) * a.output_stride_bytes);
            for (uint r = 0u; r < active_rows; ++r) out[first_row + r] = 0.0f;
        }
        return;
    }

    device const uchar* down_exp = down_weights + ulong(expert) * a.planar_expert_bytes;
    device const float* x = expert_hidden + ulong(group.y) * (a.input_stride_bytes / sizeof(float));
    const uint blocks_per_row = a.columns / block_cols;

    float sums[kRows] = {0.0f};
    uint k_blk = 0u;

    if (planar_encoding == 12u || planar_encoding == 13u) {
        const ushort ix = lane >> 4u;
        const ushort sub16 = lane & 15u;
        const ushort pair = sub16 >> 2u;
        const ushort ir = sub16 & 3u;
        const uint grp0 = uint(pair) * 2u;
        const uint grp1 = grp0 + 1u;

        for (uint sb0 = 0u; sb0 < blocks_per_row; sb0 += 2u) {
            const uint sblocks = min(2u, blocks_per_row - sb0);
            if (ix < sblocks) {
                const uint col_base0 = (sb0 + uint(ix)) * 256u + uint(pair) * 64u + uint(ir) * 8u;
                const float4 x0_lo = float4(*reinterpret_cast<device const packed_float4*>(x + col_base0));
                const float4 x0_hi = float4(*reinterpret_cast<device const packed_float4*>(x + col_base0 + 4u));
                const float4 x1_lo = float4(*reinterpret_cast<device const packed_float4*>(x + col_base0 + 32u));
                const float4 x1_hi = float4(*reinterpret_cast<device const packed_float4*>(x + col_base0 + 36u));
                const float sum_x0 = (x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w) + (x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w);
                const float sum_x1 = (x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w) + (x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w);

                #pragma unroll
                for (ushort r = 0; r < kRows; ++r) {
                    if (r < active_rows) {
                        const ulong blk_base = ulong(first_row + uint(r)) * blocks_per_row + sb0;
                        const ulong blk = blk_base + uint(ix);

                        const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk];
                        const float d_f = float(dm.x), m_f = float(dm.y);
                        const ushort sc01 = reinterpret_cast<device const ushort*>(down_exp + a.sm_offset + blk * 16ul)[pair];
                        const ushort mn01 = reinterpret_cast<device const ushort*>(down_exp + a.sm_offset + blk * 16ul + 8ul)[pair];

                        const uint2 q_u2 = reinterpret_cast<device const uint2*>(down_exp + a.qs_offset + blk_base * 128ul)[lane];
                        const uint2 qh_u2 = (planar_encoding == 13u)
                            ? reinterpret_cast<device const uint2*>(down_exp + a.qh_offset + blk * 32ul)[ir]
                            : uint2(0u);
                        uchar4 q0_lo, q0_hi, q1_lo, q1_hi;
                        planar_v3_detail::unpack_q4k_u8_pair_v3(q_u2, qh_u2, grp0, grp1, q0_lo, q0_hi, q1_lo, q1_hi);
                        const float dot0 = planar_v3_detail::dot8_u8_f32_v3(q0_lo, q0_hi, x0_lo, x0_hi);
                        const float dot1 = planar_v3_detail::dot8_u8_f32_v3(q1_lo, q1_hi, x1_lo, x1_hi);
                        sums[r] += (d_f * float(sc01 & 0xffu) * dot0 - m_f * float(mn01 & 0xffu) * sum_x0) +
                                   (d_f * float(sc01 >> 8u) * dot1 - m_f * float(mn01 >> 8u) * sum_x1);
                    }
                }
            }
        }
    } else if (planar_encoding == 7u) {
        const ushort ib8 = lane >> 2u;
        const ushort l4 = lane & 3u;
        const ushort j_base = l4 * 4u;
        for (; k_blk + 8u <= blocks_per_row; k_blk += 8u) {
            const uint x_col = (k_blk + uint(ib8)) * 32u + uint(j_base);
            const float4 x_lo = float4(*reinterpret_cast<device const packed_float4*>(x + x_col));
            const float4 x_hi = float4(*reinterpret_cast<device const packed_float4*>(x + x_col + 16u));
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                if (r < active_rows) {
                    const ulong blk_base = ulong(first_row + uint(r)) * blocks_per_row + k_blk;
                    const ulong blk_lane = blk_base + uint(ib8);

                    const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk_lane];
                    const float d = float(dm.x), mv = float(dm.y);
                    const uint q4b = reinterpret_cast<device const uint*>(down_exp + a.qs_offset + blk_base * 16ul)[lane];
                    const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk_lane];
                    const uint qh_lo = qh >> j_base;
                    const uint qh_hi = qh >> (16u + j_base);
                    const float4 q_lo(float((q4b & 15u) | ((qh_lo & 1u) << 4u)),
                                      float(((q4b >> 8u) & 15u) | (((qh_lo >> 1u) & 1u) << 4u)),
                                      float(((q4b >> 16u) & 15u) | (((qh_lo >> 2u) & 1u) << 4u)),
                                      float(((q4b >> 24u) & 15u) | (((qh_lo >> 3u) & 1u) << 4u)));
                    const float4 q_hi(float(((q4b >> 4u) & 15u) | ((qh_hi & 1u) << 4u)),
                                      float(((q4b >> 12u) & 15u) | (((qh_hi >> 1u) & 1u) << 4u)),
                                      float(((q4b >> 20u) & 15u) | (((qh_hi >> 2u) & 1u) << 4u)),
                                      float(((q4b >> 28u) & 15u) | (((qh_hi >> 3u) & 1u) << 4u)));
                    sums[r] += dot(d * q_lo + mv, x_lo) + dot(d * q_hi + mv, x_hi);
                }
            }
        }
        const ushort ib4 = lane >> 3u;
        const ushort l8 = lane & 7u;
        for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
            const uint x_blk = (k_blk + uint(ib4)) * 32u;
            const float2 x01 = float2(reinterpret_cast<device const packed_float2*>(x + x_blk)[l8]);
            const float2 x23 = float2(reinterpret_cast<device const packed_float2*>(x + x_blk + 16u)[l8]);
            const float4 x4(x01.x, x01.y, x23.x, x23.y);
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                if (r < active_rows) {
                    const ulong blk_base = ulong(first_row + uint(r)) * blocks_per_row + k_blk;
                    const ulong blk_lane = blk_base + uint(ib4);

                    const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk_lane];
                    const float d = float(dm.x), mv = float(dm.y);
                    const ushort q2 = reinterpret_cast<device const ushort*>(down_exp + a.qs_offset + blk_base * 16ul)[lane];
                    const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk_lane];
                    const ushort j0 = l8 * 2u;
                    const ushort j1 = j0 + 1u;
                    const uint q_idx0 = (uint(q2 & 0x000fu)) | (((qh >> j0) & 1u) << 4u);
                    const uint q_idx1 = (uint((q2 >> 8u) & 0x000fu)) | (((qh >> j1) & 1u) << 4u);
                    const uint q_idx2 = (uint((q2 >> 4u) & 0x000fu)) | (((qh >> (16u + j0)) & 1u) << 4u);
                    const uint q_idx3 = (uint((q2 >> 12u) & 0x000fu)) | (((qh >> (16u + j1)) & 1u) << 4u);
                    const float4 w4(d * float(q_idx0) + mv,
                                    d * float(q_idx1) + mv,
                                    d * float(q_idx2) + mv,
                                    d * float(q_idx3) + mv);
                    sums[r] += dot(w4, x4);
                }
            }
        }
        const uint shift_tail = 4u * (uint(lane) / 16u);
        const uint j_tail = uint(lane) % 16u;
        for (; k_blk < blocks_per_row; ++k_blk) {
            const float xv = x[k_blk * 32u + lane];
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                if (r < active_rows) {
                    const ulong blk = ulong(first_row + uint(r)) * blocks_per_row + k_blk;
                    const half2 dm = reinterpret_cast<device const half2*>(down_exp + a.dm_offset)[blk];
                    const float d = float(dm.x), mv = float(dm.y);
                    const uchar qb = (down_exp + a.qs_offset + blk * 16ul)[j_tail];
                    const uint qh = reinterpret_cast<device const uint*>(down_exp + a.qh_offset)[blk];
                    const uint q = ((uint(qb) >> shift_tail) & 15u) | (((qh >> lane) & 1u) << 4u);
                    sums[r] += (d * float(q) + mv) * xv;
                }
            }
        }
    } else {
        const ushort ib4 = lane >> 3u;
        for (; k_blk + 4u <= blocks_per_row; k_blk += 4u) {
            const float4 x4 = float4(reinterpret_cast<device const packed_float4*>(x + k_blk * 32u)[lane]);
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                if (r < active_rows) {
                    const ulong blk_base = ulong(first_row + uint(r)) * blocks_per_row + k_blk;
                    const ulong blk_lane = blk_base + uint(ib4);
                    const half dh = reinterpret_cast<device const half*>(down_exp + a.dm_offset)[blk_lane];
                    const float d = float(dh);
                    const char4 q4 = reinterpret_cast<device const char4*>(down_exp + a.qs_offset + blk_base * 32ul)[lane];
                    sums[r] += dot(float4(q4) * d, x4);
                }
            }
        }
        for (; k_blk < blocks_per_row; ++k_blk) {
            const float xv = x[k_blk * 32u + lane];
            #pragma unroll
            for (ushort r = 0; r < kRows; ++r) {
                if (r < active_rows) {
                    const ulong blk = ulong(first_row + uint(r)) * blocks_per_row + k_blk;
                    const half dh = reinterpret_cast<device const half*>(down_exp + a.dm_offset)[blk];
                    const float d = float(dh);
                    const char qc = reinterpret_cast<device const char*>(down_exp + a.qs_offset + blk * 32ul)[lane];
                    sums[r] += (float(qc) * d) * xv;
                }
            }
        }
    }

    device float* out = reinterpret_cast<device float*>(
        reinterpret_cast<device uchar*>(expert_down) + ulong(group.y) * a.output_stride_bytes);
    #pragma unroll
    for (ushort r = 0; r < kRows; ++r) {
        const float tot = simd_sum(sums[r]);
        if (r < active_rows && !lane) {
            out[first_row + r] = tot;
        }
    }
}

kernel void planar_moe_down_m4(device const uchar* down_weights [[buffer(0)]],
                               device const float* expert_hidden [[buffer(1)]],
                               device float* expert_down [[buffer(2)]],
                               device const uint* meta [[buffer(3)]],
                               constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(4)]],
                               device atomic_uint* error [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint n_est = (a.tokens >= 1u && a.tokens <= 4u && a.use_union == 1u && group.y < meta[6]) ? meta[136u + group.y] : 4u;
    if (n_est == 1u) {
        planar_v3_detail::planar_moe_down_union_impl<1, 4>(
            down_weights, expert_hidden, expert_down, meta, a, error, group, sg, lane, tid);
    } else {
        planar_v3_detail::planar_moe_down_union_impl<2, 4>(
            down_weights, expert_hidden, expert_down, meta, a, error, group, sg, lane, tid);
    }
}

kernel void planar_moe_down_m8(device const uchar* down_weights [[buffer(0)]],
                               device const float* expert_hidden [[buffer(1)]],
                               device float* expert_down [[buffer(2)]],
                               device const uint* meta [[buffer(3)]],
                               constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(4)]],
                               device atomic_uint* error [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint n_est = (a.tokens >= 1u && a.tokens <= 8u && a.use_union == 1u && group.y < meta[6]) ? meta[136u + group.y] : 8u;
    if (n_est == 1u) {
        planar_v3_detail::planar_moe_down_union_impl<1, 8>(
            down_weights, expert_hidden, expert_down, meta, a, error, group, sg, lane, tid);
    } else {
        planar_v3_detail::planar_moe_down_union_impl<2, 8>(
            down_weights, expert_hidden, expert_down, meta, a, error, group, sg, lane, tid);
    }
}

kernel void planar_moe_down_m16(device const uchar* down_weights [[buffer(0)]],
                                device const float* expert_hidden [[buffer(1)]],
                                device float* expert_down [[buffer(2)]],
                                device const uint* meta [[buffer(3)]],
                                constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(4)]],
                                device atomic_uint* error [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    const uint n_est = (a.tokens >= 1u && a.tokens <= 16u && a.use_union == 1u && group.y < meta[6]) ? meta[264u + group.y] : 16u;
    if (n_est == 1u) {
        planar_v3_detail::planar_moe_down_union_impl<1, 16, 256u>(
            down_weights, expert_hidden, expert_down, meta, a, error, group, sg, lane, tid);
    } else if (n_est == 2u) {
        planar_v3_detail::planar_moe_down_union_impl<2, 16, 256u>(
            down_weights, expert_hidden, expert_down, meta, a, error, group, sg, lane, tid);
    } else {
        planar_v3_detail::planar_moe_down_union_impl<4, 16, 256u>(
            down_weights, expert_hidden, expert_down, meta, a, error, group, sg, lane, tid);
    }
}

namespace planar_v3_detail {

template<ushort Lanes>
static inline float planar_q4k_sum_v3(float value, ushort lane) {
    if (Lanes == 16u) {
        const float2 sums = simd_sum(lane < 16u ? float2(value, 0.0f) : float2(0.0f, value));
        return lane < 16u ? sums.x : sums.y;
    }
    return simd_sum(value);
}

// Direct two-dispatch 64-thread (NSG=2) planar Q4_K batch projection:
// - 8 lanes per 256-column superblock (4 superblocks = 1,024 cols/step for Lanes=32;
//   2 superblocks = 512 cols in a single step per half-SIMD-group for Lanes=16).
// - Aligned 64-bit uint2 loads from contiguous 128-byte qs plane (zero header cache-line pollution).
// - Pre-expanded 16-byte sm plane read via aligned ushort loads (zero scale bit-unpacking ALU).
// - Shift-free masked nibble accumulation with uniform SIMD reduction across partial tail rows.
template<bool GateUp, ushort Lanes = 32, ushort Outputs = 2>
static inline void planar_q4k_direct_batch_impl(
    device const uchar* lo_or_down,
    device const uchar* hi_weights,
    device const float* input,
    device float* output,
    constant PlanarSmallMoeArgs& a,
    device const uint* indices,
    device atomic_uint* error,
    uint3 group,
    ushort sg,
    ushort lane
) {
    if (planar_encoding != 12u || !a.tokens || a.tokens > 16u || !a.selected || a.selected > 16u ||
        !a.experts || a.experts > 512u || (GateUp && (a.experts % 2u != 0u)) ||
        !a.columns || (a.columns % 256u) != 0u || !a.rows || (a.rows % 4u) != 0u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u) {
        if (!lane && !sg && !group.x && !group.y && !group.z)
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    if (group.z >= a.tokens || group.y >= a.selected) return;

    constexpr uint SubgroupsPerSimd = 32u / uint(Lanes);
    const uint sg_first_row = (group.x * 2u + uint(sg)) * SubgroupsPerSimd * uint(Outputs);
    if (sg_first_row >= a.rows) return;

    const ushort dot_lane = lane % Lanes;
    const uint first_row = sg_first_row + uint(lane / Lanes) * uint(Outputs);
    const bool half_live = first_row < a.rows;

    const ulong route = ulong(group.z) * ulong(a.selected) + ulong(group.y);
    device float* out = reinterpret_cast<device float*>(
        reinterpret_cast<device uchar*>(output) + route * a.output_stride_bytes);
    const uint expert = indices[route];
    if (expert >= a.experts) {
        if (half_live && !dot_lane) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            for (uint row = 0u; row < uint(Outputs) && first_row + row < a.rows; ++row)
                out[first_row + row] = 0.0f;
        }
        return;
    }

    device const uchar* gate_or_down_exp = nullptr;
    device const uchar* up_exp = nullptr;
    if (GateUp) {
        const uint half_e = a.experts >> 1u;
        device const uchar* half_base = (expert < half_e) ? lo_or_down : hi_weights;
        const uint local_e = (expert < half_e) ? expert : (expert - half_e);
        gate_or_down_exp = half_base + ulong(2u * local_e) * a.planar_expert_bytes;
        up_exp = gate_or_down_exp + a.planar_expert_bytes;
    } else {
        gate_or_down_exp = lo_or_down + ulong(expert) * a.planar_expert_bytes;
    }

    const ulong in_row = GateUp ? ulong(group.z) : route;
    device const float* y = reinterpret_cast<device const float*>(
        reinterpret_cast<device const uchar*>(input) + in_row * a.input_stride_bytes);

    const ushort ix = dot_lane >> 3u;
    const ushort iq = (dot_lane >> 2u) & 1u;
    const ushort ir = dot_lane & 3u;
    const uint nb = a.columns >> 8u;
    constexpr ushort TotalRows = Outputs * (GateUp ? 2u : 1u);
    float sumf[TotalRows] = {0.0f};

    device const half2* g_dm = reinterpret_cast<device const half2*>(gate_or_down_exp + a.dm_offset);
    device const ushort* g_sm = reinterpret_cast<device const ushort*>(gate_or_down_exp + a.sm_offset);
    device const uchar* g_qs = gate_or_down_exp + a.qs_offset + 32ul * ulong(iq) + 8ul * ulong(ir);
    device const half2* u_dm = GateUp ? reinterpret_cast<device const half2*>(up_exp + a.dm_offset) : nullptr;
    device const ushort* u_sm = GateUp ? reinterpret_cast<device const ushort*>(up_exp + a.sm_offset) : nullptr;
    device const uchar* u_qs = GateUp ? (up_exp + a.qs_offset + 32ul * ulong(iq) + 8ul * ulong(ir)) : nullptr;

    if (half_live) {
        for (uint ib = uint(ix); ib < nb; ib += uint(Lanes >> 3u)) {
            device const float* y4 = y + ib * 256u + 64u * uint(iq) + 8u * uint(ir);
            const float4 yl0 = float4(*reinterpret_cast<device const packed_float4*>(y4));
            const float4 yl1 = float4(*reinterpret_cast<device const packed_float4*>(y4 + 4u));
            const float4 yl2 = float4(*reinterpret_cast<device const packed_float4*>(y4 + 32u));
            const float4 yl3 = float4(*reinterpret_cast<device const packed_float4*>(y4 + 36u));
            const float4 yh0 = float4(*reinterpret_cast<device const packed_float4*>(y4 + 128u));
            const float4 yh1 = float4(*reinterpret_cast<device const packed_float4*>(y4 + 132u));
            const float4 yh2 = float4(*reinterpret_cast<device const packed_float4*>(y4 + 160u));
            const float4 yh3 = float4(*reinterpret_cast<device const packed_float4*>(y4 + 164u));

            const float sumy0 = ((((((0.0f + yl0.x) + yl0.y) + yl0.z) + yl0.w) + yl1.x) + yl1.y) + yl1.z + yl1.w;
            const float sumy1 = ((((((0.0f + yl2.x) + yl2.y) + yl2.z) + yl2.w) + yl3.x) + yl3.y) + yl3.z + yl3.w;
            const float sumy2 = ((((((0.0f + yh0.x) + yh0.y) + yh0.z) + yh0.w) + yh1.x) + yh1.y) + yh1.z + yh1.w;
            const float sumy3 = ((((((0.0f + yh2.x) + yh2.y) + yh2.z) + yh2.w) + yh3.x) + yh3.y) + yh3.z + yh3.w;

            #pragma unroll
            for (ushort row = 0; row < TotalRows; ++row) {
                const uint prow = min(first_row + uint(row % Outputs), a.rows - 1u);
                const ulong blk = ulong(prow) * ulong(nb) + ulong(ib);
                const bool is_up = GateUp && (row >= Outputs);
                const half2 dm = (is_up ? u_dm : g_dm)[blk];
                device const ushort* sm16 = (is_up ? u_sm : g_sm) + blk * 8ul;
                const ushort sc01 = sm16[iq];
                const ushort sc45 = sm16[2u + iq];
                const ushort mn01 = sm16[4u + iq];
                const ushort mn45 = sm16[6u + iq];
                device const uchar* qs_blk = (is_up ? u_qs : g_qs) + blk * 128ul;
                const ushort4 q1 = as_type<ushort4>(*reinterpret_cast<device const uint2*>(qs_blk));
                const ushort4 q2 = as_type<ushort4>(*reinterpret_cast<device const uint2*>(qs_blk + 64ul));

                float4 acc1, acc2;
                acc1.x = fma(yl1.z, float(q1.w & 0x000fu), fma(yl1.x, float(q1.z & 0x000fu), fma(yl0.z, float(q1.y & 0x000fu), yl0.x * float(q1.x & 0x000fu))));
                acc1.y = fma(yl1.w, float(q1.w & 0x0f00u), fma(yl1.y, float(q1.z & 0x0f00u), fma(yl0.w, float(q1.y & 0x0f00u), yl0.y * float(q1.x & 0x0f00u))));
                acc1.z = fma(yl3.z, float(q1.w & 0x00f0u), fma(yl3.x, float(q1.z & 0x00f0u), fma(yl2.z, float(q1.y & 0x00f0u), yl2.x * float(q1.x & 0x00f0u))));
                acc1.w = fma(yl3.w, float(q1.w & 0xf000u), fma(yl3.y, float(q1.z & 0xf000u), fma(yl2.w, float(q1.y & 0xf000u), yl2.y * float(q1.x & 0xf000u))));

                acc2.x = fma(yh1.z, float(q2.w & 0x000fu), fma(yh1.x, float(q2.z & 0x000fu), fma(yh0.z, float(q2.y & 0x000fu), yh0.x * float(q2.x & 0x000fu))));
                acc2.y = fma(yh1.w, float(q2.w & 0x0f00u), fma(yh1.y, float(q2.z & 0x0f00u), fma(yh0.w, float(q2.y & 0x0f00u), yh0.y * float(q2.x & 0x0f00u))));
                acc2.z = fma(yh3.z, float(q2.w & 0x00f0u), fma(yh3.x, float(q2.z & 0x00f0u), fma(yh2.z, float(q2.y & 0x00f0u), yh2.x * float(q2.x & 0x00f0u))));
                acc2.w = fma(yh3.w, float(q2.w & 0xf000u), fma(yh3.y, float(q2.z & 0xf000u), fma(yh2.w, float(q2.y & 0xf000u), yh2.y * float(q2.x & 0xf000u))));

                const float term1 = fma(fma(1.0f / 256.0f, acc1.y, acc1.x), float(sc01 & 0xffu),
                                        fma(1.0f / 256.0f, acc1.w, acc1.z) * float(sc01 >> 8u) * (1.0f / 16.0f));
                const float term2 = fma(fma(1.0f / 256.0f, acc2.y, acc2.x), float(sc45 & 0xffu),
                                        fma(1.0f / 256.0f, acc2.w, acc2.z) * float(sc45 >> 8u) * (1.0f / 16.0f));
                const float min_term = fma(sumy3, float(mn45 >> 8u),
                                           fma(sumy2, float(mn45 & 0xffu),
                                               fma(sumy1, float(mn01 >> 8u), sumy0 * float(mn01 & 0xffu))));
                sumf[row] = fma(float(dm.x), term1 + term2, sumf[row] - float(dm.y) * min_term);
            }
        }
    }

    #pragma unroll
    for (ushort row = 0; row < Outputs; ++row) {
        float value = planar_q4k_sum_v3<Lanes>(sumf[row], lane);
        if (GateUp) {
            const float up = planar_q4k_sum_v3<Lanes>(sumf[row + Outputs], lane);
            const float gate = value;
            const float e = exp(-abs(gate));
            value = up * (gate * (gate >= 0.0f ? 1.0f : e) / (1.0f + e));
        }
        if (half_live && first_row + uint(row) < a.rows && !dot_lane) {
            if (!isfinite(value)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            out[first_row + uint(row)] = value;
        }
    }
}

// Scalar-GEMV reduction order for Planar Pack v3 Q4_K known-row prefill and
// single-token decode. Each 32-lane SIMD group computes two output rows and
// visits lane, lane+32, ... across superblocks in the exact order of block_dot
// and graph_ordered_q4k_experts.
template<bool GateUp>
static inline void planar_q4k_ordered_batch_impl(
    device const uchar* lo_or_down,
    device const uchar* hi_weights,
    device const float* input,
    device float* output,
    constant PlanarSmallMoeArgs& a,
    device const uint* indices,
    device atomic_uint* error,
    uint3 group,
    ushort sg,
    ushort lane
) {
    #pragma clang fp contract(on)
    if (planar_encoding != 12u || !a.tokens || a.tokens > 16u || !a.selected || a.selected > 16u ||
        !a.experts || a.experts > 512u || (GateUp && (a.experts % 2u != 0u)) ||
        !a.columns || (a.columns % 256u) != 0u || !a.rows || (a.rows % 4u) != 0u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u) {
        if (!lane && !sg && !group.x && !group.y && !group.z)
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    constexpr uint Outputs = 2u, Dots = GateUp ? 2u * Outputs : Outputs;
    const uint first = (group.x * 4u + uint(sg)) * Outputs;
    if (first >= a.rows || group.y >= a.selected || group.z >= a.tokens) return;

    const ulong route = ulong(group.z) * ulong(a.selected) + ulong(group.y);
    device float* dest = reinterpret_cast<device float*>(
        reinterpret_cast<device uchar*>(output) + route * a.output_stride_bytes) + first;
    const uint expert = indices[route];
    if (expert >= a.experts) {
        if (!lane) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            for (uint row = 0u; row < Outputs && first + row < a.rows; ++row) dest[row] = 0.0f;
        }
        return;
    }

    device const uchar* gate_or_down_exp = nullptr;
    device const uchar* up_exp = nullptr;
    if (GateUp) {
        const uint half_e = a.experts >> 1u;
        device const uchar* half_base = (expert < half_e) ? lo_or_down : hi_weights;
        const uint local_e = (expert < half_e) ? expert : (expert - half_e);
        gate_or_down_exp = half_base + ulong(2u * local_e) * a.planar_expert_bytes;
        up_exp = gate_or_down_exp + a.planar_expert_bytes;
    } else {
        gate_or_down_exp = lo_or_down + ulong(expert) * a.planar_expert_bytes;
    }

    const ulong in_row = GateUp ? ulong(group.z) : route;
    device const float* x = reinterpret_cast<device const float*>(
        reinterpret_cast<device const uchar*>(input) + in_row * a.input_stride_bytes);

    const uint nb = a.columns >> 8u;
    device const half2* g_dm = reinterpret_cast<device const half2*>(gate_or_down_exp + a.dm_offset);
    device const uchar* g_sm = gate_or_down_exp + a.sm_offset;
    device const uchar* g_qs = gate_or_down_exp + a.qs_offset;
    device const half2* u_dm = GateUp ? reinterpret_cast<device const half2*>(up_exp + a.dm_offset) : nullptr;
    device const uchar* u_sm = GateUp ? (up_exp + a.sm_offset) : nullptr;
    device const uchar* u_qs = GateUp ? (up_exp + a.qs_offset) : nullptr;

    float acc[Dots] = {};
    for (uint block = 0u; block < nb; ++block) {
        float y[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) y[i] = x[block * 256u + i * 32u + uint(lane)];
        #pragma unroll
        for (uint j = 0u; j < Dots; ++j) {
            const uint row = min(j % Outputs, a.rows - first - 1u);
            const ulong blk = ulong(first + row) * ulong(nb) + ulong(block);
            const bool is_up = GateUp && (j >= Outputs);
            const half2 dm_pair = (is_up ? u_dm : g_dm)[blk];
            const float d = float(dm_pair.x);
            const float dm = float(dm_pair.y);
            device const uchar* sm = (is_up ? u_sm : g_sm) + blk * 16ul;
            device const uchar* qs = (is_up ? u_qs : g_qs) + blk * 128ul;
            #pragma unroll
            for (uint pair = 0u; pair < 4u; ++pair) {
                const uint bits = qs[pair * 32u + uint(lane)];
                const float w0 = (d * float(sm[2u * pair])) * float(bits & 15u) - dm * float(sm[8u + 2u * pair]);
                const float w1 = (d * float(sm[2u * pair + 1u])) * float(bits >> 4u) - dm * float(sm[8u + 2u * pair + 1u]);
                acc[j] += w0 * y[2u * pair];
                acc[j] += w1 * y[2u * pair + 1u];
            }
        }
    }
    #pragma unroll
    for (uint row = 0u; row < Outputs; ++row) {
        float value = simd_sum(acc[row]);
        if (GateUp) {
            const float u = simd_sum(acc[row + Outputs]);
            const float e = exp(-abs(value));
            const float sigmoid = (value >= 0.0f ? 1.0f : e) / (1.0f + e);
            value = (value * sigmoid) * u;
        }
        if (!lane && first + row < a.rows) {
            if (!isfinite(value)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            dest[row] = value;
        }
    }
}

} // namespace planar_v3_detail

kernel void planar_q4k_ordered_gate_up_swiglu_rows(device const uchar* pair_lo [[buffer(0)]],
                                                   device const uchar* pair_hi [[buffer(1)]],
                                                   device const float* input [[buffer(2)]],
                                                   device float* expert_hidden [[buffer(3)]],
                                                   device const uint* indices [[buffer(4)]],
                                                   constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(5)]],
                                                   device atomic_uint* error [[buffer(7)]],
                                                   uint3 group [[threadgroup_position_in_grid]],
                                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    planar_v3_detail::planar_q4k_ordered_batch_impl<true>(
        pair_lo, pair_hi, input, expert_hidden, a, indices, error, group, sg, lane);
}

kernel void planar_q4k_ordered_down_rows(device const uchar* down_weights [[buffer(0)]],
                                         device const float* expert_hidden [[buffer(1)]],
                                         device float* expert_down [[buffer(2)]],
                                         device const uint* indices [[buffer(3)]],
                                         constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(4)]],
                                         device atomic_uint* error [[buffer(7)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    planar_v3_detail::planar_q4k_ordered_batch_impl<false>(
        down_weights, down_weights, expert_hidden, expert_down, a, indices, error, group, sg, lane);
}

kernel void planar_q4k_gate_up_swiglu_rows(device const uchar* pair_lo [[buffer(0)]],
                                           device const uchar* pair_hi [[buffer(1)]],
                                           device const float* input [[buffer(2)]],
                                           device float* expert_hidden [[buffer(3)]],
                                           device const uint* indices [[buffer(4)]],
                                           constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(5)]],
                                           device atomic_uint* error [[buffer(7)]],
                                           uint3 group [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    planar_v3_detail::planar_q4k_direct_batch_impl<true, 32, 2>(
        pair_lo, pair_hi, input, expert_hidden, a, indices, error, group, sg, lane);
}

kernel void planar_q4k_down_rows(device const uchar* down_weights [[buffer(0)]],
                                 device const float* expert_hidden [[buffer(1)]],
                                 device float* expert_down [[buffer(2)]],
                                 device const uint* indices [[buffer(3)]],
                                 constant planar_v3_detail::PlanarSmallMoeArgs& a [[buffer(4)]],
                                 device atomic_uint* error [[buffer(7)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    if (a.columns == 512u) {
        planar_v3_detail::planar_q4k_direct_batch_impl<false, 16, 4>(
            down_weights, down_weights, expert_hidden, expert_down, a, indices, error, group, sg, lane);
    } else {
        planar_v3_detail::planar_q4k_direct_batch_impl<false, 32, 2>(
            down_weights, down_weights, expert_hidden, expert_down, a, indices, error, group, sg, lane);
    }
}

namespace planar_v3_detail {

union PlanarM32GateUpSmemV3 {
    struct {
        alignas(16) half sa_gate[32 * 32];
        alignas(16) half sa_up[32 * 32];
        alignas(16) half sb[32 * 32];
    } stage;
    struct {
        alignas(16) float gate_out[32 * 32];
        alignas(16) float up_out[32 * 32];
    } epi;
};
static_assert(sizeof(PlanarM32GateUpSmemV3) == 8192, "PlanarM32GateUpSmemV3 8 KiB SRAM budget");

union PlanarM32DownSmemV3 {
    struct {
        alignas(16) half sa[64 * 32];
        alignas(16) half sb[32 * 32];
    } stage;
    alignas(16) float sc[32 * 64];
};
static_assert(sizeof(PlanarM32DownSmemV3) == 8192, "PlanarM32DownSmemV3 8 KiB SRAM budget");

static inline void mma_16x16x32_nt_f16_f32(thread tokspur_m32::Acc16x16& acc,
                                           const threadgroup half* b,
                                           const threadgroup half* a_col) {
    #pragma unroll
    for (uint k = 0; k < 32; k += 8) {
        simdgroup_half8x8 b0, b1, a0, a1;
        simdgroup_load(b0, b + 0u * 32u + k, 32u, ulong2(0, 0), false);
        simdgroup_load(b1, b + 8u * 32u + k, 32u, ulong2(0, 0), false);
        simdgroup_load(a0, a_col + 0u * 32u + k, 32u, ulong2(0, 0), true);
        simdgroup_load(a1, a_col + 8u * 32u + k, 32u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc.c[0][0], b0, a0, acc.c[0][0]);
        simdgroup_multiply_accumulate(acc.c[0][1], b0, a1, acc.c[0][1]);
        simdgroup_multiply_accumulate(acc.c[1][0], b1, a0, acc.c[1][0]);
        simdgroup_multiply_accumulate(acc.c[1][1], b1, a1, acc.c[1][1]);
    }
}

static inline void store_16x16_f32(const thread tokspur_m32::Acc16x16& acc,
                                   threadgroup float* dst_col,
                                   uint dst_stride = 32) {
    simdgroup_store(acc.c[0][0], dst_col + 0u * dst_stride + 0u, dst_stride, ulong2(0, 0), false);
    simdgroup_store(acc.c[0][1], dst_col + 0u * dst_stride + 8u, dst_stride, ulong2(0, 0), false);
    simdgroup_store(acc.c[1][0], dst_col + 8u * dst_stride + 0u, dst_stride, ulong2(0, 0), false);
    simdgroup_store(acc.c[1][1], dst_col + 8u * dst_stride + 8u, dst_stride, ulong2(0, 0), false);
}

// Lossless IEEE-754 power-of-two per-row exponent prescaler so FP16 activation staging preserves
// full FP32/BF16 dynamic range without overflow (> 65504) or underflow while leaving NaN/Inf intact.
static inline void compute_row_pow2_scale_v3(device const float* row,
                                             uint cols,
                                             bool valid,
                                             uint sub,
                                             thread float& out_scale,
                                             thread float& out_inv_scale) {
    float max_abs = 0.0f;
    uint bad = 0u;
    if (valid) {
        for (uint c = sub * 4u; c < cols; c += 16u) {
            const float4 v = float4(*reinterpret_cast<device const packed_float4*>(row + c));
            bad |= (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) ? 1u : 0u;
            max_abs = max(max_abs, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        }
    }
    bad |= simd_shuffle_xor(bad, 1u);
    bad |= simd_shuffle_xor(bad, 2u);
    max_abs = max(max_abs, simd_shuffle_xor(max_abs, 1u));
    max_abs = max(max_abs, simd_shuffle_xor(max_abs, 2u));
    float sc = 1.0f, inv_sc = 1.0f;
    if (valid && bad == 0u && (max_abs > 2048.0f || (max_abs > 0.0f && max_abs < (1.0f / 2048.0f)))) {
        const uint exp_bits = (as_type<uint>(max_abs) >> 23u) & 0xffu;
        if (exp_bits >= 1u && exp_bits <= 254u) {
            const int shift = clamp(int(exp_bits) - 137, -110, 110);
            sc = as_type<float>(uint(127 + shift) << 23u);
            inv_sc = as_type<float>(uint(127 - shift) << 23u);
        }
    }
    out_scale = sc;
    out_inv_scale = inv_sc;
}

} // namespace planar_v3_detail

// Metal 3.2 grouped MoE co-located gate + up + SwiGLU kernel (m = 1..2048).
// 128 threads (4 SGs: SGs 0..1 = gate, SGs 2..3 = up; 32 hidden cols/TG; 8 KiB SRAM).
kernel void planar_grouped_moe_gate_up_swiglu_v3_m32(device const uchar* pair_lo [[buffer(0)]],
                                                     device const uchar* pair_hi [[buffer(1)]],
                                                     device const uchar* input_bytes [[buffer(2)]],
                                                     device uchar* output_buf [[buffer(3)]],
                                                     constant planar_v3_detail::PlanarNaxMoeArgs& a [[buffer(4)]],
                                                     device const uint* ids [[buffer(5)]],
                                                     device const uint* map [[buffer(6)]],
                                                     device atomic_uint* error [[buffer(7)]],
                                                     device const uint* tasks [[buffer(8)]],
                                                     device const uint* counts [[buffer(9)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     ushort tid [[thread_index_in_threadgroup]],
                                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup planar_v3_detail::PlanarM32GateUpSmemV3 smem;
    threadgroup uint rids[32];
    threadgroup float row_scale[32];

    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    if ((planar_encoding != 7u && planar_encoding != 8u && planar_encoding != 12u && planar_encoding != 13u) ||
        !a.tokens || !a.selected || !a.experts || a.experts % 2u != 0u ||
        !a.columns || a.columns % block_cols != 0u || !a.rows || a.rows % 32u != 0u ||
        tasks[0] > a.maximum_tasks || tasks[1] != a.tokens * a.selected) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint first_col = group.x * 32u;
    if (group.y >= tasks[0] || first_col >= a.rows) return;

    const uint expert = tasks[2u + 2u * group.y];
    const uint start = tasks[3u + 2u * group.y];
    if (expert >= a.experts || start >= a.tokens || counts[expert] > a.tokens || start >= counts[expert]) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint n = min(32u, counts[expert] - start);
    if (tid < 32u) {
        rids[tid] = (tid < n)
            ? planar_v3_detail::route_index_v3(ids, map, expert, start + tid, a.tokens, a.selected, error)
            : UINT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_experts = a.experts >> 1u;
    device const uchar* half_base = (expert < half_experts) ? pair_lo : pair_hi;
    const uint local_e = (expert < half_experts) ? expert : (expert - half_experts);
    device const uchar* gate_exp = half_base + ulong(2u * local_e) * a.planar_expert_bytes;
    device const uchar* up_exp = gate_exp + a.planar_expert_bytes;

    const bool decode_up = tid >= 64u;
    const uint t_half = decode_up ? (uint(tid) - 64u) : uint(tid);
    const uint local_col = t_half >> 1u;
    const uint ai = t_half & 1u;
    const uint out_row = first_col + local_col;
    const bool live_col = out_row < a.rows;
    const uint blocks_per_row = a.columns / block_cols;
    device const uchar* my_exp = decode_up ? up_exp : gate_exp;

    const uint br = uint(tid) >> 2u;
    const uint sub = uint(tid) & 3u;
    const uint bi = sub * 8u;
    const uint br_rid = (br < n) ? rids[br] : UINT_MAX;
    const uint input_row = (br_rid != UINT_MAX) ? (br_rid / a.selected) : 0u;
    device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(input_row) * a.input_stride_bytes);
    float br_scale = 1.0f, br_inv_scale = 1.0f;
    planar_v3_detail::compute_row_pow2_scale_v3(x_row, a.columns, br_rid != UINT_MAX, sub, br_scale, br_inv_scale);
    if (sub == 0u) row_scale[br] = br_scale;

    const bool sg_is_up = sg >= 2u;
    const uint sg_col_half = (uint(sg) & 1u) * 16u;
    tokspur_m32::Acc16x16 acc_lo = tokspur_m32::zero_16x16();
    tokspur_m32::Acc16x16 acc_hi = tokspur_m32::zero_16x16();
    const bool has_hi = n > 16u;

    for (uint k = 0u; k < a.columns; k += 32u) {
        const half4x4 w16 = planar_v3_detail::decode16_planar_v3(
            my_exp, live_col ? out_row : 0u, (k >> 4u) + ai, blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live_col);
        threadgroup half* sa_dst = (decode_up ? smem.stage.sa_up : smem.stage.sa_gate) + local_col * 32u + ai * 16u;
        #pragma unroll
        for (ushort i = 0; i < 16; ++i) {
            sa_dst[i] = w16[i / 4][i % 4];
        }
        #pragma unroll
        for (ushort i = 0; i < 8; ++i) {
            const float fv = (br_rid != UINT_MAX) ? (x_row[k + bi + i] * br_inv_scale) : 0.0f;
            smem.stage.sb[br * 32u + bi + i] = half(fv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup half* my_sa = (sg_is_up ? smem.stage.sa_up : smem.stage.sa_gate) + sg_col_half * 32u;
        planar_v3_detail::mma_16x16x32_nt_f16_f32(acc_lo, smem.stage.sb, my_sa);
        if (has_hi) {
            planar_v3_detail::mma_16x16x32_nt_f16_f32(acc_hi, smem.stage.sb + 16u * 32u, my_sa);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_epi = (sg_is_up ? smem.epi.up_out : smem.epi.gate_out) + sg_col_half;
    planar_v3_detail::store_16x16_f32(acc_lo, my_epi, 32u);
    if (has_hi) {
        planar_v3_detail::store_16x16_f32(acc_hi, my_epi + 16u * 32u, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < n * 32u; idx += 128u) {
        const uint r = idx >> 5u;
        const uint c = idx & 31u;
        const uint col_out = first_col + c;
        const uint rid = rids[r];
        if (col_out < a.rows) {
            const float rs = row_scale[r];
            const float g = smem.epi.gate_out[idx] * rs;
            const float u = smem.epi.up_out[idx] * rs;
            const float val = (rid != UINT_MAX) ? ((g * planar_v3_detail::sigmoid_f32(g)) * u) : 0.0f;
            if (a.write_bf16_gathered) {
                device float* task_h = reinterpret_cast<device float*>(output_buf);
                task_h[(ulong(group.y) * 32ul + r) * a.rows + col_out] = val;
            } else if (rid != UINT_MAX) {
                device float* y = reinterpret_cast<device float*>(output_buf + ulong(rid) * a.output_stride_bytes);
                y[col_out] = val;
            }
        }
    }
}

// Metal 3.2 grouped MoE planar down projection (m = 1..2048).
// 128 threads (4 cooperative SGs, 64 output cols/TG, 8 KiB SRAM).
kernel void planar_grouped_moe_down_v3_m32(device const uchar* down_weights [[buffer(0)]],
                                           device const uchar* hidden_bytes [[buffer(1)]],
                                           device float* output [[buffer(2)]],
                                           constant planar_v3_detail::PlanarNaxMoeArgs& a [[buffer(3)]],
                                           device const uint* ids [[buffer(4)]],
                                           device const uint* map [[buffer(6)]],
                                           device atomic_uint* error [[buffer(7)]],
                                           device const uint* tasks [[buffer(8)]],
                                           device const uint* counts [[buffer(9)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup planar_v3_detail::PlanarM32DownSmemV3 smem;
    threadgroup uint rids[32];
    threadgroup float row_scale[32];

    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    if ((planar_encoding != 7u && planar_encoding != 8u && planar_encoding != 12u && planar_encoding != 13u) ||
        !a.tokens || !a.selected || !a.experts ||
        !a.columns || a.columns % block_cols != 0u || !a.rows || a.rows % 4u != 0u ||
        tasks[0] > a.maximum_tasks || tasks[1] != a.tokens * a.selected) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint first_col = group.x * 64u;
    if (group.y >= tasks[0] || first_col >= a.rows) return;

    const uint expert = tasks[2u + 2u * group.y];
    const uint start = tasks[3u + 2u * group.y];
    if (expert >= a.experts || start >= a.tokens || counts[expert] > a.tokens || start >= counts[expert]) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint n = min(32u, counts[expert] - start);
    if (tid < 32u) {
        rids[tid] = (tid < n)
            ? planar_v3_detail::route_index_v3(ids, map, expert, start + tid, a.tokens, a.selected, error)
            : UINT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* exp_base = down_weights + ulong(expert) * a.planar_expert_bytes;
    const uint nr0 = min(64u, a.rows - first_col);
    const uint local_col = uint(tid) >> 1u;
    const uint ai = uint(tid) & 1u;
    const bool live_col = local_col < nr0;
    const uint out_row = first_col + (live_col ? local_col : 0u);
    const uint blocks_per_row = a.columns / block_cols;

    const uint br = uint(tid) >> 2u;
    const uint sub = uint(tid) & 3u;
    const uint bi = sub * 8u;
    const uint br_rid = (br < n) ? rids[br] : UINT_MAX;
    device const float* h_row = (a.input_stride_bytes == 0ul)
        ? (reinterpret_cast<device const float*>(hidden_bytes) + (ulong(group.y) * 32ul + br) * a.columns)
        : reinterpret_cast<device const float*>(hidden_bytes + ulong(br_rid != UINT_MAX ? br_rid : 0u) * a.input_stride_bytes);
    float br_scale = 1.0f, br_inv_scale = 1.0f;
    planar_v3_detail::compute_row_pow2_scale_v3(h_row, a.columns, br_rid != UINT_MAX, sub, br_scale, br_inv_scale);
    if (sub == 0u) row_scale[br] = br_scale;

    tokspur_m32::Acc16x16 c0 = tokspur_m32::zero_16x16();
    tokspur_m32::Acc16x16 c1 = tokspur_m32::zero_16x16();
    const bool has_hi = n > 16u;

    for (uint k = 0u; k < a.columns; k += 32u) {
        const half4x4 w16 = planar_v3_detail::decode16_planar_v3(
            exp_base, out_row, (k >> 4u) + ai, blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live_col);
        threadgroup half* sa_dst = smem.stage.sa + local_col * 32u + ai * 16u;
        #pragma unroll
        for (ushort i = 0; i < 16; ++i) {
            sa_dst[i] = w16[i / 4][i % 4];
        }
        #pragma unroll
        for (ushort i = 0; i < 8; ++i) {
            const float fv = (br_rid != UINT_MAX) ? (h_row[k + bi + i] * br_inv_scale) : 0.0f;
            smem.stage.sb[br * 32u + bi + i] = half(fv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tokspur_m32::mma_16x64x32_nt_f16_f32(c0, smem.stage.sb, smem.stage.sa, sg, 32u, 32u);
        if (has_hi) {
            tokspur_m32::mma_16x64x32_nt_f16_f32(c1, smem.stage.sb + 16u * 32u, smem.stage.sa, sg, 32u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tokspur_m32::store_16x64_f32(c0, smem.sc, sg, 64u);
    if (has_hi) {
        tokspur_m32::store_16x64_f32(c1, smem.sc + 16u * 64u, sg, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < n; r += 4u) {
        const uint rid = rids[r];
        if (rid == UINT_MAX) continue;
        const float rs = row_scale[r];
        device float* y = reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(output) + ulong(rid) * a.output_stride_bytes);
        for (uint c = lane; c < nr0; c += 32u) {
            y[first_col + c] = smem.sc[r * 64u + c] * rs;
        }
    }
}
