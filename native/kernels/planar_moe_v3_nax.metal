// Lossless planar weight pack v3 (tokspur-pack-v3) Metal 4.0 NAX TensorOps kernels.
// Each kernel uses its own operand precision and reduction order.
// Pack certification checks scales and FP16 weight conversion. The GPU reports invalid route indices and propagates nonfinite activations to the output checks.
#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint planar_encoding [[function_constant(0)]]; // 7 (Q5_1), 8 (Q8_0), 12 (Q4_K), 13 (Q5_K)

#ifndef TOKSPUR_PRIVATE_PLANAR_COLUMN32
#define TOKSPUR_PRIVATE_PLANAR_COLUMN32 1
#endif

#ifndef TOKSPUR_PRIVATE_PLANAR_GU_STAGE64
#define TOKSPUR_PRIVATE_PLANAR_GU_STAGE64 TOKSPUR_PRIVATE_PLANAR_COLUMN32
#endif
#if TOKSPUR_PRIVATE_PLANAR_GU_STAGE64 && !TOKSPUR_PRIVATE_PLANAR_COLUMN32
#error TOKSPUR_PRIVATE_PLANAR_GU_STAGE64 requires TOKSPUR_PRIVATE_PLANAR_COLUMN32
#endif

namespace planar_v3_detail {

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

static inline void store_down_elem_v3(device float* output, ulong stride_bytes, uint write_bf16, uint rid, uint col_out, float val) {
    if (write_bf16) {
        reinterpret_cast<device bfloat*>(reinterpret_cast<device uchar*>(output) + ulong(rid) * (stride_bytes >> 1u))[col_out] = bfloat(val);
    } else {
        reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(output) + ulong(rid) * stride_bytes)[col_out] = val;
    }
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

#if !TOKSPUR_PRIVATE_PLANAR_COLUMN32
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
#endif

#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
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

union PlanarNaxGateUpSmemV3 {
    alignas(16) half b_stage[2][32 * 32];
    alignas(16) float gate_reg[32 * 32];
};
static_assert(sizeof(PlanarNaxGateUpSmemV3) == 4096, "PlanarNaxGateUpSmemV3 4 KiB per 2-SG TG (8 TGs/core)");

union PlanarNaxDownSmemV3 {
    alignas(16) half b_stage64[32 * 64];
    alignas(16) half b_stage32[2][32 * 32];
    alignas(16) float epi[32 * 32];
};
static_assert(sizeof(PlanarNaxDownSmemV3) == 4096, "PlanarNaxDownSmemV3 4 KiB per 2-SG TG (8 TGs/core)");

__attribute__((noinline))
static void run_col_grouped_moe_gate_up_swiglu_v3(
    device const uchar* gate_exp,
    device const uchar* up_exp,
    device const bfloat* task_input,
    device uchar* output_buf,
    constant PlanarNaxMoeArgs& a,
    ulong task_row_base,
    uint first_col,
    uint n,
    uint rid0,
    uint rid1,
    ushort tid
) {
    const ushort quad_id = tid >> 2u;
    const ushort qlane = tid & 3u;
    const uint blocks_per_row = a.columns / 256u;
    const uint grp0 = uint(qlane) * 2u;
    const uint grp1 = grp0 + 1u;

    for (ushort pass = 0; pass < 2; ++pass) {
        const uint col_out = first_col + uint(pass) * 16u + uint(quad_id);
        const bool col_valid = col_out < a.rows;
        float g_sum0 = 0.0f, u_sum0 = 0.0f;
        float g_sum1 = 0.0f, u_sum1 = 0.0f;
        if (col_valid) {
            for (uint sb = 0u; sb < blocks_per_row; ++sb) {
                const ulong blk = ulong(col_out) * blocks_per_row + sb;
                const half2 gdm = reinterpret_cast<device const half2*>(gate_exp + a.dm_offset)[blk];
                const half2 udm = reinterpret_cast<device const half2*>(up_exp + a.dm_offset)[blk];
                const float gd_f = float(gdm.x), gm_f = float(gdm.y);
                const float ud_f = float(udm.x), um_f = float(udm.y);

                const ushort gsc01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul)[qlane];
                const ushort gmn01 = reinterpret_cast<device const ushort*>(gate_exp + a.sm_offset + blk * 16ul + 8ul)[qlane];
                const ushort usc01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul)[qlane];
                const ushort umn01 = reinterpret_cast<device const ushort*>(up_exp + a.sm_offset + blk * 16ul + 8ul)[qlane];
                const float g_dl0 = gd_f * float(gsc01 & 0xffu), g_dl1 = gd_f * float(gsc01 >> 8u);
                const float g_ml0 = gm_f * float(gmn01 & 0xffu), g_ml1 = gm_f * float(gmn01 >> 8u);
                const float u_dl0 = ud_f * float(usc01 & 0xffu), u_dl1 = ud_f * float(usc01 >> 8u);
                const float u_ml0 = um_f * float(umn01 & 0xffu), u_ml1 = um_f * float(umn01 >> 8u);

                device const uint2* gq_ptr = reinterpret_cast<device const uint2*>(
                    gate_exp + a.qs_offset + blk * 128ul + ulong(qlane) * 32ul);
                device const uint2* uq_ptr = reinterpret_cast<device const uint2*>(
                    up_exp + a.qs_offset + blk * 128ul + ulong(qlane) * 32ul);
                device const uint2* gqh_ptr = reinterpret_cast<device const uint2*>(gate_exp + a.qh_offset + blk * 32ul);
                device const uint2* uqh_ptr = reinterpret_cast<device const uint2*>(up_exp + a.qh_offset + blk * 32ul);

                const uint x_off = sb * 256u + uint(qlane) * 64u;
                device const bfloat* x_r0 = task_input + x_off;
                device const bfloat* x_r1 = task_input + a.columns + x_off;

                float gd0_0 = 0.0f, gd1_0 = 0.0f, ud0_0 = 0.0f, ud1_0 = 0.0f, sx0_0 = 0.0f, sx1_0 = 0.0f;
                float gd0_1 = 0.0f, gd1_1 = 0.0f, ud0_1 = 0.0f, ud1_1 = 0.0f, sx0_1 = 0.0f, sx1_1 = 0.0f;

                #pragma unroll
                for (ushort ir = 0; ir < 4; ++ir) {
                    uchar4 gq0_lo, gq0_hi, gq1_lo, gq1_hi;
                    uchar4 uq0_lo, uq0_hi, uq1_lo, uq1_hi;
                    const uint2 gqh_u2 = (planar_encoding == 13u) ? gqh_ptr[ir] : uint2(0u);
                    const uint2 uqh_u2 = (planar_encoding == 13u) ? uqh_ptr[ir] : uint2(0u);
                    unpack_q4k_u8_pair_v3(gq_ptr[ir], gqh_u2, grp0, grp1, gq0_lo, gq0_hi, gq1_lo, gq1_hi);
                    unpack_q4k_u8_pair_v3(uq_ptr[ir], uqh_u2, grp0, grp1, uq0_lo, uq0_hi, uq1_lo, uq1_hi);

                    const uint sub_off = uint(ir) * 8u;
                    const float4 x00_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + sub_off));
                    const float4 x00_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + sub_off + 4u));
                    const float4 x01_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + 32u + sub_off));
                    const float4 x01_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + 36u + sub_off));
                    sx0_0 += (x00_lo.x + x00_lo.y + x00_lo.z + x00_lo.w) + (x00_hi.x + x00_hi.y + x00_hi.z + x00_hi.w);
                    sx1_0 += (x01_lo.x + x01_lo.y + x01_lo.z + x01_lo.w) + (x01_hi.x + x01_hi.y + x01_hi.z + x01_hi.w);
                    gd0_0 += dot8_u8_f32_v3(gq0_lo, gq0_hi, x00_lo, x00_hi);
                    gd1_0 += dot8_u8_f32_v3(gq1_lo, gq1_hi, x01_lo, x01_hi);
                    ud0_0 += dot8_u8_f32_v3(uq0_lo, uq0_hi, x00_lo, x00_hi);
                    ud1_0 += dot8_u8_f32_v3(uq1_lo, uq1_hi, x01_lo, x01_hi);

                    if (n == 2u) {
                        const float4 x10_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + sub_off));
                        const float4 x10_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + sub_off + 4u));
                        const float4 x11_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + 32u + sub_off));
                        const float4 x11_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + 36u + sub_off));
                        sx0_1 += (x10_lo.x + x10_lo.y + x10_lo.z + x10_lo.w) + (x10_hi.x + x10_hi.y + x10_hi.z + x10_hi.w);
                        sx1_1 += (x11_lo.x + x11_lo.y + x11_lo.z + x11_lo.w) + (x11_hi.x + x11_hi.y + x11_hi.z + x11_hi.w);
                        gd0_1 += dot8_u8_f32_v3(gq0_lo, gq0_hi, x10_lo, x10_hi);
                        gd1_1 += dot8_u8_f32_v3(gq1_lo, gq1_hi, x11_lo, x11_hi);
                        ud0_1 += dot8_u8_f32_v3(uq0_lo, uq0_hi, x10_lo, x10_hi);
                        ud1_1 += dot8_u8_f32_v3(uq1_lo, uq1_hi, x11_lo, x11_hi);
                    }
                }

                g_sum0 += (g_dl0 * gd0_0 - g_ml0 * sx0_0) + (g_dl1 * gd1_0 - g_ml1 * sx1_0);
                u_sum0 += (u_dl0 * ud0_0 - u_ml0 * sx0_0) + (u_dl1 * ud1_0 - u_ml1 * sx1_0);
                if (n == 2u) {
                    g_sum1 += (g_dl0 * gd0_1 - g_ml0 * sx0_1) + (g_dl1 * gd1_1 - g_ml1 * sx1_1);
                    u_sum1 += (u_dl0 * ud0_1 - u_ml0 * sx0_1) + (u_dl1 * ud1_1 - u_ml1 * sx1_1);
                }
            }
        }

        g_sum0 += simd_shuffle_xor(g_sum0, 1u); g_sum0 += simd_shuffle_xor(g_sum0, 2u);
        u_sum0 += simd_shuffle_xor(u_sum0, 1u); u_sum0 += simd_shuffle_xor(u_sum0, 2u);
        if (n == 2u) {
            g_sum1 += simd_shuffle_xor(g_sum1, 1u); g_sum1 += simd_shuffle_xor(g_sum1, 2u);
            u_sum1 += simd_shuffle_xor(u_sum1, 1u); u_sum1 += simd_shuffle_xor(u_sum1, 2u);
        }

        if (qlane == 0u && col_valid) {
            if ((a.write_bf16_gathered & 1u) != 0u) {
                device bfloat* gathered_h = reinterpret_cast<device bfloat*>(output_buf);
                device bfloat* dst0 = gathered_h + (task_row_base + 0ul) * a.rows;
                if (rid0 != UINT_MAX) {
                    dst0[col_out] = bfloat((g_sum0 * sigmoid_f32(g_sum0)) * u_sum0);
                } else {
                    dst0[col_out] = bfloat(0);
                }
                device bfloat* dst1 = gathered_h + (task_row_base + 1ul) * a.rows;
                if (n == 2u && rid1 != UINT_MAX) {
                    dst1[col_out] = bfloat((g_sum1 * sigmoid_f32(g_sum1)) * u_sum1);
                } else {
                    dst1[col_out] = bfloat(0);
                }
                #pragma unroll
                for (ushort r = 2; r < 8; ++r) {
                    (gathered_h + (task_row_base + r) * a.rows)[col_out] = bfloat(0);
                }
            } else {
                if (rid0 != UINT_MAX) {
                    reinterpret_cast<device float*>(output_buf + ulong(rid0) * a.output_stride_bytes)[col_out] =
                        (g_sum0 * sigmoid_f32(g_sum0)) * u_sum0;
                }
                if (n == 2u && rid1 != UINT_MAX) {
                    reinterpret_cast<device float*>(output_buf + ulong(rid1) * a.output_stride_bytes)[col_out] =
                        (g_sum1 * sigmoid_f32(g_sum1)) * u_sum1;
                }
            }
        }
    }
}


template <ushort MTile>
static inline void run_nax_grouped_moe_gate_up_swiglu_v3(
    threadgroup PlanarNaxGateUpSmemV3& smem,
    device const uchar* gate_exp,
    device const uchar* up_exp,
    device bfloat* task_input,
    device uchar* output_buf,
    constant PlanarNaxMoeArgs& a,
    ulong task_row_base,
    uint first_col,
    uint n,
    uint my_rid,
    ushort sg,
    ushort lane
) {
    constexpr ushort ColsPerSG = 32, KS = 32;
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
    const ushort local_col = lane;
    const ushort ai = 0u;
#else
    const ushort local_col = lane >> 1u;
    const ushort ai = lane & 1u;
#endif
    const uint out_row0 = first_col + uint(local_col);
#if !TOKSPUR_PRIVATE_PLANAR_COLUMN32
    const uint out_row1 = first_col + 16u + uint(local_col);
    const bool live1 = out_row1 < a.rows;
#endif
    const bool live0 = out_row0 < a.rows;
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    const uint blocks_per_row = a.columns / block_cols;
    device const uchar* exp_src = sg ? up_exp : gate_exp;

    auto a_tensor = tensor(task_input, dextents<int, 2>{int(a.columns), MTile}, array<int, 2>{1, int(a.columns)});
    constexpr auto descriptor = matmul2d_descriptor(
        MTile, ColsPerSG, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision, "BF16/FP16 inputs with exact FP32 accumulation");
    matmul2d<descriptor, execution_simdgroups<1>> operation;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
        smem.b_stage[sg], dextents<int, 2>{KS, ColsPerSG}, array<int, 2>{1, KS});
    auto b0 = bt0.slice<KS, ColsPerSG>(0, 0);
    auto a0 = a_tensor.template slice<KS, MTile>(0, 0);
    auto acc = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint steps = a.columns / KS;
#if TOKSPUR_PRIVATE_PLANAR_GU_STAGE64
    if ((planar_encoding == 12u || planar_encoding == 13u) && a.columns >= 64u) {
        constexpr ushort WindowK = 64;
        threadgroup half* my_dst = smem.b_stage[sg] + uint(local_col) * KS;
        threadgroup half4* low_dst = reinterpret_cast<threadgroup half4*>(my_dst);
        threadgroup half4* high_dst = low_dst + 4u;

        const uint row_idx = live0 ? out_row0 : 0u;
        const uint total_w64 = a.columns / WindowK;
        ulong blk = ulong(row_idx) * blocks_per_row;
        float d = 0.0f, dmin = 0.0f;
        uint4 sm_u4(0u), qlo(0u), qhi(0u), hlo(0u), hhi(0u);
        half4x4 w_lo(0), w_hi(0);
        if (live0) {
            const half2 dm = reinterpret_cast<device const half2*>(exp_src + a.dm_offset)[blk];
            d = float(dm.x); dmin = float(dm.y);
            sm_u4 = *reinterpret_cast<device const uint4*>(exp_src + a.sm_offset + blk * 16ul);
            device const uint4* qs = reinterpret_cast<device const uint4*>(exp_src + a.qs_offset + blk * 128ul);
            qlo = qs[0]; qhi = qs[1];
            if (planar_encoding == 13u) {
                device const uint4* qh = reinterpret_cast<device const uint4*>(exp_src + a.qh_offset + blk * 32ul);
                hlo = qh[0]; hhi = qh[1];
            }
            const float dl0 = d * float(sm_u4.x & 0xffu);
            const float ml0 = dmin * float(sm_u4.z & 0xffu);
            #pragma unroll
            for (ushort w = 0; w < 4; ++w) {
                uchar4 q0 = as_type<uchar4>(qlo[w]) & uchar4(15u);
                uchar4 q1 = as_type<uchar4>(qhi[w]) & uchar4(15u);
                if (planar_encoding == 13u) {
                    q0 |= (as_type<uchar4>(hlo[w]) & uchar4(1u)) << uchar4(4u);
                    q1 |= (as_type<uchar4>(hhi[w]) & uchar4(1u)) << uchar4(4u);
                }
                w_lo[w] = half4(float4(q0) * dl0 - ml0);
                w_hi[w] = half4(float4(q1) * dl0 - ml0);
            }
        } else {
            #pragma unroll
            for (ushort w = 0; w < 4; ++w) { low_dst[w] = half4(0); high_dst[w] = half4(0); }
        }

        for (uint w64 = 0u; w64 < total_w64; ++w64) {
            const uint pair = w64 & 3u;
            const uint pair_shift = (pair & 1u) * 16u;
            const uint sc01 = (((pair < 2u) ? sm_u4.x : sm_u4.y) >> pair_shift) & 0xffffu;
            const uint mn01 = (((pair < 2u) ? sm_u4.z : sm_u4.w) >> pair_shift) & 0xffffu;
            const uint at = w64 * WindowK;

            if (live0) {
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) { low_dst[w] = w_lo[w]; high_dst[w] = w_hi[w]; }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (live0) {
                const uint grp1 = pair * 2u + 1u;
                const float dl1 = d * float((sc01 >> 8u) & 0xffu);
                const float ml1 = dmin * float((mn01 >> 8u) & 0xffu);
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) {
                    uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(4u)) & uchar4(15u);
                    uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(4u)) & uchar4(15u);
                    if (planar_encoding == 13u) {
                        q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp1)) & uchar4(1u)) << uchar4(4u);
                        q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp1)) & uchar4(1u)) << uchar4(4u);
                    }
                    w_lo[w] = half4(float4(q0) * dl1 - ml1);
                    w_hi[w] = half4(float4(q1) * dl1 - ml1);
                }
            }
            auto a_first = a_tensor.template slice<KS, MTile>(int(at), 0);
            operation.run(a_first, b0, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (live0) {
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) { low_dst[w] = w_lo[w]; high_dst[w] = w_hi[w]; }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (live0 && (w64 + 1u < total_w64)) {
                const uint next_w64 = w64 + 1u;
                const uint next_pair = next_w64 & 3u;
                if (next_pair == 0u) {
                    blk = ulong(row_idx) * blocks_per_row + (next_w64 >> 2u);
                    const half2 dm = reinterpret_cast<device const half2*>(exp_src + a.dm_offset)[blk];
                    d = float(dm.x); dmin = float(dm.y);
                    sm_u4 = *reinterpret_cast<device const uint4*>(exp_src + a.sm_offset + blk * 16ul);
                    if (planar_encoding == 13u) {
                        device const uint4* qh = reinterpret_cast<device const uint4*>(exp_src + a.qh_offset + blk * 32ul);
                        hlo = qh[0]; hhi = qh[1];
                    }
                }
                device const uint4* qs = reinterpret_cast<device const uint4*>(exp_src + a.qs_offset + blk * 128ul);
                qlo = qs[next_pair * 2u];
                qhi = qs[next_pair * 2u + 1u];

                const uint next_shift = (next_pair & 1u) * 16u;
                const uint next_sc = (((next_pair < 2u) ? sm_u4.x : sm_u4.y) >> next_shift) & 0xffu;
                const uint next_mn = (((next_pair < 2u) ? sm_u4.z : sm_u4.w) >> next_shift) & 0xffu;
                const uint next_grp0 = next_pair * 2u;
                const float dl0 = d * float(next_sc);
                const float ml0 = dmin * float(next_mn);
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) {
                    uchar4 q0 = as_type<uchar4>(qlo[w]) & uchar4(15u);
                    uchar4 q1 = as_type<uchar4>(qhi[w]) & uchar4(15u);
                    if (planar_encoding == 13u) {
                        q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(next_grp0)) & uchar4(1u)) << uchar4(4u);
                        q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(next_grp0)) & uchar4(1u)) << uchar4(4u);
                    }
                    w_lo[w] = half4(float4(q0) * dl0 - ml0);
                    w_hi[w] = half4(float4(q1) * dl0 - ml0);
                }
            }

            auto a_second = a_tensor.template slice<KS, MTile>(int(at + KS), 0);
            operation.run(a_second, b0, acc);
            if (w64 + 1u < total_w64) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else
#endif
    if (steps > 0u) {
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
        half4x4 w0, w1;
        decode32_planar_v3(exp_src, live0 ? out_row0 : 0u, 0u, blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0, w0, w1);
#else
        half4x4 w0 = decode16_planar_v3(exp_src, live0 ? out_row0 : 0u, uint(ai), blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0);
        half4x4 w1 = decode16_planar_v3(exp_src, live1 ? out_row1 : 0u, uint(ai), blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live1);
#endif

        threadgroup half* plane = smem.b_stage[sg];
        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(plane + uint(local_col) * KS + uint(ai) * 16u);
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
        threadgroup half4* dst1 = dst0 + 4u;
#else
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(plane + uint(16u + local_col) * KS + uint(ai) * 16u);
#endif
        for (uint step = 0u; step < steps; ++step) {
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) { dst0[i] = w0[i]; dst1[i] = w1[i]; }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (step + 1u < steps) {
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
                decode32_planar_v3(exp_src, live0 ? out_row0 : 0u, step + 1u, blocks_per_row,
                    a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0, w0, w1);
#else
                const uint next_ci = (step + 1u) * 2u + uint(ai);
                w0 = decode16_planar_v3(exp_src, live0 ? out_row0 : 0u, next_ci, blocks_per_row,
                    a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0);
                w1 = decode16_planar_v3(exp_src, live1 ? out_row1 : 0u, next_ci, blocks_per_row,
                    a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live1);
#endif
            }
            auto a_slice = a_tensor.template slice<KS, MTile>(int(step * KS), 0);
            operation.run(a_slice, b0, acc);
            if (step + 1u < steps) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            smem.gate_reg[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            const uint pos = uint(idx[1]) * 32u + uint(idx[0]);
            const float g = smem.gate_reg[pos];
            const float u = float(acc[i]);
            smem.gate_reg[pos] = (g * sigmoid_f32(g)) * u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col_out = first_col + uint(lane);
    const bool col_valid = col_out < a.rows;
    if ((a.write_bf16_gathered & 1u) != 0u) {
        device bfloat* gathered_h = reinterpret_cast<device bfloat*>(output_buf);
        for (ushort r = sg; r < MTile; r += 2u) {
            const uint rid = simd_shuffle(my_rid, r);
            if (col_valid) {
                device bfloat* dst_row = gathered_h + (task_row_base + uint(r)) * a.rows;
                dst_row[col_out] = (uint(r) < n && rid != UINT_MAX)
                    ? bfloat(smem.gate_reg[uint(r) * 32u + uint(lane)])
                    : bfloat(0);
            }
        }
    } else {
        const uint r_lim = min(uint(MTile), n);
        for (uint r = uint(sg); r < r_lim; r += 2u) {
            const uint rid = simd_shuffle(my_rid, ushort(r));
            if (col_valid && rid != UINT_MAX) {
                device float* y = reinterpret_cast<device float*>(output_buf + ulong(rid) * a.output_stride_bytes);
                y[col_out] = smem.gate_reg[r * 32u + uint(lane)];
            }
        }
    }
}

__attribute__((noinline))
static void run_col_grouped_moe_down_q51_v3(
    device const uchar* exp_base,
    device const bfloat* task_input,
    device float* output,
    constant PlanarNaxMoeArgs& a,
    uint first_col,
    uint n,
    uint rid0,
    uint rid1,
    ushort tid
) {
    const ushort quad_id = tid >> 2u;
    const ushort qlane = tid & 3u;
    const uint blocks_per_row = a.columns / 32u;

    for (ushort pass = 0; pass < 4; ++pass) {
        const uint col_out = first_col + uint(pass) * 16u + uint(quad_id);
        const bool col_valid = col_out < a.rows;
        float sum0 = 0.0f, sum1 = 0.0f;
        if (col_valid) {
            for (uint b0 = 0u; b0 < blocks_per_row; b0 += 4u) {
                const uint b_idx = b0 + uint(qlane);
                if (b_idx < blocks_per_row) {
                    const ulong blk = ulong(col_out) * blocks_per_row + b_idx;
                    const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                    const float d = float(dm.x), m = float(dm.y);
                    const uint4 q4 = reinterpret_cast<device const uint4*>(exp_base + a.qs_offset)[blk];
                    const uint qh = reinterpret_cast<device const uint*>(exp_base + a.qh_offset)[blk];

                    device const bfloat* x0 = task_input + b_idx * 32u;
                    device const bfloat* x1 = task_input + a.columns + b_idx * 32u;
                    float dot0 = 0.0f, sx0 = 0.0f;
                    float dot1 = 0.0f, sx1 = 0.0f;
                    #pragma unroll
                    for (ushort w = 0; w < 4; ++w) {
                        const uchar4 qb = as_type<uchar4>(q4[w]);
                        const uint qh_lo = qh >> (uint(w) * 4u);
                        const uint qh_hi = qh >> (16u + uint(w) * 4u);
                        const uchar4 q_lo = (qb & uchar4(15u)) |
                            (uchar4(qh_lo & 1u, (qh_lo >> 1u) & 1u, (qh_lo >> 2u) & 1u, (qh_lo >> 3u) & 1u) << uchar4(4u));
                        const uchar4 q_hi = (qb >> uchar4(4u)) |
                            (uchar4(qh_hi & 1u, (qh_hi >> 1u) & 1u, (qh_hi >> 2u) & 1u, (qh_hi >> 3u) & 1u) << uchar4(4u));

                        const float4 xv0_lo = float4(*reinterpret_cast<device const bfloat4*>(x0 + uint(w) * 4u));
                        const float4 xv0_hi = float4(*reinterpret_cast<device const bfloat4*>(x0 + 16u + uint(w) * 4u));
                        sx0 += (xv0_lo.x + xv0_lo.y + xv0_lo.z + xv0_lo.w) + (xv0_hi.x + xv0_hi.y + xv0_hi.z + xv0_hi.w);
                        dot0 += dot8_u8_f32_v3(q_lo, q_hi, xv0_lo, xv0_hi);

                        if (n == 2u) {
                            const float4 xv1_lo = float4(*reinterpret_cast<device const bfloat4*>(x1 + uint(w) * 4u));
                            const float4 xv1_hi = float4(*reinterpret_cast<device const bfloat4*>(x1 + 16u + uint(w) * 4u));
                            sx1 += (xv1_lo.x + xv1_lo.y + xv1_lo.z + xv1_lo.w) + (xv1_hi.x + xv1_hi.y + xv1_hi.z + xv1_hi.w);
                            dot1 += dot8_u8_f32_v3(q_lo, q_hi, xv1_lo, xv1_hi);
                        }
                    }
                    sum0 += d * dot0 + m * sx0;
                    if (n == 2u) sum1 += d * dot1 + m * sx1;
                }
            }
        }
        sum0 += simd_shuffle_xor(sum0, 1u); sum0 += simd_shuffle_xor(sum0, 2u);
        if (n == 2u) { sum1 += simd_shuffle_xor(sum1, 1u); sum1 += simd_shuffle_xor(sum1, 2u); }
        if (qlane == 0u && col_valid) {
            if (rid0 != UINT_MAX) {
                store_down_elem_v3(output, a.output_stride_bytes, a.write_bf16_gathered, rid0, col_out, sum0);
            }
            if (n == 2u && rid1 != UINT_MAX) {
                store_down_elem_v3(output, a.output_stride_bytes, a.write_bf16_gathered, rid1, col_out, sum1);
            }
        }
    }
}

__attribute__((noinline))
static void run_col_grouped_moe_down_q4k_v3(
    device const uchar* exp_base,
    device const bfloat* task_input,
    device float* output,
    constant PlanarNaxMoeArgs& a,
    uint first_col,
    uint n,
    uint rid0,
    uint rid1,
    ushort tid
) {
    const ushort quad_id = tid >> 2u;
    const ushort qlane = tid & 3u;
    const uint blocks_per_row = a.columns / 256u;
    const uint grp0 = uint(qlane) * 2u;
    const uint grp1 = grp0 + 1u;

    for (ushort pass = 0; pass < 4; ++pass) {
        const uint col_out = first_col + uint(pass) * 16u + uint(quad_id);
        const bool col_valid = col_out < a.rows;
        float sum0 = 0.0f, sum1 = 0.0f;
        if (col_valid) {
            for (uint sb = 0u; sb < blocks_per_row; ++sb) {
                const ulong blk = ulong(col_out) * blocks_per_row + sb;
                const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                const float d_f = float(dm.x), m_f = float(dm.y);

                const ushort sc01 = reinterpret_cast<device const ushort*>(exp_base + a.sm_offset + blk * 16ul)[qlane];
                const ushort mn01 = reinterpret_cast<device const ushort*>(exp_base + a.sm_offset + blk * 16ul + 8ul)[qlane];
                const float dl0 = d_f * float(sc01 & 0xffu), dl1 = d_f * float(sc01 >> 8u);
                const float ml0 = m_f * float(mn01 & 0xffu), ml1 = m_f * float(mn01 >> 8u);

                device const uint2* q_ptr = reinterpret_cast<device const uint2*>(
                    exp_base + a.qs_offset + blk * 128ul + ulong(qlane) * 32ul);
                device const uint2* qh_ptr = reinterpret_cast<device const uint2*>(exp_base + a.qh_offset + blk * 32ul);

                const uint x_off = sb * 256u + uint(qlane) * 64u;
                device const bfloat* x_r0 = task_input + x_off;
                device const bfloat* x_r1 = task_input + a.columns + x_off;

                float d0_0 = 0.0f, d1_0 = 0.0f, sx0_0 = 0.0f, sx1_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, sx0_1 = 0.0f, sx1_1 = 0.0f;

                #pragma unroll
                for (ushort ir = 0; ir < 4; ++ir) {
                    uchar4 q0_lo, q0_hi, q1_lo, q1_hi;
                    const uint2 qh_u2 = (planar_encoding == 13u) ? qh_ptr[ir] : uint2(0u);
                    unpack_q4k_u8_pair_v3(q_ptr[ir], qh_u2, grp0, grp1, q0_lo, q0_hi, q1_lo, q1_hi);

                    const uint sub_off = uint(ir) * 8u;
                    const float4 x00_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + sub_off));
                    const float4 x00_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + sub_off + 4u));
                    const float4 x01_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + 32u + sub_off));
                    const float4 x01_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r0 + 36u + sub_off));
                    sx0_0 += (x00_lo.x + x00_lo.y + x00_lo.z + x00_lo.w) + (x00_hi.x + x00_hi.y + x00_hi.z + x00_hi.w);
                    sx1_0 += (x01_lo.x + x01_lo.y + x01_lo.z + x01_lo.w) + (x01_hi.x + x01_hi.y + x01_hi.z + x01_hi.w);
                    d0_0 += dot8_u8_f32_v3(q0_lo, q0_hi, x00_lo, x00_hi);
                    d1_0 += dot8_u8_f32_v3(q1_lo, q1_hi, x01_lo, x01_hi);

                    if (n == 2u) {
                        const float4 x10_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + sub_off));
                        const float4 x10_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + sub_off + 4u));
                        const float4 x11_lo = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + 32u + sub_off));
                        const float4 x11_hi = float4(*reinterpret_cast<device const bfloat4*>(x_r1 + 36u + sub_off));
                        sx0_1 += (x10_lo.x + x10_lo.y + x10_lo.z + x10_lo.w) + (x10_hi.x + x10_hi.y + x10_hi.z + x10_hi.w);
                        sx1_1 += (x11_lo.x + x11_lo.y + x11_lo.z + x11_lo.w) + (x11_hi.x + x11_hi.y + x11_hi.z + x11_hi.w);
                        d0_1 += dot8_u8_f32_v3(q0_lo, q0_hi, x10_lo, x10_hi);
                        d1_1 += dot8_u8_f32_v3(q1_lo, q1_hi, x11_lo, x11_hi);
                    }
                }

                sum0 += (dl0 * d0_0 - ml0 * sx0_0) + (dl1 * d1_0 - ml1 * sx1_0);
                if (n == 2u) {
                    sum1 += (dl0 * d0_1 - ml0 * sx0_1) + (dl1 * d1_1 - ml1 * sx1_1);
                }
            }
        }

        sum0 += simd_shuffle_xor(sum0, 1u); sum0 += simd_shuffle_xor(sum0, 2u);
        if (n == 2u) { sum1 += simd_shuffle_xor(sum1, 1u); sum1 += simd_shuffle_xor(sum1, 2u); }
        if (qlane == 0u && col_valid) {
            if (rid0 != UINT_MAX) {
                store_down_elem_v3(output, a.output_stride_bytes, a.write_bf16_gathered, rid0, col_out, sum0);
            }
            if (n == 2u && rid1 != UINT_MAX) {
                store_down_elem_v3(output, a.output_stride_bytes, a.write_bf16_gathered, rid1, col_out, sum1);
            }
        }
    }
}

template <ushort MTile>
static inline void run_nax_grouped_moe_down_k32_v3(
    threadgroup half* b_stage,
    device const uchar* exp_base,
    device bfloat* task_input,
    device float* output,
    constant PlanarNaxMoeArgs& a,
    uint sg_first_col,
    uint n,
    uint my_rid,
    ushort lane
) {
    constexpr ushort ColsPerSG = 32, KS = 32;
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
    const ushort local_col = lane;
    const ushort ai = 0u;
#else
    const ushort local_col = lane >> 1u;
    const ushort ai = lane & 1u;
#endif
    const uint out_row0 = sg_first_col + uint(local_col);
#if !TOKSPUR_PRIVATE_PLANAR_COLUMN32
    const uint out_row1 = sg_first_col + 16u + uint(local_col);
    const bool live1 = out_row1 < a.rows;
#endif
    const bool live0 = out_row0 < a.rows;
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    const uint blocks_per_row = a.columns / block_cols;

    auto a_tensor = tensor(task_input, dextents<int, 2>{int(a.columns), MTile}, array<int, 2>{1, int(a.columns)});
    constexpr auto descriptor = matmul2d_descriptor(
        MTile, ColsPerSG, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision, "BF16/FP16 inputs with exact FP32 accumulation");
    matmul2d<descriptor, execution_simdgroups<1>> operation;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
        b_stage, dextents<int, 2>{KS, ColsPerSG}, array<int, 2>{1, KS});
    auto b0 = bt0.slice<KS, ColsPerSG>(0, 0);
    auto a0 = a_tensor.template slice<KS, MTile>(0, 0);
    auto acc = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint steps = a.columns / KS;
    if (steps > 0u) {
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
        half4x4 w0, w1;
        decode32_planar_v3(exp_base, live0 ? out_row0 : 0u, 0u, blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0, w0, w1);
#else
        half4x4 w0 = decode16_planar_v3(exp_base, live0 ? out_row0 : 0u, uint(ai), blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0);
        half4x4 w1 = decode16_planar_v3(exp_base, live1 ? out_row1 : 0u, uint(ai), blocks_per_row,
            a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live1);
#endif

        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(b_stage + uint(local_col) * KS + uint(ai) * 16u);
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
        threadgroup half4* dst1 = dst0 + 4u;
#else
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(b_stage + uint(16u + local_col) * KS + uint(ai) * 16u);
#endif
        for (uint step = 0u; step < steps; ++step) {
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) { dst0[i] = w0[i]; dst1[i] = w1[i]; }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (step + 1u < steps) {
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
                decode32_planar_v3(exp_base, live0 ? out_row0 : 0u, step + 1u, blocks_per_row,
                    a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0, w0, w1);
#else
                const uint next_ci = (step + 1u) * 2u + uint(ai);
                w0 = decode16_planar_v3(exp_base, live0 ? out_row0 : 0u, next_ci, blocks_per_row,
                    a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live0);
                w1 = decode16_planar_v3(exp_base, live1 ? out_row1 : 0u, next_ci, blocks_per_row,
                    a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live1);
#endif
            }
            auto a_slice = a_tensor.template slice<KS, MTile>(int(step * KS), 0);
            operation.run(a_slice, b0, acc);
            if (step + 1u < steps) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col_out = sg_first_col + uint(idx[0]);
        const uint r = uint(idx[1]);
        const uint rid = simd_shuffle(my_rid, ushort(r));
        if (r < n && rid != UINT_MAX && col_out < a.rows) {
            store_down_elem_v3(output, a.output_stride_bytes, a.write_bf16_gathered, rid, col_out, float(acc[i]));
        }
    }
}

#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
template <typename AccT>
static inline void write_moe_down_tile_coalesced_v3(
    threadgroup PlanarNaxDownSmemV3& smem,
    thread const AccT& acc,
    device float* output,
    constant PlanarNaxMoeArgs& a,
    uint sub_first_col,
    uint valid_rows,
    uint my_rid,
    ushort sg,
    ushort lane
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        smem.epi[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col_out = sub_first_col + uint(lane);
    const bool col_valid = col_out < a.rows;
    const uint m_lim = min(valid_rows, 32u);
    for (uint r = uint(sg); r < m_lim; r += 2u) {
        const uint rid = simd_shuffle(my_rid, ushort(r));
        if (col_valid && rid != UINT_MAX) {
            store_down_elem_v3(output, a.output_stride_bytes, a.write_bf16_gathered, rid, col_out, smem.epi[r * 32u + uint(lane)]);
        }
    }
}

template <ushort MTile>
static inline void run_nax_grouped_moe_down_k64_v3(
    threadgroup PlanarNaxDownSmemV3& smem,
    device const uchar* exp_base,
    device bfloat* task_input,
    device float* output,
    constant PlanarNaxMoeArgs& a,
    uint first_col,
    uint n,
    uint my_rid,
    ushort sg,
    ushort lane
) {
    constexpr ushort Cols = 32, KS = 64;
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    const uint blocks_per_row = a.columns / block_cols;
    const uint steps64 = a.columns / KS;

    auto a_tensor = tensor(task_input, dextents<int, 2>{int(a.columns), MTile}, array<int, 2>{1, int(a.columns)});
    constexpr auto descriptor = matmul2d_descriptor(
        MTile, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision, "BF16/FP16 inputs with exact FP32 accumulation");
    matmul2d<descriptor, execution_simdgroups<2>> operation;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
        smem.b_stage64, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(smem.b_stage64 + uint(lane) * KS + uint(sg) * 32u);
    threadgroup half4* dst1 = dst0 + 4u;

    for (ushort sub_col = 0u; sub_col < 2u; ++sub_col) {
        const uint sub_first_col = first_col + uint(sub_col) * 32u;
        if (sub_first_col >= a.rows) break;
        if (sub_col == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint out_row = sub_first_col + uint(lane);
        const bool live = out_row < a.rows;
        auto a0 = a_tensor.template slice<KS, MTile>(0, 0);
        auto acc = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        if (planar_encoding == 12u || planar_encoding == 13u) {
            const uint row_idx = live ? out_row : 0u;
            const uint nib_shift = uint(sg) * 4u;
            const uint byte_shift = uint(sg) * 8u;
            ulong blk = ulong(row_idx) * blocks_per_row;
            float d = 0.0f, dmin = 0.0f;
            uint4 sm_u4(0u), hlo(0u), hhi(0u);
            half4x4 w0(0), w1(0);
            if (live) {
                const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                d = float(dm.x); dmin = float(dm.y);
                sm_u4 = *reinterpret_cast<device const uint4*>(exp_base + a.sm_offset + blk * 16ul);
                device const uint4* qs = reinterpret_cast<device const uint4*>(exp_base + a.qs_offset + blk * 128ul);
                const uint4 qlo = qs[0], qhi = qs[1];
                if (planar_encoding == 13u) {
                    device const uint4* qh = reinterpret_cast<device const uint4*>(exp_base + a.qh_offset + blk * 32ul);
                    hlo = qh[0]; hhi = qh[1];
                }
                const uint grp = uint(sg);
                const float dl = d * float((sm_u4.x >> byte_shift) & 0xffu);
                const float ml = dmin * float((sm_u4.z >> byte_shift) & 0xffu);
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) {
                    uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(nib_shift)) & uchar4(15u);
                    uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(nib_shift)) & uchar4(15u);
                    if (planar_encoding == 13u) {
                        q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                        q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                    }
                    w0[w] = half4(float4(q0) * dl - ml);
                    w1[w] = half4(float4(q1) * dl - ml);
                }
            } else {
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) { dst0[w] = half4(0); dst1[w] = half4(0); }
            }

            for (uint step = 0u; step < steps64; ++step) {
                if (live) {
                    #pragma unroll
                    for (ushort w = 0; w < 4; ++w) { dst0[w] = w0[w]; dst1[w] = w1[w]; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (live && (step + 1u < steps64)) {
                    const uint next_step = step + 1u;
                    const uint next_pair = next_step & 3u;
                    if (next_pair == 0u) {
                        blk = ulong(row_idx) * blocks_per_row + (next_step >> 2u);
                        const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                        d = float(dm.x); dmin = float(dm.y);
                        sm_u4 = *reinterpret_cast<device const uint4*>(exp_base + a.sm_offset + blk * 16ul);
                        if (planar_encoding == 13u) {
                            device const uint4* qh = reinterpret_cast<device const uint4*>(exp_base + a.qh_offset + blk * 32ul);
                            hlo = qh[0]; hhi = qh[1];
                        }
                    }
                    device const uint4* qs = reinterpret_cast<device const uint4*>(exp_base + a.qs_offset + blk * 128ul);
                    const uint4 qlo = qs[next_pair * 2u], qhi = qs[next_pair * 2u + 1u];
                    const uint p_shift = (next_pair & 1u) * 16u + byte_shift;
                    const float dl = d * float((((next_pair < 2u) ? sm_u4.x : sm_u4.y) >> p_shift) & 0xffu);
                    const float ml = dmin * float((((next_pair < 2u) ? sm_u4.z : sm_u4.w) >> p_shift) & 0xffu);
                    const uint grp = next_pair * 2u + uint(sg);
                    #pragma unroll
                    for (ushort w = 0; w < 4; ++w) {
                        uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(nib_shift)) & uchar4(15u);
                        uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(nib_shift)) & uchar4(15u);
                        if (planar_encoding == 13u) {
                            q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                            q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                        }
                        w0[w] = half4(float4(q0) * dl - ml);
                        w1[w] = half4(float4(q1) * dl - ml);
                    }
                }
                auto a_slice = a_tensor.template slice<KS, MTile>(int(step * KS), 0);
                operation.run(a_slice, b0, acc);
                if (step + 1u < steps64) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            half4x4 w0, w1;
            decode32_planar_v3(exp_base, live ? out_row : 0u, uint(sg), blocks_per_row,
                a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live, w0, w1);
            for (uint step = 0u; step < steps64; ++step) {
                #pragma unroll
                for (ushort i = 0; i < 4; ++i) { dst0[i] = w0[i]; dst1[i] = w1[i]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (step + 1u < steps64) {
                    decode32_planar_v3(exp_base, live ? out_row : 0u, (step + 1u) * 2u + uint(sg), blocks_per_row,
                        a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live, w0, w1);
                }
                auto a_slice = a_tensor.template slice<KS, MTile>(int(step * KS), 0);
                operation.run(a_slice, b0, acc);
                if (step + 1u < steps64) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        write_moe_down_tile_coalesced_v3(smem, acc, output, a, sub_first_col, n, my_rid, sg, lane);
    }
}

template <ushort MTile1>
static inline void run_nax_grouped_moe_down_m64_k64_v3(
    threadgroup PlanarNaxDownSmemV3& smem,
    device const uchar* exp_base,
    device bfloat* task_input,
    device float* output,
    constant PlanarNaxMoeArgs& a,
    uint first_col,
    uint n,
    uint my_rid0,
    uint my_rid1,
    ushort sg,
    ushort lane
) {
    constexpr ushort MTile0 = 32, Cols = 32, KS = 64;
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    const uint blocks_per_row = a.columns / block_cols;
    const uint steps64 = a.columns / KS;
    const uint n1 = n - 32u;

    auto a_tensor0 = tensor(task_input, dextents<int, 2>{int(a.columns), MTile0}, array<int, 2>{1, int(a.columns)});
    auto a_tensor1 = tensor(task_input + 32ul * a.columns, dextents<int, 2>{int(a.columns), MTile1}, array<int, 2>{1, int(a.columns)});
    constexpr auto desc0 = matmul2d_descriptor(
        MTile0, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc1 = matmul2d_descriptor(
        MTile1, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!desc0.relaxed_precision && !desc1.relaxed_precision, "BF16/FP16 inputs with exact FP32 accumulation");
    matmul2d<desc0, execution_simdgroups<2>> op0;
    matmul2d<desc1, execution_simdgroups<2>> op1;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
        smem.b_stage64, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(smem.b_stage64 + uint(lane) * KS + uint(sg) * 32u);
    threadgroup half4* dst1 = dst0 + 4u;

    for (ushort sub_col = 0u; sub_col < 2u; ++sub_col) {
        const uint sub_first_col = first_col + uint(sub_col) * 32u;
        if (sub_first_col >= a.rows) break;
        if (sub_col == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint out_row = sub_first_col + uint(lane);
        const bool live = out_row < a.rows;
        auto a0_init = a_tensor0.template slice<KS, MTile0>(0, 0);
        auto a1_init = a_tensor1.template slice<KS, MTile1>(0, 0);
        auto acc0 = op0.template get_destination_cooperative_tensor<decltype(a0_init), decltype(b0), float>();
        auto acc1 = op1.template get_destination_cooperative_tensor<decltype(a1_init), decltype(b0), float>();
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;
        #pragma unroll
        for (ushort i = 0; i < acc1.get_capacity(); ++i) acc1[i] = 0.0f;

        if (planar_encoding == 12u || planar_encoding == 13u) {
            const uint row_idx = live ? out_row : 0u;
            const uint nib_shift = uint(sg) * 4u;
            const uint byte_shift = uint(sg) * 8u;
            ulong blk = ulong(row_idx) * blocks_per_row;
            float d = 0.0f, dmin = 0.0f;
            uint4 sm_u4(0u), hlo(0u), hhi(0u);
            half4x4 w0(0), w1(0);
            if (live) {
                const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                d = float(dm.x); dmin = float(dm.y);
                sm_u4 = *reinterpret_cast<device const uint4*>(exp_base + a.sm_offset + blk * 16ul);
                device const uint4* qs = reinterpret_cast<device const uint4*>(exp_base + a.qs_offset + blk * 128ul);
                const uint4 qlo = qs[0], qhi = qs[1];
                if (planar_encoding == 13u) {
                    device const uint4* qh = reinterpret_cast<device const uint4*>(exp_base + a.qh_offset + blk * 32ul);
                    hlo = qh[0]; hhi = qh[1];
                }
                const uint grp = uint(sg);
                const float dl = d * float((sm_u4.x >> byte_shift) & 0xffu);
                const float ml = dmin * float((sm_u4.z >> byte_shift) & 0xffu);
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) {
                    uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(nib_shift)) & uchar4(15u);
                    uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(nib_shift)) & uchar4(15u);
                    if (planar_encoding == 13u) {
                        q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                        q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                    }
                    w0[w] = half4(float4(q0) * dl - ml);
                    w1[w] = half4(float4(q1) * dl - ml);
                }
            } else {
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) { dst0[w] = half4(0); dst1[w] = half4(0); }
            }

            for (uint step = 0u; step < steps64; ++step) {
                if (live) {
                    #pragma unroll
                    for (ushort w = 0; w < 4; ++w) { dst0[w] = w0[w]; dst1[w] = w1[w]; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (live && (step + 1u < steps64)) {
                    const uint next_step = step + 1u;
                    const uint next_pair = next_step & 3u;
                    if (next_pair == 0u) {
                        blk = ulong(row_idx) * blocks_per_row + (next_step >> 2u);
                        const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                        d = float(dm.x); dmin = float(dm.y);
                        sm_u4 = *reinterpret_cast<device const uint4*>(exp_base + a.sm_offset + blk * 16ul);
                        if (planar_encoding == 13u) {
                            device const uint4* qh = reinterpret_cast<device const uint4*>(exp_base + a.qh_offset + blk * 32ul);
                            hlo = qh[0]; hhi = qh[1];
                        }
                    }
                    device const uint4* qs = reinterpret_cast<device const uint4*>(exp_base + a.qs_offset + blk * 128ul);
                    const uint4 qlo = qs[next_pair * 2u], qhi = qs[next_pair * 2u + 1u];
                    const uint p_shift = (next_pair & 1u) * 16u + byte_shift;
                    const float dl = d * float((((next_pair < 2u) ? sm_u4.x : sm_u4.y) >> p_shift) & 0xffu);
                    const float ml = dmin * float((((next_pair < 2u) ? sm_u4.z : sm_u4.w) >> p_shift) & 0xffu);
                    const uint grp = next_pair * 2u + uint(sg);
                    #pragma unroll
                    for (ushort w = 0; w < 4; ++w) {
                        uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(nib_shift)) & uchar4(15u);
                        uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(nib_shift)) & uchar4(15u);
                        if (planar_encoding == 13u) {
                            q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                            q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                        }
                        w0[w] = half4(float4(q0) * dl - ml);
                        w1[w] = half4(float4(q1) * dl - ml);
                    }
                }
                auto a_slice0 = a_tensor0.template slice<KS, MTile0>(int(step * KS), 0);
                auto a_slice1 = a_tensor1.template slice<KS, MTile1>(int(step * KS), 0);
                op0.run(a_slice0, b0, acc0);
                op1.run(a_slice1, b0, acc1);
                if (step + 1u < steps64) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            half4x4 w0, w1;
            decode32_planar_v3(exp_base, live ? out_row : 0u, uint(sg), blocks_per_row,
                a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live, w0, w1);
            for (uint step = 0u; step < steps64; ++step) {
                #pragma unroll
                for (ushort i = 0; i < 4; ++i) { dst0[i] = w0[i]; dst1[i] = w1[i]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (step + 1u < steps64) {
                    decode32_planar_v3(exp_base, live ? out_row : 0u, (step + 1u) * 2u + uint(sg), blocks_per_row,
                        a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live, w0, w1);
                }
                auto a_slice0 = a_tensor0.template slice<KS, MTile0>(int(step * KS), 0);
                auto a_slice1 = a_tensor1.template slice<KS, MTile1>(int(step * KS), 0);
                op0.run(a_slice0, b0, acc0);
                op1.run(a_slice1, b0, acc1);
                if (step + 1u < steps64) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        write_moe_down_tile_coalesced_v3(smem, acc0, output, a, sub_first_col, 32u, my_rid0, sg, lane);
        write_moe_down_tile_coalesced_v3(smem, acc1, output, a, sub_first_col, n1, my_rid1, sg, lane);
    }
}

template <ushort MTile2>
static inline void run_nax_grouped_moe_down_m96_k64_v3(
    threadgroup PlanarNaxDownSmemV3& smem,
    device const uchar* exp_base,
    device bfloat* task_input,
    device float* output,
    constant PlanarNaxMoeArgs& a,
    uint first_col,
    uint n,
    uint my_rid0,
    uint my_rid1,
    uint my_rid2,
    ushort sg,
    ushort lane
) {
    constexpr ushort MTile0 = 32, MTile1 = 32, Cols = 32, KS = 64;
    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    const uint blocks_per_row = a.columns / block_cols;
    const uint steps64 = a.columns / KS;
    const uint n2 = n - 64u;

    auto a_tensor0 = tensor(task_input, dextents<int, 2>{int(a.columns), MTile0}, array<int, 2>{1, int(a.columns)});
    auto a_tensor1 = tensor(task_input + 32ul * a.columns, dextents<int, 2>{int(a.columns), MTile1}, array<int, 2>{1, int(a.columns)});
    auto a_tensor2 = tensor(task_input + 64ul * a.columns, dextents<int, 2>{int(a.columns), MTile2}, array<int, 2>{1, int(a.columns)});
    constexpr auto desc0 = matmul2d_descriptor(
        MTile0, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc1 = matmul2d_descriptor(
        MTile1, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc2 = matmul2d_descriptor(
        MTile2, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!desc0.relaxed_precision && !desc1.relaxed_precision && !desc2.relaxed_precision,
        "BF16/FP16 inputs with exact FP32 accumulation");
    matmul2d<desc0, execution_simdgroups<2>> op0;
    matmul2d<desc1, execution_simdgroups<2>> op1;
    matmul2d<desc2, execution_simdgroups<2>> op2;

    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
        smem.b_stage64, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(smem.b_stage64 + uint(lane) * KS + uint(sg) * 32u);
    threadgroup half4* dst1 = dst0 + 4u;

    for (ushort sub_col = 0u; sub_col < 2u; ++sub_col) {
        const uint sub_first_col = first_col + uint(sub_col) * 32u;
        if (sub_first_col >= a.rows) break;
        if (sub_col == 1u) threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint out_row = sub_first_col + uint(lane);
        const bool live = out_row < a.rows;
        auto a0_init = a_tensor0.template slice<KS, MTile0>(0, 0);
        auto a1_init = a_tensor1.template slice<KS, MTile1>(0, 0);
        auto a2_init = a_tensor2.template slice<KS, MTile2>(0, 0);
        auto acc0 = op0.template get_destination_cooperative_tensor<decltype(a0_init), decltype(b0), float>();
        auto acc1 = op1.template get_destination_cooperative_tensor<decltype(a1_init), decltype(b0), float>();
        auto acc2 = op2.template get_destination_cooperative_tensor<decltype(a2_init), decltype(b0), float>();
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;
        #pragma unroll
        for (ushort i = 0; i < acc1.get_capacity(); ++i) acc1[i] = 0.0f;
        #pragma unroll
        for (ushort i = 0; i < acc2.get_capacity(); ++i) acc2[i] = 0.0f;

        if (planar_encoding == 12u || planar_encoding == 13u) {
            const uint row_idx = live ? out_row : 0u;
            const uint nib_shift = uint(sg) * 4u;
            const uint byte_shift = uint(sg) * 8u;
            ulong blk = ulong(row_idx) * blocks_per_row;
            float d = 0.0f, dmin = 0.0f;
            uint4 sm_u4(0u), hlo(0u), hhi(0u);
            half4x4 w0(0), w1(0);
            if (live) {
                const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                d = float(dm.x); dmin = float(dm.y);
                sm_u4 = *reinterpret_cast<device const uint4*>(exp_base + a.sm_offset + blk * 16ul);
                device const uint4* qs = reinterpret_cast<device const uint4*>(exp_base + a.qs_offset + blk * 128ul);
                const uint4 qlo = qs[0], qhi = qs[1];
                if (planar_encoding == 13u) {
                    device const uint4* qh = reinterpret_cast<device const uint4*>(exp_base + a.qh_offset + blk * 32ul);
                    hlo = qh[0]; hhi = qh[1];
                }
                const uint grp = uint(sg);
                const float dl = d * float((sm_u4.x >> byte_shift) & 0xffu);
                const float ml = dmin * float((sm_u4.z >> byte_shift) & 0xffu);
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) {
                    uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(nib_shift)) & uchar4(15u);
                    uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(nib_shift)) & uchar4(15u);
                    if (planar_encoding == 13u) {
                        q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                        q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                    }
                    w0[w] = half4(float4(q0) * dl - ml);
                    w1[w] = half4(float4(q1) * dl - ml);
                }
            } else {
                #pragma unroll
                for (ushort w = 0; w < 4; ++w) { dst0[w] = half4(0); dst1[w] = half4(0); }
            }

            for (uint step = 0u; step < steps64; ++step) {
                if (live) {
                    #pragma unroll
                    for (ushort w = 0; w < 4; ++w) { dst0[w] = w0[w]; dst1[w] = w1[w]; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (live && (step + 1u < steps64)) {
                    const uint next_step = step + 1u;
                    const uint next_pair = next_step & 3u;
                    if (next_pair == 0u) {
                        blk = ulong(row_idx) * blocks_per_row + (next_step >> 2u);
                        const half2 dm = reinterpret_cast<device const half2*>(exp_base + a.dm_offset)[blk];
                        d = float(dm.x); dmin = float(dm.y);
                        sm_u4 = *reinterpret_cast<device const uint4*>(exp_base + a.sm_offset + blk * 16ul);
                        if (planar_encoding == 13u) {
                            device const uint4* qh = reinterpret_cast<device const uint4*>(exp_base + a.qh_offset + blk * 32ul);
                            hlo = qh[0]; hhi = qh[1];
                        }
                    }
                    device const uint4* qs = reinterpret_cast<device const uint4*>(exp_base + a.qs_offset + blk * 128ul);
                    const uint4 qlo = qs[next_pair * 2u], qhi = qs[next_pair * 2u + 1u];
                    const uint p_shift = (next_pair & 1u) * 16u + byte_shift;
                    const float dl = d * float((((next_pair < 2u) ? sm_u4.x : sm_u4.y) >> p_shift) & 0xffu);
                    const float ml = dmin * float((((next_pair < 2u) ? sm_u4.z : sm_u4.w) >> p_shift) & 0xffu);
                    const uint grp = next_pair * 2u + uint(sg);
                    #pragma unroll
                    for (ushort w = 0; w < 4; ++w) {
                        uchar4 q0 = (as_type<uchar4>(qlo[w]) >> uchar4(nib_shift)) & uchar4(15u);
                        uchar4 q1 = (as_type<uchar4>(qhi[w]) >> uchar4(nib_shift)) & uchar4(15u);
                        if (planar_encoding == 13u) {
                            q0 |= ((as_type<uchar4>(hlo[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                            q1 |= ((as_type<uchar4>(hhi[w]) >> uchar4(grp)) & uchar4(1u)) << uchar4(4u);
                        }
                        w0[w] = half4(float4(q0) * dl - ml);
                        w1[w] = half4(float4(q1) * dl - ml);
                    }
                }
                auto a_slice0 = a_tensor0.template slice<KS, MTile0>(int(step * KS), 0);
                auto a_slice1 = a_tensor1.template slice<KS, MTile1>(int(step * KS), 0);
                auto a_slice2 = a_tensor2.template slice<KS, MTile2>(int(step * KS), 0);
                op0.run(a_slice0, b0, acc0);
                op1.run(a_slice1, b0, acc1);
                op2.run(a_slice2, b0, acc2);
                if (step + 1u < steps64) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            half4x4 w0, w1;
            decode32_planar_v3(exp_base, live ? out_row : 0u, uint(sg), blocks_per_row,
                a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live, w0, w1);
            for (uint step = 0u; step < steps64; ++step) {
                #pragma unroll
                for (ushort i = 0; i < 4; ++i) { dst0[i] = w0[i]; dst1[i] = w1[i]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (step + 1u < steps64) {
                    decode32_planar_v3(exp_base, live ? out_row : 0u, (step + 1u) * 2u + uint(sg), blocks_per_row,
                        a.qs_offset, a.qh_offset, a.sm_offset, a.dm_offset, live, w0, w1);
                }
                auto a_slice0 = a_tensor0.template slice<KS, MTile0>(int(step * KS), 0);
                auto a_slice1 = a_tensor1.template slice<KS, MTile1>(int(step * KS), 0);
                auto a_slice2 = a_tensor2.template slice<KS, MTile2>(int(step * KS), 0);
                op0.run(a_slice0, b0, acc0);
                op1.run(a_slice1, b0, acc1);
                op2.run(a_slice2, b0, acc2);
                if (step + 1u < steps64) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        write_moe_down_tile_coalesced_v3(smem, acc0, output, a, sub_first_col, 32u, my_rid0, sg, lane);
        write_moe_down_tile_coalesced_v3(smem, acc1, output, a, sub_first_col, 32u, my_rid1, sg, lane);
        write_moe_down_tile_coalesced_v3(smem, acc2, output, a, sub_first_col, n2, my_rid2, sg, lane);
    }
}
#endif

} // namespace planar_v3_detail

kernel void nax_moe_gather_bf16_v3(device const uchar* src [[buffer(0)]],
                                   device bfloat* gathered_x [[buffer(1)]],
                                   constant planar_v3_detail::PlanarNaxMoeArgs& a [[buffer(2)]],
                                   device const uint* ids [[buffer(3)]],
                                   device const uint* map [[buffer(4)]],
                                   device const uint* tasks [[buffer(5)]],
                                   device const uint* counts [[buffer(6)]],
                                   device atomic_uint* error [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint rids[32];
    if (!a.tokens || !a.selected || !a.experts || !a.columns || a.columns % 32u != 0u ||
        tasks[0] > a.maximum_tasks || tasks[1] != a.tokens * a.selected) {
        if (!tid && !group.x && !group.y) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    if (group.y >= tasks[0] || (a.reserved0 != 0u && group.x * 128u >= (a.columns >> 3u))) return;
    const uint expert = tasks[2u + 2u * group.y];
    const uint start = tasks[3u + 2u * group.y];
    if (expert >= a.experts || start >= a.tokens || counts[expert] > a.tokens || start >= counts[expert]) {
        if (!tid && !group.x) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint n = min(32u, counts[expert] - start);
    if (tid < 32u) {
        rids[tid] = (tid < n)
            ? planar_v3_detail::route_index_v3(ids, map, expert, start + tid, a.tokens, a.selected, error)
            : UINT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort padded_n = ((a.write_bf16_gathered & 2u) != 0u || n > 16u) ? 32u : ((n <= 8u) ? 8u : 16u);
    if (a.reserved0 != 0u) {
        const uint octs = a.columns >> 3u;
        device const bfloat* x_bf16 = reinterpret_cast<device const bfloat*>(src);
        for (ushort r = 0; r < padded_n; ++r) {
            device uint4* dst8 = reinterpret_cast<device uint4*>(gathered_x + (ulong(group.y) * 32ul + r) * a.columns);
            const uint rid = rids[r];
            const uint row_tok = (rid != UINT_MAX) ? (rid / a.selected) : UINT_MAX;
            if (uint(r) < n && row_tok < a.tokens) {
                device const uint4* src8 = reinterpret_cast<device const uint4*>(x_bf16 + ulong(row_tok) * a.columns);
                for (uint col8 = group.x * 128u + tid; col8 < octs; col8 += 512u) {
                    dst8[col8] = src8[col8];
                }
            } else {
                for (uint col8 = group.x * 128u + tid; col8 < octs; col8 += 512u) {
                    dst8[col8] = uint4(0u);
                }
            }
        }
    } else {
        const uint quads = a.columns >> 2u;
        const ulong stride_f32 = a.input_stride_bytes / sizeof(float);
        device const float* input = reinterpret_cast<device const float*>(src);
        for (ushort r = 0; r < padded_n; ++r) {
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(gathered_x + (ulong(group.y) * 32ul + r) * a.columns);
            const uint rid = rids[r];
            const uint row_tok = (rid != UINT_MAX) ? (rid / a.selected) : UINT_MAX;
            if (uint(r) < n && row_tok < a.tokens) {
                device const float* src_row = input + ulong(row_tok) * stride_f32;
                for (uint col4 = group.x * 128u + tid; col4 < quads; col4 += 512u) {
                    const float4 v = float4(*reinterpret_cast<device const packed_float4*>(src_row + col4 * 4u));
                    dst4[col4] = bfloat4(v);
                }
            } else {
                for (uint col4 = group.x * 128u + tid; col4 < quads; col4 += 512u) {
                    dst4[col4] = bfloat4(0);
                }
            }
        }
    }
}


kernel void nax_grouped_moe_gate_up_swiglu_v3(device const uchar* pair_lo [[buffer(0)]],
                                              device const uchar* pair_hi [[buffer(1)]],
                                              device bfloat* gathered_x [[buffer(2)]],
                                              device uchar* output_buf [[buffer(3)]],
                                              constant planar_v3_detail::PlanarNaxMoeArgs& a [[buffer(4)]],
                                              device const uint* ids [[buffer(5)]],
                                              device const uint* map [[buffer(6)]],
                                              device atomic_uint* error [[buffer(7)]],
                                              device const uint* tasks [[buffer(8)]],
                                              device const uint* counts [[buffer(9)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup planar_v3_detail::PlanarNaxGateUpSmemV3 smem;
    static_assert(sizeof(smem) <= 4096, "nax_grouped_moe_gate_up_swiglu_v3 4 KiB 8-TG/core occupancy budget");

    const uint block_cols = (planar_encoding == 12u || planar_encoding == 13u) ? 256u : 32u;
    if (!a.tokens || !a.selected || !a.experts || a.experts % 2u != 0u ||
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
    const uint my_rid0 = (uint(lane) < n)
        ? planar_v3_detail::route_index_v3(ids, map, expert, start + uint(lane), a.tokens, a.selected, error)
        : UINT_MAX;

    const uint half_experts = a.experts >> 1u;
    device const uchar* half_base = (expert < half_experts) ? pair_lo : pair_hi;
    const uint local_e = (expert < half_experts) ? expert : (expert - half_experts);
    device const uchar* gate_exp = half_base + ulong(2u * local_e) * a.planar_expert_bytes;
    device const uchar* up_exp = gate_exp + a.planar_expert_bytes;
    const ulong task_row_base = ulong(group.y) * 32ul;
    device bfloat* task_input = gathered_x + task_row_base * a.columns;

    if ((planar_encoding == 12u || planar_encoding == 13u) && n <= 2u) {
        const uint rid0 = simd_broadcast(my_rid0, 0u);
        const uint rid1 = (n == 2u) ? simd_broadcast(my_rid0, 1u) : UINT_MAX;
        planar_v3_detail::run_col_grouped_moe_gate_up_swiglu_v3(
            gate_exp, up_exp, task_input, output_buf, a, task_row_base, first_col, n, rid0, rid1, tid);
    } else if (n <= 8u) {
        planar_v3_detail::run_nax_grouped_moe_gate_up_swiglu_v3<8>(
            smem, gate_exp, up_exp, task_input, output_buf, a, task_row_base, first_col, n, my_rid0, sg, lane);
    } else if (n <= 16u) {
        planar_v3_detail::run_nax_grouped_moe_gate_up_swiglu_v3<16>(
            smem, gate_exp, up_exp, task_input, output_buf, a, task_row_base, first_col, n, my_rid0, sg, lane);
    } else {
        planar_v3_detail::run_nax_grouped_moe_gate_up_swiglu_v3<32>(
            smem, gate_exp, up_exp, task_input, output_buf, a, task_row_base, first_col, n, my_rid0, sg, lane);
    }
}

kernel void nax_grouped_moe_down_v3(device const uchar* down_weights [[buffer(0)]],
                                    device bfloat* gathered_h [[buffer(1)]],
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
    threadgroup planar_v3_detail::PlanarNaxDownSmemV3 smem;
    static_assert(sizeof(smem) <= 4096, "nax_grouped_moe_down_v3 4 KiB 8-TG/core occupancy budget");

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

    const uint packed_e = tasks[2u + 2u * group.y];
    const uint expert = packed_e & 0xffffu;
    const uint base_t32 = packed_e >> 16u;
    const uint start = tasks[3u + 2u * group.y];
    if (expert >= a.experts || base_t32 >= a.maximum_tasks ||
        start >= a.tokens || counts[expert] > a.tokens || start >= counts[expert]) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint max_tile_rows = a.reserved0 ? 96u : 64u;
    const uint n = min(max_tile_rows, counts[expert] - start);
    if (base_t32 + (n - 1u) / 32u >= a.maximum_tasks) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint my_rid0 = (uint(lane) < n)
        ? planar_v3_detail::route_index_v3(ids, map, expert, start + uint(lane), a.tokens, a.selected, error)
        : UINT_MAX;

    device const uchar* exp_base = down_weights + ulong(expert) * a.planar_expert_bytes;
    device bfloat* task_input = gathered_h + (ulong(base_t32) * 32ul) * a.columns;

    if ((planar_encoding == 12u || planar_encoding == 13u) && n <= 2u) {
        const uint rid0 = simd_broadcast(my_rid0, 0u);
        const uint rid1 = (n == 2u) ? simd_broadcast(my_rid0, 1u) : UINT_MAX;
        planar_v3_detail::run_col_grouped_moe_down_q4k_v3(
            exp_base, task_input, output, a, first_col, n, rid0, rid1, tid);
    } else if (planar_encoding == 7u && n <= 2u) {
        const uint rid0 = simd_broadcast(my_rid0, 0u);
        const uint rid1 = (n == 2u) ? simd_broadcast(my_rid0, 1u) : UINT_MAX;
        planar_v3_detail::run_col_grouped_moe_down_q51_v3(
            exp_base, task_input, output, a, first_col, n, rid0, rid1, tid);
    } else if (n <= 32u) {
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
        if ((a.columns & 63u) == 0u) {
            if (n <= 8u) {
                planar_v3_detail::run_nax_grouped_moe_down_k64_v3<8>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, sg, lane);
            } else if (n <= 16u) {
                planar_v3_detail::run_nax_grouped_moe_down_k64_v3<16>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, sg, lane);
            } else {
                planar_v3_detail::run_nax_grouped_moe_down_k64_v3<32>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, sg, lane);
            }
            return;
        }
#endif
        const uint sg_first_col = first_col + uint(sg) * 32u;
        if (sg_first_col < a.rows) {
            if (n <= 8u) {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<8>(
                    smem.b_stage32[sg], exp_base, task_input, output, a, sg_first_col, n, my_rid0, lane);
            } else if (n <= 16u) {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<16>(
                    smem.b_stage32[sg], exp_base, task_input, output, a, sg_first_col, n, my_rid0, lane);
            } else {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<32>(
                    smem.b_stage32[sg], exp_base, task_input, output, a, sg_first_col, n, my_rid0, lane);
            }
        }
    } else if (n <= 64u) {
        const uint n1 = n - 32u;
        const uint my_rid1 = (32u + uint(lane) < n)
            ? planar_v3_detail::route_index_v3(ids, map, expert, start + 32u + uint(lane), a.tokens, a.selected, error)
            : UINT_MAX;
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
        if ((a.columns & 63u) == 0u) {
            if (n1 <= 8u) {
                planar_v3_detail::run_nax_grouped_moe_down_m64_k64_v3<8>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, my_rid1, sg, lane);
            } else if (n1 <= 16u) {
                planar_v3_detail::run_nax_grouped_moe_down_m64_k64_v3<16>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, my_rid1, sg, lane);
            } else {
                planar_v3_detail::run_nax_grouped_moe_down_m64_k64_v3<32>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, my_rid1, sg, lane);
            }
            return;
        }
#endif
        const uint sg_first_col = first_col + uint(sg) * 32u;
        if (sg_first_col < a.rows) {
            planar_v3_detail::run_nax_grouped_moe_down_k32_v3<32>(
                smem.b_stage32[sg], exp_base, task_input, output, a, sg_first_col, 32u, my_rid0, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (n1 <= 8u) {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<8>(
                    smem.b_stage32[sg], exp_base, task_input + 32ul * a.columns, output, a, sg_first_col, n1, my_rid1, lane);
            } else if (n1 <= 16u) {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<16>(
                    smem.b_stage32[sg], exp_base, task_input + 32ul * a.columns, output, a, sg_first_col, n1, my_rid1, lane);
            } else {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<32>(
                    smem.b_stage32[sg], exp_base, task_input + 32ul * a.columns, output, a, sg_first_col, n1, my_rid1, lane);
            }
        }
    } else {
        const uint n2 = n - 64u;
        const uint my_rid1 = planar_v3_detail::route_index_v3(
            ids, map, expert, start + 32u + uint(lane), a.tokens, a.selected, error);
        const uint my_rid2 = (64u + uint(lane) < n)
            ? planar_v3_detail::route_index_v3(ids, map, expert, start + 64u + uint(lane), a.tokens, a.selected, error)
            : UINT_MAX;
#if TOKSPUR_PRIVATE_PLANAR_COLUMN32
        if ((a.columns & 63u) == 0u) {
            if (n2 <= 8u) {
                planar_v3_detail::run_nax_grouped_moe_down_m96_k64_v3<8>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, my_rid1, my_rid2, sg, lane);
            } else if (n2 <= 16u) {
                planar_v3_detail::run_nax_grouped_moe_down_m96_k64_v3<16>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, my_rid1, my_rid2, sg, lane);
            } else {
                planar_v3_detail::run_nax_grouped_moe_down_m96_k64_v3<32>(
                    smem, exp_base, task_input, output, a, first_col, n, my_rid0, my_rid1, my_rid2, sg, lane);
            }
            return;
        }
#endif
        const uint sg_first_col = first_col + uint(sg) * 32u;
        if (sg_first_col < a.rows) {
            planar_v3_detail::run_nax_grouped_moe_down_k32_v3<32>(
                smem.b_stage32[sg], exp_base, task_input, output, a, sg_first_col, 32u, my_rid0, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            planar_v3_detail::run_nax_grouped_moe_down_k32_v3<32>(
                smem.b_stage32[sg], exp_base, task_input + 32ul * a.columns, output, a, sg_first_col, 32u, my_rid1, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (n2 <= 8u) {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<8>(
                    smem.b_stage32[sg], exp_base, task_input + 64ul * a.columns, output, a, sg_first_col, n2, my_rid2, lane);
            } else if (n2 <= 16u) {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<16>(
                    smem.b_stage32[sg], exp_base, task_input + 64ul * a.columns, output, a, sg_first_col, n2, my_rid2, lane);
            } else {
                planar_v3_detail::run_nax_grouped_moe_down_k32_v3<32>(
                    smem.b_stage32[sg], exp_base, task_input + 64ul * a.columns, output, a, sg_first_col, n2, my_rid2, lane);
            }
        }
    }
}
