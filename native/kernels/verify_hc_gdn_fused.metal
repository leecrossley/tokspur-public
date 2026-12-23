// Fused Metal 3.2 verify HC/GDN, indirect task-compaction and router kernels.
// Cross-threadgroup arrival reduction in qwen4_router_detail adapts Splash 1.4.0 split_reduce.h (Apache-2.0, see NOTICE).
#include <metal_stdlib>
using namespace metal;

constant uint kVerifyHcEncoding [[function_constant(0)]];
constant uint kVerifyHcLayout [[function_constant(1)]];

namespace verify_fused_detail {

struct VerifyFusedHcQ8Args {
    uint columns;
    uint rows;
    uint row_bytes;
    uint tokens;
    uint silu_flag;
    float scale;
    uint reserved0;
    uint reserved1;
    ulong input_stride_bytes;
    ulong output_stride_bytes;
};
static_assert(sizeof(VerifyFusedHcQ8Args) == 48, "VerifyFusedHcQ8Args ABI");

struct VerifyFusedGdnGatesF32Args {
    uint rows;
    uint columns;
    uint outputs;
    uint half_groups;
    ulong input_stride_bytes;
    ulong alpha_stride_bytes;
    ulong beta_stride_bytes;
    ulong reserved_stride;
};
static_assert(sizeof(VerifyFusedGdnGatesF32Args) == 48, "VerifyFusedGdnGatesF32Args ABI");

struct VerifyFusedRowsF32Args {
    uint tokens;
    uint columns;
    uint outputs;
    uint splits;
    ulong input_stride_bytes;
    ulong output_stride_bytes;
};
static_assert(sizeof(VerifyFusedRowsF32Args) == 32, "VerifyFusedRowsF32Args ABI");

inline float sigmoid_fused(float x) {
    const float e = exp(x >= 0.0f ? -x : x);
    return (x >= 0.0f ? 1.0f : e) / (1.0f + e);
}

inline void flag_nonfinite(device atomic_uint* error) {
    atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

inline void checked_write(device float* dst, ulong idx, float val, device atomic_uint* error) {
    if (!isfinite(val)) flag_nonfinite(error);
    dst[idx] = val;
}

template <uint T>
inline void hc_staged_q8_block(
    float scale,
    uint byte_val,
    const threadgroup float (&sx)[T][512],
    uint col_local,
    thread float (&sums)[T]) {
    const float w = scale * float(as_type<char>(uchar(byte_val)));
    #pragma unroll
    for (uint i = 0u; i < T; ++i) {
        sums[i] += w * sx[i][col_local];
    }
}

template <uint T>
inline void hc_direct_q8_block(
    float scale,
    uint byte_val,
    device const float* const (&x_rows)[T],
    uint col,
    thread uint& bad,
    thread float (&sums)[T]) {
    const float w = scale * float(as_type<char>(uchar(byte_val)));
    #pragma unroll
    for (uint i = 0u; i < T; ++i) {
        const float xv = x_rows[i][col];
        if (!isfinite(xv)) bad = 1u;
        sums[i] += w * xv;
    }
}

template <uint T>
inline void verify_fused_hc_q8_impl(
    device const uchar* weights,
    device const uchar* input_bytes,
    device uchar* output_bytes,
    constant VerifyFusedHcQ8Args& a,
    device atomic_uint* error,
    uint group,
    ushort tid,
    ushort sg,
    ushort lane,
    threadgroup float (&sx)[T][512]) {
    const bool layout_ok = (kVerifyHcLayout == 0u) ||
        (kVerifyHcLayout == 1u && (a.columns < 512u || (a.columns % 256u) == 0u));
    if (kVerifyHcEncoding != 8u || !layout_ok ||
        a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        !a.rows || a.rows > 65536u || a.tokens != T ||
        a.row_bytes != (a.columns / 32u) * 34u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u) {
        if (!group && !sg && !lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint row = group * 4u + uint(sg);
    device const float* x_rows[T];
    float sums[T];
    #pragma unroll
    for (uint i = 0u; i < T; ++i) {
        x_rows[i] = reinterpret_cast<device const float*>(input_bytes + ulong(i) * a.input_stride_bytes);
        sums[i] = 0.0f;
    }

    const uint blocks = a.columns / 32u;
    const uint full = blocks / 16u;
    uint bad = 0u;

    // Small output row counts (e.g. 10240 -> 320, 80 threadgroups) keep input hot in SLC/L1; skip barriers completely.
    if (a.rows <= 512u) {
        if (row >= a.rows) return;
        device const uchar* data = weights + ulong(row) * a.row_bytes;
        if (kVerifyHcLayout == 0u) {
            for (uint block = 0u; block < blocks; ++block) {
                device const uchar* encoded = data + ulong(block) * 34ul;
                const float w_scale = float(*reinterpret_cast<device const half*>(encoded));
                const float q = float(*reinterpret_cast<device const char*>(encoded + 2u + lane));
                const float w = w_scale * q;
                const uint col = block * 32u + uint(lane);
                #pragma unroll
                for (uint i = 0u; i < T; ++i) {
                    const float xv = x_rows[i][col];
                    if (!isfinite(xv)) bad = 1u;
                    sums[i] += w * xv;
                }
            }
        } else {
            device const half* scales = reinterpret_cast<device const half*>(data);
            device const uchar* quants = data + blocks * 2u;
            for (uint run = 0u; run < full; ++run) {
                const uint b0 = run * 16u;
                const uint4 words = uint4(*reinterpret_cast<device const packed_uint4*>(quants + ulong(run) * 512ul + uint(lane) * 16u));
                #pragma unroll
                for (uint part = 0u; part < 4u; ++part) {
                    const half4 sc4 = half4(*reinterpret_cast<device const packed_half4*>(scales + b0 + part * 4u));
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint col = (b0 + part * 4u + k) * 32u + uint(lane);
                        hc_direct_q8_block<T>(float(sc4[k]), (words[part] >> (8u * k)) & 255u, x_rows, col, bad, sums);
                    }
                }
            }
            const uint rest = blocks - full * 16u;
            if (rest) {
                const uint b0 = full * 16u;
                device const uchar* tail = quants + ulong(full) * 512ul + uint(lane) * rest;
                for (uint k = 0u; k < rest; ++k) {
                    hc_direct_q8_block<T>(float(scales[b0 + k]), uint(tail[k]), x_rows, (b0 + k) * 32u + uint(lane), bad, sums);
                }
            }
        }
        if (simd_or(bad) && !lane) flag_nonfinite(error);
        #pragma unroll
        for (uint i = 0u; i < T; ++i) {
            const float total = simd_sum(sums[i]);
            if (!lane) {
                device float* y_row = reinterpret_cast<device float*>(output_bytes + ulong(i) * a.output_stride_bytes);
                if (a.silu_flag != 0u) {
                    const float x = total * a.scale;
                    if (!isfinite(total) || !isfinite(x)) {
                        flag_nonfinite(error);
                        y_row[row] = x;
                    } else {
                        checked_write(y_row, row, x * sigmoid_fused(x), error);
                    }
                } else {
                    checked_write(y_row, row, total, error);
                }
            }
        }
        return;
    }

    for (uint b0 = 0u; b0 < blocks; b0 += 16u) {
        const uint cnt = min(16u, blocks - b0);
        const uint elems = cnt * 32u;
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint c = uint(tid) + step * 128u;
            if (c < elems) {
                const uint col = b0 * 32u + c;
                #pragma unroll
                for (uint i = 0u; i < T; ++i) {
                    const float xv = x_rows[i][col];
                    if (!isfinite(xv)) bad = 1u;
                    sx[i][c] = xv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < a.rows) {
            device const uchar* data = weights + ulong(row) * a.row_bytes;
            if (kVerifyHcLayout == 0u) {
                for (uint k = 0u; k < cnt; ++k) {
                    const uint block = b0 + k;
                    device const uchar* encoded = data + ulong(block) * 34ul;
                    const float w_scale = float(*reinterpret_cast<device const half*>(encoded));
                    const float q = float(*reinterpret_cast<device const char*>(encoded + 2u + lane));
                    const float w = w_scale * q;
                    const uint col_local = k * 32u + uint(lane);
                    #pragma unroll
                    for (uint i = 0u; i < T; ++i) {
                        sums[i] += w * sx[i][col_local];
                    }
                }
            } else if (cnt == 16u) {
                const uint run = b0 >> 4u;
                device const half* scales = reinterpret_cast<device const half*>(data);
                device const uchar* quants = data + blocks * 2u;
                const uint4 words = uint4(*reinterpret_cast<device const packed_uint4*>(quants + ulong(run) * 512ul + uint(lane) * 16u));
                #pragma unroll
                for (uint part = 0u; part < 4u; ++part) {
                    const half4 sc4 = half4(*reinterpret_cast<device const packed_half4*>(scales + b0 + part * 4u));
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint col_local = (part * 4u + k) * 32u + uint(lane);
                        hc_staged_q8_block<T>(float(sc4[k]), (words[part] >> (8u * k)) & 255u, sx, col_local, sums);
                    }
                }
            } else {
                const uint rest = blocks - full * 16u;
                const uint tail_off = b0 - full * 16u;
                device const half* scales = reinterpret_cast<device const half*>(data);
                device const uchar* tail = data + blocks * 2u + ulong(full) * 512ul + uint(lane) * rest + tail_off;
                if ((cnt % 4u) == 0u) {
                    for (uint k = 0u; k < cnt; k += 4u) {
                        const uint word = *reinterpret_cast<device const uint*>(tail + k);
                        #pragma unroll
                        for (uint sub = 0u; sub < 4u; ++sub) {
                            hc_staged_q8_block<T>(float(scales[b0 + k + sub]), (word >> (8u * sub)) & 255u, sx, (k + sub) * 32u + uint(lane), sums);
                        }
                    }
                } else if ((cnt % 2u) == 0u) {
                    for (uint k = 0u; k < cnt; k += 2u) {
                        const uint word = uint(tail[k]) | (uint(tail[k + 1u]) << 8u);
                        #pragma unroll
                        for (uint sub = 0u; sub < 2u; ++sub) {
                            hc_staged_q8_block<T>(float(scales[b0 + k + sub]), (word >> (8u * sub)) & 255u, sx, (k + sub) * 32u + uint(lane), sums);
                        }
                    }
                } else {
                    for (uint k = 0u; k < cnt; ++k) {
                        hc_staged_q8_block<T>(float(scales[b0 + k]), uint(tail[k]), sx, k * 32u + uint(lane), sums);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_or(bad) && !lane) flag_nonfinite(error);
    if (row >= a.rows) return;

    #pragma unroll
    for (uint i = 0u; i < T; ++i) {
        const float total = simd_sum(sums[i]);
        if (!lane) {
            device float* y_row = reinterpret_cast<device float*>(output_bytes + ulong(i) * a.output_stride_bytes);
            if (a.silu_flag != 0u) {
                const float x = total * a.scale;
                if (!isfinite(total) || !isfinite(x)) {
                    flag_nonfinite(error);
                    y_row[row] = x;
                } else {
                    checked_write(y_row, row, x * sigmoid_fused(x), error);
                }
            } else {
                checked_write(y_row, row, total, error);
            }
        }
    }
}

} // namespace verify_fused_detail

#define VERIFY_FUSED_HC_Q8_KERNEL(T) \
kernel void verify_fused_hc_q8_##T( \
    device const uchar* weights [[buffer(0)]], \
    device const uchar* input_bytes [[buffer(1)]], \
    device uchar* output_bytes [[buffer(2)]], \
    constant verify_fused_detail::VerifyFusedHcQ8Args& a [[buffer(3)]], \
    device atomic_uint* error [[buffer(7)]], \
    uint group [[threadgroup_position_in_grid]], \
    ushort tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sx[T][512]; \
    verify_fused_detail::verify_fused_hc_q8_impl<T>(weights, input_bytes, output_bytes, a, error, group, tid, sg, lane, sx); \
}

VERIFY_FUSED_HC_Q8_KERNEL(1)
VERIFY_FUSED_HC_Q8_KERNEL(2)
VERIFY_FUSED_HC_Q8_KERNEL(3)
VERIFY_FUSED_HC_Q8_KERNEL(4)
VERIFY_FUSED_HC_Q8_KERNEL(5)
VERIFY_FUSED_HC_Q8_KERNEL(6)
VERIFY_FUSED_HC_Q8_KERNEL(7)
VERIFY_FUSED_HC_Q8_KERNEL(8)
#undef VERIFY_FUSED_HC_Q8_KERNEL

// Full-grid multi-row FP32 inject projection + exact split-partial reduction + scale emission (256 threads/TG across (branches, tokens)).
kernel void verify_fused_hc_inject_partials(
    device const float* weights [[buffer(0)]],
    device const float* normalized [[buffer(1)]],
    device float* inject_logits [[buffer(2)]],
    device float* scales [[buffer(3)]],
    constant uint4& shape [[buffer(4)]], // {columns, branches, splits, tokens}
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_part[32];
    const uint columns = shape.x;
    const uint branches = shape.y;
    const uint splits = shape.z;
    const uint tokens = shape.w;
    if (columns < 32u || columns > 65536u || (columns % 32u) != 0u ||
        !branches || branches > 16u || !splits || splits > 32u || !tokens || tokens > 64u) {
        if (!group.x && !group.y && !tid) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        }
        return;
    }

    const uint branch = group.x;
    const uint token = group.y;
    if (branch >= branches || token >= tokens) return;

    device const float* w_row = weights + ulong(branch) * columns;
    device const float* x_row = normalized + ulong(token) * columns;
    const ulong out_idx = ulong(token) * branches + branch;

    if (splits == 1u) {
        if (sg != 0u) return;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint col = uint(lane); col < columns; col += 32u) {
            sum += w_row[col] * x_row[col];
        }
        const float inj = simd_sum(sum);
        if (!lane) {
            verify_fused_detail::checked_write(inject_logits, out_idx, inj, error);
            if (isfinite(inj)) {
                verify_fused_detail::checked_write(scales, out_idx, 2.0f * verify_fused_detail::sigmoid_fused(inj / float(branches)), error);
            }
        }
        return;
    }

    const uint width = ((columns + splits * 32u - 1u) / (splits * 32u)) * 32u;
    for (uint sp = uint(sg); sp < splits; sp += 8u) {
        const uint begin = sp * width;
        const uint end = begin < columns ? min(begin + width, columns) : columns;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint col = begin + uint(lane); col < end; col += 32u) {
            sum += w_row[col] * x_row[col];
        }
        const float part = simd_sum(sum);
        if (!lane) {
            if (!isfinite(part)) verify_fused_detail::flag_nonfinite(error);
            s_part[sp] = part;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float inj = 0.0f;
        for (uint sp = 0u; sp < splits; ++sp) {
            inj += s_part[sp];
        }
        verify_fused_detail::checked_write(inject_logits, out_idx, inj, error);
        if (isfinite(inj)) {
            verify_fused_detail::checked_write(scales, out_idx, 2.0f * verify_fused_detail::sigmoid_fused(inj / float(branches)), error);
        }
    }
}

// Coalesced vectorised multi-row residual stream read fusing split partial reduction + scales on channel < branches.
// Qwen4 stores the low-rank projection and four injection coefficients in one matrix.
kernel void verify_fused_hc_split(device const float* combined [[buffer(0)]],
    device float* bottleneck [[buffer(1)]], device float* inject [[buffer(2)]],
    device float* scales [[buffer(3)]], constant uint4& shape [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    const uint row = i / shape.w, col = i % shape.w;
    if (row >= shape.z) return;
    const float raw = combined[i], x = raw / float(shape.y);
    if (!isfinite(raw)) verify_fused_detail::flag_nonfinite(error);
    if (col < shape.x) {
        verify_fused_detail::checked_write(bottleneck, row * shape.x + col, x * verify_fused_detail::sigmoid_fused(x), error);
    } else {
        const uint at = row * shape.y + col - shape.x;
        inject[at] = raw;
        verify_fused_detail::checked_write(scales, at, 2.0f * verify_fused_detail::sigmoid_fused(x), error);
    }
}

kernel void verify_fused_hc_read_rows(
    device const float* normalized [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device const float* partials [[buffer(2)]],
    device float* output [[buffer(3)]],
    device float* inject_logits [[buffer(4)]],
    device float* scales [[buffer(5)]],
    constant uint4& shape [[buffer(6)]], // {branches, channels, tokens, splits}
    device atomic_uint* error [[buffer(7)]],
    uint index [[thread_position_in_grid]]) {
    const uint branches = shape.x;
    const uint channels = shape.y;
    const uint tokens = shape.z;
    const uint splits = shape.w;
    if (!branches || branches > 16u || channels < branches || channels > 65536u || !tokens || tokens > 64u ||
        !splits || splits > 32u) {
        if (!index) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint quads = (channels + 3u) >> 2u;
    const uint token = index / quads;
    const uint col4 = (index % quads) << 2u;
    if (token >= tokens) return;

    if ((channels & 3u) == 0u) {
        float4 total = float4(0.0f);
        bool4 ok = bool4(true);
        if (branches == 4u) {
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const ulong at = (ulong(token) * 4ul + b) * channels + col4;
                const float4 n = float4(*reinterpret_cast<device const packed_float4*>(normalized + at));
                const float4 s = float4(*reinterpret_cast<device const packed_float4*>(scores + at));
                ok = ok && isfinite(n) && isfinite(s);
                total.x = fma(n.x, verify_fused_detail::sigmoid_fused(s.x), total.x);
                total.y = fma(n.y, verify_fused_detail::sigmoid_fused(s.y), total.y);
                total.z = fma(n.z, verify_fused_detail::sigmoid_fused(s.z), total.z);
                total.w = fma(n.w, verify_fused_detail::sigmoid_fused(s.w), total.w);
            }
        } else {
            for (uint b = 0u; b < branches; ++b) {
                const ulong at = (ulong(token) * branches + b) * channels + col4;
                const float4 n = float4(*reinterpret_cast<device const packed_float4*>(normalized + at));
                const float4 s = float4(*reinterpret_cast<device const packed_float4*>(scores + at));
                ok = ok && isfinite(n) && isfinite(s);
                total.x = fma(n.x, verify_fused_detail::sigmoid_fused(s.x), total.x);
                total.y = fma(n.y, verify_fused_detail::sigmoid_fused(s.y), total.y);
                total.z = fma(n.z, verify_fused_detail::sigmoid_fused(s.z), total.z);
                total.w = fma(n.w, verify_fused_detail::sigmoid_fused(s.w), total.w);
            }
        }
        const float4 out4 = total / float(branches);
        const ulong out_base = ulong(token) * channels + col4;
        if (all(ok) && all(isfinite(out4))) {
            *reinterpret_cast<device packed_float4*>(output + out_base) = packed_float4(out4);
        } else {
            verify_fused_detail::flag_nonfinite(error);
            for (uint k = 0u; k < 4u; ++k) {
                if (ok[k]) verify_fused_detail::checked_write(output, out_base + k, out4[k], error);
            }
        }
        if (col4 < branches) {
            for (uint k = 0u; k < 4u && col4 + k < branches; ++k) {
                if (!ok[k]) continue;
                const ulong at = ulong(token) * branches + col4 + k;
                float inj = 0.0f;
                if (splits == 1u) {
                    inj = partials[at];
                } else if (splits == 16u) {
                    device const packed_float4* p4 = reinterpret_cast<device const packed_float4*>(partials + at * 16ul);
                    #pragma unroll
                    for (uint q = 0u; q < 4u; ++q) {
                        const float4 pv = float4(p4[q]);
                        inj = (((inj + pv.x) + pv.y) + pv.z) + pv.w;
                    }
                } else if (splits == 32u) {
                    device const packed_float4* p4 = reinterpret_cast<device const packed_float4*>(partials + at * 32ul);
                    #pragma unroll
                    for (uint q = 0u; q < 8u; ++q) {
                        const float4 pv = float4(p4[q]);
                        inj = (((inj + pv.x) + pv.y) + pv.z) + pv.w;
                    }
                } else {
                    for (uint i = 0u; i < splits; ++i) inj += partials[at * splits + i];
                }
                verify_fused_detail::checked_write(inject_logits, at, inj, error);
                if (isfinite(inj)) {
                    verify_fused_detail::checked_write(scales, at, 2.0f * verify_fused_detail::sigmoid_fused(inj / float(branches)), error);
                }
            }
        }
        return;
    }

    const uint cnt = min(4u, channels - col4);
    for (uint k = 0u; k < cnt; ++k) {
        const uint channel = col4 + k;
        float total = 0.0f;
        bool lane_ok = true;
        for (uint b = 0u; b < branches; ++b) {
            const ulong at = (ulong(token) * branches + b) * channels + channel;
            const float n = normalized[at];
            const float s = scores[at];
            if (!isfinite(n) || !isfinite(s)) {
                verify_fused_detail::flag_nonfinite(error);
                lane_ok = false;
                break;
            }
            total = fma(n, verify_fused_detail::sigmoid_fused(s), total);
        }
        if (!lane_ok) continue;
        verify_fused_detail::checked_write(output, ulong(token) * channels + channel, total / float(branches), error);
        if (channel < branches) {
            const ulong at = ulong(token) * branches + channel;
            float inj = (splits == 1u) ? partials[at] : 0.0f;
            if (splits > 1u) {
                for (uint i = 0u; i < splits; ++i) inj += partials[at * splits + i];
            }
            verify_fused_detail::checked_write(inject_logits, at, inj, error);
            if (isfinite(inj)) {
                verify_fused_detail::checked_write(scales, at, 2.0f * verify_fused_detail::sigmoid_fused(inj / float(branches)), error);
            }
        }
    }
}

// Coalesced vectorised multi-row gated_mix (4 floats/thread, 128 threads/TG).
kernel void verify_fused_hc_gated_mix_rows(
    device const float* normalized [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint4& shape [[buffer(3)]], // {branches, channels, tokens, 0}
    device atomic_uint* error [[buffer(7)]],
    uint index [[thread_position_in_grid]]) {
    const uint branches = shape.x;
    const uint channels = shape.y;
    const uint tokens = shape.z;
    if (!branches || branches > 16u || !channels || channels > 65536u || !tokens || tokens > 64u) {
        if (!index) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint quads = (channels + 3u) >> 2u;
    const uint token = index / quads;
    const uint col4 = (index % quads) << 2u;
    if (token >= tokens) return;

    if ((channels & 3u) == 0u) {
        float4 total = float4(0.0f);
        bool4 ok = bool4(true);
        if (branches == 4u) {
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const ulong at = (ulong(token) * 4ul + b) * channels + col4;
                const float4 n = float4(*reinterpret_cast<device const packed_float4*>(normalized + at));
                const float4 s = float4(*reinterpret_cast<device const packed_float4*>(scores + at));
                ok = ok && isfinite(n) && isfinite(s);
                total.x = fma(n.x, verify_fused_detail::sigmoid_fused(s.x), total.x);
                total.y = fma(n.y, verify_fused_detail::sigmoid_fused(s.y), total.y);
                total.z = fma(n.z, verify_fused_detail::sigmoid_fused(s.z), total.z);
                total.w = fma(n.w, verify_fused_detail::sigmoid_fused(s.w), total.w);
            }
        } else {
            for (uint b = 0u; b < branches; ++b) {
                const ulong at = (ulong(token) * branches + b) * channels + col4;
                const float4 n = float4(*reinterpret_cast<device const packed_float4*>(normalized + at));
                const float4 s = float4(*reinterpret_cast<device const packed_float4*>(scores + at));
                ok = ok && isfinite(n) && isfinite(s);
                total.x = fma(n.x, verify_fused_detail::sigmoid_fused(s.x), total.x);
                total.y = fma(n.y, verify_fused_detail::sigmoid_fused(s.y), total.y);
                total.z = fma(n.z, verify_fused_detail::sigmoid_fused(s.z), total.z);
                total.w = fma(n.w, verify_fused_detail::sigmoid_fused(s.w), total.w);
            }
        }
        const float4 out4 = total / float(branches);
        const ulong out_base = ulong(token) * channels + col4;
        if (all(ok) && all(isfinite(out4))) {
            *reinterpret_cast<device packed_float4*>(output + out_base) = packed_float4(out4);
        } else {
            verify_fused_detail::flag_nonfinite(error);
            for (uint k = 0u; k < 4u; ++k) {
                if (ok[k]) verify_fused_detail::checked_write(output, out_base + k, out4[k], error);
            }
        }
        return;
    }

    const uint cnt = min(4u, channels - col4);
    for (uint k = 0u; k < cnt; ++k) {
        const uint channel = col4 + k;
        float total = 0.0f;
        bool lane_ok = true;
        for (uint b = 0u; b < branches; ++b) {
            const ulong at = (ulong(token) * branches + b) * channels + channel;
            const float n = normalized[at];
            const float s = scores[at];
            if (!isfinite(n) || !isfinite(s)) {
                verify_fused_detail::flag_nonfinite(error);
                lane_ok = false;
                break;
            }
            total = fma(n, verify_fused_detail::sigmoid_fused(s), total);
        }
        if (lane_ok) {
            verify_fused_detail::checked_write(output, ulong(token) * channels + channel, total / float(branches), error);
        }
    }
}

// Coalesced vectorised multi-row residual stream write without hc_q8 split restrictions.
kernel void verify_fused_hc_write_rows(
    device const float* streams [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint4& shape [[buffer(4)]], // {branches, channels, tokens, 0}
    device atomic_uint* error [[buffer(7)]],
    uint index [[thread_position_in_grid]]) {
    const uint branches = shape.x;
    const uint channels = shape.y;
    const uint tokens = shape.z;
    const uint width = branches * channels;
    if (!branches || branches > 16u || !channels || channels > 65536u || !tokens || tokens > 64u) {
        if (!index) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint w_quads = (width + 3u) >> 2u;
    const uint token = index / w_quads;
    const uint at0 = (index % w_quads) << 2u;
    if (token >= tokens) return;

    if ((channels & 3u) == 0u) {
        const uint branch = at0 / channels;
        const uint col4 = at0 % channels;
        const ulong base = ulong(token) * width + at0;
        const float4 st = float4(*reinterpret_cast<device const packed_float4*>(streams + base));
        const float4 xv = float4(*reinterpret_cast<device const packed_float4*>(input + ulong(token) * channels + col4));
        const float sc = scales[ulong(token) * branches + branch];
        const float4 out4 = st + sc * xv;
        if (!all(isfinite(st)) || !isfinite(sc) || !all(isfinite(xv)) || !all(isfinite(out4))) {
            verify_fused_detail::flag_nonfinite(error);
        }
        *reinterpret_cast<device packed_float4*>(output + base) = packed_float4(out4);
        return;
    }

    const uint cnt = min(4u, width - at0);
    for (uint k = 0u; k < cnt; ++k) {
        const uint at = at0 + k;
        const ulong dst_idx = ulong(token) * width + at;
        const float st = streams[dst_idx];
        const float sc = scales[ulong(token) * branches + (at / channels)];
        const float xv = input[ulong(token) * channels + (at % channels)];
        if (!isfinite(st) || !isfinite(sc) || !isfinite(xv)) {
            verify_fused_detail::flag_nonfinite(error);
        }
        verify_fused_detail::checked_write(output, dst_idx, st + sc * xv, error);
    }
}

// Fused multi-row residual stream write + next-sublayer per-branch RMS normalisation (256 threads/TG).
kernel void verify_fused_hc_write_rms_rows(
    device const float* streams [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* gains [[buffer(3)]],
    device float* output [[buffer(4)]],
    device float* normalized [[buffer(5)]],
    constant uint4& shape [[buffer(6)]], // {branches, channels, tokens | (shared_gains << 16), eps_bits}
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint branches = shape.x;
    const uint channels = shape.y;
    const uint tokens = shape.z & 0xffffu;
    const uint shared_gains = shape.z >> 16u;
    const float eps = as_type<float>(shape.w);
    if (!branches || branches > 16u || channels < 32u || channels > 65536u || (channels % 32u) != 0u ||
        !tokens || tokens > 64u || !isfinite(eps) || eps < 0.0f) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    alignas(16) threadgroup float sram_v[2560];
    threadgroup uint sg_bad[8];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;

    const uint branch = group.x;
    const uint token = group.y;
    if (branch >= branches || token >= tokens) return;

    const ulong base = (ulong(token) * branches + branch) * channels;
    const ulong x_base = ulong(token) * channels;
    const float sc = scales[ulong(token) * branches + branch];

    if (channels <= 2560u) {
        if (!tid) {
            shared_inv = 0.0f;
            shared_abort = 0u;
        }
        const uint steps32 = channels >> 5u;
        uint bad = isfinite(sc) ? 0u : 1u;
        float4 rv0 = float4(0.0f);
        float4 rv1 = float4(0.0f);
        float4 rv2 = float4(0.0f);
        if (channels == 2560u) {
            const uint col0 = uint(tid) << 2u;
            const uint col1 = 1024u + col0;
            const float4 st0 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col0));
            const float4 xv0 = float4(*reinterpret_cast<device const packed_float4*>(input + x_base + col0));
            rv0 = float4(st0.x + sc * xv0.x, st0.y + sc * xv0.y, st0.z + sc * xv0.z, st0.w + sc * xv0.w);
            if (!all(isfinite(st0)) || !all(isfinite(xv0)) || !all(isfinite(rv0))) bad = 1u;
            *reinterpret_cast<device packed_float4*>(output + base + col0) = packed_float4(rv0);
            *reinterpret_cast<threadgroup packed_float4*>(sram_v + col0) = packed_float4(rv0);

            const float4 st1 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col1));
            const float4 xv1 = float4(*reinterpret_cast<device const packed_float4*>(input + x_base + col1));
            rv1 = float4(st1.x + sc * xv1.x, st1.y + sc * xv1.y, st1.z + sc * xv1.z, st1.w + sc * xv1.w);
            if (!all(isfinite(st1)) || !all(isfinite(xv1)) || !all(isfinite(rv1))) bad = 1u;
            *reinterpret_cast<device packed_float4*>(output + base + col1) = packed_float4(rv1);
            *reinterpret_cast<threadgroup packed_float4*>(sram_v + col1) = packed_float4(rv1);

            if (tid < 128u) {
                const uint col2 = 2048u + col0;
                const float4 st2 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col2));
                const float4 xv2 = float4(*reinterpret_cast<device const packed_float4*>(input + x_base + col2));
                rv2 = float4(st2.x + sc * xv2.x, st2.y + sc * xv2.y, st2.z + sc * xv2.z, st2.w + sc * xv2.w);
                if (!all(isfinite(st2)) || !all(isfinite(xv2)) || !all(isfinite(rv2))) bad = 1u;
                *reinterpret_cast<device packed_float4*>(output + base + col2) = packed_float4(rv2);
                *reinterpret_cast<threadgroup packed_float4*>(sram_v + col2) = packed_float4(rv2);
            }
        } else if (channels == 2048u) {
            const uint col0 = uint(tid) << 2u;
            const uint col1 = 1024u + col0;
            const float4 st0 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col0));
            const float4 xv0 = float4(*reinterpret_cast<device const packed_float4*>(input + x_base + col0));
            rv0 = float4(st0.x + sc * xv0.x, st0.y + sc * xv0.y, st0.z + sc * xv0.z, st0.w + sc * xv0.w);
            if (!all(isfinite(st0)) || !all(isfinite(xv0)) || !all(isfinite(rv0))) bad = 1u;
            *reinterpret_cast<device packed_float4*>(output + base + col0) = packed_float4(rv0);
            *reinterpret_cast<threadgroup packed_float4*>(sram_v + col0) = packed_float4(rv0);

            const float4 st1 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col1));
            const float4 xv1 = float4(*reinterpret_cast<device const packed_float4*>(input + x_base + col1));
            rv1 = float4(st1.x + sc * xv1.x, st1.y + sc * xv1.y, st1.z + sc * xv1.z, st1.w + sc * xv1.w);
            if (!all(isfinite(st1)) || !all(isfinite(xv1)) || !all(isfinite(rv1))) bad = 1u;
            *reinterpret_cast<device packed_float4*>(output + base + col1) = packed_float4(rv1);
            *reinterpret_cast<threadgroup packed_float4*>(sram_v + col1) = packed_float4(rv1);
        } else {
            for (uint k = uint(sg); k < steps32; k += 8u) {
                const uint idx = k * 32u + uint(lane);
                const float st = streams[base + idx];
                const float xv = input[x_base + idx];
                const float v = st + sc * xv;
                if (!isfinite(st) || !isfinite(xv) || !isfinite(v)) bad = 1u;
                output[base + idx] = v;
                sram_v[idx] = v;
            }
        }
        const uint sbad = simd_or(bad);
        if (!lane) sg_bad[sg] = sbad;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float sum = 0.0f;
            #pragma unroll 4
            for (uint k = 0u; k < steps32; ++k) {
                const float vm = sram_v[k * 32u + uint(lane)];
                sum += vm * vm;
            }
            sum = simd_sum(sum);
            if (!lane) {
                const uint all_bad = sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3] |
                                     sg_bad[4] | sg_bad[5] | sg_bad[6] | sg_bad[7];
                const float denominator = sum / float(channels) + eps;
                const uint abort_flag = (all_bad || !isfinite(sum) || !isfinite(denominator) || denominator <= 0.0f) ? 1u : 0u;
                shared_abort = abort_flag;
                shared_inv = abort_flag ? 0.0f : rsqrt(denominator);
                if (abort_flag) verify_fused_detail::flag_nonfinite(error);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shared_abort) return;

        const float inv = shared_inv;
        const ulong gain_base = shared_gains ? 0ul : ulong(branch) * channels;
        uint bad2 = 0u;
        if (channels == 2560u) {
            const uint col0 = uint(tid) << 2u;
            const uint col1 = 1024u + col0;
            const float4 g0 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col0));
            const float4 n0 = float4((rv0.x * inv) * g0.x, (rv0.y * inv) * g0.y, (rv0.z * inv) * g0.z, (rv0.w * inv) * g0.w);
            if (!all(isfinite(g0)) || !all(isfinite(n0))) bad2 = 1u;
            *reinterpret_cast<device packed_float4*>(normalized + base + col0) = packed_float4(n0);

            const float4 g1 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col1));
            const float4 n1 = float4((rv1.x * inv) * g1.x, (rv1.y * inv) * g1.y, (rv1.z * inv) * g1.z, (rv1.w * inv) * g1.w);
            if (!all(isfinite(g1)) || !all(isfinite(n1))) bad2 = 1u;
            *reinterpret_cast<device packed_float4*>(normalized + base + col1) = packed_float4(n1);

            if (tid < 128u) {
                const uint col2 = 2048u + col0;
                const float4 g2 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col2));
                const float4 n2 = float4((rv2.x * inv) * g2.x, (rv2.y * inv) * g2.y, (rv2.z * inv) * g2.z, (rv2.w * inv) * g2.w);
                if (!all(isfinite(g2)) || !all(isfinite(n2))) bad2 = 1u;
                *reinterpret_cast<device packed_float4*>(normalized + base + col2) = packed_float4(n2);
            }
        } else if (channels == 2048u) {
            const uint col0 = uint(tid) << 2u;
            const uint col1 = 1024u + col0;
            const float4 g0 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col0));
            const float4 n0 = float4((rv0.x * inv) * g0.x, (rv0.y * inv) * g0.y, (rv0.z * inv) * g0.z, (rv0.w * inv) * g0.w);
            if (!all(isfinite(g0)) || !all(isfinite(n0))) bad2 = 1u;
            *reinterpret_cast<device packed_float4*>(normalized + base + col0) = packed_float4(n0);

            const float4 g1 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col1));
            const float4 n1 = float4((rv1.x * inv) * g1.x, (rv1.y * inv) * g1.y, (rv1.z * inv) * g1.z, (rv1.w * inv) * g1.w);
            if (!all(isfinite(g1)) || !all(isfinite(n1))) bad2 = 1u;
            *reinterpret_cast<device packed_float4*>(normalized + base + col1) = packed_float4(n1);
        } else {
            for (uint k = uint(sg); k < steps32; k += 8u) {
                const uint idx = k * 32u + uint(lane);
                const float rv = sram_v[idx];
                const float g = gains[gain_base + idx];
                const float n = (rv * inv) * g;
                if (!isfinite(g) || !isfinite(n)) bad2 = 1u;
                normalized[base + idx] = n;
            }
        }
        if (simd_or(bad2) && !lane) verify_fused_detail::flag_nonfinite(error);
        return;
    }

    if (sg != 0u) return;
    uint bad = isfinite(sc) ? 0u : 1u;
    float sum = 0.0f;
    for (uint j = uint(lane); j < channels; j += 32u) {
        const float st = streams[base + j];
        const float xv = input[x_base + j];
        if (!isfinite(st) || !isfinite(xv)) bad = 1u;
        const float v = st + sc * xv;
        verify_fused_detail::checked_write(output, base + j, v, error);
        sum += v * v;
    }
    sum = simd_sum(sum);
    const float denominator = sum / float(channels) + eps;
    const uint any_bad = simd_or(bad);
    if (any_bad || !isfinite(sum) || !isfinite(denominator) || denominator <= 0.0f) {
        if (!lane) verify_fused_detail::flag_nonfinite(error);
        return;
    }
    const float inv = rsqrt(denominator);
    const ulong gain_base = shared_gains ? 0ul : ulong(branch) * channels;
    for (uint j = uint(lane); j < channels; j += 32u) {
        const float g = gains[gain_base + j];
        if (!isfinite(g)) verify_fused_detail::flag_nonfinite(error);
        verify_fused_detail::checked_write(normalized, base + j, (output[base + j] * inv) * g, error);
    }
}

// High-occupancy (72 B SRAM, 1024 maxThreads = 4 TGs/core) residual write + RMS norm for channels == 2048.
kernel void verify_fused_hc_write_rms_rows_qwen4(
    device const float* streams [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* gains [[buffer(3)]],
    device float* output [[buffer(4)]],
    device float* normalized [[buffer(5)]],
    constant uint4& shape [[buffer(6)]], // {branches, channels, tokens | (shared_gains << 16), eps_bits}
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint branches = shape.x;
    const uint channels = shape.y;
    const uint tokens = shape.z & 0xffffu;
    const uint shared_gains = shape.z >> 16u;
    const float eps = as_type<float>(shape.w);
    if (!branches || branches > 16u || channels != 2048u || !tokens || tokens > 64u || !isfinite(eps) || eps < 0.0f) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    threadgroup float sg_sq[8];
    threadgroup uint sg_bad[8];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;

    const uint branch = group.x;
    const uint token = group.y;
    if (branch >= branches || token >= tokens) return;

    const ulong base = (ulong(token) * branches + branch) * 2048ul;
    const ulong x_base = ulong(token) * 2048ul;
    const float sc = scales[ulong(token) * branches + branch];

    const uint col0 = uint(tid) << 2u;
    const uint col1 = 1024u + col0;
    uint bad = isfinite(sc) ? 0u : 1u;

    const float4 st0 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col0));
    const float4 xv0 = float4(*reinterpret_cast<device const packed_float4*>(input + x_base + col0));
    const float4 rv0 = float4(st0.x + sc * xv0.x, st0.y + sc * xv0.y, st0.z + sc * xv0.z, st0.w + sc * xv0.w);
    if (!all(isfinite(st0)) || !all(isfinite(xv0)) || !all(isfinite(rv0))) bad = 1u;
    *reinterpret_cast<device packed_float4*>(output + base + col0) = packed_float4(rv0);

    const float4 st1 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col1));
    const float4 xv1 = float4(*reinterpret_cast<device const packed_float4*>(input + x_base + col1));
    const float4 rv1 = float4(st1.x + sc * xv1.x, st1.y + sc * xv1.y, st1.z + sc * xv1.z, st1.w + sc * xv1.w);
    if (!all(isfinite(st1)) || !all(isfinite(xv1)) || !all(isfinite(rv1))) bad = 1u;
    *reinterpret_cast<device packed_float4*>(output + base + col1) = packed_float4(rv1);

    const float lsq = (rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w) +
                      (rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w);
    const float wsq = simd_sum(lsq);
    const uint sbad = simd_or(bad);
    if (!lane) {
        sg_sq[sg] = wsq;
        sg_bad[sg] = sbad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!tid) {
        const uint all_bad = sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3] |
                             sg_bad[4] | sg_bad[5] | sg_bad[6] | sg_bad[7];
        const float sum = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3]) +
                          (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
        const float denominator = sum * (1.0f / 2048.0f) + eps;
        const uint abort_flag = (all_bad || !isfinite(sum) || !isfinite(denominator) || denominator <= 0.0f) ? 1u : 0u;
        shared_abort = abort_flag;
        shared_inv = abort_flag ? 0.0f : rsqrt(denominator);
        if (abort_flag) verify_fused_detail::flag_nonfinite(error);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_abort) return;

    const float inv = shared_inv;
    const ulong gain_base = shared_gains ? 0ul : ulong(branch) * 2048ul;
    uint bad2 = 0u;

    const float4 g0 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col0));
    const float4 n0 = float4((rv0.x * inv) * g0.x, (rv0.y * inv) * g0.y, (rv0.z * inv) * g0.z, (rv0.w * inv) * g0.w);
    if (!all(isfinite(g0)) || !all(isfinite(n0))) bad2 = 1u;
    *reinterpret_cast<device packed_float4*>(normalized + base + col0) = packed_float4(n0);

    const float4 g1 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col1));
    const float4 n1 = float4((rv1.x * inv) * g1.x, (rv1.y * inv) * g1.y, (rv1.z * inv) * g1.z, (rv1.w * inv) * g1.w);
    if (!all(isfinite(g1)) || !all(isfinite(n1))) bad2 = 1u;
    *reinterpret_cast<device packed_float4*>(normalized + base + col1) = packed_float4(n1);

    if (simd_or(bad2) && !lane) verify_fused_detail::flag_nonfinite(error);
}

static inline float verify_fused_sigmoid_exact(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    const float e = exp(x);
    return e / (1.0f + e);
}

// High-occupancy (72 B SRAM, 4 TGs/core) fused MoE mixture + HC residual write + next-layer RMS norm for channels == 2048, selected == 8.
kernel void verify_fused_mixture_hc_write_rms_rows_qwen4(
    device const float* experts [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* shared [[buffer(2)]],
    device const float* shared_logit [[buffer(3)]],
    device const float* streams [[buffer(4)]],
    device const float* scales [[buffer(5)]],
    device const float* gains [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    device float* ffn_output [[buffer(8)]],
    device float* output [[buffer(9)]],
    device float* normalized [[buffer(10)]],
    constant uint4& shape [[buffer(11)]], // {branches, selected, tokens | (shared_gains << 16), eps_bits}
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint branches = shape.x;
    const uint selected = shape.y;
    const uint tokens = shape.z & 0xffffu;
    const uint shared_gains = shape.z >> 16u;
    const float eps = as_type<float>(shape.w);
    if (!branches || branches > 16u || selected != 8u || !tokens || tokens > 64u || !isfinite(eps) || eps < 0.0f) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    threadgroup float sg_sq[8];
    threadgroup uint sg_bad[8];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;

    const uint branch = group.x;
    const uint token = group.y;
    if (branch >= branches || token >= tokens) return;

    const ulong base = (ulong(token) * branches + branch) * 2048ul;
    const ulong x_base = ulong(token) * 2048ul;
    const float sc = scales[ulong(token) * branches + branch];
    const float slogit = shared_logit[token];

    const uint col0 = uint(tid) << 2u;
    const uint col1 = 1024u + col0;
    uint bad = (isfinite(sc) && isfinite(slogit)) ? 0u : 1u;

    float4 xv0 = float4(0.0f);
    float4 xv1 = float4(0.0f);
    if (isfinite(slogit)) {
        const float sgate = verify_fused_sigmoid_exact(slogit);
        device const float* row_experts = experts + ulong(token) * (8ul * 2048ul);
        device const float* row_weights = weights + ulong(token) * 8ul;
        device const float* row_shared = shared + x_base;
        const float4 sh0 = float4(*reinterpret_cast<device const packed_float4*>(row_shared + col0));
        const float4 sh1 = float4(*reinterpret_cast<device const packed_float4*>(row_shared + col1));
        xv0 = float4(sh0.x * sgate, sh0.y * sgate, sh0.z * sgate, sh0.w * sgate);
        xv1 = float4(sh1.x * sgate, sh1.y * sgate, sh1.z * sgate, sh1.w * sgate);
        #pragma unroll
        for (uint route = 0u; route < 8u; ++route) {
            const float w = row_weights[route];
            if (!isfinite(w) || w < 0.0f) bad = 1u;
            const ulong eoff = ulong(route) * 2048ul;
            const float4 ev0 = float4(*reinterpret_cast<device const packed_float4*>(row_experts + eoff + col0));
            const float4 ev1 = float4(*reinterpret_cast<device const packed_float4*>(row_experts + eoff + col1));
            xv0 = float4(xv0.x + w * ev0.x, xv0.y + w * ev0.y, xv0.z + w * ev0.z, xv0.w + w * ev0.w);
            xv1 = float4(xv1.x + w * ev1.x, xv1.y + w * ev1.y, xv1.z + w * ev1.z, xv1.w + w * ev1.w);
        }
        if (!all(isfinite(xv0)) || !all(isfinite(xv1))) bad = 1u;
        if (branch == 0u) {
            *reinterpret_cast<device packed_float4*>(ffn_output + x_base + col0) = packed_float4(xv0);
            *reinterpret_cast<device packed_float4*>(ffn_output + x_base + col1) = packed_float4(xv1);
        }
    }

    const float4 st0 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col0));
    const float4 rv0 = float4(st0.x + sc * xv0.x, st0.y + sc * xv0.y, st0.z + sc * xv0.z, st0.w + sc * xv0.w);
    if (!all(isfinite(st0)) || !all(isfinite(rv0))) bad = 1u;
    if (isfinite(slogit)) {
        *reinterpret_cast<device packed_float4*>(output + base + col0) = packed_float4(rv0);
    }

    const float4 st1 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + col1));
    const float4 rv1 = float4(st1.x + sc * xv1.x, st1.y + sc * xv1.y, st1.z + sc * xv1.z, st1.w + sc * xv1.w);
    if (!all(isfinite(st1)) || !all(isfinite(rv1))) bad = 1u;
    if (isfinite(slogit)) {
        *reinterpret_cast<device packed_float4*>(output + base + col1) = packed_float4(rv1);
    }

    const float lsq = (rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w) +
                      (rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w);
    const float wsq = simd_sum(lsq);
    const uint sbad = simd_or(bad);
    if (!lane) {
        sg_sq[sg] = wsq;
        sg_bad[sg] = sbad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!tid) {
        const uint all_bad = sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3] |
                             sg_bad[4] | sg_bad[5] | sg_bad[6] | sg_bad[7];
        const float sum = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3]) +
                          (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
        const float denominator = sum * (1.0f / 2048.0f) + eps;
        const uint abort_flag = (all_bad || !isfinite(sum) || !isfinite(denominator) || denominator <= 0.0f) ? 1u : 0u;
        shared_abort = abort_flag;
        shared_inv = abort_flag ? 0.0f : rsqrt(denominator);
        if (abort_flag) verify_fused_detail::flag_nonfinite(error);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_abort) return;

    const float inv = shared_inv;
    const ulong gain_base = shared_gains ? 0ul : ulong(branch) * 2048ul;
    uint bad2 = 0u;

    const float4 g0 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col0));
    const float4 n0 = float4((rv0.x * inv) * g0.x, (rv0.y * inv) * g0.y, (rv0.z * inv) * g0.z, (rv0.w * inv) * g0.w);
    if (!all(isfinite(g0)) || !all(isfinite(n0))) bad2 = 1u;
    *reinterpret_cast<device packed_float4*>(normalized + base + col0) = packed_float4(n0);

    const float4 g1 = float4(*reinterpret_cast<device const packed_float4*>(gains + gain_base + col1));
    const float4 n1 = float4((rv1.x * inv) * g1.x, (rv1.y * inv) * g1.y, (rv1.z * inv) * g1.z, (rv1.w * inv) * g1.w);
    if (!all(isfinite(g1)) || !all(isfinite(n1))) bad2 = 1u;
    *reinterpret_cast<device packed_float4*>(normalized + base + col1) = packed_float4(n1);

    if (simd_or(bad2) && !lane) verify_fused_detail::flag_nonfinite(error);
}

namespace verify_fused_detail {

template <uint T>
static inline void gdn_alpha_beta_accum_f32(
    device const float* w_row,
    device const uchar* input_bytes,
    device uchar* out_base,
    uint first,
    uint columns,
    uint out,
    ulong input_stride_bytes,
    ulong out_stride,
    ushort lane,
    device atomic_uint* error) {
    device const float* x_ptr[T];
    float s[T];
    #pragma unroll
    for (uint j = 0u; j < T; ++j) {
        x_ptr[j] = reinterpret_cast<device const float*>(input_bytes + ulong(first + j) * input_stride_bytes);
        s[j] = 0.0f;
    }

    #pragma unroll 4
    for (uint k = uint(lane); k < columns; k += 32u) {
        const float w = w_row[k];
        #pragma unroll
        for (uint j = 0u; j < T; ++j) {
            s[j] += w * x_ptr[j][k];
        }
    }

    #pragma unroll
    for (uint j = 0u; j < T; ++j) {
        const float total = simd_sum(s[j]);
        if (!lane) {
            device float* y_row = reinterpret_cast<device float*>(out_base + ulong(first + j) * out_stride);
            checked_write(y_row, out, total, error);
        }
    }
}

template <uint T>
static inline void expert_gate_accum_f32(
    device const float* w_row,
    device const uchar* input_bytes,
    device uchar* output_bytes,
    uint columns,
    uint out,
    ulong input_stride_bytes,
    ulong output_stride_bytes,
    ushort lane,
    device atomic_uint* error) {
    float s[T];
    #pragma unroll
    for (uint m = 0u; m < T; ++m) {
        s[m] = 0.0f;
    }

    device const uchar* x_col = input_bytes + ulong(lane) * sizeof(float);
    #pragma unroll 4
    for (uint k = uint(lane); k < columns; k += 32u, x_col += 128ul) {
        const float w = w_row[k];
        #pragma unroll
        for (uint m = 0u; m < T; ++m) {
            s[m] += w * (*reinterpret_cast<device const float*>(x_col + ulong(m) * input_stride_bytes));
        }
    }

    #pragma unroll
    for (uint m = 0u; m < T; ++m) {
        const float total = simd_sum(s[m]);
        if (!lane) {
            device float* y_row = reinterpret_cast<device float*>(output_bytes + ulong(m) * output_stride_bytes);
            checked_write(y_row, out, total, error);
        }
    }
}

} // namespace verify_fused_detail

// Single-dispatch GDN alpha + beta FP32 gate projections (2560 -> 16) with pure scalar accumulators.
kernel void verify_fused_gdn_alpha_beta_f32(
    device const float* w_alpha [[buffer(0)]],
    device const float* w_beta [[buffer(1)]],
    device const uchar* input_bytes [[buffer(2)]],
    device uchar* alpha_bytes [[buffer(3)]],
    device uchar* beta_bytes [[buffer(4)]],
    constant verify_fused_detail::VerifyFusedGdnGatesF32Args& a [[buffer(5)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    static_cast<void>(tid);
    if (!a.rows || a.rows > 64u || a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        !a.outputs || a.outputs > 256u || a.half_groups != (a.outputs + 3u) / 4u ||
        (a.input_stride_bytes % 4u) != 0u || (a.alpha_stride_bytes % 4u) != 0u || (a.beta_stride_bytes % 4u) != 0u) {
        if (!g.x && !g.y && !sg && !lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint first = g.y * 4u;
    if (first >= a.rows) return;
    const uint nt = min(4u, a.rows - first);

    const bool is_beta = g.x >= a.half_groups;
    const uint local_gx = is_beta ? (g.x - a.half_groups) : g.x;
    const uint out = local_gx * 4u + uint(sg);
    if (out >= a.outputs) return;

    device const float* w_row = (is_beta ? w_beta : w_alpha) + ulong(out) * a.columns;
    device uchar* out_base = is_beta ? beta_bytes : alpha_bytes;
    const ulong out_stride = is_beta ? a.beta_stride_bytes : a.alpha_stride_bytes;

    switch (nt) {
        case 1u: verify_fused_detail::gdn_alpha_beta_accum_f32<1>(w_row, input_bytes, out_base, first, a.columns, out, a.input_stride_bytes, out_stride, lane, error); break;
        case 2u: verify_fused_detail::gdn_alpha_beta_accum_f32<2>(w_row, input_bytes, out_base, first, a.columns, out, a.input_stride_bytes, out_stride, lane, error); break;
        case 3u: verify_fused_detail::gdn_alpha_beta_accum_f32<3>(w_row, input_bytes, out_base, first, a.columns, out, a.input_stride_bytes, out_stride, lane, error); break;
        default: verify_fused_detail::gdn_alpha_beta_accum_f32<4>(w_row, input_bytes, out_base, first, a.columns, out, a.input_stride_bytes, out_stride, lane, error); break;
    }
}

// Single-dispatch multi-row FP32 expert-gate projection (pure scalar accumulators across 1..8 tokens, zero barriers, zero stack spill).
kernel void verify_fused_expert_gate_f32(
    device const float* weights [[buffer(0)]],
    device const uchar* input_bytes [[buffer(1)]],
    device uchar* output_bytes [[buffer(2)]],
    constant verify_fused_detail::VerifyFusedRowsF32Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (!a.tokens || a.tokens > 8u || a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        !a.outputs || a.outputs > 4096u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u) {
        if (!group && !sg && !lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint out = group * 4u + uint(sg);
    if (out >= a.outputs) return;

    device const float* w_row = weights + ulong(out) * a.columns;
    switch (a.tokens) {
        case 1u: verify_fused_detail::expert_gate_accum_f32<1>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 2u: verify_fused_detail::expert_gate_accum_f32<2>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 3u: verify_fused_detail::expert_gate_accum_f32<3>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 4u: verify_fused_detail::expert_gate_accum_f32<4>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 5u: verify_fused_detail::expert_gate_accum_f32<5>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 6u: verify_fused_detail::expert_gate_accum_f32<6>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 7u: verify_fused_detail::expert_gate_accum_f32<7>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        default: verify_fused_detail::expert_gate_accum_f32<8>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
    }
}

// Single-dispatch multi-row FP32 expert-gate projection for 9..16 verify rows (zero barriers, single weight pass, 0-ULP exact).
kernel void verify_fused_expert_gate_f32_m16(
    device const float* weights [[buffer(0)]],
    device const uchar* input_bytes [[buffer(1)]],
    device uchar* output_bytes [[buffer(2)]],
    constant verify_fused_detail::VerifyFusedRowsF32Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (a.tokens < 9u || a.tokens > 16u || a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        a.outputs <= 64u || a.outputs > 4096u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u) {
        if (!group && !sg && !lane) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint out = group * 4u + uint(sg);
    if (out >= a.outputs) return;

    device const float* w_row = weights + ulong(out) * a.columns;
    switch (a.tokens) {
        case 9u: verify_fused_detail::expert_gate_accum_f32<9>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 10u: verify_fused_detail::expert_gate_accum_f32<10>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 11u: verify_fused_detail::expert_gate_accum_f32<11>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 12u: verify_fused_detail::expert_gate_accum_f32<12>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 13u: verify_fused_detail::expert_gate_accum_f32<13>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 14u: verify_fused_detail::expert_gate_accum_f32<14>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        case 15u: verify_fused_detail::expert_gate_accum_f32<15>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
        default: verify_fused_detail::expert_gate_accum_f32<16>(w_row, input_bytes, output_bytes, a.columns, out, a.input_stride_bytes, a.output_stride_bytes, lane, error); break;
    }
}

// Multi-threadgroup (1 TG of 256 threads per token) FP32 shared-expert scalar gate projection with exact split-partial reduction.
kernel void verify_fused_shared_logit_f32(
    device const float* weights [[buffer(0)]],
    device const uchar* input_bytes [[buffer(1)]],
    device uchar* output_bytes [[buffer(2)]],
    constant verify_fused_detail::VerifyFusedRowsF32Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_part[32];
    if (!a.tokens || a.tokens > 16u ||
        a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        a.outputs != 1u || a.splits > 32u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    if (group >= a.tokens) return;

    device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(group) * a.input_stride_bytes);
    device float* y_row = reinterpret_cast<device float*>(output_bytes + ulong(group) * a.output_stride_bytes);

    if (a.splits <= 1u) {
        if (sg != 0u) return;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint k = uint(lane); k < a.columns; k += 32u) {
            sum += weights[k] * x_row[k];
        }
        const float total = simd_sum(sum);
        if (!lane) verify_fused_detail::checked_write(y_row, 0u, total, error);
        return;
    }

    const uint width = ((a.columns + a.splits * 32u - 1u) / (a.splits * 32u)) * 32u;
    for (uint sp = uint(sg); sp < a.splits; sp += 8u) {
        const uint begin = sp * width;
        const uint end = begin < a.columns ? min(begin + width, a.columns) : a.columns;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint k = begin + uint(lane); k < end; k += 32u) {
            sum += weights[k] * x_row[k];
        }
        const float part = simd_sum(sum);
        if (!lane) {
            if (!isfinite(part)) verify_fused_detail::flag_nonfinite(error);
            s_part[sp] = part;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint sp = 0u; sp < a.splits; ++sp) {
            total += s_part[sp];
        }
        verify_fused_detail::checked_write(y_row, 0u, total, error);
    }
}

struct VerifyFusedRouterSharedArgs {
    uint tokens;
    uint columns;
    uint outputs;
    uint splits;
    ulong input_stride_bytes;
    ulong router_stride_bytes;
    ulong shared_stride_bytes;
    ulong reserved;
};
static_assert(sizeof(VerifyFusedRouterSharedArgs) == 48, "VerifyFusedRouterSharedArgs ABI");

// Single-dispatch 0-ULP fusion of verify_fused_expert_gate_f32 + verify_fused_shared_logit_f32 (128 threads/TG).
kernel void verify_fused_expert_and_shared_gate_f32(
    device const float* exp_weights [[buffer(0)]],
    device const float* shared_weights [[buffer(1)]],
    device const uchar* input_bytes [[buffer(2)]],
    device uchar* exp_out_bytes [[buffer(3)]],
    device uchar* shared_out_bytes [[buffer(4)]],
    constant VerifyFusedRouterSharedArgs& a [[buffer(5)]],
    device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_part[32];
    if (!a.tokens || a.tokens > 8u || a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        !a.outputs || a.outputs > 4096u || a.splits > 32u ||
        (a.input_stride_bytes % 4u) != 0u || (a.router_stride_bytes % 4u) != 0u || (a.shared_stride_bytes % 4u) != 0u) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint exp_groups = (a.outputs + 3u) / 4u;
    if (group < exp_groups) {
        const uint out = group * 4u + uint(sg);
        if (out >= a.outputs) return;
        device const float* w_row = exp_weights + ulong(out) * a.columns;
        switch (a.tokens) {
            case 1u: verify_fused_detail::expert_gate_accum_f32<1>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 2u: verify_fused_detail::expert_gate_accum_f32<2>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 3u: verify_fused_detail::expert_gate_accum_f32<3>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 4u: verify_fused_detail::expert_gate_accum_f32<4>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 5u: verify_fused_detail::expert_gate_accum_f32<5>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 6u: verify_fused_detail::expert_gate_accum_f32<6>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 7u: verify_fused_detail::expert_gate_accum_f32<7>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            default: verify_fused_detail::expert_gate_accum_f32<8>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
        }
        return;
    }

    const uint tok = group - exp_groups;
    if (tok >= a.tokens) return;
    device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(tok) * a.input_stride_bytes);
    device float* y_row = reinterpret_cast<device float*>(shared_out_bytes + ulong(tok) * a.shared_stride_bytes);

    if (a.splits <= 1u) {
        if (sg != 0u) return;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint k = uint(lane); k < a.columns; k += 32u) {
            sum += shared_weights[k] * x_row[k];
        }
        const float total = simd_sum(sum);
        if (!lane) verify_fused_detail::checked_write(y_row, 0u, total, error);
        return;
    }

    const uint width = ((a.columns + a.splits * 32u - 1u) / (a.splits * 32u)) * 32u;
    for (uint sp = uint(sg); sp < a.splits; sp += 4u) {
        const uint begin = sp * width;
        const uint end = begin < a.columns ? min(begin + width, a.columns) : a.columns;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint k = begin + uint(lane); k < end; k += 32u) {
            sum += shared_weights[k] * x_row[k];
        }
        const float part = simd_sum(sum);
        if (!lane) {
            if (!isfinite(part)) verify_fused_detail::flag_nonfinite(error);
            s_part[sp] = part;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint sp = 0u; sp < a.splits; ++sp) {
            total += s_part[sp];
        }
        verify_fused_detail::checked_write(y_row, 0u, total, error);
    }
}

// Windowed multi-row FP32 router projection (2..2048 tokens) preserving exact lane-strided FMA and simd_sum order of graph_quantized_gemv.
kernel void prefill_exact_router_f32_batch(
    device const float* weights [[buffer(0)]],
    device const uchar* input_bytes [[buffer(1)]],
    device uchar* output_bytes [[buffer(2)]],
    constant verify_fused_detail::VerifyFusedRowsF32Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort W_TOK = 8u, R_PER_SG = 4u, SG_COUNT = 4u, TILE_K = 128u;
    constexpr ushort THREADS = SG_COUNT * 32u, R_TG = SG_COUNT * R_PER_SG, TILE_K4 = TILE_K / 4u;
    alignas(16) threadgroup float4 sx4[W_TOK * TILE_K4];
    threadgroup float (*sx)[TILE_K] = reinterpret_cast<threadgroup float (*)[TILE_K]>(sx4);

    if (!a.tokens || a.tokens > 4096u || a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        a.outputs <= 64u || a.outputs > 4096u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u ||
        a.input_stride_bytes < ulong(a.columns) * 4ul || a.output_stride_bytes < ulong(a.outputs) * 4ul) {
        if (!group.x && !group.y && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    const uint tok_base = group.y * uint(W_TOK);
    if (tok_base >= a.tokens) return;
    const uint count = min(uint(W_TOK), a.tokens - tok_base);
    const uint first_out = group.x * uint(R_TG) + uint(sg) * uint(R_PER_SG);
    const bool full_rows = (first_out + uint(R_PER_SG) <= a.outputs);

    float sums[R_PER_SG][W_TOK];
    #pragma unroll
    for (ushort r = 0u; r < R_PER_SG; ++r)
        #pragma unroll
        for (ushort m = 0u; m < W_TOK; ++m) sums[r][m] = 0.0f;

    for (uint base = 0u; base < a.columns; base += uint(TILE_K)) {
        const uint tile_cols = min(uint(TILE_K), a.columns - base);
        if (count == uint(W_TOK) && tile_cols == uint(TILE_K)) {
            #pragma unroll
            for (ushort idx4 = tid; idx4 < W_TOK * TILE_K4; idx4 += THREADS) {
                const ushort m = idx4 / TILE_K4, c4 = idx4 % TILE_K4;
                device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(tok_base + m) * a.input_stride_bytes);
                sx4[idx4] = float4(*reinterpret_cast<device const packed_float4*>(x_row + base + uint(c4) * 4u));
            }
        } else {
            for (ushort idx4 = tid; idx4 < W_TOK * TILE_K4; idx4 += THREADS) {
                const ushort m = idx4 / TILE_K4, c4 = idx4 % TILE_K4;
                const uint c0 = uint(c4) * 4u;
                if (m < count && c0 + 4u <= tile_cols) {
                    device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(tok_base + m) * a.input_stride_bytes);
                    sx4[idx4] = float4(*reinterpret_cast<device const packed_float4*>(x_row + base + c0));
                } else {
                    sx4[idx4] = float4(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (count == uint(W_TOK) && tile_cols == uint(TILE_K) && full_rows) {
            #pragma unroll
            for (ushort c = lane; c < TILE_K; c += 32u) {
                float w[R_PER_SG];
                #pragma unroll
                for (ushort r = 0u; r < R_PER_SG; ++r) {
                    w[r] = weights[ulong(first_out + r) * a.columns + base + c];
                }
                #pragma unroll
                for (ushort m = 0u; m < W_TOK; ++m) {
                    const float xv = sx[m][c];
                    #pragma unroll
                    for (ushort r = 0u; r < R_PER_SG; ++r) {
                        sums[r][m] += w[r] * xv;
                    }
                }
            }
        } else if (first_out < a.outputs) {
            for (uint c = uint(lane); c < tile_cols; c += 32u) {
                float w[R_PER_SG];
                #pragma unroll
                for (ushort r = 0u; r < R_PER_SG; ++r) {
                    const uint out = first_out + r;
                    w[r] = (out < a.outputs) ? weights[ulong(out) * a.columns + base + c] : 0.0f;
                }
                for (uint m = 0u; m < count; ++m) {
                    const float xv = sx[m][c];
                    #pragma unroll
                    for (ushort r = 0u; r < R_PER_SG; ++r) {
                        sums[r][m] += w[r] * xv;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (ushort r = 0u; r < R_PER_SG; ++r) {
        const uint out = first_out + r;
        if (out < a.outputs) {
            for (uint m = 0u; m < count; ++m) {
                const float total = simd_sum(sums[r][m]);
                if (!lane) {
                    device float* y_row = reinterpret_cast<device float*>(output_bytes + ulong(tok_base + m) * a.output_stride_bytes);
                    verify_fused_detail::checked_write(y_row, out, total, error);
                }
            }
        }
    }
}

// Threadgroup-staged multi-row FP32 shared-expert scalar gate projection (2..2048 tokens) preserving exact split-partial reduction.
kernel void prefill_exact_shared_logit_f32_batch(
    device const float* weights [[buffer(0)]],
    device const uchar* input_bytes [[buffer(1)]],
    device uchar* output_bytes [[buffer(2)]],
    constant verify_fused_detail::VerifyFusedRowsF32Args& a [[buffer(3)]],
    device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sw[2560];
    if (!a.tokens || a.tokens > 4096u ||
        a.columns < 32u || a.columns > 2560u || (a.columns % 32u) != 0u ||
        a.outputs != 1u || !a.splits || a.splits > 64u ||
        (a.input_stride_bytes % 4u) != 0u || (a.output_stride_bytes % 4u) != 0u ||
        a.input_stride_bytes < ulong(a.columns) * 4ul || a.output_stride_bytes < 4ul) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    // Each 160-column split leaves five terms per lane in the original reduction order.
    if (a.columns == 2560u && a.splits == 16u) {
        const uint tok = group * 8u + uint(sg);
        if (tok >= a.tokens) return;
        device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(tok) * a.input_stride_bytes);
        device float* y_row = reinterpret_cast<device float*>(output_bytes + ulong(tok) * a.output_stride_bytes);
        float total = 0.0f;
        #pragma unroll 4
        for (uint sp = 0u; sp < 16u; ++sp) {
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 5u; ++i) {
                const uint k = sp * 160u + i * 32u + uint(lane);
                sum += weights[k] * x_row[k];
            }
            const float part = simd_sum(sum);
            if (!lane) {
                if (!isfinite(part)) verify_fused_detail::flag_nonfinite(error);
                total += part;
            }
        }
        if (!lane) verify_fused_detail::checked_write(y_row, 0u, total, error);
        return;
    }
    for (uint k = uint(tid); k < a.columns; k += 256u) {
        sw[k] = weights[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tok = group * 8u + uint(sg);
    if (tok >= a.tokens) return;

    device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(tok) * a.input_stride_bytes);
    device float* y_row = reinterpret_cast<device float*>(output_bytes + ulong(tok) * a.output_stride_bytes);

    if (a.splits <= 1u || a.columns < 1024u) {
        float sum = 0.0f;
        for (uint k = uint(lane); k < a.columns; k += 32u) {
            sum += sw[k] * x_row[k];
        }
        const float total = simd_sum(sum);
        if (!lane) verify_fused_detail::checked_write(y_row, 0u, total, error);
        return;
    }

    const uint width = ((a.columns + a.splits * 32u - 1u) / (a.splits * 32u)) * 32u;
    float total = 0.0f;
    for (uint sp = 0u; sp < a.splits; ++sp) {
        const uint begin = sp * width;
        const uint end = begin < a.columns ? min(begin + width, a.columns) : a.columns;
        float sum = 0.0f;
        for (uint k = begin + uint(lane); k < end; k += 32u) {
            sum += sw[k] * x_row[k];
        }
        const float part = simd_sum(sum);
        if (!lane) {
            if (!isfinite(part)) verify_fused_detail::flag_nonfinite(error);
            total += part;
        }
    }
    if (!lane) verify_fused_detail::checked_write(y_row, 0u, total, error);
}

kernel void nax_grouped_tasks_indirect(device const uint* counts [[buffer(0)]], device uint* tasks [[buffer(1)]],
    constant uint4& s [[buffer(2)]], device uint* indirect [[buffer(3)]], constant uint2& grid_x [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // One 128-thread group. Each lane owns four consecutive experts in the
    // original order. Scan the three tile counts and the route total together.
    threadgroup uint4 totals[4];
    if (!s.x || s.x > 512u || s.w != 32u) {
        if (!tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        if (tid < 48u) indirect[tid] = 0u;
        return;
    }
    const uint first = (uint(sg) * 32u + lane) * 4u;
    uint3 tiles[4];
    uint4 local_sum = 0u;
    for (uint j = 0; j < 4u; ++j) {
        const uint n = first + j < s.x ? counts[first + j] : 0u;
        if (n > s.z) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        const uint c = min(n, s.z);
        tiles[j] = uint3((c + 31u) / 32u, (c + 63u) / 64u, (c + 95u) / 96u);
        local_sum += uint4(tiles[j], n);
    }
    const uint4 prefix = uint4(simd_prefix_exclusive_sum(local_sum.x), simd_prefix_exclusive_sum(local_sum.y),
                              simd_prefix_exclusive_sum(local_sum.z), simd_prefix_exclusive_sum(local_sum.w));
    if (lane == 31u) totals[sg] = prefix + local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint3 offset = prefix.xyz;
    uint4 sum = 0u;
    for (uint i = 0; i < 4u; ++i) {
        if (i < sg) offset += totals[i].xyz;
        sum += totals[i];
    }
    const uint total = sum.x, total64 = sum.y, total96 = sum.z, routes = sum.w;
    const uint bound = s.z * s.y / s.w + s.x;
    const uint step64 = 2u * s.w;
    const uint step96 = 3u * s.w;
    const uint bound64 = min(s.z * s.y / step64 + s.x, 1984u);
    const uint bound96 = min(s.z * s.y / step96 + s.x, 1984u);
    device uint* tasks64 = indirect + 64u;
    device uint* tasks96 = indirect + 4096u;
    if (!tid) {
        const uint live_tiles = min(total, bound);
        const uint live_tiles64 = min(total64, bound64);
        const uint live_tiles96 = min(total96, bound96);
        tasks[0] = live_tiles;
        tasks[1] = routes;
        tasks64[0] = live_tiles64;
        tasks64[1] = routes;
        tasks96[0] = live_tiles96;
        tasks96[1] = routes;
        if (total > bound || total64 > bound64 || total96 > bound96 || routes != s.z * s.y) {
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        }
        indirect[0]  = grid_x.x; indirect[1]  = live_tiles;   indirect[2]  = 1; indirect[3]  = 0;
        indirect[4]  = grid_x.y; indirect[5]  = live_tiles;   indirect[6]  = 1; indirect[7]  = 0;
        indirect[8]  = 4;        indirect[9]  = live_tiles;   indirect[10] = 1; indirect[11] = 0;
        indirect[12] = 16;       indirect[13] = live_tiles;   indirect[14] = 1; indirect[15] = 0;
        indirect[16] = 10;       indirect[17] = live_tiles;   indirect[18] = 1; indirect[19] = 0;
        indirect[20] = 20;       indirect[21] = live_tiles;   indirect[22] = 1; indirect[23] = 0;
        indirect[24] = 32;       indirect[25] = live_tiles;   indirect[26] = 1; indirect[27] = 0;
        indirect[28] = grid_x.x; indirect[29] = live_tiles;   indirect[30] = 1; indirect[31] = 0;
        indirect[32] = grid_x.y; indirect[33] = live_tiles64; indirect[34] = 1; indirect[35] = 0;
        indirect[36] = grid_x.y; indirect[37] = live_tiles96; indirect[38] = 1; indirect[39] = 0;
        indirect[40] = grid_x.x; indirect[41] = live_tiles64; indirect[42] = 1; indirect[43] = 0;
        indirect[44] = grid_x.x; indirect[45] = live_tiles96; indirect[46] = 1; indirect[47] = 0;
    }
    // Clear only the unused slots. The writers below own disjoint spans.
    for (uint i = total + tid; i < bound; i += 128u) { tasks[2 + 2 * i] = UINT_MAX; tasks[3 + 2 * i] = UINT_MAX; }
    for (uint i = total64 + tid; i < bound64; i += 128u) { tasks64[2 + 2 * i] = UINT_MAX; tasks64[3 + 2 * i] = UINT_MAX; }
    for (uint i = total96 + tid; i < bound96; i += 128u) { tasks96[2 + 2 * i] = UINT_MAX; tasks96[3 + 2 * i] = UINT_MAX; }
    for (uint j = 0; j < 4u; ++j) {
        const uint e = first + j;
        const uint3 n = tiles[j];
        for (uint i = 0; i < n.x && offset.x + i < bound; ++i) {
            tasks[2 + 2 * (offset.x + i)] = e;
            tasks[3 + 2 * (offset.x + i)] = i * s.w;
        }
        for (uint i = 0; i < n.y && offset.y + i < bound64; ++i) {
            tasks64[2 + 2 * (offset.y + i)] = ((offset.x + 2u * i) << 16u) | e;
            tasks64[3 + 2 * (offset.y + i)] = i * step64;
        }
        for (uint i = 0; i < n.z && offset.z + i < bound96; ++i) {
            tasks96[2 + 2 * (offset.z + i)] = ((offset.x + 3u * i) << 16u) | e;
            tasks96[3 + 2 * (offset.z + i)] = i * step96;
        }
        offset += n;
    }
}

namespace qwen4_router_detail {

// Cross-threadgroup arrival/reduction adapted from Splash 1.4.0 split_reduce.h (Apache-2.0, see NOTICE).
static inline bool split_arrive_last(device atomic_uint* counter, uint splits, ushort tid, threadgroup uint* arrival) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
        if (prev == splits - 1u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        *arrival = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != splits - 1u) return false;
    threadgroup_barrier(mem_flags::mem_device);
    return true;
}

static inline void split_release(device atomic_uint* counter, ushort tid) {
    if (tid == 0u) {
        atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
}

struct VerifyFusedRouterTopkSharedArgs {
    uint tokens;
    uint columns;
    uint outputs;
    uint splits;
    uint selected;
    uint mode;
    uint normalise;
    uint exp_groups;
    ulong input_stride_bytes;
    ulong router_stride_bytes;
    ulong shared_stride_bytes;
};
static_assert(sizeof(VerifyFusedRouterTopkSharedArgs) == 56, "VerifyFusedRouterTopkSharedArgs ABI");

static inline float sigmoid_exact(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    const float e = exp(x);
    return e / (1.0f + e);
}

static inline float softplus_exact(float x) {
    const float z = exp(-abs(x));
    const float sum = 1.0f + z;
    return max(x, 0.0f) + (sum == 1.0f ? z : log(sum) * (z / (sum - 1.0f)));
}

static inline float route_activation_exact(float logit, float maximum, uint mode, uint normalise) {
    if (!mode) return exp(logit - maximum);
    if (normalise) return exp(-softplus_exact(-logit) + softplus_exact(-maximum));
    return sigmoid_exact(logit);
}

static inline void checked_write_f32(device float* dst, ulong idx, float val, device atomic_uint* error) {
    if (!isfinite(val)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    dst[idx] = val;
}

static inline void checked_write_f32_coherent(device coherent(device) float* dst, ulong idx, float val, device atomic_uint* error) {
    if (!isfinite(val)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    dst[idx] = val;
}

template <uint T>
static inline void expert_gate_accum_qwen4_f32(
    device const float* w_row,
    device const uchar* input_bytes,
    device coherent(device) uchar* exp_out_bytes,
    uint columns,
    uint out,
    ulong input_stride_bytes,
    ulong output_stride_bytes,
    ushort lane,
    device atomic_uint* error) {
    float s[T];
    #pragma unroll
    for (uint m = 0u; m < T; ++m) s[m] = 0.0f;

    device const uchar* x_col = input_bytes + ulong(lane) * sizeof(float);
    #pragma unroll 4
    for (uint k = uint(lane); k < columns; k += 32u, x_col += 128ul) {
        const float w = w_row[k];
        #pragma unroll
        for (uint m = 0u; m < T; ++m) {
            const float xv = *reinterpret_cast<device const float*>(x_col + ulong(m) * input_stride_bytes);
            s[m] = fma(w, xv, s[m]);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < T; ++m) {
        const float total = simd_sum(s[m]);
        if (!lane) {
            device coherent(device) float* y_row = reinterpret_cast<device coherent(device) float*>(
                exp_out_bytes + ulong(m) * output_stride_bytes);
            checked_write_f32_coherent(y_row, out, total, error);
        }
    }
}

} // namespace qwen4_router_detail

// Single-dispatch 0-ULP barrier-free 256-thread (8 SGs/TG, 128 B SRAM) fusion of FP32 router projection
// (32 TGs x 8 experts = 256 experts) + shared-expert scalar gate + single-pass 1-SG/token Top-8 routing.
kernel void verify_fused_router_topk_shared_qwen4_f32(
    device const float* exp_weights [[buffer(0)]],
    device const float* shared_weights [[buffer(1)]],
    device const uchar* input_bytes [[buffer(2)]],
    device coherent(device) uchar* exp_out_bytes [[buffer(3)]],
    device uchar* shared_out_bytes [[buffer(4)]],
    device uint* out_indices [[buffer(5)]],
    device float* out_weights [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    device atomic_uint* route_counter [[buffer(8)]],
    constant qwen4_router_detail::VerifyFusedRouterTopkSharedArgs& a [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_part[32];

    if (!a.tokens || a.tokens > 8u || a.columns < 32u || a.columns > 65536u || (a.columns % 32u) != 0u ||
        a.outputs != 256u || a.selected != 8u || a.exp_groups != 32u || a.splits > 32u ||
        a.mode > 1u || a.normalise > 1u ||
        (a.input_stride_bytes % 4u) != 0u || (a.router_stride_bytes % 4u) != 0u || (a.shared_stride_bytes % 4u) != 0u ||
        a.input_stride_bytes < ulong(a.columns) * 4ul || a.router_stride_bytes < ulong(a.outputs) * 4ul) {
        if (!group && !tid) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }

    if (group < a.exp_groups) {
        const uint out = group * 8u + uint(sg);
        device const float* w_row = exp_weights + ulong(out) * a.columns;
        switch (a.tokens) {
            case 1u: qwen4_router_detail::expert_gate_accum_qwen4_f32<1>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 2u: qwen4_router_detail::expert_gate_accum_qwen4_f32<2>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 3u: qwen4_router_detail::expert_gate_accum_qwen4_f32<3>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 4u: qwen4_router_detail::expert_gate_accum_qwen4_f32<4>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 5u: qwen4_router_detail::expert_gate_accum_qwen4_f32<5>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 6u: qwen4_router_detail::expert_gate_accum_qwen4_f32<6>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            case 7u: qwen4_router_detail::expert_gate_accum_qwen4_f32<7>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
            default: qwen4_router_detail::expert_gate_accum_qwen4_f32<8>(w_row, input_bytes, exp_out_bytes, a.columns, out, a.input_stride_bytes, a.router_stride_bytes, lane, error); break;
        }

        threadgroup uint* arrival_ptr = reinterpret_cast<threadgroup uint*>(s_part);
        if (qwen4_router_detail::split_arrive_last(route_counter, a.exp_groups, tid, arrival_ptr)) {
            const uint row = uint(sg);
            if (row < a.tokens) {
                device coherent(device) const float* row_logits = reinterpret_cast<device coherent(device) const float*>(
                    exp_out_bytes + ulong(row) * a.router_stride_bytes);
                device uint* row_indices = out_indices + ulong(row) * 8ul;
                device float* row_weights = out_weights + ulong(row) * 8ul;
                float r_cand[8];
                uint bad_in = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    const uint i = uint(lane) + k * 32u;
                    const float value = row_logits[i];
                    if (!isfinite(value)) bad_in = 1u;
                    r_cand[k] = isfinite(value) ? value : -INFINITY;
                }
                if (bad_in) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                float chosen_logit_0 = 0.0f;
                float chosen_lo = 0.0f;
                for (uint sel = 0u; sel < 8u; ++sel) {
                    float best = -INFINITY;
                    uint expert = 0xffffffffu;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 8u; ++k) {
                        const uint i = uint(lane) + k * 32u;
                        if (r_cand[k] > best || (r_cand[k] == best && i < expert)) {
                            best = r_cand[k];
                            expert = i;
                        }
                    }
                    const float score = simd_max(best);
                    uint chosen = simd_min(best == score ? expert : 0xffffffffu);
                    if (chosen >= 256u) {
                        if (lane == 0u) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
                        chosen = 0u;
                    }
                    if (lane == 0u) row_indices[sel] = chosen;
                    const float chosen_val = isfinite(score) ? score : row_logits[chosen];
                    if (sel == 0u) chosen_logit_0 = chosen_val;
                    if (sel == uint(lane)) chosen_lo = chosen_val;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 8u; ++k) {
                        if (chosen == uint(lane) + k * 32u) r_cand[k] = -INFINITY;
                    }
                }
                const float act_lo = (uint(lane) < 8u)
                    ? qwen4_router_detail::route_activation_exact(chosen_lo, chosen_logit_0, a.mode, a.normalise)
                    : 0.0f;
                float sum = a.mode ? 1.0f : 0.0f;
                if (a.normalise) {
                    sum = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) sum += simd_broadcast(act_lo, ushort(i));
                } else if (!a.mode) {
                    for (uint base_i = 0u; base_i < 256u; base_i += 32u) {
                        const float term = exp(row_logits[base_i + uint(lane)] - chosen_logit_0);
                        #pragma clang loop unroll(full)
                        for (uint l = 0u; l < 32u; ++l) sum += simd_broadcast(term, ushort(l));
                    }
                }
                if (!isfinite(sum) || sum <= 0.0f) {
                    if (lane == 0u) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                    sum = 1.0f;
                }
                if (uint(lane) < 8u) {
                    qwen4_router_detail::checked_write_f32(row_weights, uint(lane), act_lo / sum, error);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            qwen4_router_detail::split_release(route_counter, tid);
        }
        return;
    }

    const uint tok = group - a.exp_groups;
    if (tok >= a.tokens) return;
    device const float* x_row = reinterpret_cast<device const float*>(input_bytes + ulong(tok) * a.input_stride_bytes);
    device float* y_row = reinterpret_cast<device float*>(shared_out_bytes + ulong(tok) * a.shared_stride_bytes);

    if (a.splits <= 1u) {
        if (sg != 0u) return;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint k = uint(lane); k < a.columns; k += 32u) {
            sum = fma(shared_weights[k], x_row[k], sum);
        }
        const float total = simd_sum(sum);
        if (!lane) qwen4_router_detail::checked_write_f32(y_row, 0u, total, error);
        return;
    }

    const uint width = ((a.columns + a.splits * 32u - 1u) / (a.splits * 32u)) * 32u;
    for (uint sp = uint(sg); sp < a.splits; sp += 8u) {
        const uint begin = sp * width;
        const uint end = begin < a.columns ? min(begin + width, a.columns) : a.columns;
        float sum = 0.0f;
        #pragma unroll 4
        for (uint k = begin + uint(lane); k < end; k += 32u) {
            sum = fma(shared_weights[k], x_row[k], sum);
        }
        const float part = simd_sum(sum);
        if (!lane) {
            if (!isfinite(part)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            s_part[sp] = part;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint sp = 0u; sp < a.splits; ++sp) {
            total += s_part[sp];
        }
        qwen4_router_detail::checked_write_f32(y_row, 0u, total, error);
    }
}
