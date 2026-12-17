// Batch independent token rows while retaining the existing split16 and residual arithmetic.
#include <metal_stdlib>
using namespace metal;
float sigmoid_value(float x);
void checked_store(device float* output, uint index, float value, device atomic_uint* error);

inline uint nonfin_hc(float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u ? 1u : 0u; }

kernel void graph_hc_rows_inject_partials(device const float* weights [[buffer(0)]], device const float* input [[buffer(1)]], device float* partials [[buffer(2)]], constant uint4& shape [[buffer(3)]], device atomic_uint* error [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]], ushort row [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint tok0 = group.z * 16u;
    if (row >= shape.y || tok0 >= shape.w) return;
    const uint nt = min(16u, shape.w - tok0);
    const uint width = ((shape.x + shape.z * 32u - 1u) / (shape.z * 32u)) * 32u;
    const uint begin = group.y * width, end = min(begin + width, shape.x);
    device const float* w_row = weights + ulong(row) * shape.x;
    device const float* x_base = input + ulong(tok0) * shape.x;
    float sums[16] = {0.0f};
    if (nt == 16u) {
        for (uint column = begin + lane; column < end; column += 32u) {
            const float w = w_row[column];
            device const float* x_col = x_base + column;
            #pragma unroll
            for (uint m = 0u; m < 16u; ++m) sums[m] += w * x_col[ulong(m) * shape.x];
        }
    } else {
        for (uint column = begin + lane; column < end; column += 32u) {
            const float w = w_row[column];
            device const float* x_col = x_base + column;
            for (uint m = 0u; m < nt; ++m) sums[m] += w * x_col[ulong(m) * shape.x];
        }
    }
    for (uint m = 0u; m < nt; ++m) {
        const float total = simd_sum(sums[m]);
        if (!lane) checked_store(partials, ((tok0 + m) * shape.y + row) * shape.z + group.y, total, error);
    }
}
kernel void graph_hc_rows_inject_partials_nax(device const float* weights [[buffer(0)]], device const float* input [[buffer(1)]], device float* partials [[buffer(2)]], constant uint4& shape [[buffer(3)]], device atomic_uint* error [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]], ushort row [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint tok0 = group.z * 16u;
    const uint width = ((shape.x + shape.z * 32u - 1u) / (shape.z * 32u)) * 32u;
    const uint begin = group.y * width, end = min(begin + width, shape.x);
    if (shape.y == 4u) {
        const uint my_tok0 = tok0 + uint(row) * 4u;
        if (row >= 4u || my_tok0 >= shape.w) return;
        const uint my_nt = min(4u, shape.w - my_tok0);
        device const float* w0 = weights;
        device const float* w1 = w0 + shape.x;
        device const float* w2 = w1 + shape.x;
        device const float* w3 = w2 + shape.x;
        device const float* x_base = input + ulong(my_tok0) * shape.x;
        float4 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        if (my_nt == 4u) {
            for (uint column = begin + lane; column < end; column += 32u) {
                const float4 wv(w0[column], w1[column], w2[column], w3[column]);
                device const float* x_col = x_base + column;
                s0 += wv * x_col[0ul * shape.x];
                s1 += wv * x_col[1ul * shape.x];
                s2 += wv * x_col[2ul * shape.x];
                s3 += wv * x_col[3ul * shape.x];
            }
        } else {
            for (uint column = begin + lane; column < end; column += 32u) {
                const float4 wv(w0[column], w1[column], w2[column], w3[column]);
                device const float* x_col = x_base + column;
                s0 += wv * x_col[0ul * shape.x];
                if (my_nt > 1u) s1 += wv * x_col[1ul * shape.x];
                if (my_nt > 2u) s2 += wv * x_col[2ul * shape.x];
            }
        }
        const auto emit4 = [&](uint m, float4 sm) {
            const float t0 = simd_sum(sm.x), t1 = simd_sum(sm.y), t2 = simd_sum(sm.z), t3 = simd_sum(sm.w);
            if (!lane) {
                const uint out_base = (my_tok0 + m) * 4u * shape.z + group.y;
                checked_store(partials, out_base + 0u * shape.z, t0, error);
                checked_store(partials, out_base + 1u * shape.z, t1, error);
                checked_store(partials, out_base + 2u * shape.z, t2, error);
                checked_store(partials, out_base + 3u * shape.z, t3, error);
            }
        };
        emit4(0u, s0);
        if (my_nt > 1u) emit4(1u, s1);
        if (my_nt > 2u) emit4(2u, s2);
        if (my_nt > 3u) emit4(3u, s3);
        return;
    }
    if (row >= shape.y || tok0 >= shape.w) return;
    const uint nt = min(16u, shape.w - tok0);
    device const float* w_row = weights + ulong(row) * shape.x;
    device const float* x_base = input + ulong(tok0) * shape.x;
    float sums[16] = {0.0f};
    if (nt == 16u) {
        for (uint column = begin + lane; column < end; column += 32u) {
            const float w = w_row[column];
            device const float* x_col = x_base + column;
            #pragma unroll
            for (uint m = 0u; m < 16u; ++m) sums[m] += w * x_col[ulong(m) * shape.x];
        }
    } else {
        for (uint column = begin + lane; column < end; column += 32u) {
            const float w = w_row[column];
            device const float* x_col = x_base + column;
            for (uint m = 0u; m < nt; ++m) sums[m] += w * x_col[ulong(m) * shape.x];
        }
    }
    for (uint m = 0u; m < nt; ++m) {
        const float total = simd_sum(sums[m]);
        if (!lane) checked_store(partials, ((tok0 + m) * shape.y + row) * shape.z + group.y, total, error);
    }
}
kernel void graph_hc_rows_inject_reduce(device const float* partials [[buffer(0)]], device float* output [[buffer(1)]], constant uint4& shape [[buffer(2)]], device atomic_uint* error [[buffer(7)]], uint row [[thread_position_in_grid]]) {
    if (row >= shape.w * shape.y) return;
    float sum = 0.0f;
    if (shape.z == 16u) {
        device const packed_float4* p4 = reinterpret_cast<device const packed_float4*>(partials + ulong(row) * 16ul);
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const float4 v = float4(p4[q]);
            sum = (((sum + v.x) + v.y) + v.z) + v.w;
        }
    } else {
        for (uint i = 0u; i < shape.z; ++i) sum += partials[row * shape.z + i];
    }
    checked_store(output, row, sum, error);
}
kernel void graph_hc_rows_read(device const float* normalized [[buffer(0)]], device const float* scores [[buffer(1)]], device const float* inject [[buffer(2)]], device float* output [[buffer(3)]], device float* scales [[buffer(4)]], constant uint4& shape [[buffer(5)]], device atomic_uint* error [[buffer(7)]], uint index [[thread_position_in_grid]]) {
    const uint quads = shape.y >> 2u;
    const uint token = index / quads, col4 = (index % quads) << 2u;
    if (token >= shape.z) return;
    float4 total = float4(0.0f);
    bool4 ok = bool4(true);
    for (uint branch = 0u; branch < shape.x; ++branch) {
        const ulong at = (ulong(token) * shape.x + branch) * shape.y + col4;
        const float4 n = float4(*reinterpret_cast<device const packed_float4*>(normalized + at));
        const float4 s = float4(*reinterpret_cast<device const packed_float4*>(scores + at));
        ok = ok && isfinite(n) && isfinite(s);
        total.x = fma(n.x, sigmoid_value(s.x), total.x);
        total.y = fma(n.y, sigmoid_value(s.y), total.y);
        total.z = fma(n.z, sigmoid_value(s.z), total.z);
        total.w = fma(n.w, sigmoid_value(s.w), total.w);
    }
    const float4 out4 = total / float(shape.x);
    if (all(ok) && all(isfinite(out4))) {
        *reinterpret_cast<device packed_float4*>(output + ulong(index) * 4ul) = packed_float4(out4);
    } else {
        atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        for (uint k = 0u; k < 4u; ++k) {
            if (ok[k]) checked_store(output, index * 4u + k, out4[k], error);
        }
    }
    if (col4 < shape.x) {
        if (col4 == 0u && shape.x == 4u && all(ok)) {
            const float4 inj = float4(*reinterpret_cast<device const packed_float4*>(inject + ulong(token) * 4ul));
            if (all(isfinite(inj))) {
                const float4 sc4(2.0f * sigmoid_value(inj.x / 4.0f),
                                 2.0f * sigmoid_value(inj.y / 4.0f),
                                 2.0f * sigmoid_value(inj.z / 4.0f),
                                 2.0f * sigmoid_value(inj.w / 4.0f));
                if (!all(isfinite(sc4))) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                *reinterpret_cast<device packed_float4*>(scales + ulong(token) * 4ul) = packed_float4(sc4);
                return;
            }
        }
        for (uint k = 0u; k < 4u && col4 + k < shape.x; ++k) {
            if (!ok[k]) continue;
            const uint at = token * shape.x + col4 + k;
            if (!isfinite(inject[at])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); continue; }
            checked_store(scales, at, 2.0f * sigmoid_value(inject[at] / float(shape.x)), error);
        }
    }
}
kernel void graph_hc_rows_write(device const float* streams [[buffer(0)]], device const float* input [[buffer(1)]], device const float* scales [[buffer(2)]], device float* output [[buffer(3)]], constant uint4& shape [[buffer(4)]], device atomic_uint* error [[buffer(7)]], uint index [[thread_position_in_grid]]) {
    const uint ch_quads = shape.y >> 2u;
    const uint width_quads = shape.x * ch_quads;
    const uint token = index / width_quads, rem = index % width_quads;
    if (token >= shape.z) return;
    const uint branch = rem / ch_quads, col4 = (rem % ch_quads) << 2u;
    const float4 st = float4(*reinterpret_cast<device const packed_float4*>(streams + ulong(index) * 4ul));
    const float4 xv = float4(*reinterpret_cast<device const packed_float4*>(input + ulong(token) * shape.y + col4));
    const float sc = scales[ulong(token) * shape.x + branch];
    const float4 out4 = st + sc * xv;
    if (!all(isfinite(out4))) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    *reinterpret_cast<device packed_float4*>(output + ulong(index) * 4ul) = packed_float4(out4);
}
kernel void graph_hc_rows_write_rms(device const float* streams [[buffer(0)]], device const float* input [[buffer(1)]],
    device const float* scales [[buffer(2)]], device const float* gains [[buffer(3)]], device float* output [[buffer(4)]],
    device float* normalized [[buffer(5)]], constant uint4& shape [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (group >= shape.z || sg >= shape.x) return;
    const uint token = group, branch = sg, channels = shape.y;
    const ulong base = (ulong(token) * shape.x + branch) * channels;
    const float scale = scales[ulong(token) * shape.x + branch];
    float sum = 0.0f;
    if (channels == 2560u) {
        float rv[80];
        uint bad = 0u;
        #pragma unroll 4
        for (uint k = 0u; k < 80u; ++k) {
            const uint j = uint(lane) + k * 32u;
            const float v = streams[base + j] + scale * input[ulong(token) * 2560ul + j];
            if (!isfinite(v)) bad = 1u;
            output[base + j] = v;
            rv[k] = v;
            sum += v * v;
        }
        sum = simd_sum(sum);
        const float denominator = sum / 2560.0f + as_type<float>(shape.w);
        if (simd_or(bad) || !isfinite(sum) || !isfinite(denominator)) {
            if (!lane) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const float inv = rsqrt(denominator);
        uint bad2 = 0u;
        #pragma unroll 4
        for (uint k = 0u; k < 80u; ++k) {
            const uint j = uint(lane) + k * 32u;
            const float g = gains[ulong(branch) * 2560ul + j];
            const float n = (rv[k] * inv) * g;
            if (!isfinite(g) || !isfinite(n)) bad2 = 1u;
            normalized[base + j] = n;
        }
        if (simd_or(bad2) && !lane) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    if (channels == 2048u) {
        float rv[64];
        uint bad = 0u;
        #pragma unroll 4
        for (uint k = 0u; k < 64u; ++k) {
            const uint j = uint(lane) + k * 32u;
            const float v = streams[base + j] + scale * input[ulong(token) * 2048ul + j];
            if (!isfinite(v)) bad = 1u;
            output[base + j] = v;
            rv[k] = v;
            sum += v * v;
        }
        sum = simd_sum(sum);
        const float denominator = sum / 2048.0f + as_type<float>(shape.w);
        if (simd_or(bad) || !isfinite(sum) || !isfinite(denominator)) {
            if (!lane) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const float inv = rsqrt(denominator);
        uint bad2 = 0u;
        #pragma unroll 4
        for (uint k = 0u; k < 64u; ++k) {
            const uint j = uint(lane) + k * 32u;
            const float g = gains[ulong(branch) * 2048ul + j];
            const float n = (rv[k] * inv) * g;
            if (!isfinite(g) || !isfinite(n)) bad2 = 1u;
            normalized[base + j] = n;
        }
        if (simd_or(bad2) && !lane) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    for (uint j = lane; j < channels; j += 32) {
        const float v = streams[base + j] + scale * input[ulong(token) * channels + j];
        checked_store(output, base + j, v, error);
        sum += v * v;
    }
    sum = simd_sum(sum);
    const float denominator = sum / float(channels) + as_type<float>(shape.w);
    if (!isfinite(sum) || !isfinite(denominator)) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    const float inv = rsqrt(denominator);
    for (uint j = lane; j < channels; j += 32) {
        const float g = gains[branch * channels + j];
        if (!isfinite(g)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        checked_store(normalized, base + j, (output[base + j] * inv) * g, error);
    }
}
kernel void graph_hc_rows_write_rms_nax(device const float* streams [[buffer(0)]], device const float* input [[buffer(1)]],
    device const float* scales [[buffer(2)]], device const float* gains [[buffer(3)]], device float* output [[buffer(4)]],
    device float* normalized [[buffer(5)]], constant uint4& shape [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float v_tile[80][32];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;
    if (!tid) { shared_inv = 0.0f; shared_abort = 0u; }
    if (group >= shape.z * shape.x) return;
    const uint token = group / shape.x, branch = group % shape.x, channels = shape.y;
    const ulong base = ulong(group) * channels, in_base = ulong(token) * channels, g_base = ulong(branch) * channels;
    const float scale = scales[token * shape.x + branch];
    if (channels == 2560u) {
        float4 rv4[5];
        uint bad = 0u;
        #pragma unroll
        for (uint q = 0u; q < 5u; ++q) {
            const uint idx4 = (q * 128u + uint(tid)) * 4u;
            const float4 st4 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + idx4));
            const float4 in4 = float4(*reinterpret_cast<device const packed_float4*>(input + in_base + idx4));
            const float4 r4 = st4 + scale * in4;
            rv4[q] = r4;
            bad |= nonfin_hc(r4.x) | nonfin_hc(r4.y) | nonfin_hc(r4.z) | nonfin_hc(r4.w);
            *reinterpret_cast<device packed_float4*>(output + base + idx4) = packed_float4(r4);
            *reinterpret_cast<threadgroup float4*>(&v_tile[idx4 >> 5u][idx4 & 31u]) = r4;
        }
        if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sum = 0.0f;
            for (uint m = 0u; m < 80u; ++m) { const float vm = v_tile[m][lane]; sum += vm * vm; }
            sum = simd_sum(sum);
            if (!lane) {
                const float denominator = sum / 2560.0f + as_type<float>(shape.w);
                const uint abort_flag = (nonfin_hc(sum) || nonfin_hc(denominator)) ? 1u : 0u;
                shared_abort = abort_flag;
                shared_inv = abort_flag ? 0.0f : rsqrt(denominator);
                if (abort_flag) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shared_abort) return;
        const float inv = shared_inv;
        uint nbad = 0u;
        #pragma unroll
        for (uint q = 0u; q < 5u; ++q) {
            const uint idx4 = (q * 128u + uint(tid)) * 4u;
            const float4 g4 = float4(*reinterpret_cast<device const packed_float4*>(gains + g_base + idx4));
            nbad |= nonfin_hc(g4.x) | nonfin_hc(g4.y) | nonfin_hc(g4.z) | nonfin_hc(g4.w);
            const float4 n4 = (rv4[q] * inv) * g4;
            nbad |= nonfin_hc(n4.x) | nonfin_hc(n4.y) | nonfin_hc(n4.z) | nonfin_hc(n4.w);
            *reinterpret_cast<device packed_float4*>(normalized + base + idx4) = packed_float4(n4);
        }
        if (nbad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    if (channels == 2048u) {
        float4 rv4[4];
        uint bad = 0u;
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint idx4 = (q * 128u + uint(tid)) * 4u;
            const float4 st4 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + idx4));
            const float4 in4 = float4(*reinterpret_cast<device const packed_float4*>(input + in_base + idx4));
            const float4 r4 = st4 + scale * in4;
            rv4[q] = r4;
            bad |= nonfin_hc(r4.x) | nonfin_hc(r4.y) | nonfin_hc(r4.z) | nonfin_hc(r4.w);
            *reinterpret_cast<device packed_float4*>(output + base + idx4) = packed_float4(r4);
            *reinterpret_cast<threadgroup float4*>(&v_tile[idx4 >> 5u][idx4 & 31u]) = r4;
        }
        if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sum = 0.0f;
            for (uint m = 0u; m < 64u; ++m) { const float vm = v_tile[m][lane]; sum += vm * vm; }
            sum = simd_sum(sum);
            if (!lane) {
                const float denominator = sum / 2048.0f + as_type<float>(shape.w);
                const uint abort_flag = (nonfin_hc(sum) || nonfin_hc(denominator)) ? 1u : 0u;
                shared_abort = abort_flag;
                shared_inv = abort_flag ? 0.0f : rsqrt(denominator);
                if (abort_flag) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shared_abort) return;
        const float inv = shared_inv;
        uint nbad = 0u;
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint idx4 = (q * 128u + uint(tid)) * 4u;
            const float4 g4 = float4(*reinterpret_cast<device const packed_float4*>(gains + g_base + idx4));
            nbad |= nonfin_hc(g4.x) | nonfin_hc(g4.y) | nonfin_hc(g4.z) | nonfin_hc(g4.w);
            const float4 n4 = (rv4[q] * inv) * g4;
            nbad |= nonfin_hc(n4.x) | nonfin_hc(n4.y) | nonfin_hc(n4.z) | nonfin_hc(n4.w);
            *reinterpret_cast<device packed_float4*>(normalized + base + idx4) = packed_float4(n4);
        }
        if (nbad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    if (sg == 0u) {
        float sum = 0.0f;
        for (uint j = lane; j < channels; j += 32u) {
            const float v = streams[base + j] + scale * input[in_base + j];
            checked_store(output, uint(base + j), v, error);
            sum += v * v;
        }
        sum = simd_sum(sum);
        const float denominator = sum / float(channels) + as_type<float>(shape.w);
        if (!isfinite(sum) || !isfinite(denominator)) { if (!lane) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
        const float inv = rsqrt(denominator);
        for (uint j = lane; j < channels; j += 32u) {
            const float g = gains[g_base + j];
            if (!isfinite(g)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            checked_store(normalized, uint(base + j), (output[base + j] * inv) * g, error);
        }
    }
}

inline ushort round_clean_bf16_hc(float v, thread uint& bad) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) { bad |= 1u; return 0u; }
    const ushort rounded = ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
    if ((rounded & 0x7f80u) == 0x7f80u) { bad |= 1u; return 0u; }
    return rounded;
}

kernel void graph_hc_rows_write_rms_bf16_nax(device const float* streams [[buffer(0)]], device const float* input [[buffer(1)]],
    device const float* scales [[buffer(2)]], device const float* gains [[buffer(3)]], device float* output [[buffer(4)]],
    device float* normalized [[buffer(5)]], constant uint4& shape [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    device ushort* norm_bf16 [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float v_tile[80][32];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;
    if (!tid) { shared_inv = 0.0f; shared_abort = 0u; }
    const uint padded_rows = ((shape.z + 31u) / 32u) * 32u;
    if (group >= padded_rows * shape.x) return;
    const uint channels = shape.y;
    const ulong base = ulong(group) * channels;
    if (group >= shape.z * shape.x) {
        #pragma unroll
        for (uint q = 0u; q < 5u; ++q) {
            const uint idx4 = (q * 128u + uint(tid)) * 4u;
            *reinterpret_cast<device ushort4*>(norm_bf16 + base + idx4) = ushort4(0u);
        }
        return;
    }
    const uint token = group / shape.x, branch = group % shape.x;
    const ulong in_base = ulong(token) * channels, g_base = ulong(branch) * channels;
    const float scale = scales[token * shape.x + branch];
    float4 rv4[5];
    uint bad = 0u;
    #pragma unroll
    for (uint q = 0u; q < 5u; ++q) {
        const uint idx4 = (q * 128u + uint(tid)) * 4u;
        const float4 st4 = float4(*reinterpret_cast<device const packed_float4*>(streams + base + idx4));
        const float4 in4 = float4(*reinterpret_cast<device const packed_float4*>(input + in_base + idx4));
        const float4 r4 = st4 + scale * in4;
        rv4[q] = r4;
        bad |= nonfin_hc(r4.x) | nonfin_hc(r4.y) | nonfin_hc(r4.z) | nonfin_hc(r4.w);
        *reinterpret_cast<device packed_float4*>(output + base + idx4) = packed_float4(r4);
        *reinterpret_cast<threadgroup float4*>(&v_tile[idx4 >> 5u][idx4 & 31u]) = r4;
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sum = 0.0f;
        #pragma unroll 8
        for (uint m = 0u; m < 80u; ++m) { const float vm = v_tile[m][lane]; sum += vm * vm; }
        sum = simd_sum(sum);
        if (!lane) {
            const float denominator = sum / 2560.0f + as_type<float>(shape.w);
            const uint abort_flag = (nonfin_hc(sum) || nonfin_hc(denominator)) ? 1u : 0u;
            shared_abort = abort_flag;
            shared_inv = abort_flag ? 0.0f : rsqrt(denominator);
            if (abort_flag) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_abort) return;
    const float inv = shared_inv;
    uint nbad = 0u;
    #pragma unroll
    for (uint q = 0u; q < 5u; ++q) {
        const uint idx4 = (q * 128u + uint(tid)) * 4u;
        const float4 g4 = float4(*reinterpret_cast<device const packed_float4*>(gains + g_base + idx4));
        nbad |= nonfin_hc(g4.x) | nonfin_hc(g4.y) | nonfin_hc(g4.z) | nonfin_hc(g4.w);
        const float4 n4 = (rv4[q] * inv) * g4;
        nbad |= nonfin_hc(n4.x) | nonfin_hc(n4.y) | nonfin_hc(n4.z) | nonfin_hc(n4.w);
        *reinterpret_cast<device packed_float4*>(normalized + base + idx4) = packed_float4(n4);
        *reinterpret_cast<device ushort4*>(norm_bf16 + base + idx4) = ushort4(
            round_clean_bf16_hc(n4.x, nbad), round_clean_bf16_hc(n4.y, nbad),
            round_clean_bf16_hc(n4.z, nbad), round_clean_bf16_hc(n4.w, nbad));
    }
    if (nbad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

struct HcRmsInjectArgs {
    uint tokens, padded_rows, stride_floats, eps_bits;
};

struct HcMixtureRmsInjectArgs {
    uint tokens, padded_rows, selected, eps_bits;
};

inline float4 unpack_bf16_quad_hc(ushort4 u) {
    return float4(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                  as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
}

inline void hc_norm_inject_quad_2560(
    float4 rv, float inv, ulong idx4, bool skip_f32_norm,
    device const float* gains, device const float* inject_weights,
    device float* tok_norm, device ushort* tok_bf16,
    thread float4& inj_acc, thread uint& bad) {
    const float4 g4 = float4(*reinterpret_cast<device const packed_float4*>(gains + idx4));
    bad |= nonfin_hc(g4.x) | nonfin_hc(g4.y) | nonfin_hc(g4.z) | nonfin_hc(g4.w);
    const float4 n4 = (rv * inv) * g4;
    if (!skip_f32_norm) *reinterpret_cast<device packed_float4*>(tok_norm + idx4) = packed_float4(n4);
    *reinterpret_cast<device ushort4*>(tok_bf16 + idx4) = ushort4(
        round_clean_bf16_hc(n4.x, bad), round_clean_bf16_hc(n4.y, bad),
        round_clean_bf16_hc(n4.z, bad), round_clean_bf16_hc(n4.w, bad));
    const float4 iw0 = float4(*reinterpret_cast<device const packed_float4*>(inject_weights + 0ul * 10240ul + idx4));
    const float4 iw1 = float4(*reinterpret_cast<device const packed_float4*>(inject_weights + 1ul * 10240ul + idx4));
    const float4 iw2 = float4(*reinterpret_cast<device const packed_float4*>(inject_weights + 2ul * 10240ul + idx4));
    const float4 iw3 = float4(*reinterpret_cast<device const packed_float4*>(inject_weights + 3ul * 10240ul + idx4));
    bad |= nonfin_hc(iw0.x) | nonfin_hc(iw0.y) | nonfin_hc(iw0.z) | nonfin_hc(iw0.w) |
           nonfin_hc(iw1.x) | nonfin_hc(iw1.y) | nonfin_hc(iw1.z) | nonfin_hc(iw1.w) |
           nonfin_hc(iw2.x) | nonfin_hc(iw2.y) | nonfin_hc(iw2.z) | nonfin_hc(iw2.w) |
           nonfin_hc(iw3.x) | nonfin_hc(iw3.y) | nonfin_hc(iw3.z) | nonfin_hc(iw3.w);
    inj_acc.x += dot(iw0, n4);
    inj_acc.y += dot(iw1, n4);
    inj_acc.z += dot(iw2, n4);
    inj_acc.w += dot(iw3, n4);
}

inline void hc_zero_padded_bf16_10240(device ushort* norm_bf16, uint token, ushort tid) {
    device ushort* zb = norm_bf16 + ulong(token) * 10240ul;
    #pragma unroll
    for (uint k = 0u; k < 10u; ++k) {
        *reinterpret_cast<device ushort4*>(zb + (k * 256u + uint(tid)) * 4u) = ushort4(0u);
    }
}

kernel void graph_hc_rows_rms_inject_bf16_nax(
    device const float* streams [[buffer(0)]],
    device const float* gains [[buffer(1)]],
    device const float* inject_weights [[buffer(2)]],
    device float* normalized [[buffer(3)]],
    device ushort* norm_bf16 [[buffer(4)]],
    device float* inject_out [[buffer(5)]],
    constant HcRmsInjectArgs& args [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    uint token [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sq[8];
    threadgroup uint sg_bad[8];
    threadgroup float4 sg_inj[8];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;
    const bool skip_f32_norm = (args.padded_rows & 0x80000000u) != 0u;
    const uint padded_rows = args.padded_rows & 0x7fffffffu;
    if (token >= padded_rows) return;
    if (token >= args.tokens) {
        hc_zero_padded_bf16_10240(norm_bf16, token, tid);
        return;
    }
    const uint c0 = uint(tid) * 4u, c1 = 1024u + c0, c2 = 2048u + c0;
    const float eps = as_type<float>(args.eps_bits);
    device const float* tok_in = streams + ulong(token) * ulong(args.stride_floats);
    device float* tok_norm = normalized + ulong(token) * 10240ul;
    device ushort* tok_bf16 = norm_bf16 + ulong(token) * 10240ul;
    float4 inj_acc(0.0f);
    uint total_bad = 0u;
    for (uint branch = 0u; branch < 4u; ++branch) {
        const ulong b_off = ulong(branch) * 2560ul;
        const float4 rv0 = float4(*reinterpret_cast<device const packed_float4*>(tok_in + b_off + c0));
        const float4 rv1 = float4(*reinterpret_cast<device const packed_float4*>(tok_in + b_off + c1));
        const float4 rv2 = (tid < 128u)
            ? float4(*reinterpret_cast<device const packed_float4*>(tok_in + b_off + c2))
            : float4(0.0f);
        uint bad = nonfin_hc(rv0.x) | nonfin_hc(rv0.y) | nonfin_hc(rv0.z) | nonfin_hc(rv0.w) |
                   nonfin_hc(rv1.x) | nonfin_hc(rv1.y) | nonfin_hc(rv1.z) | nonfin_hc(rv1.w);
        if (tid < 128u) bad |= nonfin_hc(rv2.x) | nonfin_hc(rv2.y) | nonfin_hc(rv2.z) | nonfin_hc(rv2.w);
        const float sq = simd_sum(dot(rv0, rv0) + dot(rv1, rv1) + dot(rv2, rv2));
        const uint wbad = simd_or(bad);
        if (!lane) { sg_sq[sg] = sq; sg_bad[sg] = wbad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float s_total = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
            const uint b_total = simd_or((lane < 8u) ? sg_bad[lane] : 0u);
            if (!lane) {
                const float denom = s_total / 2560.0f + eps;
                const uint ab = (b_total || nonfin_hc(s_total) || nonfin_hc(denom)) ? 1u : 0u;
                shared_abort = ab;
                shared_inv = ab ? 0.0f : rsqrt(denom);
                if (ab) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shared_abort) return;
        const float inv = shared_inv;
        hc_norm_inject_quad_2560(rv0, inv, b_off + c0, skip_f32_norm, gains, inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        hc_norm_inject_quad_2560(rv1, inv, b_off + c1, skip_f32_norm, gains, inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        if (tid < 128u) {
            hc_norm_inject_quad_2560(rv2, inv, b_off + c2, skip_f32_norm, gains, inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        }
    }
    const float4 warp_inj(simd_sum(inj_acc.x), simd_sum(inj_acc.y), simd_sum(inj_acc.z), simd_sum(inj_acc.w));
    const uint warp_bad = simd_or(total_bad);
    if (!lane) { sg_inj[sg] = warp_inj; sg_bad[sg] = warp_bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float4 iv = (lane < 8u) ? sg_inj[lane] : float4(0.0f);
        const uint bv = (lane < 8u) ? sg_bad[lane] : 0u;
        const float4 out_inj(simd_sum(iv.x), simd_sum(iv.y), simd_sum(iv.z), simd_sum(iv.w));
        const uint any_bad = simd_or(bv);
        if (!lane) {
            const uint ibad = any_bad | nonfin_hc(out_inj.x) | nonfin_hc(out_inj.y) | nonfin_hc(out_inj.z) | nonfin_hc(out_inj.w);
            if (ibad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            else *reinterpret_cast<device packed_float4*>(inject_out + ulong(token) * 4ul) = packed_float4(out_inj);
        }
    }
}

kernel void graph_hc_rows_write_rms_inject_bf16_nax(
    device const float* streams [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* gains [[buffer(3)]],
    device const float* inject_weights [[buffer(4)]],
    device float* output [[buffer(5)]],
    device float* normalized [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    device ushort* norm_bf16 [[buffer(8)]],
    device float* inject_out [[buffer(9)]],
    constant HcRmsInjectArgs& args [[buffer(10)]],
    uint token [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sq[8];
    threadgroup uint sg_bad[8];
    threadgroup float4 sg_inj[8];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;
    const bool skip_f32_norm = (args.padded_rows & 0x80000000u) != 0u;
    const uint padded_rows = args.padded_rows & 0x7fffffffu;
    if (token >= padded_rows) return;
    if (token >= args.tokens) {
        hc_zero_padded_bf16_10240(norm_bf16, token, tid);
        return;
    }
    const uint c0 = uint(tid) * 4u, c1 = 1024u + c0, c2 = 2048u + c0;
    const float eps = as_type<float>(args.eps_bits);
    const ulong tok_base = ulong(token) * 10240ul, in_base = ulong(token) * 2560ul;
    const float4 in0 = float4(*reinterpret_cast<device const packed_float4*>(input + in_base + c0));
    const float4 in1 = float4(*reinterpret_cast<device const packed_float4*>(input + in_base + c1));
    const float4 in2 = (tid < 128u)
        ? float4(*reinterpret_cast<device const packed_float4*>(input + in_base + c2))
        : float4(0.0f);
    const float4 sc4 = float4(*reinterpret_cast<device const packed_float4*>(scales + ulong(token) * 4ul));
    device const float* tok_st = streams + tok_base;
    device float* tok_out = output + tok_base;
    device float* tok_norm = normalized + tok_base;
    device ushort* tok_bf16 = norm_bf16 + tok_base;
    float4 inj_acc(0.0f);
    uint total_bad = nonfin_hc(sc4.x) | nonfin_hc(sc4.y) | nonfin_hc(sc4.z) | nonfin_hc(sc4.w);
    for (uint branch = 0u; branch < 4u; ++branch) {
        const ulong b_off = ulong(branch) * 2560ul;
        const float sc = sc4[branch];
        const float4 rv0 = float4(*reinterpret_cast<device const packed_float4*>(tok_st + b_off + c0)) + sc * in0;
        const float4 rv1 = float4(*reinterpret_cast<device const packed_float4*>(tok_st + b_off + c1)) + sc * in1;
        const float4 rv2 = (tid < 128u)
            ? (float4(*reinterpret_cast<device const packed_float4*>(tok_st + b_off + c2)) + sc * in2)
            : float4(0.0f);
        *reinterpret_cast<device packed_float4*>(tok_out + b_off + c0) = packed_float4(rv0);
        *reinterpret_cast<device packed_float4*>(tok_out + b_off + c1) = packed_float4(rv1);
        if (tid < 128u) *reinterpret_cast<device packed_float4*>(tok_out + b_off + c2) = packed_float4(rv2);
        uint bad = nonfin_hc(rv0.x) | nonfin_hc(rv0.y) | nonfin_hc(rv0.z) | nonfin_hc(rv0.w) |
                   nonfin_hc(rv1.x) | nonfin_hc(rv1.y) | nonfin_hc(rv1.z) | nonfin_hc(rv1.w);
        if (tid < 128u) bad |= nonfin_hc(rv2.x) | nonfin_hc(rv2.y) | nonfin_hc(rv2.z) | nonfin_hc(rv2.w);
        const float sq = simd_sum(dot(rv0, rv0) + dot(rv1, rv1) + dot(rv2, rv2));
        const uint wbad = simd_or(bad);
        if (!lane) { sg_sq[sg] = sq; sg_bad[sg] = wbad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float s_total = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
            const uint b_total = simd_or((lane < 8u) ? sg_bad[lane] : 0u);
            if (!lane) {
                const float denom = s_total / 2560.0f + eps;
                const uint ab = (b_total || nonfin_hc(s_total) || nonfin_hc(denom)) ? 1u : 0u;
                shared_abort = ab;
                shared_inv = ab ? 0.0f : rsqrt(denom);
                if (ab) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shared_abort) return;
        const float inv = shared_inv;
        hc_norm_inject_quad_2560(rv0, inv, b_off + c0, skip_f32_norm, gains, inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        hc_norm_inject_quad_2560(rv1, inv, b_off + c1, skip_f32_norm, gains, inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        if (tid < 128u) {
            hc_norm_inject_quad_2560(rv2, inv, b_off + c2, skip_f32_norm, gains, inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        }
    }
    const float4 warp_inj(simd_sum(inj_acc.x), simd_sum(inj_acc.y), simd_sum(inj_acc.z), simd_sum(inj_acc.w));
    const uint warp_bad = simd_or(total_bad);
    if (!lane) { sg_inj[sg] = warp_inj; sg_bad[sg] = warp_bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float4 iv = (lane < 8u) ? sg_inj[lane] : float4(0.0f);
        const uint bv = (lane < 8u) ? sg_bad[lane] : 0u;
        const float4 out_inj(simd_sum(iv.x), simd_sum(iv.y), simd_sum(iv.z), simd_sum(iv.w));
        const uint any_bad = simd_or(bv);
        if (!lane) {
            const uint ibad = any_bad | nonfin_hc(out_inj.x) | nonfin_hc(out_inj.y) | nonfin_hc(out_inj.z) | nonfin_hc(out_inj.w);
            if (ibad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            else *reinterpret_cast<device packed_float4*>(inject_out + ulong(token) * 4ul) = packed_float4(out_inj);
        }
    }
}

kernel void graph_mixture_hc_rows_write_rms_inject_bf16_nax(
    device const float* experts [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* shared [[buffer(2)]],
    device const float* shared_logit [[buffer(3)]],
    device const float* streams [[buffer(4)]],
    device const float* scales [[buffer(5)]],
    device float* output [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    device const float* next_gains [[buffer(8)]],
    device const float* next_inject_weights [[buffer(9)]],
    device float* next_normalized [[buffer(10)]],
    device ushort* next_norm_bf16 [[buffer(11)]],
    device float* next_inject_out [[buffer(12)]],
    constant HcMixtureRmsInjectArgs& args [[buffer(13)]],
    uint token [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sq[8];
    threadgroup uint sg_bad[8];
    threadgroup float4 sg_inj[8];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;
    const bool skip_f32_norm = (args.padded_rows & 0x80000000u) != 0u;
    const uint padded_rows = args.padded_rows & 0x7fffffffu;
    if (token >= padded_rows) return;
    if (token >= args.tokens) {
        hc_zero_padded_bf16_10240(next_norm_bf16, token, tid);
        return;
    }
    const float slogit = shared_logit[token];
    if (!isfinite(slogit)) {
        if (!tid) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const uint c0 = uint(tid) * 4u, c1 = 1024u + c0, c2 = 2048u + c0;
    const float sgate = sigmoid_value(slogit);
    const bool bf16_experts = (args.selected & 0x80000000u) != 0u;
    const uint sel = args.selected & 0x7fffffffu;
    device const float* row_shared = shared + ulong(token) * 2560ul;
    device const float* row_weights = weights + ulong(token) * ulong(sel);
    float4 mix0 = float4(*reinterpret_cast<device const packed_float4*>(row_shared + c0)) * sgate;
    float4 mix1 = float4(*reinterpret_cast<device const packed_float4*>(row_shared + c1)) * sgate;
    float4 mix2 = (tid < 128u)
        ? (float4(*reinterpret_cast<device const packed_float4*>(row_shared + c2)) * sgate)
        : float4(0.0f);
    uint bad_mix = 0u;
    if (bf16_experts) {
        device const ushort* row_exp_bf16 = reinterpret_cast<device const ushort*>(experts) + ulong(token) * ulong(sel) * 2560ul;
        if (sel == 10u) {
            #pragma unroll
            for (uint route = 0u; route < 10u; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_mix = 1u;
                device const ushort* er = row_exp_bf16 + ulong(route) * 2560ul;
                mix0 += w * unpack_bf16_quad_hc(*reinterpret_cast<device const ushort4*>(er + c0));
                mix1 += w * unpack_bf16_quad_hc(*reinterpret_cast<device const ushort4*>(er + c1));
                if (tid < 128u) mix2 += w * unpack_bf16_quad_hc(*reinterpret_cast<device const ushort4*>(er + c2));
            }
        } else {
            for (uint route = 0u; route < sel; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_mix = 1u;
                device const ushort* er = row_exp_bf16 + ulong(route) * 2560ul;
                mix0 += w * unpack_bf16_quad_hc(*reinterpret_cast<device const ushort4*>(er + c0));
                mix1 += w * unpack_bf16_quad_hc(*reinterpret_cast<device const ushort4*>(er + c1));
                if (tid < 128u) mix2 += w * unpack_bf16_quad_hc(*reinterpret_cast<device const ushort4*>(er + c2));
            }
        }
    } else {
        device const float* row_experts = experts + ulong(token) * ulong(sel) * 2560ul;
        if (sel == 10u) {
            #pragma unroll
            for (uint route = 0u; route < 10u; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_mix = 1u;
                device const float* er = row_experts + ulong(route) * 2560ul;
                mix0 += w * float4(*reinterpret_cast<device const packed_float4*>(er + c0));
                mix1 += w * float4(*reinterpret_cast<device const packed_float4*>(er + c1));
                if (tid < 128u) mix2 += w * float4(*reinterpret_cast<device const packed_float4*>(er + c2));
            }
        } else {
            for (uint route = 0u; route < sel; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_mix = 1u;
                device const float* er = row_experts + ulong(route) * 2560ul;
                mix0 += w * float4(*reinterpret_cast<device const packed_float4*>(er + c0));
                mix1 += w * float4(*reinterpret_cast<device const packed_float4*>(er + c1));
                if (tid < 128u) mix2 += w * float4(*reinterpret_cast<device const packed_float4*>(er + c2));
            }
        }
    }
    bad_mix |= nonfin_hc(mix0.x) | nonfin_hc(mix0.y) | nonfin_hc(mix0.z) | nonfin_hc(mix0.w) |
               nonfin_hc(mix1.x) | nonfin_hc(mix1.y) | nonfin_hc(mix1.z) | nonfin_hc(mix1.w);
    if (tid < 128u) bad_mix |= nonfin_hc(mix2.x) | nonfin_hc(mix2.y) | nonfin_hc(mix2.z) | nonfin_hc(mix2.w);

    const float eps = as_type<float>(args.eps_bits);
    const ulong tok_base = ulong(token) * 10240ul;
    const float4 sc4 = float4(*reinterpret_cast<device const packed_float4*>(scales + ulong(token) * 4ul));
    device const float* tok_st = streams + tok_base;
    device float* tok_out = output + tok_base;
    device float* tok_norm = next_normalized + tok_base;
    device ushort* tok_bf16 = next_norm_bf16 + tok_base;
    float4 inj_acc(0.0f);
    uint total_bad = nonfin_hc(sc4.x) | nonfin_hc(sc4.y) | nonfin_hc(sc4.z) | nonfin_hc(sc4.w);
    for (uint branch = 0u; branch < 4u; ++branch) {
        const ulong b_off = ulong(branch) * 2560ul;
        const float sc = sc4[branch];
        const float4 rv0 = float4(*reinterpret_cast<device const packed_float4*>(tok_st + b_off + c0)) + sc * mix0;
        const float4 rv1 = float4(*reinterpret_cast<device const packed_float4*>(tok_st + b_off + c1)) + sc * mix1;
        const float4 rv2 = (tid < 128u)
            ? (float4(*reinterpret_cast<device const packed_float4*>(tok_st + b_off + c2)) + sc * mix2)
            : float4(0.0f);
        uint bad = ((branch == 0u) ? bad_mix : 0u) |
                   nonfin_hc(rv0.x) | nonfin_hc(rv0.y) | nonfin_hc(rv0.z) | nonfin_hc(rv0.w) |
                   nonfin_hc(rv1.x) | nonfin_hc(rv1.y) | nonfin_hc(rv1.z) | nonfin_hc(rv1.w);
        if (tid < 128u) bad |= nonfin_hc(rv2.x) | nonfin_hc(rv2.y) | nonfin_hc(rv2.z) | nonfin_hc(rv2.w);
        const float sq = simd_sum(dot(rv0, rv0) + dot(rv1, rv1) + dot(rv2, rv2));
        const uint wbad = simd_or(bad);
        if (!lane) { sg_sq[sg] = sq; sg_bad[sg] = wbad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float s_total = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
            const uint b_total = simd_or((lane < 8u) ? sg_bad[lane] : 0u);
            if (!lane) {
                const float denom = s_total / 2560.0f + eps;
                const uint ab = (b_total || nonfin_hc(s_total) || nonfin_hc(denom)) ? 1u : 0u;
                shared_abort = ab;
                shared_inv = ab ? 0.0f : rsqrt(denom);
                if (ab) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shared_abort) return;
        *reinterpret_cast<device packed_float4*>(tok_out + b_off + c0) = packed_float4(rv0);
        *reinterpret_cast<device packed_float4*>(tok_out + b_off + c1) = packed_float4(rv1);
        if (tid < 128u) *reinterpret_cast<device packed_float4*>(tok_out + b_off + c2) = packed_float4(rv2);
        const float inv = shared_inv;
        hc_norm_inject_quad_2560(rv0, inv, b_off + c0, skip_f32_norm, next_gains, next_inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        hc_norm_inject_quad_2560(rv1, inv, b_off + c1, skip_f32_norm, next_gains, next_inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        if (tid < 128u) {
            hc_norm_inject_quad_2560(rv2, inv, b_off + c2, skip_f32_norm, next_gains, next_inject_weights, tok_norm, tok_bf16, inj_acc, total_bad);
        }
    }
    const float4 warp_inj(simd_sum(inj_acc.x), simd_sum(inj_acc.y), simd_sum(inj_acc.z), simd_sum(inj_acc.w));
    const uint warp_bad = simd_or(total_bad);
    if (!lane) { sg_inj[sg] = warp_inj; sg_bad[sg] = warp_bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float4 iv = (lane < 8u) ? sg_inj[lane] : float4(0.0f);
        const uint bv = (lane < 8u) ? sg_bad[lane] : 0u;
        const float4 out_inj(simd_sum(iv.x), simd_sum(iv.y), simd_sum(iv.z), simd_sum(iv.w));
        const uint any_bad = simd_or(bv);
        if (!lane) {
            const uint ibad = any_bad | nonfin_hc(out_inj.x) | nonfin_hc(out_inj.y) | nonfin_hc(out_inj.z) | nonfin_hc(out_inj.w);
            if (ibad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            else *reinterpret_cast<device packed_float4*>(next_inject_out + ulong(token) * 4ul) = packed_float4(out_inj);
        }
    }
}
