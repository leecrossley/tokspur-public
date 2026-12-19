#include <metal_stdlib>
using namespace metal;

// One SIMD group scans a stripe of a greedy row. Compare the FP32 bits
// as ordered unsigned integers to preserve subnormals and lowest-ID ties.
// Zero ranks below every finite value and is only used for padding.
kernel void graph_agent_argmax(device const uint* logits [[buffer(0)]],
    device uint2* winners [[buffer(1)]], constant uint2& shape [[buffer(2)]],
    device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint stripe = group.x * 4 + sg;
    if (stripe >= shape.y) return;
    uint rank = 0, id = UINT_MAX;
    uint invalid = 0;
    for (uint col = stripe * 32 + lane; col < shape.x; col += shape.y * 32) {
        const uint bits = logits[group.y * shape.x + col];
        const uint mag = bits & 0x7fffffffu;
        invalid |= uint(mag >= 0x7f800000u);
        const uint score = (bits >> 31) && mag ? ~bits : (mag | 0x80000000u);
        if (score > rank) { rank = score; id = col; }
    }
    if (invalid) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    const uint high = simd_max(rank);
    const uint first = simd_min(rank == high ? id : UINT_MAX);
    if (!lane) winners[group.y * shape.y + stripe] = uint2(high, first);
}

float sigmoid_value(float x) {
    if (x >= 0) return 1.0f / (1.0f + exp(-x));
    const float e = exp(x);
    return e / (1.0f + e);
}

float softplus_value(float x) {
    const float z = exp(-abs(x));
    const float sum = 1.0f + z;
    // Metal has no scalar log1p. Compensate rounding of 1+z; retain tiny tails
    // when the sum rounds to 1 rather than flushing a negative gate to zero.
    return max(x, 0.0f) + (sum == 1.0f ? z : log(sum) * (z / (sum - 1.0f)));
}

void checked_store(device float* output, uint index, float value, device atomic_uint* error) {
    if (!isfinite(value)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    output[index] = value;
}

// The GGUF value-head permutation is ratio-major. Normalize Q/K once per
// expanded head; all three results retain that stored head order.
kernel void graph_gdn_prepare(device const float* input [[buffer(0)]],
                              device float* query [[buffer(1)]],
                              device float* key [[buffer(2)]],
                              device float* value [[buffer(3)]],
                              constant uint4& s [[buffer(4)]],
                              constant float2& p [[buffer(5)]],
                              constant uint& mode [[buffer(6)]],
                              device atomic_uint* error [[buffer(7)]],
                              uint group [[threadgroup_position_in_grid]],
                              ushort subgroup [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = group * 4 + subgroup;
    if (head >= s.y) return;
    const uint block = s.x * s.z, base = (head % s.x) * s.z;
    float qs = 0, ks = 0;
    for (uint i = lane; i < s.z; i += 32) {
        qs += input[base + i] * input[base + i];
        ks += input[block + base + i] * input[block + base + i];
    }
    qs = simd_sum(qs); ks = simd_sum(ks);
    const float qd = mode ? max(qs, p.y) : qs + p.y;
    const float kd = mode ? max(ks, p.y) : ks + p.y;
    if (!isfinite(qs) || !isfinite(ks) || !isfinite(qd) || !isfinite(kd)) {
        if (lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const float qi = rsqrt(qd), ki = rsqrt(kd);
    for (uint i = lane; i < s.z; i += 32) {
        checked_store(query, head * s.z + i, (input[base + i] * qi) * p.x, error);
        checked_store(key, head * s.z + i, input[block + base + i] * ki, error);
    }
    for (uint i = lane; i < s.w; i += 32) checked_store(value, head * s.w + i, input[2 * block + head * s.w + i], error);
}

kernel void graph_gdn_gates(device const float* alpha [[buffer(0)]],
                            device const float* beta_logits [[buffer(1)]],
                            device const float* rates [[buffer(2)]],
                            device const float* bias [[buffer(3)]],
                            device float* decay [[buffer(4)]],
                            device float* beta [[buffer(5)]],
                            constant uint& heads [[buffer(6)]],
                            device atomic_uint* error [[buffer(7)]],
                            uint h [[thread_position_in_grid]]) {
    if (h >= heads) return;
    const float x = alpha[h] + bias[h];
    if (!isfinite(alpha[h]) || !isfinite(bias[h]) || !isfinite(x) || !isfinite(beta_logits[h]) ||
        !isfinite(rates[h]) || rates[h] > 0) { atomic_fetch_or_explicit(error, 2u, memory_order_relaxed); return; }
    const float exponent = rates[h] * softplus_value(x);
    if (!isfinite(exponent)) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    checked_store(decay, h, exp(exponent), error);
    checked_store(beta, h, sigmoid_value(beta_logits[h]), error);
}

// First-party row scheduling of the existing preparation and gate operations.
// Each SIMD group keeps the scalar-row reduction order; recurrence is separate.
kernel void graph_gdn_prepare_verify_rows(device const float* input [[buffer(0)]],
                              device float* query [[buffer(1)]],
                              device float* key [[buffer(2)]],
                              device float* value [[buffer(3)]],
                              constant uint4& s [[buffer(4)]],
                              constant float2& p [[buffer(5)]],
                              constant uint& mode [[buffer(6)]],
                              device atomic_uint* error [[buffer(7)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              ushort subgroup [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x * 4 + subgroup;
    const uint row = group.y;
    input += row * (2 * s.x * s.z + s.y * s.w);
    query += row * s.y * s.z; key += row * s.y * s.z;
    value += row * s.y * s.w;
    if (head >= s.y) return;
    const uint block = s.x * s.z, base = (head % s.x) * s.z;
    float qs = 0, ks = 0;
    for (uint i = lane; i < s.z; i += 32) {
        qs += input[base + i] * input[base + i];
        ks += input[block + base + i] * input[block + base + i];
    }
    qs = simd_sum(qs); ks = simd_sum(ks);
    const float qd = mode ? max(qs, p.y) : qs + p.y;
    const float kd = mode ? max(ks, p.y) : ks + p.y;
    if (!isfinite(qs) || !isfinite(ks) || !isfinite(qd) || !isfinite(kd)) {
        if (lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const float qi = rsqrt(qd), ki = rsqrt(kd);
    for (uint i = lane; i < s.z; i += 32) {
        checked_store(query, head * s.z + i, (input[base + i] * qi) * p.x, error);
        checked_store(key, head * s.z + i, input[block + base + i] * ki, error);
    }
    for (uint i = lane; i < s.w; i += 32) checked_store(value, head * s.w + i, input[2 * block + head * s.w + i], error);
}

inline float silu_checked(float raw, thread uint& bad) {
    if (!isfinite(raw)) { bad = 1u; return NAN; }
    return raw * sigmoid_value(raw);
}

// Exact composition of graph_activate(silu, scale=1) and graph_gdn_prepare_verify_rows.
kernel void graph_gdn_silu_prepare_verify_rows(device const float* input [[buffer(0)]],
                              device float* query [[buffer(1)]],
                              device float* key [[buffer(2)]],
                              device float* value [[buffer(3)]],
                              constant uint4& s [[buffer(4)]],
                              constant float2& p [[buffer(5)]],
                              constant uint& mode [[buffer(6)]],
                              device atomic_uint* error [[buffer(7)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              ushort subgroup [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x * 4 + subgroup;
    const uint row = group.y;
    input += row * (2 * s.x * s.z + s.y * s.w);
    query += row * s.y * s.z; key += row * s.y * s.z;
    value += row * s.y * s.w;
    if (head >= s.y) return;
    const uint block = s.x * s.z, base = (head % s.x) * s.z;
    uint bad = 0u;
    if (s.z == 128u) {
        float qv[4], kv[4];
        float qs = 0, ks = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            const uint i = uint(lane) + k * 32u;
            const float qx = silu_checked(input[base + i], bad);
            const float kx = silu_checked(input[block + base + i], bad);
            qv[k] = qx;
            kv[k] = kx;
            qs += qx * qx;
            ks += kx * kx;
        }
        qs = simd_sum(qs); ks = simd_sum(ks);
        const float qd = mode ? max(qs, p.y) : qs + p.y;
        const float kd = mode ? max(ks, p.y) : ks + p.y;
        if (bad || !isfinite(qs) || !isfinite(ks) || !isfinite(qd) || !isfinite(kd)) {
            if (bad || lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const float qi = rsqrt(qd), ki = rsqrt(kd);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            const uint i = uint(lane) + k * 32u;
            checked_store(query, head * 128u + i, (qv[k] * qi) * p.x, error);
            checked_store(key, head * 128u + i, kv[k] * ki, error);
        }
    } else {
        float qs = 0, ks = 0;
        for (uint i = lane; i < s.z; i += 32) {
            const float qx = silu_checked(input[base + i], bad);
            const float kx = silu_checked(input[block + base + i], bad);
            qs += qx * qx;
            ks += kx * kx;
        }
        qs = simd_sum(qs); ks = simd_sum(ks);
        const float qd = mode ? max(qs, p.y) : qs + p.y;
        const float kd = mode ? max(ks, p.y) : ks + p.y;
        if (bad || !isfinite(qs) || !isfinite(ks) || !isfinite(qd) || !isfinite(kd)) {
            if (bad || lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const float qi = rsqrt(qd), ki = rsqrt(kd);
        for (uint i = lane; i < s.z; i += 32) {
            const float qx = silu_checked(input[base + i], bad);
            const float kx = silu_checked(input[block + base + i], bad);
            checked_store(query, head * s.z + i, (qx * qi) * p.x, error);
            checked_store(key, head * s.z + i, kx * ki, error);
        }
    }
    for (uint i = lane; i < s.w; i += 32) {
        const float vx = silu_checked(input[2 * block + head * s.w + i], bad);
        checked_store(value, head * s.w + i, vx, error);
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

struct GdnConvSiluPrepareArgs {
    uint key_heads;
    uint value_heads;
    uint steps;
    uint l2_mode;
    float query_scale;
    float l2_epsilon;
};

// Single-pass 0-ULP fusion of graph_gdn_convolution_tile + graph_gdn_silu_prepare_verify_rows
// for ratio-2 128-dim GDN verify (eliminates s.convolved DRAM traffic and duplicate Q/K L2 norms).
kernel void graph_gdn_conv_silu_prepare_qwen4(
    device const float* history [[buffer(0)]],
    device const float* projected [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* next_history [[buffer(3)]],
    device float* query [[buffer(4)]],
    device float* key [[buffer(5)]],
    device float* value [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    constant GdnConvSiluPrepareArgs& a [[buffer(8)]],
    uint h_qk [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (!a.key_heads || a.value_heads != 2u * a.key_heads || !a.steps || a.steps > 16u) {
        if (!h_qk && !sg && !lane) atomic_fetch_or_explicit(error, 2u, memory_order_relaxed);
        return;
    }
    if (h_qk >= a.key_heads) return;
    const uint block = a.key_heads * 128u;
    const uint raw = 4u * block;
    const uint ch_base = (sg == 0u) ? (h_qk * 128u)
                       : (sg == 1u) ? (block + h_qk * 128u)
                       : (sg == 2u) ? (2u * block + h_qk * 128u)
                                    : (2u * block + (h_qk + a.key_heads) * 128u);

    float h0[4], h1[4], h2[4];
    float4 w[4];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint ch = ch_base + uint(lane) + k * 32u;
        h0[k] = history[ch];
        h1[k] = history[raw + ch];
        h2[k] = history[2u * raw + ch];
        w[k] = float4(*reinterpret_cast<device const packed_float4*>(weights + 4ul * ch));
        if (!isfinite(h0[k]) || !isfinite(h1[k]) || !isfinite(h2[k]) || !all(isfinite(w[k]))) {
            atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
    }

    for (uint step = 0u; step < a.steps; ++step) {
        float y[4];
        uint bad = 0u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint ch = ch_base + uint(lane) + k * 32u;
            const float x = projected[ulong(step) * raw + ch];
            if (!isfinite(x)) {
                atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                return;
            }
            float conv = x * w[k].w;
            conv += h0[k] * w[k].x;
            conv += h1[k] * w[k].y;
            conv += h2[k] * w[k].z;
            if (!isfinite(conv)) {
                atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                return;
            }
            h0[k] = h1[k];
            h1[k] = h2[k];
            h2[k] = x;
            y[k] = silu_checked(conv, bad);
        }

        if (sg == 0u) {
            float qs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) qs += y[k] * y[k];
            qs = simd_sum(qs);
            const float qd = a.l2_mode ? max(qs, a.l2_epsilon) : qs + a.l2_epsilon;
            if (bad || !isfinite(qs) || !isfinite(qd)) {
                if (bad || lane == 0u) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            } else {
                const float qi = rsqrt(qd);
                device float* q_row = query + ulong(step) * a.value_heads * 128ul;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    const uint i = uint(lane) + k * 32u;
                    const float qv = (y[k] * qi) * a.query_scale;
                    checked_store(q_row, h_qk * 128u + i, qv, error);
                    checked_store(q_row, (h_qk + a.key_heads) * 128u + i, qv, error);
                }
            }
        } else if (sg == 1u) {
            float ks = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) ks += y[k] * y[k];
            ks = simd_sum(ks);
            const float kd = a.l2_mode ? max(ks, a.l2_epsilon) : ks + a.l2_epsilon;
            if (bad || !isfinite(ks) || !isfinite(kd)) {
                if (bad || lane == 0u) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            } else {
                const float ki = rsqrt(kd);
                device float* k_row = key + ulong(step) * a.value_heads * 128ul;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    const uint i = uint(lane) + k * 32u;
                    const float kv = y[k] * ki;
                    checked_store(k_row, h_qk * 128u + i, kv, error);
                    checked_store(k_row, (h_qk + a.key_heads) * 128u + i, kv, error);
                }
            }
        } else {
            const uint vh = (sg == 2u) ? h_qk : (h_qk + a.key_heads);
            device float* v_row = value + ulong(step) * a.value_heads * 128ul;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint i = uint(lane) + k * 32u;
                checked_store(v_row, vh * 128u + i, y[k], error);
            }
            if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        }
    }

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint ch = ch_base + uint(lane) + k * 32u;
        next_history[ch] = h0[k];
        next_history[raw + ch] = h1[k];
        next_history[2u * raw + ch] = h2[k];
    }
}

kernel void graph_gdn_gates_verify_rows(device const float* alpha [[buffer(0)]],
                            device const float* beta_logits [[buffer(1)]],
                            device const float* rates [[buffer(2)]],
                            device const float* bias [[buffer(3)]],
                            device float* decay [[buffer(4)]],
                            device float* beta [[buffer(5)]],
                            constant uint2& shape [[buffer(6)]],
                            device atomic_uint* error [[buffer(7)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= shape.x * shape.y) return;
    const uint h = i % shape.x;
    const float x = alpha[i] + bias[h];
    if (!isfinite(alpha[i]) || !isfinite(bias[h]) || !isfinite(x) || !isfinite(beta_logits[i]) ||
        !isfinite(rates[h]) || rates[h] > 0) { atomic_fetch_or_explicit(error, 2u, memory_order_relaxed); return; }
    const float exponent = rates[h] * softplus_value(x);
    if (!isfinite(exponent)) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    checked_store(decay, i, exp(exponent), error);
    checked_store(beta, i, sigmoid_value(beta_logits[i]), error);
}

// Four independent RMS groups per threadgroup. Weights may be shared across
// groups or supplied per channel; checkpoint +1 transforms are NOT implicit.
kernel void graph_rms(device const float* input [[buffer(0)]],
                      device const float* gains [[buffer(1)]],
                      device float* output [[buffer(2)]],
                      constant uint4& shape [[buffer(3)]],
                      constant float& epsilon [[buffer(4)]],
                      device atomic_uint* error [[buffer(7)]],
                      uint group [[threadgroup_position_in_grid]],
                      ushort subgroup [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint block = group * 4 + subgroup;
    if (block >= shape.x / shape.y) return;
    const uint base = block * shape.y;
    float squared = 0;
    for (uint i = lane; i < shape.y; i += 32) squared += input[base + i] * input[base + i];
    const float total = simd_sum(squared);
    const float denominator = total / float(shape.y) + epsilon;
    if (!isfinite(total) || !isfinite(denominator)) {
        if (lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const float inverse = rsqrt(denominator);
    for (uint i = lane; i < shape.y; i += 32) {
        checked_store(output, base + i, input[base + i] * inverse * gains[(shape.z ? 0 : base) + i], error);
    }
}

// High-occupancy 128-thread (4-SG, 24 B SRAM) vectorised RMS norm for group_width == 2048.
kernel void graph_rms_2048_fast(
    device const float* input [[buffer(0)]],
    device const float* gains [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint4& shape [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (shape.y != 2048u || group >= (shape.x >> 11u)) return;
    threadgroup float sg_sq[4];
    threadgroup uint sg_bad[4];
    threadgroup float shared_inv;
    threadgroup uint shared_abort;

    const ulong base = ulong(group) * 2048ul;
    const uint c0 = uint(tid) << 2u;
    const float4 v0 = float4(*reinterpret_cast<device const packed_float4*>(input + base + c0));
    const float4 v1 = float4(*reinterpret_cast<device const packed_float4*>(input + base + 512ul + c0));
    const float4 v2 = float4(*reinterpret_cast<device const packed_float4*>(input + base + 1024ul + c0));
    const float4 v3 = float4(*reinterpret_cast<device const packed_float4*>(input + base + 1536ul + c0));
    const uint bad = (!all(isfinite(v0)) || !all(isfinite(v1)) || !all(isfinite(v2)) || !all(isfinite(v3))) ? 1u : 0u;
    const float lsq = (dot(v0, v0) + dot(v1, v1)) + (dot(v2, v2) + dot(v3, v3));
    const float wsq = simd_sum(lsq);
    const uint sbad = simd_or(bad);
    if (!lane) {
        sg_sq[sg] = wsq;
        sg_bad[sg] = sbad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!tid) {
        const uint all_bad = sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3];
        const float sum = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3]);
        const float denom = sum * (1.0f / 2048.0f) + epsilon;
        const uint abort_flag = (all_bad || !isfinite(sum) || !isfinite(denom) || denom <= 0.0f) ? 1u : 0u;
        shared_abort = abort_flag;
        shared_inv = abort_flag ? 0.0f : rsqrt(denom);
        if (abort_flag) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_abort) return;

    const float inv = shared_inv;
    const ulong gbase = shape.z ? 0ul : base;
    const float4 g0 = float4(*reinterpret_cast<device const packed_float4*>(gains + gbase + c0));
    const float4 g1 = float4(*reinterpret_cast<device const packed_float4*>(gains + gbase + 512ul + c0));
    const float4 g2 = float4(*reinterpret_cast<device const packed_float4*>(gains + gbase + 1024ul + c0));
    const float4 g3 = float4(*reinterpret_cast<device const packed_float4*>(gains + gbase + 1536ul + c0));
    const float4 o0 = (v0 * inv) * g0;
    const float4 o1 = (v1 * inv) * g1;
    const float4 o2 = (v2 * inv) * g2;
    const float4 o3 = (v3 * inv) * g3;
    if (!all(isfinite(o0)) || !all(isfinite(o1)) || !all(isfinite(o2)) || !all(isfinite(o3))) {
        atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    }
    *reinterpret_cast<device packed_float4*>(output + base + c0) = packed_float4(o0);
    *reinterpret_cast<device packed_float4*>(output + base + 512ul + c0) = packed_float4(o1);
    *reinterpret_cast<device packed_float4*>(output + base + 1024ul + c0) = packed_float4(o2);
    *reinterpret_cast<device packed_float4*>(output + base + 1536ul + c0) = packed_float4(o3);
}

// Exact composition of graph_rms and graph_multiply(sigmoid_gate=true).
kernel void graph_rms_sigmoid_gate(device const float* input [[buffer(0)]],
                                   device const float* gains [[buffer(1)]],
                                   device const float* gate [[buffer(2)]],
                                   device float* output [[buffer(3)]],
                                   constant uint4& shape [[buffer(4)]],
                                   constant float& epsilon [[buffer(5)]],
                                   device atomic_uint* error [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   ushort subgroup [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint block = group * 4 + subgroup;
    if (block >= shape.x / shape.y) return;
    const uint base = block * shape.y;
    float squared = 0;
    for (uint i = lane; i < shape.y; i += 32) squared += input[base + i] * input[base + i];
    const float total = simd_sum(squared);
    const float denominator = total / float(shape.y) + epsilon;
    if (!isfinite(total) || !isfinite(denominator)) {
        if (lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const float inverse = rsqrt(denominator);
    for (uint i = lane; i < shape.y; i += 32) {
        const float norm_val = input[base + i] * inverse * gains[(shape.z ? 0 : base) + i];
        const float g = gate[base + i];
        if (!isfinite(norm_val) || !isfinite(g)) {
            atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        checked_store(output, base + i, norm_val * sigmoid_value(g), error);
    }
}

kernel void graph_copy_words(device const uint* source [[buffer(0)]],
                             device uint* destination [[buffer(1)]],
                             constant uint& count [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < count) destination[i] = source[i];
}

kernel void graph_activate(device const float* input [[buffer(0)]],
                           device float* output [[buffer(1)]],
                           constant uint2& shape [[buffer(2)]],
                           constant float& scale [[buffer(3)]],
                           device atomic_uint* error [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= shape.x) return;
    const float x = input[i] * scale;
    // A bounded activation must not hide a bad upstream value by mapping an
    // infinity to 0 or 1. Refuse the batch, even if its eventual output is finite.
    if (!isfinite(x)) { checked_store(output, i, x, error); return; }
    float value = x;
    if (shape.y == 1) value = x * sigmoid_value(x);
    else if (shape.y == 2) value = sigmoid_value(x);
    else if (shape.y == 3) value = softplus_value(x);
    checked_store(output, i, value, error);
}

kernel void graph_multiply(device const float* input [[buffer(0)]],
                           device const float* gate [[buffer(1)]],
                           device float* output [[buffer(2)]],
                           constant uint2& shape [[buffer(3)]],
                           device atomic_uint* error [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= shape.x) return;
    if (!isfinite(input[i]) || !isfinite(gate[i])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    checked_store(output, i, input[i] * (shape.y ? sigmoid_value(gate[i]) : gate[i]), error);
}

// Fused SwiGLU: exact composition of graph_activate(silu) and graph_multiply(sigmoid_gate=false).
kernel void graph_swiglu(device const float* gate [[buffer(0)]],
                         device const float* up [[buffer(1)]],
                         device float* output [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         constant float& scale [[buffer(4)]],
                         device atomic_uint* error [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    const float x = gate[i] * scale;
    const float u = up[i];
    if (!isfinite(x)) { checked_store(output, i, x, error); return; }
    const float activated = x * sigmoid_value(x);
    if (!isfinite(activated) || !isfinite(u)) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    checked_store(output, i, activated * u, error);
}

kernel void graph_residual_read(device const float* normalized [[buffer(0)]],
                                device const float* scores [[buffer(1)]],
                                device const float* inject [[buffer(2)]],
                                device float* output [[buffer(3)]],
                                device float* scales [[buffer(4)]],
                                constant uint2& shape [[buffer(5)]],
                                device atomic_uint* error [[buffer(7)]],
                                uint channel [[thread_position_in_grid]]) {
    if (channel < shape.y) {
        float total = 0;
        for (uint branch = 0; branch < shape.x; ++branch) {
            const uint index = branch * shape.y + channel;
            if (!isfinite(normalized[index]) || !isfinite(scores[index])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
            total = fma(normalized[index], sigmoid_value(scores[index]), total);
        }
        checked_store(output, channel, total / float(shape.x), error);
    }
    if (channel < shape.x) {
        if (!isfinite(inject[channel])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
        checked_store(scales, channel, 2.0f * sigmoid_value(inject[channel] / float(shape.x)), error);
    }
}

kernel void graph_residual_write(device const float* streams [[buffer(0)]],
                                 device const float* input [[buffer(1)]],
                                 device const float* scales [[buffer(2)]],
                                 device float* output [[buffer(3)]],
                                 constant uint2& shape [[buffer(4)]],
                                 device atomic_uint* error [[buffer(7)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i < shape.x * shape.y) checked_store(output, i, streams[i] + scales[i / shape.y] * input[i % shape.y], error);
}

kernel void graph_rms_periodic(device const float* input [[buffer(0)]],
                               device const float* gains [[buffer(1)]],
                               device float* output [[buffer(2)]],
                               constant uint4& shape [[buffer(3)]],
                               constant float& epsilon [[buffer(4)]],
                               device atomic_uint* error [[buffer(7)]],
                               uint group [[threadgroup_position_in_grid]],
                               ushort subgroup [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint block = group * 4 + subgroup;
    if (block >= shape.x / shape.y || !shape.z) return;
    const uint base = block * shape.y;
    const uint gain_base = base % shape.z;
    float squared = 0;
    for (uint i = lane; i < shape.y; i += 32) squared += input[base + i] * input[base + i];
    const float total = simd_sum(squared);
    const float denominator = total / float(shape.y) + epsilon;
    if (!isfinite(total) || !isfinite(denominator)) {
        if (lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const float inverse = rsqrt(denominator);
    for (uint i = lane; i < shape.y; i += 32) {
        checked_store(output, base + i, input[base + i] * inverse * gains[gain_base + i], error);
    }
}

kernel void graph_residual_read_rows(device const float* normalized [[buffer(0)]],
                                     device const float* scores [[buffer(1)]],
                                     device const float* inject [[buffer(2)]],
                                     device float* output [[buffer(3)]],
                                     device float* scales [[buffer(4)]],
                                     constant uint4& shape [[buffer(5)]],
                                     device atomic_uint* error [[buffer(7)]],
                                     uint index [[thread_position_in_grid]]) {
    const uint stride = max(shape.x, shape.y);
    if (!stride) return;
    const uint token = index / stride;
    const uint channel = index % stride;
    if (token >= shape.z) return;
    const uint width = shape.x * shape.y;
    const uint norm_base = token * width;
    if (channel < shape.y) {
        float total = 0;
        for (uint branch = 0; branch < shape.x; ++branch) {
            const uint at = norm_base + branch * shape.y + channel;
            if (!isfinite(normalized[at]) || !isfinite(scores[at])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
            total = fma(normalized[at], sigmoid_value(scores[at]), total);
        }
        checked_store(output, token * shape.y + channel, total / float(shape.x), error);
    }
    if (channel < shape.x) {
        const uint inj_at = token * shape.x + channel;
        if (!isfinite(inject[inj_at])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
        checked_store(scales, inj_at, 2.0f * sigmoid_value(inject[inj_at] / float(shape.x)), error);
    }
}

kernel void graph_residual_write_rows(device const float* streams [[buffer(0)]],
                                      device const float* input [[buffer(1)]],
                                      device const float* scales [[buffer(2)]],
                                      device float* output [[buffer(3)]],
                                      constant uint4& shape [[buffer(4)]],
                                      device atomic_uint* error [[buffer(7)]],
                                      uint idx [[thread_position_in_grid]]) {
    const uint width = shape.x * shape.y;
    if (!width) return;
    const uint token = idx / width;
    const uint i = idx % width;
    if (token >= shape.z) return;
    const uint at = token * width + i;
    checked_store(output, at, streams[at] + scales[token * shape.x + i / shape.y] * input[token * shape.y + i % shape.y], error);
}

// One thread owns a channel across all time taps, including the history shift.
// Both histories are separate, so live state isn't mutated before publication.
kernel void graph_convolution(device const float* history [[buffer(0)]],
                              device const float* input [[buffer(1)]],
                              device const float* weights [[buffer(2)]],
                              device float* next_history [[buffer(3)]],
                              device float* output [[buffer(4)]],
                              constant uint4& shape [[buffer(5)]],
                              device atomic_uint* error [[buffer(7)]],
                              uint channel [[thread_position_in_grid]]) {
    if (channel >= shape.x) return;
    if (!isfinite(input[channel])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    float result = input[channel] * weights[channel * shape.y + shape.y - 1];
    for (uint t = 0; t + 1 < shape.y; ++t) {
        result += history[t * shape.z * shape.x + channel] * weights[channel * shape.y + t];
    }
    const uint depth = (shape.y - 1) * shape.z;
    for (uint t = 0; t < depth; ++t) {
        if (!isfinite(history[t * shape.x + channel])) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        next_history[t * shape.x + channel] = t + 1 < depth ? history[(t + 1) * shape.x + channel] : input[channel];
    }
    checked_store(output, channel, result, error);
}

kernel void graph_ple_gate(device const float* query [[buffer(0)]], device const float* key [[buffer(1)]],
                           device const float* value [[buffer(2)]], device float* gated [[buffer(3)]], device float* gates [[buffer(4)]],
                           constant uint4& shape [[buffer(5)]], device atomic_uint* error [[buffer(7)]],
                           uint group [[threadgroup_position_in_grid]], ushort subgroup [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint branch = group * 4 + subgroup;
    if (shape.z > 1) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    if (branch >= shape.x) return;
    float dot = 0;
    for (uint c = lane; c < shape.y; c += 32) dot += query[branch * shape.y + c] * key[branch * shape.y + c];
    float score = simd_sum(dot) * rsqrt(float(shape.y));
    if (!isfinite(score)) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    if (shape.z && score != 0.0f)
        score = copysign(sqrt(max(abs(score), 1e-6f)), score);
    const float gate = sigmoid_value(score);
    if (lane == 0) gates[branch] = gate;
    for (uint c = lane; c < shape.y; c += 32) checked_store(gated, branch * shape.y + c, gate * value[c], error);
}
kernel void graph_ple_write(device const float* streams [[buffer(0)]], device const float* gated [[buffer(1)]],
                            device const float* convolved [[buffer(2)]], device float* output [[buffer(3)]], constant uint& count [[buffer(4)]],
                            device atomic_uint* error [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    const float x = convolved[i];
    if (!isfinite(x) || !isfinite(streams[i]) || !isfinite(gated[i])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    checked_store(output, i, streams[i] + (gated[i] + x * sigmoid_value(x)), error);
}
kernel void graph_gated_mix(device const float* normalized [[buffer(0)]], device const float* scores [[buffer(1)]],
                            device float* output [[buffer(2)]], constant uint2& shape [[buffer(3)]], device atomic_uint* error [[buffer(7)]], uint c [[thread_position_in_grid]]) {
    if (c >= shape.y) return;
    float result = 0;
    for (uint b = 0; b < shape.x; ++b) {
        const uint at = b * shape.y + c;
        if (!isfinite(normalized[at]) || !isfinite(scores[at])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
        result = fma(normalized[at], sigmoid_value(scores[at]), result);
    }
    checked_store(output, c, result / float(shape.x), error);
}

// State is [head,key,value]. Adjacent threads cover values, coalescing each
// state row. Read and next state are distinct, permitting explicit publication.
kernel void graph_delta(device const float* state [[buffer(0)]],
                        device const float* query [[buffer(1)]],
                        device const float* key [[buffer(2)]],
                        device const float* value [[buffer(3)]],
                        device const float* decay [[buffer(4)]],
                        device const float* beta [[buffer(5)]],
                        device float* next_state [[buffer(6)]],
                        device atomic_uint* error [[buffer(7)]],
                        device float* output [[buffer(8)]],
                        constant uint4& shape [[buffer(9)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= shape.x * shape.z) return;
    const uint head = i / shape.z;
    const uint column = i % shape.z;
    const float a = decay[head], b = beta[head];
    if (!isfinite(a) || !isfinite(b) || a < 0 || a > 1 || b < 0 || b > 1) {
        atomic_fetch_or_explicit(error, 2u, memory_order_relaxed);
        return;
    }
    const uint base = head * shape.y * shape.z + column;
    float predicted = 0;
    for (uint k = 0; k < shape.y; ++k) predicted += (a * state[base + k * shape.z]) * key[head * shape.y + k];
    const float delta = value[i] - predicted;
    float result = 0;
    for (uint k = 0; k < shape.y; ++k) {
        const uint index = base + k * shape.z;
        const float updated = a * state[index] + b * key[head * shape.y + k] * delta;
        next_state[index] = updated;
        result += updated * query[head * shape.y + k];
    }
    checked_store(output, i, result, error);
}

// One 128-thread group owns a router. Four SIMD reductions select each maximum;
// exact ties use the smaller original expert ID. The original logits remain
// unchanged for full-softmax denominators and for checking independent results.
float route_activation(float logit, float maximum, uint mode, uint normalize) {
    if (!mode) return exp(logit - maximum);
    if (normalize) return exp(-softplus_value(-logit) + softplus_value(-maximum));
    return sigmoid_value(logit);
}

kernel void graph_route(device const float* logits [[buffer(0)]],
                        device uint* indices [[buffer(1)]],
                        device float* weights [[buffer(2)]],
                        constant uint4& shape [[buffer(3)]],
                        device atomic_uint* error [[buffer(7)]],
                        ushort tid [[thread_index_in_threadgroup]],
                        ushort subgroup [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float candidates[4096];
    threadgroup float chosen_logits[64];
    threadgroup float maxima[4];
    threadgroup uint maximum_ids[4];
    threadgroup float denominator;
    for (uint i = tid; i < shape.x; i += 128) {
        const float value = logits[i];
        if (!isfinite(value)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        candidates[i] = isfinite(value) ? value : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint selected = 0; selected < shape.y; ++selected) {
        float best = -INFINITY;
        uint expert = 0xffffffffu;
        for (uint i = tid; i < shape.x; i += 128) {
            if (candidates[i] > best || (candidates[i] == best && i < expert)) { best = candidates[i]; expert = i; }
        }
        const float simd_best = simd_max(best);
        const uint simd_id = simd_min(best == simd_best ? expert : 0xffffffffu);
        if (lane == 0) { maxima[subgroup] = simd_best; maximum_ids[subgroup] = simd_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float score = -INFINITY;
            uint chosen = 0xffffffffu;
            for (uint s = 0; s < 4; ++s) {
                if (maxima[s] > score || (maxima[s] == score && maximum_ids[s] < chosen)) {
                    score = maxima[s]; chosen = maximum_ids[s];
                }
            }
            if (chosen >= shape.x) { atomic_fetch_or_explicit(error, 4u, memory_order_relaxed); chosen = 0; }
            indices[selected] = chosen;
            chosen_logits[selected] = logits[chosen];
            candidates[chosen] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sum = shape.z ? 1.0f : 0.0f;
        if (shape.w) {
            sum = 0;
            for (uint i = 0; i < shape.y; ++i) sum += route_activation(chosen_logits[i], chosen_logits[0], shape.z, shape.w);
        } else if (!shape.z) {
            for (uint i = 0; i < shape.x; ++i) sum += exp(logits[i] - chosen_logits[0]);
        }
        if (!isfinite(sum) || sum <= 0) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); sum = 1; }
        denominator = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < shape.y) {
        const float value = route_activation(chosen_logits[tid], chosen_logits[0], shape.z, shape.w);
        checked_store(weights, tid, value / denominator, error);
    }
}

kernel void graph_mixture(device const float* experts [[buffer(0)]],
                          device const float* weights [[buffer(1)]],
                          device const float* shared [[buffer(2)]],
                          device const float* shared_logit [[buffer(3)]],
                          device float* output [[buffer(4)]],
                          constant uint2& shape [[buffer(5)]],
                          device atomic_uint* error [[buffer(7)]],
                          uint channel [[thread_position_in_grid]]) {
    if (channel >= shape.x) return;
    if (!isfinite(shared_logit[0])) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    float value = shared[channel] * sigmoid_value(shared_logit[0]);
    for (uint route = 0; route < shape.y; ++route) {
        if (!isfinite(weights[route]) || weights[route] < 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        value += weights[route] * experts[route * shape.x + channel];
    }
    checked_store(output, channel, value, error);
}

#if defined(TOKSPUR_PRIVATE_PREFILL_BATCH_TOP10) && TOKSPUR_PRIVATE_PREFILL_BATCH_TOP10
// 2D token-row extension of scalar graph_route (up to 2,048 rows, up to 512 experts).
// One 32-lane SIMD group owns each token row in registers with zero barriers,
// preserving exact tie-break order (value > best || (value == best && i < expert)),
// softmax/sigmoid mode handling, sequential normalization order, and sticky error flags.
kernel void graph_route_batch(device const float* logits [[buffer(0)]],
                              device uint* indices [[buffer(1)]],
                              device float* weights [[buffer(2)]],
                              constant uint4& shape [[buffer(3)]],
                              constant uint& tokens [[buffer(4)]],
                              device atomic_uint* error [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y;
    if (row >= tokens) return;
    device const float* row_logits = logits + ulong(row) * ulong(shape.x);
    device uint* row_indices = indices + ulong(row) * ulong(shape.y);
    device float* row_weights = weights + ulong(row) * ulong(shape.y);
    float r_cand[16];
    uint bad_in = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 16; ++k) {
        const uint i = uint(lane) + k * 32u;
        if (i < shape.x) {
            const float value = row_logits[i];
            if (!isfinite(value)) bad_in = 1u;
            r_cand[k] = isfinite(value) ? value : -INFINITY;
        } else {
            r_cand[k] = -INFINITY;
        }
    }
    if (bad_in) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    float chosen_logit_0 = 0.0f;
    float chosen_lo = 0.0f;
    float chosen_hi = 0.0f;
    for (uint selected = 0; selected < shape.y; ++selected) {
        float best = -INFINITY;
        uint expert = 0xffffffffu;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 16; ++k) {
            const uint i = uint(lane) + k * 32u;
            if (i < shape.x && (r_cand[k] > best || (r_cand[k] == best && i < expert))) {
                best = r_cand[k];
                expert = i;
            }
        }
        const float score = simd_max(best);
        uint chosen = simd_min(best == score ? expert : 0xffffffffu);
        if (chosen >= shape.x) {
            if (lane == 0) atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
            chosen = 0;
        }
        if (lane == 0) row_indices[selected] = chosen;
        const float chosen_val = isfinite(score) ? score : row_logits[chosen];
        if (selected == 0u) chosen_logit_0 = chosen_val;
        if (selected == uint(lane)) chosen_lo = chosen_val;
        if (selected == uint(lane) + 32u) chosen_hi = chosen_val;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 16; ++k) {
            if (chosen == uint(lane) + k * 32u) r_cand[k] = -INFINITY;
        }
    }
    const float act_lo = (uint(lane) < shape.y)
        ? route_activation(chosen_lo, chosen_logit_0, shape.z, shape.w)
        : 0.0f;
    const float act_hi = (uint(lane) + 32u < shape.y)
        ? route_activation(chosen_hi, chosen_logit_0, shape.z, shape.w)
        : 0.0f;
    float sum = shape.z ? 1.0f : 0.0f;
    if (shape.w) {
        sum = 0.0f;
        const uint n_lo = min(shape.y, 32u);
        for (uint i = 0; i < n_lo; ++i) sum += simd_broadcast(act_lo, ushort(i));
        for (uint i = 32u; i < shape.y; ++i) sum += simd_broadcast(act_hi, ushort(i - 32u));
    } else if (!shape.z) {
        for (uint base_i = 0; base_i < shape.x; base_i += 32u) {
            const uint idx = base_i + uint(lane);
            const float term = (idx < shape.x) ? exp(row_logits[idx] - chosen_logit_0) : 0.0f;
            const uint chunk_n = min(shape.x - base_i, 32u);
            for (uint l = 0; l < chunk_n; ++l) sum += simd_broadcast(term, ushort(l));
        }
    }
    if (!isfinite(sum) || sum <= 0.0f) {
        if (lane == 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        sum = 1.0f;
    }
    if (uint(lane) < shape.y) {
        checked_store(row_weights, uint(lane), act_lo / sum, error);
    }
    if (uint(lane) + 32u < shape.y) {
        checked_store(row_weights, uint(lane) + 32u, act_hi / sum, error);
    }
}
#endif

#if defined(TOKSPUR_PRIVATE_PREFILL_BATCH_MIXTURE) && TOKSPUR_PRIVATE_PREFILL_BATCH_MIXTURE
struct PrefillMixtureBatchArgs {
    uint channels;
    uint selected;
    uint tokens;
    uint reserved;
    ulong input_stride_bytes;
    ulong output_stride_bytes;
};

// 2D token-row extension of scalar graph_mixture (up to 2,048 rows).
// Preserves exact accumulation order (shared[channel]*sigmoid(shared_logit) + sum_route weights[route]*experts[route*channels + channel]),
// strided output row addressing without touching row padding, and sticky error flags.
kernel void graph_mixture_batch(device const float* experts [[buffer(0)]],
                                device const float* weights [[buffer(1)]],
                                device const float* shared [[buffer(2)]],
                                device const float* shared_logit [[buffer(3)]],
                                device float* output [[buffer(4)]],
                                constant PrefillMixtureBatchArgs& args [[buffer(5)]],
                                device atomic_uint* error [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    const uint col4 = (group.x * 128u + uint(tid)) * 4u;
    const uint row = group.y;
    if (row >= args.tokens || col4 >= args.channels) return;
    const float slogit = shared_logit[row];
    if (!isfinite(slogit)) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    device const float* row_experts = experts + ulong(row) * ulong(args.selected) * ulong(args.channels);
    device const float* row_weights = weights + ulong(row) * ulong(args.selected);
    device const float* row_shared = shared + ulong(row) * ulong(args.channels);
    device float* row_output = reinterpret_cast<device float*>(reinterpret_cast<device char*>(output) + ulong(row) * args.output_stride_bytes);
    const float sgate = sigmoid_value(slogit);
    float4 value = float4(*reinterpret_cast<device const packed_float4*>(row_shared + col4)) * sgate;
    uint bad_w = 0u;
    if (args.reserved != 0u) {
        device const ushort* exp_bf16 = reinterpret_cast<device const ushort*>(experts) +
            ulong(row) * ulong(args.selected) * ulong(args.channels) + col4;
        if (args.selected == 10u) {
            #pragma unroll
            for (uint route = 0u; route < 10u; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const ushort4 u = *reinterpret_cast<device const ushort4*>(exp_bf16 + ulong(route) * args.channels);
                const float4 ev(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                                as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
                value += w * ev;
            }
        } else {
            for (uint route = 0u; route < args.selected; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const ushort4 u = *reinterpret_cast<device const ushort4*>(exp_bf16 + ulong(route) * args.channels);
                const float4 ev(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                                as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
                value += w * ev;
            }
        }
    } else {
        device const float* exp_ch = row_experts + col4;
        if (args.selected == 10u) {
            #pragma unroll
            for (uint route = 0u; route < 10u; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const float4 ev = float4(*reinterpret_cast<device const packed_float4*>(exp_ch + ulong(route) * args.channels));
                value += w * ev;
            }
        } else {
            for (uint route = 0u; route < args.selected; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const float4 ev = float4(*reinterpret_cast<device const packed_float4*>(exp_ch + ulong(route) * args.channels));
                value += w * ev;
            }
        }
    }
    if (bad_w) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    if (all(isfinite(value))) {
        *reinterpret_cast<device packed_float4*>(row_output + col4) = packed_float4(value);
    } else {
        for (uint k = 0u; k < 4u; ++k) checked_store(row_output, col4 + k, value[k], error);
    }
}

// Fused MoE shared+routed mixture + 4-branch hyper-connection residual write for prefill batches.
// Eliminates intermediate ffn_output global memory round-trip and separate graph_hc_rows_write dispatch.
kernel void graph_mixture_hc_rows_write_batch(device const float* experts [[buffer(0)]],
                                              device const float* weights [[buffer(1)]],
                                              device const float* shared [[buffer(2)]],
                                              device const float* shared_logit [[buffer(3)]],
                                              device const float* streams [[buffer(4)]],
                                              device const float* scales [[buffer(5)]],
                                              device float* output [[buffer(6)]],
                                              device atomic_uint* error [[buffer(7)]],
                                              constant PrefillMixtureBatchArgs& args [[buffer(8)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]]) {
    const uint col4 = (group.x * 128u + uint(tid)) * 4u;
    const uint row = group.y;
    if (row >= args.tokens || col4 >= args.channels) return;
    const float slogit = shared_logit[row];
    if (!isfinite(slogit)) { atomic_fetch_or_explicit(error, 1u, memory_order_relaxed); return; }
    device const float* row_experts = experts + ulong(row) * ulong(args.selected) * ulong(args.channels);
    device const float* row_weights = weights + ulong(row) * ulong(args.selected);
    device const float* row_shared = shared + ulong(row) * ulong(args.channels);
    const float sgate = sigmoid_value(slogit);
    float4 value = float4(*reinterpret_cast<device const packed_float4*>(row_shared + col4)) * sgate;
    uint bad_w = 0u;
    if (args.reserved != 0u) {
        device const ushort* exp_bf16 = reinterpret_cast<device const ushort*>(experts) +
            ulong(row) * ulong(args.selected) * ulong(args.channels) + col4;
        if (args.selected == 10u) {
            #pragma unroll
            for (uint route = 0u; route < 10u; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const ushort4 u = *reinterpret_cast<device const ushort4*>(exp_bf16 + ulong(route) * args.channels);
                const float4 ev(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                                as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
                value += w * ev;
            }
        } else {
            for (uint route = 0u; route < args.selected; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const ushort4 u = *reinterpret_cast<device const ushort4*>(exp_bf16 + ulong(route) * args.channels);
                const float4 ev(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                                as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
                value += w * ev;
            }
        }
    } else {
        device const float* exp_ch = row_experts + col4;
        if (args.selected == 10u) {
            #pragma unroll
            for (uint route = 0u; route < 10u; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const float4 ev = float4(*reinterpret_cast<device const packed_float4*>(exp_ch + ulong(route) * args.channels));
                value += w * ev;
            }
        } else {
            for (uint route = 0u; route < args.selected; ++route) {
                const float w = row_weights[route];
                if (!isfinite(w) || w < 0.0f) bad_w = 1u;
                const float4 ev = float4(*reinterpret_cast<device const packed_float4*>(exp_ch + ulong(route) * args.channels));
                value += w * ev;
            }
        }
    }
    if (!all(isfinite(value))) {
        atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const float4 sc4 = float4(*reinterpret_cast<device const packed_float4*>(scales + ulong(row) * 4ul));
    const ulong row_base = ulong(row) * 4ul * ulong(args.channels);
    #pragma unroll
    for (uint branch = 0u; branch < 4u; ++branch) {
        const ulong off = row_base + ulong(branch) * ulong(args.channels) + col4;
        const float4 st = float4(*reinterpret_cast<device const packed_float4*>(streams + off));
        const float4 out4 = st + sc4[branch] * value;
        if (!all(isfinite(out4))) bad_w = 1u;
        *reinterpret_cast<device packed_float4*>(output + off) = packed_float4(out4);
    }
    if (bad_w) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}
#endif
