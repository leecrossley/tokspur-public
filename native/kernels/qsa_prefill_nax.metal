// Bounded Tokspur causal QSA NAX TensorOps operators. Selection and BF16 boundaries retain attention.metal semantics.
// The FP32 staged TensorOps projection follows Tokspur grouped_staged32, adapted from llama.cpp 6050b467 (MIT, ggml authors 2023-2026). See ../third_party/llama-cpp/LICENSE.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct QsaPrefillParams { uint v[16]; };
static inline float qpf_nax_bf16(ushort x) { return as_type<float>(uint(x)<<16); }
static inline void qpf_nax_write(device float* out,ulong at,float value,device atomic_uint* error) {
    if(!isfinite(value)) atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
    out[at]=value;
}
static inline void qpf_nax_write_bf16(device ushort* out,ulong at,float value,device atomic_uint* error) {
    if(!isfinite(value) || value < 0.0f) {
        atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        out[at]=ushort(0xffffu);
        return;
    }
    const uint bits = as_type<uint>(value) & 0x7fffffffu;
    if (bits == 0u) { out[at] = 0u; return; }
    if (bits < (113u << 23u)) { out[at] = 1u; return; }
    const uint rounded = bits + 0x7ffu + ((bits >> 12u) & 1u);
    if (rounded >= (145u << 23u)) { out[at] = ushort(0xfffeu); return; }
    const uint code = ((rounded - (113u << 23u)) >> 12u) + 1u;
    out[at] = ushort(min(code, 0xfffeu));
}
static inline uint2 qpf_nax_swizzle_2d(uint2 group,uint num_gx,uint num_gy,uint swizzle) {
    if(swizzle<=1 || num_gx<=1 || num_gy<=1)return group;
    const uint linear=group.y*num_gx+group.x,band_tiles=num_gx*swizzle,band_idx=linear/band_tiles;
    const uint first_y=band_idx*swizzle,band_h=min(swizzle,num_gy-first_y),in_band=linear-band_idx*band_tiles;
    return uint2(in_band/band_h,first_y+(in_band%band_h));
}

kernel void qsa_prefill_bf16_project_nax(device const ushort* weights [[buffer(0)]],device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint2 raw_block [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]) {
    const uint2 block=qpf_nax_swizzle_2d(raw_block,(p.v[2]+31)/32,(p.v[0]+31)/32,p.v[5]);
    threadgroup float l[32*33],r[32*33];
    auto left=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(l,dextents<int32_t,2>(32,32),array<int32_t,2>{1,33});
    auto right=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(r,dextents<int32_t,2>(32,32),array<int32_t,2>{1,33});
    constexpr auto descriptor=matmul2d_descriptor(32,32,32,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision);
    matmul2d<descriptor,execution_simdgroups<4>> op;
    auto result=op.template get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    for(auto it=result.begin();it!=result.end();++it)*it=0;
    uint bad=0;
    for(uint at=0;at<p.v[1];at+=32) {
        for(uint i=tid;i<1024;i+=128) {
            const uint row_local=i/32,k_local=i%32;
            const uint row=block.x*32+row_local,col=at+k_local;
            const float a=row<p.v[2] && col<p.v[1]?qpf_nax_bf16(weights[ulong(row)*p.v[1]+col]):0;
            const uint token=block.y*32+row_local;
            const float b=token<p.v[0] && col<p.v[1]?input[ulong(token)*p.v[3]+col]:0;
            if(!isfinite(a)||!isfinite(b))bad=1u;
            l[row_local*33+k_local]=a;r[k_local*33+row_local]=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);op.run(left,right,result);threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(bad)atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
    for(auto it=result.begin();it!=result.end();++it) {
        if(!result.is_valid_element(it))continue;
        const auto c=result.get_multidimensional_index(it);const uint row=block.x*32+c[1],token=block.y*32+c[0];
        if(c[0]<32 && c[1]<32 && row<p.v[2] && token<p.v[0])qpf_nax_write(output,ulong(token)*p.v[4]+row,*it,error);
    }
}

kernel void nax_qsa_index_scores(device const float* query [[buffer(0)]],device const ushort* keys [[buffer(1)]],
    device float* output [[buffer(2)]],constant uint* branches [[buffer(5)]],constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    // Score complete 32-key prefix tiles once for the whole query batch.
    // A tile crossing the fork uses the corresponding private key rows.
    const bool batch = branches[1] > 1u;
    const uint shared = branches[0] / 128u;
    const bool tail = batch && group.x >= shared;
    const uint tiles = max(1u, ((p.v[1] + p.v[0]) / 4u + 31u) / 32u - shared);
    const uint b_base = (tail ? shared + (group.x - shared) % tiles : group.x + group.z * grid.x) * 32u;
    const uint tok_base = tail ? (group.x - shared) / tiles : group.y * 8u;
    if(tok_base>=p.v[0])return;
    const uint end_tok = min(p.v[0], tok_base + (tail ? 1u : 8u));
    const uint tile_max_blocks = (tail ? branches[2 + tok_base] : p.v[1] + (batch ? p.v[0] : end_tok)) / 4u;
    const uint shift = branches[10 + (tail ? tok_base : 0u)] / 4u;
    if(tile_max_blocks<=p.v[6] || b_base>=tile_max_blocks)return;
#ifdef TOKSPUR_PRIVATE_QSA_VECTOR
    constexpr uint stride = 36;
    constexpr bool transpose = true;
#else
    constexpr uint stride = 33;
    constexpr bool transpose = false;
#endif
    threadgroup float l[32*stride],r[32*stride];
    auto left=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(l,dextents<int32_t,2>(32,32),array<int32_t,2>{1,stride});
    auto right=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(r,dextents<int32_t,2>(32,32),array<int32_t,2>{1,stride});
    constexpr auto descriptor=matmul2d_descriptor(32,32,32,false,transpose,false,matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision);
    matmul2d<descriptor,execution_simdgroups<4>> op;
    auto result=op.template get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    for(auto it=result.begin();it!=result.end();++it)*it=0;
    uint bad=0;
#ifdef TOKSPUR_PRIVATE_QSA_VECTOR
    // Four adjacent channels per load. Transpose in the descriptor so
    // the query side can also be staged in contiguous vectors.
    const uint k_local = (uint(tid) & 7u) * 4u;
    const uint row0 = uint(tid) >> 3u;
    float4 kv_reg[2], qv_reg[2];
    const auto load_tile = [&](uint at) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            const uint row = row0 + i * 16u;
            const uint b = b_base + row;
            const uint physical = b >= branches[0] / 4u ? b + shift : b;
            const uint k = at + k_local;
            const ushort4 bits = b < tile_max_blocks ?
                ushort4(*reinterpret_cast<device const packed_ushort4*>(keys + ulong(physical)*128 + k)) : ushort4(0);
            const uint tok = tok_base + (row >> 2u);
            const float4 qv = tok < end_tok ? float4(*reinterpret_cast<device const packed_float4*>(
                query + ulong(tok)*p.v[5] + (row & 3u)*128u + k)) : float4(0);
            const float4 kv = as_type<float4>(uint4(bits) << 16);
            bad |= uint(any((bits & 0x7f80u) == 0x7f80u) ||
                        any((as_type<uint4>(qv) & 0x7f800000u) == 0x7f800000u));
            kv_reg[i] = kv;
            qv_reg[i] = qv;
        }
    };
    load_tile(0u);
    #pragma unroll
    for (uint at = 0; at < 128; at += 32) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            const uint index = (row0 + i * 16u) * stride + k_local;
            *reinterpret_cast<threadgroup packed_float4*>(l + index) = kv_reg[i];
            *reinterpret_cast<threadgroup packed_float4*>(r + index) = qv_reg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (at + 32u < 128u) load_tile(at + 32u);
#else
    const uint k_local = uint(tid) & 31u;
    const uint sg_row = uint(tid) >> 5u;
    float kv_reg[8], qv_reg[8];
    const auto load_tile = [&](uint at, thread float (&kv_dst)[8], thread float (&qv_dst)[8]) {
        #pragma unroll
        for (ushort p_idx = 0; p_idx < 8; ++p_idx) {
            const uint row_local = uint(p_idx) * 4u + sg_row;
            const uint b_col = b_base + row_local;
            const uint physical = b_col >= branches[0] / 4u ? b_col + shift : b_col;
            const float kv = b_col < tile_max_blocks ? qpf_nax_bf16(keys[ulong(physical) * 128ul + at + k_local]) : 0.0f;
            const uint tok = tok_base + (row_local >> 2u), h = row_local & 3u;
            const float qv = tok < end_tok ? query[ulong(tok) * p.v[5] + h * 128u + at + k_local] : 0.0f;
            if (((as_type<uint>(kv) & 0x7f800000u) == 0x7f800000u) || ((as_type<uint>(qv) & 0x7f800000u) == 0x7f800000u)) bad = 1u;
            kv_dst[p_idx] = kv;
            qv_dst[p_idx] = qv;
        }
    };
    load_tile(0u, kv_reg, qv_reg);
    #pragma unroll
    for(uint at=0u;at<128u;at+=32u) {
        #pragma unroll
        for (ushort p_idx = 0; p_idx < 8; ++p_idx) {
            const uint row_local = uint(p_idx) * 4u + sg_row;
            l[row_local * stride + k_local] = kv_reg[p_idx];
            r[k_local * stride + row_local] = qv_reg[p_idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (at + 32u < 128u) {
            load_tile(at + 32u, kv_reg, qv_reg);
        }
#endif
        op.run(left,right,result);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=result.begin();it!=result.end();++it) {
        if(!result.is_valid_element(it))continue;
        const auto c=result.get_multidimensional_index(it);
        if(c[0]<32 && c[1]<32)l[uint(c[0])*stride+uint(c[1])]=float(*it);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tok_local=uint(tid)>>4u,kb_pair=(uint(tid)&15u)*2u;
    const uint tok=tok_base+tok_local;
    if(tok<end_tok) {
        const uint blocks=(batch ? branches[2+tok] : p.v[1]+tok+1u)/4u;
        if(blocks>p.v[6]) {
            for(ushort sub=0;sub<2;++sub) {
                const uint kb=kb_pair+sub,b=b_base+kb;
                if(b<blocks) {
                    float sum_pos=0.0f;
                    for(ushort h=0;h<4;++h) {
                        const float dot=l[(tok_local*4u+h)*stride+kb];
                        if(!isfinite(dot))bad=1u;
                        sum_pos+=max(dot,0.0f);
                    }
                    const uint pin=p.v[14];
                    if(pin!=0u && (b<(pin>>16u) || b+(pin&0xffffu)>=blocks))sum_pos+=65536.0f;
                    qpf_nax_write(output,ulong(tok)*p.v[4]+b,sum_pos,error);
                }
            }
        }
    }
    if(bad)atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
}

kernel void nax_qsa_index_scores_m128(device const float* query [[buffer(0)]], device const ushort* keys [[buffer(1)]],
    device float* output [[buffer(2)]], constant QsaPrefillParams& p [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    // 32 query rows (4 SIMD-groups x 8 tokens x 4 heads = M=128) x 32 key blocks per threadgroup.
    // Total threadgroup SRAM = 9,216 B (<= 10,922 B -> 3 TGs/core), reusing every key tile 4x across queries.
    const uint b_base = (group.x + group.z * grid.x) * 32u;
    const uint tok_base = group.y * 32u;
    if (tok_base >= p.v[0]) return;
    const uint end_tok = min(p.v[0], tok_base + 32u);
    const uint tile_max_blocks = (p.v[1] + end_tok) / 4u;
    if (tile_max_blocks <= p.v[6] || b_base >= tile_max_blocks) return;

    constexpr uint stride = 36u;
    threadgroup float k_sram[32 * stride];
    threadgroup float q_tail[32 * stride];

    auto k_left = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        k_sram, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, stride});
    auto q_tail_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        q_tail, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, stride});

    constexpr auto descriptor = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision);
    matmul2d<descriptor, execution_simdgroups<1>> op;
    auto result = op.template get_destination_cooperative_tensor<decltype(k_left), decltype(q_tail_t), float>();
    for (auto it = result.begin(); it != result.end(); ++it) *it = 0.0f;

    const uint sg_tok = tok_base + uint(sg) * 8u;
    const bool sg_active = sg_tok < end_tok;
    const bool sg_full = (sg_tok + 8u <= end_tok) && (p.v[5] == 512u);
    device const float* sg_q_ptr = query + ulong(min(sg_tok, p.v[0] - 1u)) * p.v[5];

    uint bad = 0u;
    if (sg_full) {
        device const packed_uint4* q_bits = reinterpret_cast<device const packed_uint4*>(sg_q_ptr);
        #pragma unroll
        for (uint idx = uint(lane); idx < 1024u; idx += 32u) {
            bad |= uint(any((uint4(q_bits[idx]) & 0x7f800000u) == 0x7f800000u));
        }
    }

    const uint k_local = (uint(tid) & 7u) * 4u;
    const uint row0 = uint(tid) >> 3u;
    float4 kv_reg[2];
    const auto load_k_tile = [&](uint at) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            const uint row = row0 + i * 16u;
            const uint b = b_base + row;
            const uint k = at + k_local;
            const ushort4 bits = b < tile_max_blocks
                ? ushort4(*reinterpret_cast<device const packed_ushort4*>(keys + ulong(b) * 128ul + k))
                : ushort4(0);
            bad |= uint(any((bits & 0x7f80u) == 0x7f80u));
            kv_reg[i] = as_type<float4>(uint4(bits) << 16);
        }
    };

    const uint sg_k_local = (uint(lane) & 7u) * 4u;
    const uint sg_row0 = uint(lane) >> 3u;
    load_k_tile(0u);

    #pragma unroll
    for (uint at = 0u; at < 128u; at += 32u) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i) {
            *reinterpret_cast<threadgroup packed_float4*>(k_sram + (row0 + i * 16u) * stride + k_local) = kv_reg[i];
        }
        if (sg_active && !sg_full) {
            #pragma unroll
            for (ushort i = 0; i < 8; ++i) {
                const uint r = sg_row0 + i * 4u;
                const uint tok = sg_tok + (r >> 2u);
                const float4 qv = tok < end_tok
                    ? float4(*reinterpret_cast<device const packed_float4*>(
                          query + ulong(tok) * p.v[5] + (r & 3u) * 128u + at + sg_k_local))
                    : float4(0.0f);
                bad |= uint(any((as_type<uint4>(qv) & 0x7f800000u) == 0x7f800000u));
                *reinterpret_cast<threadgroup packed_float4*>(q_tail + r * stride + sg_k_local) = qv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (at + 32u < 128u) load_k_tile(at + 32u);

        if (sg_full) {
            auto q_dev = tensor(const_cast<device float*>(sg_q_ptr + at), dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, 128});
            op.run(k_left, q_dev, result);
        } else if (sg_active) {
            op.run(k_left, q_tail_t, result);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce 4 index heads in two 2-SG waves inside the existing 9,216 B SRAM.
    for (ushort wave = 0u; wave < 2u; ++wave) {
        const ushort target_sg0 = wave * 2u;
        if (sg == target_sg0 || sg == target_sg0 + 1u) {
            threadgroup float* dst = (sg == target_sg0) ? k_sram : q_tail;
            for (auto it = result.begin(); it != result.end(); ++it) {
                if (!result.is_valid_element(it)) continue;
                const auto c = result.get_multidimensional_index(it);
                if (c[0] < 32 && c[1] < 32) dst[uint(c[0]) * stride + uint(c[1])] = float(*it);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ushort sub_sg = target_sg0 + (tid >> 6u);
        const ushort sub_tid = tid & 63u;
        const uint wave_tok_base = tok_base + uint(sub_sg) * 8u;
        const uint tok_local = uint(sub_tid) >> 3u;
        const uint kb_quad = (uint(sub_tid) & 7u) * 4u;
        const uint tok = wave_tok_base + tok_local;
        if (tok < end_tok) {
            const uint blocks = (p.v[1] + tok + 1u) / 4u;
            if (blocks > p.v[6]) {
                threadgroup const float* src = (tid < 64u) ? k_sram : q_tail;
                #pragma unroll
                for (ushort sub = 0u; sub < 4u; ++sub) {
                    const uint kb = kb_quad + sub;
                    const uint b = b_base + kb;
                    if (b < blocks) {
                        float sum_pos = 0.0f;
                        #pragma unroll
                        for (ushort h = 0u; h < 4u; ++h) {
                            const float dot = src[(tok_local * 4u + h) * stride + kb];
                            if (!isfinite(dot)) bad = 1u;
                            sum_pos += max(dot, 0.0f);
                        }
                        qpf_nax_write(output, ulong(tok) * p.v[4] + b, sum_pos, error);
                    }
                }
            }
        }
        if (wave == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}

static inline ushort qpf_round_bf16(float v, thread uint& bad) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        bad = 1u;
        return 0;
    }
    const ushort rounded = ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
    if ((rounded & 0x7f80u) == 0x7f80u) {
        bad = 1u;
        return 0;
    }
    return rounded;
}

kernel void nax_qsa_split_index_query_bf16(device const float* query [[buffer(0)]],
    device ushort* q_planes [[buffer(1)]], constant uint4& info [[buffer(2)]],
    device atomic_uint* error [[buffer(7)]], uint idx [[thread_position_in_grid]]) {
    const uint total_vec4 = info.y * 128u;
    if (idx >= total_vec4) return;
    const uint row = idx >> 7u;
    const uint col4 = (idx & 127u) * 4u;
    const ulong off = ulong(row) * 512ul + col4;
    if (row < info.x) {
        uint bad = 0u;
        const float4 v = float4(*reinterpret_cast<device const packed_float4*>(query + off));
        *reinterpret_cast<device ushort4*>(q_planes + off) = ushort4(
            qpf_round_bf16(v.x, bad), qpf_round_bf16(v.y, bad),
            qpf_round_bf16(v.z, bad), qpf_round_bf16(v.w, bad));
        if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    } else {
        *reinterpret_cast<device ushort4*>(q_planes + off) = ushort4(0);
    }
}

struct QsaIdxBf16Scratch {
    alignas(16) bfloat k_bf16[32 * 128];
};
static_assert(sizeof(QsaIdxBf16Scratch) == 8192, "QsaIdxBf16Scratch 8 KiB 4-TG/core occupancy budget");

kernel void nax_qsa_index_scores_bf16_m128(device bfloat* q_planes [[buffer(0)]],
    device const ushort* keys [[buffer(1)]], device ushort* output [[buffer(2)]],
    constant QsaPrefillParams& p [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const uint b_base = (group.x + group.z * grid.x) * 32u;
    const uint tiles_per_tg = max(p.v[9], 1u);
    const uint span_tok_base = group.y * tiles_per_tg * 32u;
    if (span_tok_base >= p.v[0]) return;
    const uint span_end_tok = min(p.v[0], span_tok_base + tiles_per_tg * 32u);
    const uint span_max_blocks = (p.v[1] + span_end_tok) / 4u;
    if (span_max_blocks <= p.v[6] || b_base >= span_max_blocks) return;

    threadgroup QsaIdxBf16Scratch scratch;
    uint bad = 0u;
    threadgroup ushort* k_u16 = reinterpret_cast<threadgroup ushort*>(scratch.k_bf16);
    #pragma unroll
    for (uint chunk = uint(tid); chunk < 512u; chunk += 128u) {
        const uint row = chunk >> 4u;
        const uint col8 = (chunk & 15u) * 8u;
        const uint b = b_base + row;
        ushort4 lo4(0), hi4(0);
        if (b < span_max_blocks) {
            const uint4 raw = *reinterpret_cast<device const packed_uint4*>(
                reinterpret_cast<device const uint*>(keys + ulong(b) * 128ul + col8));
            lo4 = as_type<ushort4>(raw.xy);
            hi4 = as_type<ushort4>(raw.zw);
            const bool4 nf0 = (lo4 & ushort4(0x7f80u)) == ushort4(0x7f80u);
            const bool4 nf1 = (hi4 & ushort4(0x7f80u)) == ushort4(0x7f80u);
            if (any(nf0) || any(nf1)) {
                bad = 1u;
                lo4 = select(lo4, ushort4(0), nf0);
                hi4 = select(hi4, ushort4(0), nf1);
            }
        }
        *reinterpret_cast<threadgroup ushort4*>(k_u16 + row * 128u + col8) = lo4;
        *reinterpret_cast<threadgroup ushort4*>(k_u16 + row * 128u + col8 + 4u) = hi4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> kt(
        scratch.k_bf16, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    auto k_slice = kt.slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    static_assert(!desc.relaxed_precision, "BF16 index scorer with exact FP32 accumulation");
    matmul2d<desc, execution_simdgroups<4>> op;

    device bfloat* q_init = q_planes + ulong(p.v[7] + span_tok_base) * 512ul;
    auto q_t_init = tensor(q_init, dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
    auto q_s_init = q_t_init.slice<128, 128>(0, 0);
    auto res = op.template get_destination_cooperative_tensor<decltype(k_slice), decltype(q_s_init), float>();

    const auto c00 = res.get_multidimensional_index(ushort(0));
    const uint tag0 = (uint(c00[1]) << 8u) | uint(c00[0]);
    ushort intra1 = 0u, intra2 = 0u, xor1 = 0u, xor2 = 0u;
    #pragma unroll
    for (ushort j = 1u; j < res.get_capacity(); j <<= 1u) {
        const auto cj = res.get_multidimensional_index(j);
        const uint tagj = (uint(cj[1]) << 8u) | uint(cj[0]);
        if (tagj == (tag0 ^ 1u)) intra1 = j;
        if (tagj == (tag0 ^ 2u)) intra2 = j;
    }
    #pragma unroll
    for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        const uint sh = simd_shuffle_xor(tag0, bit);
        if (sh == (tag0 ^ 1u)) xor1 = bit;
        if (sh == (tag0 ^ 2u)) xor2 = bit;
    }
    if ((intra1 == 0u && xor1 == 0u) || (intra2 == 0u && xor2 == 0u)) bad = 1u;

    const uint pin = p.v[14];
    for (uint sub = 0u; sub < tiles_per_tg; ++sub) {
        const uint tok_base = span_tok_base + sub * 32u;
        if (tok_base >= p.v[0]) break;
        const uint end_tok = min(p.v[0], tok_base + 32u);
        const uint sub_max_blocks = (p.v[1] + end_tok) / 4u;
        if (sub_max_blocks <= p.v[6] || b_base >= sub_max_blocks) continue;

        device bfloat* q_ptr = q_planes + ulong(p.v[7] + tok_base) * 512ul;
        auto q_t = tensor(q_ptr, dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
        auto q_s = q_t.slice<128, 128>(0, 0);
        op.run(k_slice, q_s, res);

        #pragma unroll
        for (ushort i = 0; i < 32u; ++i) {
            if (i < res.get_capacity() && res.is_valid_element(i)) {
                const float v = float(res[i]);
                if (!isfinite(v)) bad = 1u;
                res[i] = max(v, 0.0f);
            }
        }

        #pragma unroll
        for (ushort i = 0; i < 32u; ++i) {
            if (i >= res.get_capacity() || !res.is_valid_element(i)) continue;
            const auto ci = res.get_multidimensional_index(i);
            if (intra1 != 0u && intra2 != 0u && (uint(ci[0]) & 3u) != 0u) continue;
            const float p0 = float(res[i]);
            float other1 = 0.0f;
            if (intra1 == 1u) other1 = float(res[i ^ 1u]);
            else if (intra1 == 2u) other1 = float(res[i ^ 2u]);
            else if (intra1 == 4u) other1 = float(res[i ^ 4u]);
            else if (intra1 == 8u) other1 = float(res[i ^ 8u]);
            else if (intra1 == 16u) other1 = float(res[i ^ 16u]);
            else other1 = simd_shuffle_xor(p0, xor1);
            const bool is_odd1 = (uint(ci[0]) & 1u) != 0u;
            const float p01 = is_odd1 ? (other1 + p0) : (p0 + other1);

            float h2 = 0.0f, h3 = 0.0f;
            if (intra2 != 0u) {
                float p_i2 = 0.0f;
                if (intra2 == 1u) p_i2 = float(res[i ^ 1u]);
                else if (intra2 == 2u) p_i2 = float(res[i ^ 2u]);
                else if (intra2 == 4u) p_i2 = float(res[i ^ 4u]);
                else if (intra2 == 8u) p_i2 = float(res[i ^ 8u]);
                else if (intra2 == 16u) p_i2 = float(res[i ^ 16u]);
                if (intra1 != 0u) {
                    const ushort m12 = intra1 ^ intra2;
                    if (m12 == 3u) h3 = float(res[i ^ 3u]);
                    else if (m12 == 5u) h3 = float(res[i ^ 5u]);
                    else if (m12 == 6u) h3 = float(res[i ^ 6u]);
                    else if (m12 == 9u) h3 = float(res[i ^ 9u]);
                    else if (m12 == 10u) h3 = float(res[i ^ 10u]);
                    else if (m12 == 12u) h3 = float(res[i ^ 12u]);
                    else if (m12 == 17u) h3 = float(res[i ^ 17u]);
                    else if (m12 == 18u) h3 = float(res[i ^ 18u]);
                    else if (m12 == 20u) h3 = float(res[i ^ 20u]);
                    else if (m12 == 24u) h3 = float(res[i ^ 24u]);
                } else {
                    h3 = simd_shuffle_xor(p_i2, xor1);
                }
                h2 = p_i2;
            } else {
                h2 = simd_shuffle_xor(p0, xor2);
                if (intra1 == 1u) h3 = simd_shuffle_xor(float(res[i ^ 1u]), xor2);
                else if (intra1 == 2u) h3 = simd_shuffle_xor(float(res[i ^ 2u]), xor2);
                else if (intra1 == 4u) h3 = simd_shuffle_xor(float(res[i ^ 4u]), xor2);
                else if (intra1 == 8u) h3 = simd_shuffle_xor(float(res[i ^ 8u]), xor2);
                else if (intra1 == 16u) h3 = simd_shuffle_xor(float(res[i ^ 16u]), xor2);
                else h3 = simd_shuffle_xor(p0, ushort(xor1 ^ xor2));
            }
            if ((uint(ci[0]) & 3u) == 0u) {
                const uint tok = tok_base + (uint(ci[0]) >> 2u);
                const uint b = b_base + uint(ci[1]);
                if (tok < end_tok) {
                    const uint blocks = (p.v[1] + tok + 1u) / 4u;
                    if (blocks > p.v[6] && b < blocks) {
                        float sum_pos = (p01 + h2) + h3;
                        if (pin != 0u && (b < (pin >> 16u) || b + (pin & 0xffffu) >= blocks)) sum_pos += 65536.0f;
                        const ulong out_at = ulong(tok) * p.v[4] + b;
                        if (p.v[10] != 0u) qpf_nax_write_bf16(output, out_at, sum_pos, error);
                        else qpf_nax_write(reinterpret_cast<device float*>(output), out_at, sum_pos, error);
                    }
                }
            }
        }
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
}
