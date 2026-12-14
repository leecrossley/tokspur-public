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
    threadgroup float l[32*33],r[32*33];
    auto left=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(l,dextents<int32_t,2>(32,32),array<int32_t,2>{1,33});
    auto right=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(r,dextents<int32_t,2>(32,32),array<int32_t,2>{1,33});
    constexpr auto descriptor=matmul2d_descriptor(32,32,32,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(!descriptor.relaxed_precision);
    matmul2d<descriptor,execution_simdgroups<4>> op;
    auto result=op.template get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    for(auto it=result.begin();it!=result.end();++it)*it=0;
    uint bad=0;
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
            l[row_local * 33u + k_local] = kv_reg[p_idx];
            r[k_local * 33u + row_local] = qv_reg[p_idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (at + 32u < 128u) {
            load_tile(at + 32u, kv_reg, qv_reg);
        }
        op.run(left,right,result);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=result.begin();it!=result.end();++it) {
        if(!result.is_valid_element(it))continue;
        const auto c=result.get_multidimensional_index(it);
        if(c[0]<32 && c[1]<32)l[uint(c[0])*33u+uint(c[1])]=float(*it);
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
                        const float dot=l[(tok_local*4u+h)*33u+kb];
                        if(!isfinite(dot))bad=1u;
                        sum_pos+=max(dot,0.0f);
                    }
                    qpf_nax_write(output,ulong(tok)*p.v[4]+b,sum_pos,error);
                }
            }
        }
    }
    if(bad)atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
}
