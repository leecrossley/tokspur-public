#include "qsa_kv.h"
// Bounded Tokspur causal QSA operators. Selection and BF16 boundaries retain attention.metal semantics.
// The FP32 staged TensorOps projection follows Tokspur grouped_staged32, adapted from llama.cpp 6050b467 (MIT, ggml authors 2023-2026). See ../third_party/llama-cpp/LICENSE.
#include <metal_stdlib>
#include "simdgroup_gemm_m32.h"
using namespace metal;
struct QsaPrefillParams { uint v[16]; };
float qpf_bf16(ushort x) { return as_type<float>(uint(x)<<16); }
void qpf_write(device float* out,ulong at,float value,device atomic_uint* error) {
    if(!isfinite(value)) atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
    out[at]=value;
}
void qpf_bf16_write(device ushort* out,ulong at,float value,device atomic_uint* error) {
    const uint bits=as_type<uint>(value);const ushort rounded=ushort((bits+0x7fffu+((bits>>16)&1u))>>16);
    if(!isfinite(value) || (rounded&0x7f80u)==0x7f80u) {atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
    out[at]=rounded;
}
bool qpf_before(float a,uint ai,float b,uint bi) {return a>b || (a==b && ai<bi);}
inline uint2 qpf_swizzle_2d(uint2 group,uint num_gx,uint num_gy,uint swizzle) {
    if(swizzle<=1 || num_gx<=1 || num_gy<=1)return group;
    const uint linear=group.y*num_gx+group.x,band_tiles=num_gx*swizzle,band_idx=linear/band_tiles;
    const uint first_y=band_idx*swizzle,band_h=min(swizzle,num_gy-first_y),in_band=linear-band_idx*band_tiles;
    return uint2(in_band/band_h,first_y+(in_band%band_h));
}

kernel void qsa_prefill_bf16_project(device const ushort* weights [[buffer(0)]],device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint2 raw_block [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint2 block=qpf_swizzle_2d(raw_block,(p.v[2]+31)/32,(p.v[0]+31)/32,p.v[5]);
    threadgroup float l[1024],r[1024];
    tokspur_m32::Acc16x16 acc = tokspur_m32::zero_16x16();
    for(uint at=0;at<p.v[1];at+=32) {
        for(uint i=tid;i<1024;i+=128) {
            const uint row=block.x*32+i/32,col=at+i%32;
            const float a=row<p.v[2] && col<p.v[1]?qpf_bf16(weights[ulong(row)*p.v[1]+col]):0;
            const uint token=block.y*32+i%32,channel=at+i/32;
            const float b=token<p.v[0] && channel<p.v[1]?input[ulong(token)*p.v[3]+channel]:0;
            if(!isfinite(a)||!isfinite(b))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
            l[i]=a;r[i]=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tokspur_m32::mma_32x32x32_tt_f32(acc, r, l, sg, 32, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tokspur_m32::store_32x32_f32(acc, l, sg, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<1024;i+=128) {
        const uint tok_local=i/32,row_local=i%32;
        const uint row=block.x*32+row_local,token=block.y*32+tok_local;
        if(row<p.v[2] && token<p.v[0])qpf_write(output,ulong(token)*p.v[4]+row,l[i],error);
    }
}
kernel void qsa_prefill_split_gate(device const float* packed [[buffer(0)]],device float* query [[buffer(1)]],
    device float* gate [[buffer(2)]],constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],uint i [[thread_position_in_grid]]) {
    const uint width=p.v[1]*p.v[2];if(i>=p.v[0]*width)return;
    const uint row=i/width,c=i%width,q=p.v[3]?c:(c/p.v[2])*2*p.v[2]+c%p.v[2],z=q+(p.v[3]?width:p.v[2]);
    qpf_write(query,ulong(row)*p.v[5]+c,packed[ulong(row)*p.v[4]+q],error);
    qpf_write(gate,ulong(row)*p.v[6]+c,packed[ulong(row)*p.v[4]+z],error);
}
kernel void qsa_prefill_rope_rows(device const float* input [[buffer(0)]],device const float* freq [[buffer(1)]],
    device float* output [[buffer(2)]],constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],uint i [[thread_position_in_grid]]) {
    const uint width=p.v[1]*p.v[2];if(i>=p.v[0]*width)return;
    const uint row=i/width,c=i%width,d=c%p.v[2],head=c-d;
    if(d<p.v[3]) {
        if(!isfinite(freq[d]) || freq[d]<=0){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const uint a=head+(p.v[8]?2*d:d),b=a+(p.v[8]?1:p.v[3]);
        const float angle=float(p.v[4]+row*p.v[5])*freq[d],cosine=cos(angle),sine=sin(angle);
        const float x=input[ulong(row)*p.v[6]+a],y=input[ulong(row)*p.v[6]+b];
        // Legacy qsa_rotary contracts x*cos + (-y)*sin and y*cos + x*sin. Explicit fma keeps those cache-boundary bits under this file's contraction-off build.
        const float rotated_a=fma(x,cosine,(-y)*sine),rotated_b=fma(y,cosine,x*sine);
        qpf_write(output,ulong(row)*p.v[7]+a,rotated_a,error);qpf_write(output,ulong(row)*p.v[7]+b,rotated_b,error);
    } else if(d>=2*p.v[3])qpf_write(output,ulong(row)*p.v[7]+c,input[ulong(row)*p.v[6]+c],error);
}
kernel void qsa_prefill_store_bf16(device const float* input [[buffer(0)]],device ushort* output [[buffer(1)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.v[0]*p.v[1])return;const uint row=i/p.v[1],c=i%p.v[1];
    qpf_bf16_write(output,ulong(row)*p.v[3]+c,input[ulong(row)*p.v[2]+c],error);
}
kernel void qsa_prefill_index_pool(device const float* raw [[buffer(0)]],device const float* accepted [[buffer(1)]],
    device float* pooled [[buffer(2)]],device float* next [[buffer(3)]],constant QsaPrefillParams& p [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],uint lane [[thread_position_in_grid]]) {
    // An internal checkpoint only needs the final group. Keep the original
    // raw row offsets and the accepted sum for a partial first group.
    const uint i=lane+(p.v[7]?p.v[5]*p.v[1]:0u);
    if(i>=(p.v[5]+1)*p.v[1])return;const uint group=i/p.v[1],c=i%p.v[1],first=p.v[2]/4;
    if(group==p.v[5] && (p.v[2]+p.v[0])%4==0){qpf_write(next,c,0,error);return;}
    const uint start=max(p.v[2],(first+group)*4),end=min(p.v[2]+p.v[0],(first+group+1)*4);
    float sum=group==0?accepted[c]:0;
    for(uint token=start;token<end;++token)sum=sum+raw[ulong(token-p.v[2])*p.v[3]+c];
    if(group<p.v[5])qpf_write(pooled,ulong(group)*p.v[4]+c,sum/4.0f,error);else qpf_write(next,c,sum,error);
}
kernel void qsa_prefill_index_scores(device const float* query [[buffer(0)]], device const ushort* keys [[buffer(1)]],
    device float* output [[buffer(2)]], constant QsaPrefillParams& p [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint block = group.x * 4u + sg, row = group.y;
    const uint blocks = (p.v[1] + row + 1u) / 4u;
    if (block >= blocks || blocks <= p.v[6]) return;

    const uint heads = p.v[2], width = p.v[3];
    device const float* q = query + ulong(row) * p.v[5];
    device const ushort* key = keys + ulong(block) * width;
    float result = 0.0f;
    if (heads == 4u && width == 128u) {
        float4 dots = 0.0f;
        for (uint d = lane; d < 128u; d += 32u) {
            const float4 queries(q[d], q[128u + d], q[256u + d], q[384u + d]);
            dots += queries * qpf_bf16(key[d]);
        }
        const float4 sums = simd_sum(dots);
        if (lane == 0) {
            if (!all(isfinite(sums))) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            for (uint h = 0; h < 4u; ++h) result += max(sums[h], 0.0f);
        }
    } else {
        for (uint h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (uint d = lane; d < width; d += 32u) dot += q[h * width + d] * qpf_bf16(key[d]);
            dot = simd_sum(dot);
            if (!isfinite(dot)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            result += max(dot, 0.0f);
        }
    }
    if (lane == 0) {
        const uint pin = p.v[14];
        if (pin != 0u && (block < (pin >> 16u) || block + (pin & 0xffffu) >= blocks)) result += 65536.0f;
        qpf_write(output, ulong(row) * p.v[4] + block, result, error);
    }
}
// Stable top-512 reduction. Eight adjacent ranges enter, one range leaves.
// Ties keep the lower block ID. Every level preserves input order, including
// the final result consumed by the attention tile builder.
kernel void qsa_prefill_rank4096(device const float* scores [[buffer(0)]],
    device const uint* ids [[buffer(1)]], device float* out_scores [[buffer(2)]],
    device uint* out_ids [[buffer(3)]], constant QsaPrefillParams& p [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint blocks = (p.v[1] + group.y + 1) / 4;
    if (blocks <= 512u) return;
    const uint span = p.v[4], begin = group.x * 4096u;
    const uint count = (blocks / span) * 512u + min(blocks % span, 512u);
    if (begin >= count) return;
    const uint n = min(count - begin, 4096u);
    const uint base = group.y * p.v[2] + begin;
    const uint start = 32u * uint(tid);
    const uint valid = start < n ? min(32u, n - start) : 0u;
    const uint limit = min(n, 512u);
    uint keys[32];
    uint bad = 0;
    if (valid == 32u && ((base + start) & 3u) == 0u) {
        device const packed_float4* s4 = reinterpret_cast<device const packed_float4*>(scores + base + start);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8; ++q) {
            const float4 v4 = float4(s4[q]);
            bad |= uint(!isfinite(v4.x) || v4.x < 0.0f);
            bad |= uint(!isfinite(v4.y) || v4.y < 0.0f);
            bad |= uint(!isfinite(v4.z) || v4.z < 0.0f);
            bad |= uint(!isfinite(v4.w) || v4.w < 0.0f);
            const uint4 u4 = as_type<uint4>(v4) & uint4(0x7fffffffu);
            keys[q * 4u + 0u] = u4.x;
            keys[q * 4u + 1u] = u4.y;
            keys[q * 4u + 2u] = u4.z;
            keys[q * 4u + 3u] = u4.w;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            float value = i < valid ? scores[base + start + i] : 0.0f;
            bad |= uint(!isfinite(value) || value < 0.0f);
            keys[i] = as_type<uint>(value) & 0x7fffffffu;
        }
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);

    // Nonnegative float bits are ordered numerically. Skip zero scores and shared
    // leading bits via one barrier reduction, then refine differing bytes in 1 KiB SRAM.
    threadgroup atomic_uint hist[256];
    threadgroup uint sums[8];
    threadgroup uint sums_or[4];
    threadgroup uint sums_and[4];
    threadgroup uint4 chosen;
    threadgroup uint exact_key;
    uint prefix = 0, mask = 0, rank = limit;
    if (n > 512) {
        uint my_nz = 0u, my_or = 0u, my_and = 0xffffffffu;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            const uint k = keys[i];
            if (i < valid && k != 0u) {
                ++my_nz;
                my_or |= k;
                my_and &= k;
            }
        }
        const uint sg_nz = simd_sum(my_nz);
        const uint sg_or = simd_or(my_or);
        const uint sg_and = simd_and(my_and);
        if (lane == 0u) {
            sums[sg] = sg_nz;
            sums_or[sg] = sg_or;
            sums_and[sg] = sg_and;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total_nz = sums[0] + sums[1] + sums[2] + sums[3];
        if (total_nz < limit) {
            prefix = 0u;
            rank = limit - total_nz;
        } else {
            const uint all_or = sums_or[0] | sums_or[1] | sums_or[2] | sums_or[3];
            const uint all_and = sums_and[0] & sums_and[1] & sums_and[2] & sums_and[3];
            const uint diff = all_or ^ all_and;
            if (diff == 0u) {
                prefix = all_or;
            } else {
                const int msb = 31 - int(clz(diff));
                int shift = max(0, msb - 7);
                mask = (shift + 8 < 31) ? (0x7fffffffu & (~0u << uint(shift + 8))) : 0u;
                prefix = all_or & mask;
                for (;;) {
                    const uint ushift = uint(shift);
                    atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
                    atomic_store_explicit(hist + tid + 128, 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint prev_bin = 256u, run_cnt = 0u;
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 32; ++i) {
                        const uint key = keys[i];
                        if (i < valid && key != 0u && (key & mask) == prefix) {
                            const uint bin = (key >> ushift) & 255u;
                            if (bin == prev_bin) {
                                ++run_cnt;
                            } else {
                                if (run_cnt) atomic_fetch_add_explicit(hist + prev_bin, run_cnt, memory_order_relaxed);
                                prev_bin = bin;
                                run_cnt = 1u;
                            }
                        }
                    }
                    if (run_cnt) atomic_fetch_add_explicit(hist + prev_bin, run_cnt, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint hi = 255u - 2u * tid;
                    const uint a = atomic_load_explicit(hist + hi, memory_order_relaxed);
                    const uint b = atomic_load_explicit(hist + hi - 1, memory_order_relaxed);
                    uint offset = simd_prefix_exclusive_sum(a + b);
                    if (lane == 31) sums[sg] = offset + a + b;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = 0; j < sg; ++j) offset += sums[j];
                    if (rank > offset && rank <= offset + a + b) {
                        const bool first = rank <= offset + a;
                        chosen = uint4(first ? hi : hi - 1, rank - offset - (first ? 0u : a), first ? a : b, 0u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    prefix = (prefix & ~(255u << ushift)) | (chosen.x << ushift);
                    mask |= 255u << ushift;
                    rank = chosen.y;
                    if (chosen.z == 1u && shift > 0) {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 32; ++i) {
                            if (i < valid && keys[i] != 0u && (keys[i] & mask) == prefix) exact_key = keys[i];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        prefix = exact_key;
                        break;
                    }
                    if (shift == 0) break;
                    shift = max(0, shift - 8);
                }
            }
        }
    }
    // Scan equal keys in increasing ID order, then compact the survivors
    // in the same order. Neither pass depends on atomic scheduling.
    uint equal = 0, greater = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        equal |= uint(i < valid && keys[i] == prefix) << i;
        greater |= uint(i < valid && keys[i] > prefix) << i;
    }
    uint ties = popcount(equal);
    uint earlier = simd_prefix_exclusive_sum(ties);
    if (lane == 31) sums[sg] = earlier + ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j) earlier += sums[j];
    uint take = rank > earlier ? min(ties, rank - earlier) : 0u;
    if (take != ties) {
        uint kept = 0;
        for (uint i = 0; i < take; ++i) { kept |= equal & -equal; equal &= equal - 1; }
        equal = kept;
    }
    uint winners = greater | equal;
    const uint total = popcount(winners);
    uint dest = simd_prefix_exclusive_sum(total);
    if (lane == 31) sums[4 + sg] = dest + total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j) dest += sums[4 + j];
    if (dest + total > limit || (tid == 127 && dest + total != limit)) {
        atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint output = group.y * p.v[3] + group.x * 512u;
    while (winners) {
        const uint local_i = ctz(winners);
        const uint i = start + local_i;
        out_scores[output + dest] = as_type<float>(keys[local_i]);
        out_ids[output + dest] = span == 512 ? begin + i : ids[base + i];
        ++dest;
        winners &= winners - 1;
    }
}

kernel void qsa_prefill_rank4096_bf16(device const ushort* scores [[buffer(0)]],
    device const uint* ids [[buffer(1)]], device ushort* out_scores [[buffer(2)]],
    device uint* out_ids [[buffer(3)]], constant QsaPrefillParams& p [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint blocks = (p.v[1] + group.y + 1) / 4;
    if (blocks <= 512u) return;
    const uint span = p.v[4], begin = group.x * 4096u;
    const uint count = (blocks / span) * 512u + min(blocks % span, 512u);
    if (begin >= count) return;
    const uint n = min(count - begin, 4096u);
    const uint base = group.y * p.v[2] + begin;
    const uint start = 32u * uint(tid);
    const uint valid = start < n ? min(32u, n - start) : 0u;
    const uint limit = min(n, 512u);
    ushort keys[32];
    uint bad = 0;
    if (valid == 32u && ((base + start) & 7u) == 0u) {
        device const uint4* s8 = reinterpret_cast<device const uint4*>(scores + base + start);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            const uint4 raw = s8[q];
            const ushort4 lo = as_type<ushort4>(raw.xy);
            const ushort4 hi = as_type<ushort4>(raw.zw);
            const bool4 nf0 = (lo == ushort4(0xffffu));
            const bool4 nf1 = (hi == ushort4(0xffffu));
            bad |= uint(any(nf0) || any(nf1));
            const ushort4 k0 = select(lo, ushort4(0u), nf0);
            const ushort4 k1 = select(hi, ushort4(0u), nf1);
            keys[q * 8u + 0u] = k0.x; keys[q * 8u + 1u] = k0.y; keys[q * 8u + 2u] = k0.z; keys[q * 8u + 3u] = k0.w;
            keys[q * 8u + 4u] = k1.x; keys[q * 8u + 5u] = k1.y; keys[q * 8u + 6u] = k1.z; keys[q * 8u + 7u] = k1.w;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            const ushort raw = i < valid ? scores[base + start + i] : ushort(0);
            bad |= uint(raw == ushort(0xffffu));
            keys[i] = (raw == ushort(0xffffu)) ? ushort(0) : raw;
        }
    }
    if (bad) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);

    threadgroup atomic_uint hist[256];
    threadgroup uint sums[8];
    threadgroup uint sums_or[4];
    threadgroup uint sums_and[4];
    threadgroup uint4 chosen;
    threadgroup uint exact_key;
    uint prefix = 0, mask = 0, rank = limit;
    if (n > 512) {
        uint my_nz = 0u, my_or = 0u, my_and = 0xffffu;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            const uint k = uint(keys[i]);
            if (i < valid && k != 0u) {
                ++my_nz;
                my_or |= k;
                my_and &= k;
            }
        }
        const uint sg_nz = simd_sum(my_nz);
        const uint sg_or = simd_or(my_or);
        const uint sg_and = simd_and(my_and);
        if (lane == 0u) {
            sums[sg] = sg_nz;
            sums_or[sg] = sg_or;
            sums_and[sg] = sg_and;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total_nz = sums[0] + sums[1] + sums[2] + sums[3];
        if (total_nz < limit) {
            prefix = 0u;
            rank = limit - total_nz;
        } else {
            const uint all_or = sums_or[0] | sums_or[1] | sums_or[2] | sums_or[3];
            const uint all_and = sums_and[0] & sums_and[1] & sums_and[2] & sums_and[3];
            const uint diff = all_or ^ all_and;
            if (diff == 0u) {
                prefix = all_or;
            } else {
                const int msb = 31 - int(clz(diff));
                int shift = max(0, msb - 7);
                mask = (shift + 8 < 16) ? (0xffffu & (~0u << uint(shift + 8))) : 0u;
                prefix = all_or & mask;
                for (;;) {
                    const uint ushift = uint(shift);
                    atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
                    atomic_store_explicit(hist + tid + 128, 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint prev_bin = 256u, run_cnt = 0u;
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 32; ++i) {
                        const uint key = uint(keys[i]);
                        if (i < valid && key != 0u && (key & mask) == prefix) {
                            const uint bin = (key >> ushift) & 255u;
                            if (bin == prev_bin) {
                                ++run_cnt;
                            } else {
                                if (run_cnt) atomic_fetch_add_explicit(hist + prev_bin, run_cnt, memory_order_relaxed);
                                prev_bin = bin;
                                run_cnt = 1u;
                            }
                        }
                    }
                    if (run_cnt) atomic_fetch_add_explicit(hist + prev_bin, run_cnt, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint hi = 255u - 2u * tid;
                    const uint a = atomic_load_explicit(hist + hi, memory_order_relaxed);
                    const uint b = atomic_load_explicit(hist + hi - 1, memory_order_relaxed);
                    uint offset = simd_prefix_exclusive_sum(a + b);
                    if (lane == 31) sums[sg] = offset + a + b;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = 0; j < sg; ++j) offset += sums[j];
                    if (rank > offset && rank <= offset + a + b) {
                        const bool first = rank <= offset + a;
                        chosen = uint4(first ? hi : hi - 1, rank - offset - (first ? 0u : a), first ? a : b, 0u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    prefix = (prefix & ~(255u << ushift)) | (chosen.x << ushift);
                    mask |= 255u << ushift;
                    rank = chosen.y;
                    if (chosen.z == 1u && shift > 0) {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 32; ++i) {
                            const uint key = uint(keys[i]);
                            if (i < valid && key != 0u && (key & mask) == prefix) exact_key = key;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        prefix = exact_key;
                        break;
                    }
                    if (shift == 0) break;
                    shift = max(0, shift - 8);
                }
            }
        }
    }
    uint equal = 0, greater = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        const uint k = uint(keys[i]);
        equal |= uint(i < valid && k == prefix) << i;
        greater |= uint(i < valid && k > prefix) << i;
    }
    uint ties = popcount(equal);
    uint earlier = simd_prefix_exclusive_sum(ties);
    if (lane == 31) sums[sg] = earlier + ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j) earlier += sums[j];
    uint take = rank > earlier ? min(ties, rank - earlier) : 0u;
    if (take != ties) {
        uint kept = 0;
        for (uint i = 0; i < take; ++i) { kept |= equal & -equal; equal &= equal - 1; }
        equal = kept;
    }
    uint winners = greater | equal;
    const uint total = popcount(winners);
    uint dest = simd_prefix_exclusive_sum(total);
    if (lane == 31) sums[4 + sg] = dest + total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j) dest += sums[4 + j];
    if (dest + total > limit || (tid == 127 && dest + total != limit)) {
        atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        return;
    }
    const uint output = group.y * p.v[3] + group.x * 512u;
    const bool write_scores = (p.v[5] == 0u);
    while (winners) {
        const uint local_i = ctz(winners);
        const uint i = start + local_i;
        if (write_scores) out_scores[output + dest] = keys[local_i];
        out_ids[output + dest] = span == 512 ? begin + i : ids[base + i];
        ++dest;
        winners &= winners - 1;
    }
}

kernel void qsa_prefill_select_sort(device const float* input [[buffer(0)]],device float* scores [[buffer(1)]],
    device uint* ids [[buffer(2)]],constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    const uint blocks=(p.v[15]?p.v[7+group.y]:p.v[1]+group.y+1)/4;if(blocks<=p.v[4] || group.x*512>=blocks)return;
    threadgroup float ls[512];threadgroup uint li[512];
    uint bad=0u;
    for(uint i=tid;i<512;i+=128){const uint id=group.x*512+i;const float score=id<blocks?input[ulong(group.y)*p.v[2]+id]:-INFINITY;
        if(id<blocks && (!isfinite(score)||score<0))bad=1u;
        ls[i]=score;li[i]=id<blocks?id:0xffffffffu;}
    if(bad)atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto cmp_swap = [&](uint t, uint k, uint stride) {
        const uint low = t & (stride - 1u);
        const uint i = ((t - low) << 1u) + low;
        const uint j = i + stride;
        const float si = ls[i], sj = ls[j];
        const uint idi = li[i], idj = li[j];
        const bool before = qpf_before(si, idi, sj, idj);
        const bool swap = ((i & k) == 0u) ? !before : before;
        ls[i] = swap ? sj : si;
        li[i] = swap ? idj : idi;
        ls[j] = swap ? si : sj;
        li[j] = swap ? idi : idj;
    };
    const uint sg_t0 = uint(sg) * 64u + uint(lane), sg_t1 = sg_t0 + 32u;
    #pragma clang loop unroll(disable)
    for (uint k = 2u; k <= 128u; k <<= 1u) {
        #pragma clang loop unroll(disable)
        for (uint stride = k >> 1u; stride > 0u; stride >>= 1u) {
            cmp_swap(sg_t0, k, stride);
            cmp_swap(sg_t1, k, stride);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma clang loop unroll(disable)
    for (uint k = 256u; k <= 512u; k <<= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for (uint stride = k >> 1u; stride >= 128u; stride >>= 1u) {
            cmp_swap(uint(tid), k, stride);
            cmp_swap(uint(tid) + 128u, k, stride);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(disable)
        for (uint stride = 64u; stride > 0u; stride >>= 1u) {
            cmp_swap(sg_t0, k, stride);
            cmp_swap(sg_t1, k, stride);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count=min(p.v[4],min(512u,blocks-group.x*512));
    for(uint i=tid;i<count;i+=128){const ulong at=ulong(group.y)*p.v[3]+group.x*p.v[4]+i;scores[at]=ls[i];ids[at]=li[i];}
}
kernel void qsa_prefill_select_merge(device const float* scores [[buffer(0)]],device const uint* ids [[buffer(1)]],
    device float* out_scores [[buffer(2)]],device uint* out_ids [[buffer(3)]],constant QsaPrefillParams& p [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]) {
    const uint blocks=(p.v[15]?p.v[7+group.y]:p.v[1]+group.y+1)/4;if(blocks<=p.v[3])return;
    const uint start=group.x*p.v[4]*2,left=min(p.v[3],blocks>start?blocks-start:0u),right=min(p.v[3],blocks>start+p.v[4]?blocks-start-p.v[4]:0u);
    const ulong base=ulong(group.y)*p.v[2]+group.x*p.v[3]*2;
    for(uint item=tid;item<left+right;item+=128){const bool r=item>=left;const uint own=r?item-left:item;
        const ulong at=base+(r?p.v[3]:0)+own,other=base+(r?0:p.v[3]);const uint count=r?left:right;const float score=scores[at];const uint id=ids[at];
        if(id>=blocks || !isfinite(score)){atomic_fetch_or_explicit(error,4u,memory_order_relaxed);continue;}
        uint low=0,high=count;while(low<high){const uint mid=(low+high)/2;if(qpf_before(scores[other+mid],ids[other+mid],score,id))low=mid+1;else high=mid;}
        const uint rank=own+low;if(rank<p.v[3]){const ulong out=ulong(group.y)*p.v[2]+group.x*p.v[3]+rank;out_scores[out]=score;out_ids[out]=id;}}
}
// Two sorted lists enter, the best 512 leave. Reverse the right list and
// compare opposing ranks. The winners form a bitonic sequence, so nine
// local merge stages suffice. Padded lanes rank last, including on ties.
kernel void qsa_prefill_merge_top512(device const float* scores [[buffer(0)]], device const uint* ids [[buffer(1)]],
    device float* out_scores [[buffer(2)]], device uint* out_ids [[buffer(3)]], constant QsaPrefillParams& p [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint blocks = (p.v[15] ? p.v[7 + group.y] : p.v[1] + group.y + 1) / 4;
    const uint first = group.x * p.v[4] * 2;
    if (blocks <= 512 || first >= blocks) return;
    const uint left = min(512u, blocks - first);
    const uint right = blocks > first + p.v[4] ? min(512u, blocks - first - p.v[4]) : 0;
    const uint base = group.y * p.v[2] + group.x * 1024;
    const uint dest = group.y * p.v[2] + group.x * 512;
    threadgroup float ls[512];
    threadgroup uint li[512];
    for (uint i = tid; i < 512; i += 128) {
        const uint j = 511 - i;
        const float a = i < left ? scores[base + i] : -INFINITY;
        const float b = j < right ? scores[base + 512 + j] : -INFINITY;
        const uint ia = i < left ? ids[base + i] : UINT_MAX;
        const uint ib = j < right ? ids[base + 512 + j] : UINT_MAX;
        if ((i < left && (!isfinite(a) || ia >= blocks)) || (j < right && (!isfinite(b) || ib >= blocks)))
            atomic_fetch_or_explicit(error, 4u, memory_order_relaxed);
        const bool choose = qpf_before(a, ia, b, ib);
        ls[i] = choose ? a : b;
        li[i] = choose ? ia : ib;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 256; stride; stride >>= 1) {
        for (uint t = tid; t < 256; t += 128) {
            const uint i = t + (t & ~(stride - 1)), j = i + stride;
            const float a = ls[i], b = ls[j];
            const uint ia = li[i], ib = li[j];
            const bool keep = qpf_before(a, ia, b, ib);
            ls[i] = keep ? a : b;
            li[i] = keep ? ia : ib;
            ls[j] = keep ? b : a;
            li[j] = keep ? ib : ia;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < left; i += 128) {
        out_scores[dest + i] = ls[i];
        out_ids[dest + i] = li[i];
    }
}
kernel void qsa_prefill_select_ids(device const uint* input [[buffer(0)]],device uint* output [[buffer(1)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]) {
    const uint blocks=(p.v[15]?p.v[7+group.y]:p.v[1]+group.y+1)/4,count=min(blocks,p.v[4]);threadgroup uint ids[512];
    for(uint i=tid;i<512;i+=128){const uint id=i<count?(blocks<=p.v[4]?i:input[ulong(group.y)*p.v[2]+i]):0xffffffffu;
        ids[i]=id;if(i<count && id>=blocks)atomic_fetch_or_explicit(error,4u,memory_order_relaxed);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=2;k<=512;k*=2)for(uint stride=k/2;stride;stride/=2){
        for(ushort pass=0;pass<2;++pass){
            const uint t=uint(tid)+uint(pass)*128u;
            const uint low=t&(stride-1u);
            const uint i=((t-low)<<1u)+low,j=i+stride;
            const uint idi=ids[i],idj=ids[j];
            if(((i&k)==0u&&idi>idj)||((i&k)!=0u&&idi<idj)){ids[i]=idj;ids[j]=idi;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=tid;i<count;i+=128){if(i&&ids[i]==ids[i-1])atomic_fetch_or_explicit(error,4u,memory_order_relaxed);output[ulong(group.y)*p.v[3]+i]=ids[i];}
}
// A SIMD owns each 128-key partial. Its online softmax retains the existing per-token arithmetic; only the deterministic partial merge reassociates sums.
kernel void qsa_prefill_attention_partial128(device const float* query [[buffer(0)]],device const ushort* keys [[buffer(1)]],
    device const ushort* values [[buffer(2)]],device const uint* ids [[buffer(3)]],device float* partials [[buffer(4)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],uint3 group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    const uint prefix=p.v[1]+group.y+1,blocks=prefix/4,selected=min(blocks,p.v[6]),tokens=selected*4+prefix%4;
    const uint head=group.x,key_head=head/(p.v[2]/p.v[3]),start=group.z*128,end=min(start+128,tokens),width=p.v[3]*p.v[4];
    const ulong out=((ulong(group.y)*p.v[2]+head)*p.v[9]+group.z)*(p.v[4]+2);
    float maximum=-INFINITY,denominator=0,sum[8];for(uint c=0;c<8;++c)sum[c]=0;
    for(uint item=start;item<end;++item){uint token;
        if(item<selected*4){const uint slot=item/4,id=blocks<=p.v[6]?slot:ids[ulong(group.y)*p.v[8]+slot];
            if(id>=blocks || (blocks>p.v[6]&&slot&&id<=ids[ulong(group.y)*p.v[8]+slot-1])){atomic_fetch_or_explicit(error,4u,memory_order_relaxed);return;}
            token=id*4+item%4;
        }else token=blocks*4+item-selected*4;
        const ulong at=ulong(token)*width+key_head*p.v[4];float dot=0;
        const bool compact=p.v[10]!=0;
        for(uint d=lane;d<p.v[4];d+=32)dot+=query[ulong(group.y)*p.v[7]+head*p.v[4]+d]*qpf_bf16(qsa_kv::read(keys,at+d,compact));
        const float score=simd_sum(dot)*rsqrt(float(p.v[4]));if(!isfinite(score)){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const float nm=max(maximum,score),a=exp(maximum-nm),b=exp(score-nm);denominator=denominator*a+b;
        for(uint c=0,d=lane;d<p.v[4];++c,d+=32)sum[c]=sum[c]*a+b*qpf_bf16(qsa_kv::read(values,at+d,compact));maximum=nm;
    }
    if(lane==0){partials[out]=start<tokens?maximum:0;partials[out+1]=denominator;}
    for(uint c=0,d=lane;d<p.v[4];++c,d+=32)qpf_write(partials,out+2+d,sum[c],error);
}
kernel void qsa_prefill_attention_reduce(device const float* partials [[buffer(0)]],device float* output [[buffer(1)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    const uint prefix=p.v[1]+group.y+1,tokens=min(prefix/4,p.v[5])*4+prefix%4,tiles=(tokens+127)/128;
    const ulong base=(ulong(group.y)*p.v[2]+group.x)*p.v[6]*(p.v[3]+2);float maximum=-INFINITY,denominator=0,sum[8];for(uint c=0;c<8;++c)sum[c]=0;
    for(uint tile=0;tile<tiles;++tile){const ulong at=base+ulong(tile)*(p.v[3]+2);const float pm=partials[at],pd=partials[at+1];
        if(!isfinite(pm)||!isfinite(pd)||pd<=0){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const float nm=max(maximum,pm),a=exp(maximum-nm),b=exp(pm-nm);denominator=denominator*a+pd*b;
        for(uint c=0,d=lane;d<p.v[3];++c,d+=32)sum[c]=sum[c]*a+partials[at+2+d]*b;maximum=nm;
    }
    for(uint c=0,d=lane;d<p.v[3];++c,d+=32)qpf_write(output,ulong(group.y)*p.v[7]+group.x*p.v[3]+d,sum[c]/denominator,error);
}
// Compile the lookup out of the ordinary preparation pipelines.
constant uint qpf_reference_mode [[function_constant(0)]];
inline float qpf_reference_gain(float g, uint d, uint pos, constant QsaPrefillParams& p) {
    if (!qpf_reference_mode) return g;
    const uint back = p.v[15] - 1u - pos;
    if (back >= 128u || d >= 64u) return g;
    return (p.v[11u + (back >> 5u)] & (1u << (back & 31u))) ? g * 1.390625f : g;
}
kernel void qsa_prefill_prep_query(device const float* packed [[buffer(0)]],device const float* gains [[buffer(1)]],
    device const float* freq [[buffer(2)]],device float* rotary_query [[buffer(3)]],device float* gate [[buffer(4)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float norm_sh[4][256];
    const uint id=group*4+sg,H=p.v[1],D=p.v[2],width=H*D;if(id>=p.v[0]*H)return;
    const uint row=id/H,h=id%H;float sum=0;
    for(uint d=lane;d<D;d+=32){const uint c=h*D+d,q=p.v[5]?c:h*2*D+d,z=q+(p.v[5]?width:D);
        const float qv=packed[ulong(row)*p.v[6]+q],zv=packed[ulong(row)*p.v[6]+z];
        qpf_write(gate,ulong(row)*p.v[7]+c,zv,error);
        if(!isfinite(qv))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        sum=fma(qv,qv,sum);}
    sum=simd_sum(sum);const float denom=sum/float(D)+as_type<float>(p.v[9]);
    if(!isfinite(sum)||!isfinite(denom)){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
    const float inv=rsqrt(denom);
    for(uint d=lane;d<D;d+=32){const uint c=h*D+d,q=p.v[5]?c:h*2*D+d;
        const float g=qpf_reference_gain(gains[d],d,p.v[4]+row,p);if(!isfinite(g))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        const float nv=(packed[ulong(row)*p.v[6]+q]*inv)*g;
        if(!isfinite(nv))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        norm_sh[sg][d]=nv;}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=lane;d<p.v[3];d+=32){if(!isfinite(freq[d])||freq[d]<=0){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const uint a=p.v[8]?2*d:d,b=a+(p.v[8]?1:p.v[3]);
        const float angle=float(p.v[4]+row)*freq[d],cosine=cos(angle),sine=sin(angle),x=norm_sh[sg][a],y=norm_sh[sg][b];
        qpf_write(rotary_query,ulong(row)*p.v[7]+h*D+a,fma(x,cosine,(-y)*sine),error);
        qpf_write(rotary_query,ulong(row)*p.v[7]+h*D+b,fma(y,cosine,x*sine),error);}
    for(uint d=2*p.v[3]+lane;d<D;d+=32)qpf_write(rotary_query,ulong(row)*p.v[7]+h*D+d,norm_sh[sg][d],error);
}
kernel void qsa_prefill_prep_kv(device const float* key_in [[buffer(0)]],device const float* val_in [[buffer(1)]],
    device const float* gains [[buffer(2)]],device const float* freq [[buffer(3)]],
    device ushort* cache_keys [[buffer(4)]],device ushort* cache_values [[buffer(5)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float norm_sh[4][256];
    const uint id=group*4+sg,H=p.v[1],D=p.v[2];if(id>=p.v[0]*H)return;
    const uint row=id/H,h=id%H;float sum=0;
    for(uint d=lane;d<D;d+=32){const float kv=key_in[ulong(row)*p.v[5]+h*D+d];
        if(!isfinite(kv))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        sum=fma(kv,kv,sum);
        qpf_bf16_write(cache_values,ulong(row)*p.v[7]+h*D+d,val_in[ulong(row)*p.v[6]+h*D+d],error);}
    sum=simd_sum(sum);const float denom=sum/float(D)+as_type<float>(p.v[9]);
    if(!isfinite(sum)||!isfinite(denom)){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
    const float inv=rsqrt(denom);
    for(uint d=lane;d<D;d+=32){const float g=gains[d];if(!isfinite(g))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        const float nv=(key_in[ulong(row)*p.v[5]+h*D+d]*inv)*g;
        if(!isfinite(nv))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        norm_sh[sg][d]=nv;}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=lane;d<p.v[3];d+=32){if(!isfinite(freq[d])||freq[d]<=0){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const uint a=p.v[8]?2*d:d,b=a+(p.v[8]?1:p.v[3]);
        const float angle=float(p.v[4]+row)*freq[d],cosine=cos(angle),sine=sin(angle),x=norm_sh[sg][a],y=norm_sh[sg][b];
        qpf_bf16_write(cache_keys,ulong(row)*p.v[7]+h*D+a,fma(x,cosine,(-y)*sine),error);
        qpf_bf16_write(cache_keys,ulong(row)*p.v[7]+h*D+b,fma(y,cosine,x*sine),error);}
    for(uint d=2*p.v[3]+lane;d<D;d+=32)qpf_bf16_write(cache_keys,ulong(row)*p.v[7]+h*D+d,norm_sh[sg][d],error);
}
// Keep the same dot product, normalisation, rotation and BF16 rounding as
// prep_kv. Two SIMD groups prepare a row and then pack its K and V in parallel.
inline ushort qpf_round_kv(float x, device atomic_uint* error) {
    const uint bits = as_type<uint>(x);
    const ushort rounded = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    if (!isfinite(x) || (rounded & 0x7f80u) == 0x7f80u)
        atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    return rounded;
}
kernel void qsa_prefill_prep_kv_compact(device const float* keys [[buffer(0)]], device const float* values [[buffer(1)]],
    device const float* gains [[buffer(2)]], device const float* freq [[buffer(3)]],
    device ushort* cache_k [[buffer(4)]], device ushort* cache_v [[buffer(5)]],
    constant QsaPrefillParams& p [[buffer(6)]], device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort stage[2][2][512];
    threadgroup float norm[4][256];
    const uint row = 2 * group + sg / 2, head = sg & 1;
    if (row < p.v[0]) {
        device const float* k = keys + ulong(row) * p.v[5] + head * 256;
        device const float* v = values + ulong(row) * p.v[6] + head * 256;
        float sum = 0;
        for (uint d = lane; d < 256; d += 32) {
            sum = fma(k[d], k[d], sum);
            stage[sg / 2][1][head * 256 + d] = qpf_round_kv(v[d], error);
        }
        sum = simd_sum(sum);
        const float denom = sum / 256.0f + as_type<float>(p.v[9]);
        if (!isfinite(sum) || !isfinite(denom)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        const float inv = rsqrt(denom);
        for (uint d = lane; d < 256; d += 32) norm[sg][d] = (k[d] * inv) * qpf_reference_gain(gains[d],d,p.v[4]+row,p);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = lane; d < p.v[3]; d += 32) {
            if (!isfinite(freq[d]) || freq[d] <= 0) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            const uint a = p.v[8] ? 2 * d : d, b = a + (p.v[8] ? 1 : p.v[3]);
            const float angle = float(p.v[4] + row) * freq[d], c = cos(angle), s = sin(angle);
            const float x = norm[sg][a], y = norm[sg][b];
            stage[sg / 2][0][head * 256 + a] = qpf_round_kv(fma(x, c, (-y) * s), error);
            stage[sg / 2][0][head * 256 + b] = qpf_round_kv(fma(y, c, x * s), error);
        }
        for (uint d = 2 * p.v[3] + lane; d < 256; d += 32)
            stage[sg / 2][0][head * 256 + d] = qpf_round_kv(norm[sg][d], error);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= p.v[0]) return;
    ushort data[16];
    for (uint i = 0; i < 16; ++i) data[i] = stage[sg / 2][head][lane * 16 + i];
    qsa_kv::pack(data, (head ? cache_v : cache_k) + ulong(row) * 400ul, error, lane);
}
kernel void qsa_prefill_prep_index_query(device const float* input [[buffer(0)]],device const float* gains [[buffer(1)]],
    device const float* freq [[buffer(2)]],device float* output [[buffer(3)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float norm_sh[4][256];
    const uint id=group*4+sg,H=p.v[1],D=p.v[2];if(id>=p.v[0]*H)return;
    const uint row=id/H,h=id%H;float sum=0;
    for(uint d=lane;d<D;d+=32){const float v=input[ulong(row)*p.v[5]+h*D+d];
        if(!isfinite(v))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        sum=fma(v,v,sum);}
    sum=simd_sum(sum);const float denom=sum/float(D)+as_type<float>(p.v[8]);
    if(!isfinite(sum)||!isfinite(denom)){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
    const float inv=rsqrt(denom);
    for(uint d=lane;d<D;d+=32){const float g=qpf_reference_gain(gains[d],d,p.v[4]+row,p);if(!isfinite(g))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        const float nv=(input[ulong(row)*p.v[5]+h*D+d]*inv)*g;
        if(!isfinite(nv))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        norm_sh[sg][d]=nv;}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=lane;d<p.v[3];d+=32){if(!isfinite(freq[d])||freq[d]<=0){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const uint a=p.v[7]?2*d:d,b=a+(p.v[7]?1:p.v[3]);
        const float angle=float(p.v[4]+row)*freq[d],cosine=cos(angle),sine=sin(angle),x=norm_sh[sg][a],y=norm_sh[sg][b];
        qpf_write(output,ulong(row)*p.v[6]+h*D+a,fma(x,cosine,(-y)*sine),error);
        qpf_write(output,ulong(row)*p.v[6]+h*D+b,fma(y,cosine,x*sine),error);}
    for(uint d=2*p.v[3]+lane;d<D;d+=32)qpf_write(output,ulong(row)*p.v[6]+h*D+d,norm_sh[sg][d],error);
}
kernel void qsa_prefill_prep_index_pool(device const float* raw [[buffer(0)]],device const float* accepted [[buffer(1)]],
    device const float* gains [[buffer(2)]],device const float* freq [[buffer(3)]],
    device ushort* cache_index_keys [[buffer(4)]],device float* next [[buffer(5)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float norm_sh[4][256];
    const uint grp=group*4+sg,D=p.v[1],first=p.v[2]/4;if(grp>p.v[4])return;
    if(grp==p.v[4] && (p.v[2]+p.v[0])%4==0){for(uint d=lane;d<D;d+=32)qpf_write(next,d,0.0f,error);return;}
    const uint start=max(p.v[2],(first+grp)*4),end=min(p.v[2]+p.v[0],(first+grp+1)*4);
    if(grp==p.v[4]){
        for(uint d=lane;d<D;d+=32){float acc=grp==0?accepted[d]:0.0f;
            for(uint tok=start;tok<end;++tok)acc=acc+raw[ulong(tok-p.v[2])*p.v[3]+d];
            qpf_write(next,d,acc,error);}
        return;
    }
    float sum_sq=0;
    for(uint d=lane;d<D;d+=32){float acc=grp==0?accepted[d]:0.0f;
            for(uint tok=start;tok<end;++tok)acc=acc+raw[ulong(tok-p.v[2])*p.v[3]+d];
            const float pv=acc/4.0f;if(!isfinite(pv))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
            norm_sh[sg][d]=pv;sum_sq=fma(pv,pv,sum_sq);}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    sum_sq=simd_sum(sum_sq);const float denom=sum_sq/float(D)+as_type<float>(p.v[7]);
    if(!isfinite(sum_sq)||!isfinite(denom)){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
    const float inv=rsqrt(denom);
    for(uint d=lane;d<D;d+=32){const float g=qpf_reference_gain(gains[d],d,end-1u,p);if(!isfinite(g))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        const float nv=(norm_sh[sg][d]*inv)*g;if(!isfinite(nv))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
        norm_sh[sg][d]=nv;}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=lane;d<p.v[5];d+=32){if(!isfinite(freq[d])||freq[d]<=0){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const uint a=p.v[6]?2*d:d,b=a+(p.v[6]?1:p.v[5]);
        const float angle=float(first*4+grp*4)*freq[d],cosine=cos(angle),sine=sin(angle),x=norm_sh[sg][a],y=norm_sh[sg][b];
        qpf_bf16_write(cache_index_keys,ulong(grp)*D+a,fma(x,cosine,(-y)*sine),error);
        qpf_bf16_write(cache_index_keys,ulong(grp)*D+b,fma(y,cosine,x*sine),error);}
    for(uint d=2*p.v[5]+lane;d<D;d+=32)qpf_bf16_write(cache_index_keys,ulong(grp)*D+d,norm_sh[sg][d],error);
}
kernel void qsa_prefill_verify_index_pool(device const float* raw [[buffer(0)]],device const float* accepted [[buffer(1)]],
    device float* pooled [[buffer(2)]],device float* prefix_sums [[buffer(3)]],device float* next [[buffer(4)]],
    constant QsaPrefillParams& p [[buffer(6)]],device atomic_uint* error [[buffer(7)]],uint c [[thread_position_in_grid]]) {
    if(c>=p.v[1])return;
    float acc=accepted[c];uint pool_idx=0;
    for(uint t=0;t<p.v[0];++t) {
        const float value=acc+raw[ulong(t)*p.v[3]+c];
        if(!isfinite(value)){atomic_fetch_or_explicit(error,1u,memory_order_relaxed);return;}
        const bool complete=((p.v[2]+t+1u)%4u==0u);
        acc=complete?0.0f:value;
        if(t+1u<p.v[0])prefix_sums[ulong(t)*p.v[1]+c]=acc;
        else next[c]=acc;
        if(complete){pooled[ulong(pool_idx)*p.v[4]+c]=value/4.0f;++pool_idx;}
    }
}

struct QsaVerifyPrepAllArgs {
    uint steps;
    uint base;
    uint query_heads;
    uint kv_heads;
    uint head_width;
    uint index_heads;
    uint index_width;
    uint pairs;
    uint packing;
    uint rotary_pairs;
    uint pool_count;
    uint first_pool;
    float rms_epsilon;
    uint q_groups;
    uint kv_groups;
    uint iq_groups;
};
static_assert(sizeof(QsaVerifyPrepAllArgs) == 64, "QsaVerifyPrepAllArgs ABI");

// Single-dispatch 0-ULP fusion of prep_query + prep_kv + prep_index_query + verify_index_pool
// + pooled index-key RMS + RoPE + BF16 cache store for Qwen4 verification batches (2..16 tokens).
kernel void verify_fused_qsa_prep_qwen4(
    device const float* packed [[buffer(0)]],
    device const float* raw_key [[buffer(1)]],
    device const float* raw_value [[buffer(2)]],
    device const float* raw_index_query [[buffer(3)]],
    device const float* raw_index_key [[buffer(4)]],
    device const float* accepted_sum [[buffer(5)]],
    device const float* freq [[buffer(6)]],
    device atomic_uint* error [[buffer(7)]],
    device const float* q_gains [[buffer(8)]],
    device const float* k_gains [[buffer(9)]],
    device const float* iq_gains [[buffer(10)]],
    device const float* ik_gains [[buffer(11)]],
    device float* rotary_query [[buffer(12)]],
    device float* gate [[buffer(13)]],
    device ushort* cache_keys [[buffer(14)]],
    device ushort* cache_values [[buffer(15)]],
    device float* rotary_index_query [[buffer(16)]],
    device float* prefix_sums [[buffer(17)]],
    device float* next_sum [[buffer(18)]],
    device float* pooled [[buffer(19)]],
    device ushort* cache_index_keys [[buffer(20)]],
    constant QsaVerifyPrepAllArgs& a [[buffer(21)]],
    uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float norm_sh[4][256];
    threadgroup uint pool_abort;

    if (group < a.q_groups) {
        const uint H = a.query_heads, D = a.head_width, width = H * D;
        const uint id = group * 4u + uint(sg);
        if (id >= a.steps * H) return;
        const uint row = id / H, h = id % H;
        const uint in_stride = 2u * width, out_stride = width;
        float sum = 0.0f;
        for (uint d = uint(lane); d < D; d += 32u) {
            const uint c = h * D + d;
            const uint q = a.packing ? c : (h * 2u * D + d);
            const uint z = q + (a.packing ? width : D);
            const float qv = packed[ulong(row) * in_stride + q];
            const float zv = packed[ulong(row) * in_stride + z];
            qpf_write(gate, ulong(row) * out_stride + c, zv, error);
            if (!isfinite(qv)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            sum = fma(qv, qv, sum);
        }
        sum = simd_sum(sum);
        const float denom = sum / float(D) + a.rms_epsilon;
        if (!isfinite(sum) || !isfinite(denom)) {
            atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const float inv = rsqrt(denom);
        for (uint d = uint(lane); d < D; d += 32u) {
            const uint q = a.packing ? (h * D + d) : (h * 2u * D + d);
            const float g = q_gains[d];
            if (!isfinite(g)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            const float nv = (packed[ulong(row) * in_stride + q] * inv) * g;
            if (!isfinite(nv)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            norm_sh[sg][d] = nv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = uint(lane); d < a.pairs; d += 32u) {
            if (!isfinite(freq[d]) || freq[d] <= 0.0f) {
                atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                return;
            }
            const uint ia = a.rotary_pairs ? 2u * d : d;
            const uint ib = ia + (a.rotary_pairs ? 1u : a.pairs);
            const float angle = float(a.base + row) * freq[d], cosine = cos(angle), sine = sin(angle);
            const float x = norm_sh[sg][ia], y = norm_sh[sg][ib];
            qpf_write(rotary_query, ulong(row) * out_stride + h * D + ia, fma(x, cosine, (-y) * sine), error);
            qpf_write(rotary_query, ulong(row) * out_stride + h * D + ib, fma(y, cosine, x * sine), error);
        }
        for (uint d = 2u * a.pairs + uint(lane); d < D; d += 32u) {
            qpf_write(rotary_query, ulong(row) * out_stride + h * D + d, norm_sh[sg][d], error);
        }
        return;
    }

    const uint g_kv = group - a.q_groups;
    if (g_kv < a.kv_groups) {
        const uint H = a.kv_heads, D = a.head_width, k_stride = H * D;
        const uint id = g_kv * 4u + uint(sg);
        if (id >= a.steps * H) return;
        const uint row = id / H, h = id % H;
        float sum = 0.0f;
        for (uint d = uint(lane); d < D; d += 32u) {
            const float kv = raw_key[ulong(row) * k_stride + h * D + d];
            if (!isfinite(kv)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            sum = fma(kv, kv, sum);
            qpf_bf16_write(cache_values, ulong(row) * k_stride + h * D + d, raw_value[ulong(row) * k_stride + h * D + d], error);
        }
        sum = simd_sum(sum);
        const float denom = sum / float(D) + a.rms_epsilon;
        if (!isfinite(sum) || !isfinite(denom)) {
            atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const float inv = rsqrt(denom);
        for (uint d = uint(lane); d < D; d += 32u) {
            const float g = k_gains[d];
            if (!isfinite(g)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            const float nv = (raw_key[ulong(row) * k_stride + h * D + d] * inv) * g;
            if (!isfinite(nv)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            norm_sh[sg][d] = nv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = uint(lane); d < a.pairs; d += 32u) {
            if (!isfinite(freq[d]) || freq[d] <= 0.0f) {
                atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                return;
            }
            const uint ia = a.rotary_pairs ? 2u * d : d;
            const uint ib = ia + (a.rotary_pairs ? 1u : a.pairs);
            const float angle = float(a.base + row) * freq[d], cosine = cos(angle), sine = sin(angle);
            const float x = norm_sh[sg][ia], y = norm_sh[sg][ib];
            qpf_bf16_write(cache_keys, ulong(row) * k_stride + h * D + ia, fma(x, cosine, (-y) * sine), error);
            qpf_bf16_write(cache_keys, ulong(row) * k_stride + h * D + ib, fma(y, cosine, x * sine), error);
        }
        for (uint d = 2u * a.pairs + uint(lane); d < D; d += 32u) {
            qpf_bf16_write(cache_keys, ulong(row) * k_stride + h * D + d, norm_sh[sg][d], error);
        }
        return;
    }

    const uint g_iq = g_kv - a.kv_groups;
    if (g_iq < a.iq_groups) {
        const uint H = a.index_heads, D = a.index_width, iq_stride = H * D;
        const uint id = g_iq * 4u + uint(sg);
        if (id >= a.steps * H) return;
        const uint row = id / H, h = id % H;
        float sum = 0.0f;
        for (uint d = uint(lane); d < D; d += 32u) {
            const float v = raw_index_query[ulong(row) * iq_stride + h * D + d];
            if (!isfinite(v)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            sum = fma(v, v, sum);
        }
        sum = simd_sum(sum);
        const float denom = sum / float(D) + a.rms_epsilon;
        if (!isfinite(sum) || !isfinite(denom)) {
            atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const float inv = rsqrt(denom);
        for (uint d = uint(lane); d < D; d += 32u) {
            const float g = iq_gains[d];
            if (!isfinite(g)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            const float nv = (raw_index_query[ulong(row) * iq_stride + h * D + d] * inv) * g;
            if (!isfinite(nv)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            norm_sh[sg][d] = nv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = uint(lane); d < a.pairs; d += 32u) {
            if (!isfinite(freq[d]) || freq[d] <= 0.0f) {
                atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                return;
            }
            const uint ia = a.rotary_pairs ? 2u * d : d;
            const uint ib = ia + (a.rotary_pairs ? 1u : a.pairs);
            const float angle = float(a.base + row) * freq[d], cosine = cos(angle), sine = sin(angle);
            const float x = norm_sh[sg][ia], y = norm_sh[sg][ib];
            qpf_write(rotary_index_query, ulong(row) * iq_stride + h * D + ia, fma(x, cosine, (-y) * sine), error);
            qpf_write(rotary_index_query, ulong(row) * iq_stride + h * D + ib, fma(y, cosine, x * sine), error);
        }
        for (uint d = 2u * a.pairs + uint(lane); d < D; d += 32u) {
            qpf_write(rotary_index_query, ulong(row) * iq_stride + h * D + d, norm_sh[sg][d], error);
        }
        return;
    }

    if (g_iq > a.iq_groups) return;
    if (tid == 0u) pool_abort = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ik = a.index_width;
    if (uint(tid) < ik) {
        const uint c = uint(tid);
        float acc = accepted_sum[c];
        uint pool_idx = 0u;
        for (uint t = 0u; t < a.steps; ++t) {
            const float value = acc + raw_index_key[ulong(t) * ik + c];
            if (!isfinite(value)) {
                atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
                pool_abort = 1u;
                break;
            }
            const bool complete = ((a.base + t + 1u) % 4u == 0u);
            acc = complete ? 0.0f : value;
            if (t + 1u < a.steps) prefix_sums[ulong(t) * ik + c] = acc;
            else next_sum[c] = acc;
            if (complete) {
                const float pv = value / 4.0f;
                pooled[ulong(pool_idx) * ik + c] = pv;
                norm_sh[pool_idx][c] = pv;
                ++pool_idx;
            }
        }
    }
    if (a.pool_count == 0u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pool_abort != 0u || uint(sg) >= a.pool_count) return;

    uint bad = 0u;
    float sum_sq = 0.0f;
    for (uint d = uint(lane); d < ik; d += 32u) {
        const float pv = norm_sh[sg][d];
        if (!isfinite(pv)) bad = 1u;
        sum_sq = fma(pv, pv, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    const float denom = sum_sq / float(ik) + a.rms_epsilon;
    if (simd_or(bad) || !isfinite(sum_sq) || !isfinite(denom)) {
        if (!lane) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const float inv = rsqrt(denom);
    for (uint d = uint(lane); d < ik; d += 32u) {
        const float g = ik_gains[d];
        if (!isfinite(g)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        const float nv = (norm_sh[sg][d] * inv) * g;
        if (!isfinite(nv)) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        norm_sh[sg][d] = nv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = uint(lane); d < a.pairs; d += 32u) {
        if (!isfinite(freq[d]) || freq[d] <= 0.0f) {
            atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        const uint ia = a.rotary_pairs ? 2u * d : d;
        const uint ib = ia + (a.rotary_pairs ? 1u : a.pairs);
        const float angle = float(a.first_pool * 4u + uint(sg) * 4u) * freq[d], cosine = cos(angle), sine = sin(angle);
        const float x = norm_sh[sg][ia], y = norm_sh[sg][ib];
        qpf_bf16_write(cache_index_keys, ulong(sg) * ik + ia, fma(x, cosine, (-y) * sine), error);
        qpf_bf16_write(cache_index_keys, ulong(sg) * ik + ib, fma(y, cosine, x * sine), error);
    }
    for (uint d = 2u * a.pairs + uint(lane); d < ik; d += 32u) {
        qpf_bf16_write(cache_index_keys, ulong(sg) * ik + d, norm_sh[sg][d], error);
    }
}
