/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include <metal_stdlib>
using namespace metal;

// The CS64 algebra follows delta-net-base.cpp at llama.cpp6050b467. No external graph/runtime is used. Native persistent state stays [head,key,value].
// The fused recurrence follows the bounded Gated Delta Net equations. All staging, state, projections and accumulators here are FP32.
struct GdnChunkParams {
    uint rows, columns, outputs, heads;
    uint key_heads, key_width, value_width, mode;
    uint offset, count, l2_mode, reserved;
    ulong input_stride, output_stride, auxiliary_stride, gate_stride;
    float query_scale, l2_epsilon, rms_epsilon, reserved_float;
};
static_assert(sizeof(GdnChunkParams)==96, "GDN chunk ABI");
inline float sigmoid_gdn(float x){if(x>=0)return 1.0f/(1.0f+exp(-x));const float z=exp(x);return z/(1.0f+z);}
inline float softplus_gdn(float x){const float z=exp(-abs(x)),s=1.0f+z;return max(x,0.0f)+(s==1.0f?z:log(s)*(z/(s-1.0f)));}
inline void bad_gdn(device atomic_uint* e){atomic_fetch_or_explicit(e,1u,memory_order_relaxed);}
inline uint nonfin_gdn(float x){return (as_type<uint>(x)&0x7f800000u)==0x7f800000u?1u:0u;}
inline void put_gdn(device float* p,ulong i,float x,device atomic_uint* e){if(!isfinite(x))bad_gdn(e);p[i]=x;}
inline float checked_gdn(float x,device atomic_uint* e){if(!isfinite(x))bad_gdn(e);return x;}
inline device const float* grow(device const float* p,uint row,ulong stride){return (device const float*)((device const char*)p+ulong(row)*stride);}
inline device float* grow(device float* p,uint row,ulong stride){return (device float*)((device char*)p+ulong(row)*stride);}

// The default projection retains four input rows per SIMD group and the NAX candidate handles eight.
kernel void gdn_chunk_f32(device const float* w[[buffer(0)]],device const float* x[[buffer(1)]],device float* y[[buffer(2)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint2 g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint out=g.x*4+sg,first=g.y*4;if(out>=p.outputs)return;float sums[4]={0,0,0,0};
    for(uint k=lane;k<p.columns;k+=32){const float weight=checked_gdn(w[ulong(out)*p.columns+k],e);for(uint j=0;j<4;++j)if(first+j<p.rows)sums[j]+=weight*checked_gdn(grow(x,first+j,p.input_stride)[k],e);}
    for(uint j=0;j<4;++j){const float sum=simd_sum(sums[j]);if(!lane && first+j<p.rows)put_gdn(grow(y,first+j,p.output_stride),out,sum,e);}
}
kernel void gdn_chunk_f32_nax(device const float* w[[buffer(0)]],device const float* x[[buffer(1)]],device float* y[[buffer(2)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint2 g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint out=g.x*4+sg,first=g.y*8;if(out>=p.outputs)return;float sums[8]={0,0,0,0,0,0,0,0};uint bad=0u;
    device const float* wr=w+ulong(out)*p.columns;
    if(first+7<p.rows){
        device const float* x0=grow(x,first,p.input_stride),*x1=grow(x,first+1,p.input_stride),*x2=grow(x,first+2,p.input_stride),*x3=grow(x,first+3,p.input_stride);
        device const float* x4=grow(x,first+4,p.input_stride),*x5=grow(x,first+5,p.input_stride),*x6=grow(x,first+6,p.input_stride),*x7=grow(x,first+7,p.input_stride);
        for(uint k=lane;k<p.columns;k+=32){
            const float weight=wr[k],v0=x0[k],v1=x1[k],v2=x2[k],v3=x3[k],v4=x4[k],v5=x5[k],v6=x6[k],v7=x7[k];
            bad|=nonfin_gdn(weight)|nonfin_gdn(v0)|nonfin_gdn(v1)|nonfin_gdn(v2)|nonfin_gdn(v3)|nonfin_gdn(v4)|nonfin_gdn(v5)|nonfin_gdn(v6)|nonfin_gdn(v7);
            sums[0]+=weight*v0;sums[1]+=weight*v1;sums[2]+=weight*v2;sums[3]+=weight*v3;
            sums[4]+=weight*v4;sums[5]+=weight*v5;sums[6]+=weight*v6;sums[7]+=weight*v7;
        }
    }else{
        const uint rem=p.rows>first?p.rows-first:0u;
        for(uint k=lane;k<p.columns;k+=32){
            const float weight=wr[k];bad|=nonfin_gdn(weight);
            #pragma unroll
            for(uint j=0;j<8;++j)if(j<rem){const float vj=grow(x,first+j,p.input_stride)[k];bad|=nonfin_gdn(vj);sums[j]+=weight*vj;}
        }
    }
    #pragma unroll
    for(uint j=0;j<8;++j){const float sum=simd_sum(sums[j]);if(!lane && first+j<p.rows){bad|=nonfin_gdn(sum);grow(y,first+j,p.output_stride)[out]=sum;}}
    if(bad)bad_gdn(e);
}
kernel void gdn_chunk_conv(device const float* history[[buffer(0)]],device const float* x[[buffer(1)]],device const float* w[[buffer(2)]],device float* next[[buffer(3)]],device float* y[[buffer(4)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint id[[thread_position_in_grid]]){
    if(id>=p.rows*p.columns)return;const uint t=id/p.columns,c=id%p.columns;float a[4];
    for(uint j=0;j<4;++j){const uint time=t+j;a[j]=checked_gdn(time<3?history[ulong(time)*p.columns+c]:grow(x,time-3,p.input_stride)[c],e);}
    float result=a[3]*checked_gdn(w[4*c+3],e);for(uint j=0;j<3;++j)result+=a[j]*checked_gdn(w[4*c+j],e);
    put_gdn(grow(y,t,p.output_stride),c,result,e);
    if(!t)for(uint j=0;j<3;++j){const uint time=p.rows+j;put_gdn(next,ulong(j)*p.columns+c,checked_gdn(time<3?history[ulong(time)*p.columns+c]:grow(x,time-3,p.input_stride)[c],e),e);}
}
kernel void gdn_chunk_prepare(device const float* x[[buffer(0)]],device float* q[[buffer(1)]],device float* k[[buffer(2)]],device float* v[[buffer(3)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint id=g*4+sg;if(id>=p.rows*p.heads)return;const uint t=id/p.heads,h=id%p.heads,block=p.key_heads*128,base=(h%p.key_heads)*128;const auto row=grow(x,t,p.input_stride);float qs=0,ks=0;
    for(uint j=lane;j<128;j+=32){const float qv=checked_gdn(row[base+j],e),kv=checked_gdn(row[block+base+j],e);qs+=qv*qv;ks+=kv*kv;}
    qs=simd_sum(qs);ks=simd_sum(ks);const float qd=p.l2_mode?max(qs,p.l2_epsilon):qs+p.l2_epsilon,kd=p.l2_mode?max(ks,p.l2_epsilon):ks+p.l2_epsilon;
    if(!isfinite(qs)||!isfinite(ks)||!isfinite(qd)||!isfinite(kd)){bad_gdn(e);return;}const float qi=rsqrt(qd),ki=rsqrt(kd);
    for(uint j=lane;j<128;j+=32){put_gdn(grow(q,t,p.output_stride),h*128+j,(row[base+j]*qi)*p.query_scale,e);put_gdn(grow(k,t,p.output_stride),h*128+j,row[block+base+j]*ki,e);}
    for(uint j=lane;j<p.value_width;j+=32)put_gdn(grow(v,t,p.auxiliary_stride),h*p.value_width+j,checked_gdn(row[2*block+h*p.value_width+j],e),e);
}
kernel void gdn_chunk_gates(device const float* alpha[[buffer(0)]],device const float* beta_logits[[buffer(1)]],device const float* rate[[buffer(2)]],device const float* bias[[buffer(3)]],device float* logg[[buffer(4)]],device float* beta[[buffer(5)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint id[[thread_position_in_grid]]){
    if(id>=p.rows*p.heads)return;const uint t=id/p.heads,h=id%p.heads;const float a=checked_gdn(grow(alpha,t,p.gate_stride)[h],e),b=checked_gdn(grow(beta_logits,t,p.gate_stride)[h],e),r=checked_gdn(rate[h],e),d=checked_gdn(bias[h],e),sum=a+d;
    if(r>0||!isfinite(sum)){bad_gdn(e);return;}put_gdn(grow(logg,t,p.gate_stride),h,r*softplus_gdn(sum),e);put_gdn(grow(beta,t,p.gate_stride),h,sigmoid_gdn(b),e);
}
struct GdnFusedStage4 {
    float4 k[4][32];
    float4 q[4][32];
};
static_assert(sizeof(GdnFusedStage4) == 4096, "GdnFusedStage4 exact 4 KiB 8-TG/core occupancy budget");

inline ushort round_clean_bf16_gdn(float v, thread uint& bad) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) { bad |= 1u; return 0u; }
    const ushort rounded = ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
    if ((rounded & 0x7f80u) == 0x7f80u) { bad |= 1u; return 0u; }
    return rounded;
}

// Four value columns per SIMD group (sixteen per threadgroup) within each head. Token order is serial inside this fused kernel. There is no per-token state tape.
static inline void gdn_chunk_fused_body(device const float* accepted,device const float* q,device const float* k,device const float* v,device const float* logg,device const float* beta,device float* next,device float* y,GdnChunkParams p,device atomic_uint* e,uint g,ushort sg,ushort lane,threadgroup GdnFusedStage4& stg,device float* checkpoint=nullptr){
    constexpr uint C=4u;
    if(!p.value_width)return;
    const uint tiles_per_head=(p.value_width+C-1u)/C;
    const uint sg_tile=g*4u+uint(sg);
    const bool invalid_mode=(p.mode>1||((p.mode!=0)&&(!p.key_heads||(p.heads%p.key_heads)!=0)));
    if(p.value_width==128u && p.rows>=8u && !invalid_mode){
        if(g*4u>=p.heads*32u)return;
        const uint h=sg_tile>>5u;
        const uint col0=(sg_tile&31u)*C;
        const uint qk_h=p.mode?(h%p.key_heads):h;
        const uint qk_off=qk_h*128u+uint(lane)*4u;
        const uint v_base=h*128u+col0;
        const uint key_lane=uint(lane)&7u;
        const uint val_lane=uint(lane)>>3u;
        const uint k4_idx=key_lane*4u;
        const uint my_col=col0+val_lane;

        uint bad=0u;
        float4 state4[4];
        #pragma unroll
        for(uint j=0;j<4;++j){
            const ulong r0=ulong(h)*128ul+ulong(key_lane)*16ul+ulong(j)*4ul;
            const float4 sv(
                accepted[(r0+0ul)*128ul+my_col],
                accepted[(r0+1ul)*128ul+my_col],
                accepted[(r0+2ul)*128ul+my_col],
                accepted[(r0+3ul)*128ul+my_col]);
            bad|=nonfin_gdn(sv.x)|nonfin_gdn(sv.y)|nonfin_gdn(sv.z)|nonfin_gdn(sv.w);
            state4[j]=sv;
        }

        const uint vec_rows=p.rows&~3u;
        for(uint t0=0u;t0<vec_rows;t0+=4u){
            const uint ts=t0+uint(sg);
            float4 my_vc4(0.0f);
            float2 my_ab(0.0f);
            uint my_gbad=0u;
            if(lane<4u){
                const uint tl=t0+uint(lane);
                my_vc4=float4(*reinterpret_cast<device const packed_float4*>(grow(v,tl,p.auxiliary_stride)+v_base));
                const float exp_l=grow(logg,tl,p.gate_stride)[h];
                const float b_l=grow(beta,tl,p.gate_stride)[h];
                my_gbad=(nonfin_gdn(exp_l)||nonfin_gdn(b_l)||exp_l>0.0f||b_l<0.0f||b_l>1.0f)?1u:0u;
                my_ab=my_gbad?float2(0.0f):float2(exp(exp_l),b_l);
            }
            const float4 k_load=float4(*reinterpret_cast<device const packed_float4*>(grow(k,ts,p.input_stride)+qk_off));
            const float4 q_load=float4(*reinterpret_cast<device const packed_float4*>(grow(q,ts,p.input_stride)+qk_off));
            bad|=nonfin_gdn(k_load.x)|nonfin_gdn(k_load.y)|nonfin_gdn(k_load.z)|nonfin_gdn(k_load.w)|
                 nonfin_gdn(q_load.x)|nonfin_gdn(q_load.y)|nonfin_gdn(q_load.z)|nonfin_gdn(q_load.w);
            stg.k[sg][lane]=k_load;
            stg.q[sg][lane]=q_load;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(disable)
            for(ushort s=0u;s<4u;++s){
                if(simd_broadcast(my_gbad,s)){
                    if(!lane)bad_gdn(e);
                    return;
                }
                const float2 ab=simd_broadcast(my_ab,s);
                const float a=ab.x,b=ab.y;
                const float4 vc4=simd_broadcast(my_vc4,s);
                bad|=nonfin_gdn(vc4.x)|nonfin_gdn(vc4.y)|nonfin_gdn(vc4.z)|nonfin_gdn(vc4.w);
                const float vc=(val_lane<2u)?(val_lane==0u?vc4.x:vc4.y):(val_lane==2u?vc4.z:vc4.w);

                const float4 kv0=stg.k[s][k4_idx+0u];
                const float4 kv1=stg.k[s][k4_idx+1u];
                const float4 kv2=stg.k[s][k4_idx+2u];
                const float4 kv3=stg.k[s][k4_idx+3u];

                state4[0]*=a;
                state4[1]*=a;
                state4[2]*=a;
                state4[3]*=a;
                float pred=(dot(state4[0],kv0)+dot(state4[1],kv1))+(dot(state4[2],kv2)+dot(state4[3],kv3));
                pred+=simd_shuffle_xor(pred,1u);
                pred+=simd_shuffle_xor(pred,2u);
                pred+=simd_shuffle_xor(pred,4u);

                const float delta=(vc-pred)*b;
                state4[0]+=kv0*delta;
                state4[1]+=kv1*delta;
                state4[2]+=kv2*delta;
                state4[3]+=kv3*delta;

                const float4 qv0=stg.q[s][k4_idx+0u];
                const float4 qv1=stg.q[s][k4_idx+1u];
                const float4 qv2=stg.q[s][k4_idx+2u];
                const float4 qv3=stg.q[s][k4_idx+3u];
                float out=(dot(state4[0],qv0)+dot(state4[1],qv1))+(dot(state4[2],qv2)+dot(state4[3],qv3));
                out+=simd_shuffle_xor(out,1u);
                out+=simd_shuffle_xor(out,2u);
                out+=simd_shuffle_xor(out,4u);

                const float oy=simd_shuffle(out,8u);
                const float oz=simd_shuffle(out,16u);
                const float ow=simd_shuffle(out,24u);
                if(!lane){
                    const float4 out4(out,oy,oz,ow);
                    bad|=nonfin_gdn(out4.x)|nonfin_gdn(out4.y)|nonfin_gdn(out4.z)|nonfin_gdn(out4.w);
                    *reinterpret_cast<device packed_float4*>(grow(y,t0+s,p.output_stride)+v_base)=packed_float4(out4);
                }
            }
            if(t0+4u<vec_rows){
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for(uint t=vec_rows;t<p.rows;++t){
            const float exp_cur=grow(logg,t,p.gate_stride)[h],b=grow(beta,t,p.gate_stride)[h];
            if(nonfin_gdn(exp_cur)||nonfin_gdn(b)||exp_cur>0.0f||b<0.0f||b>1.0f){bad_gdn(e);return;}
            const float a=exp(exp_cur);
            const float4 vc4=float4(*reinterpret_cast<device const packed_float4*>(grow(v,t,p.auxiliary_stride)+v_base));
            bad|=nonfin_gdn(vc4.x)|nonfin_gdn(vc4.y)|nonfin_gdn(vc4.z)|nonfin_gdn(vc4.w);
            const float vc=(val_lane<2u)?(val_lane==0u?vc4.x:vc4.y):(val_lane==2u?vc4.z:vc4.w);
            device const float* k_row=grow(k,t,p.input_stride)+qk_h*128u+k4_idx*4u;
            device const float* q_row=grow(q,t,p.input_stride)+qk_h*128u+k4_idx*4u;
            const float4 kv0=float4(*reinterpret_cast<device const packed_float4*>(k_row+0u));
            const float4 kv1=float4(*reinterpret_cast<device const packed_float4*>(k_row+4u));
            const float4 kv2=float4(*reinterpret_cast<device const packed_float4*>(k_row+8u));
            const float4 kv3=float4(*reinterpret_cast<device const packed_float4*>(k_row+12u));
            const float4 qv0=float4(*reinterpret_cast<device const packed_float4*>(q_row+0u));
            const float4 qv1=float4(*reinterpret_cast<device const packed_float4*>(q_row+4u));
            const float4 qv2=float4(*reinterpret_cast<device const packed_float4*>(q_row+8u));
            const float4 qv3=float4(*reinterpret_cast<device const packed_float4*>(q_row+12u));
            bad|=nonfin_gdn(kv0.x)|nonfin_gdn(kv0.y)|nonfin_gdn(kv0.z)|nonfin_gdn(kv0.w)|
                 nonfin_gdn(kv1.x)|nonfin_gdn(kv1.y)|nonfin_gdn(kv1.z)|nonfin_gdn(kv1.w)|
                 nonfin_gdn(kv2.x)|nonfin_gdn(kv2.y)|nonfin_gdn(kv2.z)|nonfin_gdn(kv2.w)|
                 nonfin_gdn(kv3.x)|nonfin_gdn(kv3.y)|nonfin_gdn(kv3.z)|nonfin_gdn(kv3.w)|
                 nonfin_gdn(qv0.x)|nonfin_gdn(qv0.y)|nonfin_gdn(qv0.z)|nonfin_gdn(qv0.w)|
                 nonfin_gdn(qv1.x)|nonfin_gdn(qv1.y)|nonfin_gdn(qv1.z)|nonfin_gdn(qv1.w)|
                 nonfin_gdn(qv2.x)|nonfin_gdn(qv2.y)|nonfin_gdn(qv2.z)|nonfin_gdn(qv2.w)|
                 nonfin_gdn(qv3.x)|nonfin_gdn(qv3.y)|nonfin_gdn(qv3.z)|nonfin_gdn(qv3.w);
            state4[0]*=a;state4[1]*=a;state4[2]*=a;state4[3]*=a;
            float pred=(dot(state4[0],kv0)+dot(state4[1],kv1))+(dot(state4[2],kv2)+dot(state4[3],kv3));
            pred+=simd_shuffle_xor(pred,1u);pred+=simd_shuffle_xor(pred,2u);pred+=simd_shuffle_xor(pred,4u);
            const float delta=(vc-pred)*b;
            state4[0]+=kv0*delta;state4[1]+=kv1*delta;state4[2]+=kv2*delta;state4[3]+=kv3*delta;
            bad|=nonfin_gdn(state4[0].x)|nonfin_gdn(state4[0].y)|nonfin_gdn(state4[0].z)|nonfin_gdn(state4[0].w)|
                 nonfin_gdn(state4[1].x)|nonfin_gdn(state4[1].y)|nonfin_gdn(state4[1].z)|nonfin_gdn(state4[1].w)|
                 nonfin_gdn(state4[2].x)|nonfin_gdn(state4[2].y)|nonfin_gdn(state4[2].z)|nonfin_gdn(state4[2].w)|
                 nonfin_gdn(state4[3].x)|nonfin_gdn(state4[3].y)|nonfin_gdn(state4[3].z)|nonfin_gdn(state4[3].w);
            float out=(dot(state4[0],qv0)+dot(state4[1],qv1))+(dot(state4[2],qv2)+dot(state4[3],qv3));
            out+=simd_shuffle_xor(out,1u);out+=simd_shuffle_xor(out,2u);out+=simd_shuffle_xor(out,4u);
            const float oy=simd_shuffle(out,8u),oz=simd_shuffle(out,16u),ow=simd_shuffle(out,24u);
            if(!lane){
                const float4 out4(out,oy,oz,ow);
                bad|=nonfin_gdn(out4.x)|nonfin_gdn(out4.y)|nonfin_gdn(out4.z)|nonfin_gdn(out4.w);
                *reinterpret_cast<device packed_float4*>(grow(y,t,p.output_stride)+v_base)=packed_float4(out4);
            }
        }
        #pragma unroll
        for(uint j=0;j<4;++j){
            const ulong r0=ulong(h)*128ul+ulong(key_lane)*16ul+ulong(j)*4ul;
            const float4 sv=state4[j];
            bad|=nonfin_gdn(sv.x)|nonfin_gdn(sv.y)|nonfin_gdn(sv.z)|nonfin_gdn(sv.w);
            next[(r0+0ul)*128ul+my_col]=sv.x;
            next[(r0+1ul)*128ul+my_col]=sv.y;
            next[(r0+2ul)*128ul+my_col]=sv.z;
            next[(r0+3ul)*128ul+my_col]=sv.w;
        }
        if(simd_or(bad)){
            if(!lane)bad_gdn(e);
        }
        return;
    }

    if(sg_tile>=p.heads*tiles_per_head)return;
    if(invalid_mode){bad_gdn(e);return;}

    const uint h=sg_tile/tiles_per_head;
    const uint col0=(sg_tile%tiles_per_head)*C;
    const uint c_cnt=min(C,p.value_width-col0);
    const uint qk_h=p.mode?(h%p.key_heads):h;
    const uint qk_off=qk_h*128u+uint(lane)*4u;
    const uint v_base=h*p.value_width+col0;

    uint bad=0u;
    if(c_cnt==C){
        float4 state4[4];
        #pragma unroll
        for(uint j=0;j<4;++j){
            device const float* a_ptr=accepted+(ulong(h)*128ul+ulong(lane)*4ul+j)*p.value_width+col0;
            const float4 sv=float4(*reinterpret_cast<device const packed_float4*>(a_ptr));
            bad|=nonfin_gdn(sv.x)|nonfin_gdn(sv.y)|nonfin_gdn(sv.z)|nonfin_gdn(sv.w);
            state4[j]=sv;
        }
        if(p.rows>0u){
            float exp_cur=grow(logg,0u,p.gate_stride)[h],b_cur=grow(beta,0u,p.gate_stride)[h];
            float4 kv4_cur=float4(*reinterpret_cast<device const packed_float4*>(grow(k,0u,p.input_stride)+qk_off));
            float4 qv4_cur=float4(*reinterpret_cast<device const packed_float4*>(grow(q,0u,p.input_stride)+qk_off));
            float4 vc4_cur=float4(*reinterpret_cast<device const packed_float4*>(grow(v,0u,p.auxiliary_stride)+v_base));

            for(uint t=0;t<p.rows;++t){
                if(nonfin_gdn(exp_cur)||nonfin_gdn(b_cur)||exp_cur>0.0f||b_cur<0.0f||b_cur>1.0f){bad_gdn(e);return;}
                const float a=exp(exp_cur);
                bad|=nonfin_gdn(kv4_cur.x)|nonfin_gdn(kv4_cur.y)|nonfin_gdn(kv4_cur.z)|nonfin_gdn(kv4_cur.w)|
                     nonfin_gdn(qv4_cur.x)|nonfin_gdn(qv4_cur.y)|nonfin_gdn(qv4_cur.z)|nonfin_gdn(qv4_cur.w)|
                     nonfin_gdn(vc4_cur.x)|nonfin_gdn(vc4_cur.y)|nonfin_gdn(vc4_cur.z)|nonfin_gdn(vc4_cur.w);
                const float kv[4]={kv4_cur.x,kv4_cur.y,kv4_cur.z,kv4_cur.w};
                const float qv[4]={qv4_cur.x,qv4_cur.y,qv4_cur.z,qv4_cur.w};
                const float4 vc4=vc4_cur;
                const float b=b_cur;

                const bool has_next=(t+1u<p.rows);
                float exp_nxt=0.0f,b_nxt=0.0f;
                float4 kv4_nxt(0.0f),qv4_nxt(0.0f),vc4_nxt(0.0f);
                if(has_next){
                    const uint tn=t+1u;
                    exp_nxt=grow(logg,tn,p.gate_stride)[h];
                    b_nxt=grow(beta,tn,p.gate_stride)[h];
                    kv4_nxt=float4(*reinterpret_cast<device const packed_float4*>(grow(k,tn,p.input_stride)+qk_off));
                    qv4_nxt=float4(*reinterpret_cast<device const packed_float4*>(grow(q,tn,p.input_stride)+qk_off));
                    vc4_nxt=float4(*reinterpret_cast<device const packed_float4*>(grow(v,tn,p.auxiliary_stride)+v_base));
                }

                float4 pred4(0.0f);
                #pragma unroll
                for(uint j=0;j<4;++j){
                    state4[j]*=a;
                    pred4+=state4[j]*kv[j];
                }
                pred4=simd_sum(pred4);
                const float4 delta4=(vc4-pred4)*b;
                float4 out4(0.0f);
                #pragma unroll
                for(uint j=0;j<4;++j){
                    state4[j]+=kv[j]*delta4;
                    bad|=nonfin_gdn(state4[j].x)|nonfin_gdn(state4[j].y)|nonfin_gdn(state4[j].z)|nonfin_gdn(state4[j].w);
                    out4+=state4[j]*qv[j];
                }
                out4=simd_sum(out4);
                if(!lane){
                    bad|=nonfin_gdn(out4.x)|nonfin_gdn(out4.y)|nonfin_gdn(out4.z)|nonfin_gdn(out4.w);
                    *reinterpret_cast<device packed_float4*>(grow(y,t,p.output_stride)+v_base)=packed_float4(out4);
                }

                // Short, 128-wide scans use the ordinary four-column path.
                if(checkpoint && t+1u==p.count){
                    #pragma unroll
                    for(uint j=0;j<4;++j){
                        device float* dst=checkpoint+(ulong(h)*128ul+ulong(lane)*4ul+j)*128ul+col0;
                        *reinterpret_cast<device packed_float4*>(dst)=state4[j];
                    }
                }
                if(has_next){
                    exp_cur=exp_nxt;b_cur=b_nxt;
                    kv4_cur=kv4_nxt;qv4_cur=qv4_nxt;vc4_cur=vc4_nxt;
                }
            }
        }
        #pragma unroll
        for(uint j=0;j<4;++j){
            device float* n_ptr=next+(ulong(h)*128ul+ulong(lane)*4ul+j)*p.value_width+col0;
            const float4 sv=state4[j];
            bad|=nonfin_gdn(sv.x)|nonfin_gdn(sv.y)|nonfin_gdn(sv.z)|nonfin_gdn(sv.w);
            *reinterpret_cast<device packed_float4*>(n_ptr)=sv;
        }
    }else{
        float state[C][4];
        for(uint c=0;c<c_cnt;++c){
            #pragma unroll
            for(uint j=0;j<4;++j){
                const float sv=accepted[(ulong(h)*128ul+ulong(lane)*4ul+j)*p.value_width+col0+c];
                bad|=nonfin_gdn(sv);
                state[c][j]=sv;
            }
        }
        for(uint t=0;t<p.rows;++t){
            const float exponent=grow(logg,t,p.gate_stride)[h],b=grow(beta,t,p.gate_stride)[h];
            if(nonfin_gdn(exponent)||nonfin_gdn(b)||exponent>0.0f||b<0.0f||b>1.0f){bad_gdn(e);return;}
            const float a=exp(exponent);
            const float4 kv4=float4(*reinterpret_cast<device const packed_float4*>(grow(k,t,p.input_stride)+qk_off));
            const float4 qv4=float4(*reinterpret_cast<device const packed_float4*>(grow(q,t,p.input_stride)+qk_off));
            bad|=nonfin_gdn(kv4.x)|nonfin_gdn(kv4.y)|nonfin_gdn(kv4.z)|nonfin_gdn(kv4.w)|
                 nonfin_gdn(qv4.x)|nonfin_gdn(qv4.y)|nonfin_gdn(qv4.z)|nonfin_gdn(qv4.w);
            const float kv[4]={kv4.x,kv4.y,kv4.z,kv4.w};
            const float qv[4]={qv4.x,qv4.y,qv4.z,qv4.w};
            device const float* v_ptr=grow(v,t,p.auxiliary_stride)+v_base;
            device float* y_ptr=grow(y,t,p.output_stride)+v_base;
            for(uint c=0;c<c_cnt;++c){
                float prediction=0.0f;
                #pragma unroll
                for(uint j=0;j<4;++j){
                    state[c][j]*=a;
                    prediction+=state[c][j]*kv[j];
                }
                prediction=simd_sum(prediction);
                const float vc=v_ptr[c];
                bad|=nonfin_gdn(vc);
                const float delta=(vc-prediction)*b;
                float out=0.0f;
                #pragma unroll
                for(uint j=0;j<4;++j){
                    state[c][j]+=kv[j]*delta;
                    bad|=nonfin_gdn(state[c][j]);
                    out+=state[c][j]*qv[j];
                }
                out=simd_sum(out);
                if(!lane){bad|=nonfin_gdn(out);y_ptr[c]=out;}
            }
        }
        for(uint c=0;c<c_cnt;++c){
            #pragma unroll
            for(uint j=0;j<4;++j){
                const float sv=state[c][j];
                bad|=nonfin_gdn(sv);
                next[(ulong(h)*128ul+ulong(lane)*4ul+j)*p.value_width+col0+c]=sv;
            }
        }
    }
    if(simd_or(bad)){
        if(!lane)bad_gdn(e);
    }
}

static inline void gdn_save_c8(device float* next, thread const float4* state4,
                               uint h, uint key_lane, uint my_col, thread uint& bad){
    #pragma unroll
    for(uint j=0;j<8;++j){
        const ulong r0=ulong(h)*128ul+ulong(key_lane)*32ul+ulong(j)*4ul;
        const float4 sv=state4[j];
        bad|=nonfin_gdn(sv.x)|nonfin_gdn(sv.y)|nonfin_gdn(sv.z)|nonfin_gdn(sv.w);
        next[(r0+0ul)*128ul+my_col]=sv.x;
        next[(r0+1ul)*128ul+my_col]=sv.y;
        next[(r0+2ul)*128ul+my_col]=sv.z;
        next[(r0+3ul)*128ul+my_col]=sv.w;
    }
}

// Use the same per-token updates in both kernels. Only the checkpoint
// entry point binds a second matrix. Its contents are tentative until commit.
static inline void gdn_chunk_c8_body(device const float* accepted, device const float* q,
        device const float* k, device const float* v, device const float* logg,
        device const float* beta, device float* next, device float* y, GdnChunkParams p,
        device atomic_uint* e, uint g, ushort sg, ushort lane, threadgroup GdnFusedStage4& stg,
        device float* checkpoint){
    if(p.value_width!=128u || p.rows<8u){
        gdn_chunk_fused_body(accepted,q,k,v,logg,beta,next,y,p,e,g,sg,lane,stg,checkpoint);
        return;
    }
    const uint sg_tile=g*4u+uint(sg);
    if(sg_tile>=p.heads*16u)return;
    const uint h=sg_tile>>4u;
    const uint col0=(sg_tile&15u)*8u;
    const uint qk_h=p.mode?(h%p.key_heads):h;
    const uint qk_off=qk_h*128u+uint(lane)*4u;
    const uint v_base=h*128u+col0;
    const uint key_lane=uint(lane)&3u;
    const uint val_lane=uint(lane)>>2u;
    const uint k4_idx=key_lane*8u;
    const uint my_col=col0+val_lane;

    uint bad=0u;
    float4 state4[8];
    #pragma unroll
    for(uint j=0;j<8;++j){
        const ulong r0=ulong(h)*128ul+ulong(key_lane)*32ul+ulong(j)*4ul;
        const float4 sv(
            accepted[(r0+0ul)*128ul+my_col],
            accepted[(r0+1ul)*128ul+my_col],
            accepted[(r0+2ul)*128ul+my_col],
            accepted[(r0+3ul)*128ul+my_col]);
        bad|=nonfin_gdn(sv.x)|nonfin_gdn(sv.y)|nonfin_gdn(sv.z)|nonfin_gdn(sv.w);
        state4[j]=sv;
    }

    const uint vec_rows=p.rows&~3u;
    for(uint t0=0u;t0<vec_rows;t0+=4u){
        float2 my_ab(0.0f);
        uint my_gbad=0u;
        if(lane<4u){
            const uint tl=t0+uint(lane);
            const float exp_l=grow(logg,tl,p.gate_stride)[h];
            const float b_l=grow(beta,tl,p.gate_stride)[h];
            my_gbad=(nonfin_gdn(exp_l)||nonfin_gdn(b_l)||exp_l>0.0f||b_l<0.0f||b_l>1.0f)?1u:0u;
            my_ab=my_gbad?float2(0.0f):float2(exp(exp_l),b_l);
        }
        if(simd_or(my_gbad)){
            if(!lane)bad_gdn(e);
            return;
        }
        const uint ts=t0+uint(sg);
        const float my_vc=grow(v,t0+key_lane,p.auxiliary_stride)[v_base+val_lane];
        bad|=nonfin_gdn(my_vc);
        const float4 k_load=float4(*reinterpret_cast<device const packed_float4*>(grow(k,ts,p.input_stride)+qk_off));
        const float4 q_load=float4(*reinterpret_cast<device const packed_float4*>(grow(q,ts,p.input_stride)+qk_off));
        bad|=nonfin_gdn(k_load.x)|nonfin_gdn(k_load.y)|nonfin_gdn(k_load.z)|nonfin_gdn(k_load.w)|
             nonfin_gdn(q_load.x)|nonfin_gdn(q_load.y)|nonfin_gdn(q_load.z)|nonfin_gdn(q_load.w);
        stg.k[sg][lane]=k_load;
        stg.q[sg][lane]=q_load;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(disable)
        for(ushort s=0u;s<4u;++s){
            const float2 ab=simd_broadcast(my_ab,s);
            const float a=ab.x,b=ab.y;
            const float vc=simd_shuffle(my_vc,ushort((val_lane<<2u)|uint(s)));

            float pred=0.0f;
            {
                const float4 kv0=stg.k[s][k4_idx+0u];
                const float4 kv1=stg.k[s][k4_idx+1u];
                const float4 kv2=stg.k[s][k4_idx+2u];
                const float4 kv3=stg.k[s][k4_idx+3u];
                state4[0]*=a;state4[1]*=a;state4[2]*=a;state4[3]*=a;
                pred=(dot(state4[0],kv0)+dot(state4[1],kv1))+(dot(state4[2],kv2)+dot(state4[3],kv3));
            }
            {
                const float4 kv4=stg.k[s][k4_idx+4u];
                const float4 kv5=stg.k[s][k4_idx+5u];
                const float4 kv6=stg.k[s][k4_idx+6u];
                const float4 kv7=stg.k[s][k4_idx+7u];
                state4[4]*=a;state4[5]*=a;state4[6]*=a;state4[7]*=a;
                pred+=(dot(state4[4],kv4)+dot(state4[5],kv5))+(dot(state4[6],kv6)+dot(state4[7],kv7));
            }
            pred+=simd_shuffle_xor(pred,1u);
            pred+=simd_shuffle_xor(pred,2u);

            const float delta=(vc-pred)*b;
            float out=0.0f;
            {
                const float4 kv0=stg.k[s][k4_idx+0u];
                const float4 kv1=stg.k[s][k4_idx+1u];
                const float4 kv2=stg.k[s][k4_idx+2u];
                const float4 kv3=stg.k[s][k4_idx+3u];
                state4[0]+=kv0*delta;state4[1]+=kv1*delta;state4[2]+=kv2*delta;state4[3]+=kv3*delta;
                const float4 qv0=stg.q[s][k4_idx+0u];
                const float4 qv1=stg.q[s][k4_idx+1u];
                const float4 qv2=stg.q[s][k4_idx+2u];
                const float4 qv3=stg.q[s][k4_idx+3u];
                out=(dot(state4[0],qv0)+dot(state4[1],qv1))+(dot(state4[2],qv2)+dot(state4[3],qv3));
            }
            {
                const float4 kv4=stg.k[s][k4_idx+4u];
                const float4 kv5=stg.k[s][k4_idx+5u];
                const float4 kv6=stg.k[s][k4_idx+6u];
                const float4 kv7=stg.k[s][k4_idx+7u];
                state4[4]+=kv4*delta;state4[5]+=kv5*delta;state4[6]+=kv6*delta;state4[7]+=kv7*delta;
                const float4 qv4=stg.q[s][k4_idx+4u];
                const float4 qv5=stg.q[s][k4_idx+5u];
                const float4 qv6=stg.q[s][k4_idx+6u];
                const float4 qv7=stg.q[s][k4_idx+7u];
                out+=(dot(state4[4],qv4)+dot(state4[5],qv5))+(dot(state4[6],qv6)+dot(state4[7],qv7));
            }
            out+=simd_shuffle_xor(out,1u);
            out+=simd_shuffle_xor(out,2u);

            if(checkpoint && t0+uint(s)+1u==p.count)
                gdn_save_c8(checkpoint, state4, h, key_lane, my_col, bad);
            if(key_lane==0u){
                bad|=nonfin_gdn(out);
                grow(y,t0+s,p.output_stride)[v_base+val_lane]=out;
            }
        }
        if(t0+4u<vec_rows){
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for(uint t=vec_rows;t<p.rows;++t){
        const float exp_cur=grow(logg,t,p.gate_stride)[h],b=grow(beta,t,p.gate_stride)[h];
        if(nonfin_gdn(exp_cur)||nonfin_gdn(b)||exp_cur>0.0f||b<0.0f||b>1.0f){bad_gdn(e);return;}
        const float a=exp(exp_cur);
        const float4 vc_lo=float4(*reinterpret_cast<device const packed_float4*>(grow(v,t,p.auxiliary_stride)+v_base));
        const float4 vc_hi=float4(*reinterpret_cast<device const packed_float4*>(grow(v,t,p.auxiliary_stride)+v_base+4u));
        bad|=nonfin_gdn(vc_lo.x)|nonfin_gdn(vc_lo.y)|nonfin_gdn(vc_lo.z)|nonfin_gdn(vc_lo.w)|
             nonfin_gdn(vc_hi.x)|nonfin_gdn(vc_hi.y)|nonfin_gdn(vc_hi.z)|nonfin_gdn(vc_hi.w);
        const float4 my_vh=(val_lane<4u)?vc_lo:vc_hi;
        const uint sub_v=val_lane&3u;
        const float vc=(sub_v<2u)?(sub_v==0u?my_vh.x:my_vh.y):(sub_v==2u?my_vh.z:my_vh.w);
        device const float* k_row=grow(k,t,p.input_stride)+qk_h*128u+k4_idx*4u;
        device const float* q_row=grow(q,t,p.input_stride)+qk_h*128u+k4_idx*4u;
        float pred=0.0f;
        #pragma unroll
        for(uint j=0;j<8;++j){
            const float4 kvj=float4(*reinterpret_cast<device const packed_float4*>(k_row+j*4u));
            bad|=nonfin_gdn(kvj.x)|nonfin_gdn(kvj.y)|nonfin_gdn(kvj.z)|nonfin_gdn(kvj.w);
            state4[j]*=a;
            pred+=dot(state4[j],kvj);
        }
        pred+=simd_shuffle_xor(pred,1u);
        pred+=simd_shuffle_xor(pred,2u);
        const float delta=(vc-pred)*b;
        float out=0.0f;
        #pragma unroll
        for(uint j=0;j<8;++j){
            const float4 kvj=float4(*reinterpret_cast<device const packed_float4*>(k_row+j*4u));
            const float4 qvj=float4(*reinterpret_cast<device const packed_float4*>(q_row+j*4u));
            bad|=nonfin_gdn(qvj.x)|nonfin_gdn(qvj.y)|nonfin_gdn(qvj.z)|nonfin_gdn(qvj.w);
            state4[j]+=kvj*delta;
            bad|=nonfin_gdn(state4[j].x)|nonfin_gdn(state4[j].y)|nonfin_gdn(state4[j].z)|nonfin_gdn(state4[j].w);
            out+=dot(state4[j],qvj);
        }
        out+=simd_shuffle_xor(out,1u);
        out+=simd_shuffle_xor(out,2u);
        if(checkpoint && t+1u==p.count)
            gdn_save_c8(checkpoint, state4, h, key_lane, my_col, bad);
        if(key_lane==0u){
            bad|=nonfin_gdn(out);
            grow(y,t,p.output_stride)[v_base+val_lane]=out;
        }
    }
    gdn_save_c8(next, state4, h, key_lane, my_col, bad);
    if(simd_or(bad)){
        if(!lane)bad_gdn(e);
    }
}

kernel void gdn_chunk_fused_c8(device const float* accepted[[buffer(0)]],device const float* q[[buffer(1)]],device const float* k[[buffer(2)]],device const float* v[[buffer(3)]],device const float* logg[[buffer(4)]],device const float* beta[[buffer(5)]],device float* next[[buffer(6)]],device float* y[[buffer(8)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup GdnFusedStage4 stg;
    gdn_chunk_c8_body(accepted,q,k,v,logg,beta,next,y,p,e,g,sg,lane,stg,nullptr);
}

kernel void gdn_chunk_fused_checkpoint(
    device const float* accepted [[buffer(0)]], device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]], device const float* v [[buffer(3)]],
    device const float* logg [[buffer(4)]], device const float* beta [[buffer(5)]],
    device float* next [[buffer(6)]], device atomic_uint* e [[buffer(7)]],
    device float* y [[buffer(8)]], device float* checkpoint [[buffer(9)]],
    constant GdnChunkParams& p [[buffer(14)]], uint g [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]){
    threadgroup GdnFusedStage4 stg;
    gdn_chunk_c8_body(accepted,q,k,v,logg,beta,next,y,p,e,g,sg,lane,stg,checkpoint);
}

kernel void gdn_chunk_fused(device const float* accepted[[buffer(0)]],device const float* q[[buffer(1)]],device const float* k[[buffer(2)]],device const float* v[[buffer(3)]],device const float* logg[[buffer(4)]],device const float* beta[[buffer(5)]],device float* next[[buffer(6)]],device float* y[[buffer(8)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup GdnFusedStage4 stg;
    gdn_chunk_fused_body(accepted,q,k,v,logg,beta,next,y,p,e,g,sg,lane,stg);
}

kernel void gdn_chunk_fused_agents(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* logg [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant GdnChunkParams& p [[buffer(6)]],
    device atomic_uint* e [[buffer(7)]],
    device const float* in0 [[buffer(8)]], device const float* in1 [[buffer(9)]],
    device const float* in2 [[buffer(10)]], device const float* in3 [[buffer(11)]],
    device const float* in4 [[buffer(12)]], device const float* in5 [[buffer(13)]],
    device const float* in6 [[buffer(14)]], device const float* in7 [[buffer(15)]],
    device float* out0 [[buffer(16)]], device float* out1 [[buffer(17)]],
    device float* out2 [[buffer(18)]], device float* out3 [[buffer(19)]],
    device float* out4 [[buffer(20)]], device float* out5 [[buffer(21)]],
    device float* out6 [[buffer(22)]], device float* out7 [[buffer(23)]],
    constant uint2* spans [[buffer(24)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // A grid row owns one history. The shared projections stay in request order.
    threadgroup GdnFusedStage4 stg;
    device const float* inputs[] = {in0,in1,in2,in3,in4,in5,in6,in7};
    device float* outputs[] = {out0,out1,out2,out3,out4,out5,out6,out7};
    const uint2 span = spans[group.y];
    GdnChunkParams part = p;
    part.rows = span.y;
    gdn_chunk_fused_body(
        inputs[group.y],
        grow(q, span.x, p.input_stride),
        grow(k, span.x, p.input_stride),
        grow(v, span.x, p.auxiliary_stride),
        grow(logg, span.x, p.gate_stride),
        grow(beta, span.x, p.gate_stride),
        outputs[group.y],
        grow(y, span.x, p.output_stride), part, e, group.x, sg, lane, stg);
}

inline float gdn_conv4_silu_channel(device const float* history,device const float* x,device const float* w,device float* next,uint rows,uint raw_cols,ulong in_stride,uint t,uint c,device atomic_uint* e){
    float a[4];
    for(uint j=0;j<4;++j){const uint time=t+j;a[j]=checked_gdn(time<3?history[ulong(time)*raw_cols+c]:grow(x,time-3,in_stride)[c],e);}
    float res=a[3]*checked_gdn(w[4*c+3],e);
    for(uint j=0;j<3;++j)res+=a[j]*checked_gdn(w[4*c+j],e);
    checked_gdn(res,e);
    if(!t)for(uint j=0;j<3;++j){const uint time=rows+j;put_gdn(next,ulong(j)*raw_cols+c,checked_gdn(time<3?history[ulong(time)*raw_cols+c]:grow(x,time-3,in_stride)[c],e),e);}
    if(!isfinite(res)){bad_gdn(e);return res;}
    return checked_gdn(res*sigmoid_gdn(res),e);
}

kernel void gdn_chunk_proj_gates_f32(device const float* w_alpha[[buffer(0)]],device const float* w_beta[[buffer(1)]],device const float* x[[buffer(2)]],device const float* rate[[buffer(3)]],device const float* bias[[buffer(4)]],device float* logg[[buffer(5)]],device float* beta[[buffer(6)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint2 g[[threadgroup_position_in_grid]],ushort tid[[thread_index_in_threadgroup]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint h=g.x*4+sg,first=g.y*4;
    threadgroup float sx[4][256];
    float asums[4]={0,0,0,0},bsums[4]={0,0,0,0};
    for(uint k0=0;k0<p.columns;k0+=256){
        const uint cnt=min(256u,p.columns-k0);
        for(uint j=0;j<4;++j){
            if(first+j<p.rows){
                device const float* x_row=grow(x,first+j,p.input_stride)+k0;
                if(tid<cnt)sx[j][tid]=checked_gdn(x_row[tid],e);
                if(uint(tid)+128u<cnt)sx[j][uint(tid)+128u]=checked_gdn(x_row[uint(tid)+128u],e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(h<p.heads){
            for(uint kk=lane;kk<cnt;kk+=32){
                const float wa=checked_gdn(w_alpha[ulong(h)*p.columns+k0+kk],e);
                const float wb=checked_gdn(w_beta[ulong(h)*p.columns+k0+kk],e);
                for(uint j=0;j<4;++j)if(first+j<p.rows){asums[j]+=wa*sx[j][kk];bsums[j]+=wb*sx[j][kk];}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(h>=p.heads)return;
    const float r=checked_gdn(rate[h],e),d=checked_gdn(bias[h],e);
    for(uint j=0;j<4;++j){
        const float asum=simd_sum(asums[j]),bsum=simd_sum(bsums[j]);
        if(!lane && first+j<p.rows){
            const float a=checked_gdn(asum,e),b=checked_gdn(bsum,e),sum=a+d;
            if(r>0||!isfinite(sum)){bad_gdn(e);}else{
                put_gdn(grow(logg,first+j,p.gate_stride),h,r*softplus_gdn(sum),e);
                put_gdn(grow(beta,first+j,p.gate_stride),h,sigmoid_gdn(b),e);
            }
        }
    }
}

inline float checked_bf16_gdn(ushort bits,device atomic_uint* e){
    if((uint(bits)&0x7f80u)==0x7f80u)bad_gdn(e);
    return as_type<float>(uint(bits)<<16u);
}

kernel void gdn_chunk_proj_gates_bf16(device const ushort* w_alpha[[buffer(0)]],device const ushort* w_beta[[buffer(1)]],device const float* x[[buffer(2)]],device const float* rate[[buffer(3)]],device const float* bias[[buffer(4)]],device float* logg[[buffer(5)]],device float* beta[[buffer(6)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint2 g[[threadgroup_position_in_grid]],ushort tid[[thread_index_in_threadgroup]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint h=g.x*4+sg,first=g.y*4;
    threadgroup float sx[4][256];
    float asums[4]={0,0,0,0},bsums[4]={0,0,0,0};
    for(uint k0=0;k0<p.columns;k0+=256){
        const uint cnt=min(256u,p.columns-k0);
        for(uint j=0;j<4;++j){
            if(first+j<p.rows){
                device const float* x_row=grow(x,first+j,p.input_stride)+k0;
                if(tid<cnt)sx[j][tid]=checked_gdn(x_row[tid],e);
                if(uint(tid)+128u<cnt)sx[j][uint(tid)+128u]=checked_gdn(x_row[uint(tid)+128u],e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(h<p.heads){
            for(uint kk=lane;kk<cnt;kk+=32){
                const float wa=checked_bf16_gdn(w_alpha[ulong(h)*p.columns+k0+kk],e);
                const float wb=checked_bf16_gdn(w_beta[ulong(h)*p.columns+k0+kk],e);
                for(uint j=0;j<4;++j)if(first+j<p.rows){asums[j]+=wa*sx[j][kk];bsums[j]+=wb*sx[j][kk];}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(h>=p.heads)return;
    const float r=checked_gdn(rate[h],e),d=checked_gdn(bias[h],e);
    for(uint j=0;j<4;++j){
        const float asum=simd_sum(asums[j]),bsum=simd_sum(bsums[j]);
        if(!lane && first+j<p.rows){
            const float a=checked_gdn(asum,e),b=checked_gdn(bsum,e),sum=a+d;
            if(r>0||!isfinite(sum)){bad_gdn(e);}else{
                put_gdn(grow(logg,first+j,p.gate_stride),h,r*softplus_gdn(sum),e);
                put_gdn(grow(beta,first+j,p.gate_stride),h,sigmoid_gdn(b),e);
            }
        }
    }
}

inline float gdn_conv4_silu_fast(device const float* history,device const float* x,device const float* w,device float* next,uint rows,uint raw_cols,ulong in_stride,uint t,uint c,thread uint& bad){
    float a[4];
    #pragma unroll
    for(uint j=0;j<4;++j){
        const uint time=t+j;
        const float aj=time<3u?history[ulong(time)*raw_cols+c]:grow(x,time-3u,in_stride)[c];
        bad|=nonfin_gdn(aj);
        a[j]=aj;
    }
    const float4 wv=float4(*reinterpret_cast<device const packed_float4*>(w+4ul*c));
    bad|=nonfin_gdn(wv.x)|nonfin_gdn(wv.y)|nonfin_gdn(wv.z)|nonfin_gdn(wv.w);
    float res=a[3]*wv.w;
    res+=a[0]*wv.x;
    res+=a[1]*wv.y;
    res+=a[2]*wv.z;
    if(!t){
        #pragma unroll
        for(uint j=0;j<3;++j){
            const uint time=rows+j;
            const float nj=time<3u?history[ulong(time)*raw_cols+c]:grow(x,time-3u,in_stride)[c];
            bad|=nonfin_gdn(nj);
            next[ulong(j)*raw_cols+c]=nj;
        }
    }
    if(nonfin_gdn(res)){bad|=1u;return res;}
    const float out=res*sigmoid_gdn(res);
    bad|=nonfin_gdn(out);
    return out;
}

static inline void gdn_chunk_conv_silu_prepare_body(device const float* history,device const float* x,device const float* w,device float* next,device float* q,device float* k,device float* v,GdnChunkParams p,device atomic_uint* e,uint g,ushort sg,ushort lane){
    const uint id=g*4+sg;if(id>=p.rows*p.key_heads)return;
    if(!p.key_heads||(p.heads%p.key_heads)!=0||p.mode>1){bad_gdn(e);return;}
    const uint t=id/p.key_heads,kh=id%p.key_heads,ratio=p.heads/p.key_heads,block=p.key_heads*128,base=kh*128;
    const uint raw_cols=2*block+p.heads*p.value_width;
    uint bad=0u;
    float qv[4],kv[4],qs=0,ks=0;
    #pragma unroll
    for(uint i=0;i<4;++i){
        const uint j=lane+i*32;
        qv[i]=gdn_conv4_silu_fast(history,x,w,next,p.rows,raw_cols,p.input_stride,t,base+j,bad);
        kv[i]=gdn_conv4_silu_fast(history,x,w,next,p.rows,raw_cols,p.input_stride,t,block+base+j,bad);
        qs+=qv[i]*qv[i];ks+=kv[i]*kv[i];
    }
    qs=simd_sum(qs);ks=simd_sum(ks);
    const float qd=p.l2_mode?max(qs,p.l2_epsilon):qs+p.l2_epsilon,kd=p.l2_mode?max(ks,p.l2_epsilon):ks+p.l2_epsilon;
    if(nonfin_gdn(qs)||nonfin_gdn(ks)||nonfin_gdn(qd)||nonfin_gdn(kd)){bad|=1u;}else{
        const float qi=rsqrt(qd),ki=rsqrt(kd);
        device float* q_row=grow(q,t,p.output_stride);
        device float* k_row=grow(k,t,p.output_stride);
        if(p.mode){
            #pragma unroll
            for(uint i=0;i<4;++i){
                const uint j=lane+i*32;
                const float qo=(qv[i]*qi)*p.query_scale,ko=kv[i]*ki;
                bad|=nonfin_gdn(qo)|nonfin_gdn(ko);
                q_row[kh*128+j]=qo;
                k_row[kh*128+j]=ko;
            }
        }else{
            for(uint r=0;r<ratio;++r){
                const uint h=r*p.key_heads+kh;
                #pragma unroll
                for(uint i=0;i<4;++i){
                    const uint j=lane+i*32;
                    const float qo=(qv[i]*qi)*p.query_scale,ko=kv[i]*ki;
                    bad|=nonfin_gdn(qo)|nonfin_gdn(ko);
                    q_row[h*128+j]=qo;
                    k_row[h*128+j]=ko;
                }
            }
        }
    }
    device float* v_row=grow(v,t,p.auxiliary_stride);
    for(uint r=0;r<ratio;++r){
        const uint h=r*p.key_heads+kh;
        for(uint j=lane;j<p.value_width;j+=32){
            const float vv=gdn_conv4_silu_fast(history,x,w,next,p.rows,raw_cols,p.input_stride,t,2*block+h*p.value_width+j,bad);
            bad|=nonfin_gdn(vv);
            v_row[h*p.value_width+j]=vv;
        }
    }
    if(simd_or(bad)&&!lane)bad_gdn(e);
}
kernel void gdn_chunk_conv_silu_prepare(device const float* history[[buffer(0)]],device const float* x[[buffer(1)]],device const float* w[[buffer(2)]],device float* next[[buffer(3)]],device float* q[[buffer(4)]],device float* k[[buffer(5)]],device float* v[[buffer(6)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    gdn_chunk_conv_silu_prepare_body(history,x,w,next,q,k,v,p,e,g,sg,lane);
}

inline void gdn_conv4_silu_r4(device const float* history,device const float* x,device const float* w,device float* next,uint rows,uint raw_cols,ulong in_stride,uint t0,uint c,thread float (&out)[4],thread uint& bad){
    float a[7];
    if(!t0){
        #pragma unroll
        for(uint m=0u;m<3u;++m){
            const float am=history[ulong(m)*raw_cols+c];
            bad|=nonfin_gdn(am);
            a[m]=am;
        }
        #pragma unroll
        for(uint m=3u;m<7u;++m){
            const float am=grow(x,m-3u,in_stride)[c];
            bad|=nonfin_gdn(am);
            a[m]=am;
        }
        #pragma unroll
        for(uint j=0u;j<3u;++j){
            const float nj=grow(x,(rows-3u)+j,in_stride)[c];
            bad|=nonfin_gdn(nj);
            next[ulong(j)*raw_cols+c]=nj;
        }
    }else{
        const uint x0=t0-3u;
        #pragma unroll
        for(uint m=0u;m<7u;++m){
            const float am=grow(x,x0+m,in_stride)[c];
            bad|=nonfin_gdn(am);
            a[m]=am;
        }
    }
    const float4 wv=float4(*reinterpret_cast<device const packed_float4*>(w+4ul*c));
    bad|=nonfin_gdn(wv.x)|nonfin_gdn(wv.y)|nonfin_gdn(wv.z)|nonfin_gdn(wv.w);
    #pragma unroll
    for(uint r=0u;r<4u;++r){
        float res=a[r+3u]*wv.w;
        res+=a[r+0u]*wv.x;
        res+=a[r+1u]*wv.y;
        res+=a[r+2u]*wv.z;
        if(nonfin_gdn(res)){
            bad|=1u;
            out[r]=res;
        }else{
            const float s=res*sigmoid_gdn(res);
            bad|=nonfin_gdn(s);
            out[r]=s;
        }
    }
}

kernel void gdn_chunk_conv_silu_prepare_r4(device const float* history[[buffer(0)]],device const float* x[[buffer(1)]],device const float* w[[buffer(2)]],device float* next[[buffer(3)]],device float* q[[buffer(4)]],device float* k[[buffer(5)]],device float* v[[buffer(6)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint row_blocks=p.rows>>2u;
    const uint id=g*4u+uint(sg);
    if(id>=row_blocks*p.key_heads)return;
    if(!p.key_heads||(p.heads%p.key_heads)!=0u||p.mode!=1u||(p.rows&3u)!=0u||p.rows<4u){bad_gdn(e);return;}
    const uint t0=(id/p.key_heads)*4u,kh=id%p.key_heads,ratio=p.heads/p.key_heads,block=p.key_heads*128u,base=kh*128u;
    const uint raw_cols=2u*block+p.heads*p.value_width;
    uint bad=0u;
    float cv[4][4];
    float s4[4]={0.0f,0.0f,0.0f,0.0f};
    #pragma unroll
    for(uint i=0u;i<4u;++i){
        const uint j=uint(lane)+i*32u;
        gdn_conv4_silu_r4(history,x,w,next,p.rows,raw_cols,p.input_stride,t0,base+j,cv[i],bad);
        #pragma unroll
        for(uint r=0u;r<4u;++r)s4[r]+=cv[i][r]*cv[i][r];
    }
    #pragma unroll
    for(uint r=0u;r<4u;++r){
        const float qs=simd_sum(s4[r]);
        const float qd=p.l2_mode?max(qs,p.l2_epsilon):qs+p.l2_epsilon;
        if(nonfin_gdn(qs)||nonfin_gdn(qd)){bad|=1u;}else{
            const float qi=rsqrt(qd);
            device float* q_row=grow(q,t0+r,p.output_stride)+base;
            #pragma unroll
            for(uint i=0u;i<4u;++i){
                const uint j=uint(lane)+i*32u;
                const float qo=(cv[i][r]*qi)*p.query_scale;
                bad|=nonfin_gdn(qo);
                q_row[j]=qo;
            }
        }
    }
    s4[0]=0.0f;s4[1]=0.0f;s4[2]=0.0f;s4[3]=0.0f;
    #pragma unroll
    for(uint i=0u;i<4u;++i){
        const uint j=uint(lane)+i*32u;
        gdn_conv4_silu_r4(history,x,w,next,p.rows,raw_cols,p.input_stride,t0,block+base+j,cv[i],bad);
        #pragma unroll
        for(uint r=0u;r<4u;++r)s4[r]+=cv[i][r]*cv[i][r];
    }
    #pragma unroll
    for(uint r=0u;r<4u;++r){
        const float ks=simd_sum(s4[r]);
        const float kd=p.l2_mode?max(ks,p.l2_epsilon):ks+p.l2_epsilon;
        if(nonfin_gdn(ks)||nonfin_gdn(kd)){bad|=1u;}else{
            const float ki=rsqrt(kd);
            device float* k_row=grow(k,t0+r,p.output_stride)+base;
            #pragma unroll
            for(uint i=0u;i<4u;++i){
                const uint j=uint(lane)+i*32u;
                const float ko=cv[i][r]*ki;
                bad|=nonfin_gdn(ko);
                k_row[j]=ko;
            }
        }
    }
    for(uint hr=0u;hr<ratio;++hr){
        const uint h=hr*p.key_heads+kh;
        const uint v_off=h*p.value_width;
        for(uint j=uint(lane);j<p.value_width;j+=32u){
            float vv[4];
            gdn_conv4_silu_r4(history,x,w,next,p.rows,raw_cols,p.input_stride,t0,2u*block+v_off+j,vv,bad);
            #pragma unroll
            for(uint r=0u;r<4u;++r){
                bad|=nonfin_gdn(vv[r]);
                grow(v,t0+r,p.auxiliary_stride)[v_off+j]=vv[r];
            }
        }
    }
    if(simd_or(bad)&&!lane)bad_gdn(e);
}

kernel void gdn_chunk_conv_silu_prepare_agents(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* q [[buffer(2)]],
    device float* k [[buffer(3)]],
    device float* v [[buffer(4)]],
    constant GdnChunkParams& p [[buffer(6)]],
    device atomic_uint* e [[buffer(7)]],
    device const float* in0 [[buffer(8)]], device const float* in1 [[buffer(9)]],
    device const float* in2 [[buffer(10)]], device const float* in3 [[buffer(11)]],
    device const float* in4 [[buffer(12)]], device const float* in5 [[buffer(13)]],
    device const float* in6 [[buffer(14)]], device const float* in7 [[buffer(15)]],
    device float* out0 [[buffer(16)]], device float* out1 [[buffer(17)]],
    device float* out2 [[buffer(18)]], device float* out3 [[buffer(19)]],
    device float* out4 [[buffer(20)]], device float* out5 [[buffer(21)]],
    device float* out6 [[buffer(22)]], device float* out7 [[buffer(23)]],
    constant uint2* spans [[buffer(24)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // A grid row owns one history. The shared projections stay in request order.
    device const float* inputs[] = {in0,in1,in2,in3,in4,in5,in6,in7};
    device float* outputs[] = {out0,out1,out2,out3,out4,out5,out6,out7};
    const uint2 span = spans[group.y];
    GdnChunkParams part = p;
    part.rows = span.y;
    gdn_chunk_conv_silu_prepare_body(
        inputs[group.y],
        grow(x, span.x, p.input_stride),
        w,
        outputs[group.y],
        grow(q, span.x, p.output_stride),
        grow(k, span.x, p.output_stride),
        grow(v, span.x, p.auxiliary_stride), part, e, group.x, sg, lane);
}
kernel void gdn_chunk_rms_gate(device const float* x[[buffer(0)]],device const float* gains[[buffer(1)]],device const float* z[[buffer(2)]],device float* y[[buffer(3)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint id=g*4+sg;if(id>=p.rows*p.heads)return;const uint t=id/p.heads,base=(id%p.heads)*p.value_width;
    if(p.value_width==128u){
        device const float* xr=grow(x,t,p.input_stride)+base;
        device const float* zr=grow(z,t,p.auxiliary_stride)+base;
        device float* yr=grow(y,t,p.output_stride);
        float rv[4],sum=0;
        #pragma unroll
        for(uint k=0;k<4;++k){const float a=checked_gdn(xr[lane+k*32],e);rv[k]=a;sum+=a*a;}
        sum=simd_sum(sum);const float denominator=sum/128.0f+p.rms_epsilon;
        if(!isfinite(sum)||!isfinite(denominator)){bad_gdn(e);return;}
        const float inv=rsqrt(denominator);
        #pragma unroll
        for(uint k=0;k<4;++k){const uint j=lane+k*32;const float gain=checked_gdn(gains[j],e),gate=checked_gdn(zr[j],e);put_gdn(yr,base+j,((rv[k]*inv)*gain)*sigmoid_gdn(gate),e);}
        return;
    }
    float sum=0;for(uint j=lane;j<p.value_width;j+=32){const float a=checked_gdn(grow(x,t,p.input_stride)[base+j],e);sum+=a*a;}sum=simd_sum(sum);const float denominator=sum/float(p.value_width)+p.rms_epsilon;if(!isfinite(sum)||!isfinite(denominator)){bad_gdn(e);return;}const float inv=rsqrt(denominator);
    for(uint j=lane;j<p.value_width;j+=32){const float a=grow(x,t,p.input_stride)[base+j],gain=checked_gdn(gains[j],e),gate=checked_gdn(grow(z,t,p.auxiliary_stride)[base+j],e);put_gdn(grow(y,t,p.output_stride),base+j,((a*inv)*gain)*sigmoid_gdn(gate),e);}
}
kernel void gdn_chunk_rms_gate_nax(device const float* x[[buffer(0)]],device const float* gains[[buffer(1)]],device const float* z[[buffer(2)]],device float* y[[buffer(3)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint id=g*4+sg;if(id>=p.rows*p.heads)return;const uint t=id/p.heads,base=(id%p.heads)*p.value_width;
    device const float* xr=grow(x,t,p.input_stride)+base,*zr=grow(z,t,p.auxiliary_stride)+base;device float* yr=grow(y,t,p.output_stride)+base;
    if(p.value_width==128u){
        const float av[4]={xr[lane],xr[lane+32u],xr[lane+64u],xr[lane+96u]};
        uint bad=nonfin_gdn(av[0])|nonfin_gdn(av[1])|nonfin_gdn(av[2])|nonfin_gdn(av[3]);
        float sum=0.0f;
        #pragma unroll
        for(uint k=0u;k<4u;++k)sum+=av[k]*av[k];
        sum=simd_sum(sum);const float denominator=sum/128.0f+p.rms_epsilon;
        if(simd_or(bad)||nonfin_gdn(sum)||nonfin_gdn(denominator)){bad_gdn(e);return;}
        const float inv=rsqrt(denominator);
        #pragma unroll
        for(uint k=0u;k<4u;++k){
            const uint j=uint(lane)+k*32u;
            const float gain=gains[j],gate=zr[j];
            bad|=nonfin_gdn(gain)|nonfin_gdn(gate);
            const float out=((av[k]*inv)*gain)*sigmoid_gdn(gate);
            bad|=nonfin_gdn(out);yr[j]=out;
        }
        if(bad)bad_gdn(e);
        return;
    }
    uint bad=0u;float sum=0;for(uint j=lane;j<p.value_width;j+=32){const float a=xr[j];bad|=nonfin_gdn(a);sum+=a*a;}sum=simd_sum(sum);const float denominator=sum/float(p.value_width)+p.rms_epsilon;
    if(bad||nonfin_gdn(sum)||nonfin_gdn(denominator)){bad_gdn(e);return;}const float inv=rsqrt(denominator);
    for(uint j=lane;j<p.value_width;j+=32){const float a=xr[j],gain=gains[j],gate=zr[j];bad|=nonfin_gdn(gain)|nonfin_gdn(gate);const float out=((a*inv)*gain)*sigmoid_gdn(gate);bad|=nonfin_gdn(out);yr[j]=out;}
    if(bad)bad_gdn(e);
}
kernel void gdn_chunk_rms_rows(device const float* x[[buffer(0)]],device const float* gains[[buffer(1)]],device float* y[[buffer(2)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint groups=p.columns/p.value_width,id=g*4+sg;if(id>=p.rows*groups)return;const uint t=id/groups,base=(id%groups)*p.value_width;
    if(p.value_width==128u){
        device const float* xr=grow(x,t,p.input_stride)+base;
        device float* yr=grow(y,t,p.output_stride);
        const uint gbase=p.mode?base:0u;
        float rv[4],sum=0;
        #pragma unroll
        for(uint k=0;k<4;++k){const float a=checked_gdn(xr[lane+k*32],e);rv[k]=a;sum+=a*a;}
        sum=simd_sum(sum);const float denominator=sum/128.0f+p.rms_epsilon;
        if(!isfinite(sum)||!isfinite(denominator)){bad_gdn(e);return;}
        const float inv=rsqrt(denominator);
        #pragma unroll
        for(uint k=0;k<4;++k){const uint j=lane+k*32;put_gdn(yr,base+j,(rv[k]*inv)*checked_gdn(gains[gbase+j],e),e);}
        return;
    }
    if(p.value_width==256u){
        device const float* xr=grow(x,t,p.input_stride)+base;
        device float* yr=grow(y,t,p.output_stride);
        const uint gbase=p.mode?base:0u;
        float rv[8],sum=0;
        #pragma unroll
        for(uint k=0;k<8;++k){const float a=checked_gdn(xr[lane+k*32],e);rv[k]=a;sum+=a*a;}
        sum=simd_sum(sum);const float denominator=sum/256.0f+p.rms_epsilon;
        if(!isfinite(sum)||!isfinite(denominator)){bad_gdn(e);return;}
        const float inv=rsqrt(denominator);
        #pragma unroll
        for(uint k=0;k<8;++k){const uint j=lane+k*32;put_gdn(yr,base+j,(rv[k]*inv)*checked_gdn(gains[gbase+j],e),e);}
        return;
    }
    float sum=0;for(uint j=lane;j<p.value_width;j+=32){const float a=checked_gdn(grow(x,t,p.input_stride)[base+j],e);sum+=a*a;}sum=simd_sum(sum);const float denominator=sum/float(p.value_width)+p.rms_epsilon;if(!isfinite(sum)||!isfinite(denominator)){bad_gdn(e);return;}const float inv=rsqrt(denominator);
    for(uint j=lane;j<p.value_width;j+=32)put_gdn(grow(y,t,p.output_stride),base+j,(grow(x,t,p.input_stride)[base+j]*inv)*checked_gdn(gains[(p.mode?base:0)+j],e),e);
}
kernel void gdn_chunk_rms_rows_nax(device const float* x[[buffer(0)]],device const float* gains[[buffer(1)]],device float* y[[buffer(2)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint groups=p.columns/p.value_width,id=g*4+sg;if(id>=p.rows*groups)return;const uint t=id/groups,base=(id%groups)*p.value_width;
    device const float* xr=grow(x,t,p.input_stride)+base,*gr=gains+(p.mode?base:0);device float* yr=grow(y,t,p.output_stride)+base;
    uint bad=0u;float sum=0;
    if(p.value_width==128u){
        const float av[4]={xr[lane],xr[lane+32u],xr[lane+64u],xr[lane+96u]};
        bad=nonfin_gdn(av[0])|nonfin_gdn(av[1])|nonfin_gdn(av[2])|nonfin_gdn(av[3]);
        #pragma unroll
        for(uint k=0u;k<4u;++k)sum+=av[k]*av[k];
        sum=simd_sum(sum);const float denominator=sum/128.0f+p.rms_epsilon;
        if(simd_or(bad)||nonfin_gdn(sum)||nonfin_gdn(denominator)){bad_gdn(e);return;}
        const float inv=rsqrt(denominator);
        #pragma unroll
        for(uint k=0u;k<4u;++k){
            const uint j=uint(lane)+k*32u;
            const float gn=gr[j];bad|=nonfin_gdn(gn);
            const float out=(av[k]*inv)*gn;bad|=nonfin_gdn(out);yr[j]=out;
        }
    }else if(p.value_width==256u){
        float av[8];
        #pragma unroll
        for(uint k=0u;k<8u;++k){const float a=xr[uint(lane)+k*32u];av[k]=a;bad|=nonfin_gdn(a);sum+=a*a;}
        sum=simd_sum(sum);const float denominator=sum/256.0f+p.rms_epsilon;
        if(simd_or(bad)||nonfin_gdn(sum)||nonfin_gdn(denominator)){bad_gdn(e);return;}
        const float inv=rsqrt(denominator);
        #pragma unroll
        for(uint k=0u;k<8u;++k){
            const uint j=uint(lane)+k*32u;
            const float gn=gr[j];bad|=nonfin_gdn(gn);
            const float out=(av[k]*inv)*gn;bad|=nonfin_gdn(out);yr[j]=out;
        }
    }else{
        for(uint j=lane;j<p.value_width;j+=32){const float a=xr[j];bad|=nonfin_gdn(a);sum+=a*a;}sum=simd_sum(sum);const float denominator=sum/float(p.value_width)+p.rms_epsilon;
        if(bad||nonfin_gdn(sum)||nonfin_gdn(denominator)){bad_gdn(e);return;}const float inv=rsqrt(denominator);
        for(uint j=lane;j<p.value_width;j+=32){const float gn=gr[j];bad|=nonfin_gdn(gn);const float out=(xr[j]*inv)*gn;bad|=nonfin_gdn(out);yr[j]=out;}
    }
    if(bad)bad_gdn(e);
}
// One (row, group) per 128-thread group so small-batch and wide RMS use all GPU cores, cache inputs in registers, and preserve the exact 32-lane graph_rms FMA reduction tree.
kernel void gdn_chunk_rms_rows_fast(device const float* x[[buffer(0)]],device const float* gains[[buffer(1)]],device float* y[[buffer(2)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort tid[[thread_index_in_threadgroup]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup float shared_inv;
    threadgroup uint shared_abort;
    threadgroup uint sg_bad[4];
    if(!tid){shared_inv=0.0f;shared_abort=0u;}
    const uint groups=p.columns/p.value_width;
    if(g>=p.rows*groups)return;
    const uint t=g/groups,base=(g%groups)*p.value_width;
    device const float* xr=grow(x,t,p.input_stride)+base,*gr=gains+(p.mode?base:0);
    device float* yr=grow(y,t,p.output_stride)+base;
    if(p.value_width==2560u){
        threadgroup float stage[60][32];
        float rv[20];
        uint bad=0u;
        #pragma unroll
        for(uint k=0u;k<20u;++k){
            const float v=xr[k*128u+uint(tid)];
            bad|=nonfin_gdn(v);
            rv[k]=v;
            if(sg>0u)stage[k*3u+(uint(sg)-1u)][lane]=v;
        }
        const uint sbad=simd_or(bad);
        if(!lane)sg_bad[sg]=sbad;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0u){
            float sum=0.0f;
            #pragma unroll 4
            for(uint k=0u;k<20u;++k){
                const float v0=rv[k];
                const float v1=stage[k*3u+0u][lane];
                const float v2=stage[k*3u+1u][lane];
                const float v3=stage[k*3u+2u][lane];
                sum+=v0*v0;
                sum+=v1*v1;
                sum+=v2*v2;
                sum+=v3*v3;
            }
            sum=simd_sum(sum);
            if(!lane){
                const uint all_bad=sg_bad[0]|sg_bad[1]|sg_bad[2]|sg_bad[3];
                const float denom=sum/2560.0f+p.rms_epsilon;
                const uint abort_flag=(all_bad||nonfin_gdn(sum)||nonfin_gdn(denom))?1u:0u;
                shared_abort=abort_flag;
                shared_inv=abort_flag?0.0f:rsqrt(denom);
                if(abort_flag)bad_gdn(e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(shared_abort)return;
        const float inv=shared_inv;
        uint wbad=0u;
        #pragma unroll
        for(uint k=0u;k<20u;++k){
            const uint idx=k*128u+uint(tid);
            const float gn=gr[idx];
            wbad|=nonfin_gdn(gn);
            const float out=(rv[k]*inv)*gn;
            wbad|=nonfin_gdn(out);
            yr[idx]=out;
        }
        if(simd_or(wbad)&&!lane)bad_gdn(e);
        return;
    }
    if((p.value_width&127u)!=0u||p.value_width>4096u){
        if(sg==0u){
            uint bad=0u;float sum=0.0f;
            for(uint j=lane;j<p.value_width;j+=32u){const float a=xr[j];bad|=nonfin_gdn(a);sum+=a*a;}
            sum=simd_sum(sum);const float denominator=sum/float(p.value_width)+p.rms_epsilon;
            if(simd_or(bad)||nonfin_gdn(sum)||nonfin_gdn(denominator)){bad_gdn(e);return;}
            const float inv=rsqrt(denominator);
            for(uint j=lane;j<p.value_width;j+=32u){const float gn=gr[j];bad|=nonfin_gdn(gn);const float out=(xr[j]*inv)*gn;bad|=nonfin_gdn(out);yr[j]=out;}
            if(bad)bad_gdn(e);
        }
        return;
    }
    const uint chunks128=p.value_width>>7u;
    float rv_gen[32];
    uint bad=0u;
    for(uint k=0u;k<chunks128;++k){
        const uint idx=k*128u+uint(tid);
        const float v=xr[idx];
        bad|=nonfin_gdn(v);
        rv_gen[k]=v;
    }
    const uint sbad=simd_or(bad);
    if(!lane)sg_bad[sg]=sbad;
    float sum=0.0f;
    if(sg==0u){
        const uint steps32=chunks128*4u;
        for(uint m=0u;m<steps32;++m){
            const float vm=(m&3u)==0u?rv_gen[m>>2u]:xr[m*32u+uint(lane)];
            sum+=vm*vm;
        }
        sum=simd_sum(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0u&&!lane){
        const uint all_bad=sg_bad[0]|sg_bad[1]|sg_bad[2]|sg_bad[3];
        const float denom=sum/float(p.value_width)+p.rms_epsilon;
        const uint abort_flag=(all_bad||nonfin_gdn(sum)||nonfin_gdn(denom))?1u:0u;
        shared_abort=abort_flag;
        shared_inv=abort_flag?0.0f:rsqrt(denom);
        if(abort_flag)bad_gdn(e);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(shared_abort)return;
    const float inv=shared_inv;
    uint wbad=0u;
    for(uint k=0u;k<chunks128;++k){
        const uint idx=k*128u+uint(tid);
        const float gn=gr[idx];
        wbad|=nonfin_gdn(gn);
        const float out=(rv_gen[k]*inv)*gn;
        wbad|=nonfin_gdn(out);
        yr[idx]=out;
    }
    if(simd_or(wbad)&&!lane)bad_gdn(e);
}
kernel void gdn_chunk_prefix64(device const float* logg[[buffer(0)]],device float* prefix[[buffer(1)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint h[[thread_position_in_grid]]){
    if(h>=p.heads)return;float sum=0;for(uint i=0;i<p.count;++i){const float g=checked_gdn(grow(logg,p.offset+i,p.gate_stride)[h],e);if(g>0){bad_gdn(e);return;}sum+=g;put_gdn(prefix,h*64+i,sum,e);}
}
kernel void gdn_chunk_coeff64(device const float* q[[buffer(0)]],device const float* k[[buffer(1)]],device const float* prefix[[buffer(2)]],device const float* beta[[buffer(3)]],device float* lower[[buffer(4)]],device float* attention[[buffer(5)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    const uint id=g*4+sg;if(id>=p.heads*p.count*p.count)return;const uint h=id/(p.count*p.count),i=(id/p.count)%p.count,j=id%p.count,at=(h*64+i)*64+j;if(j>i){if(!lane){lower[at]=0;attention[at]=0;}return;}float kk=0,qk=0;
    for(uint a=lane;a<128;a+=32){const float kj=checked_gdn(grow(k,p.offset+j,p.input_stride)[h*128+a],e);kk+=checked_gdn(grow(k,p.offset+i,p.input_stride)[h*128+a],e)*kj;qk+=checked_gdn(grow(q,p.offset+i,p.input_stride)[h*128+a],e)*kj;}kk=simd_sum(kk);qk=simd_sum(qk);
    if(!lane){const float b=checked_gdn(grow(beta,p.offset+i,p.gate_stride)[h],e),difference=checked_gdn(prefix[h*64+i]-prefix[h*64+j],e);if(b<0||b>1){bad_gdn(e);return;}const float decay=exp(difference);put_gdn(lower,at,j<i?(b*kk)*decay:0,e);put_gdn(attention,at,qk*decay,e);}
}
// Direct forward substitution is the same unit-lower triangular system as the pinned CS64 builder, without materialising a full inverse. Each thread owns one value column.
kernel void gdn_chunk_solve64(device const float* state[[buffer(0)]],device const float* k[[buffer(1)]],device const float* v[[buffer(2)]],device const float* prefix[[buffer(3)]],device const float* beta[[buffer(4)]],device const float* lower[[buffer(5)]],device float* residual[[buffer(6)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint id[[thread_position_in_grid]]){
    if(id>=p.heads*p.value_width)return;const uint h=id/p.value_width,c=id%p.value_width;float r[64];
    for(uint i=0;i<p.count;++i){float predicted=0;for(uint a=0;a<128;++a)predicted+=checked_gdn(state[(ulong(h)*128+a)*p.value_width+c],e)*checked_gdn(grow(k,p.offset+i,p.input_stride)[h*128+a],e);const float b=checked_gdn(grow(beta,p.offset+i,p.gate_stride)[h],e),gv=checked_gdn(prefix[h*64+i],e);if(b<0||b>1||gv>0){bad_gdn(e);return;}float x=b*(checked_gdn(grow(v,p.offset+i,p.auxiliary_stride)[id],e)-exp(gv)*predicted);for(uint j=0;j<i;++j)x-=lower[(h*64+i)*64+j]*r[j];r[i]=x;put_gdn(residual,ulong(i)*p.heads*p.value_width+id,x,e);}
}
kernel void gdn_chunk_emit64(device const float* state[[buffer(0)]],device const float* q[[buffer(1)]],device const float* k[[buffer(2)]],device const float* prefix[[buffer(3)]],device const float* attention[[buffer(4)]],device const float* residual[[buffer(5)]],device float* next[[buffer(6)]],device float* y[[buffer(8)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint id[[thread_position_in_grid]]){
    if(id>=p.heads*p.value_width)return;const uint h=id/p.value_width,c=id%p.value_width;const uint width=p.heads*p.value_width;
#ifndef TOKSPUR_TEST_GDN_CS64_REFERENCE
    // The 128-thread dispatch owns one complete head at value_width 128.
    // Its decay factors depend only on (head,token), not on key/value columns.
    // Preserve all FP32 products and sequential sums; share only the factors.
    if (p.value_width == 128u) {
        threadgroup float prefix_exp[64], tail_exp[64];
        const float last = checked_gdn(prefix[h * 64 + p.count - 1], e);
        const float last_exp = exp(last);
        if (c < p.count) {
            prefix_exp[c] = exp(checked_gdn(prefix[h * 64 + c], e));
            tail_exp[c] = exp(checked_gdn(last - prefix[h * 64 + c], e));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < p.count; ++i) {
            float x = 0;
            for (uint a = 0; a < 128; ++a)
                x += checked_gdn(state[(ulong(h) * 128 + a) * p.value_width + c], e)
                    * checked_gdn(grow(q, p.offset + i, p.input_stride)[h * 128 + a], e);
            x *= prefix_exp[i];
            for (uint j = 0; j <= i; ++j)
                x += attention[(h * 64 + i) * 64 + j] * residual[ulong(j) * width + id];
            put_gdn(grow(y, p.offset + i, p.output_stride), id, x, e);
        }
        for (uint a = 0; a < 128; ++a) {
            float x = last_exp * checked_gdn(state[(ulong(h) * 128 + a) * p.value_width + c], e);
            for (uint j = 0; j < p.count; ++j)
                x += (tail_exp[j] * checked_gdn(grow(k, p.offset + j, p.input_stride)[h * 128 + a], e))
                    * residual[ulong(j) * width + id];
            put_gdn(next, (ulong(h) * 128 + a) * p.value_width + c, x, e);
        }
        return;
    }
#endif
    for(uint i=0;i<p.count;++i){float x=0;for(uint a=0;a<128;++a)x+=checked_gdn(state[(ulong(h)*128+a)*p.value_width+c],e)*checked_gdn(grow(q,p.offset+i,p.input_stride)[h*128+a],e);x*=exp(checked_gdn(prefix[h*64+i],e));for(uint j=0;j<=i;++j)x+=attention[(h*64+i)*64+j]*residual[ulong(j)*width+id];put_gdn(grow(y,p.offset+i,p.output_stride),id,x,e);}
    const float last=checked_gdn(prefix[h*64+p.count-1],e);
    for(uint a=0;a<128;++a){float x=exp(last)*checked_gdn(state[(ulong(h)*128+a)*p.value_width+c],e);for(uint j=0;j<p.count;++j)x+=(exp(checked_gdn(last-prefix[h*64+j],e))*checked_gdn(grow(k,p.offset+j,p.input_stride)[h*128+a],e))*residual[ulong(j)*width+id];put_gdn(next,(ulong(h)*128+a)*p.value_width+c,x,e);}
}

kernel void gdn_chunk_rms_gate_bf16_nax(device const float* x[[buffer(0)]],device const float* gains[[buffer(1)]],device const float* z[[buffer(2)]],device float* y[[buffer(3)]],device ushort* y_bf16[[buffer(4)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup ushort4 s_yb4[4][32];
    const uint padded_rows=((p.rows+31u)/32u)*32u;
    const uint id=g*4u+uint(sg);
    if(id>=padded_rows*p.heads)return;
    const uint t=id/p.heads,base=(id%p.heads)*128u;
    device ushort* yb=y_bf16+ulong(t)*ulong(p.heads*128u)+base;
    if(t>=p.rows){
        reinterpret_cast<device ushort4*>(yb)[lane]=ushort4(0u);
        return;
    }
    device const float* xr=grow(x,t,p.input_stride)+base,*zr=grow(z,t,p.auxiliary_stride)+base;
    device float* yr=grow(y,t,p.output_stride)+base;
    const float av[4]={xr[lane],xr[lane+32u],xr[lane+64u],xr[lane+96u]};
    uint bad=nonfin_gdn(av[0])|nonfin_gdn(av[1])|nonfin_gdn(av[2])|nonfin_gdn(av[3]);
    float sum=0.0f;
    #pragma unroll
    for(uint k=0u;k<4u;++k)sum+=av[k]*av[k];
    sum=simd_sum(sum);const float denominator=sum/128.0f+p.rms_epsilon;
    if(simd_or(bad)||nonfin_gdn(sum)||nonfin_gdn(denominator)){bad_gdn(e);return;}
    const float inv=rsqrt(denominator);
    threadgroup ushort* s_yb=reinterpret_cast<threadgroup ushort*>(s_yb4[sg]);
    #pragma unroll
    for(uint k=0u;k<4u;++k){
        const uint j=uint(lane)+k*32u;
        const float gain=gains[j],gate=zr[j];
        bad|=nonfin_gdn(gain)|nonfin_gdn(gate);
        const float out=((av[k]*inv)*gain)*sigmoid_gdn(gate);
        bad|=nonfin_gdn(out);
        if(!p.mode)yr[j]=out;
        s_yb[j]=round_clean_bf16_gdn(out,bad);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    reinterpret_cast<device ushort4*>(yb)[lane]=s_yb4[sg][lane];
    if(bad)bad_gdn(e);
}

kernel void gdn_chunk_rms_rows_fast_bf16(device const float* x[[buffer(0)]],device const float* gains[[buffer(1)]],device float* y[[buffer(2)]],device ushort* y_bf16[[buffer(3)]],constant GdnChunkParams& p[[buffer(14)]],device atomic_uint* e[[buffer(7)]],uint g[[threadgroup_position_in_grid]],ushort tid[[thread_index_in_threadgroup]],ushort sg[[simdgroup_index_in_threadgroup]],ushort lane[[thread_index_in_simdgroup]]){
    threadgroup float shared_inv;
    threadgroup uint shared_abort;
    threadgroup uint sg_bad[4];
    if(!tid){shared_inv=0.0f;shared_abort=0u;}
    const uint groups=p.columns/p.value_width;
    const uint padded_rows=((p.rows+31u)/32u)*32u;
    if(g>=padded_rows*groups)return;
    if(g>=p.rows*groups){
        device ushort* yb=y_bf16+ulong(g)*2560ul;
        #pragma unroll
        for(uint k=0u;k<20u;++k)yb[k*128u+uint(tid)]=0u;
        return;
    }
    const uint t=g/groups,base=(g%groups)*p.value_width;
    device const float* xr=grow(x,t,p.input_stride)+base,*gr=gains+(p.mode?base:0);
    device float* yr=grow(y,t,p.output_stride)+base;
    device ushort* yb=y_bf16+ulong(t)*p.columns+base;
    threadgroup float stage[60][32];
    float rv[20];
    uint bad=0u;
    #pragma unroll
    for(uint k=0u;k<20u;++k){
        const float v=xr[k*128u+uint(tid)];
        bad|=nonfin_gdn(v);
        rv[k]=v;
        if(sg>0u)stage[k*3u+(uint(sg)-1u)][lane]=v;
    }
    const uint sbad=simd_or(bad);
    if(!lane)sg_bad[sg]=sbad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0u){
        float sum=0.0f;
        #pragma unroll 4
        for(uint k=0u;k<20u;++k){
            const float v0=rv[k];
            const float v1=stage[k*3u+0u][lane];
            const float v2=stage[k*3u+1u][lane];
            const float v3=stage[k*3u+2u][lane];
            sum+=v0*v0;
            sum+=v1*v1;
            sum+=v2*v2;
            sum+=v3*v3;
        }
        sum=simd_sum(sum);
        if(!lane){
            const uint all_bad=sg_bad[0]|sg_bad[1]|sg_bad[2]|sg_bad[3];
            const float denom=sum/2560.0f+p.rms_epsilon;
            const uint abort_flag=(all_bad||nonfin_gdn(sum)||nonfin_gdn(denom))?1u:0u;
            shared_abort=abort_flag;
            shared_inv=abort_flag?0.0f:rsqrt(denom);
            if(abort_flag)bad_gdn(e);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(shared_abort)return;
    const float inv=shared_inv;
    uint wbad=0u;
    #pragma unroll
    for(uint k=0u;k<20u;++k){
        const uint idx=k*128u+uint(tid);
        const float gn=gr[idx];
        wbad|=nonfin_gdn(gn);
        const float out=(rv[k]*inv)*gn;
        wbad|=nonfin_gdn(out);
        yr[idx]=out;
        yb[idx]=round_clean_bf16_gdn(out,wbad);
    }
    if(simd_or(wbad)&&!lane)bad_gdn(e);
}
