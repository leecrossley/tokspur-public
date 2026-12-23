#include "tokspur/prefill_attention.hpp"
#include "tokspur/qsa_prefill_ops.hpp"
#if defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_VERIFY_EIGHT)
#include "tokspur/verify_nax.hpp"
#endif
#include "tokspur/operator_checkpoints.hpp"
#include "tokspur/gguf.hpp"
#include <algorithm>

#if !defined(TOKSPUR_PRIVATE_QSA_PREFILL) || !defined(TOKSPUR_PRIVATE_GDN_CHUNK) || !defined(TOKSPUR_PRIVATE_GROUPED_MM)
#error "attention prefill requires the explicit QSA, shared RMS and layout-aware projection build"
#endif
namespace tokspur {
namespace {
void need(bool okay,const char* why){if(!okay)throw FormatError(why);}
bool prefill_nax_2k(const MetalGraph& g) {
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
    return g.prefill_dense_nax() && g.prefill_grouped_nax();
#else
    static_cast<void>(g); return false;
#endif
}
void geometry(const MetalGraph& g,AttentionLayerShape s,uint32_t base,uint32_t rows){
    const uint32_t max_rows =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        (prefill_nax_2k(g) && g.prefill_nax_4k()) ? 4096u : 2048u;
#else
        2048u;
#endif
    validate_residual_shape(s.residual);need(rows && rows<=max_rows,"attention prefill row bound");
    const bool allow_2k = g.prefill_dense_nax();
    const uint32_t slice_cap = prefill_nax_2k(g) ? 2048u : 512u;
    for(uint32_t off=0;off<rows;off+=slice_cap){const uint32_t c=std::min(slice_cap,rows-off);static_cast<void>(qsa_prefill_plan(base+off,c,c,s.attention,allow_2k));}
    const bool grouped_nax =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        g.prefill_grouped_nax();
#else
        false;
#endif
    const bool nax_4k =
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        grouped_nax && g.prefill_nax_4k();
#else
        false;
#endif
    static_cast<void>(moe_mm_many_bytes(s.moe,std::min(rows,grouped_nax?(nax_4k?4096u:2048u):512u),grouped_nax,nax_4k));
    need(s.residual.channels==s.attention.channels && s.moe.channels==s.attention.channels,"attention prefill channel geometry");
}
std::array<PrefillWeightLayout,10> layouts(AttentionPrefillLayouts l){return {l.query_gate,l.key,l.value,l.output,
    l.moe.gate,l.moe.up,l.moe.down,l.moe.shared_gate,l.moe.shared_up,l.moe.shared_down};}
void matrix(GpuMatrix w,uint32_t columns,uint32_t rows,uint32_t type){
    need(w.encoding==type,"attention prefill projection encoding");const auto& e=encoding(type);
    need(columns%e.elements_per_block==0 && w.view.bytes==checked_mul(checked_mul(columns/e.elements_per_block,e.bytes_per_block),rows),"attention prefill projection extent");
}
void weights(const MetalGraph& g,const AttentionLayerWeights& w,AttentionLayerShape shape,AttentionPrefillLayouts l){
    need(layouts(attention_prefill_layouts(g,w))==layouts(l),"attention prefill registered layout mismatch");
    const auto s=shape.attention;const uint32_t q=s.query_heads*s.head_width,k=s.kv_heads*s.head_width,iq=s.index_heads*s.index_width;
    matrix(w.attention.query_gate,s.channels,q*2,8);matrix(w.attention.key,s.channels,k,8);matrix(w.attention.value,s.channels,k,8);matrix(w.attention.output,q,s.channels,8);
    matrix(w.attention.index_query,s.channels,iq,30);matrix(w.attention.index_key,s.channels,s.index_width,30);
    need(g.prefill_weight_layout(w.attention.index_query.view)==PrefillWeightLayout::gguf && g.prefill_weight_layout(w.attention.index_key.view)==PrefillWeightLayout::gguf,"attention prefill BF16 indexer storage");
}
void row_extent(GpuRowsF32 r,uint32_t n,uint32_t columns){
    need(r.rows==n && r.columns==columns && r.stride_bytes%4==0 && r.stride_bytes>=uint64_t(columns)*4 &&
        r.view.bytes>=checked_add(checked_mul(n-1,r.stride_bytes),uint64_t(columns)*4),"attention prefill borrowed row extent");
}
GpuRowsF32 rows(GpuView v,uint32_t n,uint32_t width){return {v,n,width,uint64_t(width)*4};}
std::array<GpuView,27> weight_views(const AttentionLayerWeights& w){
    const auto& a=w.attention;const auto& m=w.ffn;
    return {w.attention_read.gains,w.attention_read.down.view,w.attention_read.up.view,w.attention_read.inject.view,
        w.ffn_read.gains,w.ffn_read.down.view,w.ffn_read.up.view,w.ffn_read.inject.view,
        a.query_gate.view,a.key.view,a.value.view,a.output.view,a.index_query.view,a.index_key.view,
        a.query_gains,a.key_gains,a.index_query_gains,a.index_key_gains,a.frequencies,
        m.router.view,m.gate.view,m.up.view,m.down.view,m.shared_gate.view,m.shared_up.view,m.shared_down.view,m.shared_router.view};
}
void abort(MetalGraph& g){try{g.abort();}catch(const FormatError&) {}}
}
AttentionPrefillLayouts attention_prefill_layouts(const MetalGraph& g,const AttentionLayerWeights& w){
    const auto& a=w.attention;const auto& m=w.ffn;
    return {g.prefill_weight_layout(a.query_gate.view),g.prefill_weight_layout(a.key.view),g.prefill_weight_layout(a.value.view),g.prefill_weight_layout(a.output.view),
        {g.prefill_weight_layout(m.gate.view),g.prefill_weight_layout(m.up.view),g.prefill_weight_layout(m.down.view),
            g.prefill_weight_layout(m.shared_gate.view),g.prefill_weight_layout(m.shared_up.view),g.prefill_weight_layout(m.shared_down.view)}};
}
void prepare_attention_prefill(MetalGraph& g,const AttentionLayerWeights& w,AttentionLayerShape shape,AttentionPrefillLayouts l){
    geometry(g,shape,0,1);weights(g,w,shape,l);
    prepare_prefill_residual(g,w.attention_read,shape.residual);prepare_prefill_residual(g,w.ffn_read,shape.residual);
    g.prepare_qsa_prefill();for(auto layout:{l.query_gate,l.key,l.value,l.output})g.prepare_dense_mm_q8(layout);
    prepare_moe_mm_many(g,w.ffn,shape.moe,l.moe);
}
uint64_t attention_prefill_dispatches(const MetalGraph& g,const AttentionLayerWeights& w,AttentionLayerShape shape,uint32_t base,uint32_t n,
    uint32_t checkpoint_rows){
    geometry(g,shape,base,n);
    need(checkpoint_rows<n,"attention checkpoint must be inside the prefill");
    const auto l=attention_prefill_layouts(g,w);
    const uint32_t slice_cap = prefill_nax_2k(g) ? 2048u : 512u;
    const bool allow_2k = g.prefill_dense_nax(), nax_qsa = g.nax_qsa_attention_supported(shape.attention), fused_prep = g.qsa_prefill_fused_enabled();
    const uint64_t nax_scratch = nax_qsa ? g.qsa_nax_indexer_scratch_bytes() : 41'943'040ull;
    const uint32_t q_width = shape.attention.query_heads * shape.attention.head_width;
    const uint64_t extra_q8 = (g.dense_mm_q8_dispatches(shape.attention.channels) - 1) +
        (g.dense_mm_q8_dispatches(q_width) - 1);
    uint64_t qsa_total = checkpoint_rows ? 1ull : 0ull;
    for (uint32_t offset = 0; offset < n; offset += slice_cap) {
        const uint32_t chunk = std::min(slice_cap, n - offset);
        const uint64_t qkv_saved = g.can_dense_mm_q8_multiseg({l.query_gate,l.key,l.value}, chunk) ? 2ull : 0ull;
        const bool can_emit_bf16 = nax_qsa && g.can_emit_gdn_gated_bf16(q_width, chunk) &&
            g.dense_mm_q8_dispatches(q_width) == 2u;
        const uint64_t qsa_out_bf16_saved = can_emit_bf16
            ? (1ull + (qsa_nax_r1_fuses_gate_bf16(base + offset, chunk, shape.attention, nax_scratch) ? 1ull : 0ull))
            : 0ull;
        qsa_total = checked_add(qsa_total, qsa_prefill_dispatches(base + offset, chunk, shape.attention, allow_2k, nax_qsa, fused_prep, nax_scratch) + extra_q8 - qkv_saved - qsa_out_bf16_saved);
    }
    const uint64_t hc_saved = can_fuse_prefill_hc_consumer(g, shape.residual, n) ? 1ull : 0ull;
    const uint32_t first_chunk = std::min(slice_cap, n);
    const uint64_t attn_in_bf16_saved = ((n <= slice_cap || (first_chunk % 32u == 0u)) &&
        prefill_residual_emits_input_bf16(g, w.attention_read, shape.residual, n) &&
        !g.can_dense_mm_q8_multiseg({l.query_gate,l.key,l.value}, first_chunk) &&
        g.dense_mm_q8_dispatches(shape.attention.channels) == 2u) ? 1ull : 0ull;
    const uint64_t ffn_in_bf16_saved = (prefill_residual_emits_input_bf16(g, w.ffn_read, shape.residual, n) &&
        moe_mm_many_reuses_input_bf16(g, w.ffn, shape.moe, n)) ? 1ull : 0ull;
    const uint64_t mix_hc_saved = can_fuse_moe_mixture_hc_write(g, shape.moe, shape.residual.branches, shape.residual.channels, n) ? 1ull : 0ull;
    return qsa_total - attn_in_bf16_saved + prefill_residual_dispatches(g,w.attention_read,shape.residual,n)+
        prefill_residual_dispatches(g,w.ffn_read,shape.residual,n)+2ull*prefill_residual_write_dispatches(g,shape.residual,n)-hc_saved+
        moe_mm_many_dispatches(g,w.ffn,shape.moe,n) - ffn_in_bf16_saved - mix_hc_saved;
}
namespace {
// The ordinary QSA kernels read a contiguous cache. Reuse the physical rows
// after the sealed prefix as a staging area, never copying the prefix itself.
// Only complete compression blocks have index keys. A partial block lives
// in the per-sequence FP32 sum, including any contribution from the prefix.
void stage_tail(MetalGraph& g, const QsaCache& cache, const AttentionSequence& seq,
                QsaShape shape, uint32_t base, bool save) {
    const auto start = base + (save ? seq.previous : 0);
    const auto end = base + seq.previous + (save ? seq.rows : 0);
    const auto transfer = [&](GpuView shared, GpuView tail, uint64_t stride, uint32_t group) {
        const auto length = (end / group - start / group) * stride;
        if (!length) return;
        const auto a = g.slice(shared, start / group * stride, length);
        const auto b = g.slice(tail, (start / group - base / group) * stride, length);
        if (save) g.copy_words(a, b);
        else g.copy_words(b, a);
    };
    const uint64_t kv = shape.kv_row_bytes();
    transfer(cache.keys, seq.tail.keys, kv, 1);
    transfer(cache.values, seq.tail.values, kv, 1);
    transfer(cache.index_keys, seq.tail.index_keys, uint64_t(shape.index_width) * 2, shape.compression);
}
GpuRowsF32 encode_sequences(MetalGraph& g, const QsaWeights& w, const QsaPrefillScratch& scratch,
                            const QsaCache& cache, uint32_t base, uint32_t rows,
                            QsaShape shape, QsaPolicy policy, std::span<const AttentionSequence> sequences) {
    const auto q = shape.query_heads * shape.head_width;
    need(!sequences.empty() && sequences.size()<=8, "invalid QSA branch count");
    const auto pitch=sequences.front().pitch;
    // A lookup step may contain four rows per client. Preserve the original
    // co-operative matrix shape by scoring up to eight queries at a time.
    const bool grouped=pitch && rows>1 && rows<=32 && base>=8;
    uint32_t offset = 0, occupied = 0;
    std::array<QsaBranches,4> tiles{};
    for (const auto& seq : sequences) {
        need(seq.rows && seq.rows <= rows - offset && base <= shape.capacity &&
             seq.previous <= shape.capacity - base && seq.rows <= shape.capacity - base - seq.previous,
             "invalid QSA sequence bounds");
        const auto take = [&](GpuRowsF32& x) {
            x.view = g.slice(x.view, x.stride_bytes * offset, x.stride_bytes * seq.rows);
            x.rows = seq.rows;
        };
        auto s = scratch;
        take(s.projected.packed); take(s.projected.key); take(s.projected.value);
        take(s.projected.index_query); take(s.projected.index_key);
        s.gated = g.slice(s.gated, uint64_t(offset) * q * 4, uint64_t(seq.rows) * q * 4);
        need(seq.pitch==pitch, "inconsistent QSA slots");
        QsaBranches branch;
        if (pitch) {
            need(seq.slot<8 && !(occupied & (1u<<seq.slot)) && pitch%4==0 &&
                 seq.previous+seq.rows<=pitch && uint64_t(seq.slot+1)*pitch<=shape.capacity-base,
                 "overlapping or oversized QSA branch");
            occupied |= 1u<<seq.slot;
            branch.root=base;
            branch.count=1;
            branch.end[0]=base+seq.previous+seq.rows;
            branch.shift[0]=pitch*seq.slot;
            if (grouped) {
                const auto cut=[&](GpuView& v,uint32_t width) {
                    v=g.slice(v,uint64_t(offset)*width*4,uint64_t(seq.rows)*width*4);
                };
                cut(s.rotary_query,q);
                cut(s.rotary_index_query,shape.index_heads*shape.index_width);
                cut(s.gate,q);
                for (uint32_t i=0;i<seq.rows;++i) {
                    auto& tile=tiles[(offset+i)/8];
                    tile.root=base;
                    tile.end[tile.count]=base+seq.previous+i+1;
                    tile.shift[tile.count++]=branch.shift[0];
                }
            }
        } else stage_tail(g, cache, seq, shape, base, false);
        encode_qsa_prefill_projected(g, w, s, cache, seq.accepted, seq.candidate,
                                     base + seq.previous, seq.rows, shape, policy, branch, grouped);
        if (!pitch) stage_tail(g, cache, seq, shape, base, true);
        offset += seq.rows;
    }
    need(offset == rows, "incomplete QSA sequence batch");
    if (grouped && shape.query_heads == 24 && rows > 8 && base >= shape.token_budget) {
        const auto active = std::span(tiles).first((rows + 7) / 8);
        uint32_t maximum = 0;
        for (const auto& tile : active)
            maximum = std::max(maximum, *std::max_element(tile.end.begin(), tile.end.begin() + tile.count));
        encode_qsa_branches(g, scratch, cache, maximum - rows, rows, shape, active);
    } else if (grouped) {
        for (uint32_t first=0; first<rows; first+=8) {
            const auto& tile=tiles[first/8];
            const auto maximum=*std::max_element(tile.end.begin(), tile.end.begin()+tile.count);
            auto s=scratch;
            const auto cut=[&](GpuView& view,uint32_t width) {
                view=g.slice(view,uint64_t(first)*width*4,uint64_t(tile.count)*width*4);
            };
            cut(s.rotary_query,q);
            cut(s.rotary_index_query,shape.index_heads*shape.index_width);
            cut(s.gate,q);
            cut(s.gated,q);
            encode_qsa_branches(g,s,cache,maximum-tile.count,tile.count,shape,std::span(&tile,1));
        }
    }
    return {scratch.gated, rows, q, uint64_t(q) * 4};
}
}
void encode_attention_prefill(MetalGraph& g,const AttentionLayerWeights& w,const PrefillLayerScratch& layer,const QsaPrefillScratch& qsa,
    const MoeMmManyScratch& moe,const QsaCache& cache,GpuView accepted,GpuView candidate,GpuRowsF32 input,GpuRowsF32 output,
    uint32_t base,AttentionLayerShape shape,QsaPolicy policy,RouterMode mode,bool normalise,AttentionPrefillLayouts l,GpuView work_sum,
    std::span<const AttentionSequence> sequences,bool attn_prenormed,const NextLayerHcPrenorm* next_prenorm,
    uint32_t checkpoint_rows,GpuView checkpoint_sum){
    try{
        const auto n=input.rows;geometry(g,shape,sequences.empty()?base:0,n);validate_qsa_policy(policy);need(uint32_t(mode)<=1,"attention prefill router mode");
        const uint32_t slice_cap = prefill_nax_2k(g) ? 2048u : 512u;
        need(n<=layer.residual.capacity && qsa.capacity==std::min(layer.residual.capacity,slice_cap) && moe.capacity > 0,"attention prefill shared scratch capacity");
        const uint32_t num_slices=(n+slice_cap-1)/slice_cap;
        need(sequences.empty() || (num_slices==1 && sequences.size()<=8), "QSA batch exceeds one tile");
        need(num_slices==1 || work_sum.owner,"multi-slice attention prefill requires temporary index sum workspace");
        const auto width=shape.residual.branches*shape.residual.channels,c=shape.residual.channels;
        row_extent(input,n,width);row_extent(output,n,width);weights(g,w,shape,l);
        need(layer.intermediate_streams.bytes==uint64_t(layer.residual.capacity)*width*4 && layer.attention_output.bytes==uint64_t(layer.residual.capacity)*c*4 &&
            layer.ffn_output.bytes==layer.attention_output.bytes,"attention prefill shared output capacity");
        const auto protected_views=weight_views(w);std::array<GpuView,32> protected_all{input.view,accepted,cache.keys,cache.values,cache.index_keys};
        std::copy(protected_views.begin(),protected_views.end(),protected_all.begin()+5);
        const auto lv=layer.views();const auto qv=qsa.views();const auto mv=moe.views();
        std::array<GpuView,51> destinations{output.view,candidate};auto at=std::copy(lv.begin(),lv.end(),destinations.begin()+2);
        at=std::copy(qv.begin(),qv.end(),at);at=std::copy(mv.begin(),mv.end(),at);
        if(num_slices>1)*at++=work_sum;
        if(checkpoint_rows){
            need(sequences.empty() && checkpoint_rows<n,"attention checkpoint requires one contiguous prefill and an interior cut");
            need(checkpoint_sum.owner && checkpoint_sum.offset%4==0 && checkpoint_sum.bytes==uint64_t(shape.attention.index_width)*4,
                 "attention checkpoint index sum extent mismatch");
            *at++=checkpoint_sum;
            if(num_slices==1 && work_sum.owner)
                g.validate_disjoint(std::array{work_sum},std::array{checkpoint_sum});
            if(next_prenorm)
                g.validate_disjoint(std::array{next_prenorm->gains,next_prenorm->inject_weights,next_prenorm->normalized,next_prenorm->inject_out},
                                    std::array{checkpoint_sum});
        }else{
            need(!checkpoint_sum.owner && !checkpoint_sum.slot && !checkpoint_sum.offset && !checkpoint_sum.bytes,
                 "attention checkpoint destination without a cut");
        }
        g.validate_disjoint(protected_all,std::span(destinations).first(size_t(at-destinations.begin())));
        const auto all_weights=weight_views(w);g.validate_disjoint(std::span(all_weights).first(27),cache.views());
        const std::array cache_protected{input.view,accepted};g.validate_disjoint(cache_protected,cache.views());
        const auto intermediate=rows(layer.intermediate_streams,n,width),attention_output=rows(layer.attention_output,n,c),ffn_output=rows(layer.ffn_output,n,c);
        if (attn_prenormed) encode_prefill_residual_prenormed(g,w.attention_read,layer.residual,shape.residual,n);
        else encode_prefill_residual(g,w.attention_read,layer.residual,input,shape.residual,policy.rms_epsilon);
        const auto x_all=prefill_residual_input(layer.residual,shape.residual,n);
        for(uint32_t idx=0;idx<num_slices;++idx){
            const uint32_t offset=idx*slice_cap,chunk=std::min(slice_cap,n-offset),rem=num_slices-1-idx;
            const GpuView in_sum=idx==0?accepted:((rem%2==1)?candidate:work_sum);
            const GpuView out_sum=(rem%2==1)?work_sum:candidate;
            const auto x=rows(g.slice(x_all.view,uint64_t(offset)*c*4,uint64_t(chunk)*c*4),chunk,c);
            const auto attn_out_slice=rows(g.slice(layer.attention_output,uint64_t(offset)*c*4,uint64_t(chunk)*c*4),chunk,c);
            const auto p=qsa_prefill_projection_rows(qsa,chunk);
#if defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_VERIFY_EIGHT)
            if (!sequences.empty() && g.verify_nax_active() && verify_nax_dense_q8_seg3_supported(g,
                w.attention.query_gate,w.attention.key,w.attention.value,c,p.packed.columns,p.key.columns,p.value.columns,chunk)) {
                encode_verify_nax_dense_q8_seg3(g,w.attention.query_gate,w.attention.key,w.attention.value,x.view,
                    p.packed.view,p.key.view,p.value.view,c,p.packed.columns,p.key.columns,p.value.columns,chunk);
            } else
#endif
            if (g.can_dense_mm_q8_multiseg({l.query_gate,l.key,l.value},chunk)) {
                g.dense_mm_q8_multiseg3(l.query_gate,w.attention.query_gate.view,l.key,w.attention.key.view,l.value,w.attention.value.view,x,p.packed,p.key,p.value);
                TOKSPUR_OPERATOR_CHECKPOINT(g,"dense_q8","qsa_qkv_multiseg3",{chunk,x.columns,p.packed.columns+p.key.columns+p.value.columns,8});
            } else {
                g.dense_mm_q8(l.query_gate,w.attention.query_gate.view,x,p.packed,g.can_reuse_nax_dense_bf16(x));
                TOKSPUR_OPERATOR_CHECKPOINT(g,"dense_q8","qsa_query_gate",{chunk,x.columns,p.packed.columns,8});
                g.dense_mm_q8(l.key,w.attention.key.view,x,p.key,g.can_reuse_nax_dense_bf16(x));
                TOKSPUR_OPERATOR_CHECKPOINT(g,"dense_q8","qsa_key",{chunk,x.columns,p.key.columns,8});
                g.dense_mm_q8(l.value,w.attention.value.view,x,p.value,g.can_reuse_nax_dense_bf16(x));
                TOKSPUR_OPERATOR_CHECKPOINT(g,"dense_q8","qsa_value",{chunk,x.columns,p.value.columns,8});
            }
            encode_qsa_prefill_indexers(g,w.attention,qsa,x,shape.attention);
            TOKSPUR_OPERATOR_CHECKPOINT(g,"qsa","bf16_indexers",{chunk,x.columns,shape.attention.index_heads,shape.attention.index_width});
            if(checkpoint_rows>offset && checkpoint_rows<=offset+chunk){
                // Keep the full projection partition. The checkpoint reads at most
                // three already projected rows before the slice workspace is reused.
                const uint32_t start=base+offset,count=checkpoint_rows-offset,d=shape.attention.index_width;
                const uint32_t complete=(start+count)/4-start/4;
                g.qsa_prefill_dispatch(QsaPrefillOp::index_pool,std::array{p.index_key.view,in_sum,qsa.pools,checkpoint_sum},
                    {count,d,start,uint32_t(p.index_key.stride_bytes/4),d,complete,4,1});
            }
            const uint32_t q_width = shape.attention.query_heads * shape.attention.head_width;
            const bool emit_qsa_gated_bf16 = sequences.empty() && g.nax_qsa_attention_supported(shape.attention) &&
                g.can_emit_gdn_gated_bf16(q_width, chunk) && g.dense_mm_q8_dispatches(q_width) == 2u;
            const auto gated = !sequences.empty()
                ? encode_sequences(g,w.attention,qsa,cache,base,chunk,shape.attention,policy,sequences)
                : encode_qsa_prefill_projected(g,w.attention,qsa,cache,in_sum,out_sum,base+offset,chunk,shape.attention,policy,{},false,emit_qsa_gated_bf16);
            TOKSPUR_OPERATOR_CHECKPOINT(g,"qsa","core_including_norm_rotary_append_index_selection_attention_gate",{chunk,base+offset,shape.attention.query_heads,shape.attention.head_width});
#if defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_VERIFY_EIGHT)
            if (!sequences.empty() && g.verify_nax_active())
                encode_verify_nax_projection(g, w.attention.output, gated.view, attn_out_slice.view, gated.columns, c, chunk);
            else
#endif
                g.dense_mm_q8(l.output,w.attention.output.view,gated,attn_out_slice,g.can_reuse_nax_dense_bf16(gated));
            TOKSPUR_OPERATOR_CHECKPOINT(g,"dense_q8","qsa_output",{chunk,gated.columns,attn_out_slice.columns,8});
        }
        encode_prefill_residual_write_and_read(g,w.ffn_read,layer.residual,input,attention_output,intermediate,shape.residual,policy.rms_epsilon);
        if (can_fuse_moe_mixture_hc_write(g, shape.moe, shape.residual.branches, shape.residual.channels, n) && moe.capacity >= n) {
            need(intermediate.stride_bytes == uint64_t(width) * 4 && output.stride_bytes == uint64_t(width) * 4,
                "batched HC write requires tight rows");
            const auto res_views = layer.residual.rows.views();
            g.validate_disjoint(res_views, std::array{output.view});
            g.validate_disjoint(std::array{intermediate.view, layer.residual.rows.scales}, std::array{output.view});
            MoeHcWriteFusion hc_fusion{
                g.slice(intermediate.view, 0, uint64_t(n) * width * 4),
                g.slice(layer.residual.rows.scales, 0, uint64_t(n) * shape.residual.branches * 4),
                g.slice(output.view, 0, uint64_t(n) * width * 4),
            };
            if (next_prenorm != nullptr) {
                hc_fusion.next_gains = next_prenorm->gains;
                hc_fusion.next_inject_weights = next_prenorm->inject_weights;
                hc_fusion.next_normalized = next_prenorm->normalized;
                hc_fusion.next_inject_out = next_prenorm->inject_out;
                hc_fusion.next_epsilon = next_prenorm->epsilon;
                hc_fusion.next_bf16_only_norm = next_prenorm->bf16_only_norm;
            }
            encode_moe_mm_many(g,w.ffn,moe,prefill_residual_input(layer.residual,shape.residual,n),ffn_output,shape.moe,mode,normalise,l.moe,&hc_fusion);
        } else {
            need(next_prenorm == nullptr, "inter-layer HC prenorm requires fused MoE mixture HC write");
            encode_moe_mm_many(g,w.ffn,moe,prefill_residual_input(layer.residual,shape.residual,n),ffn_output,shape.moe,mode,normalise,l.moe);
            encode_prefill_residual_write(g,layer.residual,intermediate,ffn_output,output,shape.residual);
        }
    }catch(...){abort(g);throw;}
}
} // namespace tokspur
