#pragma once
#include "tokspur/prefill_residual.hpp"
#include "tokspur/qsa_prefill.hpp"
#include "tokspur/moe_mm_many.hpp"

namespace tokspur {
struct AttentionPrefillLayouts {
    PrefillWeightLayout query_gate=PrefillWeightLayout::gguf,key=PrefillWeightLayout::gguf,value=PrefillWeightLayout::gguf,output=PrefillWeightLayout::gguf;
    MoeMmLayouts moe;
};
// Query each complete registered matrix. Layouts are explicit inputs to preparation and encoding, never inferred from an engine-wide flag.
AttentionPrefillLayouts attention_prefill_layouts(const MetalGraph&,const AttentionLayerWeights&);
void prepare_attention_prefill(MetalGraph&,const AttentionLayerWeights&,AttentionLayerShape,AttentionPrefillLayouts);
uint64_t attention_prefill_dispatches(const MetalGraph&,const AttentionLayerWeights&,AttentionLayerShape,uint32_t base,uint32_t rows,
    uint32_t checkpoint_rows = 0);
// Borrowed shared layer, QSA and MoE scratch. The outer owner allocates/prepares while idle and owns submission, drain, physical cache rollback and all-layer publication.
struct AttentionSequence {
    uint32_t rows, previous;
    GpuView accepted, candidate;
    QsaCache tail;
    // Zero retains the contiguous fallback when the cache is near capacity.
    uint32_t slot = 0, pitch = 0;
};
// For a single contiguous sequence, 0 < checkpoint_rows < streams.rows also writes
// the incomplete FP32 index sum at base + checkpoint_rows to a separate destination.
// A compression boundary writes zero. The full candidate and cache are unaffected.
void encode_attention_prefill(MetalGraph&,const AttentionLayerWeights&,const PrefillLayerScratch&,const QsaPrefillScratch&,
    const MoeMmManyScratch&,const QsaCache&,GpuView accepted_sum,GpuView candidate_sum,GpuRowsF32 streams,GpuRowsF32 output,
    uint32_t base,AttentionLayerShape,QsaPolicy,RouterMode,bool normalize_selected,AttentionPrefillLayouts,GpuView work_sum={},
    std::span<const AttentionSequence> sequences = {},
    bool attn_prenormed = false, const NextLayerHcPrenorm* next_prenorm = nullptr,
    uint32_t checkpoint_rows = 0, GpuView checkpoint_sum = {});
} // namespace tokspur
