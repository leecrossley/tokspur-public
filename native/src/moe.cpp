#include "tokspur/moe.hpp"
#include "tokspur/operator_checkpoints.hpp"
#include "tokspur/gguf.hpp"
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
#include "tokspur/grouped_mm.hpp"
#endif

#include <algorithm>

namespace tokspur {
namespace {
void shape_check(MoeShape shape) {
    if (!shape.channels || shape.channels > 65536 || !shape.hidden || shape.hidden > 65536 || !shape.experts ||
        shape.experts > 4096 || !shape.selected || shape.selected > 64 || shape.selected > shape.experts) throw FormatError("invalid mixture shape");
}
}

std::array<GpuView, 10> MoeScratch::views() const {
    return {logits, indices, weights, gate, up, down, shared_gate, shared_up, shared_down, shared_logit};
}

MoeScratch allocate_moe_scratch(MetalGraph& graph, MoeShape shape) {
    shape_check(shape);
    std::array<GpuView, 10> views{};
    const std::array<uint64_t, 10> counts{shape.experts, shape.selected, shape.selected,
        checked_mul(shape.hidden, shape.selected), checked_mul(shape.hidden, shape.selected), checked_mul(shape.channels, shape.selected),
        shape.hidden, shape.hidden, shape.channels, 1};
    size_t made = 0;
    try {
        for (; made < counts.size(); ++made) views[made] = graph.zeros(checked_mul(counts[made], 4), "mixture scratch");
    } catch (...) {
        for (size_t i = 0; i < made; ++i) graph.release(views[i]);
        throw;
    }
    return {views[0], views[1], views[2], views[3], views[4], views[5], views[6], views[7], views[8], views[9]};
}

void release_moe_scratch(MetalGraph& graph, const MoeScratch& scratch) {
    for (const auto view : scratch.views()) graph.release(view);
}

bool qwen4_raw_direct_moe_supported(const MetalGraph& g, const MoeWeights& w, MoeShape s, uint32_t steps) {
    if (is_planar_moe(g, w, s)) return false;
#if defined(TOKSPUR_PRIVATE_GROUPED_MM) && defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_RAW_DECODE)
    if (steps < 2u || steps > 8u || g.raw_decode_enabled() || !g.raw_q4k_moe_direct_ready() ||
        g.planar_matrix_shape(w.gate.view) || g.planar_matrix_shape(w.up.view) || g.planar_matrix_shape(w.down.view) ||
        w.gate.encoding != 12u || g.prefill_weight_layout(w.gate.view) != PrefillWeightLayout::gguf) return false;
    const uint64_t act_bytes = uint64_t(steps) * s.selected * std::max(s.channels, s.hidden) * sizeof(float);
    return g.use_raw_q4_k_moe(w.up.encoding, g.prefill_weight_layout(w.up.view), w.down.encoding,
        g.prefill_weight_layout(w.down.view), s.channels, s.hidden, s.experts, act_bytes);
#else
    static_cast<void>(g);
    static_cast<void>(steps);
    return false;
#endif
}

bool qwen4_known_moe_batch_supported(const MetalGraph& g, const MoeWeights& w, MoeShape s, uint32_t steps) {
    if (steps < 2u || steps > 8u || w.gate.encoding != 12u || w.up.encoding != 12u || w.down.encoding != 12u ||
        w.router.encoding != 0u || w.shared_router.encoding != 0u || w.shared_gate.encoding != 8u ||
        w.shared_up.encoding != 8u || w.shared_down.encoding != 8u || s.experts != 256u || s.selected != 8u ||
        s.channels < 128u || s.channels % 128u || s.channels > 2560u || s.hidden < 32u || s.hidden % 32u) return false;
    if (is_planar_moe(g, w, s)) return true;
    return !g.raw_decode_enabled() && !g.planar_matrix_shape(w.gate.view) && !g.planar_matrix_shape(w.up.view) &&
        !g.planar_matrix_shape(w.down.view) && s.channels % 256u == 0 && s.hidden % 256u == 0;
}

void encode_qwen4_known_moe_rows(MetalGraph& g, const MoeWeights& w, const MoeScratch& moe,
    GpuView input, GpuView output, MoeShape shape, RouterMode mode, bool normalise, uint32_t steps) {
    const uint32_t c = shape.channels, h = shape.hidden, e = shape.experts, k = shape.selected;
    const auto active_in = g.slice(input, 0, uint64_t(steps) * c * 4);
    const auto active_out = g.slice(output, 0, uint64_t(steps) * c * 4);
    const auto active_logits = g.slice(moe.logits, 0, uint64_t(steps) * e * 4);
    const auto active_slogit = g.slice(moe.shared_logit, 0, uint64_t(steps) * 4);
    const auto active_indices = g.slice(moe.indices, 0, uint64_t(steps) * k * 4);
    const auto active_weights = g.slice(moe.weights, 0, uint64_t(steps) * k * 4);
    const auto active_gate = g.slice(moe.gate, 0, uint64_t(steps) * k * h * 4);
    const auto active_down = g.slice(moe.down, 0, uint64_t(steps) * k * c * 4);
    const auto active_sgate = g.slice(moe.shared_gate, 0, uint64_t(steps) * h * 4);
    const auto active_sup = g.slice(moe.shared_up, 0, uint64_t(steps) * h * 4);
    const auto active_sdown = g.slice(moe.shared_down, 0, uint64_t(steps) * c * 4);
    g.verify_fused_router_topk_shared_qwen4_f32(
        w.router.view, w.shared_router.view,
        {active_in, steps, c, uint64_t(c) * 4},
        {active_logits, steps, e, uint64_t(e) * 4},
        {active_slogit, steps, 1u, 4ull},
        active_indices, active_weights, k, mode, normalise);
    const GpuRowsF32 inputs{active_in, steps, c, uint64_t(c) * 4};
    const GpuRowsF32 gates{active_gate, steps * k, h, uint64_t(h) * 4};
    const GpuRowsF32 downs{active_down, steps * k, c, uint64_t(c) * 4};
    if (is_planar_moe(g, w, shape)) {
        g.planar_moe_q4k_direct_m8(w.gate.view, w.up.view, w.down.view, active_indices, inputs, gates, downs,
            e, k, MetalGraph::RawQ4kReduction::scalar_gemv);
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
    } else if (qwen4_raw_direct_moe_supported(g, w, shape, steps)) {
        g.raw_moe_q4k_direct_m8(w.gate.view, w.up.view, w.down.view, active_indices, inputs, gates, downs,
            e, k, MetalGraph::RawQ4kReduction::scalar_gemv);
#endif
    } else {
        const auto active_up = g.slice(moe.up, 0, active_gate.bytes);
        g.routed_gemv(w.gate.encoding, w.gate.view, active_indices, active_in, active_gate, c, h, e, true, steps);
        g.routed_gemv(w.up.encoding, w.up.view, active_indices, active_in, active_up, c, h, e, true, steps);
        g.swiglu(active_gate, active_up, active_gate);
        g.routed_gemv(w.down.encoding, w.down.view, active_indices, active_gate, active_down, h, c, e, false, steps);
    }
    const auto project = [&](GpuMatrix weights, GpuView src, GpuView dst, uint32_t cols, uint32_t rows) {
        for (uint32_t at = 0; at < steps;) {
            const uint32_t n = g.q8_many_width(steps - at);
            g.q8_matvec_many(weights.view, g.slice(src, uint64_t(at) * cols * 4, uint64_t(n) * cols * 4),
                g.slice(dst, uint64_t(at) * rows * 4, uint64_t(n) * rows * 4), cols, rows, n);
            at += n;
        }
    };
    project(w.shared_gate, active_in, active_sgate, c, h);
    project(w.shared_up, active_in, active_sup, c, h);
    g.swiglu(active_sgate, active_sup, active_sgate);
    project(w.shared_down, active_sgate, active_sdown, h, c);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
    g.prefill_mixture_batch(active_down, active_weights, active_sdown, active_slogit,
        {active_out, steps, c, uint64_t(c) * 4}, k);
#else
    static_cast<void>(active_out);
    throw FormatError("known-row MoE requires the prepared batch mixture");
#endif
}

void encode_moe(MetalGraph& graph, const MoeWeights& w, const MoeScratch& s, GpuView input, GpuView output,
                 MoeShape shape, RouterMode mode, bool normalize_selected
#ifdef TOKSPUR_PRIVATE_ROUTE_LOCK
                 , uint32_t route_row_offset
#endif
                 ) {
    shape_check(shape);

        TOKSPUR_OPERATOR_CHECKPOINT(graph,"unclassified","before_router",{shape.channels,shape.experts,1,0});
    graph.gemv(w.router.encoding, w.router.view, input, s.logits, shape.channels, shape.experts);
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","router_f32",{shape.channels,shape.experts,1,0});
    graph.route(s.logits, s.indices, s.weights, shape.selected, mode, normalize_selected);
#ifdef TOKSPUR_PRIVATE_ROUTE_LOCK
    graph.route_lock_rows(s.logits,s.indices,s.weights,1,shape.channels,shape.experts,shape.selected,route_row_offset);
#endif
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","topk",{shape.experts,shape.selected,1,0});
    if (is_planar_moe(graph, w, shape)) {
        if (w.gate.encoding == 12u && w.down.encoding == 12u) {
            graph.planar_moe_q4k_direct_m8(
                w.gate.view, w.up.view, w.down.view, s.indices,
                {input, 1, shape.channels, uint64_t(shape.channels) * 4},
                {s.gate, shape.selected, shape.hidden, uint64_t(shape.hidden) * 4},
                {s.down, shape.selected, shape.channels, uint64_t(shape.channels) * 4},
                shape.experts, shape.selected, MetalGraph::RawQ4kReduction::scalar_gemv);
        } else {
            graph.planar_moe_routed_m8(
                w.gate.view, w.up.view, w.down.view, s.indices,
                {input, 1, shape.channels, uint64_t(shape.channels) * 4},
                {s.gate, shape.selected, shape.hidden, uint64_t(shape.hidden) * 4},
                {s.down, shape.selected, shape.channels, uint64_t(shape.channels) * 4},
                shape.experts, shape.selected);
        }
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","down_routed_gemv",{shape.hidden,shape.channels,shape.selected,shape.experts});
    } else {
        graph.routed_gemv(w.gate.encoding, w.gate.view, s.indices, input, s.gate, shape.channels, shape.hidden, shape.experts, true);
            TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","gate_routed_gemv",{shape.channels,shape.hidden,shape.selected,shape.experts});
        graph.routed_gemv(w.up.encoding, w.up.view, s.indices, input, s.up, shape.channels, shape.hidden, shape.experts, true);
            TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","up_routed_gemv",{shape.channels,shape.hidden,shape.selected,shape.experts});
        graph.swiglu(s.gate, s.up, s.gate);
            TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","expert_activation_multiply",{shape.hidden,shape.selected,1,0});
        graph.routed_gemv(w.down.encoding, w.down.view, s.indices, s.gate, s.down, shape.hidden, shape.channels, shape.experts, false);
            TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","down_routed_gemv",{shape.hidden,shape.channels,shape.selected,shape.experts});
    }
    graph.gemv(w.shared_gate.encoding, w.shared_gate.view, input, s.shared_gate, shape.channels, shape.hidden);
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","shared_gate_gemv",{shape.channels,shape.hidden,1,0});
    graph.gemv(w.shared_up.encoding, w.shared_up.view, input, s.shared_up, shape.channels, shape.hidden);
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","shared_up_gemv",{shape.channels,shape.hidden,1,0});
    graph.swiglu(s.shared_gate, s.shared_up, s.shared_gate);
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","shared_activation_multiply",{shape.hidden,1,0,0});
    graph.gemv(w.shared_down.encoding, w.shared_down.view, s.shared_gate, s.shared_down, shape.hidden, shape.channels);
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","shared_down_gemv",{shape.hidden,shape.channels,1,0});
    graph.gemv(w.shared_router.encoding, w.shared_router.view, input, s.shared_logit, shape.channels, 1);
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","shared_router_f32",{shape.channels,1,0,0});
    graph.mixture(s.down, s.weights, s.shared_down, s.shared_logit, output);
        TOKSPUR_OPERATOR_CHECKPOINT(graph,"moe","mixture",{shape.channels,shape.selected,1,0});
}

} // namespace tokspur
