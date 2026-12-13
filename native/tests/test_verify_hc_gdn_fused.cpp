#include "tokspur/expert_lanes.hpp"
#include "tokspur/graph.hpp"
#include "tokspur/grouped_mm.hpp"
#include "tokspur/verify_nax.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <random>
#include <span>
#include <utility>
#include <vector>

using namespace tokspur;

namespace {

void check(bool ok, const char* why) {
    if (!ok) throw FormatError(why);
}

template <class F>
void rejects(F&& action, const char* why) {
    try {
        action();
    } catch (const FormatError&) {
        return;
    }
    throw FormatError(why);
}

uint16_t f32_to_f16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = int32_t((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    mant = (mant + 0x00001000u) >> 13;
    if (mant == 0x0400u) return uint16_t(sign | uint32_t(exp + 1) << 10);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant & 0x03ffu));
}

std::vector<std::byte> make_q8_gguf_matrix(uint32_t rows, uint32_t cols, uint32_t seed) {
    check(cols % 32u == 0u, "Q8_0 cols must be multiple of 32");
    const uint32_t blocks_per_row = cols / 32u;
    const size_t row_bytes = size_t(blocks_per_row) * 34u;
    std::vector<std::byte> out(size_t(rows) * row_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-95, 95);
    std::uniform_int_distribution<int> sdist(1, 12);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            std::byte* blk = out.data() + size_t(r) * row_bytes + size_t(b) * 34u;
            const uint16_t d = f32_to_f16_bits(float(sdist(rng)) * (1.0f / 512.0f));
            std::memcpy(blk, &d, sizeof(d));
            for (uint32_t q = 0; q < 32u; ++q) {
                const int8_t v = int8_t(qdist(rng));
                std::memcpy(blk + 2 + q, &v, 1);
            }
        }
    }
    return out;
}

std::vector<float> make_f32_vector(size_t count, uint32_t seed, float scale = 0.25f) {
    std::vector<float> out(count);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& v : out) {
        v = dist(rng);
        if (!std::isfinite(v) || std::fpclassify(v) == FP_SUBNORMAL) v = 0.125f;
    }
    return out;
}

uint32_t float_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

void assert_exact_f32(std::span<const float> a, std::span<const float> b, const char* what) {
    check(a.size() == b.size(), what);
    for (size_t i = 0; i < a.size(); ++i) {
        if (float_bits(a[i]) != float_bits(b[i])) {
            std::cerr << what << " mismatch at " << i << ": baseline=" << a[i] << " fused=" << b[i]
                      << " diff=" << std::fabs(a[i] - b[i]) << '\n';
            throw FormatError(what);
        }
    }
}

void run_parity_suite(const char* metallib, PrefillWeightLayout layout, uint32_t small_splits) {
    constexpr ResidualShape rshape{4u, 2560u, 320u};
    constexpr GdnShape gshape{2560u, 16u, 16u, 128u, 128u, 4u};
    constexpr GdnPolicy gpol{0.0883883476f, 1e-6f, L2Mode::add_squared_epsilon, 1e-6f};
    constexpr uint32_t stream_width = rshape.branches * rshape.channels; // 10240
    constexpr uint32_t max_steps = 8u;
    constexpr uint32_t test_vocab = 4096u;
    constexpr float eps = 1e-6f;

    const auto down_gguf = make_q8_gguf_matrix(rshape.rank, stream_width, 0x101u);
    const auto up_gguf = make_q8_gguf_matrix(stream_width, rshape.rank, 0x102u);
    const auto out_gguf = make_q8_gguf_matrix(test_vocab, rshape.channels, 0x103u);

    std::vector<std::byte> down_bytes = down_gguf;
    std::vector<std::byte> up_bytes = up_gguf;
    std::vector<std::byte> out_bytes = out_gguf;
    if (layout == PrefillWeightLayout::q8_lanes_v1) {
        const auto dl = lanes::row_layout(8, stream_width);
        const auto ul = lanes::row_layout(8, rshape.rank);
        const auto ol = lanes::row_layout(8, rshape.channels);
        down_bytes.assign(down_gguf.size(), std::byte{0});
        up_bytes.assign(up_gguf.size(), std::byte{0});
        out_bytes.assign(out_gguf.size(), std::byte{0});
        lanes::pack_rows(dl, down_gguf, down_bytes);
        lanes::pack_rows(ul, up_gguf, up_bytes);
        lanes::pack_rows(ol, out_gguf, out_bytes);
    }

    const auto gains_f32 = make_f32_vector(stream_width, 0x201u, 0.5f);
    const auto inject_f32 = make_f32_vector(size_t(rshape.branches) * stream_width, 0x202u, 0.05f);
    const auto streams_f32 = make_f32_vector(size_t(max_steps) * stream_width, 0x203u, 0.75f);
    const auto branch_out_f32 = make_f32_vector(size_t(max_steps) * rshape.channels, 0x204u, 0.5f);
    const auto scales_in_f32 = make_f32_vector(size_t(max_steps) * rshape.branches, 0x205u, 0.4f);

    const auto alpha_w_f32 = make_f32_vector(size_t(gshape.value_heads) * gshape.channels, 0x301u, 0.05f);
    const auto beta_w_f32 = make_f32_vector(size_t(gshape.value_heads) * gshape.channels, 0x302u, 0.05f);
    auto neg_rates_f32 = make_f32_vector(gshape.value_heads, 0x303u, 0.5f);
    for (float& v : neg_rates_f32) v = -std::fabs(v) - 0.05f;
    const auto dt_bias_f32 = make_f32_vector(gshape.value_heads, 0x304u, 0.2f);
    const auto gdn_in_f32 = make_f32_vector(size_t(max_steps) * gshape.channels, 0x305u, 0.6f);

    auto build_and_run = [&](bool fused_enabled, uint32_t steps,
                             std::vector<float>& read_input_out, std::vector<float>& read_scales_out,
                             std::vector<float>& write_dest_out, std::vector<float>& write_rms_dest_out,
                             std::vector<float>& write_rms_norm_out, std::vector<float>& gdn_decay_out,
                             std::vector<float>& gdn_wgate_out, std::vector<float>& final_mixed_out,
                             std::vector<float>& final_logits_out, uint64_t& total_dispatches, double& gpu_ms) {
        MetalGraph g(metallib, 256ull << 20);
        g.configure_block_gemv(1u);
        g.configure_small_gemv(small_splits);
        g.configure_verify_nax(true);
        g.configure_verify_hc_gdn_fused(fused_enabled);
        g.prepare_q8_matvec_many_all();
        g.prepare_gdn_chunk();
        if (small_splits == 16u) g.prepare_hc_rows();
        const std::array<std::pair<uint32_t, PrefillWeightLayout>, 0> no_moe{};
        g.prepare_verify_nax(no_moe);
        if (fused_enabled) g.prepare_verify_hc_gdn_fused();

        const auto w_down = g.upload(down_bytes, "hc.down", true);
        const auto w_up = g.upload(up_bytes, "hc.up", true);
        const auto w_out = g.upload(out_bytes, "final.out", true);
        if (layout == PrefillWeightLayout::q8_lanes_v1) {
            g.register_lane_matrix(w_down, {8u, stream_width, rshape.rank, 1u});
            g.register_lane_matrix(w_up, {8u, rshape.rank, stream_width, 1u});
            g.register_lane_matrix(w_out, {8u, rshape.channels, test_vocab, 1u});
        }
        const auto w_gains = g.upload(std::as_bytes(std::span(gains_f32)), "hc.gains", true);
        const auto w_inject = g.upload(std::as_bytes(std::span(inject_f32)), "hc.inject", true);

        const ResidualWeights rweights{w_gains, GpuMatrix{w_down, 8u}, GpuMatrix{w_up, 8u}, GpuMatrix{w_inject, 0u}};
        const MixerWeights mweights{w_gains, GpuMatrix{w_down, 8u}, GpuMatrix{w_up, 8u}};
        ResidualScratch rscratch{
            g.zeros(uint64_t(max_steps) * stream_width * 4u, "r.norm"),
            g.zeros(uint64_t(max_steps) * rshape.rank * 4u, "r.bot"),
            g.zeros(uint64_t(max_steps) * stream_width * 4u, "r.scores"),
            g.zeros(uint64_t(max_steps) * 16u * rshape.branches * 4u, "r.inject"),
            g.zeros(uint64_t(max_steps) * rshape.channels * 4u, "r.input"),
            g.zeros(uint64_t(max_steps) * rshape.branches * 4u, "r.scales"),
        };

        const auto streams_gpu = g.upload(std::as_bytes(std::span(streams_f32)), "streams", false);
        const auto branch_out_gpu = g.upload(std::as_bytes(std::span(branch_out_f32)), "branch_out", false);
        const auto scales_in_gpu = g.upload(std::as_bytes(std::span(scales_in_f32)), "scales_in", false);
        const auto write_dest_gpu = g.zeros(uint64_t(max_steps) * stream_width * 4u, "write_dest");
        const auto write_rms_streams_gpu = g.upload(std::as_bytes(std::span(streams_f32)), "write_rms_streams", false);
        const auto write_rms_norm_gpu = g.zeros(uint64_t(max_steps) * stream_width * 4u, "write_rms_norm");
        const auto final_mixed_gpu = g.zeros(uint64_t(max_steps) * rshape.channels * 4u, "final_mixed");
        const auto final_logits_gpu = g.zeros(uint64_t(max_steps) * test_vocab * 4u, "final_logits");

        const auto w_alpha = g.upload(std::as_bytes(std::span(alpha_w_f32)), "gdn.alpha", true);
        const auto w_beta = g.upload(std::as_bytes(std::span(beta_w_f32)), "gdn.beta", true);
        const auto w_neg = g.upload(std::as_bytes(std::span(neg_rates_f32)), "gdn.neg", true);
        const auto w_dtb = g.upload(std::as_bytes(std::span(dt_bias_f32)), "gdn.dtb", true);
        const auto gdn_in_gpu = g.upload(std::as_bytes(std::span(gdn_in_f32)), "gdn.in");

        GdnWeights gweights{};
        gweights.alpha = GpuMatrix{w_alpha, 0u};
        gweights.beta = GpuMatrix{w_beta, 0u};
        gweights.negative_rates = w_neg;
        gweights.dt_bias = w_dtb;

        GdnScratch gscratch{};
        gscratch.alpha = g.zeros(uint64_t(max_steps) * gshape.value_heads * 4u, "gdn.s_alpha");
        gscratch.beta = g.zeros(uint64_t(max_steps) * gshape.value_heads * 4u, "gdn.s_beta");
        gscratch.decay = g.zeros(uint64_t(max_steps) * gshape.value_heads * 4u, "gdn.s_decay");
        gscratch.write_gate = g.zeros(uint64_t(max_steps) * gshape.value_heads * 4u, "gdn.s_wgate");

        const uint64_t exp_read = verify_nax_residual_read_dispatches(g, rweights, rshape, steps);
        const uint64_t exp_write = verify_nax_residual_write_dispatches(g, rshape, steps);
        const uint64_t exp_final = verify_nax_final_dispatches(g, mweights, GpuMatrix{w_out, 8u}, rscratch, rshape, test_vocab, steps);
        const uint64_t exp_gates = fused_enabled ? 1ull : 2ull;

        const auto encode_suite = [&]() {
            g.begin();
            {
                VerifyNaxScopeGuard scope(g, true);
                encode_verify_nax_residual_read(g, rweights, rscratch, streams_gpu, rshape, steps, eps);
                encode_verify_nax_residual_write(g, streams_gpu, branch_out_gpu, scales_in_gpu, write_dest_gpu, rshape, steps);
                encode_verify_nax_gdn_f32_gates(g, gweights, gscratch, gdn_in_gpu, gshape, gpol, steps);
                encode_verify_nax_final_logits(g, mweights, GpuMatrix{w_out, 8u}, rscratch, streams_gpu, final_mixed_gpu,
                                               final_logits_gpu, rshape, test_vocab, steps, eps);
            }
            return g.submit();
        };
        const BatchResult single_batch = encode_suite();
        check(single_batch.dispatches == exp_read + exp_write + exp_gates + exp_final,
              "verify_nax dispatch prediction differed from actual submitted dispatches");
        total_dispatches = single_batch.dispatches;

        // Time a realistic 30-sublayer verify command buffer so GPU clocks reach steady state.
        const auto encode_timed_stack = [&]() {
            g.begin();
            {
                VerifyNaxScopeGuard scope(g, true);
                for (uint32_t l = 0; l < 30u; ++l) {
                    encode_verify_nax_residual_read(g, rweights, rscratch, streams_gpu, rshape, steps, eps);
                    encode_verify_nax_gdn_f32_gates(g, gweights, gscratch, gdn_in_gpu, gshape, gpol, steps);
                    encode_verify_nax_residual_write(g, streams_gpu, branch_out_gpu, scales_in_gpu, write_dest_gpu, rshape, steps);
                }
                encode_verify_nax_final_logits(g, mweights, GpuMatrix{w_out, 8u}, rscratch, streams_gpu, final_mixed_gpu,
                                               final_logits_gpu, rshape, test_vocab, steps, eps);
            }
            return g.submit();
        };
        for (uint32_t w = 0; w < 6u; ++w) static_cast<void>(encode_timed_stack());
        double sum_ms = 0.0;
        constexpr uint32_t timed_iters = 16u;
        for (uint32_t it = 0; it < timed_iters; ++it) {
            sum_ms += encode_timed_stack().gpu_ms;
        }
        gpu_ms = sum_ms / timed_iters;

        // Re-run single_batch once before readback so output buffers reflect the single-pass values.
        static_cast<void>(encode_suite());

        // Also test in-place write + RMS fusion against separate per-row residual_write + rms_rows.
        g.begin();
        const auto active_wrms = g.slice(write_rms_streams_gpu, 0, uint64_t(steps) * stream_width * 4u);
        const auto active_wnorm = g.slice(write_rms_norm_gpu, 0, uint64_t(steps) * stream_width * 4u);
        if (fused_enabled) {
            g.verify_fused_hc_write_rms_rows(active_wrms,
                                             g.slice(branch_out_gpu, 0, uint64_t(steps) * rshape.channels * 4u),
                                             g.slice(scales_in_gpu, 0, uint64_t(steps) * rshape.branches * 4u),
                                             w_gains, active_wrms, active_wnorm,
                                             rshape.branches, rshape.channels, steps, eps, false);
        } else {
            for (uint32_t t = 0; t < steps; ++t) {
                const auto s_t = g.slice(write_rms_streams_gpu, uint64_t(t) * stream_width * 4u, stream_width * 4u);
                const auto v_t = g.slice(branch_out_gpu, uint64_t(t) * rshape.channels * 4u, rshape.channels * 4u);
                const auto c_t = g.slice(scales_in_gpu, uint64_t(t) * rshape.branches * 4u, rshape.branches * 4u);
                g.residual_write(s_t, v_t, c_t, s_t);
            }
            g.rms_rows(GpuRowsF32{active_wrms, steps, stream_width, uint64_t(stream_width) * 4u}, w_gains,
                       GpuRowsF32{active_wnorm, steps, stream_width, uint64_t(stream_width) * 4u}, rshape.channels, eps, false);
        }
        static_cast<void>(g.submit());

        read_input_out.resize(size_t(steps) * rshape.channels);
        read_scales_out.resize(size_t(steps) * rshape.branches);
        write_dest_out.resize(size_t(steps) * stream_width);
        write_rms_dest_out.resize(size_t(steps) * stream_width);
        write_rms_norm_out.resize(size_t(steps) * stream_width);
        gdn_decay_out.resize(size_t(steps) * gshape.value_heads);
        gdn_wgate_out.resize(size_t(steps) * gshape.value_heads);
        final_mixed_out.resize(size_t(steps) * rshape.channels);
        final_logits_out.resize(size_t(steps) * test_vocab);

        g.read(g.slice(rscratch.input, 0, read_input_out.size() * 4u), std::as_writable_bytes(std::span(read_input_out)));
        g.read(g.slice(rscratch.scales, 0, read_scales_out.size() * 4u), std::as_writable_bytes(std::span(read_scales_out)));
        g.read(g.slice(write_dest_gpu, 0, write_dest_out.size() * 4u), std::as_writable_bytes(std::span(write_dest_out)));
        g.read(g.slice(write_rms_streams_gpu, 0, write_rms_dest_out.size() * 4u), std::as_writable_bytes(std::span(write_rms_dest_out)));
        g.read(g.slice(write_rms_norm_gpu, 0, write_rms_norm_out.size() * 4u), std::as_writable_bytes(std::span(write_rms_norm_out)));
        g.read(g.slice(gscratch.alpha, 0, gdn_decay_out.size() * 4u), std::as_writable_bytes(std::span(gdn_decay_out)));
        g.read(g.slice(gscratch.beta, 0, gdn_wgate_out.size() * 4u), std::as_writable_bytes(std::span(gdn_wgate_out)));
        g.read(g.slice(final_mixed_gpu, 0, final_mixed_out.size() * 4u), std::as_writable_bytes(std::span(final_mixed_out)));
        g.read(g.slice(final_logits_gpu, 0, final_logits_out.size() * 4u), std::as_writable_bytes(std::span(final_logits_out)));
    };

    for (uint32_t steps : {2u, 3u, 4u, 7u, 8u}) {
        std::vector<float> ref_in, ref_sc, ref_wr, ref_wrd, ref_wrn, ref_dec, ref_wg, ref_mix, ref_log;
        std::vector<float> fus_in, fus_sc, fus_wr, fus_wrd, fus_wrn, fus_dec, fus_wg, fus_mix, fus_log;
        uint64_t ref_disp = 0, fus_disp = 0;
        double ref_ms = 0.0, fus_ms = 0.0;

        build_and_run(false, steps, ref_in, ref_sc, ref_wr, ref_wrd, ref_wrn, ref_dec, ref_wg, ref_mix, ref_log, ref_disp, ref_ms);
        build_and_run(true, steps, fus_in, fus_sc, fus_wr, fus_wrd, fus_wrn, fus_dec, fus_wg, fus_mix, fus_log, fus_disp, fus_ms);

        assert_exact_f32(ref_in, fus_in, "HC residual_read input 0-ULP parity failed");
        assert_exact_f32(ref_sc, fus_sc, "HC residual_read scales 0-ULP parity failed");
        assert_exact_f32(ref_wr, fus_wr, "HC residual_write 0-ULP parity failed");
        assert_exact_f32(ref_wrd, fus_wrd, "HC write_rms_rows destination 0-ULP parity failed");
        assert_exact_f32(ref_wrn, fus_wrn, "HC write_rms_rows normalized 0-ULP parity failed");
        assert_exact_f32(ref_dec, fus_dec, "GDN alpha/decay 0-ULP parity failed");
        assert_exact_f32(ref_wg, fus_wg, "GDN beta/write_gate 0-ULP parity failed");
        assert_exact_f32(ref_mix, fus_mix, "Final mixer output 0-ULP parity failed");
        assert_exact_f32(ref_log, fus_log, "Final logits 0-ULP parity failed");
        check(fus_disp < ref_disp, "fused verify_hc_gdn did not reduce dispatches");

        if (steps == 3u || steps == 4u || steps == 8u) {
            std::cout << "verify_hc_gdn_fused [" << (layout == PrefillWeightLayout::q8_lanes_v1 ? "q8_lanes_v1" : "gguf")
                      << ", split=" << small_splits << ", m=" << steps << "]: 0-ULP exact | 1-layer dispatches "
                      << ref_disp << " -> " << fus_disp << " | 30-sublayer gpu_ms " << ref_ms << " -> " << fus_ms << '\n';
        }
    }
}

void test_packed_hc_split(const char* metallib) {
    MetalGraph g(metallib, 64ull << 20);
    g.configure_verify_hc_gdn_fused(true);
    g.prepare_verify_hc_gdn_fused();
    constexpr uint32_t rank = 256, branches = 4;
    for (uint32_t tokens : {1u, 4u, 6u, 16u}) {
        auto input = make_f32_vector(tokens * (rank + branches), tokens, 4.0f);
        const auto packed = g.upload(std::as_bytes(std::span(input)), "packed HC", false);
        std::vector<float> low(tokens * rank), logits(tokens * branches), scales(tokens * branches);
        const auto down = g.zeros(low.size() * sizeof(float), "HC down");
        const auto raw = g.zeros(logits.size() * sizeof(float), "HC logits");
        const auto gate = g.zeros(scales.size() * sizeof(float), "HC scales");
        g.begin();
        g.verify_fused_hc_split(packed, down, raw, gate, rank, branches, tokens);
        static_cast<void>(g.submit());
        g.read(down, std::as_writable_bytes(std::span(low)));
        g.read(raw, std::as_writable_bytes(std::span(logits)));
        g.read(gate, std::as_writable_bytes(std::span(scales)));
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t col = 0; col < rank + branches; ++col) {
                const float value = input[t * (rank + branches) + col];
                const float x = value / branches;
                const float sigmoid = 1.0f / (1.0f + std::exp(-x));
                if (col < rank) {
                    check(std::abs(low[t * rank + col] - x * sigmoid) < 1e-5f, "packed HC bottleneck mismatch");
                } else {
                    const auto at = t * branches + col - rank;
                    check(logits[at] == value && std::abs(scales[at] - 2.0f * sigmoid) < 1e-6f,
                        "packed HC injection mismatch");
                }
            }
        }
        input.back() = std::numeric_limits<float>::quiet_NaN();
        g.write(packed, std::as_bytes(std::span(input)));
        rejects([&] {
            g.begin();
            g.verify_fused_hc_split(packed, down, raw, gate, rank, branches, tokens);
            static_cast<void>(g.submit());
        }, "packed HC split accepted a nonfinite logit");
        for (const auto view : {gate, raw, down, packed}) g.release(view);
    }
}

void test_sticky_nonfinite_guards(const char* metallib) {
    MetalGraph g(metallib, 64ull << 20);
    g.configure_verify_hc_gdn_fused(true);
    g.prepare_verify_hc_gdn_fused();
    const auto initial_bytes = g.memory().live_bytes;

    // 1. Non-finite input in verify_fused_hc_q8 must trip sticky error_flag.
    auto w_bytes = make_q8_gguf_matrix(320u, 10240u, 0x901u);
    const auto w_gpu = g.upload(w_bytes, "bad_test.w", true);
    auto x_f32 = make_f32_vector(2u * 10240u, 0x902u);
    x_f32[10240u + 77u] = std::numeric_limits<float>::quiet_NaN();
    const auto x_gpu = g.upload(std::as_bytes(std::span(x_f32)), "bad_test.x", false);
    const auto y_gpu = g.zeros(2u * 320u * 4u, "bad_test.y");
    rejects([&] {
        g.begin();
        g.verify_fused_hc_q8(w_gpu, GpuRowsF32{x_gpu, 2u, 10240u, 10240ull * 4u},
                             GpuRowsF32{y_gpu, 2u, 320u, 320ull * 4u}, true, 0.5f);
        static_cast<void>(g.submit());
    }, "verify_fused_hc_q8 accepted NaN input");

    // 2. Non-finite FP32 weight in verify_fused_gdn_alpha_beta_f32 must trip sticky error_flag.
    x_f32[10240u + 77u] = 0.25f;
    g.write(x_gpu, std::as_bytes(std::span(x_f32)));
    auto wa = make_f32_vector(16u * 2560u, 0x903u);
    auto wb = make_f32_vector(16u * 2560u, 0x904u);
    wb[3u * 2560u + 19u] = std::numeric_limits<float>::infinity();
    const auto wa_gpu = g.upload(std::as_bytes(std::span(wa)), "bad_test.wa", true);
    const auto wb_gpu = g.upload(std::as_bytes(std::span(wb)), "bad_test.wb", true);
    const auto oa_gpu = g.zeros(2u * 16u * 4u, "bad_test.oa");
    const auto ob_gpu = g.zeros(2u * 16u * 4u, "bad_test.ob");
    const auto xin_slice = g.slice(x_gpu, 0, 2u * 2560u * 4u);
    rejects([&] {
        g.begin();
        g.verify_fused_gdn_alpha_beta_f32(wa_gpu, wb_gpu, GpuRowsF32{xin_slice, 2u, 2560u, 2560ull * 4u},
                                          GpuRowsF32{oa_gpu, 2u, 16u, 16ull * 4u},
                                          GpuRowsF32{ob_gpu, 2u, 16u, 16ull * 4u});
        static_cast<void>(g.submit());
    }, "verify_fused_gdn_alpha_beta_f32 accepted Inf weight");

    // 3. 0-ULP parity and sticky NaN guards for verify_fused_expert_gate_f32 & verify_fused_shared_logit_f32.
    for (uint32_t sp : {1u, 16u}) {
        g.configure_small_gemv(sp);
        auto w_exp = make_f32_vector(512u * 2560u, 0x905u, 0.05f);
        auto w_sh = make_f32_vector(2560u, 0x906u, 0.05f);
        auto x16 = make_f32_vector(16u * 2560u, 0x907u, 0.5f);
        const auto w_exp_gpu = g.upload(std::as_bytes(std::span(w_exp)), "moe.router", true);
        const auto w_sh_gpu = g.upload(std::as_bytes(std::span(w_sh)), "moe.srouter", true);
        const auto x16_gpu = g.upload(std::as_bytes(std::span(x16)), "moe.x16", false);
        const auto ref_exp_gpu = g.zeros(16u * 512u * 4u, "moe.ref_exp");
        const auto fus_exp_gpu = g.zeros(16u * 512u * 4u, "moe.fus_exp");
        const auto ref_sh_gpu = g.zeros(16u * 4u, "moe.ref_sh");
        const auto fus_sh_gpu = g.zeros(16u * 4u, "moe.fus_sh");
        for (uint32_t m : {2u, 3u, 5u, 8u, 9u, 12u, 15u, 16u}) {
            const GpuRowsF32 in_m{g.slice(x16_gpu, 0, uint64_t(m) * 2560u * 4u), m, 2560u, 2560ull * 4u};
            const GpuRowsF32 re_m{g.slice(ref_exp_gpu, 0, uint64_t(m) * 512u * 4u), m, 512u, 512ull * 4u};
            const GpuRowsF32 fe_m{g.slice(fus_exp_gpu, 0, uint64_t(m) * 512u * 4u), m, 512u, 512ull * 4u};
            const GpuRowsF32 rs_m{g.slice(ref_sh_gpu, 0, uint64_t(m) * 4u), m, 1u, 4ull};
            const GpuRowsF32 fs_m{g.slice(fus_sh_gpu, 0, uint64_t(m) * 4u), m, 1u, 4ull};
            g.begin();
            g.gemv_rows(0u, w_exp_gpu, in_m, re_m);
            g.gemv_rows(0u, w_sh_gpu, in_m, rs_m);
            g.verify_fused_expert_gate_f32(w_exp_gpu, in_m, fe_m);
            g.verify_fused_shared_logit_f32(w_sh_gpu, in_m, fs_m);
            static_cast<void>(g.submit());
            std::vector<float> re(size_t(m) * 512u), fe(size_t(m) * 512u), rs(m), fs(m);
            g.read(re_m.view, std::as_writable_bytes(std::span(re)));
            g.read(fe_m.view, std::as_writable_bytes(std::span(fe)));
            g.read(rs_m.view, std::as_writable_bytes(std::span(rs)));
            g.read(fs_m.view, std::as_writable_bytes(std::span(fs)));
            assert_exact_f32(re, fe, "verify_fused_expert_gate_f32 0-ULP parity failed");
            assert_exact_f32(rs, fs, "verify_fused_shared_logit_f32 0-ULP parity failed");
        }
        if (sp == 16u) {
            x16[3u * 2560u + 111u] = std::numeric_limits<float>::quiet_NaN();
            g.write(x16_gpu, std::as_bytes(std::span(x16)));
            rejects([&] {
                g.begin();
                g.verify_fused_expert_gate_f32(w_exp_gpu, GpuRowsF32{x16_gpu, 8u, 2560u, 2560ull * 4u},
                                               GpuRowsF32{fus_exp_gpu, 8u, 512u, 512ull * 4u});
                static_cast<void>(g.submit());
            }, "verify_fused_expert_gate_f32 accepted NaN input (m=8)");
            x16[3u * 2560u + 111u] = 0.25f;
            x16[13u * 2560u + 111u] = std::numeric_limits<float>::quiet_NaN();
            g.write(x16_gpu, std::as_bytes(std::span(x16)));
            rejects([&] {
                g.begin();
                g.verify_fused_expert_gate_f32(w_exp_gpu, GpuRowsF32{x16_gpu, 16u, 2560u, 2560ull * 4u},
                                               GpuRowsF32{fus_exp_gpu, 16u, 512u, 512ull * 4u});
                static_cast<void>(g.submit());
            }, "verify_fused_expert_gate_f32_m16 accepted NaN input (m=16)");
            rejects([&] {
                g.begin();
                g.verify_fused_shared_logit_f32(w_sh_gpu, GpuRowsF32{x16_gpu, 16u, 2560u, 2560ull * 4u},
                                                GpuRowsF32{fus_sh_gpu, 16u, 1u, 4ull});
                static_cast<void>(g.submit());
            }, "verify_fused_shared_logit_f32 accepted NaN input (m=16)");
        }
        g.release(fus_sh_gpu);
        g.release(ref_sh_gpu);
        g.release(fus_exp_gpu);
        g.release(ref_exp_gpu);
        g.release(x16_gpu);
        g.release(w_sh_gpu);
        g.release(w_exp_gpu);
    }
    g.configure_small_gemv(0u);

    g.release(ob_gpu);
    g.release(oa_gpu);
    g.release(wb_gpu);
    g.release(wa_gpu);
    g.release(y_gpu);
    g.release(x_gpu);
    g.release(w_gpu);
    check(g.memory().live_bytes == initial_bytes, "test_sticky_nonfinite_guards leaked GPU buffers");
}

uint16_t f32_to_bf16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if (((bits >> 23) & 0xffu) == 0xffu) return uint16_t((bits >> 16) | ((bits & 0x7fffffu) ? 1u : 0u));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

std::vector<uint16_t> make_bf16_matrix(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint16_t> out(size_t(rows) * cols);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.125f);
    for (uint16_t& v : out) v = f32_to_bf16_bits(dist(rng));
    return out;
}

struct ErrorPeaks {
    double absolute = 0.0;
    double nmse = 0.0;
};

void assert_close_f32(ErrorPeaks& peaks, std::span<const float> a, std::span<const float> b, float abs_tol, const char* what) {
    check(a.size() == b.size(), what);
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float limit = std::max(abs_tol, 2e-6f * std::fabs(a[i]));
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::fabs(a[i] - b[i]) > limit) {
            std::cerr << what << " mismatch at " << i << ": baseline=" << a[i] << " fused=" << b[i]
                      << " diff=" << std::fabs(a[i] - b[i]) << " limit=" << limit << '\n';
            throw FormatError(what);
        }
        const double d = double(a[i]) - double(b[i]);
        peaks.absolute = std::max(peaks.absolute, std::fabs(d));
        err2 += d * d;
        ref2 += double(a[i]) * double(a[i]);
    }
    const double nmse = ref2 > 0.0 ? err2 / ref2 : (err2 == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
    peaks.nmse = std::max(peaks.nmse, nmse);
    if (nmse > 1e-12) {
        std::cerr << what << " NMSE too high: " << nmse << '\n';
        throw FormatError(what);
    }
}

void test_flash_next_m8_fused_parity(const char* metallib, bool model_shape) {
    {
        MetalGraph probe(metallib, 64ull << 20);
        if (!probe.supports_metal4()) return;
    }
    constexpr ResidualShape rshape{4u, 2560u, 320u};
    constexpr uint32_t stream_width = rshape.branches * rshape.channels; // 10240
    constexpr uint32_t max_steps = 8u;
    constexpr float eps = 1e-6f;

    // Small Q8 projections use four K splits. At model dimensions the combined
    // GDN and QSA tile counts (256 and 208) each require a single K pass.
    const uint32_t qkv = model_shape ? 10240u : 1024u;
    const uint32_t gate = model_shape ? 6144u : 512u;
    const uint32_t kv_down = model_shape ? 12288u : 512u;
    const uint32_t q_down = 512u;
    const uint32_t value = model_shape ? 512u : 1024u;
    const uint32_t index_cols = model_shape ? rshape.channels : 512u;
    const uint32_t index_query = model_shape ? 512u : 1536u;
    const uint32_t index_key = model_shape ? 128u : 512u;

    auto pack_lanes = [](const std::vector<std::byte>& gguf, uint32_t cols) {
        std::vector<std::byte> packed(gguf.size(), std::byte{0});
        lanes::pack_rows(lanes::row_layout(8, cols), gguf, packed);
        return packed;
    };

    const auto down_bytes = pack_lanes(make_q8_gguf_matrix(rshape.rank, stream_width, 0xA01u), stream_width);
    const auto up_bytes = pack_lanes(make_q8_gguf_matrix(stream_width, rshape.rank, 0xA02u), rshape.rank);
    const auto out_bytes = pack_lanes(make_q8_gguf_matrix(4096u, rshape.channels, 0xA03u), rshape.channels);
    const auto seg2_w0_bytes = pack_lanes(make_q8_gguf_matrix(qkv, rshape.channels, 0xA04u), rshape.channels);
    const auto seg2_w1_bytes = pack_lanes(make_q8_gguf_matrix(gate, rshape.channels, 0xA05u), rshape.channels);
    const auto seg3_w0_bytes = pack_lanes(make_q8_gguf_matrix(kv_down, rshape.channels, 0xA06u), rshape.channels);
    const auto seg3_w1_bytes = pack_lanes(make_q8_gguf_matrix(q_down, rshape.channels, 0xA07u), rshape.channels);
    const auto seg3_w2_bytes = pack_lanes(make_q8_gguf_matrix(value, rshape.channels, 0xA08u), rshape.channels);
    const auto gate_bytes = pack_lanes(make_q8_gguf_matrix(512u, rshape.channels, 0xA09u), rshape.channels);
    const auto swiglu_up_bytes = pack_lanes(make_q8_gguf_matrix(512u, rshape.channels, 0xA0Au), rshape.channels);
    const auto bf16_w0_vec = make_bf16_matrix(index_query, index_cols, 0xA0Bu);
    const auto bf16_w1_vec = make_bf16_matrix(index_key, index_cols, 0xA0Cu);

    const auto gains_f32 = make_f32_vector(stream_width, 0xB01u, 0.5f);
    const auto inject_f32 = make_f32_vector(size_t(rshape.branches) * stream_width, 0xB02u, 0.05f);
    const auto streams_f32 = make_f32_vector(size_t(max_steps) * stream_width, 0xB03u, 0.75f);
    const auto x2560_f32 = make_f32_vector(size_t(max_steps) * rshape.channels, 0xB04u, 0.6f);
    const auto index_x_f32 = model_shape ? x2560_f32 : make_f32_vector(size_t(max_steps) * index_cols, 0xB05u, 0.6f);
    const auto w_exp_f32 = make_f32_vector(512u * rshape.channels, 0xB06u, 0.05f);
    const auto w_sh_f32 = make_f32_vector(rshape.channels, 0xB07u, 0.05f);

    struct M8Outputs {
        std::vector<float> hc_in, hc_sc, final_mix, final_log;
        std::vector<float> seg2_0, seg2_1, seg3_0, seg3_1, seg3_2;
        std::vector<float> swiglu, bf16_0, bf16_1, router_exp, router_sh;
        uint64_t hc_read_disp = 0, final_disp = 0;
    };

    auto run_arm = [&](bool fused_m8, uint32_t steps) {
        MetalGraph g(metallib, 512ull << 20);
        g.configure_block_gemv(1u);
        g.configure_small_gemv(16u);
        g.configure_q8_tile64_cache(true);
        g.configure_verify_nax(true, false);
        g.configure_verify_nax_m8(true);
        g.configure_verify_hc_gdn_fused(fused_m8);
        check(g.verify_m8_fused() == fused_m8, "verify_m8_fused() state mismatch");
        g.prepare_q8_matvec_many_all();
        g.prepare_gdn_chunk();
        g.prepare_hc_rows();
        const std::array<std::pair<uint32_t, PrefillWeightLayout>, 0> no_moe{};
        g.prepare_verify_nax(no_moe);
        g.prepare_verify_hc_gdn_fused();

        auto upload_lane_q8 = [&](const std::vector<std::byte>& bytes, uint32_t cols, uint32_t rows, const char* tag) {
            const auto v = g.upload(bytes, tag, true);
            g.register_lane_matrix(v, {8u, cols, rows, 1u});
            check(g.has_q8_tile64_entry(v, cols, rows), "missing q8_tile64 entry");
            return v;
        };

        const auto w_down = upload_lane_q8(down_bytes, stream_width, rshape.rank, "m8.down");
        const auto w_up = upload_lane_q8(up_bytes, rshape.rank, stream_width, "m8.up");
        const auto w_out = upload_lane_q8(out_bytes, rshape.channels, 4096u, "m8.out");
        const auto w_s20 = upload_lane_q8(seg2_w0_bytes, rshape.channels, qkv, "m8.s20");
        const auto w_s21 = upload_lane_q8(seg2_w1_bytes, rshape.channels, gate, "m8.s21");
        const auto w_s30 = upload_lane_q8(seg3_w0_bytes, rshape.channels, kv_down, "m8.s30");
        const auto w_s31 = upload_lane_q8(seg3_w1_bytes, rshape.channels, q_down, "m8.s31");
        const auto w_s32 = upload_lane_q8(seg3_w2_bytes, rshape.channels, value, "m8.s32");
        const auto w_gate = upload_lane_q8(gate_bytes, rshape.channels, 512u, "m8.gate");
        const auto w_sup = upload_lane_q8(swiglu_up_bytes, rshape.channels, 512u, "m8.sup");
        const auto w_bf0 = g.upload(std::as_bytes(std::span(bf16_w0_vec)), "m8.bf0", true);
        const auto w_bf1 = g.upload(std::as_bytes(std::span(bf16_w1_vec)), "m8.bf1", true);
        const auto w_gains = g.upload(std::as_bytes(std::span(gains_f32)), "m8.gains", true);
        const auto w_inject = g.upload(std::as_bytes(std::span(inject_f32)), "m8.inject", true);
        const auto w_exp = g.upload(std::as_bytes(std::span(w_exp_f32)), "m8.exp", true);
        const auto w_sh = g.upload(std::as_bytes(std::span(w_sh_f32)), "m8.sh", true);

        const ResidualWeights rw{w_gains, GpuMatrix{w_down, 8u}, GpuMatrix{w_up, 8u}, GpuMatrix{w_inject, 0u}};
        const MixerWeights mw{w_gains, GpuMatrix{w_down, 8u}, GpuMatrix{w_up, 8u}};
        ResidualScratch rs{
            g.zeros(uint64_t(max_steps) * stream_width * 4u, "m8.rnorm"),
            g.zeros(uint64_t(max_steps) * rshape.rank * 4u, "m8.rbot"),
            g.zeros(uint64_t(max_steps) * stream_width * 4u, "m8.rsc"),
            g.zeros(uint64_t(max_steps) * 16u * rshape.branches * 4u, "m8.rinj"),
            g.zeros(uint64_t(max_steps) * rshape.channels * 4u, "m8.rin"),
            g.zeros(uint64_t(max_steps) * rshape.branches * 4u, "m8.rscales"),
        };

        const auto streams_gpu = g.upload(std::as_bytes(std::span(streams_f32)), "m8.streams", false);
        const auto x2560_gpu = g.upload(std::as_bytes(std::span(x2560_f32)), "m8.x2560", false);
        const auto index_x_gpu = g.upload(std::as_bytes(std::span(index_x_f32)), "m8.index_x", false);
        const auto final_mix_gpu = g.zeros(uint64_t(max_steps) * rshape.channels * 4u, "m8.fmix");
        const auto final_log_gpu = g.zeros(uint64_t(max_steps) * 4096u * 4u, "m8.flog");
        const auto y_s20 = g.zeros(uint64_t(max_steps) * qkv * 4u, "m8.ys20");
        const auto y_s21 = g.zeros(uint64_t(max_steps) * gate * 4u, "m8.ys21");
        const auto y_s30 = g.zeros(uint64_t(max_steps) * kv_down * 4u, "m8.ys30");
        const auto y_s31 = g.zeros(uint64_t(max_steps) * q_down * 4u, "m8.ys31");
        const auto y_s32 = g.zeros(uint64_t(max_steps) * value * 4u, "m8.ys32");
        const auto y_swi = g.zeros(uint64_t(max_steps) * 512u * 4u, "m8.yswi");
        const auto y_bf0 = g.zeros(uint64_t(max_steps) * index_query * 4u, "m8.ybf0");
        const auto y_bf1 = g.zeros(uint64_t(max_steps) * index_key * 4u, "m8.ybf1");
        const auto y_rexp = g.zeros(uint64_t(max_steps) * 512u * 4u, "m8.yrexp");
        const auto y_rsh = g.zeros(uint64_t(max_steps) * 4u, "m8.yrsh");

        const GpuRowsF32 in2560{g.slice(x2560_gpu, 0, uint64_t(steps) * rshape.channels * 4u), steps, rshape.channels, rshape.channels * 4ull};
        const GpuRowsF32 index_input{g.slice(index_x_gpu, 0, uint64_t(steps) * index_cols * 4u), steps, index_cols, index_cols * 4ull};
        const GpuRowsF32 out_s20{g.slice(y_s20, 0, uint64_t(steps) * qkv * 4u), steps, qkv, qkv * 4ull};
        const GpuRowsF32 out_s21{g.slice(y_s21, 0, uint64_t(steps) * gate * 4u), steps, gate, gate * 4ull};
        const GpuRowsF32 out_s30{g.slice(y_s30, 0, uint64_t(steps) * kv_down * 4u), steps, kv_down, kv_down * 4ull};
        const GpuRowsF32 out_s31{g.slice(y_s31, 0, uint64_t(steps) * q_down * 4u), steps, q_down, q_down * 4ull};
        const GpuRowsF32 out_s32{g.slice(y_s32, 0, uint64_t(steps) * value * 4u), steps, value, value * 4ull};
        const GpuRowsF32 out_swi{g.slice(y_swi, 0, uint64_t(steps) * 512u * 4u), steps, 512u, 512u * 4ull};
        const GpuRowsF32 out_bf0{g.slice(y_bf0, 0, uint64_t(steps) * index_query * 4u), steps, index_query, index_query * 4ull};
        const GpuRowsF32 out_bf1{g.slice(y_bf1, 0, uint64_t(steps) * index_key * 4u), steps, index_key, index_key * 4ull};
        const GpuRowsF32 out_rexp{g.slice(y_rexp, 0, uint64_t(steps) * 512u * 4u), steps, 512u, 512u * 4ull};
        const GpuRowsF32 out_rsh{g.slice(y_rsh, 0, uint64_t(steps) * 4u), steps, 1u, 4ull};

        M8Outputs res;
        res.hc_read_disp = verify_nax_residual_read_dispatches(g, rw, rshape, steps);
        res.final_disp = verify_nax_final_dispatches(g, mw, GpuMatrix{w_out, 8u}, rs, rshape, 4096u, steps);

        g.begin();
        {
            VerifyNaxScopeGuard scope(g, true);
            encode_verify_nax_residual_read(g, rw, rs, streams_gpu, rshape, steps, eps);
            encode_verify_nax_final_logits(g, mw, GpuMatrix{w_out, 8u}, rs, streams_gpu, final_mix_gpu, final_log_gpu,
                                           rshape, 4096u, steps, eps);
        }
        const auto hc_batch = g.submit();
        check(hc_batch.dispatches == res.hc_read_disp + res.final_disp,
              "Flash-Next m8 verify_nax HC/final dispatch prediction differed from submitted dispatches");

        g.begin();
        {
            VerifyNaxScopeGuard scope(g, true);
            g.verify_nax_dense_q8_swiglu(w_gate, w_sup, in2560, out_swi);
            if (fused_m8) {
                g.verify_nax_dense_q8_seg3(w_s20, w_s21, GpuView{}, in2560, out_s20, out_s21, GpuRowsF32{});
                g.verify_nax_dense_q8_seg3(w_s30, w_s31, w_s32, in2560, out_s30, out_s31, out_s32);
                g.verify_nax_bf16_seg2(w_bf0, w_bf1, index_input, out_bf0, out_bf1);
                g.verify_fused_expert_and_shared_gate_f32(w_exp, w_sh, in2560, out_rexp, out_rsh);
            } else {
                g.nax_m8_dense_q8(w_s20, in2560, out_s20);
                g.nax_m8_dense_q8(w_s21, in2560, out_s21);
                g.nax_m8_dense_q8(w_s30, in2560, out_s30);
                g.nax_m8_dense_q8(w_s31, in2560, out_s31);
                g.nax_m8_dense_q8(w_s32, in2560, out_s32);
                g.verify_nax_bf16(w_bf0, index_input, out_bf0);
                g.verify_nax_bf16(w_bf1, index_input, out_bf1);
                g.verify_fused_expert_gate_f32(w_exp, in2560, out_rexp);
                g.verify_fused_shared_logit_f32(w_sh, in2560, out_rsh);
            }
        }
        const auto seg_batch = g.submit();
        check(seg_batch.dispatches == (fused_m8 ? 5ull : 10ull), "unexpected segment/router dispatch count");

        auto read_vec = [&](GpuView v, size_t elems) {
            std::vector<float> host(elems);
            g.read(g.slice(v, 0, elems * 4u), std::as_writable_bytes(std::span(host)));
            return host;
        };
        res.hc_in = read_vec(rs.input, size_t(steps) * rshape.channels);
        res.hc_sc = read_vec(rs.scales, size_t(steps) * rshape.branches);
        res.final_mix = read_vec(final_mix_gpu, size_t(steps) * rshape.channels);
        res.final_log = read_vec(final_log_gpu, size_t(steps) * 4096u);
        res.seg2_0 = read_vec(y_s20, size_t(steps) * qkv);
        res.seg2_1 = read_vec(y_s21, size_t(steps) * gate);
        res.seg3_0 = read_vec(y_s30, size_t(steps) * kv_down);
        res.seg3_1 = read_vec(y_s31, size_t(steps) * q_down);
        res.seg3_2 = read_vec(y_s32, size_t(steps) * value);
        res.swiglu = read_vec(y_swi, size_t(steps) * 512u);
        res.bf16_0 = read_vec(y_bf0, size_t(steps) * index_query);
        res.bf16_1 = read_vec(y_bf1, size_t(steps) * index_key);
        res.router_exp = read_vec(y_rexp, size_t(steps) * 512u);
        res.router_sh = read_vec(y_rsh, steps);

        if (fused_m8 && steps == 4u) {
            for (size_t which = 0; which < 4; ++which) {
                std::array views{in2560, out_s30, out_s31, out_s32};
                views[which].stride_bytes -= sizeof(float);
                g.begin();
                {
                    VerifyNaxScopeGuard scope(g, true);
                    rejects([&] {
                        g.verify_nax_dense_q8_seg3(w_s30, w_s31, w_s32, views[0], views[1], views[2], views[3]);
                    }, "segmented Q8 accepted overlapping rows");
                }
                g.abort();
            }
            auto bad_x2560 = x2560_f32;
            bad_x2560[2u * rshape.channels + 17u] = std::numeric_limits<float>::quiet_NaN();
            g.write(x2560_gpu, std::as_bytes(std::span(bad_x2560)));
            rejects([&] {
                g.begin();
                VerifyNaxScopeGuard scope(g, true);
                g.verify_nax_dense_q8_seg3(w_s30, w_s31, w_s32, in2560, out_s30, out_s31, out_s32);
                static_cast<void>(g.submit());
            }, "nax_m8_dense_q8_seg3_t64_bf16 accepted NaN input");

            auto bad_index_x = index_x_f32;
            bad_index_x[1u * index_cols + 9u] = std::numeric_limits<float>::infinity();
            g.write(index_x_gpu, std::as_bytes(std::span(bad_index_x)));
            rejects([&] {
                g.begin();
                VerifyNaxScopeGuard scope(g, true);
                g.verify_nax_bf16_seg2(w_bf0, w_bf1, index_input, out_bf0, out_bf1);
                static_cast<void>(g.submit());
            }, "nax_m8_dense_bf16_seg2_bf16 accepted Inf input");

            auto bad_streams = streams_f32;
            bad_streams[3u * stream_width + 99u] = std::numeric_limits<float>::quiet_NaN();
            g.write(streams_gpu, std::as_bytes(std::span(bad_streams)));
            rejects([&] {
                g.begin();
                VerifyNaxScopeGuard scope(g, true);
                g.verify_nax_hc_up_gated_mix_q8(w_up,
                    GpuRowsF32{g.slice(rs.bottleneck, 0, uint64_t(steps) * rshape.rank * 4u), steps, rshape.rank, rshape.rank * 4ull},
                    g.slice(streams_gpu, 0, uint64_t(steps) * stream_width * 4u),
                    GpuRowsF32{g.slice(rs.input, 0, uint64_t(steps) * rshape.channels * 4u), steps, rshape.channels, rshape.channels * 4ull},
                    rshape.branches);
                static_cast<void>(g.submit());
            }, "nax_m8_hc_up_gated_mix_q8_t64_bf16 accepted NaN normalized stream");
        }
        return res;
    };

    std::map<std::string, ErrorPeaks> peaks;
    for (uint32_t steps = 2; steps <= max_steps; ++steps) {
        const auto ref = run_arm(false, steps);
        const auto fus = run_arm(true, steps);
        check(fus.hc_read_disp < ref.hc_read_disp && fus.final_disp < ref.final_disp,
              "Flash-Next m8 fused HC/final did not reduce dispatches");
        auto exact = [&](const char* name, auto field) {
            assert_exact_f32(ref.*field, fus.*field, name);
        };
        exact("hc_in", &M8Outputs::hc_in);
        exact("hc_sc", &M8Outputs::hc_sc);
        exact("final_mix", &M8Outputs::final_mix);
        exact("final_log", &M8Outputs::final_log);
        exact("router_exp", &M8Outputs::router_exp);
        exact("router_sh", &M8Outputs::router_sh);

        // Combining tiles can change split-K reduction order. Check both
        // per-element absolute/relative tolerance and normalised squared error.
        auto close = [&](const char* name, auto field) {
            assert_close_f32(peaks[name], ref.*field, fus.*field, 6e-5f, name);
        };
        close("seg2_0", &M8Outputs::seg2_0);
        close("seg2_1", &M8Outputs::seg2_1);
        close("seg3_0", &M8Outputs::seg3_0);
        close("seg3_1", &M8Outputs::seg3_1);
        close("seg3_2", &M8Outputs::seg3_2);
        close("swiglu", &M8Outputs::swiglu);
        close("bf16_0", &M8Outputs::bf16_0);
        close("bf16_1", &M8Outputs::bf16_1);
    }
    std::cout << "verify_m8_fused [" << (model_shape ? "Flash-Next dimensions" : "small projections")
              << ", m=2..8] 0-ULP exact: hc_in hc_sc final_mix final_log router_exp router_sh"
              << " (peak_abs=0 peak_nmse=0)\n";
    for (const auto& [name, peak] : peaks) {
        std::cout << "  tolerance check " << name << " peak_abs=" << peak.absolute
                  << " peak_nmse=" << peak.nmse << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "usage: test-verify_hc_gdn_fused METALLIB");
        for (auto capacity : {262144u, 524288u, 1048576u}) {
            check(verify_nax_qsa_batch_supported({2560,24,2,256,4,128,64,4,2048,capacity}),
                  "long Flash-Next verification must support wide batches");
            check(!verify_nax_qsa_batch_supported({2048,16,2,256,4,128,64,4,2048,capacity}),
                  "long Qwen4 verification route changed");
        }
        run_parity_suite(argv[1], PrefillWeightLayout::gguf, 16u);
        run_parity_suite(argv[1], PrefillWeightLayout::q8_lanes_v1, 16u);
        run_parity_suite(argv[1], PrefillWeightLayout::q8_lanes_v1, 1u);
        test_packed_hc_split(argv[1]);
        test_sticky_nonfinite_guards(argv[1]);
        test_flash_next_m8_fused_parity(argv[1], false);
        test_flash_next_m8_fused_parity(argv[1], true);
        std::cout << "verify_hc_gdn_fused: all layouts, split policies, step widths and non-finite guards passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
