// Model-free checks for the gathered DFlash2 draft vocabulary: draft rows are an explicit ascending list of token IDs, not the first N.
#include "tokspur/dflash2_drafter.hpp"
#include "tokspur/expert_lanes.hpp"
#include "tokspur/graph.hpp"
#include "tokspur/grouped_mm.hpp"
#include "tokspur/memory.hpp"
#include "tokspur/sampled_path.hpp"
#include "tokspur/speculative_controls.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

using namespace tokspur;

namespace {

size_t checks = 0;
void check(bool ok, const char* why) {
    ++checks;
    if (!ok) throw FormatError(why);
}

template <class F>
void rejects(F&& action, const char* why) {
    ++checks;
    try {
        action();
    } catch (const FormatError&) {
        return;
    }
    throw FormatError(why);
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

float bf16_to_f32(uint16_t raw) {
    const uint32_t bits = uint32_t(raw) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

constexpr uint16_t scale_bits = 0x2400u; // FP16 2^-6 = 0.015625, the scale of every block.

constexpr uint32_t hidden = 256u, full_vocab = 4096u, slice_vocab = 1024u, rank = 256u, positions = 3u;
constexpr uint32_t row_bytes = hidden / 32u * 34u;
constexpr size_t selector_bytes = 7u * 16u * 8u + 7u * 256u * 4u;
// Stand-ins for the real layout: the "added tokens" sit at the top of the vocabulary, far outside the first-N slice.
constexpr uint32_t control_first = 4044u, control_count = 33u;
constexpr uint32_t tok_end_turn = 4046u, tok_tool_call = 4058u, tok_think_close = 4069u;
constexpr uint32_t tok_dropped = 1000u;   // Inside the first-N slice, absent from the gathered set.
constexpr uint32_t tok_outside = 2000u;   // In neither draft vocabulary.
constexpr uint32_t anchor = 4045u;

void set_row(std::vector<std::byte>& gguf, uint32_t token, const std::array<int8_t, hidden>& quants) {
    for (uint32_t block = 0; block < hidden / 32u; ++block) {
        std::byte* at = gguf.data() + size_t(token) * row_bytes + size_t(block) * 34u;
        std::memcpy(at, &scale_bits, 2);
        std::memcpy(at + 2, quants.data() + size_t(block) * 32u, 32);
    }
}

struct Fixture {
    std::vector<std::byte> gguf;
    std::vector<float> final_h, selector_h;
    std::vector<uint16_t> predecessor, successor;
    std::vector<uint32_t> identity_ids, control_ids;
};

Fixture make_fixture() {
    Fixture f;
    f.gguf.resize(size_t(full_vocab) * row_bytes);
    std::mt19937 rng(0x6a7e12u);
    std::uniform_int_distribution<int> quant(-80, 80);
    std::array<int8_t, hidden> row{};
    for (uint32_t token = 0; token < full_vocab; ++token) {
        for (auto& q : row) q = int8_t(quant(rng));
        set_row(f.gguf, token, row);
    }
    f.final_h.resize(size_t(positions) * hidden);
    for (uint32_t c = 0; c < hidden; ++c) {
        f.final_h[c] = float(int((c * 7u + 3u) % 23u) - 11) * 0.125f;       // Position 0: mixed signs.
        f.final_h[hidden + c] = 0.125f;                                       // Position 1: a logit is the row's quant sum / 512.
        f.final_h[2u * hidden + c] = float(int((c * 5u + 1u) % 19u) - 9) * 0.125f;
    }
    // Position 0: the end-of-turn token wins by hundreds of logits.
    for (uint32_t c = 0; c < hidden; ++c) row[c] = int8_t(f.final_h[c] > 0 ? 127 : f.final_h[c] < 0 ? -127 : 0);
    set_row(f.gguf, tok_end_turn, row);
    // Position 1: graded logits 15.0, 10.5, 10.0, 9.5, 9.0, 8.5 so that two control tokens share a sampled law with ordinary tokens. Random rows stay below 8.
    const std::array<std::pair<uint32_t, int8_t>, 6> graded{{{tok_dropped, 30}, {tok_outside, 21}, {tok_think_close, 20}, {5u, 19}, {tok_tool_call, 18}, {700u, 17}}};
    for (const auto& [token, value] : graded) {
        row.fill(value);
        set_row(f.gguf, token, row);
    }
    f.selector_h.resize(size_t(positions) * rank);
    for (size_t i = 0; i < f.selector_h.size(); ++i) f.selector_h[i] = float(int((i * 3 + 1) % 19) - 9) * 0.0625f;
    f.predecessor.resize(size_t(full_vocab) * rank);
    f.successor.resize(size_t(full_vocab) * rank);
    for (size_t i = 0; i < f.predecessor.size(); ++i) {
        f.predecessor[i] = f32_to_bf16(float(int((i * 5 + 7) % 17) - 8) * 0.0625f);
        f.successor[i] = f32_to_bf16(float(int((i * 11 + 3) % 21) - 10) * 0.0625f);
    }
    f.identity_ids.resize(slice_vocab);
    std::iota(f.identity_ids.begin(), f.identity_ids.end(), 0u);
    // "First N minus the least useful rows, plus the added tokens", at the same row count as the slice.
    for (uint32_t token = 0; token < slice_vocab - control_count; ++token) f.control_ids.push_back(token);
    for (uint32_t i = 0; i < control_count; ++i) f.control_ids.push_back(control_first + i);
    return f;
}

struct Run {
    std::vector<float> logits;
    std::vector<std::byte> selector;
    uint64_t dispatches = 0;
};

struct Device {
    MetalGraph& g;
    GpuView h, selector_h, predecessor, successor, logits, top_ids, top_vals;
    // Projects final hidden rows through `weight` and runs the selector; row_token_ids is the gathered table or empty.
    Run draft(GpuView weight, uint32_t vocabulary, GpuView row_token_ids) const {
        const auto selector_out = g.zeros(selector_bytes, "gather.selector_out");
        const auto out = g.slice(logits, 0, uint64_t(positions) * vocabulary * 4u);
        g.begin();
        g.set_dflash2_scope(true);
        try {
            g.dflash2_dense_q8(weight, GpuRowsF32{h, positions, hidden, hidden * 4u}, GpuRowsF32{out, positions, vocabulary, uint64_t(vocabulary) * 4u}, false);
            g.dflash2_select(out, top_ids, top_vals, selector_out, selector_h, predecessor, successor, positions, vocabulary, anchor, full_vocab, row_token_ids);
        } catch (...) {
            g.set_dflash2_scope(false);
            g.abort();
            g.release(selector_out);
            throw;
        }
        g.set_dflash2_scope(false);
        Run run;
        run.dispatches = g.submit().dispatches;
        run.logits.resize(size_t(positions) * vocabulary);
        g.read(out, std::as_writable_bytes(std::span(run.logits)));
        run.selector = g.read(selector_out);
        g.release(selector_out);
        return run;
    }
    // Selector alone over caller-supplied logits (the full-vocabulary oracle).
    std::vector<std::byte> select(std::span<const float> host_logits, uint32_t vocabulary) const {
        const auto selector_out = g.zeros(selector_bytes, "gather.oracle_out");
        const auto input = g.upload(std::as_bytes(host_logits), "gather.oracle_logits");
        g.begin();
        g.set_dflash2_scope(true);
        g.dflash2_select(input, top_ids, top_vals, selector_out, selector_h, predecessor, successor, positions, vocabulary, anchor, full_vocab);
        g.set_dflash2_scope(false);
        static_cast<void>(g.submit());
        auto bytes = g.read(selector_out);
        g.release(input);
        g.release(selector_out);
        return bytes;
    }
};

const uint32_t* candidates_of(const std::vector<std::byte>& selector) { return reinterpret_cast<const uint32_t*>(selector.data()); }
const float* unary_of(const std::vector<std::byte>& selector) { return reinterpret_cast<const float*>(selector.data() + 7u * 16u * 4u); }
const float* tables_of(const std::vector<std::byte>& selector) { return reinterpret_cast<const float*>(selector.data() + 7u * 16u * 8u); }

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

// Independent host oracle: the 16 best tokens of a set under full-vocabulary logits (higher logit first, lower token ID on a tie), and their codebook edge scores looked up by token ID.
void check_against_host_oracle(const Fixture& f, const std::vector<float>& full_logits, std::span<const uint32_t> token_ids, const std::vector<std::byte>& selector) {
    const auto* cands = candidates_of(selector);
    const auto* unary = unary_of(selector);
    const auto* tables = tables_of(selector);
    for (uint32_t pos = 0; pos < positions; ++pos) {
        std::vector<uint32_t> order(token_ids.begin(), token_ids.end());
        const float* row = full_logits.data() + size_t(pos) * full_vocab;
        std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        for (uint32_t j = 0; j < 16u; ++j) {
            check(cands[pos * 16u + j] == order[j], "gathered candidate is not the token ID of the best gathered row");
            check(std::memcmp(&unary[pos * 16u + j], &row[order[j]], 4) == 0, "gathered candidate score differs from that token's full-vocabulary logit");
        }
        const uint32_t predecessors = pos ? 16u : 1u;
        for (uint32_t p = 0; p < predecessors; ++p) {
            const uint32_t previous = pos ? cands[(pos - 1u) * 16u + p] : anchor;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t token = cands[pos * 16u + j];
                double expected = 0.0;
                for (uint32_t d = 0; d < rank; ++d)
                    expected += double(bf16_to_f32(f.predecessor[size_t(previous) * rank + d])) * double(f.selector_h[size_t(pos) * rank + d]) *
                        double(bf16_to_f32(f.successor[size_t(token) * rank + d]));
                check(std::abs(double(tables[(pos * 16u + p) * 16u + j]) - expected) <= 1e-3 * std::max(1.0, std::abs(expected)),
                      "edge score did not use the codebook rows of the predecessor and candidate token IDs");
            }
        }
    }
}

void test_layout(const char* metallib, const Fixture& f, PrefillWeightLayout layout, bool m8) {
    MetalGraph g(metallib, 512ull << 20);
    if (m8 && !g.supports_metal4()) return;
    if (g.supports_metal4()) {
        g.configure_verify_nax(true);
        if (m8) g.configure_verify_nax_m8(true);
        g.prepare_verify_nax({});
    }
    g.prepare_dflash2();
    const auto initial_bytes = g.memory().live_bytes;
    const bool cached = q8_tile64_cache_enabled && g.supports_metal4();

    auto payload = f.gguf;
    if (layout == PrefillWeightLayout::q8_lanes_v1) lanes::pack_rows(lanes::row_layout(8u, hidden), f.gguf, payload);
    const auto full_w = g.upload(payload, "gather.full_out", true);
    if (layout == PrefillWeightLayout::q8_lanes_v1) g.register_lane_matrix(full_w, {8u, hidden, full_vocab, 1u});
    else g.register_q8_matrix(full_w, hidden, full_vocab);
    const Device device{g,
        g.upload(std::as_bytes(std::span(f.final_h)), "gather.h"), g.upload(std::as_bytes(std::span(f.selector_h)), "gather.selector_h"),
        g.upload(std::as_bytes(std::span(f.predecessor)), "gather.predecessor", true), g.upload(std::as_bytes(std::span(f.successor)), "gather.successor", true),
        g.zeros(uint64_t(positions) * full_vocab * 4u, "gather.logits"), g.zeros(7u * 8u * 16u * 4u, "gather.top_ids"), g.zeros(7u * 8u * 16u * 4u, "gather.top_vals")};

    // Current behaviour: full vocabulary, then the first-N slice. These batches also close lane registration, as serving has by the time a drafter is configured.
    const auto full = device.draft(full_w, full_vocab, {});
    const auto prefix_w = g.suballocate_draft_output_slice(full_w, slice_vocab, hidden);
    const auto prefix = device.draft(prefix_w, slice_vocab, {});
    check(prefix.dispatches == 3, "first-N slice dispatch count changed");
    for (uint32_t i = 0; i < positions * 16u; ++i) check(candidates_of(prefix.selector)[i] < slice_vocab, "first-N slice proposed a token outside the slice");
    if (cached) check(g.q8_tile64_cache_stats().owning_allocations == 1 && g.q8_tile64_cache_stats().aliases == 1, "first-N slice cache state differs");

    // Refusals leave the first-N slice in place.
    const std::array<uint32_t, 3> unsorted{4u, 3u, 9u}, repeated{4u, 4u, 9u}, outside{4u, 9u, full_vocab};
    rejects([&] { static_cast<void>(g.gather_draft_output_slice(full_w, unsorted, hidden)); }, "gather accepted descending token IDs");
    rejects([&] { static_cast<void>(g.gather_draft_output_slice(full_w, repeated, hidden)); }, "gather accepted a repeated token ID");
    rejects([&] { static_cast<void>(g.gather_draft_output_slice(full_w, outside, hidden)); }, "gather accepted a token ID outside the parent");
    rejects([&] { static_cast<void>(g.gather_draft_output_slice(full_w, std::span<const uint32_t>{}, hidden)); }, "gather accepted an empty set");
    rejects([&] { static_cast<void>(g.gather_draft_output_slice(full_w, f.identity_ids, hidden * 2u)); }, "gather accepted a wrong row width");

    // Identity set: rows 0..N-1 gathered into a copy must reproduce the first-N slice bit for bit, with and without the table.
    const auto before_gather = g.memory().live_bytes;
    const auto identity_w = g.gather_draft_output_slice(full_w, f.identity_ids, hidden);
    check(identity_w.bytes == uint64_t(slice_vocab) * row_bytes && identity_w.slot != full_w.slot, "gathered slice is not its own allocation of N rows");
    check(g.prefill_weight_layout(identity_w) == layout, "gathered slice lost the parent's layout");
    check(std::ranges::equal(g.read(identity_w), std::span(payload).first(size_t(slice_vocab) * row_bytes)), "identity gather differs from the first N parent rows");
    if (cached) check(g.q8_tile64_cache_stats().owning_allocations == 2 && g.q8_tile64_cache_stats().aliases == 0, "gathered slice must own its cache planes and drop the alias");
    const auto identity_table = g.upload(std::as_bytes(std::span(f.identity_ids)), "gather.identity_table", true);
    const auto identity = device.draft(identity_w, slice_vocab, identity_table);
    check(identity.dispatches == 4, "gathered slice must add exactly one remap dispatch");
    check(same_bits(identity.logits, prefix.logits), "identity gather logits differ from the first-N slice");
    check(identity.selector == prefix.selector, "identity gather selector result differs from the first-N slice");
    check(device.draft(identity_w, slice_vocab, {}).selector == prefix.selector, "identity gather without a table differs from the first-N slice");
    rejects([&] { static_cast<void>(g.gather_draft_output_slice(full_w, f.control_ids, hidden)); }, "a live gathered slice was silently replaced");
    rejects([&] { static_cast<void>(g.suballocate_draft_output_slice(full_w, slice_vocab, hidden)); }, "a live gathered slice was silently replaced by a prefix slice");
    rejects([&] { static_cast<void>(device.draft(identity_w, slice_vocab, g.slice(identity_table, 0, 64))); }, "selector accepted a table shorter than the draft vocabulary");
    if (layout == PrefillWeightLayout::q8_lanes_v1)
        rejects([&] { static_cast<void>(g.prefill_weight_layout(g.slice(identity_w, 0, uint64_t(64) * row_bytes))); }, "a subview of the packed gathered slice lost its layout silently");
    g.release(identity_table);
    g.release(identity_w);
    rejects([&] { static_cast<void>(g.slice(identity_w, 0, 4)); }, "released gathered slice remained usable");
    check(g.memory().live_bytes == before_gather, "released gathered slice leaked storage or cache planes");
    if (cached) check(g.q8_tile64_cache_stats().owning_allocations == 1, "released gathered slice left cache planes behind");

    // Control set: the first N minus its last rows, plus control tokens from the top of the vocabulary.
    const auto control_w = g.gather_draft_output_slice(full_w, f.control_ids, hidden);
    const auto control_table = g.upload(std::as_bytes(std::span(f.control_ids)), "gather.control_table", true);
    const auto control = device.draft(control_w, slice_vocab, control_table);
    for (uint32_t pos = 0; pos < positions; ++pos)
        for (uint32_t row = 0; row < slice_vocab; ++row)
            check(std::memcmp(&control.logits[size_t(pos) * slice_vocab + row], &full.logits[size_t(pos) * full_vocab + f.control_ids[row]], 4) == 0,
                  "gathered row logit differs from that token's full-vocabulary logit");
    check_against_host_oracle(f, full.logits, f.control_ids, control.selector);
    check_against_host_oracle(f, full.logits, f.identity_ids, prefix.selector);
    // GPU oracle: the unchanged full-vocabulary selector over logits with every token outside the set pushed out of reach must give the same bytes.
    auto masked = full.logits;
    std::vector<uint8_t> member(full_vocab, 0);
    for (const auto token : f.control_ids) member[token] = 1;
    for (uint32_t pos = 0; pos < positions; ++pos)
        for (uint32_t token = 0; token < full_vocab; ++token)
            if (!member[token]) masked[size_t(pos) * full_vocab + token] = -1.0e30f;
    check(device.select(masked, full_vocab) == control.selector, "gathered selector differs from full-vocabulary selection restricted to the set");
    // Without the table the same rows would be reported under their slice row numbers, which is the first-N assumption this replaces.
    const auto untranslated = device.draft(control_w, slice_vocab, {});
    check(untranslated.selector != control.selector && *std::max_element(candidates_of(untranslated.selector), candidates_of(untranslated.selector) + positions * 16u) < slice_vocab,
          "row-to-token table made no difference for a set that is not a prefix");

    // A control token can be proposed, under its own ID, and the first-N slice cannot do that.
    const auto* cands = candidates_of(control.selector);
    check(cands[0] == tok_end_turn, "gathered slice did not rank the end-of-turn token first");
    check(std::find(cands + 16, cands + 32, tok_think_close) != cands + 32 && std::find(cands + 16, cands + 32, tok_tool_call) != cands + 32,
          "gathered slice did not shortlist the thinking-close and tool-call tokens");
    check(std::find(cands + 16, cands + 32, tok_dropped) == cands + 32 && std::find(cands + 16, cands + 32, tok_outside) == cands + 32,
          "gathered slice shortlisted a token that is not in the set");
    check(std::find(candidates_of(prefix.selector) + 16, candidates_of(prefix.selector) + 32, tok_dropped) != candidates_of(prefix.selector) + 32,
          "fixture lost the row that only the first-N slice can propose");

    // Host half, production code: greedy proposes the end-of-turn token as a point mass over the full vocabulary.
    constexpr uint32_t base_position = 99u;
    const SampledPathIdentity identity_of_path{1ull, 1ull, 1ull, base_position + 1u, full_vocab, anchor};
    const SamplingRng start(7);
    const auto greedy = dflash2_selector_proposals(control.selector, positions, full_vocab, base_position, anchor, SamplingPolicy{}, start);
    check(greedy.proposals[0].selected == tok_end_turn && greedy.proposals[0].predecessor == anchor && greedy.proposals[0].position == base_position + 1u,
          "greedy proposal is not the end-of-turn token at the first drafted position");
    check(greedy.proposals[0].actual_q.vocabulary() == full_vocab && greedy.proposals[0].actual_q.units(tok_end_turn) == sampled_path_grid_size &&
          greedy.random_after == start, "greedy control-token law is not a full-vocabulary point mass");
    const auto greedy_prefix = dflash2_selector_proposals(prefix.selector, positions, full_vocab, base_position, anchor, SamplingPolicy{}, start);
    check(greedy_prefix.proposals[0].selected < slice_vocab && greedy_prefix.proposals[1].selected == tok_dropped, "first-N slice greedy proposals changed");

    // Target rows over the full vocabulary. Row r is the target law after r accepted proposals.
    std::vector<float> target(size_t(positions + 1u) * full_vocab, -30.0f);
    const auto at = [&](uint32_t row, uint32_t token) -> float& { return target[size_t(row) * full_vocab + token]; };
    at(0, tok_end_turn) = 2.0f; at(0, 7u) = 1.6f; at(0, tok_outside) = 1.2f;
    at(1, tok_think_close) = 2.0f; at(1, 5u) = 0.8f; at(1, 3000u) = 2.2f;
    at(2, tok_tool_call) = 2.0f; at(2, 1500u) = 2.0f;
    at(3, 9u) = 2.0f;
    std::array<SampledTargetRow, positions + 1u> targets{};
    for (uint32_t r = 0; r <= positions; ++r) targets[r] = SampledTargetRow{base_position + 1u + r, std::span<const float>(target).subspan(size_t(r) * full_vocab, full_vocab)};
    // Greedy target that agrees: the drafted control token is accepted. The first-N slice has to be corrected to it instead.
    {
        std::vector<float> agree(target.size(), -30.0f);
        agree[tok_end_turn] = 9.0f; agree[full_vocab + tok_think_close] = 9.0f; agree[2u * full_vocab + 3u] = 9.0f; agree[3u * full_vocab + 3u] = 9.0f;
        std::array<SampledTargetRow, positions + 1u> rows{};
        for (uint32_t r = 0; r <= positions; ++r) rows[r] = SampledTargetRow{base_position + 1u + r, std::span<const float>(agree).subspan(size_t(r) * full_vocab, full_vocab)};
        const auto accepted = decide_sampled_path(identity_of_path, std::span(greedy.proposals).first(positions), identity_of_path, rows, SamplingPolicy{}, 16u, {}, greedy.random_after, start.words_consumed());
        check(accepted.accepted >= 1u && accepted.tokens[0].id == tok_end_turn && accepted.tokens[0].accepted_proposal, "drafted control token was not accepted by an agreeing target");
        const auto corrected = decide_sampled_path(identity_of_path, std::span(greedy_prefix.proposals).first(positions), identity_of_path, rows, SamplingPolicy{}, 16u, {}, greedy_prefix.random_after, start.words_consumed());
        check(corrected.accepted == 0u && corrected.count == 1u && corrected.tokens[0].id == tok_end_turn && !corrected.tokens[0].accepted_proposal,
              "first-N slice did not need a correction for the control token");
    }

    // Sampled path. Each law must be the law its proposal was drawn from, keyed by token IDs of the set, and the committed tokens must follow the target law whatever the draft law is.
    const SamplingPolicy sampled{0.8, 20u, 1.0, 0.0};
    const auto p0 = sampling_distribution(targets[0].logits, sampled), p1 = sampling_distribution(targets[1].logits, sampled);
    std::map<uint32_t, uint32_t> first_counts, second_counts;
    uint32_t first_accepted = 0, control_drawn_at_1 = 0, tool_drawn_at_1 = 0, outcomes = 0;
    constexpr uint32_t trials = 40000u;
    for (uint32_t seed = 0; seed < trials; ++seed) {
        const SamplingRng rng(seed);
        const auto drawn = dflash2_selector_proposals(control.selector, positions, full_vocab, base_position, anchor, sampled, rng);
        if (seed < 256u) {
            auto replay = rng;
            uint32_t previous = anchor;
            for (uint32_t pos = 0; pos < positions; ++pos) {
                const auto& proposal = drawn.proposals[pos];
                check(proposal.actual_q.vocabulary() == full_vocab && proposal.predecessor == previous, "sampled proposal law or predecessor is not over full-vocabulary token IDs");
                uint64_t units = 0;
                for (uint32_t s = 0; s < proposal.actual_q.size(); ++s) {
                    check(member[proposal.actual_q.identifiers()[s]] == 1, "sampled proposal law has mass on a token outside the gathered set");
                    units += proposal.actual_q.mass_units()[s];
                }
                check(units == sampled_path_grid_size, "sampled proposal law does not sum to the whole grid");
                const uint64_t ticket = proposal.actual_q.deterministic() ? 0ull : uint64_t(std::ldexp(replay.uniform(), 53));
                check(proposal.actual_q.sample_at(ticket) == proposal.selected, "proposal was not drawn from the law that verification will use");
                previous = proposal.selected;
            }
            check(replay == drawn.random_after, "proposal entropy accounting differs");
            const auto& law1 = drawn.proposals[1].actual_q;
            check(law1.units(tok_think_close) > 0 && law1.units(tok_think_close) < sampled_path_grid_size && law1.units(tok_tool_call) > 0 && law1.units(5u) > 0,
                  "position 1 law lost the control tokens or stopped being a mixed law");
        }
        control_drawn_at_1 += drawn.proposals[1].selected == tok_think_close;
        tool_drawn_at_1 += drawn.proposals[1].selected == tok_tool_call;
        const auto decision = decide_sampled_path(identity_of_path, std::span(drawn.proposals).first(positions), identity_of_path, targets, sampled, 16u, {}, drawn.random_after, rng.words_consumed());
        check(decision.count >= 1u, "sampled path committed nothing");
        ++first_counts[decision.tokens[0].id];
        outcomes |= 1u << std::min(decision.accepted, 3u);
        if (decision.accepted >= 1u) {
            check(decision.tokens[0].id == tok_end_turn && decision.count >= 2u, "accepted first proposal is not the drafted control token");
            ++first_accepted;
            ++second_counts[decision.tokens[1].id];
        }
    }
    check(control_drawn_at_1 > 0 && tool_drawn_at_1 > 0, "control tokens were not drawn from the sampled law");
    check((outcomes & 7u) == 7u, "sampled path did not exercise rejection, one acceptance and two acceptances");
    for (const auto token : {tok_end_turn, 7u, tok_outside})
        check(std::abs(double(first_counts[token]) / trials - p0.probability(token)) < 0.015, "first committed token does not follow the target law");
    for (const auto token : {tok_think_close, 5u, 3000u})
        check(std::abs(double(second_counts[token]) / first_accepted - p1.probability(token)) < 0.015, "second committed token does not follow the target law");
    check(first_counts[tok_outside] > 0 && second_counts[3000u] > 0, "tokens outside the gathered set were not recoverable");

    // Lossless horizon proposal schedule: cooled + nucleus/min_p actual_q with calibrated controller confidence must still
    // produce exact target-law committed tokens and exact RNG entropy accounting across all 40,000 seeds.
    {
        const SamplingPolicy horizon_pol{0.8, 20u, 0.95, 0.02};
        const auto hp0 = sampling_distribution(targets[0].logits, horizon_pol);
        const auto hp1 = sampling_distribution(targets[1].logits, horizon_pol);
        std::map<uint32_t, uint32_t> h_first, h_second;
        uint32_t h_first_accepted = 0, h_outcomes = 0;
        for (uint32_t seed = 0; seed < trials; ++seed) {
            const SamplingRng rng(100000u + seed);
            const auto drawn = dflash2_selector_proposals(
                control.selector, positions, full_vocab, base_position, anchor, horizon_pol, rng, DFlash2ProposalSchedule::horizon);
            if (seed == 0u) {
                const auto stock_drawn = dflash2_selector_proposals(
                    control.selector, positions, full_vocab, base_position, anchor, horizon_pol, rng, DFlash2ProposalSchedule::stock);
                check(drawn.confidences[1] >= stock_drawn.confidences[1],
                      "horizon controller confidence (tau_conf = 0.85) must not be flatter than raw stock confidence");
                check(drawn.proposals[2].actual_q.size() <= stock_drawn.proposals[2].actual_q.size(),
                      "horizon nucleus/min_p schedule must trim or preserve candidate count");
            }
            if (seed < 256u) {
                auto replay = rng;
                uint32_t previous = anchor;
                for (uint32_t pos = 0; pos < positions; ++pos) {
                    const auto& proposal = drawn.proposals[pos];
                    check(proposal.actual_q.vocabulary() == full_vocab && proposal.predecessor == previous,
                          "horizon proposal law or predecessor is not over full-vocabulary token IDs");
                    uint64_t units = 0;
                    for (uint32_t s = 0; s < proposal.actual_q.size(); ++s) {
                        check(member[proposal.actual_q.identifiers()[s]] == 1,
                              "horizon proposal law has mass on a token outside the gathered set");
                        units += proposal.actual_q.mass_units()[s];
                    }
                    check(units == sampled_path_grid_size, "horizon proposal law does not sum to the whole grid");
                    const uint64_t ticket = proposal.actual_q.deterministic() ? 0ull : uint64_t(std::ldexp(replay.uniform(), 53));
                    check(proposal.actual_q.sample_at(ticket) == proposal.selected,
                          "horizon proposal was not drawn from the law that verification will use");
                    previous = proposal.selected;
                }
                check(replay == drawn.random_after, "horizon proposal entropy accounting differs");
            }
            const auto decision = decide_sampled_path(
                identity_of_path, std::span(drawn.proposals).first(positions), identity_of_path, targets,
                horizon_pol, 16u, {}, drawn.random_after, rng.words_consumed());
            check(decision.count >= 1u, "horizon sampled path committed nothing");
            ++h_first[decision.tokens[0].id];
            h_outcomes |= 1u << std::min(decision.accepted, 3u);
            if (decision.accepted >= 1u) {
                ++h_first_accepted;
                ++h_second[decision.tokens[1].id];
            }
        }
        check((h_outcomes & 7u) == 7u, "horizon sampled path did not exercise rejection, one acceptance and two acceptances");
        for (const auto token : {tok_end_turn, 7u, tok_outside}) {
            check(std::abs(double(h_first[token]) / trials - hp0.probability(token)) < 0.015,
                  "first committed token under horizon schedule does not follow exact target law");
        }
        for (const auto token : {tok_think_close, 5u, 3000u}) {
            check(std::abs(double(h_second[token]) / h_first_accepted - hp1.probability(token)) < 0.015,
                  "second committed token under horizon schedule does not follow exact target law");
        }
    }

    g.release(control_table);
    g.release(control_w);
    // The first-N slice can be chosen again once the gathered slice is released, with the same result as before.
    const auto again_w = g.suballocate_draft_output_slice(full_w, slice_vocab, hidden);
    const auto again = device.draft(again_w, slice_vocab, {});
    check(same_bits(again.logits, prefix.logits) && again.selector == prefix.selector, "first-N slice differs after a gathered slice was used and released");
    for (const auto view : {device.top_vals, device.top_ids, device.logits, device.successor, device.predecessor, device.selector_h, device.h, full_w}) g.release(view);
    check(g.memory().live_bytes == initial_bytes, "gathered draft vocabulary fixture leaked GPU storage");
}

void test_parser_and_first_set() {
    // The first production set: the 33 added tokens replace 33 single-byte tokens that valid UTF-8 text cannot contain or that are C0 controls.
    const auto ids = parse_dflash2_vocab_gather("0-123,126-176,197-201,213-32767,248044-248076", 248320u);
    check(ids.size() == 32768u && ids.front() == 0u && ids.back() == 248076u && std::ranges::is_sorted(ids), "first gathered set is not 32768 ascending IDs");
    check(std::ranges::binary_search(ids, 248046u) && std::ranges::binary_search(ids, 248058u) && std::ranges::binary_search(ids, 248059u) &&
          std::ranges::binary_search(ids, 248068u) && std::ranges::binary_search(ids, 248069u), "first gathered set lost a control token");
    check(!std::ranges::binary_search(ids, 124u) && !std::ranges::binary_search(ids, 187u) && !std::ranges::binary_search(ids, 212u) &&
          std::ranges::binary_search(ids, 197u) && std::ranges::binary_search(ids, 213u), "first gathered set drop list differs");
}

std::vector<std::byte> pack_synthetic_selector(uint32_t max_pos,
                                               const std::vector<uint32_t>& cands,
                                               const std::vector<float>& unary,
                                               const std::vector<float>& edges) {
    check((max_pos == 7u || max_pos == 15u) &&
              cands.size() == size_t(max_pos) * 16u &&
              unary.size() == size_t(max_pos) * 16u &&
              edges.size() == size_t(max_pos) * 256u,
          "synthetic selector buffer dimensions mismatch");
    std::vector<std::byte> buf(size_t(max_pos) * (16u * 8u + 256u * 4u));
    auto* c_dst = reinterpret_cast<uint32_t*>(buf.data());
    auto* u_dst = reinterpret_cast<float*>(buf.data() + size_t(max_pos) * 16u * sizeof(uint32_t));
    auto* e_dst = reinterpret_cast<float*>(buf.data() + size_t(max_pos) * 16u * (sizeof(uint32_t) + sizeof(float)));
    std::memcpy(c_dst, cands.data(), cands.size() * sizeof(uint32_t));
    std::memcpy(u_dst, unary.data(), unary.size() * sizeof(float));
    std::memcpy(e_dst, edges.data(), edges.size() * sizeof(float));
    return buf;
}

void test_adaptive_causal_width_selection() {
    constexpr uint32_t vocab = 64u, base_pos = 32u, anchor = 0u;
    const SamplingPolicy policy{1.0, 20u, 1.0, 0.0};
    const SampledPathIdentity id_path{1ull, 1ull, 1ull, base_pos + 1u, vocab, anchor};

    // Uniform 50/50 target over tokens {0, 1} across up to 16 rows.
    std::vector<float> target_buf(16u * vocab, -80.0f);
    for (uint32_t r = 0; r < 16u; ++r) {
        target_buf[size_t(r) * vocab + 0u] = 0.0f;
        target_buf[size_t(r) * vocab + 1u] = 0.0f;
    }
    std::array<SampledTargetRow, 16> targets{};
    for (uint32_t r = 0; r < 16u; ++r) {
        targets[r] = SampledTargetRow{base_pos + 1u + r, std::span<const float>(target_buf).subspan(size_t(r) * vocab, vocab)};
    }
    const auto p0_dist = sampling_distribution(targets[0].logits, policy);
    check(std::abs(p0_dist.probability(1u) - 0.5) < 1e-12, "synthetic 50/50 target distribution drifted");

    const auto commit_first_token = [&](const DFlash2AdaptiveSelectorProposals& sel, const SamplingRng& seed_rng) -> uint32_t {
        if (sel.count == 0u) {
            check(sel.random_after == seed_rng, "zero-proposal adaptive draft must not consume proposal RNG words");
            auto direct_rng = sel.random_after;
            return sample(p0_dist, direct_rng);
        }
        auto replay = seed_rng;
        for (uint32_t p = 0; p < sel.count; ++p) {
            if (!sel.proposals[p].actual_q.deterministic()) static_cast<void>(replay.uniform());
        }
        check(replay == sel.random_after, "adaptive proposal RNG word count diverged from active proposals");
        const auto dec = decide_sampled_path(
            id_path, std::span(sel.proposals).first(sel.count), id_path,
            std::span(targets).first(sel.count + 1u), policy, 16u, {}, sel.random_after, seed_rng.words_consumed());
        check(dec.count >= 1u, "adaptive sampled path committed zero tokens");
        return dec.tokens[0].id;
    };

    // 1. #136 P0 counterexample (100,000 seeds): stock DFlash2VerifyBudget with outcome-dependent width 1 vs 3.
    // Under the pre-fix post-draw selector + RNG rewind, drawing token 1 at pos 0 (1/16 mass on [1/16, 2/16)) triggered
    // high pos-1 edge confidence (verify_rows = 3, retaining and accepting token 1), whereas all other draws chose
    // verify_rows = 1 and rewound after_anchor, shifting token 1's marginal probability from 50.00% to 9/16 = 56.25%.
    {
        std::vector<uint32_t> cands(7u * 16u);
        for (uint32_t p = 0; p < 7u; ++p) for (uint32_t i = 0; i < 16u; ++i) cands[p * 16u + i] = i;
        std::vector<float> unary(7u * 16u, 0.0f);
        std::vector<float> edges(7u * 256u, 0.0f);
        for (uint32_t i = 0; i < 16u; ++i) {
            edges[(1u * 16u + 1u) * 16u + i] = (i == 0u) ? 24.0f : -24.0f;
            edges[(2u * 16u + 0u) * 16u + i] = (i == 0u) ? 24.0f : -24.0f;
        }
        const auto sel_bytes = pack_synthetic_selector(7u, cands, unary, edges);
        const DFlash2VerifyBudget stock_budget{};
        const DFlash2VerifyRowSelectionOptions opts{base_pos, 3u, 4u, true, false};

        constexpr uint32_t kSeeds = 100000u;
        uint32_t legacy_biased_ones = 0;
        uint32_t causal_fixed_ones = 0;
        for (uint32_t seed = 0; seed < kSeeds; ++seed) {
            const SamplingRng rng(seed);
            // Witness that the pre-fix post-draw stopping + RNG rewind rule indeed produces ~56.25% bias on this fixture.
            {
                const auto post = dflash2_selector_proposals(sel_bytes, 3u, vocab, base_pos, anchor, policy, rng);
                const uint32_t v_rows = dflash2_choose_verify_rows(post.confidences, stock_budget, opts);
                const uint32_t act_k = v_rows - 1u;
                if (act_k == 0u) {
                    auto direct_rng = rng;
                    legacy_biased_ones += (sample(p0_dist, direct_rng) == 1u);
                } else {
                    auto rewound = rng;
                    for (uint32_t p = 0; p < act_k; ++p) {
                        if (!post.proposals[p].actual_q.deterministic()) static_cast<void>(rewound.uniform());
                    }
                    const auto dec = decide_sampled_path(
                        id_path, std::span(post.proposals).first(act_k), id_path,
                        std::span(targets).first(act_k + 1u), policy, 16u, {}, rewound, rng.words_consumed());
                    legacy_biased_ones += (dec.tokens[0].id == 1u);
                }
            }
            // Production causal pre-draw selector must match the exact 50.00% target distribution.
            const auto causal = dflash2_adaptive_selector_proposals(
                sel_bytes, 3u, vocab, base_pos, anchor, policy, rng, stock_budget, opts);
            causal_fixed_ones += (commit_first_token(causal, rng) == 1u);
        }
        const double legacy_freq = double(legacy_biased_ones) / double(kSeeds);
        const double causal_freq = double(causal_fixed_ones) / double(kSeeds);
        check(legacy_freq > 0.55 && std::abs(legacy_freq - 0.5625) < 0.01,
              "counterexample witness failed to reproduce the 56.25% outcome-dependent stopping bias");
        check(std::abs(causal_freq - 0.50) < 0.006,
              "causal pre-draw width selection drifted from 50.00% target distribution on #136 counterexample");
    }

    // 2. Active-proposal RNG-rewind counterexample (width 2 vs 4, active_k > 0) + all controller modes:
    // stock verify_budget, measured_budget callback, qwen4_adaptive bridge, 16-row burst (max_pos = 15 with active_k <= 7 and > 7),
    // and horizon proposal schedule.
    {
        std::vector<uint32_t> cands7(7u * 16u), cands15(15u * 16u);
        for (uint32_t p = 0; p < 7u; ++p) for (uint32_t i = 0; i < 16u; ++i) cands7[p * 16u + i] = i;
        for (uint32_t p = 0; p < 15u; ++p) for (uint32_t i = 0; i < 16u; ++i) cands15[p * 16u + i] = i;

        std::vector<float> unary7(7u * 16u, -80.0f);
        // pos 0: q_0(0) = 3/4, q_0(1) = 1/4 -> conf[0] ~ 0.75 (or >= 0.90 in qwen4_adaptive test below).
        unary7[0u * 16u + 0u] = std::log(3.0f);
        unary7[0u * 16u + 1u] = 0.0f;
        // pos 1: q_1(0) = 7/8, q_1(1) = 1/8.
        unary7[1u * 16u + 0u] = std::log(7.0f);
        unary7[1u * 16u + 1u] = 0.0f;
        for (uint32_t p = 2u; p < 7u; ++p) {
            for (uint32_t i = 0; i < 16u; ++i) unary7[p * 16u + i] = 0.0f;
        }
        std::vector<float> edges7(7u * 256u, 0.0f);
        for (uint32_t i = 0; i < 16u; ++i) {
            edges7[(2u * 16u + 0u) * 16u + i] = (i == 0u) ? 24.0f : -24.0f;
            edges7[(3u * 16u + 0u) * 16u + i] = (i == 0u) ? 24.0f : -24.0f;
        }
        const auto sel7 = pack_synthetic_selector(7u, cands7, unary7, edges7);

        const auto same_law = [](const SampledSparseLaw& a, const SampledSparseLaw& b) {
            return a.vocabulary() == b.vocabulary() &&
                   std::ranges::equal(a.identifiers(), b.identifiers()) &&
                   std::ranges::equal(a.mass_units(), b.mass_units());
        };

        // Greedy (temperature == 0.0) must match an independent argmax + runner-up chain reference and freeze a transcript hash.
        {
            const SamplingPolicy greedy_pol{};
            const SamplingRng grng(42u);
            const DFlash2VerifyBudget vb{};
            uint64_t transcript_hash = 14695981039346656037ull;
            const auto fnv_u64 = [&](uint64_t v) {
                for (unsigned b = 0; b < 8u; ++b) {
                    transcript_hash ^= (v >> (8u * b)) & 0xffull;
                    transcript_hash *= 1099511628211ull;
                }
            };
            for (uint32_t fixture = 0; fixture < 16u; ++fixture) {
                std::vector<uint32_t> gcands(7u * 16u);
                std::vector<float> gunary(7u * 16u);
                std::vector<float> gedges(7u * 256u);
                for (uint32_t p = 0; p < 7u; ++p) {
                    for (uint32_t i = 0; i < 16u; ++i) {
                        gcands[p * 16u + i] = i * 4u + ((fixture * 7u + p * 11u + i * 3u) % 4u);
                        gunary[p * 16u + i] = float(int((fixture * 13u + p * 29u + i * 11u) % 41u) - 20) * 0.25f;
                        for (uint32_t pred = 0; pred < 16u; ++pred) {
                            gedges[(p * 16u + pred) * 16u + i] =
                                float(int((fixture * 17u + p * 23u + pred * 31u + i * 5u) % 37u) - 18) * 0.1875f;
                        }
                    }
                }
                const auto gsel = pack_synthetic_selector(7u, gcands, gunary, gedges);
                const DFlash2VerifyRowSelectionOptions gopts{base_pos + fixture, 7u, 8u, true, (fixture & 1u) != 0u};
                const auto got = dflash2_adaptive_selector_proposals(gsel, 7u, vocab, base_pos + fixture, anchor, greedy_pol, grng, vb, gopts);
                check(got.random_after == grng, "greedy adaptive selector consumed RNG words");

                // Independent argmax chain reference over raw (gcands, gunary, gedges).
                std::array<float, 15> ref_conf{};
                uint32_t pred_slot = 0u;
                uint32_t prev_tok = anchor;
                for (uint32_t p = 0; p < 7u; ++p) {
                    float best_s = -std::numeric_limits<float>::infinity();
                    uint32_t best_i = 0u;
                    std::array<float, 16> scores{};
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const float s = gunary[p * 16u + i] + gedges[(p * 16u + pred_slot) * 16u + i];
                        scores[i] = s;
                        if (s > best_s || (s == best_s && gcands[p * 16u + i] < gcands[p * 16u + best_i])) {
                            best_s = s;
                            best_i = i;
                        }
                    }
                    double denom = 0.0;
                    for (uint32_t i = 0; i < 16u; ++i) denom += std::exp(double(scores[i] - best_s));
                    ref_conf[p] = float(1.0 / denom);

                    const uint32_t expected_tok = gcands[p * 16u + best_i];
                    check(got.proposals[p].position == base_pos + fixture + 1u + p, "greedy proposal position mismatch");
                    check(got.proposals[p].predecessor == prev_tok, "greedy proposal predecessor mismatch");
                    check(got.proposals[p].selected == expected_tok, "greedy proposal token diverged from independent argmax");
                    check(got.proposals[p].actual_q.deterministic() &&
                          got.proposals[p].actual_q.units(expected_tok) == sampled_path_grid_size,
                          "greedy proposal law is not an exact point mass");
                    check(std::bit_cast<uint32_t>(got.confidences[p]) == std::bit_cast<uint32_t>(ref_conf[p]),
                          "greedy confidence float bits diverged from independent softmax");
                    fnv_u64(expected_tok);
                    fnv_u64(std::bit_cast<uint32_t>(got.confidences[p]));
                    prev_tok = expected_tok;
                    pred_slot = best_i;
                }
                const uint32_t expected_rows = dflash2_choose_verify_rows(ref_conf, vb, gopts);
                check(got.count + 1u == expected_rows, "greedy active proposal count mismatch");
                fnv_u64(got.count);
                fnv_u64(got.random_after.words_consumed());
            }
            check(transcript_hash == 0xce43070fd55cacf7ull, "frozen greedy adaptive selector transcript digest drifted");
        }

        // Measured budget callback cap enforcement: validate against std::min(cap_rows, 8u), refusing 0 and measured_cap + 1.
        {
            const DFlash2VerifyBudget vb_cap{};
            std::vector<float> u15_cap(15u * 16u, 0.0f);
            std::vector<float> e15_cap(15u * 256u, 0.0f);
            const auto sel15_cap = pack_synthetic_selector(15u, cands15, u15_cap, e15_cap);
            const DFlash2VerifyRowSelectionOptions opts16{base_pos, 15u, 16u, true, false}; // cap_rows = 16 -> measured_cap = 8
            rejects([&] {
                static_cast<void>(dflash2_adaptive_selector_proposals(
                    sel15_cap, 15u, vocab, base_pos, anchor, policy, SamplingRng(7u), vb_cap, opts16,
                    [](uint32_t, std::span<const float, 7>, uint32_t) { return 0u; }));
            }, "measured_budget returning 0 was not refused");
            const auto ok8 = dflash2_adaptive_selector_proposals(
                sel15_cap, 15u, vocab, base_pos, anchor, policy, SamplingRng(7u), vb_cap, opts16,
                [](uint32_t, std::span<const float, 7>, uint32_t cap) {
                    check(cap == 8u, "measured_budget did not advertise min(cap_rows, 8)");
                    return cap;
                });
            check(ok8.count == 7u, "measured_budget returning advertised cap 8 did not select 7 proposals");
            rejects([&] {
                static_cast<void>(dflash2_adaptive_selector_proposals(
                    sel15_cap, 15u, vocab, base_pos, anchor, policy, SamplingRng(7u), vb_cap, opts16,
                    [](uint32_t, std::span<const float, 7>, uint32_t cap) { return cap + 1u; }));
            }, "measured_budget returning 9 (> advertised cap 8, <= cap_rows 16) was not refused");

            const DFlash2VerifyRowSelectionOptions opts5{base_pos, 7u, 5u, true, false}; // measured_cap = 5
            const auto ok5 = dflash2_adaptive_selector_proposals(
                sel7, 7u, vocab, base_pos, anchor, policy, SamplingRng(7u), vb_cap, opts5,
                [](uint32_t, std::span<const float, 7>, uint32_t cap) {
                    check(cap == 5u, "measured_budget did not advertise cap 5");
                    return 5u;
                });
            check(ok5.count == 4u, "measured_budget returning cap 5 did not select 4 proposals");
            rejects([&] {
                static_cast<void>(dflash2_adaptive_selector_proposals(
                    sel7, 7u, vocab, base_pos, anchor, policy, SamplingRng(7u), vb_cap, opts5,
                    [](uint32_t, std::span<const float, 7>, uint32_t) { return 6u; }));
            }, "measured_budget returning 6 (> cap 5) was not refused");
        }

        // Verify exact 50/50 target law across stock budget (active_k > 0), measured_budget, and horizon schedule.
        constexpr uint32_t kTrials = 40000u;
        uint32_t ones_stock = 0, ones_measured = 0, ones_horizon = 0;
        const DFlash2VerifyBudget vb{};
        const DFlash2VerifyRowSelectionOptions opts7{base_pos, 4u, 5u, true, false};
        const DFlash2MeasuredBudget measured_cb = [](uint32_t pos, std::span<const float, 7> conf, uint32_t cap) -> uint32_t {
            const uint32_t want = ((pos & 1u) == 0u && conf[2] > 0.5f) ? 4u : 2u;
            return std::min(want, cap);
        };
        const SamplingPolicy horizon_pol{0.9, 20u, 0.95, 0.02};
        const auto p0_horizon = sampling_distribution(targets[0].logits, horizon_pol);
        for (uint32_t seed = 0; seed < kTrials; ++seed) {
            const SamplingRng rng(500000u + seed);
            const auto s_out = dflash2_adaptive_selector_proposals(sel7, 4u, vocab, base_pos, anchor, policy, rng, vb, opts7);
            check(s_out.count >= 1u, "expected active proposals on high-confidence active_k > 0 fixture");
            ones_stock += (commit_first_token(s_out, rng) == 1u);

            const uint32_t m_base = base_pos + (seed & 1u);
            const DFlash2VerifyRowSelectionOptions m_opts{m_base, 4u, 5u, true, false};
            const auto m_out = dflash2_adaptive_selector_proposals(
                sel7, 4u, vocab, m_base, anchor, policy, rng, vb, m_opts, measured_cb);
            check(m_out.count == 1u || m_out.count == 3u, "measured_budget callback row selection ignored");
            check(m_out.count == (((m_base & 1u) == 0u) ? 3u : 1u), "measured_budget base_position forwarding mismatch");
            {
                const SampledPathIdentity m_id{1ull, 1ull, 1ull, m_base + 1u, vocab, anchor};
                std::array<SampledTargetRow, 5> m_targets{};
                for (uint32_t r = 0; r <= m_out.count; ++r) {
                    m_targets[r] = SampledTargetRow{m_base + 1u + r, targets[r].logits};
                }
                const auto m_dec = decide_sampled_path(
                    m_id, std::span(m_out.proposals).first(m_out.count), m_id,
                    std::span(m_targets).first(m_out.count + 1u), policy, 16u, {}, m_out.random_after, rng.words_consumed());
                ones_measured += (m_dec.tokens[0].id == 1u);
            }

            const auto h_out = dflash2_adaptive_selector_proposals(
                sel7, 4u, vocab, base_pos, anchor, horizon_pol, rng, vb, opts7, {}, DFlash2ProposalSchedule::horizon);
            if (h_out.count == 0u) {
                auto drng = h_out.random_after;
                ones_horizon += (sample(p0_horizon, drng) == 1u);
            } else {
                const auto dec = decide_sampled_path(
                    id_path, std::span(h_out.proposals).first(h_out.count), id_path,
                    std::span(targets).first(h_out.count + 1u), horizon_pol, 16u, {}, h_out.random_after, rng.words_consumed());
                ones_horizon += (dec.tokens[0].id == 1u);
            }
        }
        check(std::abs(double(ones_stock) / kTrials - 0.50) < 0.01, "stock adaptive active_k > 0 drifted from target law");
        check(std::abs(double(ones_measured) / kTrials - 0.50) < 0.01, "measured_budget adaptive path drifted from target law");
        check(std::abs(double(ones_horizon) / kTrials - p0_horizon.probability(1u)) < 0.01,
              "horizon adaptive path drifted from target law");

        // Verify qwen4_adaptive bridge ([0.25, 0.90] rebound) and 16-row burst (max_pos = 15 with both active_k <= 7 and active_k > 7).
        std::vector<float> unary15(15u * 16u, -80.0f);
        for (uint32_t p = 0; p < 15u; ++p) {
            if (p == 2u) {
                // Moderate bridge confidence ~0.40 (>= 0.25) so stock stops at verify_rows = 3 while qwen4_adaptive bridges to pos 3 (>= 0.90).
                unary15[p * 16u + 0u] = std::log(2.0f);
                unary15[p * 16u + 1u] = 0.0f;
                unary15[p * 16u + 2u] = 0.0f;
            } else {
                unary15[p * 16u + 0u] = std::log(19.0f); // q(0) = 19/20 = 0.95 >= 0.90
                unary15[p * 16u + 1u] = 0.0f;
            }
        }
        std::vector<float> edges15(15u * 256u, 0.0f);
        const auto sel15 = pack_synthetic_selector(15u, cands15, unary15, edges15);
        const std::vector<float> unary7_bridge(unary15.begin(), unary15.begin() + 7u * 16u);
        const std::vector<float> edges7_bridge(edges15.begin(), edges15.begin() + 7u * 256u);
        const auto sel7_bridge = pack_synthetic_selector(7u, cands7, unary7_bridge, edges7_bridge);

        {
            const SamplingRng rng_probe(99u);
            const auto no_bridge = dflash2_adaptive_selector_proposals(
                sel7_bridge, 5u, vocab, base_pos, anchor, policy, rng_probe, vb,
                DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, false});
            const auto with_bridge = dflash2_adaptive_selector_proposals(
                sel7_bridge, 5u, vocab, base_pos, anchor, policy, rng_probe, vb,
                DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, true});
            check(no_bridge.count == 3u && with_bridge.count == 5u && with_bridge.count > no_bridge.count,
                  "qwen4_adaptive bridge did not strictly extend 3 -> 5 proposals across 0.50 dip to >=0.90 rebound");

            // Test exact threshold boundaries on both sides of the 0.25 bridge floor and 0.90 rebound target.
            const auto make_bridge_fixture = [&](float dip_prob, float rebound_prob) {
                std::vector<float> u(7u * 16u, -80.0f);
                // With 7 rival slots at 0.0f (weight 1 each) and slot 0 at log(7 * q / (1 - q)),
                // for any q in [0.125, 1.0) slot 0 is the unique argmax and confidence == w0 / (w0 + 7) == q.
                const auto set_conf = [&](uint32_t pos, float q) {
                    u[pos * 16u + 0u] = std::log(7.0f * q / (1.0f - q));
                    for (uint32_t r = 1u; r <= 7u; ++r) u[pos * 16u + r] = 0.0f;
                };
                set_conf(0u, 0.95f);
                set_conf(1u, 0.95f);
                set_conf(2u, 0.50f); // stock stops at verify_rows = 4 (count = 3) -> bridge scans from pos 3!
                set_conf(3u, dip_prob);
                set_conf(4u, rebound_prob);
                set_conf(5u, 0.20f);
                set_conf(6u, 0.20f);
                return pack_synthetic_selector(7u, cands7, u, edges7_bridge);
            };
            {
                const auto sel_below_dip = make_bridge_fixture(0.24f, 0.92f);
                const auto base_below = dflash2_adaptive_selector_proposals(
                    sel_below_dip, 5u, vocab, base_pos, anchor, policy, rng_probe, vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, false});
                const auto br_below = dflash2_adaptive_selector_proposals(
                    sel_below_dip, 5u, vocab, base_pos, anchor, policy, rng_probe, vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, true});
                check(base_below.count == 3u && br_below.count == 3u,
                      "qwen4_adaptive bridge crossed a dip < 0.25 (0.24)");

                const auto sel_above_dip = make_bridge_fixture(0.26f, 0.92f);
                const auto br_above = dflash2_adaptive_selector_proposals(
                    sel_above_dip, 5u, vocab, base_pos, anchor, policy, rng_probe, vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, true});
                check(br_above.count == 5u,
                      "qwen4_adaptive bridge failed to cross a dip >= 0.25 (0.26) to a 0.92 rebound");

                const auto sel_below_rebound = make_bridge_fixture(0.30f, 0.89f);
                const auto br_no_rebound = dflash2_adaptive_selector_proposals(
                    sel_below_rebound, 5u, vocab, base_pos, anchor, policy, rng_probe, vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, true});
                check(br_no_rebound.count == 3u,
                      "qwen4_adaptive bridge extended onto a rebound < 0.90 (0.89)");

                const auto sel_above_rebound = make_bridge_fixture(0.30f, 0.91f);
                const auto br_yes_rebound = dflash2_adaptive_selector_proposals(
                    sel_above_rebound, 5u, vocab, base_pos, anchor, policy, rng_probe, vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, true});
                check(br_yes_rebound.count == 5u,
                      "qwen4_adaptive bridge failed to extend onto a rebound >= 0.90 (0.91)");
            }

            // max_pos = 15 buffer (evaluated_count = 11) capped to max_verify_rows = 5 (active_k <= 7 strided unpack)
            // and uncapped max_verify_rows = 12 (active_k > 7 burst).
            std::vector<float> burst_unary15(15u * 16u, -80.0f);
            for (uint32_t p = 0; p < 15u; ++p) {
                burst_unary15[p * 16u + 0u] = std::log(39.0f); // 0.975 confidence across all 15 positions
                burst_unary15[p * 16u + 1u] = 0.0f;
            }
            const auto sel15_burst = pack_synthetic_selector(15u, cands15, burst_unary15, edges15);
            const auto strided_narrow = dflash2_adaptive_selector_proposals(
                sel15_burst, 11u, vocab, base_pos, anchor, policy, rng_probe, vb,
                DFlash2VerifyRowSelectionOptions{base_pos, 11u, 5u, true, false});
            check(strided_narrow.count == 4u,
                  "max_pos=15 strided narrow selection did not choose all 4 high-confidence proposals");
            const auto strided_wide = dflash2_adaptive_selector_proposals(
                sel15_burst, 11u, vocab, base_pos, anchor, policy, rng_probe, vb,
                DFlash2VerifyRowSelectionOptions{base_pos, 11u, 12u, true, false});
            check(strided_wide.count == 11u,
                  "16-row burst adaptive path did not select all 11 high-confidence proposals");

            // Independent 15 -> 0 / 3 / 7 / 15 strided unpack check with distinct non-zero predecessor edge tables.
            {
                std::vector<uint32_t> rich_cands15(15u * 16u);
                std::vector<float> rich_unary15(15u * 16u);
                std::vector<float> rich_edges15(15u * 256u);
                for (uint32_t p = 0; p < 15u; ++p) {
                    for (uint32_t i = 0; i < 16u; ++i) {
                        rich_cands15[p * 16u + i] = i * 4u + ((p * 5u + i * 2u + 1u) % 4u);
                        rich_unary15[p * 16u + i] = float(int((p * 17u + i * 9u) % 29u) - 14) * 0.125f;
                        for (uint32_t pred = 0; pred < 16u; ++pred) {
                            rich_edges15[(p * 16u + pred) * 16u + i] =
                                float(int((p * 31u + pred * 13u + i * 7u + 3u) % 33u) - 16) * 0.15625f;
                        }
                    }
                }
                const auto rich_sel15 = pack_synthetic_selector(15u, rich_cands15, rich_unary15, rich_edges15);
                // Pack the first 7 positions into a max_pos = 7 buffer so widths 3 and 7 can be compared directly against an independent 7-row packing!
                const std::vector<uint32_t> rich_cands7(rich_cands15.begin(), rich_cands15.begin() + 7u * 16u);
                const std::vector<float> rich_unary7(rich_unary15.begin(), rich_unary15.begin() + 7u * 16u);
                const std::vector<float> rich_edges7(rich_edges15.begin(), rich_edges15.begin() + 7u * 256u);
                const auto rich_sel7 = pack_synthetic_selector(7u, rich_cands7, rich_unary7, rich_edges7);

                for (const auto sched : {DFlash2ProposalSchedule::stock, DFlash2ProposalSchedule::horizon}) {
                    const SamplingPolicy sp = (sched == DFlash2ProposalSchedule::horizon)
                        ? SamplingPolicy{0.85, 20u, 0.94, 0.03}
                        : SamplingPolicy{0.85, 0u, 1.0, 0.0};
                    const auto full15_ref = dflash2_selector_proposals(
                        rich_sel15, 15u, vocab, base_pos, anchor, sp, rng_probe, sched);
                    const auto first7_ref = dflash2_selector_proposals(
                        rich_sel7, 7u, vocab, base_pos, anchor, sp, rng_probe, sched);
                    // Confirm that positions 0..6 of the 15-row packed buffer match the independent 7-row packed buffer bit-for-bit!
                    for (uint32_t p = 0; p < 7u; ++p) {
                        check(full15_ref.proposals[p].selected == first7_ref.proposals[p].selected &&
                              full15_ref.proposals[p].predecessor == first7_ref.proposals[p].predecessor &&
                              same_law(full15_ref.proposals[p].actual_q, first7_ref.proposals[p].actual_q),
                              "max_pos=15 vs max_pos=7 non-zero edge table unpack mismatch");
                    }

                    for (const uint32_t active_w : {0u, 3u, 7u, 15u}) {
                        const auto got_w = dflash2_adaptive_selector_proposals(
                            rich_sel15, 15u, vocab, base_pos, anchor, sp, rng_probe, vb,
                            DFlash2VerifyRowSelectionOptions{base_pos, 15u, active_w + 1u, false, false},
                            {}, sched);
                        check(got_w.count == active_w, "15 -> 0/3/7/15 strided active count mismatch");
                        SamplingRng expected_rng = rng_probe;
                        for (uint32_t p = 0; p < active_w; ++p) {
                            if (!full15_ref.proposals[p].actual_q.deterministic()) {
                                static_cast<void>(expected_rng.uniform());
                            }
                            check(got_w.proposals[p].position == base_pos + 1u + p,
                                  "strided 15-row proposal position mismatch");
                            check(got_w.proposals[p].predecessor == full15_ref.proposals[p].predecessor,
                                  "strided 15-row predecessor token mismatch");
                            check(got_w.proposals[p].selected == full15_ref.proposals[p].selected,
                                  "strided 15-row selected token ID mismatch");
                            check(same_law(got_w.proposals[p].actual_q, full15_ref.proposals[p].actual_q),
                                  "strided 15-row integer grid law mass mismatch");
                        }
                        check(got_w.random_after == expected_rng,
                              "strided 15-row RNG state mismatch at active width");
                    }
                }
            }

            uint32_t ones_bridge = 0, ones_burst = 0;
            for (uint32_t seed = 0; seed < 20000u; ++seed) {
                const SamplingRng rng(900000u + seed);
                const auto b_sel = dflash2_adaptive_selector_proposals(
                    sel7_bridge, 5u, vocab, base_pos, anchor, policy, rng, vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 5u, 6u, true, true});
                ones_bridge += (commit_first_token(b_sel, rng) == 1u);

                const auto w_sel = dflash2_adaptive_selector_proposals(
                    sel15_burst, 11u, vocab, base_pos, anchor, policy, rng, vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 11u, 12u, true, false});
                ones_burst += (commit_first_token(w_sel, rng) == 1u);
            }
            check(std::abs(double(ones_bridge) / 20000.0 - 0.50) < 0.012,
                  "qwen4_adaptive bridge path drifted from 50.00% target law");
            check(std::abs(double(ones_burst) / 20000.0 - 0.50) < 0.012,
                  "16-row burst adaptive path drifted from 50.00% target law");
        }

        // 3. Deep-row non-finite score refusal must still fire even when active_k would have been 0.
        {
            std::vector<float> flat_unary(7u * 16u, 0.0f);
            std::vector<float> bad_edges(7u * 256u, 0.0f);
            flat_unary[4u * 16u + 3u] = 2.5e38f;
            bad_edges[(4u * 16u + 2u) * 16u + 3u] = 2.5e38f; // unary + edge overflows FP32 to +Inf in deep row 4
            const auto bad_sel = pack_synthetic_selector(7u, cands7, flat_unary, bad_edges);
            rejects([&] {
                static_cast<void>(dflash2_adaptive_selector_proposals(
                    bad_sel, 7u, vocab, base_pos, anchor, policy, SamplingRng(1u), vb,
                    DFlash2VerifyRowSelectionOptions{base_pos, 7u, 1u, true, false}));
            }, "overflowing deep candidate score was ignored when max_verify_rows == 1 (active_k == 0)");
        }
    }
}

void bench(const char* metallib) {
    // Production geometry, informational only: 2560 -> 32768 projection plus selector, first-N slice against the first gathered set.
    constexpr uint32_t bh = 2560u, bv = 248320u, bs = 32768u, brow = bh / 32u * 34u;
    MetalGraph g(metallib, 3072ull << 20);
    g.configure_verify_nax(true);
    g.configure_verify_nax_m8(true);
    g.prepare_verify_nax({});
    g.prepare_dflash2();
    GpuView w{};
    {
        std::vector<std::byte> packed(size_t(bv) * brow);
        for (uint32_t r = 0; r < bv; ++r) {
            std::byte* row = packed.data() + size_t(r) * brow;
            std::memset(row, int((r * 2654435761u) >> 25) - 64, brow);
            for (uint32_t b = 0; b < bh / 32u; ++b) std::memcpy(row + size_t(b) * 2u, &scale_bits, 2);
        }
        w = g.upload(packed, "gather.bench_out", true);
    }
    g.register_lane_matrix(w, {8u, bh, bv, 1u});
    const std::vector<float> h7(7u * bh, 0.0625f), sh7(7u * rank, 0.0625f);
    const auto h = g.upload(std::as_bytes(std::span(h7)), "gather.bench_h");
    const auto sh = g.upload(std::as_bytes(std::span(sh7)), "gather.bench_sh");
    const auto pred = g.zeros(uint64_t(bv) * rank * 2u, "gather.bench_pred");
    const auto succ = g.zeros(uint64_t(bv) * rank * 2u, "gather.bench_succ");
    const auto logits = g.zeros(7ull * bs * 4u, "gather.bench_logits");
    const auto top_ids = g.zeros(7u * 8u * 16u * 4u, "gather.bench_top_ids");
    const auto top_vals = g.zeros(7u * 8u * 16u * 4u, "gather.bench_top_vals");
    const auto out = g.zeros(selector_bytes, "gather.bench_out_sel");
    const auto time = [&](GpuView weight, GpuView table, uint32_t k) {
        double total = 0.0;
        constexpr uint32_t warm = 4u, iterations = 24u;
        for (uint32_t i = 0; i < warm + iterations; ++i) {
            g.begin();
            g.set_dflash2_scope(true);
            g.dflash2_dense_q8(weight, GpuRowsF32{g.slice(h, 0, uint64_t(k) * bh * 4u), k, bh, bh * 4u}, GpuRowsF32{g.slice(logits, 0, uint64_t(k) * bs * 4u), k, bs, uint64_t(bs) * 4u}, false);
            g.dflash2_select(g.slice(logits, 0, uint64_t(k) * bs * 4u), top_ids, top_vals, out, g.slice(sh, 0, uint64_t(k) * rank * 4u), pred, succ, k, bs, 200000u, bv, table);
            g.set_dflash2_scope(false);
            const auto batch = g.submit();
            if (i >= warm) total += batch.gpu_ms;
        }
        return total / iterations;
    };
    const auto prefix_w = g.suballocate_draft_output_slice(w, bs, bh);
    const double prefix3 = time(prefix_w, {}, 3u), prefix7 = time(prefix_w, {}, 7u);
    const auto ids = parse_dflash2_vocab_gather("0-123,126-176,197-201,213-32767,248044-248076", bv);
    const auto before = g.memory().live_bytes;
    const auto gathered_w = g.gather_draft_output_slice(w, ids, bh);
    const auto table = g.upload(std::as_bytes(std::span(ids)), "gather.bench_table", true);
    const auto extra = g.memory().live_bytes - before;
    check(std::ranges::equal(g.read(g.slice(gathered_w, uint64_t(bs - 33u) * brow, 33ull * brow)), g.read(g.slice(w, uint64_t(248044u) * brow, 33ull * brow))),
          "production-geometry gather did not place the added tokens in the last 33 rows");
    const double gathered3 = time(gathered_w, table, 3u), gathered7 = time(gathered_w, table, 7u);
    g.release(table);
    g.release(gathered_w);
    const auto prefix_again = g.suballocate_draft_output_slice(w, bs, bh);
    const double prefix3b = time(prefix_again, {}, 3u), prefix7b = time(prefix_again, {}, 7u);
    std::cout << "dflash2_gather bench (model-free, 2560->32768 projection + selector, gpu_ms per draft): first_n_k3=" << prefix3 << " gathered_k3=" << gathered3
              << " first_n_k3_repeat=" << prefix3b << " first_n_k7=" << prefix7 << " gathered_k7=" << gathered7 << " first_n_k7_repeat=" << prefix7b
              << " gathered_extra_bytes=" << extra << " q8_tile64_cache=" << q8_tile64_cache_enabled << '\n';
    for (const auto view : {out, top_vals, top_ids, logits, succ, pred, sh, h, w}) g.release(view);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const bool correctness_only = argc == 3 && std::strcmp(argv[2], "--correctness-only") == 0;
        check(argc == 2 || correctness_only, "usage: test-dflash2_gather METALLIB [--correctness-only]");
        test_parser_and_first_set();
        test_adaptive_causal_width_selection();
        const auto fixture = make_fixture();
        for (const auto layout : {PrefillWeightLayout::gguf, PrefillWeightLayout::q8_lanes_v1})
            for (const bool m8 : {false, true}) test_layout(argv[1], fixture, layout, m8);
        std::cout << "PASS DFlash2 gathered draft vocabulary: identity set bit-identical to the first-N slice, control tokens proposed under their own IDs, "
                     "selector equal to full-vocabulary selection restricted to the set, sampled path follows the target law; checks=" << checks
                  << " q8_tile64_cache=" << q8_tile64_cache_enabled << '\n';
        if (!correctness_only) bench(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
