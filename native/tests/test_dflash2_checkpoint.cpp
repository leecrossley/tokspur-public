#include "tokspur/dflash2_checkpoint.hpp"
#include "tokspur/dflash2_drafter.hpp"
#include "tokspur/derived_pack.hpp"
#include "tokspur/shared_prefix_eviction.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace tokspur;

namespace {
unsigned checks = 0;
void check(bool value, const char* why) { ++checks; if (!value) throw std::runtime_error(why); }
uint16_t sample(uint32_t layer, uint32_t value, uint32_t head, uint32_t channel, uint32_t position) {
    return uint16_t(31 * position + 7919 * layer + 1237 * value + 71 * head + 13 * channel);
}

constexpr bool bounded_work =
#if defined(TOKSPUR_PRIVATE_DFLASH2_CACHE_WORK) && TOKSPUR_PRIVATE_DFLASH2_CACHE_WORK
    true;
#else
    false;
#endif

void intermediate_prefill_checkpoint(uint32_t total_rows, uint32_t chunk_rows, bool shared_prefix_cache, uint32_t packet_rows = 65536) {
    constexpr uint32_t window = 2048;
    std::array<std::vector<uint16_t>, 2> ring;
    for (auto& plane : ring) plane.assign(window, 0xdead);
    uint32_t skipped = 0, captures = 0;
    const auto write_rows = [&](auto& destination, uint32_t first, uint32_t end) {
        for (uint32_t value = 0; value < 2; ++value) for (uint32_t position = first; position < end; ++position)
            destination[value][position % window] = sample(0, value, 0, 0, position);
    };
    const auto check_live = [&](const auto& actual, uint32_t prefix) {
        for (uint32_t value = 0; value < 2; ++value) for (uint32_t position = prefix - std::min(prefix, window); position < prefix; ++position)
            check(actual[value][position % window] == sample(0, value, 0, 0, position), "prefill checkpoint retained stale or missing ring rows");
    };
    for (uint32_t base = 0; base < total_rows;) {
        const uint32_t packet_end = std::min(total_rows, (base / packet_rows + 1) * packet_rows);
        const uint32_t rows = std::min(chunk_rows, packet_end - base);
        const uint64_t remaining = packet_end - base - rows;
        const auto effective_remaining = dflash2_prefill_remaining_after(remaining, shared_prefix_cache, base + rows, 2048);
        const auto plan = dflash2_context_commit_plan(rows, effective_remaining, window);
        skipped += plan.keep_from;
        write_rows(ring, base + plan.keep_from, base + rows);
        base += rows; // The logical frontier advances even when the original optimisation skipped writes.
        if (base == packet_end) check_live(ring, base);
        if (!shared_prefix_cache || base > 2048 || base % 512) continue;
        ++captures;
        const DFlash2CheckpointLayout layout{base - std::min(base, window), std::min(base, window), window, 1, 1, 1};
        std::vector<std::byte> checkpoint(size_t(layout.bytes()));
        check(layout.visit(0, checkpoint.size(), [&](uint32_t, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            std::memcpy(checkpoint.data() + request, std::as_bytes(std::span(ring[value])).data() + physical, size_t(bytes));
            return true;
        }), "intermediate prefill checkpoint capture failed");
        std::vector<uint16_t> expected;
        for (uint32_t value = 0; value < 2; ++value) for (uint32_t position = layout.first; position < base; ++position)
            expected.push_back(sample(0, value, 0, 0, position));
        const auto expected_bytes = std::as_bytes(std::span(expected));
        check(std::equal(checkpoint.begin(), checkpoint.end(), expected_bytes.begin(), expected_bytes.end()), "intermediate checkpoint differs from independently materialised prefix");
        std::array<std::vector<uint16_t>, 2> restored;
        for (auto& plane : restored) plane.assign(window, 0xbeef);
        check(layout.visit(0, checkpoint.size(), [&](uint32_t, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            std::memcpy(std::as_writable_bytes(std::span(restored[value])).data() + physical, checkpoint.data() + request, size_t(bytes));
            return true;
        }), "intermediate prefill checkpoint restore failed");
        check_live(restored, base);
        write_rows(restored, base, base + 8);
        check_live(restored, base + 8);
    }
    check_live(ring, total_rows);
    std::vector<bool> needed(total_rows, false);
    if (shared_prefix_cache) std::fill_n(needed.begin(), std::min(total_rows, 2048u), true);
    for (uint32_t begin = 0; begin < total_rows; begin += packet_rows) {
        const uint32_t end = std::min(total_rows, begin + packet_rows);
        std::fill(needed.begin() + end - std::min(end - begin, window), needed.begin() + end, true);
    }
    check(captures == (shared_prefix_cache ? 2048 / chunk_rows : 0), "intermediate anchor coverage changed");
    check(skipped == uint32_t(std::count(needed.begin(), needed.end(), false)), "prefill retained unnecessary rows or skipped required context");
    if (total_rows == 32768 && packet_rows == 8192 && shared_prefix_cache)
        check(total_rows - skipped == 10240u, "32K prefill context projection count differs");
}

void resident_prefill_checkpoint() {
    constexpr uint32_t window = 2048;
    constexpr uint32_t freeze = 16384, predecessor = freeze - window;
    // The question extends 156 tokens past the shared document. With only
    // the final prompt in view, both earlier windows would lose live rows.
    for (const uint32_t chunk : {512u, 2048u, 4096u}) {
        for (const uint32_t tail : {1u, 156u, 512u, 2047u}) {
            const uint32_t end = freeze + tail;
            std::array<uint32_t, window> ring{};
            for (uint32_t base = 0; base < end;) {
                const auto frontier = std::min(base + chunk, base < predecessor ? predecessor : (base < freeze ? freeze : end));
                const auto left = dflash2_rows_until_capture(end - frontier, frontier, predecessor, 0, freeze);
                const auto plan = dflash2_context_commit_plan(frontier - base, left, window);
                for (uint32_t row = base + plan.keep_from; row < frontier; ++row) ring[row % window] = row;
                if (frontier == predecessor || frontier == freeze || frontier == end) {
                    for (uint32_t row = frontier - window; row < frontier; ++row)
                        check(ring[row % window] == row, "incomplete resident DFlash2 checkpoint");
                }
                base = frontier;
            }
        }
    }
    check(dflash2_rows_until_capture(123, 8000, 0, 0, 0) == 123, "unshared packet changed");
    check(dflash2_rows_until_capture(2000, 8000, 0, 8401, 9900) == 401, "exact fork lost");
    check(dflash2_rows_until_capture(2000, 8401, 0, 8401, 9900) == 0, "exact fork incomplete");
    check(dflash2_rows_until_capture(2000, 8700, 0, 8401, 9900) == 1200, "stale fork retained");
    check(dflash2_rows_until_capture(50, 8700, 0, 8401, 9900) == 50, "packet end lost");
    // Retaining only the packet's last window used to discard 482 live rows.
    constexpr uint32_t boundary = 59392, end = boundary + 482;
    for (const uint32_t chunk : {512u, 2048u, 4096u}) {
        std::array<uint32_t, window> ring{};
        for (uint32_t base = boundary - window; base < end;) {
            const auto frontier = std::min(base + chunk, base < boundary ? boundary : end);
            const auto left = dflash2_rows_until_capture(end - frontier, frontier, 0, 0, 0, boundary);
            const auto plan = dflash2_context_commit_plan(frontier - base, left, window);
            for (uint32_t row = base + plan.keep_from; row < frontier; ++row) ring[row % window] = row;
            if (frontier == boundary || frontier == end) {
                for (uint32_t row = frontier - window; row < frontier; ++row)
                    check(ring[row % window] == row, "first prompt lost a live DFlash2 row");
            }
            base = frontier;
        }
    }
}

void interior_prefill_point() {
    constexpr uint32_t window = 2048;
    bool crossed_packet = false, repaired_full_skip = false;
    for (uint32_t header : {5u, 7u}) {
        for (uint32_t cut : {1u, 15u, 16u, 17u, 2041u, 2047u, 2048u, 2049u, 4095u, 8190u, 10383u, 20802u}) {
            const uint32_t end = cut + header, first = cut - std::min(cut, window);
            for (uint32_t base : {0u, first, (cut / 2048u) * 2048u, cut}) {
                for (uint32_t capacity : {16u, 512u, 2048u, 4096u}) {
                    std::array<uint32_t, window> tags{};
                    tags.fill(UINT32_MAX);
                    for (uint32_t i = first; i < base; ++i) tags[i % window] = i;
                    uint32_t extra = 0;
                    for (uint32_t at = base; at < end;) {
                        const uint32_t packet_end = std::min(end, (at / 8192u + 1) * 8192u);
                        const uint32_t rows = std::min(capacity, packet_end - at);
                        const auto plan = dflash2_context_commit_plan(rows, packet_end - at - rows, window);
                        const auto store = [&](uint32_t start, uint32_t count) {
                            const auto span = dflash2_prefill_span(cut, window, start, count);
                            check(span.offset <= count && span.count <= count - span.offset,
                                  "DFlash2 point escaped natural projection");
                            for (uint32_t i = 0; i < span.count; ++i) {
                                const uint32_t p = start + span.offset + i;
                                check(first <= p && p < cut && tags[p % window] == UINT32_MAX,
                                      "DFlash2 point included a duplicate or non-inherited row");
                                tags[p % window] = p;
                            }
                            return span.count;
                        };
                        const auto gap = store(at, plan.keep_from);
                        extra += gap;
                        repaired_full_skip |= gap && plan.keep_from == rows;
                        for (uint32_t offset = plan.keep_from; offset < rows;) {
                            const auto count = std::min(512u, rows - offset);
                            store(at + offset, count);
                            offset += count;
                        }
                        crossed_packet |= cut < packet_end && packet_end < end;
                        at += rows;
                    }
                    check(extra <= header, "DFlash2 point recomputed projected rows");
                    for (uint32_t p = first; p < cut; ++p)
                        check(tags[p % window] == p, "DFlash2 point lost an inherited row");
                }
            }
        }
    }
    check(crossed_packet && repaired_full_skip, "DFlash2 point did not exercise wrap and skipped packets");
}

void checkpoint_identity() {
    check(dflash2_checkpoint_identity_required(true), "SSD checkpoint skipped its full weight identity");
    check(dflash2_checkpoint_identity_required(false) == !bounded_work, "uncached identity policy differs");
    unsigned calls = 0;
    const auto hash = [&](std::string_view data) { ++calls; return derived_pack::hash(data); };
    const std::string config = derived_pack::hash("generated config"), weights = "generated immutable weights";
    check(dflash2_checkpoint_identity(false, config, weights, hash).empty() && calls == 0, "disabled identity read or hashed payload");
    const auto expected = derived_pack::hash("dflash2-context-v2:" + config + ":" + derived_pack::hash(weights));
    const auto identity = dflash2_checkpoint_identity(true, config, weights, hash);
    check(calls == 2 && identity == expected, "persistent checkpoint identity changed format or omitted weight bytes");
    check(dflash2_checkpoint_identity(true, config, weights + "!", hash) != identity, "changed weights reused checkpoint identity");
    check(dflash2_checkpoint_identity(true, derived_pack::hash("changed config"), weights, hash) != identity, "changed configuration reused checkpoint identity");
    check(dflash2_metal_value_layout(2u, false) == DFlash2ValueLayout::contiguous, "two-head Metal V layout must be contiguous");
    check(dflash2_metal_value_layout(2u, true) == DFlash2ValueLayout::contiguous, "two-head ANE full V layout must be contiguous");
    check(dflash2_metal_value_layout(8u, false) == DFlash2ValueLayout::transposed, "eight-head Metal V layout must be transposed");
    check(dflash2_metal_value_layout(8u, true) == DFlash2ValueLayout::contiguous, "eight-head ANE full V layout must be contiguous");
}

void roundtrip(uint32_t prefix, DFlash2ValueLayout value_layout) {
    constexpr uint32_t window = 2048, heads = 2, width = 3, layers = 2;
    const uint32_t rows = std::min(prefix, window), first = prefix - rows;
    const DFlash2CheckpointLayout layout{first, rows, window, layers, heads, width, 65536, value_layout};
    const bool transposed_v = value_layout == DFlash2ValueLayout::transposed;
    std::array<std::vector<uint16_t>, 2 * layers> original, restored;
    for (auto& plane : original) plane.assign(window * heads * width, 0xdead);
    for (auto& plane : restored) plane.assign(window * heads * width, 0xbeef);
    std::vector<uint16_t> expected;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t head = 0; head < heads; ++head) for (uint32_t position = first; position < prefix; ++position) for (uint32_t channel = 0; channel < width; ++channel) {
            const auto value = sample(layer, 0, head, channel, position);
            original[2 * layer][(head * window + position % window) * width + channel] = value;
            expected.push_back(value);
        }
        if (transposed_v) {
            for (uint32_t head = 0; head < heads; ++head) for (uint32_t channel = 0; channel < width; ++channel) for (uint32_t position = first; position < prefix; ++position) {
                const auto value = sample(layer, 1, head, channel, position);
                original[2 * layer + 1][(head * width + channel) * window + position % window] = value;
                expected.push_back(value);
            }
        } else {
            for (uint32_t head = 0; head < heads; ++head) for (uint32_t position = first; position < prefix; ++position) for (uint32_t channel = 0; channel < width; ++channel) {
                const auto value = sample(layer, 1, head, channel, position);
                original[2 * layer + 1][(head * window + position % window) * width + channel] = value;
                expected.push_back(value);
            }
        }
    }
    std::vector<std::byte> payload(size_t(layout.bytes()));
    for (uint64_t offset = 0; offset < payload.size();) {
        const uint64_t count = std::min<uint64_t>(7919, payload.size() - offset);
        check(layout.visit(offset, count, [&](uint32_t layer, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            const auto plane = std::as_bytes(std::span(original[2 * layer + value]));
            check(physical + bytes <= plane.size(), "capture escaped ring");
            std::memcpy(payload.data() + offset + request, plane.data() + physical, size_t(bytes));
            return true;
        }), "capture refused valid ring");
        offset += count;
    }
    const auto reference = std::as_bytes(std::span(expected));
    check(reference.size() == payload.size() && std::equal(reference.begin(), reference.end(), payload.begin()), "checkpoint differs from independent chronological oracle");
    for (uint64_t offset = 0; offset < payload.size();) {
        const uint64_t count = std::min<uint64_t>(4051, payload.size() - offset);
        check(layout.visit(offset, count, [&](uint32_t layer, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            auto plane = std::as_writable_bytes(std::span(restored[2 * layer + value]));
            check(physical + bytes <= plane.size(), "restore escaped ring");
            std::memcpy(plane.data() + physical, payload.data() + offset + request, size_t(bytes));
            return true;
        }), "restore refused valid ring");
        offset += count;
    }
    for (uint32_t layer = 0; layer < layers; ++layer) for (uint32_t head = 0; head < heads; ++head) for (uint32_t slot = 0; slot < window; ++slot) for (uint32_t channel = 0; channel < width; ++channel) {
        const auto k = (head * window + slot) * width + channel;
        const auto v = transposed_v ? ((head * width + channel) * window + slot) : k;
        const bool live = rows == window || slot < rows;
        check(restored[2 * layer][k] == (live ? original[2 * layer][k] : 0xbeef), "key restoration changed live values or unused slots");
        check(restored[2 * layer + 1][v] == (live ? original[2 * layer + 1][v] : 0xbeef), "value restoration changed live values or unused slots");
    }
    unsigned copies = 0;
    const auto refuse = [&](auto...) { ++copies; return false; };
    check(!layout.visit(layout.bytes() + 1, 0, refuse) && !copies, "out-of-bounds empty span accepted");
    check(!layout.visit(layout.bytes(), 1, refuse) && !copies, "overflowing span reached storage");
    if (rows) check(!layout.visit(0, 1, refuse) && copies == 1, "storage failure was ignored");
}

void check_metal_value_layout_completeness(uint32_t heads, bool ane_full, uint32_t prefix) {
    constexpr uint32_t window = 2048, width = 128, layers = 2;
    const uint32_t rows = std::min(prefix, window), first = prefix - rows;
    const auto v_layout = dflash2_metal_value_layout(heads, ane_full);
    const DFlash2CheckpointLayout layout{first, rows, window, layers, heads, width, 65536, v_layout};
    const auto v_idx = [&](uint32_t head, uint32_t slot, uint32_t tid) -> size_t {
        return (ane_full || heads == 2u)
            ? (size_t(head * window + slot) * width + tid)
            : (size_t(head * width + tid) * window + slot);
    };
    const size_t ring_elems = size_t(heads) * window * width;
    std::array<std::vector<uint16_t>, 2 * layers> original, restored;
    for (auto& plane : original) plane.assign(ring_elems, 0xdead);
    for (auto& plane : restored) plane.assign(ring_elems, 0x0000);

    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t pos = 0; pos < prefix; ++pos) {
            const uint32_t slot = pos % window;
            for (uint32_t h = 0; h < heads; ++h) {
                for (uint32_t tid = 0; tid < width; ++tid) {
                    uint16_t ks = sample(layer, 0, h, tid, pos);
                    uint16_t vs = sample(layer, 1, h, tid, pos);
                    if (ks == 0u) ks = 1u;
                    if (vs == 0u) vs = 1u;
                    original[2 * layer][size_t(h * window + slot) * width + tid] = ks;
                    original[2 * layer + 1][v_idx(h, slot, tid)] = vs;
                }
            }
        }
    }

    std::vector<std::byte> payload(size_t(layout.bytes()));
    check(layout.visit(0, payload.size(), [&](uint32_t layer, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
        std::memcpy(payload.data() + request, std::as_bytes(std::span(original[2 * layer + value])).data() + physical, size_t(bytes));
        return true;
    }), "Metal V-layout capture failed");
    check(layout.visit(0, payload.size(), [&](uint32_t layer, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
        std::memcpy(std::as_writable_bytes(std::span(restored[2 * layer + value])).data() + physical, payload.data() + request, size_t(bytes));
        return true;
    }), "Metal V-layout restore failed");

    uint64_t omitted = 0, stale = 0;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t pos = first; pos < prefix; ++pos) {
            const uint32_t slot = pos % window;
            for (uint32_t h = 0; h < heads; ++h) {
                for (uint32_t tid = 0; tid < width; ++tid) {
                    const size_t ki = size_t(h * window + slot) * width + tid;
                    const size_t vi = v_idx(h, slot, tid);
                    if (restored[2 * layer][ki] != original[2 * layer][ki]) ++omitted;
                    if (restored[2 * layer + 1][vi] != original[2 * layer + 1][vi]) ++omitted;
                }
            }
        }
        if (rows < window) {
            for (uint32_t slot = rows; slot < window; ++slot) {
                for (uint32_t h = 0; h < heads; ++h) {
                    for (uint32_t tid = 0; tid < width; ++tid) {
                        if (restored[2 * layer][size_t(h * window + slot) * width + tid] != 0u) ++stale;
                        if (restored[2 * layer + 1][v_idx(h, slot, tid)] != 0u) ++stale;
                    }
                }
            }
        }
    }
    check(omitted == 0 && stale == 0, "Metal KV partial/wrapped restore omitted live elements or touched unused slots");

    // Regression witness for #136: confirm a mismatched transposed visitor on 2-head contiguous V at 512 rows omits 98,304 / 131,072 elements per layer.
    if (heads == 2u && !ane_full && prefix == 512u) {
        const DFlash2CheckpointLayout wrong{first, rows, window, 1, heads, width, 65536, DFlash2ValueLayout::transposed};
        std::vector<std::byte> bad_payload(size_t(wrong.bytes()));
        std::array<std::vector<uint16_t>, 2> bad_restored;
        bad_restored[0].assign(ring_elems, 0u);
        bad_restored[1].assign(ring_elems, 0u);
        check(wrong.visit(0, bad_payload.size(), [&](uint32_t, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            std::memcpy(bad_payload.data() + request, std::as_bytes(std::span(original[value])).data() + physical, size_t(bytes));
            return true;
        }), "witness capture failed");
        check(wrong.visit(0, bad_payload.size(), [&](uint32_t, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            std::memcpy(std::as_writable_bytes(std::span(bad_restored[value])).data() + physical, bad_payload.data() + request, size_t(bytes));
            return true;
        }), "witness restore failed");
        uint64_t wrong_omitted = 0;
        for (uint32_t pos = 0; pos < 512u; ++pos) {
            for (uint32_t h = 0; h < 2u; ++h) {
                for (uint32_t tid = 0; tid < 128u; ++tid) {
                    const size_t vi = v_idx(h, pos, tid);
                    if (bad_restored[1][vi] != original[1][vi]) ++wrong_omitted;
                }
            }
        }
        check(wrong_omitted == 98304ull, "2-head 512-row transposed-V mismatch witness did not omit expected 98,304 live elements");
    }
}
}

int main() {
    try {
        checkpoint_identity();
        for (const auto& [total, chunk] : {std::pair{6144u, 2048u}, std::pair{4096u, 512u}, std::pair{2500u, 512u}, std::pair{2049u, 512u}, std::pair{2048u, 512u}}) {
            intermediate_prefill_checkpoint(total, chunk, false);
            intermediate_prefill_checkpoint(total, chunk, true);
        }
        resident_prefill_checkpoint();
        interior_prefill_point();
        intermediate_prefill_checkpoint(32768, 2048, false, 8192);
        intermediate_prefill_checkpoint(32768, 2048, true, 8192);
        // F18 retain_window preserves ring history (returns 0 remaining_after) up to 131072, while retaining=false passes through remaining_after past max_prefix_tokens.
        check(dflash2_prefill_remaining_after(120000, true, 4096, 131072, true) == 0,
            "retain_window=true failed to keep DFlash2 prefill ring rows up to 131072");
        check(dflash2_prefill_remaining_after(120000, true, 131072, 131072, true) == 0,
            "retain_window=true failed at 131072 max_prefix_tokens");
        check(dflash2_prefill_remaining_after(120000, false, 4096, 2048, true) == 0,
            "retain_window=true with shared_prefix_cache=false (SSD milestone) failed to retain window");
        check(dflash2_prefill_remaining_after(120000, false, 4096, 2048, false) == 120000,
            "retain_window=false with shared_prefix_cache=false did not preserve remaining_after");
        check(dflash2_prefill_remaining_after(120000, true, 4096, 2048, false) == 120000,
            "4/5-arg non-retained clamp changed above max_prefix_tokens");
        // 128K prefill sweep: <=2048 chunks and 14 sqrt milestones return 0; all 49 interior non-milestone chunks skip via remaining > 0.
        uint32_t zero_retained = 0, skipped_interior = 0;
        for (uint32_t base = 0; base < 131072; base += 2048) {
            const uint32_t frontier = base + 2048;
            const uint64_t remaining = 131072u - frontier;
            const bool retain_window = sqrt_milestone_window_target(base, frontier, 131072u, 2048u) != 0;
            const uint64_t eff = dflash2_prefill_remaining_after(remaining, true, frontier, 2048u, retain_window);
            if (base < 2048 || retain_window) {
                check(eff == 0, "128K sweep failed to retain <=2048 or sqrt milestone window");
                ++zero_retained;
            } else if (remaining > 0) {
                check(eff == remaining, "128K sweep failed to skip non-milestone interior chunk");
                ++skipped_interior;
            }
        }
        check(zero_retained == 15 && skipped_interior == 49, "128K prefill sweep retained/skipped counts mismatch");
        // Non-milestone-aligned prompt tail (11000 rows, chunks of 2048): final 2048 trailing rows [8952, 11000) must stay live.
        {
            constexpr uint32_t total_rows = 11000, chunk = 2048, window = 2048;
            std::vector<bool> written(total_rows, false);
            for (uint32_t base = 0; base < total_rows;) {
                const uint32_t rows = std::min(chunk, total_rows - base);
                const uint32_t frontier = base + rows;
                const uint64_t remaining = total_rows - frontier;
                const bool retain_window = sqrt_milestone_window_target(base, frontier, 131072u, window) != 0;
                const uint64_t eff = dflash2_prefill_remaining_after(remaining, true, frontier, window, retain_window);
                const auto plan = dflash2_context_commit_plan(rows, eff, window);
                for (uint32_t r = plan.keep_from; r < rows; ++r) written[base + r] = true;
                base = frontier;
            }
            for (uint32_t pos = total_rows - window; pos < total_rows; ++pos) {
                check(written[pos], "unaligned 11000-row prompt missed trailing 2048-row window");
            }
        }
        check(!dflash2_context_commit_plan(8, 0, 2048).discard_pending, "short commit discarded preceding pending context");
        check(dflash2_context_commit_plan(2048, 0, 2048).discard_pending, "complete replacement retained obsolete pending context");
        for (uint32_t prefix : {0u, 1u, 512u, 2047u, 2048u, 2049u, 4095u, 4096u, 65536u}) {
            roundtrip(prefix, DFlash2ValueLayout::transposed);
            roundtrip(prefix, DFlash2ValueLayout::contiguous);
        }
        for (uint32_t heads : {2u, 8u}) {
            for (bool ane_full : {false, true}) {
                for (uint32_t prefix : {1u, 48u, 512u, 2047u, 2048u, 2049u, 4100u}) {
                    check_metal_value_layout_completeness(heads, ane_full, prefix);
                }
            }
        }
        for (const auto layout : {
                 DFlash2CheckpointLayout{1, 1},
                 DFlash2CheckpointLayout{65536, 1},
                 DFlash2CheckpointLayout{0, 2049},
                 DFlash2CheckpointLayout{0, 0, 0},
                 DFlash2CheckpointLayout{0, 16, 2048, 5, 2, 128, 65536, static_cast<DFlash2ValueLayout>(2u)}}) {
            check(!layout.valid(), "invalid checkpoint geometry accepted");
            check(!layout.visit(0, 0, [](auto...) { throw std::runtime_error("invalid layout touched storage"); return true; }), "invalid layout visited");
        }
        std::cout << "DFlash2 checkpoint layout checks=" << checks << "; generated ring geometry, no model qualification\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
