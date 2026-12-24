#pragma once

#include "tokspur/context_length.hpp"
#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

namespace tokspur {

// A prefill packet may publish an intermediate shared-prefix checkpoint before its final sliding window is complete.
[[nodiscard]] inline uint64_t dflash2_prefill_remaining_after(uint64_t remaining_after, bool shared_prefix_cache,
    uint64_t end_position, uint64_t max_prefix_tokens, bool retain_window = false) noexcept {
    return (retain_window || (shared_prefix_cache && end_position <= max_prefix_tokens)) ? 0 : remaining_after;
}

// A shared prefix needs its own complete drafter window. Chunks already
// end at each planned boundary. Count only the intervening rows when
// discarding positions that will be overwritten before the next capture.
[[nodiscard]] inline uint64_t dflash2_rows_until_capture(uint64_t remaining, uint32_t frontier,
    uint32_t predecessor, uint32_t fork, uint32_t freeze, uint32_t first_prompt = 0) noexcept {
    for (const auto end : {predecessor, fork, freeze, first_prompt}) {
        if (end && end >= frontier) remaining = std::min<uint64_t>(remaining, end - frontier);
    }
    return remaining;
}

[[nodiscard]] inline bool dflash2_checkpoint_identity_required(bool checkpoint_ssd) noexcept {
#if defined(TOKSPUR_PRIVATE_DFLASH2_CACHE_WORK) && TOKSPUR_PRIVATE_DFLASH2_CACHE_WORK
    return checkpoint_ssd;
#else
    (void)checkpoint_ssd;
    return true;
#endif
}

enum class DFlash2ValueLayout : uint8_t {
    transposed = 0,
    contiguous = 1,
};

[[nodiscard]] constexpr DFlash2ValueLayout dflash2_metal_value_layout(uint32_t kv_heads, bool ane_full = false) noexcept {
    return (ane_full || kv_heads == 2u) ? DFlash2ValueLayout::contiguous : DFlash2ValueLayout::transposed;
}

// K/V ring representation identity: binds configuration, ANE mode, dense precision, tap dtype, V-cache ring layout,
// and safetensors weights. Proposal schedule and static/gathered draft vocabulary policies do not alter the committed
// K/V representation and are bound separately by the worker's execution digest.
template<class Hash>
[[nodiscard]] std::string dflash2_checkpoint_identity(bool enabled, std::string_view config_sha256,
    std::string_view weights, Hash&& hash) {
    if (!enabled) return {};
    return hash("dflash2-context-v2:" + std::string(config_sha256) + ":" + hash(weights));
}

struct DFlash2ContextCommitPlan {
    uint32_t keep_from = 0;
    bool discard_pending = false;
};

[[nodiscard]] inline DFlash2ContextCommitPlan dflash2_context_commit_plan(uint32_t rows, uint64_t remaining_after, uint32_t window) noexcept {
    const uint64_t total_future = uint64_t(rows) + remaining_after;
    return {total_future > window ? uint32_t(std::min<uint64_t>(rows, total_future - window)) : 0u, total_future >= window};
}

// Store valid ring rows in chronological order. Each layer contributes keys followed by values; unused and overwritten physical rows are never checkpoint state.
struct DFlash2CheckpointLayout {
    uint32_t first = 0, rows = 0, window = 2048, layers = 5, heads = 8, width = 128, max_context = 65536;
    DFlash2ValueLayout value_layout = DFlash2ValueLayout::transposed;

    [[nodiscard]] bool valid() const noexcept {
        return is_supported_context_length(max_context) &&
            uint8_t(value_layout) <= 1u &&
            window && layers && heads && width && first <= max_context && rows <= max_context - first &&
            rows == std::min(first + rows, window) && layers <= 64 && heads <= 128 && width <= 1024;
    }
    [[nodiscard]] uint64_t bytes() const noexcept { return uint64_t(rows) * heads * width * 2 * 2 * layers; }

    template<class Copy>
    bool visit(uint64_t offset, uint64_t length, Copy&& copy) const {
        if (!valid() || offset > bytes() || length > bytes() - offset) return false;
        if (!length) return true;
        const uint64_t plane = uint64_t(rows) * heads * width * 2;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            for (uint32_t value = 0; value < 2; ++value) {
                const uint64_t base = (uint64_t(layer) * 2 + value) * plane;
                // Metal stores K as [head, slot, channel]. Eight-head Metal paths store V transposed as
                // [head, channel, slot], whereas two-head Metal paths and full-ANE rings store V contiguously
                // as [head, slot, channel]. Preserve each ring layout while removing unused slots and unwrapping time.
                const bool transposed_v = (value != 0u) && (value_layout == DFlash2ValueLayout::transposed);
                const uint32_t streams = transposed_v ? heads * width : heads;
                const uint64_t row_bytes = transposed_v ? 2 : uint64_t(width) * 2;
                const uint64_t first_bytes = uint64_t(std::min(rows, window - first % window)) * row_bytes;
                for (uint32_t stream = 0; stream < streams; ++stream) for (uint32_t part = 0; part < 2; ++part) {
                    const uint64_t begin = base + uint64_t(stream) * rows * row_bytes + (part ? first_bytes : 0);
                    const uint64_t end = begin + (part ? uint64_t(rows) * row_bytes - first_bytes : first_bytes);
                    const uint64_t lo = std::max(begin, offset), hi = std::min(end, offset + length);
                    const uint64_t physical = uint64_t(stream) * window * row_bytes + (part ? 0 : uint64_t(first % window) * row_bytes);
                    if (lo < hi && !copy(layer, value != 0, physical + lo - begin, lo - offset, hi - lo)) return false;
                }
            }
        }
        return true;
    }
};

} // namespace tokspur
