#pragma once

#include "tokspur/shared_prefix_restore.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tokspur {

// The split changes the reductions performed by the recurrent kernels. Both
// the ordinary loop and the live scheduler must choose rows from the unsplit
// logical input packet, even when only one physical chunk is being submitted.
struct PrefillPartition {
    size_t cap;
    size_t page;
    bool fused_4k;
    bool asynchronous;
    bool align_ple;

    template<class Milestone>
    [[nodiscard]] size_t rows(size_t position, size_t remaining, size_t first_checkpoint,
                              size_t shared_lcp, size_t short_split, bool split_tail,
                              Milestone milestone) const {
        size_t n = std::min(cap, remaining);
        if (fused_4k && n < 2048) n = std::min<size_t>(n, 512);
        if (split_tail && remaining > 16) {
            n = std::min(n, remaining - 16);
        } else if (asynchronous && align_ple && cap >= 2048 && position % 512 == 0 && position % cap != 0) {
            n = std::min(n, cap - position % cap);
        }
        if (position < short_split) n = std::min(n, short_split - position);
        // A reusable prefix must finish before any private suffix enters
        // this batch. Expert counts can change the reduction used for an
        // earlier row, even when the appended suffix has the same length.
        if (position < first_checkpoint && shared_lcp < first_checkpoint)
            n = std::min(n, first_checkpoint - position);
        n = milestone(n);
        const auto clamped = clamp_chunk_to_shared_prefix_boundary(n, position, shared_lcp, page);
        if (clamped < n && remaining - clamped != 1) return clamped;
        if (asynchronous && !split_tail && n > 2 && remaining - n == 1) --n;
        return n;
    }
};

// The first 8192-row logical packet has at most sixteen 512-row pages.
// Finer or irregular grids exceeding that bound simply miss the cache.
using LivePageWidths = std::array<uint32_t, 16>;

struct LivePrefillChunk {
    size_t rows;
    size_t remaining_after; // Within the original input packet, for draft priming.
};

// Owned by a single GPU slot. A new query replaces an abandoned plan, never
// the committed prefix. Ordinary prompts begin with a reset. A child can
// only append to the exact prefix installed by its parent's checkpoint.
class LivePrefillPlan {
    size_t length_ = 0;
    size_t inherited_ = 0;
    size_t position_ = 0;
    size_t next_ = 0;
    bool bound_ = false, retain_ = false, restored_ = false;
    std::vector<LivePrefillChunk> chunks_;
    std::vector<uint32_t> prompt_;

    void prepare_from(const PrefillPartition& grid, size_t length, size_t packet, size_t checkpoint,
                      size_t shared_lcp, size_t inherited) {
        if (inherited >= length || length > 32766 || !packet || !grid.cap || checkpoint >= length || shared_lcp > length)
            throw std::invalid_argument("invalid live prefill dimensions");
        bound_ = retain_ = restored_ = false;
        prompt_.clear();
        chunks_.clear();
        length_ = length;
        position_ = inherited_ = inherited;
        next_ = 0;
        for (size_t pos = inherited; pos < length;) {
            // A child's first logical packet starts at the cut. Kernel
            // alignment and checkpoint positions remain absolute.
            const size_t remaining = std::min(length - pos, packet - (pos - inherited) % packet);
            // A serial invocation can only see up to the end of its current
            // logical MTP input packet. Don't expose a later match early.
            const size_t lcp = std::min(shared_lcp, pos + remaining);
            const size_t n = grid.rows(pos, remaining, checkpoint, lcp, 0, false, [](size_t x) { return x; });
            if (!n || n > remaining) throw std::logic_error("invalid live prefill partition");
            chunks_.push_back({n, remaining - n});
            pos += n;
        }
    }

public:
    [[nodiscard]] bool pending() const { return next_ < chunks_.size(); }
    [[nodiscard]] bool restored() const { return restored_; }
    [[nodiscard]] size_t length() const { return length_; }
    [[nodiscard]] size_t inherited() const { return inherited_; }
    [[nodiscard]] std::span<const LivePrefillChunk> chunks() const { return chunks_; }

    void prepare(const PrefillPartition& grid, size_t length, size_t packet, size_t checkpoint,
                 size_t shared_lcp = 0) {
        prepare_from(grid, length, packet, checkpoint, shared_lcp, 0);
    }

    // Bind the control query to all submitted IDs, including the suffix of a
    // multi-packet prompt. Planning alone cannot advance or restore a slot.
    void prepare_prompt(const PrefillPartition& grid, std::vector<uint32_t> ids, size_t packet,
                        size_t checkpoint, size_t shared_lcp, bool retain, bool restore) {
        if (restore && (retain || ids.size() > packet))
            throw std::invalid_argument("invalid live repeat request");
        prepare(grid, ids.size(), packet, checkpoint, shared_lcp);
        if (restore) chunks_.assign(1, LivePrefillChunk{ids.size(), 0});
        prompt_ = std::move(ids);
        bound_ = true;
        retain_ = retain;
        restored_ = restore;
    }

    // Do not recut any physical projection to obtain a cache hit. A saved
    // image is interchangeable only at the same sequence of reductions.
    [[nodiscard]] std::optional<LivePageWidths> page_widths(size_t cut) const {
        if (!bound_ || next_ || inherited_ || restored_ || retain_ || cut < 2048 || cut % 512 ||
            cut >= length_ || length_ - cut < 64 || chunks_.empty() ||
            cut > chunks_[0].rows + chunks_[0].remaining_after) return std::nullopt;
        LivePageWidths widths{};
        size_t rows = 0;
        for (size_t i = 0; i < widths.size() && i + 1 < chunks_.size(); ++i) {
            rows += chunks_[i].rows;
            if (rows > cut) break;
            widths[i] = uint32_t(chunks_[i].rows);
            if (rows == cut) return widths;
        }
        return std::nullopt;
    }

    // A restore transfers state once, without a physical kernel for each
    // skipped chunk. Keep all following widths and packet offsets intact.
    bool restore_page(size_t cut, const LivePageWidths& saved) {
        const auto widths = page_widths(cut);
        if (!widths || *widths != saved) return false;
        const auto count = std::find(saved.begin(), saved.end(), 0u) - saved.begin();
        chunks_.erase(chunks_.begin(), chunks_.begin() + (count - 1));
        chunks_.front().rows = cut;
        return true;
    }

    // The worker supplies the trusted IDs of the sealed point. Bind the
    // entire child history here so no input packet can redefine its ancestry.
    void prepare_child(const PrefillPartition& grid, std::span<const uint32_t> inherited,
                       std::vector<uint32_t> ids, size_t packet, size_t checkpoint) {
        if (inherited.empty() || inherited.size() >= ids.size() ||
            !std::equal(inherited.begin(), inherited.end(), ids.begin()))
            throw std::invalid_argument("invalid live child prefix");
        prepare_from(grid, ids.size(), packet, checkpoint, 0, inherited.size());
        prompt_ = std::move(ids);
        bound_ = true;
    }

    [[nodiscard]] LivePrefillChunk consume(size_t actual, bool reset, bool final,
                                         std::span<const uint32_t> input, std::span<const uint32_t> prompt,
                                         bool retain = false) {
        if (!pending() || reset != (!inherited_ && next_ == 0) || (!reset && actual != position_) ||
            final != (next_ + 1 == chunks_.size()) || input.size() != chunks_[next_].rows ||
            prompt.size() != (reset && !final ? length_ : 0) || retain != (final && retain_))
            throw std::invalid_argument("input does not match live prefill plan");
        const std::span<const uint32_t> expected = reset ? (final ? input : prompt) : std::span<const uint32_t>(prompt_);
        if (expected.size() != length_ ||
            (bound_ && reset && !std::equal(expected.begin(), expected.end(), prompt_.begin(), prompt_.end())) ||
            !std::equal(input.begin(), input.end(), expected.begin() + position_))
            throw std::invalid_argument("live prefill IDs changed");
        if (!bound_ && reset && !final) prompt_.assign(prompt.begin(), prompt.end());
        if (final) prompt_.clear();
        position_ += input.size();
        return chunks_[next_++];
    }
};

} // namespace tokspur
