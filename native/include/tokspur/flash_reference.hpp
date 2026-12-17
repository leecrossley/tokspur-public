#pragma once

#include "tokspur/context_length.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace tokspur {

// Bit zero marks the last prompt position. Zero end means no adjustment.
struct FlashReferenceRows {
    static constexpr uint32_t capacity = 128;
    std::array<uint32_t, capacity / 32> bits{};
    uint32_t end = 0;
};

// A short query can refer to several distant occurrences of the same word.
// Only treat them as related evidence if different words in the preceding
// phrase also appear on at least two of the matching spans.
class FlashReference {
    enum class Piece : uint8_t { separator, newline, inside, start, word };
    std::vector<Piece> pieces_;

    // Measure gaps between mentions supported by the query. A repeated
    // term can link two passages without introducing a new query term.
    struct EvidenceSpan {
        static constexpr uint32_t reach = flash_next_native_context;
        uint32_t first = 0, last = 0, uncovered = 0;

        bool extend(uint32_t pos, bool initial) {
            if (initial) first = pos;
            else {
                const auto gap = pos - last;
                if (gap > 2 * reach) return false;
                if (gap > reach) uncovered += gap - reach;
            }
            last = pos;
            return true;
        }

        [[nodiscard]] bool supports_gain(uint32_t last_new_term) const {
            // Keep compact evidence and locally corroborated terms intact.
            // For longer chains, require a substantial gap beyond the native
            // windows before strengthening attention. This margin is empirical.
            constexpr auto margin = 3 * reach / 8;
            return last - first <= 2 * reach || last_new_term - first <= reach ||
                   uncovered >= margin;
        }
    };

    [[nodiscard]] Piece piece(uint32_t id) const noexcept {
        return id < pieces_.size() ? pieces_[id] : Piece::separator;
    }

    [[nodiscard]] bool supported(std::span<const uint32_t> tokens, uint32_t start, uint32_t end) const {
        constexpr uint32_t window = 16;
        // Leave recent references alone, including excerpts repeated in a query.
        constexpr uint32_t local = flash_next_native_context / 2;
        std::array<uint32_t, window> hints{};
        uint32_t count = 0;
        for (auto i = start; i > start - window;) {
            const auto id = tokens[--i];
            if (piece(id) == Piece::newline) break;
            if (piece(id) == Piece::word && piece(tokens[i + 1]) != Piece::inside &&
                std::find(hints.begin(), hints.begin() + count, id) == hints.begin() + count)
                hints[count++] = id;
        }
        if (count < 2) return false;
        const auto size = end - start;
        const auto history = tokens.first(start);
        const auto stop = history.end() - size + 1;
        EvidenceSpan evidence;
        uint32_t occurrences = 0, lines = 0, previous = 0, seen = 0;
        uint32_t first_hint = 0, last_hint = 0;
        bool distant = false;
        for (auto it = history.begin(); (it = std::find(it, stop, tokens[start])) != stop; ++it) {
            const auto pos = uint32_t(it - history.begin());
            if (piece(tokens[pos + size]) == Piece::inside ||
                !std::equal(tokens.begin() + start + 1, tokens.begin() + end, it + 1)) continue;
            if (++occurrences > 4 || start - pos < local) return false;
            distant |= start - pos > flash_next_native_context;
            uint32_t hits = 0;
            for (uint32_t j = pos + size; j < pos + size + window; ++j) {
                const auto id = tokens[j];
                if (piece(id) == Piece::newline) break;
                if (piece(id) != Piece::word || piece(tokens[j + 1]) == Piece::inside) continue;
                const auto match = std::find(hints.begin(), hints.begin() + count, id);
                if (match != hints.begin() + count) hits |= 1u << (match - hints.begin());
            }
            if (hits && !evidence.extend(pos, !lines)) return false;
            // Repeating an earlier term neither advances nor reverses the match.
            hits &= ~seen;
            if (hits && (!lines || pos - previous >= size + window)) {
                seen |= hits;
                // Hints are numbered backwards from the identifier. Only
                // strengthen references where new evidence follows query order.
                const auto hint = uint32_t(std::countr_zero(hits));
                if (!lines) first_hint = hint;
                else if (hint > last_hint) return false;
                last_hint = hint;
                ++lines;
                previous = pos;
            }
        }
        return distant && lines >= 2 && first_hint > last_hint && evidence.supports_gain(previous);
    }

public:
    // Private compact-KV experiment. Ordinary serving
    // leaves this table empty. It stores only token classes.
    static constexpr uint32_t duration = 32;
    FlashReference() = default;
    explicit FlashReference(std::span<const std::string_view> vocab) {
        pieces_.reserve(vocab.size());
        for (auto text : vocab) {
            if (text.find("\xc4\x8a") != text.npos) { // GPT byte-level newline
                pieces_.push_back(Piece::newline);
                continue;
            }
            const bool starts = text.starts_with("\xc4\xa0");
            if (starts) text.remove_prefix(2);
            const bool word = !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) {
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
            });
            pieces_.push_back(!word ? Piece::separator : !starts ? Piece::inside :
                text.size() >= 4 ? Piece::word : Piece::start);
        }
    }

    // Position j uses only tokens [0, j], including the word boundary.
    // A bounded suffix keeps the lookup out of bulk prefill and decode.
    [[nodiscard]] FlashReferenceRows rows(std::span<const uint32_t> tokens) const {
        FlashReferenceRows out;
        if (pieces_.empty() || tokens.size() <= flash_next_native_context ||
            tokens.size() > maximum_qwen4_context) return out;
        const auto n = uint32_t(tokens.size());
        const auto first = std::max(n - FlashReferenceRows::capacity - duration, flash_next_native_context);
        for (uint32_t end = first; end < n; ++end) {
            if (piece(tokens[end]) == Piece::inside) continue;
            uint32_t start = end;
            while (end - start < 16 && piece(tokens[start - 1]) == Piece::inside) --start;
            if (end - start < 2 || end - start >= 16 || piece(tokens[start - 1]) < Piece::start) continue;
            if (!supported(tokens, start - 1, end)) continue;
            for (uint32_t j = std::max(end, n - FlashReferenceRows::capacity);
                 j < std::min(end + duration, n); ++j) {
                const auto back = n - j - 1;
                out.end = n;
                out.bits[back / 32] |= 1u << (back % 32);
            }
        }
        return out;
    }
};

} // namespace tokspur
