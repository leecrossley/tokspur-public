#pragma once

#include "tokspur/speculative_controls.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tokspur {

inline constexpr uint8_t kUtf8StateCount = 8u;
inline constexpr uint8_t kUtf8InvalidState = 0xFu;

namespace detail {

// 8-state RFC 3629 UTF-8 byte DFA matching ResponseParser::accept_control_utf8:
//   State 0: clean scalar boundary (0x00 rejected; 0x01..0x7F -> 0; 0xC2..0xDF -> 1;
//            0xE0 -> 4; 0xE1..0xEC / 0xEE..0xEF -> 2; 0xED -> 5;
//            0xF0 -> 6; 0xF1..0xF3 -> 3; 0xF4 -> 7; else 0xF).
//   State 1: 1 continuation byte remaining (0x80..0xBF -> 0).
//   State 2: 2 continuation bytes remaining (0x80..0xBF -> 1).
//   State 3: 3 continuation bytes remaining (0x80..0xBF -> 2).
//   State 4: after 0xE0, non-overlong 3-byte second byte (0xA0..0xBF -> 1).
//   State 5: after 0xED, non-surrogate 3-byte second byte (0x80..0x9F -> 1).
//   State 6: after 0xF0, non-overlong 4-byte second byte (0x90..0xBF -> 2).
//   State 7: after 0xF4, <= U+10FFFF 4-byte second byte (0x80..0x8F -> 2).
inline constexpr std::array<std::array<uint8_t, 256>, kUtf8StateCount> kUtf8DfaTable = [] {
    std::array<std::array<uint8_t, 256>, kUtf8StateCount> tbl{};
    for (auto& row : tbl) row.fill(kUtf8InvalidState);

    for (uint32_t b = 0x01u; b <= 0x7Fu; ++b) tbl[0][b] = 0u;
    for (uint32_t b = 0xC2u; b <= 0xDFu; ++b) tbl[0][b] = 1u;
    tbl[0][0xE0u] = 4u;
    for (uint32_t b = 0xE1u; b <= 0xECu; ++b) tbl[0][b] = 2u;
    tbl[0][0xEDu] = 5u;
    for (uint32_t b = 0xEEu; b <= 0xEFu; ++b) tbl[0][b] = 2u;
    tbl[0][0xF0u] = 6u;
    for (uint32_t b = 0xF1u; b <= 0xF3u; ++b) tbl[0][b] = 3u;
    tbl[0][0xF4u] = 7u;

    for (uint32_t b = 0x80u; b <= 0xBFu; ++b) {
        tbl[1][b] = 0u;
        tbl[2][b] = 1u;
        tbl[3][b] = 2u;
    }
    for (uint32_t b = 0xA0u; b <= 0xBFu; ++b) tbl[4][b] = 1u;
    for (uint32_t b = 0x80u; b <= 0x9Fu; ++b) tbl[5][b] = 1u;
    for (uint32_t b = 0x90u; b <= 0xBFu; ++b) tbl[6][b] = 2u;
    for (uint32_t b = 0x80u; b <= 0x8Fu; ++b) tbl[7][b] = 2u;
    return tbl;
}();

inline bool is_reserved_pad_spelling(uint32_t id, std::string_view spelling) noexcept {
    if (!spelling.starts_with("[PAD") || !spelling.ends_with("]")) return false;
    if (id > dflash2_qwen_control_end) return true;
    const std::string_view digits = spelling.substr(4, spelling.size() - 5);
    if (digits.empty() || (digits.size() > 1 && digits.front() == '0')) return false;
    uint64_t parsed = 0;
    for (char ch : digits) {
        if (ch < '0' || ch > '9') return false;
        parsed = parsed * 10ull + uint64_t(ch - '0');
        if (parsed > id) return false;
    }
    return parsed == id;
}

} // namespace detail

[[nodiscard]] inline constexpr uint8_t utf8_dfa_step(uint8_t state, uint8_t byte) noexcept {
    if (state >= kUtf8StateCount) return kUtf8InvalidState;
    return detail::kUtf8DfaTable[state][byte];
}

// Streaming repair step matching ResponseParser::accept_control_utf8: when an incomplete
// sequence encounters an invalid continuation byte, flush_incomplete_utf8() resets to
// state 0 and re-evaluates the current byte without advancing past it.
[[nodiscard]] inline constexpr uint8_t utf8_dfa_step_repair(uint8_t state, uint8_t byte) noexcept {
    const uint8_t next = utf8_dfa_step(state, byte);
    if (next != kUtf8InvalidState) return next;
    if (state == 0u) return 0u;
    const uint8_t retried = utf8_dfa_step(0u, byte);
    return retried == kUtf8InvalidState ? 0u : retried;
}

[[nodiscard]] inline constexpr uint8_t utf8_dfa_advance_bytes(uint8_t state, std::string_view bytes) noexcept {
    uint8_t cur = state;
    for (char ch : bytes) {
        cur = utf8_dfa_step(cur, static_cast<uint8_t>(ch));
        if (cur == kUtf8InvalidState) return kUtf8InvalidState;
    }
    return cur;
}

[[nodiscard]] inline constexpr uint8_t utf8_dfa_advance_bytes_repair(uint8_t state, std::string_view bytes) noexcept {
    uint8_t cur = state < kUtf8StateCount ? state : 0u;
    for (char ch : bytes) {
        cur = utf8_dfa_step_repair(cur, static_cast<uint8_t>(ch));
    }
    return cur;
}

// Precomputed per-token 8-state UTF-8 transition table:
//   - table_[id] packs 8 nibbles (bits [4*s + 3 : 4*s] for starting state s in 0..7),
//     storing 0..7 for a valid transition or 0xF for an invalid transition.
//   - repair_from_zero_[id] stores the repaired ending state when starting from state 0,
//     which equals the repaired ending state from any s whenever strict transition == 0xF.
class Utf8TokenMask {
public:
    Utf8TokenMask() = default;

    [[nodiscard]] static Utf8TokenMask from_gguf(std::span<const std::string_view> tokens,
                                                 std::span<const uint64_t> token_types) {
        if (tokens.empty() || tokens.size() != token_types.size()) return {};
        Utf8TokenMask out;
        out.table_.assign(tokens.size(), 0xFFFFFFFFu);
        out.repair_from_zero_.assign(tokens.size(), 0u);

        std::string raw;
        raw.reserve(64);
        for (size_t id = 0; id < tokens.size(); ++id) {
            const uint64_t kind = token_types[id];
            const std::string_view spelling = tokens[id];
            if (detail::is_reserved_pad_spelling(static_cast<uint32_t>(id), spelling)) {
                continue;
            }
            if (kind == 3u || kind == 4u) {
                // Special and added control tokens are valid only at a clean scalar boundary (0 -> 0).
                out.table_[id] = 0xFFFFFFF0u;
                out.repair_from_zero_[id] = 0u;
                continue;
            }
            if (kind == 1u) {
                if (!detail::decode_gpt2_byte_spelling(spelling, raw)) {
                    continue;
                }
                out.table_[id] = pack_raw_transitions(raw);
                out.repair_from_zero_[id] = utf8_dfa_advance_bytes_repair(0u, raw);
            }
        }
        return out;
    }

    // Direct raw-byte constructor for model-free unit tests (token_types: 1 = ordinary bytes,
    // 3/4 = control token allowed only at s == 0, anything else = reserved/padding).
    [[nodiscard]] static Utf8TokenMask from_raw_bytes(std::span<const std::string_view> raw_tokens,
                                                      std::span<const uint32_t> token_types) {
        if (raw_tokens.empty() || raw_tokens.size() != token_types.size()) return {};
        Utf8TokenMask out;
        out.table_.assign(raw_tokens.size(), 0xFFFFFFFFu);
        out.repair_from_zero_.assign(raw_tokens.size(), 0u);
        for (size_t id = 0; id < raw_tokens.size(); ++id) {
            const uint32_t kind = token_types[id];
            if (kind == 3u || kind == 4u) {
                out.table_[id] = 0xFFFFFFF0u;
                out.repair_from_zero_[id] = 0u;
            } else if (kind == 1u) {
                const std::string_view raw = raw_tokens[id];
                out.table_[id] = pack_raw_transitions(raw);
                out.repair_from_zero_[id] = utf8_dfa_advance_bytes_repair(0u, raw);
            }
        }
        return out;
    }

    [[nodiscard]] bool enabled() const noexcept { return !table_.empty(); }
    [[nodiscard]] size_t vocabulary() const noexcept { return table_.size(); }

    [[nodiscard]] uint8_t next_state(uint8_t state, uint32_t token_id) const noexcept {
        if (state >= kUtf8StateCount || token_id >= table_.size()) return kUtf8InvalidState;
        return static_cast<uint8_t>((table_[token_id] >> (state * 4u)) & 0xFu);
    }

    [[nodiscard]] bool allows(uint8_t state, uint32_t token_id) const noexcept {
        return next_state(state, token_id) != kUtf8InvalidState;
    }

    [[nodiscard]] uint8_t advance_committed(uint8_t state, uint32_t token_id) const noexcept {
        if (token_id >= table_.size() || state >= kUtf8StateCount) return 0u;
        const uint8_t next = static_cast<uint8_t>((table_[token_id] >> (state * 4u)) & 0xFu);
        return next != kUtf8InvalidState ? next : repair_from_zero_[token_id];
    }

    [[nodiscard]] uint8_t advance_span(uint8_t state, std::span<const uint32_t> tokens) const noexcept {
        if (table_.empty()) return 0u;
        uint8_t cur = state < kUtf8StateCount ? state : 0u;
        for (uint32_t id : tokens) {
            cur = advance_committed(cur, id);
        }
        return cur;
    }

private:
    [[nodiscard]] static constexpr uint32_t pack_raw_transitions(std::string_view raw) noexcept {
        uint32_t packed = 0u;
        for (uint8_t s = 0u; s < kUtf8StateCount; ++s) {
            const uint8_t end_state = utf8_dfa_advance_bytes(s, raw);
            packed |= (uint32_t(end_state) & 0xFu) << (s * 4u);
        }
        return packed;
    }

    std::vector<uint32_t> table_;
    std::vector<uint8_t> repair_from_zero_;
};

struct Utf8MaskView {
    const Utf8TokenMask* mask = nullptr;
    uint8_t state = 0u;

    [[nodiscard]] bool active() const noexcept {
        return mask != nullptr && mask->enabled() && state < kUtf8StateCount;
    }

    [[nodiscard]] bool allows(uint32_t token_id) const noexcept {
        return !active() || mask->allows(state, token_id);
    }
};

} // namespace tokspur
