#pragma once
#include <algorithm>
#include <cstdint>
#include <span>

namespace tokspur {
// The caller supplies validated finite target logits and the tokenizer's
// four distinct frame IDs. Keep the lowest token ID on equal scores.
inline uint32_t agent_plain_token(std::span<const float> logits,
                                  std::span<const uint32_t> frames) {
    const auto excluded = [&](uint32_t i) {
        return std::find(frames.begin(),frames.end(),i) != frames.end();
    };
    uint32_t best = 0;
    while (best < logits.size() && excluded(best)) ++best;
    for (uint32_t i=best+1; i<logits.size(); ++i)
        if (logits[i]>logits[best] && !excluded(i)) best=i;
    return best;
}

// Search at most 128 private prompt tokens. A tie favours the latest
// occurrence. Nothing is proposed from an incomplete or special token run.
inline std::span<const uint32_t> agent_proposals(std::span<const uint32_t> prompt,
    std::span<const uint32_t> generated, std::span<const uint32_t> stops,
    std::span<const uint32_t> frames, size_t remaining) {
    if (remaining < 2) return {};
    for (size_t n = std::min<size_t>({8, generated.size(), prompt.size()}); n >= 3; --n) {
        const auto match = generated.last(n);
        for (size_t end = prompt.size(); end > n; ) {
            --end;
            if (!std::equal(match.begin(), match.end(), prompt.begin() + (end - n))) continue;
            const auto tail = prompt.subspan(end, std::min<size_t>({3, remaining - 1, prompt.size() - end}));
            const auto special = [&](uint32_t id) {
                return std::find(stops.begin(), stops.end(), id) != stops.end() ||
                       std::find(frames.begin(), frames.end(), id) != frames.end();
            };
            return tail.first(std::find_if(tail.begin(), tail.end(), special) - tail.begin());
        }
    }
    return {};
}
} // namespace tokspur
