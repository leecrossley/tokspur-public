#pragma once

#include <cstdint>

namespace tokspur {
inline constexpr uint32_t maximum_qwen4_context = 1u << 20;
inline constexpr uint32_t maximum_qsa_blocks = maximum_qwen4_context / 4;
inline constexpr uint32_t flash_next_native_context = 262144;
[[nodiscard]] constexpr bool flash_next_yarn(uint32_t n) noexcept {
    return n == 524288 || n == 1048576;
}
[[nodiscard]] constexpr uint32_t flash_next_worker_gib(uint32_t n) noexcept {
    return n == 524288 ? 104 : n == 1048576 ? 116 : 96;
}
[[nodiscard]] constexpr bool extended_context(uint64_t n) noexcept {
    return n == 262144 || n == 524288 || n == maximum_qwen4_context;
}
[[nodiscard]] constexpr bool is_supported_context_length(uint64_t n) noexcept {
    return n == 8192 || n == 32768 || n == 65536 || n == 131072 || extended_context(n);
}
} // namespace tokspur
