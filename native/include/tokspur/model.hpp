#pragma once

#include "tokspur/context_length.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/json.hpp"

namespace tokspur {

struct TensorRequirement {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<uint32_t> encodings;
};

std::vector<TensorRequirement> flash_next_requirements(uint64_t ple_rows);

struct TextGeometry {
    uint32_t layers, channels, query_heads, value_heads, experts, selected, expert_width, residual_rank;
    bool fused_projections;
    [[nodiscard]] uint32_t residual_width() const { return 4 * channels; }
    [[nodiscard]] uint32_t qkv_width() const { return (32 + value_heads) * 128; }
    [[nodiscard]] uint32_t value_width() const { return value_heads * 128; }
    [[nodiscard]] uint32_t ple_row_width() const { return channels / 16; }
};
inline constexpr TextGeometry flash_next_geometry{48, 2560, 24, 48, 512, 10, 640, 320, false};
inline constexpr TextGeometry qwen4_geometry{40, 2048, 16, 32, 256, 8, 512, 256, true};

std::vector<TensorRequirement> text_requirements(const TextGeometry& geometry, uint64_t ple_rows);

struct TextLayout {
    TextGeometry geometry = flash_next_geometry;
    size_t tensors = 0;
    uint64_t resident_matrix_bytes = 0;
    uint64_t ple_source_bytes = 0;
    uint64_t ple_addressable_rows = 0;
    uint64_t ple_storage_rows = 0;
    double rms_epsilon = 0;
    double rope_base = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vocabularies;
    [[nodiscard]] Json describe(uint32_t context_length = 65536) const;
};

// Keep the Flash-Next entry point for pack and diagnostic callers.
using FlashLayout = TextLayout;
FlashLayout inspect_flash_next(const ModelFiles& files, const ModelFiles* pack = nullptr, uint32_t context_length = 65536);

TextLayout inspect_text_target(const ModelFiles& files, const ModelFiles* pack = nullptr, uint32_t context_length = 65536);

} // namespace tokspur
