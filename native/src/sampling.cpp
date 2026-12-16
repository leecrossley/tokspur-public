#include "tokspur/carrier_phase.hpp"
#include "tokspur/sampling.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/prepared_sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__aarch64__) && defined(__APPLE__)
#include <arm_sme.h>
#endif

#if defined(__aarch64__) || defined(TOKSPUR_PRIVATE_M5_CPU_CANDIDATES)
#define TOKSPUR_FAST_CPU_SAMPLING 1
#endif

namespace tokspur {
namespace {

void validate_policy(const SamplingPolicy& policy) {
    if (!std::isfinite(policy.temperature) || policy.temperature < 0 ||
        policy.top_k > maximum_sampling_vocabulary ||
        !std::isfinite(policy.top_p) || policy.top_p <= 0 || policy.top_p > 1 ||
        !std::isfinite(policy.min_p) || policy.min_p < 0 || policy.min_p > 1)
        throw FormatError("invalid sampling policy");
}

// Compensated addition makes ranking-cut sums less sensitive to the long
// positive tail. It does not purport to provide exact rational arithmetic.
class Sum {
public:
    void add(double value) {
        const double next = sum_ + value;
        correction_ += sum_ >= value ? (sum_ - next) + value : (value - next) + sum_;
        sum_ = next;
    }
    [[nodiscard]] double value() const { return sum_ + correction_; }
private:
    double sum_ = 0, correction_ = 0;
};

double relative_weight(double value, double maximum, double temperature) {
    // Avoid (maximum-value) overflowing when the two finite logits straddle
    // zero. Dividing its two nonnegative terms first is safe: an overflow then
    // means the exponential is unrepresentably small, not an invalid logit.
    const double gap = maximum >= 0 && value < 0
        ? maximum / temperature - value / temperature
        : (maximum - value) / temperature;
    return std::exp(-gap);
}

inline float canon_f32(float val) noexcept {
    return val == 0.0f ? 0.0f : val;
}

inline int classify_logit_fault_f32(float val) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(val);
    const uint32_t exp_bits = bits & 0x7f800000u;
    if (exp_bits == 0x7f800000u) return -1; // nonfinite
    if (exp_bits == 0u && (bits & 0x007fffffu) != 0u) return -2; // subnormal
    return 0;
}

inline void check_scalar_logit_f32(float val) {
    const int fault = classify_logit_fault_f32(val);
    if (fault == -1) throw FormatError("nonfinite sampling logit");
    if (fault == -2) throw FormatError("subnormal sampling logit");
}

#if defined(__aarch64__)
inline void scan_block64_neon(const float* ptr, uint32_t& bad_flag, float& block_max) noexcept {
    uint32x4_t bad_vec = vdupq_n_u32(0u);
    float32x4_t max_vec = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    const uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7f800000u);
    const uint32x4_t min_norm = vdupq_n_u32(0x00800000u);
    const uint32x4_t zero_u32 = vdupq_n_u32(0u);
    for (size_t j = 0; j < 64; j += 16) {
        const float32x4_t v0 = vld1q_f32(ptr + j);
        const float32x4_t v1 = vld1q_f32(ptr + j + 4);
        const float32x4_t v2 = vld1q_f32(ptr + j + 8);
        const float32x4_t v3 = vld1q_f32(ptr + j + 12);
        const uint32x4_t a0 = vandq_u32(vreinterpretq_u32_f32(v0), abs_mask);
        const uint32x4_t a1 = vandq_u32(vreinterpretq_u32_f32(v1), abs_mask);
        const uint32x4_t a2 = vandq_u32(vreinterpretq_u32_f32(v2), abs_mask);
        const uint32x4_t a3 = vandq_u32(vreinterpretq_u32_f32(v3), abs_mask);
        const uint32x4_t b0 = vorrq_u32(vcgeq_u32(a0, inf_bits), vandq_u32(vcgtq_u32(a0, zero_u32), vcltq_u32(a0, min_norm)));
        const uint32x4_t b1 = vorrq_u32(vcgeq_u32(a1, inf_bits), vandq_u32(vcgtq_u32(a1, zero_u32), vcltq_u32(a1, min_norm)));
        const uint32x4_t b2 = vorrq_u32(vcgeq_u32(a2, inf_bits), vandq_u32(vcgtq_u32(a2, zero_u32), vcltq_u32(a2, min_norm)));
        const uint32x4_t b3 = vorrq_u32(vcgeq_u32(a3, inf_bits), vandq_u32(vcgtq_u32(a3, zero_u32), vcltq_u32(a3, min_norm)));
        bad_vec = vorrq_u32(bad_vec, vorrq_u32(vorrq_u32(b0, b1), vorrq_u32(b2, b3)));
        max_vec = vmaxq_f32(max_vec, vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
    }
    bad_flag = vmaxvq_u32(bad_vec);
    block_max = vmaxvq_f32(max_vec);
}
#endif

[[maybe_unused]] inline void scan_block64_scalar(const float* ptr, uint32_t& bad_flag, float& block_max) noexcept {
    bad_flag = 0;
    block_max = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < 64; ++j) {
        const float v = ptr[j];
        const uint32_t b = std::bit_cast<uint32_t>(v);
        const uint32_t exp = b & 0x7f800000u;
        bad_flag |= uint32_t(exp == 0x7f800000u) | uint32_t((exp == 0u) & ((b & 0x007fffffu) != 0u));
        block_max = v > block_max ? v : block_max;
    }
}

} // namespace
} // namespace tokspur

#if defined(__aarch64__) && defined(__APPLE__)

static inline float sme2_canon_f32(float val) noexcept {
    return val == 0.0f ? 0.0f : val;
}

static inline int sme2_classify_logit_fault_f32(float val) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(val);
    const uint32_t exp_bits = bits & 0x7f800000u;
    if (exp_bits == 0x7f800000u) return -1;
    if (exp_bits == 0u && (bits & 0x007fffffu) != 0u) return -2;
    return 0;
}

static inline bool sme2_topk_beats(float va, uint32_t ida, float vb, uint32_t idb) noexcept {
    const float ca = sme2_canon_f32(va);
    const float cb = sme2_canon_f32(vb);
    return ca > cb || (ca == cb && ida < idb);
}

static inline void sme2_topk_insert_checked_element(tokspur::GpuLogitTopKRow& out, uint32_t& count, float raw, uint32_t col) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(raw);
    const uint32_t exp_bits = bits & 0x7f800000u;
    const uint32_t mant_bits = bits & 0x007fffffu;
    if (exp_bits == 0x7f800000u) {
        if (out.first_nonfinite_col == 0xffffffffu) out.first_nonfinite_col = col;
        return;
    }
    if (exp_bits == 0u && mant_bits != 0u) {
        if (out.first_subnormal_col == 0xffffffffu) out.first_subnormal_col = col;
    }
    if (count == tokspur::gpu_logit_topk_capacity &&
        !sme2_topk_beats(raw, col, out.logits[count - 1], out.ids[count - 1])) {
        return;
    }
    uint32_t pos = count < tokspur::gpu_logit_topk_capacity ? count++ : (tokspur::gpu_logit_topk_capacity - 1);
    while (pos > 0 && sme2_topk_beats(raw, col, out.logits[pos - 1], out.ids[pos - 1])) {
        out.logits[pos] = out.logits[pos - 1];
        out.ids[pos] = out.ids[pos - 1];
        --pos;
    }
    out.logits[pos] = raw;
    out.ids[pos] = col;
}

static inline void sme2_topk_insert_clean_full(tokspur::GpuLogitTopKRow& out, float raw, uint32_t col, float& threshold) noexcept {
    uint32_t pos = tokspur::gpu_logit_topk_capacity - 1;
    while (pos > 0 && sme2_topk_beats(raw, col, out.logits[pos - 1], out.ids[pos - 1])) {
        out.logits[pos] = out.logits[pos - 1];
        out.ids[pos] = out.ids[pos - 1];
        --pos;
    }
    out.logits[pos] = raw;
    out.ids[pos] = col;
    threshold = sme2_canon_f32(out.logits[tokspur::gpu_logit_topk_capacity - 1]);
}

__attribute__((target("sme2"), always_inline)) static inline svfloat32_t sme2_pair_max_f32(
    svbool_t pf, svfloat32_t a, svfloat32_t b) noexcept __arm_streaming {
    return svmax_f32_x(pf, svuzp1_f32(a, b), svuzp2_f32(a, b));
}

__attribute__((target("sme2"), always_inline)) static inline svfloat32_t scan_block64_sme2(
    const float* ptr,
    svuint32_t& global_max_ab,
    svuint32_t& global_min_m1) noexcept __arm_streaming {
    const svbool_t pf = svptrue_b32();
    const svfloat32_t v0 = svld1_f32(pf, ptr + 0);
    const svfloat32_t v1 = svld1_f32(pf, ptr + 16);
    const svfloat32_t v2 = svld1_f32(pf, ptr + 32);
    const svfloat32_t v3 = svld1_f32(pf, ptr + 48);

    const svuint32_t a0 = svand_n_u32_x(pf, svreinterpret_u32_f32(v0), 0x7fffffffu);
    const svuint32_t a1 = svand_n_u32_x(pf, svreinterpret_u32_f32(v1), 0x7fffffffu);
    const svuint32_t a2 = svand_n_u32_x(pf, svreinterpret_u32_f32(v2), 0x7fffffffu);
    const svuint32_t a3 = svand_n_u32_x(pf, svreinterpret_u32_f32(v3), 0x7fffffffu);

    const svuint32_t max01 = svmax_u32_x(pf, a0, a1);
    const svuint32_t max23 = svmax_u32_x(pf, a2, a3);
    global_max_ab = svmax_u32_x(pf, global_max_ab, svmax_u32_x(pf, max01, max23));

    const svuint32_t min01 = svmin_u32_x(pf, svsub_n_u32_x(pf, a0, 1u), svsub_n_u32_x(pf, a1, 1u));
    const svuint32_t min23 = svmin_u32_x(pf, svsub_n_u32_x(pf, a2, 1u), svsub_n_u32_x(pf, a3, 1u));
    global_min_m1 = svmin_u32_x(pf, global_min_m1, svmin_u32_x(pf, min01, min23));

    return svmax_f32_x(pf, svmax_f32_x(pf, v0, v1), svmax_f32_x(pf, v2, v3));
}

__attribute__((target("sme2"))) __arm_locally_streaming
static bool sme2_compute_block64_maxes(
    const float* logits,
    size_t num_blocks,
    float* block_maxes) noexcept {
    const svbool_t pf = svptrue_b32();
    const svbool_t p1 = svwhilelt_b32(0u, 1u);
    svuint32_t global_max_ab = svdup_u32(0u);
    svuint32_t global_min_m1 = svdup_u32(0xffffffffu);

    size_t b = 0;
    for (; b + 16 <= num_blocks; b += 16) {
        const float* base = logits + b * 64;
        const svfloat32_t m0  = scan_block64_sme2(base +  0 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m1  = scan_block64_sme2(base +  1 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m2  = scan_block64_sme2(base +  2 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m3  = scan_block64_sme2(base +  3 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m4  = scan_block64_sme2(base +  4 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m5  = scan_block64_sme2(base +  5 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m6  = scan_block64_sme2(base +  6 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m7  = scan_block64_sme2(base +  7 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m8  = scan_block64_sme2(base +  8 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m9  = scan_block64_sme2(base +  9 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m10 = scan_block64_sme2(base + 10 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m11 = scan_block64_sme2(base + 11 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m12 = scan_block64_sme2(base + 12 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m13 = scan_block64_sme2(base + 13 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m14 = scan_block64_sme2(base + 14 * 64, global_max_ab, global_min_m1);
        const svfloat32_t m15 = scan_block64_sme2(base + 15 * 64, global_max_ab, global_min_m1);

        const svfloat32_t s1_0 = sme2_pair_max_f32(pf, m0,  m1);
        const svfloat32_t s1_1 = sme2_pair_max_f32(pf, m2,  m3);
        const svfloat32_t s1_2 = sme2_pair_max_f32(pf, m4,  m5);
        const svfloat32_t s1_3 = sme2_pair_max_f32(pf, m6,  m7);
        const svfloat32_t s1_4 = sme2_pair_max_f32(pf, m8,  m9);
        const svfloat32_t s1_5 = sme2_pair_max_f32(pf, m10, m11);
        const svfloat32_t s1_6 = sme2_pair_max_f32(pf, m12, m13);
        const svfloat32_t s1_7 = sme2_pair_max_f32(pf, m14, m15);

        const svfloat32_t s2_0 = sme2_pair_max_f32(pf, s1_0, s1_1);
        const svfloat32_t s2_1 = sme2_pair_max_f32(pf, s1_2, s1_3);
        const svfloat32_t s2_2 = sme2_pair_max_f32(pf, s1_4, s1_5);
        const svfloat32_t s2_3 = sme2_pair_max_f32(pf, s1_6, s1_7);

        const svfloat32_t s3_0 = sme2_pair_max_f32(pf, s2_0, s2_1);
        const svfloat32_t s3_1 = sme2_pair_max_f32(pf, s2_2, s2_3);
        const svfloat32_t s4   = sme2_pair_max_f32(pf, s3_0, s3_1);

        svst1_f32(pf, block_maxes + b, s4);
    }
    for (; b < num_blocks; ++b) {
        svfloat32_t m = scan_block64_sme2(logits + b * 64, global_max_ab, global_min_m1);
        m = sme2_pair_max_f32(pf, m, m);
        m = sme2_pair_max_f32(pf, m, m);
        m = sme2_pair_max_f32(pf, m, m);
        m = sme2_pair_max_f32(pf, m, m);
        svst1_f32(p1, block_maxes + b, m);
    }
    return (svmaxv_u32(pf, global_max_ab) < 0x7f800000u) &&
           (svminv_u32(pf, global_min_m1) >= 0x007fffffu);
}

static int sme2_greedy_argmax_f32(const float* logits, size_t n, uint32_t& out_max_id) {
    const size_t num_blocks = n / 64;
    uint32_t maximum = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    size_t base = 0;
    if (num_blocks > 0) {
        alignas(64) float stack_maxes[4096];
        std::vector<float> heap_maxes;
        float* block_maxes = stack_maxes;
        if (num_blocks > 4096) {
            heap_maxes.resize(num_blocks);
            block_maxes = heap_maxes.data();
        }
        const bool all_clean = sme2_compute_block64_maxes(logits, num_blocks, block_maxes);
        if (!all_clean) [[unlikely]] {
            for (size_t i = 0; i < n; ++i) {
                const int fault = sme2_classify_logit_fault_f32(logits[i]);
                if (fault != 0) return fault;
                const float cv = sme2_canon_f32(logits[i]);
                if (i == 0 || cv > best_val) {
                    best_val = cv;
                    maximum = uint32_t(i);
                }
            }
            out_max_id = maximum;
            return 0;
        }
        for (size_t b = 0; b < num_blocks; ++b) {
            if (b == 0 || sme2_canon_f32(block_maxes[b]) > best_val) {
                const float* ptr = logits + b * 64;
                for (size_t j = 0; j < 64; ++j) {
                    const float cv = sme2_canon_f32(ptr[j]);
                    if (b * 64 + j == 0 || cv > best_val) {
                        best_val = cv;
                        maximum = uint32_t(b * 64 + j);
                    }
                }
            }
        }
        base = num_blocks * 64;
    }
    for (size_t i = base; i < n; ++i) {
        const int fault = sme2_classify_logit_fault_f32(logits[i]);
        if (fault != 0) return fault;
        const float cv = sme2_canon_f32(logits[i]);
        if (i == 0 || cv > best_val) {
            best_val = cv;
            maximum = uint32_t(i);
        }
    }
    out_max_id = maximum;
    return 0;
}

struct Sme2LogitHeapRank {
    const float* logits = nullptr;
    bool operator()(uint32_t a, uint32_t b) const noexcept {
        const float la = sme2_canon_f32(logits[a]);
        const float lb = sme2_canon_f32(logits[b]);
        return la > lb || (la == lb && a < b);
    }
};

static int sme2_bounded_topk_select_f32(
    const float* logits,
    size_t n,
    size_t retained,
    uint32_t* selected) {
    for (size_t i = 0; i < retained; ++i) {
        const int fault = sme2_classify_logit_fault_f32(logits[i]);
        if (fault != 0) return fault;
        selected[i] = uint32_t(i);
    }
    Sme2LogitHeapRank rank{logits};
    uint32_t* end = selected + retained;
    std::make_heap(selected, end, rank);
    float threshold = sme2_canon_f32(logits[selected[0]]);

    size_t base = retained;
    const size_t num_blocks = (n - base) / 64;
    if (num_blocks > 0) {
        alignas(64) float stack_maxes[4096];
        std::vector<float> heap_maxes;
        float* block_maxes = stack_maxes;
        if (num_blocks > 4096) {
            heap_maxes.resize(num_blocks);
            block_maxes = heap_maxes.data();
        }
        const bool all_clean = sme2_compute_block64_maxes(logits + base, num_blocks, block_maxes);
        if (!all_clean) [[unlikely]] {
            for (size_t id = base; id < n; ++id) {
                const int fault = sme2_classify_logit_fault_f32(logits[id]);
                if (fault != 0) return fault;
                if (sme2_canon_f32(logits[id]) > threshold) {
                    std::pop_heap(selected, end, rank);
                    *(end - 1) = uint32_t(id);
                    std::push_heap(selected, end, rank);
                    threshold = sme2_canon_f32(logits[selected[0]]);
                }
            }
            std::sort_heap(selected, end, rank);
            return 0;
        }
        for (size_t b = 0; b < num_blocks; ++b) {
            if (sme2_canon_f32(block_maxes[b]) > threshold) {
                const size_t blk_base = base + b * 64;
                const float* ptr = logits + blk_base;
                for (size_t j = 0; j < 64; ++j) {
                    if (sme2_canon_f32(ptr[j]) > threshold) {
                        std::pop_heap(selected, end, rank);
                        *(end - 1) = uint32_t(blk_base + j);
                        std::push_heap(selected, end, rank);
                        threshold = sme2_canon_f32(logits[selected[0]]);
                    }
                }
            }
        }
        base += num_blocks * 64;
    }
    for (size_t id = base; id < n; ++id) {
        const int fault = sme2_classify_logit_fault_f32(logits[id]);
        if (fault != 0) return fault;
        if (sme2_canon_f32(logits[id]) > threshold) {
            std::pop_heap(selected, end, rank);
            *(end - 1) = uint32_t(id);
            std::push_heap(selected, end, rank);
            threshold = sme2_canon_f32(logits[selected[0]]);
        }
    }
    std::sort_heap(selected, end, rank);
    return 0;
}

static size_t sme2_topk_scan_blocks(
    const float* logits,
    size_t start,
    size_t n,
    tokspur::GpuLogitTopKRow& out,
    uint32_t& count) {
    const size_t num_blocks = (n - start) / 64;
    if (num_blocks == 0) return start;

    alignas(64) float stack_maxes[4096];
    std::vector<float> heap_maxes;
    float* block_maxes = stack_maxes;
    if (num_blocks > 4096) {
        heap_maxes.resize(num_blocks);
        block_maxes = heap_maxes.data();
    }

    const bool all_clean = sme2_compute_block64_maxes(logits + start, num_blocks, block_maxes);
    if (!all_clean) [[unlikely]] {
        const size_t limit = start + num_blocks * 64;
        for (size_t idx = start; idx < limit; ++idx) {
            sme2_topk_insert_checked_element(out, count, logits[idx], static_cast<uint32_t>(idx));
        }
        return limit;
    }

    float threshold = sme2_canon_f32(out.logits[tokspur::gpu_logit_topk_capacity - 1]);
    size_t b = 0;
    for (; b + 4 <= num_blocks; b += 4) {
        if (vmaxvq_f32(vld1q_f32(block_maxes + b)) <= threshold) continue;
        for (size_t k = 0; k < 4; ++k) {
            if (sme2_canon_f32(block_maxes[b + k]) > threshold) {
                const size_t blk_base = start + (b + k) * 64;
                const float* ptr = logits + blk_base;
                for (size_t j = 0; j < 64; ++j) {
                    const float raw = ptr[j];
                    if (sme2_canon_f32(raw) > threshold) {
                        sme2_topk_insert_clean_full(out, raw, static_cast<uint32_t>(blk_base + j), threshold);
                    }
                }
            }
        }
    }
    for (; b < num_blocks; ++b) {
        if (sme2_canon_f32(block_maxes[b]) > threshold) {
            const size_t blk_base = start + b * 64;
            const float* ptr = logits + blk_base;
            for (size_t j = 0; j < 64; ++j) {
                const float raw = ptr[j];
                if (sme2_canon_f32(raw) > threshold) {
                    sme2_topk_insert_clean_full(out, raw, static_cast<uint32_t>(blk_base + j), threshold);
                }
            }
        }
    }
    return start + num_blocks * 64;
}

#endif // defined(__aarch64__) && defined(__APPLE__)

namespace tokspur {
namespace {

struct BuiltDistribution {
#ifdef TOKSPUR_FAST_CPU_SAMPLING
    size_t vocabulary = 0;
#endif
    std::vector<double> probabilities;
    std::vector<uint32_t> support;
    std::vector<double> support_probabilities;
};

#ifdef TOKSPUR_FAST_CPU_SAMPLING
[[maybe_unused]] BuiltDistribution build_float_fast(std::span<const float> logits, const SamplingPolicy& policy, Utf8MaskView mask = {}) {
    validate_policy(policy);
    if (logits.empty() || logits.size() > maximum_sampling_vocabulary)
        throw FormatError("sampling vocabulary limit");

    if (policy.temperature == 0) {
#if defined(__aarch64__) && defined(__APPLE__)
        if (cpu_has_sme2()) {
            uint32_t maximum = 0;
            const int rc = sme2_greedy_argmax_f32(logits.data(), logits.size(), maximum);
            if (rc == -1) throw FormatError("nonfinite sampling logit");
            if (rc == -2) throw FormatError("subnormal sampling logit");
            return BuiltDistribution{logits.size(), {}, {maximum}, {1.0}};
        }
#endif
        uint32_t maximum = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        size_t base = 0;
        for (; base + 64 <= logits.size(); base += 64) {
            const float* ptr = logits.data() + base;
            uint32_t bad_flag = 0;
            float block_max = -std::numeric_limits<float>::infinity();
#if defined(__aarch64__)
            scan_block64_neon(ptr, bad_flag, block_max);
#else
            scan_block64_scalar(ptr, bad_flag, block_max);
#endif
            if (bad_flag) [[unlikely]] {
                for (size_t j = 0; j < 64; ++j) check_scalar_logit_f32(ptr[j]);
            }
            if (base == 0 || canon_f32(block_max) > best_val) {
                for (size_t j = 0; j < 64; ++j) {
                    const float cv = canon_f32(ptr[j]);
                    if (base + j == 0 || cv > best_val) {
                        best_val = cv;
                        maximum = uint32_t(base + j);
                    }
                }
            }
        }
        for (size_t i = base; i < logits.size(); ++i) {
            check_scalar_logit_f32(logits[i]);
            const float cv = canon_f32(logits[i]);
            if (i == 0 || cv > best_val) {
                best_val = cv;
                maximum = uint32_t(i);
            }
        }
        return BuiltDistribution{logits.size(), {}, {maximum}, {1.0}};
    }

    const bool masked = mask.active();
    size_t retained = std::min(size_t(policy.top_k), logits.size());
    std::array<uint32_t, 64> selected;
    bool selected_ready = false;
#if defined(__aarch64__) && defined(__APPLE__)
    if (!masked && cpu_has_sme2()) {
        const int rc = sme2_bounded_topk_select_f32(logits.data(), logits.size(), retained, selected.data());
        if (rc == -1) throw FormatError("nonfinite sampling logit");
        if (rc == -2) throw FormatError("subnormal sampling logit");
        selected_ready = true;
    }
#endif
    if (!selected_ready) {
        const auto rank = [&](uint32_t a, uint32_t b) {
            const auto la = canon_f32(logits[a]);
            const auto lb = canon_f32(logits[b]);
            return la > lb || (la == lb && a < b);
        };
        if (!masked) {
            for (size_t i = 0; i < retained; ++i) {
                check_scalar_logit_f32(logits[i]);
                selected[i] = uint32_t(i);
            }
            const auto end = selected.begin() + ptrdiff_t(retained);
            std::make_heap(selected.begin(), end, rank);
            float threshold = canon_f32(logits[selected.front()]);

            size_t base = retained;
            for (; base + 64 <= logits.size(); base += 64) {
                const float* ptr = logits.data() + base;
                uint32_t bad_flag = 0;
                float block_max = -std::numeric_limits<float>::infinity();
#if defined(__aarch64__)
                scan_block64_neon(ptr, bad_flag, block_max);
#else
                scan_block64_scalar(ptr, bad_flag, block_max);
#endif
                if (bad_flag) [[unlikely]] {
                    for (size_t j = 0; j < 64; ++j) check_scalar_logit_f32(ptr[j]);
                }
                if (canon_f32(block_max) > threshold) {
                    for (size_t j = 0; j < 64; ++j) {
                        if (canon_f32(ptr[j]) > threshold) {
                            std::pop_heap(selected.begin(), end, rank);
                            *(end - 1) = uint32_t(base + j);
                            std::push_heap(selected.begin(), end, rank);
                            threshold = canon_f32(logits[selected.front()]);
                        }
                    }
                }
            }
            for (size_t id = base; id < logits.size(); ++id) {
                check_scalar_logit_f32(logits[id]);
                if (canon_f32(logits[id]) > threshold) {
                    std::pop_heap(selected.begin(), end, rank);
                    *(end - 1) = uint32_t(id);
                    std::push_heap(selected.begin(), end, rank);
                    threshold = canon_f32(logits[selected.front()]);
                }
            }
            std::sort_heap(selected.begin(), end, rank);
        } else {
            size_t valid_count = 0;
            size_t idx = 0;
            for (; idx < logits.size() && valid_count < retained; ++idx) {
                check_scalar_logit_f32(logits[idx]);
                if (mask.allows(uint32_t(idx))) {
                    selected[valid_count++] = uint32_t(idx);
                }
            }
            if (valid_count < retained) {
                if (valid_count == 0) {
                    return build_float_fast(logits, policy, {});
                }
                retained = valid_count;
                std::sort(selected.begin(), selected.begin() + ptrdiff_t(retained), rank);
            } else {
                const auto end = selected.begin() + ptrdiff_t(retained);
                std::make_heap(selected.begin(), end, rank);
                float threshold = canon_f32(logits[selected.front()]);

                size_t base = idx;
                for (; base + 64 <= logits.size(); base += 64) {
                    const float* ptr = logits.data() + base;
                    uint32_t bad_flag = 0;
                    float block_max = -std::numeric_limits<float>::infinity();
#if defined(__aarch64__)
                    scan_block64_neon(ptr, bad_flag, block_max);
#else
                    scan_block64_scalar(ptr, bad_flag, block_max);
#endif
                    if (bad_flag) [[unlikely]] {
                        for (size_t j = 0; j < 64; ++j) check_scalar_logit_f32(ptr[j]);
                    }
                    if (canon_f32(block_max) > threshold) {
                        for (size_t j = 0; j < 64; ++j) {
                            const uint32_t cand_id = uint32_t(base + j);
                            if (canon_f32(ptr[j]) > threshold && mask.allows(cand_id)) {
                                std::pop_heap(selected.begin(), end, rank);
                                *(end - 1) = cand_id;
                                std::push_heap(selected.begin(), end, rank);
                                threshold = canon_f32(logits[selected.front()]);
                            }
                        }
                    }
                }
                for (size_t id = base; id < logits.size(); ++id) {
                    check_scalar_logit_f32(logits[id]);
                    if (canon_f32(logits[id]) > threshold && mask.allows(uint32_t(id))) {
                        std::pop_heap(selected.begin(), end, rank);
                        *(end - 1) = uint32_t(id);
                        std::push_heap(selected.begin(), end, rank);
                        threshold = canon_f32(logits[selected.front()]);
                    }
                }
                std::sort_heap(selected.begin(), end, rank);
            }
        }
    }

    const uint32_t maximum = selected[0];
    const double max_logit = double(canon_f32(logits[maximum]));

    std::array<double, 64> weights{};
    Sum sum;
    size_t positive = 0;
    for (size_t i = 0; i < retained; ++i) {
        const uint32_t id = selected[i];
        const double weight = relative_weight(double(canon_f32(logits[id])), max_logit, policy.temperature);
        if (weight == 0 || weight < policy.min_p) break;
        selected[positive] = id;
        weights[positive] = weight;
        ++positive;
        sum.add(weight);
    }
    if (positive == 0 || !std::isfinite(sum.value()) || sum.value() <= 0)
        throw FormatError("sampling normalization is not representable");

    if (policy.top_p < 1) {
        const double cutoff = policy.top_p * sum.value();
        Sum cumulative;
        size_t prefix = positive;
        for (size_t i = 0; i < positive; ++i) {
            cumulative.add(weights[i]);
            if (cumulative.value() >= cutoff) { prefix = i + 1; break; }
        }
        positive = prefix;
        sum = Sum();
        for (size_t i = 0; i < positive; ++i) sum.add(weights[i]);
    }
    const double denominator = sum.value();
    BuiltDistribution out;
    out.vocabulary = logits.size();
    out.support.reserve(positive);
    out.support_probabilities.reserve(positive);
    for (size_t i = 0; i < positive; ++i) {
        const double prob = weights[i] / denominator;
        if (prob > 0) {
            out.support.push_back(selected[i]);
            out.support_probabilities.push_back(prob);
        }
    }
    return out;
}
#endif

// A finite logit's IEEE bits order like its value once the sign is folded in, so
// an ascending unsigned key is a descending canonical logit. Negative zero takes
// the key of zero, as it does in the ranking comparator.
uint32_t descending_key(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value == 0.0f ? 0.0f : value);
    return (bits & 0x80000000u) ? bits : bits ^ 0x7fffffffu;
}

float canonical_logit(uint32_t key) noexcept {
    return std::bit_cast<float>((key & 0x80000000u) ? key : key ^ 0x7fffffffu);
}

struct RankedLogits {
    std::unique_ptr<uint64_t[]> entries;
    size_t count = 0;
};

// Every valid token as (key << 32 | id), in the ranking comparator's order: descending
// canonical logit, then ascending token ID. That order is total, so any correct
// sort yields it; the stable radix passes start from ascending IDs and
// therefore keep the lowest-ID-first tie break. Callers validate the logits.
RankedLogits rank_all(std::span<const float> logits, Utf8MaskView mask = {}) {
    const size_t n = logits.size();
    auto ranked = std::make_unique_for_overwrite<uint64_t[]>(n);
    constexpr std::array<uint32_t, 3> shifts{0, 11, 22};
    std::array<std::array<uint32_t, 2048>, 3> offsets{};
    size_t count = 0;
    const bool masked = mask.active();
    for (size_t id = 0; id < n; ++id) {
        if (masked && !mask.allows(uint32_t(id))) continue;
        const uint32_t key = descending_key(logits[id]);
        ranked[count++] = uint64_t(key) << 32 | id;
        for (size_t pass = 0; pass < shifts.size(); ++pass) ++offsets[pass][(key >> shifts[pass]) & 2047u];
    }
    if (count <= 1) return {std::move(ranked), count};
    auto scratch = std::make_unique_for_overwrite<uint64_t[]>(count);
    for (size_t pass = 0; pass < shifts.size(); ++pass) {
        auto& bucket = offsets[pass];
        const uint32_t shift = 32 + shifts[pass];
        // A digit every key shares leaves the order unchanged.
        if (bucket[(ranked[0] >> shift) & 2047u] == count) continue;
        uint32_t next = 0;
        for (auto& entry : bucket) next += std::exchange(entry, next);
        for (size_t i = 0; i < count; ++i) scratch[bucket[(ranked[i] >> shift) & 2047u]++] = ranked[i];
        ranked.swap(scratch);
    }
    return {std::move(ranked), count};
}

template <typename T>
BuiltDistribution build(std::span<const T> logits, const SamplingPolicy& policy, SamplingRowScan* scan = nullptr, Utf8MaskView mask = {}) {
    validate_policy(policy);
    if (logits.empty() || logits.size() > maximum_sampling_vocabulary)
        throw FormatError("sampling vocabulary limit");
    uint32_t maximum = 0;
    if constexpr (std::is_same_v<T, float>) { if (scan) maximum = scan->consume(logits); }
    const auto canon = [](T val) -> T { return val == 0.0f ? 0.0f : val; };
    { TOKSPUR_CARRIER_PHASE(numerical);
    for (size_t i = 0; !scan && i < logits.size(); ++i) {
        const auto val = logits[i];
        if (!std::isfinite(val)) throw FormatError("nonfinite sampling logit");
        if (std::fpclassify(val) == FP_SUBNORMAL) throw FormatError("subnormal sampling logit");
        if (canon(val) > canon(logits[maximum])) maximum = uint32_t(i);
    }
    }
#ifdef TOKSPUR_FAST_CPU_SAMPLING
    BuiltDistribution out{logits.size(), std::vector<double>(logits.size(), 0), {}, {}};
#else
    BuiltDistribution out{std::vector<double>(logits.size(), 0), {}, {}};
#endif
    if (policy.temperature == 0) {
        out.probabilities[maximum] = 1;
        out.support.push_back(maximum);
        out.support_probabilities.push_back(1.0);
        return out;
    }

    const auto rank = [&](uint32_t a, uint32_t b) {
        const auto la = canon(logits[a]);
        const auto lb = canon(logits[b]);
        return la > lb || (la == lb && a < b);
    };
    bool masked = mask.active();
    const size_t unmasked_retained = policy.top_k ? std::min(size_t(policy.top_k), logits.size()) : logits.size();
    if constexpr (std::is_same_v<T, float>) {
        if (unmasked_retained > 64) {
            // An absent or wide top-k ranks the whole vocabulary, which is what a request without top_k asks for on every row. Rank it by radix and keep the weights beside the order; each weight, sum and quotient is the one the comparison sort below would produce, taken in the same order.
            auto ranked = rank_all(logits, mask);
            if (masked && ranked.count == 0) {
                masked = false;
                ranked = rank_all(logits);
            }
            const size_t retained = policy.top_k ? std::min(size_t(policy.top_k), ranked.count) : ranked.count;
            const double best = double(canonical_logit(uint32_t(ranked.entries[0] >> 32)));
            const auto weights = std::make_unique_for_overwrite<double[]>(retained);
            Sum sum;
            size_t positive = 0;
            for (; positive < retained; ++positive) {
                const double weight = relative_weight(double(canonical_logit(uint32_t(ranked.entries[positive] >> 32))), best, policy.temperature);
                if (weight == 0 || weight < policy.min_p) break;
                weights[positive] = weight;
                sum.add(weight);
            }
            if (positive == 0 || !std::isfinite(sum.value()) || sum.value() <= 0)
                throw FormatError("sampling normalization is not representable");
            if (policy.top_p < 1) {
                const double threshold = policy.top_p * sum.value();
                Sum cumulative;
                size_t prefix = positive;
                for (size_t i = 0; i < positive; ++i) {
                    cumulative.add(weights[i]);
                    if (cumulative.value() >= threshold) { prefix = i + 1; break; }
                }
                positive = prefix;
                sum = Sum();
                for (size_t i = 0; i < positive; ++i) sum.add(weights[i]);
            }
            const double denominator = sum.value();
            out.support.reserve(positive);
            out.support_probabilities.reserve(positive);
            for (size_t i = 0; i < positive; ++i) {
                const double probability = weights[i] / denominator;
                if (!(probability > 0)) continue;
                const uint32_t id = uint32_t(ranked.entries[i]);
                out.probabilities[id] = probability;
                out.support.push_back(id);
                out.support_probabilities.push_back(probability);
            }
            return out;
        }
    }
#ifdef TOKSPUR_PRIVATE_BOUNDED_TOPK
    if (!masked && policy.top_k && policy.top_k <= 64) {
        // The same heap selection as partial_sort, without materialising a vocabulary-sized index vector. Validation and all mass arithmetic remain unchanged. The worst retained token is the heap root.
        std::array<uint32_t, 64> selected;
        std::iota(selected.begin(), selected.begin() + ptrdiff_t(unmasked_retained), 0);
        const auto end = selected.begin() + ptrdiff_t(unmasked_retained);
        std::make_heap(selected.begin(), end, rank);
        for (size_t id = unmasked_retained; id < logits.size(); ++id) {
            if (!rank(uint32_t(id), selected.front())) continue;
            std::pop_heap(selected.begin(), end, rank);
            *(end - 1) = uint32_t(id);
            std::push_heap(selected.begin(), end, rank);
        }
        std::sort_heap(selected.begin(), end, rank);
        out.support.assign(selected.begin(), end);
    } else
#endif
    {
        if (masked) {
            out.support.reserve(logits.size());
            for (size_t id = 0; id < logits.size(); ++id) {
                if (mask.allows(uint32_t(id))) out.support.push_back(uint32_t(id));
            }
            if (out.support.empty()) {
                masked = false;
            }
        }
        if (!masked) {
            out.support.resize(logits.size());
            std::iota(out.support.begin(), out.support.end(), 0);
        }
        const size_t retained = policy.top_k ? std::min(size_t(policy.top_k), out.support.size()) : out.support.size();
        // The comparator totally orders distinct token IDs. When every token is
        // retained (no top_k, the OpenAI default), introsort gives the identical
        // order without a full heap sort, so every mode takes it. Leave mass
        // accumulation and normalization in that original order.
        if (retained == out.support.size())
            std::sort(out.support.begin(), out.support.end(), rank);
        else
            std::partial_sort(out.support.begin(), out.support.begin() + ptrdiff_t(retained), out.support.end(), rank);
        out.support.resize(retained);
        if (masked) maximum = out.support[0];
    }

    Sum sum;
    size_t positive = 0;
    for (const auto id : out.support) {
        const double weight = relative_weight(double(canon(logits[id])), double(canon(logits[maximum])), policy.temperature);
        if (weight == 0 || weight < policy.min_p) break;
        out.probabilities[id] = weight;
        out.support[positive++] = id;
        sum.add(weight);
    }
    out.support.resize(positive);
    // The maximum has weight exactly one, including at subnormal temperature.
    if (out.support.empty() || !std::isfinite(sum.value()) || sum.value() <= 0)
        throw FormatError("sampling normalization is not representable");

    size_t prefix = out.support.size();
    if (policy.top_p < 1) {
        const double threshold = policy.top_p * sum.value();
        Sum cumulative;
        for (size_t i = 0; i < out.support.size(); ++i) {
            cumulative.add(out.probabilities[out.support[i]]);
            if (cumulative.value() >= threshold) { prefix = i + 1; break; }
        }
        for (size_t i = prefix; i < out.support.size(); ++i) out.probabilities[out.support[i]] = 0;
        out.support.resize(prefix);
        sum = Sum();
        for (const auto id : out.support) sum.add(out.probabilities[id]);
    }
    const double denominator = sum.value();
    positive = 0;
    out.support_probabilities.reserve(out.support.size());
    for (const auto id : out.support) {
        out.probabilities[id] /= denominator;
        if (out.probabilities[id] > 0) {
            out.support[positive++] = id;
            out.support_probabilities.push_back(out.probabilities[id]);
        }
    }
    out.support.resize(positive);
    return out;
}

inline bool topk_beats(float va, uint32_t ida, float vb, uint32_t idb) noexcept {
    const float ca = canon_f32(va);
    const float cb = canon_f32(vb);
    return ca > cb || (ca == cb && ida < idb);
}

inline void topk_insert_checked_element(GpuLogitTopKRow& out, uint32_t& count, float raw, uint32_t col) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(raw);
    const uint32_t exp_bits = bits & 0x7f800000u;
    const uint32_t mant_bits = bits & 0x007fffffu;
    if (exp_bits == 0x7f800000u) {
        if (out.first_nonfinite_col == 0xffffffffu) out.first_nonfinite_col = col;
        return;
    }
    if (exp_bits == 0u && mant_bits != 0u) {
        if (out.first_subnormal_col == 0xffffffffu) out.first_subnormal_col = col;
    }
    if (count == gpu_logit_topk_capacity && !topk_beats(raw, col, out.logits[count - 1], out.ids[count - 1])) {
        return;
    }
    uint32_t pos = count < gpu_logit_topk_capacity ? count++ : (gpu_logit_topk_capacity - 1);
    while (pos > 0 && topk_beats(raw, col, out.logits[pos - 1], out.ids[pos - 1])) {
        out.logits[pos] = out.logits[pos - 1];
        out.ids[pos] = out.ids[pos - 1];
        --pos;
    }
    out.logits[pos] = raw;
    out.ids[pos] = col;
}

inline void topk_insert_clean_full(GpuLogitTopKRow& out, float raw, uint32_t col, float& threshold) noexcept {
    uint32_t pos = gpu_logit_topk_capacity - 1;
    while (pos > 0 && topk_beats(raw, col, out.logits[pos - 1], out.ids[pos - 1])) {
        out.logits[pos] = out.logits[pos - 1];
        out.ids[pos] = out.ids[pos - 1];
        --pos;
    }
    out.logits[pos] = raw;
    out.ids[pos] = col;
    threshold = canon_f32(out.logits[gpu_logit_topk_capacity - 1]);
}

} // namespace

namespace { thread_local bool use_prepared_sampling = false; }
void configure_prepared_sampling(bool enabled) noexcept { use_prepared_sampling = enabled; }
bool prepared_sampling() noexcept { return use_prepared_sampling; }

SamplingDistribution sampling_distribution_after_scan(std::span<const float> logits, SamplingPolicy policy, SamplingRowScan& scan, Utf8MaskView mask) {
    TOKSPUR_CARRIER_PHASE(sampling);
#ifdef TOKSPUR_FAST_CPU_SAMPLING
    if (policy.temperature == 0 || (policy.top_k > 0 && policy.top_k <= 64)) {
        validate_policy(policy);
        static_cast<void>(scan.consume(logits));
        return sampling_distribution(logits, policy, mask);
    }
#endif
    auto out = build(logits, policy, &scan, mask);
    return SamplingDistribution(logits.size(), std::move(out.probabilities), std::move(out.support), std::move(out.support_probabilities));
}

SamplingDistribution sampling_distribution(std::span<const float> logits, SamplingPolicy policy, Utf8MaskView mask) {
    TOKSPUR_CARRIER_PHASE(sampling);
#ifdef TOKSPUR_FAST_CPU_SAMPLING
    if (policy.temperature == 0 || (policy.top_k > 0 && policy.top_k <= 64)) {
        auto out = build_float_fast(logits, policy, mask);
        return SamplingDistribution(out.vocabulary, std::move(out.probabilities),
                                    std::move(out.support), std::move(out.support_probabilities));
    }
#endif
    auto out = build(logits, policy, nullptr, mask);
    return SamplingDistribution(logits.size(), std::move(out.probabilities), std::move(out.support), std::move(out.support_probabilities));
}

SamplingDistribution sampling_distribution(std::span<const double> logits, SamplingPolicy policy, Utf8MaskView mask) {
    TOKSPUR_CARRIER_PHASE(sampling);
    auto out = build(logits, policy, nullptr, mask);
    return SamplingDistribution(logits.size(), std::move(out.probabilities), std::move(out.support), std::move(out.support_probabilities));
}

bool sampling_topk_eligible(SamplingPolicy policy, size_t vocabulary) noexcept {
    if (!std::isfinite(policy.temperature) || policy.temperature < 0 ||
        policy.top_k > maximum_sampling_vocabulary ||
        !std::isfinite(policy.top_p) || policy.top_p <= 0 || policy.top_p > 1 ||
        !std::isfinite(policy.min_p) || policy.min_p < 0 || policy.min_p > 1)
        return false;
    if (vocabulary == 0 || vocabulary > maximum_sampling_vocabulary) return false;
    return policy.temperature == 0.0 ||
           (policy.top_k > 0 && policy.top_k <= gpu_logit_topk_capacity) ||
           vocabulary <= gpu_logit_topk_capacity;
}

GpuLogitTopKRow cpu_logit_topk_row_with_backend(std::span<const float> logits, CpuSimdBackend backend) {
    if (logits.empty() || logits.size() > maximum_sampling_vocabulary)
        throw FormatError("sampling vocabulary limit");

    CpuSimdBackend resolved = backend;
    if (resolved == CpuSimdBackend::auto_detect) {
        if (cpu_has_sme2()) resolved = CpuSimdBackend::sme2;
#if defined(__aarch64__)
        else resolved = CpuSimdBackend::neon;
#else
        else resolved = CpuSimdBackend::scalar;
#endif
    } else if (resolved == CpuSimdBackend::sme2 && !cpu_has_sme2()) {
        throw FormatError("SME2 backend requested on host without FEAT_SME2");
    }
#if !defined(__aarch64__)
    else if (resolved == CpuSimdBackend::neon) {
        throw FormatError("NEON backend requested on non-AArch64 host");
    }
#endif

    GpuLogitTopKRow out{};
    out.vocabulary = static_cast<uint32_t>(logits.size());
    out.first_nonfinite_col = 0xffffffffu;
    out.first_subnormal_col = 0xffffffffu;
    out.logits.fill(-std::numeric_limits<float>::infinity());

    uint32_t count = 0;
    size_t i = 0;
    if (resolved == CpuSimdBackend::scalar) {
        for (; i < logits.size(); ++i) {
            topk_insert_checked_element(out, count, logits[i], static_cast<uint32_t>(i));
        }
        out.count = count;
        return out;
    }

    for (; i < logits.size() && count < gpu_logit_topk_capacity; ++i) {
        topk_insert_checked_element(out, count, logits[i], static_cast<uint32_t>(i));
    }

    if (count == gpu_logit_topk_capacity && i + 64 <= logits.size()) {
#if defined(__aarch64__) && defined(__APPLE__)
        if (resolved == CpuSimdBackend::sme2) {
            i = sme2_topk_scan_blocks(logits.data(), i, logits.size(), out, count);
        } else
#endif
        {
            float threshold = canon_f32(out.logits[gpu_logit_topk_capacity - 1]);
            for (; i + 64 <= logits.size(); i += 64) {
                const float* ptr = logits.data() + i;
                uint32_t bad_flag = 0;
                float block_max = -std::numeric_limits<float>::infinity();
#if defined(__aarch64__)
                scan_block64_neon(ptr, bad_flag, block_max);
#else
                scan_block64_scalar(ptr, bad_flag, block_max);
#endif
                if (bad_flag) [[unlikely]] {
                    for (size_t j = 0; j < 64; ++j) {
                        topk_insert_checked_element(out, count, ptr[j], static_cast<uint32_t>(i + j));
                    }
                    threshold = canon_f32(out.logits[gpu_logit_topk_capacity - 1]);
                    continue;
                }
                if (canon_f32(block_max) > threshold) {
                    for (size_t j = 0; j < 64; ++j) {
                        const float raw = ptr[j];
                        if (canon_f32(raw) > threshold) {
                            topk_insert_clean_full(out, raw, static_cast<uint32_t>(i + j), threshold);
                        }
                    }
                }
            }
        }
    }

    for (; i < logits.size(); ++i) {
        topk_insert_checked_element(out, count, logits[i], static_cast<uint32_t>(i));
    }
    out.count = count;
    return out;
}

GpuLogitTopKRow cpu_logit_topk_row(std::span<const float> logits) {
    return cpu_logit_topk_row_with_backend(logits, CpuSimdBackend::auto_detect);
}

namespace {

struct TopKFilteredCandidates {
    std::array<uint32_t, gpu_logit_topk_capacity> ids{};
    std::array<float, gpu_logit_topk_capacity> logits{};
    size_t count = 0;
    bool complete = false;
};

TopKFilteredCandidates filter_validated_topk_row(const GpuLogitTopKRow& row, SamplingPolicy policy,
                                                 Utf8MaskView mask, bool shortlist_mode) {
    validate_policy(policy);
    if (row.vocabulary == 0 || row.vocabulary > maximum_sampling_vocabulary)
        throw FormatError("sampling vocabulary limit");
    if ((row.first_nonfinite_col != 0xffffffffu && row.first_nonfinite_col >= row.vocabulary) ||
        (row.first_subnormal_col != 0xffffffffu && row.first_subnormal_col >= row.vocabulary)) {
        throw FormatError("corrupted GPU top-k bad-logit index");
    }
    if (row.first_nonfinite_col != 0xffffffffu || row.first_subnormal_col != 0xffffffffu) {
        if (row.first_nonfinite_col <= row.first_subnormal_col)
            throw FormatError("nonfinite sampling logit");
        throw FormatError("subnormal sampling logit");
    }
    if (!sampling_topk_eligible(policy, row.vocabulary))
        throw FormatError("sampling policy requires full vocabulary logits");

    const uint32_t expected = std::min<uint32_t>(gpu_logit_topk_capacity, row.vocabulary);
    if (row.count != expected)
        throw FormatError("incomplete GPU top-k summary");
    for (uint32_t k = 0; k < expected; ++k) {
        const uint32_t id = row.ids[k];
        const float val = row.logits[k];
        if (id >= row.vocabulary || !std::isfinite(val) || std::fpclassify(val) == FP_SUBNORMAL)
            throw FormatError("invalid GPU top-k candidate entry");
        if (k > 0) {
            const float prev = canon_f32(row.logits[k - 1]);
            const float cur = canon_f32(val);
            const uint32_t prev_id = row.ids[k - 1];
            if (!(prev > cur || (prev == cur && prev_id < id)))
                throw FormatError("unsorted or duplicate GPU top-k candidate entry");
        }
    }

    TopKFilteredCandidates out{};
    if (policy.temperature == 0) {
        out.ids[0] = row.ids[0];
        out.logits[0] = row.logits[0];
        out.count = 1;
        out.complete = true;
        return out;
    }

    const size_t needed = policy.top_k ? std::min<size_t>(policy.top_k, row.vocabulary) : size_t(row.vocabulary);
    if (!mask.active()) {
        for (size_t k = 0; k < needed; ++k) {
            out.ids[k] = row.ids[k];
            out.logits[k] = row.logits[k];
        }
        out.count = needed;
        out.complete = true;
        return out;
    }

    for (uint32_t k = 0; k < expected && out.count < needed; ++k) {
        if (mask.allows(row.ids[k])) {
            out.ids[out.count] = row.ids[k];
            out.logits[out.count] = row.logits[k];
            ++out.count;
        }
    }
    if (out.count >= needed) {
        out.complete = true;
        return out;
    }
    if (row.vocabulary <= gpu_logit_topk_capacity || shortlist_mode) {
        if (out.count == 0) {
            for (size_t k = 0; k < needed; ++k) {
                out.ids[k] = row.ids[k];
                out.logits[k] = row.logits[k];
            }
            out.count = needed;
        }
        out.complete = true;
        return out;
    }
    out.complete = false;
    return out;
}

BuiltDistribution build_from_topk_candidates([[maybe_unused]] uint32_t vocabulary,
                                             const TopKFilteredCandidates& cands,
                                             SamplingPolicy policy) {
    if (policy.temperature == 0) {
        return BuiltDistribution{
#ifdef TOKSPUR_FAST_CPU_SAMPLING
            vocabulary,
#endif
            {}, {cands.ids[0]}, {1.0}};
    }

    std::array<uint32_t, gpu_logit_topk_capacity> ids{};
    std::array<double, gpu_logit_topk_capacity> probs{};
    const double max_logit = double(canon_f32(cands.logits[0]));

    Sum sum;
    size_t positive = 0;
    for (size_t k = 0; k < cands.count; ++k) {
        const double weight = relative_weight(double(canon_f32(cands.logits[k])), max_logit, policy.temperature);
        if (weight == 0 || weight < policy.min_p) break;
        ids[positive] = cands.ids[k];
        probs[positive] = weight;
        ++positive;
        sum.add(weight);
    }
    if (positive == 0 || !std::isfinite(sum.value()) || sum.value() <= 0)
        throw FormatError("sampling normalization is not representable");

    if (policy.top_p < 1) {
        const double threshold = policy.top_p * sum.value();
        Sum cumulative;
        size_t prefix = positive;
        for (size_t i = 0; i < positive; ++i) {
            cumulative.add(probs[i]);
            if (cumulative.value() >= threshold) {
                prefix = i + 1;
                break;
            }
        }
        positive = prefix;
        sum = Sum();
        for (size_t i = 0; i < positive; ++i) sum.add(probs[i]);
    }

    const double denominator = sum.value();
    std::vector<uint32_t> support;
    std::vector<double> support_probs;
    support.reserve(positive);
    support_probs.reserve(positive);
    for (size_t i = 0; i < positive; ++i) {
        const double p = probs[i] / denominator;
        if (p > 0) {
            support.push_back(ids[i]);
            support_probs.push_back(p);
        }
    }
    return BuiltDistribution{
#ifdef TOKSPUR_FAST_CPU_SAMPLING
        vocabulary,
#endif
        {}, std::move(support), std::move(support_probs)};
}

} // namespace

std::optional<SamplingDistribution> try_sampling_distribution_from_topk(const GpuLogitTopKRow& row,
                                                                        SamplingPolicy policy,
                                                                        Utf8MaskView mask) {
    TOKSPUR_CARRIER_PHASE(sampling);
    const auto cands = filter_validated_topk_row(row, policy, mask, /*shortlist_mode=*/false);
    if (!cands.complete) return std::nullopt;
    auto built = build_from_topk_candidates(row.vocabulary, cands, policy);
    return SamplingDistribution(row.vocabulary, std::move(built.probabilities),
                                std::move(built.support), std::move(built.support_probabilities));
}

SamplingDistribution sampling_distribution_from_topk(const GpuLogitTopKRow& row,
                                                     SamplingPolicy policy,
                                                     Utf8MaskView mask) {
    auto out = try_sampling_distribution_from_topk(row, policy, mask);
    if (!out) throw FormatError("UTF-8 masked GPU top-k requires full vocabulary fallback");
    return *std::move(out);
}

SamplingDistribution sampling_distribution_from_topk_shortlist(const GpuLogitTopKRow& row,
                                                               SamplingPolicy policy,
                                                               Utf8MaskView mask) {
    TOKSPUR_CARRIER_PHASE(sampling);
    const auto cands = filter_validated_topk_row(row, policy, mask, /*shortlist_mode=*/true);
    auto built = build_from_topk_candidates(row.vocabulary, cands, policy);
    return SamplingDistribution(row.vocabulary, std::move(built.probabilities),
                                std::move(built.support), std::move(built.support_probabilities));
}

std::span<const double> SamplingDistribution::probabilities() const {
#ifdef TOKSPUR_FAST_CPU_SAMPLING
    if (vocabulary_ && probabilities_.size() != vocabulary_) {
#else
    if (probabilities_.empty() && vocabulary_ != 0) {
#endif
        probabilities_.assign(vocabulary_, 0.0);
        for (size_t i = 0; i < support_.size(); ++i) {
            probabilities_[support_[i]] = support_probabilities_[i];
        }
    }
    return probabilities_;
}

double SamplingDistribution::probability(uint32_t token) const {
    if (token >= vocabulary_) throw FormatError("sampling token outside vocabulary");
#ifdef TOKSPUR_FAST_CPU_SAMPLING
    if (probabilities_.size() == vocabulary_) return probabilities_[token];
#else
    if (!probabilities_.empty()) return probabilities_[token];
#endif
    for (size_t i = 0; i < support_.size(); ++i) {
        if (support_[i] == token) return support_probabilities_[i];
    }
    return 0.0;
}

double SamplingRng::uniform() {
    if (words_ == std::numeric_limits<uint64_t>::max()) throw FormatError("sampling RNG counter exhausted");
    const uint64_t value = engine_();
    ++words_;
    return double(value >> 11) * 0x1p-53;
}

uint32_t sample_at(const SamplingDistribution& distribution, double unit) {
    if (distribution.vocabulary() == 0 || distribution.support().empty())
        throw FormatError("empty sampling distribution");
    if (!std::isfinite(unit) || unit < 0 || unit >= 1) throw FormatError("invalid sampling unit interval");
    Sum cumulative;
#ifdef TOKSPUR_FAST_CPU_SAMPLING
    const auto ids = distribution.support();
    const auto probs = distribution.support_probabilities();
    for (size_t i = 0; i < ids.size(); ++i) {
        cumulative.add(probs[i]);
        if (unit < cumulative.value()) return ids[i];
    }
    return ids.back();
#else
    for (const auto id : distribution.support()) {
        cumulative.add(distribution.probability(id));
        if (unit < cumulative.value()) return id;
    }
    return distribution.support().back();
#endif
}

uint32_t sample(const SamplingDistribution& distribution, SamplingRng& random) {
    if (distribution.vocabulary() == 0 || distribution.support().empty())
        throw FormatError("empty sampling distribution");
    if (distribution.deterministic()) return distribution.support()[0];
    auto next = random;
    const auto token = sample_at(distribution, next.uniform());
    random = std::move(next);
    return token;
}

} // namespace tokspur
