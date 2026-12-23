// DFlash2VerifyBudget adapts runtime/model/VerifyBudget.cpp from incoai/splash 1.4.0,
// commit 1482f6bbc2abf12375332725302019594150b6cb, under Apache-2.0.
// Tokspur supplies the graph, sampling and worker integration. See NOTICE and native/third_party/splash/.
#include "tokspur/context_length.hpp"
#include "tokspur/dflash2_drafter.hpp"
#include "tokspur/dflash2_checkpoint.hpp"
#include "tokspur/ane_drafter.hpp"

#include "tokspur/derived_pack.hpp"
#include "tokspur/expert_lanes.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/grouped_mm.hpp"
#include "tokspur/json.hpp"
#include "tokspur/numeric.hpp"
#include "tokspur/operator_checkpoints.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <ranges>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace tokspur {
namespace {

void require(bool condition, const char* message) {
    if (!condition) throw FormatError(message);
}

inline bool finite_bits(float v) noexcept {
    return (std::bit_cast<uint32_t>(v) & 0x7f800000u) != 0x7f800000u;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int v) : fd(v) {}
    ~ScopedFd() { if (fd >= 0) ::close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

struct SafetensorMmap {
    const std::byte* data = nullptr;
    size_t size = 0;
    explicit SafetensorMmap(const std::filesystem::path& path) {
        std::error_code ec;
        const auto resolved = std::filesystem::canonical(path, ec);
        require(!ec && !resolved.empty(), "cannot resolve DFlash2 safetensors path");
        ScopedFd fd(::open(resolved.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
        require(fd.fd >= 0, "cannot open DFlash2 safetensors file");
        struct stat st{};
        require(::fstat(fd.fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 16,
            "DFlash2 safetensors path is not a valid regular file");
        size = size_t(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd.fd, 0);
        require(p != MAP_FAILED, "cannot mmap DFlash2 safetensors file");
        data = static_cast<const std::byte*>(p);
    }
    ~SafetensorMmap() {
        if (data && size) ::munmap(const_cast<std::byte*>(data), size);
    }
    SafetensorMmap(const SafetensorMmap&) = delete;
    SafetensorMmap& operator=(const SafetensorMmap&) = delete;
};

void validate_policy(const SamplingPolicy& policy) {
    if (!std::isfinite(policy.temperature) || policy.temperature < 0 ||
        policy.top_k > maximum_sampling_vocabulary ||
        !std::isfinite(policy.top_p) || policy.top_p <= 0 || policy.top_p > 1 ||
        !std::isfinite(policy.min_p) || policy.min_p < 0 || policy.min_p > 1) {
        throw FormatError("invalid sampling policy");
    }
}

const Json& json_at(const Json& obj, std::string_view key) {
    const Json* found = obj.find(key);
    require(found != nullptr, "missing required JSON key in DFlash2 metadata");
    return *found;
}

double json_double(const Json& val) {
    const std::string s(val.number_lexeme());
    require(!s.empty(), "expected JSON number in DFlash2 metadata");
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    require(end == s.c_str() + s.size() && std::isfinite(d), "invalid JSON number in DFlash2 metadata");
    return d;
}

struct SafetensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = uint32_t(bits) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) noexcept {
    _Float16 h{};
    std::memcpy(&h, &bits, sizeof(uint16_t));
    return static_cast<float>(h);
}

void quantize_bf16_rows_to_q8_lanes(const uint16_t* src_bf16, uint32_t rows, uint32_t cols, std::span<std::byte> dst_packed) {
    (void)f32_to_f16_bits;
    (void)f16_bits_to_f32;
    require(cols >= 32 && cols % 32 == 0, "DFlash2 Q8_0 columns must be a multiple of 32");
    const auto layout = lanes::row_layout(8, cols);
    require(dst_packed.size() == uint64_t(rows) * layout.row_bytes, "DFlash2 Q8_0 packed byte mismatch");
    const uint32_t hw = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    const uint32_t workers = rows >= 256u ? std::min<uint32_t>(hw, (rows + 63u) / 64u) : 1u;

    std::atomic<uint32_t> next_row{0};
    std::exception_ptr failure;
    std::mutex fail_mu;

    auto worker = [&]() {
        try {
            while (true) {
                const uint32_t r_begin = next_row.fetch_add(32u, std::memory_order_relaxed);
                if (r_begin >= rows) break;
                const uint32_t r_end = std::min(rows, r_begin + 32u);
                const uint32_t chunk_rows = r_end - r_begin;
                quantize_bf16_rows_to_q8_lanes_chunk(
                    src_bf16 + uint64_t(r_begin) * cols,
                    chunk_rows,
                    cols,
                    dst_packed.subspan(uint64_t(r_begin) * layout.row_bytes, uint64_t(chunk_rows) * layout.row_bytes));
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(fail_mu);
            if (!failure) failure = std::current_exception();
        }
    };

    if (workers <= 1u) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(workers);
        for (uint32_t w = 0; w < workers; ++w) pool.emplace_back(worker);
        for (auto& t : pool) t.join();
    }
    if (failure) std::rethrow_exception(failure);
}

std::string read_small_text_file(const std::filesystem::path& path, size_t max_bytes) {
    std::error_code ec;
    const auto resolved = std::filesystem::canonical(path, ec);
    require(!ec && !resolved.empty(), "cannot resolve DFlash2 config.json path");
    ScopedFd fd(::open(resolved.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    require(fd.fd >= 0, "cannot open DFlash2 config.json");
    struct stat st{};
    require(::fstat(fd.fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 && size_t(st.st_size) <= max_bytes,
        "invalid DFlash2 config.json file");
    std::string text(size_t(st.st_size), '\0');
    size_t got_total = 0;
    while (got_total < text.size()) {
        const ssize_t got = ::read(fd.fd, text.data() + got_total, text.size() - got_total);
        if (got < 0 && errno == EINTR) continue;
        require(got > 0, "cannot read DFlash2 config.json");
        got_total += size_t(got);
    }
    return text;
}

inline double horizon_temperature(uint32_t pos, double base_temp) noexcept {
    if (base_temp <= 0.0) return 0.0;
    static constexpr std::array<double, 15> kMultipliers{
        1.03, 0.98, 0.94, 0.90, 0.86, 0.82, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78
    };
    const double mult = pos < kMultipliers.size() ? kMultipliers[pos] : 0.78;
    return base_temp * mult;
}

inline double horizon_top_p(uint32_t pos, double policy_top_p) noexcept {
    static constexpr std::array<double, 15> kTopP{
        0.985, 0.96, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95
    };
    const double cap = pos < kTopP.size() ? kTopP[pos] : 0.95;
    return policy_top_p < 1.0 ? std::max(policy_top_p, cap) : cap;
}

inline float selector_controller_confidence(std::span<const float, 16> scores, float best_score,
                                            DFlash2ProposalSchedule schedule) noexcept {
    const double tau = (schedule == DFlash2ProposalSchedule::horizon) ? 0.85 : 1.0;
    double mass = 0.0;
    for (uint32_t i = 0; i < 16u; ++i) {
        mass += std::exp(double(scores[i] - best_score) / tau);
    }
    return mass > 0.0 ? float(1.0 / mass) : 0.0f;
}

SampledSparseLaw build_selector_law(uint32_t vocab_size, std::span<const uint32_t, 16> cands,
                                    std::span<const float, 16> scores, const SamplingPolicy& policy,
                                    DFlash2ProposalSchedule schedule = DFlash2ProposalSchedule::stock,
                                    Utf8MaskView mask = {}) {
    validate_policy(policy);
    const auto canon = [](float v) -> float { return v == 0.0f ? 0.0f : v; };
    for (size_t i = 0; i < 16; ++i) {
        require(cands[i] < vocab_size, "DFlash2 selector candidate exceeds vocabulary");
        require(std::isfinite(scores[i]), "DFlash2 selector produced nonfinite score");
    }
    std::array<uint32_t, 16> order{};
    for (uint32_t i = 0; i < 16; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const float sa = canon(scores[a]);
        const float sb = canon(scores[b]);
        return sa > sb || (sa == sb && cands[a] < cands[b]);
    });
    for (size_t i = 1; i < 16; ++i) {
        require(cands[order[i]] != cands[order[i - 1]], "DFlash2 selector emitted duplicate candidate");
    }

    if (policy.temperature == 0.0) {
        const uint32_t best = cands[order[0]];
        const uint64_t unit = sampled_path_grid_size;
        return SampledSparseLaw::from_grid_units(vocab_size, std::span(&best, 1), std::span(&unit, 1));
    }

    std::array<uint32_t, 16> active_order = order;
    size_t active_n = 16;
    if (mask.active()) {
        size_t valid_n = 0;
        for (size_t i = 0; i < 16; ++i) {
            const uint32_t idx = order[i];
            if (mask.allows(cands[idx])) {
                active_order[valid_n++] = idx;
            }
        }
        if (valid_n > 0) {
            active_n = valid_n;
        }
    }

    const double max_s = double(canon(scores[active_order[0]]));
    std::array<uint32_t, 16> ids{};
    std::array<double, 16> weights{};
    double sum = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < active_n; ++i) {
        const uint32_t idx = active_order[i];
        const double w = (idx == active_order[0]) ? 1.0 : std::exp((double(canon(scores[idx])) - max_s) / policy.temperature);
        if (!(w > 0.0) || (schedule == DFlash2ProposalSchedule::horizon && policy.min_p > 0.0 && i > 0 && w < policy.min_p)) continue;
        ids[count] = cands[idx];
        weights[count] = w;
        sum += w;
        ++count;
    }
    require(count > 0 && std::isfinite(sum) && sum > 0.0, "DFlash2 selector weight normalisation failed");
    if (schedule == DFlash2ProposalSchedule::horizon && policy.top_p < 1.0) {
        const double cutoff = policy.top_p * sum;
        double csum = 0.0;
        size_t keep = count;
        for (size_t i = 0; i < count; ++i) {
            csum += weights[i];
            if (csum >= cutoff) {
                keep = i + 1;
                break;
            }
        }
        count = keep;
        sum = 0.0;
        for (size_t i = 0; i < count; ++i) sum += weights[i];
        require(count > 0 && std::isfinite(sum) && sum > 0.0, "DFlash2 selector nucleus normalisation failed");
    }

    std::array<uint32_t, 16> final_ids{};
    std::array<uint64_t, 16> units{};
    size_t out_n = 0;
    double cumulative_prob = 0.0;
    uint64_t prev_end = 0;
    for (size_t i = 0; i < count; ++i) {
        const double p = weights[i] / sum;
        cumulative_prob += p;
        const uint64_t end = (i + 1 == count)
            ? sampled_path_grid_size
            : std::min<uint64_t>(sampled_path_grid_size, uint64_t(std::llround(std::min(1.0, cumulative_prob) * double(sampled_path_grid_size))));
        if (end > prev_end) {
            final_ids[out_n] = ids[i];
            units[out_n] = end - prev_end;
            prev_end = end;
            ++out_n;
        }
    }
    if (out_n == 0) {
        final_ids[0] = ids[0];
        units[0] = sampled_path_grid_size;
        out_n = 1;
    } else if (prev_end < sampled_path_grid_size) {
        units[out_n - 1] += (sampled_path_grid_size - prev_end);
    }
    return SampledSparseLaw::from_grid_units(vocab_size, std::span(final_ids).first(out_n), std::span(units).first(out_n));
}

DFlash2SelectorProposals dflash2_selector_proposals_strided(std::span<const std::byte> selector_out, uint64_t max_pos,
    uint32_t count, uint32_t vocabulary, uint32_t base_position, uint32_t anchor_id, const SamplingPolicy& policy,
    const SamplingRng& after_anchor, DFlash2ProposalSchedule schedule, Utf8MaskView mask_after_anchor) {
    require(uint32_t(schedule) <= 1u, "unsupported DFlash2 proposal schedule");
    require((max_pos == 7ull || max_pos == 15ull) && count >= 1u && count <= max_pos && anchor_id < vocabulary &&
        selector_out.size() == max_pos * 16ull * (sizeof(uint32_t) + sizeof(float)) + max_pos * 256ull * sizeof(float),
        "DFlash2 selector result geometry mismatch");
    const auto* candidates = reinterpret_cast<const uint32_t*>(selector_out.data());
    const auto* unary = reinterpret_cast<const float*>(selector_out.data() + max_pos * 16ull * sizeof(uint32_t));
    const auto* tables = reinterpret_cast<const float*>(selector_out.data() + max_pos * 16ull * (sizeof(uint32_t) + sizeof(float)));
    for (uint32_t i = 0; i < count * 16u; ++i) {
        require(finite_bits(unary[i]), "nonfinite DFlash2 selector unary score");
    }
    for (uint32_t i = 0; i < count * 16u * 16u; ++i) {
        require(finite_bits(tables[i]), "nonfinite DFlash2 selector edge score");
    }

    DFlash2SelectorProposals out{};
    SamplingRng trial_rng = after_anchor;
    uint32_t pred_idx = 0;
    uint32_t prev_token = anchor_id;
    Utf8MaskView cur_mask = mask_after_anchor;
    for (uint32_t pos = 0; pos < count; ++pos) {
        std::array<uint32_t, 16> cands{};
        std::array<float, 16> scores{};
        const uint32_t* pos_cands = candidates + pos * 16u;
        const float* pos_unary = unary + pos * 16u;
        const float* pos_edges = tables + (pos * 16u + pred_idx) * 16u;
        float best_score = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < 16u; ++i) {
            cands[i] = pos_cands[i];
            scores[i] = pos_unary[i] + pos_edges[i];
            require(finite_bits(scores[i]), "nonfinite DFlash2 candidate score");
            best_score = std::max(best_score, scores[i]);
        }
        out.confidences[pos] = selector_controller_confidence(scores, best_score, schedule);

        SamplingPolicy pos_policy = policy;
        if (schedule == DFlash2ProposalSchedule::horizon && policy.temperature > 0.0) {
            pos_policy.temperature = horizon_temperature(pos, policy.temperature);
            pos_policy.top_p = horizon_top_p(pos, policy.top_p);
        }
        auto law = build_selector_law(vocabulary, cands, scores, pos_policy, schedule, cur_mask);
        const uint64_t ticket = law.deterministic() ? 0ull : uint64_t(std::ldexp(trial_rng.uniform(), 53));
        const uint32_t selected = law.sample_at(ticket);

        uint32_t next_pred_idx = 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            if (cands[i] == selected) {
                next_pred_idx = i;
                break;
            }
        }
        require(next_pred_idx < 16u, "DFlash2 selected token missing from candidate support");

        out.proposals[pos] = SampledProposalRow{base_position + 1u + pos, prev_token, selected, std::move(law)};
        prev_token = selected;
        pred_idx = next_pred_idx;
        if (cur_mask.active()) {
            cur_mask.state = cur_mask.mask->advance_committed(cur_mask.state, selected);
        }
    }
    out.random_after = std::move(trial_rng);
    return out;
}

} // namespace

DFlash2SelectorProposals dflash2_selector_proposals(std::span<const std::byte> selector_out, uint32_t count,
    uint32_t vocabulary, uint32_t base_position, uint32_t anchor_id, const SamplingPolicy& policy, const SamplingRng& after_anchor,
    DFlash2ProposalSchedule schedule, Utf8MaskView mask_after_anchor) {
    const uint64_t max_pos = count <= 7u ? 7ull : 15ull;
    return dflash2_selector_proposals_strided(
        selector_out, max_pos, count, vocabulary, base_position, anchor_id, policy, after_anchor, schedule, mask_after_anchor);
}

std::array<float, 15> dflash2_selector_pre_draw_confidences(std::span<const std::byte> selector_out, uint32_t count,
    uint32_t vocabulary, uint32_t anchor_id, const SamplingPolicy& policy, DFlash2ProposalSchedule schedule,
    Utf8MaskView mask_after_anchor) {
    require(uint32_t(schedule) <= 1u, "unsupported DFlash2 proposal schedule");
    validate_policy(policy);
    const uint64_t max_pos = count <= 7u ? 7ull : 15ull;
    require(count >= 1u && count <= 15u && anchor_id < vocabulary &&
        selector_out.size() == max_pos * 16ull * (sizeof(uint32_t) + sizeof(float)) + max_pos * 256ull * sizeof(float),
        "DFlash2 selector result geometry mismatch");
    const auto* candidates = reinterpret_cast<const uint32_t*>(selector_out.data());
    const auto* unary = reinterpret_cast<const float*>(selector_out.data() + max_pos * 16ull * sizeof(uint32_t));
    const auto* tables = reinterpret_cast<const float*>(selector_out.data() + max_pos * 16ull * (sizeof(uint32_t) + sizeof(float)));
    for (uint32_t i = 0; i < count * 16u; ++i) {
        require(finite_bits(unary[i]), "nonfinite DFlash2 selector unary score");
    }
    for (uint32_t i = 0; i < count * 16u * 16u; ++i) {
        require(finite_bits(tables[i]), "nonfinite DFlash2 selector edge score");
    }

    const bool use_utf8 = policy.temperature > 0.0 && mask_after_anchor.active();
    const uint32_t state_slots = use_utf8 ? kUtf8StateCount : 1u;
    std::array<float, 15> confidences{};
    std::array<std::array<double, kUtf8StateCount>, 16> pred_mass{};
    pred_mass[0][use_utf8 ? mask_after_anchor.state : 0u] = 1.0;

    for (uint32_t pos = 0; pos < count; ++pos) {
        std::array<uint32_t, 16> cands{};
        const uint32_t* pos_cands = candidates + pos * 16u;
        const float* pos_unary = unary + pos * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            cands[i] = pos_cands[i];
            require(cands[i] < vocabulary, "DFlash2 selector candidate exceeds vocabulary");
        }
        {
            std::array<uint32_t, 16> sorted_cands = cands;
            std::sort(sorted_cands.begin(), sorted_cands.end());
            for (uint32_t i = 1; i < 16u; ++i) {
                require(sorted_cands[i] != sorted_cands[i - 1u], "DFlash2 selector emitted duplicate candidate");
            }
        }

        SamplingPolicy pos_policy = policy;
        if (schedule == DFlash2ProposalSchedule::horizon && policy.temperature > 0.0) {
            pos_policy.temperature = horizon_temperature(pos, policy.temperature);
            pos_policy.top_p = horizon_top_p(pos, policy.top_p);
        }

        const uint32_t max_pred = (pos == 0u) ? 1u : 16u;
        double expected_conf = 0.0;
        std::array<std::array<double, kUtf8StateCount>, 16> next_pred_mass{};
        for (uint32_t pred_idx = 0; pred_idx < max_pred; ++pred_idx) {
            std::array<float, 16> scores{};
            const float* pos_edges = tables + (pos * 16u + pred_idx) * 16u;
            float best_score = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0; i < 16u; ++i) {
                scores[i] = pos_unary[i] + pos_edges[i];
                require(finite_bits(scores[i]), "nonfinite DFlash2 candidate score");
                best_score = std::max(best_score, scores[i]);
            }
            const double conf = double(selector_controller_confidence(scores, best_score, schedule));
            for (uint32_t s = 0; s < state_slots; ++s) {
                const double mass = pred_mass[pred_idx][s];
                if (!(mass > 0.0)) continue;
                expected_conf += mass * conf;
                if (pos + 1u < count) {
                    const Utf8MaskView step_mask = use_utf8
                        ? Utf8MaskView{mask_after_anchor.mask, static_cast<uint8_t>(s)}
                        : Utf8MaskView{};
                    const auto law = build_selector_law(vocabulary, cands, scores, pos_policy, schedule, step_mask);
                    const auto ids = law.identifiers();
                    const auto units = law.mass_units();
                    for (uint32_t b = 0; b < law.size(); ++b) {
                        const uint32_t tok = ids[b];
                        uint32_t next_idx = 16u;
                        for (uint32_t i = 0; i < 16u; ++i) {
                            if (cands[i] == tok) {
                                next_idx = i;
                                break;
                            }
                        }
                        require(next_idx < 16u, "DFlash2 selected token missing from candidate support");
                        const uint8_t next_s = use_utf8
                            ? mask_after_anchor.mask->advance_committed(static_cast<uint8_t>(s), tok)
                            : 0u;
                        next_pred_mass[next_idx][next_s] += mass * std::ldexp(double(units[b]), -53);
                    }
                }
            }
        }
        confidences[pos] = float(std::clamp(expected_conf, 0.0, 1.0));
        pred_mass = next_pred_mass;
    }
    return confidences;
}

uint32_t dflash2_choose_verify_rows(std::span<const float, 15> confidences,
    const DFlash2VerifyBudget& verify_budget, const DFlash2VerifyRowSelectionOptions& options,
    const DFlash2MeasuredBudget& measured_budget) {
    require(options.evaluated_proposals >= 1u && options.evaluated_proposals <= 15u,
        "DFlash2 verify row selection proposal count out of bounds");
    const uint32_t cap_rows = std::clamp(options.max_verify_rows, 1u, 1u + options.evaluated_proposals);
    const std::span<const float, DFlash2VerifyBudget::kPositions> first7_conf(
        confidences.data(), DFlash2VerifyBudget::kPositions);
    uint32_t verify_rows = cap_rows;
    if (measured_budget) {
        const uint32_t measured_cap = std::min(cap_rows, 8u);
        verify_rows = measured_budget(options.base_position, first7_conf, measured_cap);
        require(verify_rows >= 1u && verify_rows <= measured_cap,
            "DFlash2 measured budget selected out-of-bounds row count");
    } else if (options.adaptive_budget || options.qwen4_adaptive) {
        if (cap_rows <= 8u) {
            verify_rows = verify_budget.choose_verify_rows(first7_conf, cap_rows);
            if (options.qwen4_adaptive && verify_rows >= 3u && verify_rows < cap_rows && first7_conf[0] >= 0.90f) {
                float min_bridge = 1.0f;
                for (uint32_t pos = verify_rows - 1u; pos + 1u < cap_rows; ++pos) {
                    min_bridge = std::min(min_bridge, first7_conf[pos]);
                    if (min_bridge < 0.25f) break;
                    if (first7_conf[pos] >= 0.90f) {
                        verify_rows = pos + 2u;
                    }
                }
            }
        } else {
            const uint32_t base8 = verify_budget.choose_verify_rows(first7_conf, 8u);
            if (base8 < 7u && !verify_budget.explores()) {
                verify_rows = base8;
            } else if (verify_budget.explores()) {
                verify_rows = cap_rows;
            } else {
                const auto row_costs = verify_budget.costs();
                const auto& acc = verify_budget.acceptance();
                const float tail_intercept = std::max(acc.intercepts[DFlash2VerifyBudget::kPositions - 1u], -0.45f);
                double survival = 1.0;
                double expected_tokens = 1.0;
                double best_efficiency = expected_tokens / std::max(double(row_costs[1]), 1.0e-9);
                uint32_t best_rows = 1u;
                for (uint32_t pos = 0; pos + 1u < cap_rows; ++pos) {
                    const double q = std::clamp(double(confidences[pos]), 1.0e-6, 1.0 - 1.0e-6);
                    const double intercept = pos < DFlash2VerifyBudget::kPositions
                        ? double(acc.intercepts[pos])
                        : double(tail_intercept);
                    const double z = double(acc.slope) * std::log(q / (1.0 - q)) + intercept;
                    const double p_prior = 1.0 / (1.0 + std::exp(-z));
                    const double p = std::max(p_prior, q);
                    survival *= p;
                    expected_tokens += survival;
                    const uint32_t rows = pos + 2u;
                    const double row_cost = rows <= 8u
                        ? double(row_costs[rows])
                        : double(row_costs[8]) * (1.0 + 0.022 * double(rows - 8u));
                    const double efficiency = expected_tokens / std::max(row_cost, 1.0e-9);
                    if (efficiency > best_efficiency) {
                        best_efficiency = efficiency;
                        best_rows = rows;
                    }
                }
                verify_rows = best_rows;
            }
        }
    }
    require(verify_rows >= 1u && verify_rows <= cap_rows, "DFlash2 verify budget selected out-of-bounds row count");
    return verify_rows;
}

DFlash2AdaptiveSelectorProposals dflash2_adaptive_selector_proposals(
    std::span<const std::byte> selector_out, uint32_t evaluated_count, uint32_t vocabulary,
    uint32_t base_position, uint32_t anchor_id, const SamplingPolicy& policy, const SamplingRng& after_anchor,
    const DFlash2VerifyBudget& verify_budget, const DFlash2VerifyRowSelectionOptions& selection_options,
    const DFlash2MeasuredBudget& measured_budget, DFlash2ProposalSchedule schedule,
    Utf8MaskView mask_after_anchor) {
    validate_policy(policy);
    auto opts = selection_options;
    opts.base_position = base_position;
    opts.evaluated_proposals = evaluated_count;
    if (policy.temperature == 0.0) {
        auto drawn = dflash2_selector_proposals(
            selector_out, evaluated_count, vocabulary, base_position, anchor_id, policy, after_anchor, schedule);
        const uint32_t verify_rows = dflash2_choose_verify_rows(drawn.confidences, verify_budget, opts, measured_budget);
        DFlash2AdaptiveSelectorProposals out{};
        out.proposals = std::move(drawn.proposals);
        out.confidences = drawn.confidences;
        out.count = verify_rows - 1u;
        out.random_after = std::move(drawn.random_after);
        return out;
    }

    // Choose verification width causally from RNG-free pre-draw confidences before consuming any proposal entropy.
    const auto pre_conf = dflash2_selector_pre_draw_confidences(
        selector_out, evaluated_count, vocabulary, anchor_id, policy, schedule, mask_after_anchor);
    const uint32_t verify_rows = dflash2_choose_verify_rows(pre_conf, verify_budget, opts, measured_budget);
    const uint32_t active_k = verify_rows - 1u;
    DFlash2AdaptiveSelectorProposals out{};
    out.confidences = pre_conf;
    out.count = active_k;
    if (active_k == 0u) {
        out.random_after = after_anchor;
        return out;
    }
    const uint64_t max_pos = evaluated_count <= 7u ? 7ull : 15ull;
    auto drawn = dflash2_selector_proposals_strided(
        selector_out, max_pos, active_k, vocabulary, base_position, anchor_id, policy, after_anchor, schedule, mask_after_anchor);
    out.proposals = std::move(drawn.proposals);
    out.random_after = std::move(drawn.random_after);
    return out;
}

// Prefill uses the original committed projections. The second ring is
// private until every position in the inherited window has been submitted.
struct DFlash2Drafter::PrefillPoint {
    struct Ring { GpuView key{}, value{}; };
    std::array<Ring, 5> layers{};
    std::array<uint32_t, kMaxSlidingWindow> tags{};
    DFlash2ControllerState controller{};
    uint64_t charge = 0;
    // A marker precedes the header (cut < end). Complete snapshots end at their cut.
    uint32_t cut = 0, end = 0;
    bool sealed = false;

    static constexpr uint64_t host_bytes() {
        return sizeof(PrefillPoint) + uint64_t(DFlash2VerifyBudget::kLabels) * sizeof(DFlash2VerifyBudget::Label);
    }
    bool recording() const noexcept { return cut && !sealed; }
    void record(uint32_t start, uint32_t rows) noexcept {
        for (uint32_t i = 0; i < rows; ++i) tags[(start + i) % kMaxSlidingWindow] = start + i;
    }
    bool complete_window() const noexcept {
        const uint32_t first = cut - std::min(cut, kMaxSlidingWindow);
        for (uint32_t p = first; p < cut; ++p)
            if (tags[p % kMaxSlidingWindow] != p) return false;
        return true;
    }
    void seal(uint32_t position) {
        if (position < cut) return;
        require(complete_window(), "incomplete DFlash2 prefill window");
        sealed = true;
    }
};

// The active slot lives in the drafter. Every other slot owns an independent
// pair of rings, including a possibly incomplete prompt snapshot. All Metal
// allocations stay registered in owned_views_ regardless of the active slot.
struct DFlash2Drafter::LiveLanes {
    struct Lane {
        std::array<PrefillPoint::Ring, 5> layers{};
        std::array<uint32_t, kMaxSlidingWindow> tags{};
        DFlash2ControllerState controller{};
        DFlash2ContextStage pending;
        std::unique_ptr<PrefillPoint> point;
        uint32_t position = 0;
    };
    static constexpr uint32_t max_count = 4;
    std::array<std::unique_ptr<Lane>, max_count> inactive{};
    // Indexed by logical slot. The active ring and pre-header point swap
    // on selection, while each latest snapshot stays at its fixed index.
    std::array<std::unique_ptr<PrefillPoint>, max_count> latest{};
    // Never swapped. This sealed snapshot survives reuse of every lane.
    PrefillPoint page;
    uint32_t count = 0, active = 0;
    uint64_t charge = 0;

    static constexpr size_t extra_views(uint32_t count, uint32_t layers, bool deferred) {
        return (count - 1) * (4u * layers + uint32_t(deferred)) + (count + 1) * 2u * layers;
    }

    static constexpr uint64_t host_bytes(uint32_t count, size_t views) {
        constexpr auto labels = uint64_t(DFlash2VerifyBudget::kLabels) * sizeof(DFlash2VerifyBudget::Label);
        // sizeof(LiveLanes) includes the inline page, but not its label buffer.
        return sizeof(LiveLanes) + labels + uint64_t(count - 1) * (sizeof(Lane) + labels + PrefillPoint::host_bytes())
            + uint64_t(count) * PrefillPoint::host_bytes() + views * sizeof(GpuView);
    }
};

void DFlash2ContextStage::prepare(GpuView storage, uint32_t width, uint32_t max_rows, DFlash2TapDtype tap_dtype) {
    require(!storage_.owner && storage.owner && width && width <= 16u * 2560u &&
        (max_rows == 8u || max_rows == 16u) && uint32_t(tap_dtype) <= 1u &&
        storage.bytes == uint64_t(max_rows) * width * dflash2_tap_element_bytes(tap_dtype),
        "DFlash2 pending context storage bound");
    storage_ = storage;
    width_ = width;
    max_rows_ = max_rows;
    tap_dtype_ = tap_dtype;
}

void DFlash2ContextStage::stage(MetalGraph& gpu, GpuView source, uint32_t rows, uint32_t start) {
    require(storage_.owner && !rows_ && rows && rows <= max_rows_ && start <= UINT32_MAX - rows, "DFlash2 pending context stage bound or undrained rows");
    const auto elem_bytes = dflash2_tap_element_bytes(tap_dtype_);
    const auto bytes = uint64_t(rows) * width_ * elem_bytes;
    const auto input = gpu.slice(source, 0, bytes);
    if (tap_dtype_ == DFlash2TapDtype::bf16) {
        const auto* raw = reinterpret_cast<const uint16_t*>(gpu.host_floats(input));
        const uint64_t elems = uint64_t(rows) * width_;
        for (uint64_t i = 0; i < elems; ++i) {
            require((raw[i] & 0x7f80u) != 0x7f80u, "nonfinite DFlash2 BF16 pending target context");
        }
    } else {
        const auto values = std::span(gpu.host_floats(input), uint64_t(rows) * width_);
        for (const auto value : values) require(finite_bits(value), "nonfinite DFlash2 pending target context");
    }
    const GraphCopy copy{input, gpu.slice(storage_, 0, bytes)};
    gpu.copy(std::span(&copy, 1));
    rows_ = rows;
    start_ = start;
}

void DFlash2ContextStage::truncate(uint32_t position) noexcept {
    if (!rows_ || position <= start_) clear();
    else rows_ = std::min(rows_, position - start_);
}

DFlash2Drafter::DFlash2Drafter(MetalGraph& gpu, const std::filesystem::path& directory,
                               GpuView borrowed_output_weight, uint32_t known_token_capacity,
                               const EmbedFn& embed_token, const DFlash2Options& options)
    : DFlash2Drafter(gpu, directory, borrowed_output_weight, known_token_capacity, embed_token,
                     options.precision, options.defer_context, options.bind_checkpoint_identity,
                     options.max_context, options.tap_dtype, options.proposal_schedule, options.ane_mode) {}

DFlash2Drafter::DFlash2Drafter(MetalGraph& gpu, const std::filesystem::path& directory,
                               GpuView borrowed_output_weight, uint32_t known_token_capacity,
                               const EmbedFn& embed_token, DFlash2Precision precision, bool defer_context,
                               bool bind_checkpoint_identity, uint32_t max_context,
                               DFlash2TapDtype tap_dtype, DFlash2ProposalSchedule proposal_schedule,
                               DFlash2AneMode ane_mode)
    : precision_(precision), tap_dtype_(tap_dtype), proposal_schedule_(proposal_schedule),
      ane_mode_(ane_mode), defer_context_(defer_context), gpu_(gpu),
      borrowed_output_weight_(borrowed_output_weight), max_context_(max_context) {
    invalidate_all_ring_slots();
    try {
        require(precision == DFlash2Precision::q8_0 || precision == DFlash2Precision::bf16, "unsupported DFlash2 precision");
        require(uint32_t(tap_dtype) <= 1u, "unsupported DFlash2 tap_dtype");
        require(uint32_t(proposal_schedule) <= 1u, "unsupported DFlash2 proposal_schedule");
        require(uint32_t(ane_mode) <= 2u, "unsupported DFlash2 ANE mode");
        require(tap_dtype == DFlash2TapDtype::fp32 || precision == DFlash2Precision::q8_0,
            "BF16 DFlash2 tap staging requires q8_0 DFlash2 dense precision");
        require(is_supported_context_length(max_context_), "unsupported DFlash2 context limit");
        require(borrowed_output_weight_.bytes > 0, "DFlash2 requires borrowed target output weight");
        require(bool(embed_token), "DFlash2 requires target embedding callback");
        const auto cfg_text = read_small_text_file(directory / "config.json", 1024 * 1024);
        checkpoint_sha256_ = derived_pack::hash(cfg_text);
        const auto cfg = parse_json(cfg_text, {1024 * 1024, 16384, 16});

        const auto* archs = cfg.find("architectures");
        require(archs && archs->kind() == Json::Kind::array && archs->array().size() == 1 &&
            archs->array()[0].string() == "DFlash2DraftModel", "unsupported DFlash2 architecture");
        const bool causal = json_at(cfg, "is_causal").boolean();
        causal_ = causal;
        require(!json_at(cfg, "attention_bias").boolean(), "DFlash2 requires unbiased attention");
        require(json_at(cfg, "hidden_act").string() == "silu", "DFlash2 requires silu MLP activation");

        hidden_size_ = uint32_t(json_at(cfg, "hidden_size").unsigned_integer());
        intermediate_size_ = uint32_t(json_at(cfg, "intermediate_size").unsigned_integer());
        num_layers_ = uint32_t(json_at(cfg, "num_hidden_layers").unsigned_integer());
        q_heads_ = uint32_t(json_at(cfg, "num_attention_heads").unsigned_integer());
        kv_heads_ = uint32_t(json_at(cfg, "num_key_value_heads").unsigned_integer());
        head_dim_ = uint32_t(json_at(cfg, "head_dim").unsigned_integer());
        sliding_window_ = uint32_t(json_at(cfg, "sliding_window").unsigned_integer());
        vocab_size_ = uint32_t(json_at(cfg, "vocab_size").unsigned_integer());
        rms_eps_ = float(json_double(json_at(cfg, "rms_norm_eps")));
        rope_theta_ = float(json_double(json_at(json_at(cfg, "rope_parameters"), "rope_theta")));

        const auto& df = json_at(cfg, "dflash_config");
        const uint64_t block_size_cfg = json_at(df, "block_size").unsigned_integer();
        require((block_size_cfg == 8 || block_size_cfg == 16) &&
            json_at(df, "conv_group_size").unsigned_integer() == 16 &&
            json_at(df, "conv_kernel_size").unsigned_integer() == 2 &&
            json_at(df, "selector_rank").unsigned_integer() == 256 &&
            json_at(df, "selector_top_k").unsigned_integer() == 16,
            "DFlash2 block/conv/selector config mismatch");
        checkpoint_block_size_ = uint32_t(block_size_cfg);
        mask_token_id_ = uint32_t(json_at(df, "mask_token_id").unsigned_integer());
        selector_rank_ = 256;
        selector_top_k_ = 16;

        const auto& layer_ids = json_at(df, "target_layer_ids").array();
        require(layer_ids.size() == 5, "DFlash2 requires 5 target_layer_ids");
        target_layer_ids_.reserve(layer_ids.size());
        for (const auto& item : layer_ids) {
            const uint32_t lid = uint32_t(item.unsigned_integer());
            require(lid < 48 && (target_layer_ids_.empty() || lid > target_layer_ids_.back()),
                "DFlash2 target_layer_ids must be strictly ascending within [0, 48)");
            target_layer_ids_.push_back(lid);
        }
        const bool qwen4 = hidden_size_ == 2048 && intermediate_size_ == 6144 && q_heads_ == 16 &&
            kv_heads_ == 2 && causal &&
            target_layer_ids_ == std::vector<uint32_t>{19, 23, 27, 31, 35};
        const bool flash = hidden_size_ == 2560 && intermediate_size_ == 7680 && q_heads_ == 32 &&
            kv_heads_ == 8 && !causal && target_layer_ids_ == std::vector<uint32_t>{5, 15, 25, 35, 45};
        require((qwen4 || flash) && num_layers_ == 5 && head_dim_ == 128 && sliding_window_ == 2048 &&
            vocab_size_ == 248320 && mask_token_id_ < vocab_size_ && rms_eps_ > 0.0f && rope_theta_ > 0.0f,
            "unsupported DFlash2 checkpoint geometry or target taps");

        // HF names hidden states after a block. The next block consumes that state at its attention mixer.
        if (qwen4) {
            // The checkpoint indexes block outputs. Qwen4 exposes the matching
            // attention-mixed residual at the input of the following block.
            for (auto& layer : target_layer_ids_) ++layer;
        }

        const uint64_t expected_out_bytes = uint64_t(hidden_size_ / 32u) * 34ull * vocab_size_;
        require(borrowed_output_weight_.bytes == expected_out_bytes, "borrowed output weight shape mismatch for DFlash2");
        active_output_weight_ = borrowed_output_weight_;
        active_output_vocab_ = vocab_size_;
        max_drafts_ = ane_mode_ == DFlash2AneMode::full
            ? std::min(dflash2_default_max_drafts, 7u)
            : dflash2_default_max_drafts;

        const uint32_t max_pos_cap = checkpoint_block_size_ - 1u;
        mask_embedding_.resize(hidden_size_);
        embed_token(mask_token_id_, mask_embedding_);
        for (float v : mask_embedding_) require(finite_bits(v), "nonfinite DFlash2 mask token embedding");
        host_input_8_.resize(uint64_t(checkpoint_block_size_) * hidden_size_);
        for (uint32_t r = 1; r < checkpoint_block_size_; ++r) {
            std::copy(mask_embedding_.begin(), mask_embedding_.end(), host_input_8_.begin() + ptrdiff_t(r * hidden_size_));
        }
        host_selector_out_.resize(uint64_t(max_pos_cap) * 16ull * 8ull + uint64_t(max_pos_cap) * 256ull * 4ull);

        SafetensorMmap st_file(directory / "model.safetensors");
        const std::string_view st_bytes_sv(reinterpret_cast<const char*>(st_file.data), size_t(st_file.size));
        const auto value_layout = dflash2_metal_value_layout(kv_heads_, ane_mode_ == DFlash2AneMode::full);
        const std::string state_cfg_key = checkpoint_sha256_ +
            ":ane=" + std::string(dflash2_ane_mode_name(ane_mode_)) +
            ":prec=" + (precision_ == DFlash2Precision::bf16 ? "bf16" : "q8_0") +
            ":tap=" + (tap_dtype_ == DFlash2TapDtype::bf16 ? "bf16" : "fp32") +
            ":vlayout=" + (value_layout == DFlash2ValueLayout::contiguous ? "contiguous" : "transposed");
        state_identity_sha256_ = dflash2_checkpoint_identity(
            bind_checkpoint_identity, state_cfg_key, st_bytes_sv, derived_pack::hash);
        uint64_t header_len = 0;
        std::memcpy(&header_len, st_file.data, sizeof(uint64_t));
        require(header_len > 2 && header_len <= 16ull * 1024ull * 1024ull && 8ull + header_len <= st_file.size,
            "invalid DFlash2 safetensors header length");
        const std::string_view header_sv(reinterpret_cast<const char*>(st_file.data + 8), size_t(header_len));
        const auto header_json = parse_json(header_sv, {16 * 1024 * 1024, 262144, 16});
        require(header_json.kind() == Json::Kind::object, "DFlash2 safetensors header must be a JSON object");

        const uint64_t payload_offset = 8ull + header_len;
        const uint64_t payload_bytes = st_file.size - payload_offset;
        std::map<std::string, SafetensorEntry> tensors;
        for (const auto& [name, meta] : header_json.object()) {
            if (name == "__metadata__") continue;
            SafetensorEntry e;
            e.dtype = std::string(json_at(meta, "dtype").string());
            for (const auto& dim : json_at(meta, "shape").array()) e.shape.push_back(dim.unsigned_integer());
            const auto& offs = json_at(meta, "data_offsets").array();
            require(offs.size() == 2, "invalid safetensors data_offsets");
            e.begin = offs[0].unsigned_integer();
            e.end = offs[1].unsigned_integer();
            require(e.begin <= e.end && e.end <= payload_bytes && (e.begin % 2ull) == 0ull,
                "DFlash2 safetensors tensor span out of bounds");
            tensors.emplace(name, std::move(e));
        }

        const auto require_bf16 = [&](const std::string& name, std::initializer_list<uint64_t> expected_shape) -> const uint16_t* {
            const auto it = tensors.find(name);
            require(it != tensors.end(), ("missing DFlash2 tensor: " + name).c_str());
            const auto& e = it->second;
            require(e.dtype == "BF16" && std::ranges::equal(e.shape, expected_shape),
                ("DFlash2 tensor dtype/shape mismatch: " + name).c_str());
            uint64_t elems = 1;
            for (uint64_t d : expected_shape) elems = checked_mul(elems, d);
            require(e.end - e.begin == checked_mul(elems, 2ull), ("DFlash2 tensor byte size mismatch: " + name).c_str());
            return reinterpret_cast<const uint16_t*>(st_file.data + payload_offset + e.begin);
        };

        const auto track_weight = [&](GpuView v) -> GpuView {
            owned_views_.push_back(v);
            weight_bytes_ = checked_add(weight_bytes_, v.bytes);
            return v;
        };
        const auto track_workspace = [&](GpuView v) -> GpuView {
            owned_views_.push_back(v);
            workspace_bytes_ = checked_add(workspace_bytes_, v.bytes);
            return v;
        };
        const auto track_priming = [&](GpuView v) -> GpuView {
            owned_views_.push_back(v);
            priming_batch_bytes_ = checked_add(priming_batch_bytes_, v.bytes);
            return v;
        };

        const auto upload_q8_lanes = [&](const uint16_t* bf16_src, uint32_t rows, uint32_t cols, const char* label) -> GpuView {
            const auto layout = lanes::row_layout(8, cols);
            std::vector<std::byte> packed(uint64_t(rows) * layout.row_bytes);
            quantize_bf16_rows_to_q8_lanes(bf16_src, rows, cols, packed);
            const auto view = track_weight(gpu_.upload(packed, label, /*immutable=*/true));
            gpu_.register_lane_matrix(view, {8, cols, rows, 1});
            return view;
        };

        const auto upload_bf16_matrix = [&](const uint16_t* bf16_src, uint32_t rows, uint32_t cols, const char* label) -> GpuView {
            const uint64_t elems = checked_mul(uint64_t(rows), uint64_t(cols));
            for (uint64_t i = 0; i < elems; ++i) {
                require(std::isfinite(bf16_to_f32(bf16_src[i])), "nonfinite BF16 weight in DFlash2 checkpoint");
            }
            return track_weight(gpu_.upload(std::as_bytes(std::span(bf16_src, size_t(elems))), label, /*immutable=*/true));
        };

        const auto upload_matrix = [&](const uint16_t* bf16_src, uint32_t rows, uint32_t cols, const char* label) -> GpuView {
            return precision_ == DFlash2Precision::bf16
                ? upload_bf16_matrix(bf16_src, rows, cols, label)
                : upload_q8_lanes(bf16_src, rows, cols, label);
        };

        const auto upload_f32_from_bf16 = [&](const uint16_t* bf16_src, size_t count, const char* label) -> GpuView {
            std::vector<float> f32(count);
            for (size_t i = 0; i < count; ++i) {
                f32[i] = bf16_to_f32(bf16_src[i]);
                require(std::isfinite(f32[i]), "nonfinite BF16 parameter in DFlash2 checkpoint");
            }
            return track_weight(gpu_.upload(std::as_bytes(std::span(f32)), label, /*immutable=*/true));
        };

        gpu_.prepare_dflash2();

        const auto convert_bf16_to_clamped_fp16 = [](const uint16_t* bf16_src, size_t count, std::string_view label) {
            std::vector<uint16_t> out(count);
            for (size_t i = 0; i < count; ++i) {
                out[i] = bf16_to_clamped_fp16_bits(bf16_src[i], label);
            }
            return out;
        };

        const uint32_t target_concat = uint32_t(target_layer_ids_.size()) * hidden_size_;
        const auto* fc_bf16 = require_bf16("fc.weight", {hidden_size_, target_concat});
        const auto* hnorm_bf16 = require_bf16("hidden_norm.weight", {hidden_size_});
        const auto* fnorm_bf16 = require_bf16("norm.weight", {hidden_size_});
        const auto* sel_proj_bf16 = require_bf16("candidate_selector.hidden_projection.weight", {selector_rank_, hidden_size_});

        if (ane_mode_ == DFlash2AneMode::off) {
            fc_proj_ = upload_matrix(fc_bf16, hidden_size_, target_concat, "dflash2.fc");
            hidden_norm_ = upload_f32_from_bf16(hnorm_bf16, hidden_size_, "dflash2.hidden_norm");
        }
        if (ane_mode_ != DFlash2AneMode::full) {
            final_norm_ = upload_f32_from_bf16(fnorm_bf16, hidden_size_, "dflash2.norm");
            selector_proj_ = upload_matrix(sel_proj_bf16, selector_rank_, hidden_size_, "dflash2.selector_proj");
        }

        const uint64_t cb_elems = uint64_t(vocab_size_) * selector_rank_;
        const auto* pred_cb = require_bf16("candidate_selector.predecessor_codebook", {vocab_size_, selector_rank_});
        const auto* succ_cb = require_bf16("candidate_selector.successor_codebook", {vocab_size_, selector_rank_});
        for (uint64_t i = 0; i < cb_elems; ++i) {
            require(std::isfinite(bf16_to_f32(pred_cb[i])), "nonfinite BF16 codebook weight in DFlash2 checkpoint");
            require(std::isfinite(bf16_to_f32(succ_cb[i])), "nonfinite BF16 codebook weight in DFlash2 checkpoint");
        }
        predecessor_codebook_ = track_weight(gpu_.upload(std::as_bytes(std::span(pred_cb, size_t(cb_elems))), "dflash2.pred_cb", /*immutable=*/true));
        successor_codebook_ = track_weight(gpu_.upload(std::as_bytes(std::span(succ_cb, size_t(cb_elems))), "dflash2.succ_cb", /*immutable=*/true));

        for (uint32_t p = 0; p < 64u; ++p) {
            inv_freq_[p] = float(std::pow(double(rope_theta_), -2.0 * double(p) / double(head_dim_)));
        }

        const uint32_t kv_two_width = 2u * kv_width();
        std::vector<uint16_t> fused_kv_fp16;
        if (ane_mode_ != DFlash2AneMode::off) {
            fused_kv_fp16.reserve(uint64_t(num_layers_) * kv_two_width * hidden_size_);
        }
        std::vector<DFlash2FullLayerMilWeights> full_layer_weights;
        if (ane_mode_ == DFlash2AneMode::full) {
            full_layer_weights.resize(num_layers_);
            ane_ring_k_.resize(num_layers_);
            ane_ring_v_.resize(num_layers_);
        }

        layers_.resize(num_layers_);
        const uint64_t ring_bytes = uint64_t(kv_heads_) * sliding_window_ * head_dim_ * sizeof(uint16_t);
        for (uint32_t l = 0; l < num_layers_; ++l) {
            const std::string pfx = "layers." + std::to_string(l) + ".";
            auto& layer = layers_[l];
            const auto* in_norm_bf16 = require_bf16(pfx + "input_layernorm.weight", {hidden_size_});
            const auto* ac_base_bf16 = require_bf16(pfx + "attention_conv.base_kernel", {2, 2, hidden_size_});
            const auto* ac_proj_bf16 = require_bf16(pfx + "attention_conv.kernel_projection.weight", {conv_width(), hidden_size_});
            const auto* q_src = require_bf16(pfx + "self_attn.q_proj.weight", {query_width(), hidden_size_});
            const auto* k_src = require_bf16(pfx + "self_attn.k_proj.weight", {kv_width(), hidden_size_});
            const auto* v_src = require_bf16(pfx + "self_attn.v_proj.weight", {kv_width(), hidden_size_});
            const auto* qn = require_bf16(pfx + "self_attn.q_norm.weight", {head_dim_});
            const auto* kn = require_bf16(pfx + "self_attn.k_norm.weight", {head_dim_});
            const auto* o_bf16 = require_bf16(pfx + "self_attn.o_proj.weight", {hidden_size_, query_width()});
            const auto* pan_bf16 = require_bf16(pfx + "post_attention_layernorm.weight", {hidden_size_});
            const auto* mc_base_bf16 = require_bf16(pfx + "mlp_conv.base_kernel", {2, 2, hidden_size_});
            const auto* mc_proj_bf16 = require_bf16(pfx + "mlp_conv.kernel_projection.weight", {conv_width(), hidden_size_});
            const auto* gate_bf16 = require_bf16(pfx + "mlp.gate_proj.weight", {intermediate_size_, hidden_size_});
            const auto* up_bf16 = require_bf16(pfx + "mlp.up_proj.weight", {intermediate_size_, hidden_size_});
            const auto* down_bf16 = require_bf16(pfx + "mlp.down_proj.weight", {hidden_size_, intermediate_size_});

            std::vector<uint16_t> qkv_bf16(uint64_t(qkv_width()) * hidden_size_);
            std::memcpy(qkv_bf16.data(), q_src, uint64_t(query_width()) * hidden_size_ * sizeof(uint16_t));
            std::memcpy(qkv_bf16.data() + uint64_t(query_width()) * hidden_size_, k_src, uint64_t(kv_width()) * hidden_size_ * sizeof(uint16_t));
            std::memcpy(qkv_bf16.data() + uint64_t(query_width() + kv_width()) * hidden_size_, v_src, uint64_t(kv_width()) * hidden_size_ * sizeof(uint16_t));

            if (ane_mode_ != DFlash2AneMode::off) {
                const auto kv_fp16 = convert_bf16_to_clamped_fp16(
                    qkv_bf16.data() + uint64_t(query_width()) * hidden_size_,
                    uint64_t(kv_two_width) * hidden_size_,
                    pfx + "kv_proj");
                fused_kv_fp16.insert(fused_kv_fp16.end(), kv_fp16.begin(), kv_fp16.end());
            }

            {
                std::array<float, 320> qk_freq{};
                for (uint32_t i = 0; i < 128u; ++i) {
                    qk_freq[i] = bf16_to_f32(qn[i]);
                    require(std::isfinite(qk_freq[i]), "nonfinite BF16 qk_norm parameter in DFlash2 checkpoint");
                }
                for (uint32_t i = 0; i < 128u; ++i) {
                    qk_freq[128u + i] = bf16_to_f32(kn[i]);
                    require(std::isfinite(qk_freq[128u + i]), "nonfinite BF16 qk_norm parameter in DFlash2 checkpoint");
                }
                for (uint32_t i = 0; i < 64u; ++i) qk_freq[256u + i] = inv_freq_[i];
                layer.qk_norm_freq = track_weight(gpu_.upload(std::as_bytes(std::span(qk_freq)), "dflash2.qk_norm_freq", /*immutable=*/true));
            }

            if (ane_mode_ != DFlash2AneMode::full) {
                layer.input_norm = upload_f32_from_bf16(in_norm_bf16, hidden_size_, "dflash2.in_norm");
                layer.attn_conv_base = upload_f32_from_bf16(ac_base_bf16, 4ull * hidden_size_, "dflash2.attn_conv_base");
                layer.attn_conv_proj = upload_matrix(ac_proj_bf16, conv_width(), hidden_size_, "dflash2.attn_conv_proj");
                layer.qkv_proj = upload_matrix(qkv_bf16.data(), qkv_width(), hidden_size_, "dflash2.qkv_proj");
                if (ane_mode_ == DFlash2AneMode::off) {
                    layer.kv_proj = upload_matrix(qkv_bf16.data() + uint64_t(query_width()) * hidden_size_, kv_two_width, hidden_size_, "dflash2.kv_proj");
                }
                layer.o_proj = upload_matrix(o_bf16, hidden_size_, query_width(), "dflash2.o_proj");
                layer.post_attn_norm = upload_f32_from_bf16(pan_bf16, hidden_size_, "dflash2.post_norm");
                layer.mlp_conv_base = upload_f32_from_bf16(mc_base_bf16, 4ull * hidden_size_, "dflash2.mlp_conv_base");
                layer.mlp_conv_proj = upload_matrix(mc_proj_bf16, conv_width(), hidden_size_, "dflash2.mlp_conv_proj");
                layer.gate_proj = upload_matrix(gate_bf16, intermediate_size_, hidden_size_, "dflash2.gate_proj");
                layer.up_proj = upload_matrix(up_bf16, intermediate_size_, hidden_size_, "dflash2.up_proj");
                layer.down_proj = upload_matrix(down_bf16, hidden_size_, intermediate_size_, "dflash2.down_proj");

                layer.ring_k = track_workspace(gpu_.zeros(ring_bytes, "dflash2.ring_k"));
                layer.ring_v = track_workspace(gpu_.zeros(ring_bytes, "dflash2.ring_v"));
            } else {
                auto& fw = full_layer_weights[l];
                fw.input_norm_fp16 = convert_bf16_to_clamped_fp16(in_norm_bf16, hidden_size_, pfx + "input_norm");
                fw.attn_conv_proj_fp16 = convert_bf16_to_clamped_fp16(ac_proj_bf16, uint64_t(conv_width()) * hidden_size_, pfx + "attn_conv_proj");
                fw.attn_conv_base_fp16 = convert_bf16_to_clamped_fp16(ac_base_bf16, 4ull * hidden_size_, pfx + "attn_conv_base");
                fw.qkv_proj_fp16 = convert_bf16_to_clamped_fp16(qkv_bf16.data(), uint64_t(qkv_width()) * hidden_size_, pfx + "qkv_proj");
                fw.q_norm_fp16 = convert_bf16_to_clamped_fp16(qn, head_dim_, pfx + "q_norm");
                fw.k_norm_fp16 = convert_bf16_to_clamped_fp16(kn, head_dim_, pfx + "k_norm");
                fw.o_proj_fp16 = convert_bf16_to_clamped_fp16(o_bf16, uint64_t(hidden_size_) * query_width(), pfx + "o_proj");
                fw.post_attn_norm_fp16 = convert_bf16_to_clamped_fp16(pan_bf16, hidden_size_, pfx + "post_attn_norm");
                fw.mlp_conv_proj_fp16 = convert_bf16_to_clamped_fp16(mc_proj_bf16, uint64_t(conv_width()) * hidden_size_, pfx + "mlp_conv_proj");
                fw.mlp_conv_base_fp16 = convert_bf16_to_clamped_fp16(mc_base_bf16, 4ull * hidden_size_, pfx + "mlp_conv_base");
                fw.gate_proj_fp16 = convert_bf16_to_clamped_fp16(gate_bf16, uint64_t(intermediate_size_) * hidden_size_, pfx + "gate_proj");
                fw.up_proj_fp16 = convert_bf16_to_clamped_fp16(up_bf16, uint64_t(intermediate_size_) * hidden_size_, pfx + "up_proj");
                fw.down_proj_fp16 = convert_bf16_to_clamped_fp16(down_bf16, uint64_t(hidden_size_) * intermediate_size_, pfx + "down_proj");

                const std::array<uint32_t, 4> ring_shape{1u, kv_heads_, sliding_window_, head_dim_};
                ane_ring_k_[l] = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), ring_shape, AneTensorDType::fp16);
                ane_ring_v_[l] = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), ring_shape, AneTensorDType::fp16);
                layer.ring_k = track_workspace(gpu_.import_iosurface_buffer(
                    ane_ring_k_[l]->bridged_metal_buffer(), ring_bytes,
                    "dflash2.ane_ring_k_" + std::to_string(l), ane_ring_k_[l]->keepalive_token()));
                layer.ring_v = track_workspace(gpu_.import_iosurface_buffer(
                    ane_ring_v_[l]->bridged_metal_buffer(), ring_bytes,
                    "dflash2.ane_ring_v_" + std::to_string(l), ane_ring_v_[l]->keepalive_token()));
            }
        }

        const uint64_t blk_rows = uint64_t(checkpoint_block_size_);
        const uint64_t pos_rows = uint64_t(max_pos_cap);
        priming_cap_ = std::min<uint32_t>(2048u, std::max<uint32_t>(checkpoint_block_size_, known_token_capacity ? known_token_capacity : 512u));
        const uint64_t tap_elem_b = dflash2_tap_element_bytes(tap_dtype_);
        if (defer_context_) {
            pending_context_.prepare(
                track_workspace(gpu_.zeros(blk_rows * target_concat * tap_elem_b, "dflash2.pending_context")),
                target_concat, checkpoint_block_size_, tap_dtype_);
        }

        if (ane_mode_ == DFlash2AneMode::off) {
            prime_projected_ = track_priming(gpu_.zeros(uint64_t(priming_cap_) * hidden_size_ * sizeof(float), "dflash2.prime_proj"));
            prime_hidden_ = track_priming(gpu_.zeros(uint64_t(priming_cap_) * hidden_size_ * sizeof(float), "dflash2.prime_hidden"));
            const uint64_t prime_kv_cap = std::max<uint64_t>(priming_cap_, blk_rows * num_layers_);
            prime_kv_ = track_priming(gpu_.zeros(prime_kv_cap * (2 * kv_width()) * sizeof(float), "dflash2.prime_kv"));
        } else {
            const std::string ane_cache_key = derived_pack::hash(
                "dflash2-ane-v2:" + checkpoint_sha256_ + ":" + derived_pack::hash(st_bytes_sv));
            const std::filesystem::path ane_cache_dir = directory / ".tokspur_ane_cache";

            DFlash2PrimeMilSpec prime_spec{};
            prime_spec.target_hidden = hidden_size_;
            prime_spec.num_taps = uint32_t(target_layer_ids_.size());
            prime_spec.hidden = hidden_size_;
            prime_spec.num_layers = num_layers_;
            prime_spec.kv_heads = kv_heads_;
            prime_spec.head_dim = head_dim_;
            prime_spec.rms_eps = rms_eps_;
            prime_spec.fc_weight_fp16 = convert_bf16_to_clamped_fp16(fc_bf16, uint64_t(hidden_size_) * target_concat, "fc.weight");
            prime_spec.hidden_norm_fp16 = convert_bf16_to_clamped_fp16(hnorm_bf16, hidden_size_, "hidden_norm.weight");
            prime_spec.fused_kv_weight_fp16 = std::move(fused_kv_fp16);

            AneDrafterConfig ane_cfg{};
            ane_cfg.mode = ane_mode_ == DFlash2AneMode::prime_only ? AneOffloadMode::prime_only : AneOffloadMode::full;
            ane_cfg.compute_units = AneComputeUnits::cpu_and_ane;
            ane_cfg.allow_low_precision_gpu = false;
            ane_cfg.allow_cpu_fallback = false;

            prime_spec.bucket_n = 32u;
            const auto prime32_bundle = build_dflash2_prime_mil_program(prime_spec);
            const auto prime32_path = resolve_or_compile_cached_mil_model(
                prime32_bundle, ane_cache_dir, ane_cache_key + "_prime-only_n32_v2");
            ane_prime32_ = std::make_unique<CoreMlAneDrafter>(prime32_path, ane_cfg);
            const auto rep32 = ane_prime32_->inspect_residency();
            enforce_ane_residency_gate(rep32, "DFlash2 prime-only N=32", 0.90);

            prime_spec.bucket_n = 512u;
            const auto prime512_bundle = build_dflash2_prime_mil_program(prime_spec);
            const auto prime512_path = resolve_or_compile_cached_mil_model(
                prime512_bundle, ane_cache_dir, ane_cache_key + "_prime-only_n512_v2");
            ane_prime512_ = std::make_unique<CoreMlAneDrafter>(prime512_path, ane_cfg);
            const auto rep512 = ane_prime512_->inspect_residency();
            enforce_ane_residency_gate(rep512, "DFlash2 prime-only N=512", 0.90);

            ane_residency_fraction_ = std::min(rep32.ane_cost_fraction, rep512.ane_cost_fraction);

            const std::array<uint32_t, 4> in32_shape{1u, target_concat, 1u, 32u};
            const std::array<uint32_t, 4> out32_shape{1u, num_layers_, 32u, kv_two_width};
            ane_prime32_in_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), in32_shape, AneTensorDType::fp16);
            ane_prime32_out_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), out32_shape, AneTensorDType::fp16);
            ane_prime32_in_view_ = track_priming(gpu_.import_iosurface_buffer(
                ane_prime32_in_->bridged_metal_buffer(),
                uint64_t(target_concat) * 32ull * sizeof(uint16_t),
                "dflash2.ane_prime32_in", ane_prime32_in_->keepalive_token()));
            ane_prime32_out_view_ = track_priming(gpu_.import_iosurface_buffer(
                ane_prime32_out_->bridged_metal_buffer(),
                uint64_t(num_layers_) * 32ull * kv_two_width * sizeof(uint16_t),
                "dflash2.ane_prime32_out", ane_prime32_out_->keepalive_token()));

            ane_prime512_slots_ = priming_cap_ > 512u ? 2u : 1u;
            const std::array<uint32_t, 4> in512_shape{1u, target_concat, 1u, 512u};
            const std::array<uint32_t, 4> out512_shape{1u, num_layers_, 512u, kv_two_width};
            for (uint32_t s = 0; s < ane_prime512_slots_; ++s) {
                ane_prime512_in_[s] = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), in512_shape, AneTensorDType::fp16);
                ane_prime512_out_[s] = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), out512_shape, AneTensorDType::fp16);
                ane_prime512_in_views_[s] = track_priming(gpu_.import_iosurface_buffer(
                    ane_prime512_in_[s]->bridged_metal_buffer(),
                    uint64_t(target_concat) * 512ull * sizeof(uint16_t),
                    "dflash2.ane_prime512_in_" + std::to_string(s),
                    ane_prime512_in_[s]->keepalive_token()));
                ane_prime512_out_views_[s] = track_priming(gpu_.import_iosurface_buffer(
                    ane_prime512_out_[s]->bridged_metal_buffer(),
                    uint64_t(num_layers_) * 512ull * kv_two_width * sizeof(uint16_t),
                    "dflash2.ane_prime512_out_" + std::to_string(s),
                    ane_prime512_out_[s]->keepalive_token()));
            }
        }

        if (ane_mode_ != DFlash2AneMode::full) {
            draft_hidden_[0] = track_workspace(gpu_.zeros(blk_rows * hidden_size_ * sizeof(float), "dflash2.hidden0"));
            draft_hidden_[1] = track_workspace(gpu_.zeros(blk_rows * hidden_size_ * sizeof(float), "dflash2.hidden1"));
            draft_norm_ = track_workspace(gpu_.zeros(blk_rows * hidden_size_ * sizeof(float), "dflash2.norm_rows"));
            draft_dynamic_ = track_workspace(gpu_.zeros(blk_rows * conv_width() * sizeof(float), "dflash2.dynamic"));
            draft_conv_ = track_workspace(gpu_.zeros(blk_rows * hidden_size_ * sizeof(float), "dflash2.conv"));
            draft_qkv_ = track_workspace(gpu_.zeros(blk_rows * qkv_width() * sizeof(float), "dflash2.qkv"));
            draft_queries_ = track_workspace(gpu_.zeros(uint64_t(query_width()) * blk_rows * sizeof(uint16_t), "dflash2.queries"));
            draft_query_keys_ = track_workspace(gpu_.zeros(uint64_t(kv_width()) * blk_rows * sizeof(uint16_t), "dflash2.qkeys"));
            draft_query_values_ = track_workspace(gpu_.zeros(uint64_t(kv_width()) * blk_rows * sizeof(uint16_t), "dflash2.qvals"));
            draft_partials_ = track_workspace(gpu_.zeros(blk_rows * 16ull * (query_width() + 2 * q_heads_) * sizeof(float), "dflash2.partials"));
            draft_attn_out_ = track_workspace(gpu_.zeros(blk_rows * query_width() * sizeof(float), "dflash2.attn_out"));
            draft_proj_ = track_workspace(gpu_.zeros(blk_rows * hidden_size_ * sizeof(float), "dflash2.proj"));
            draft_residual_ = track_workspace(gpu_.zeros(blk_rows * hidden_size_ * sizeof(float), "dflash2.residual"));
            draft_inter_ = track_workspace(gpu_.zeros(blk_rows * intermediate_size_ * sizeof(float), "dflash2.inter"));
            draft_final_ = track_workspace(gpu_.zeros(blk_rows * hidden_size_ * sizeof(float), "dflash2.final"));
            draft_selector_hidden_7_ = track_workspace(gpu_.zeros(pos_rows * selector_rank_ * sizeof(float), "dflash2.sel_hidden7"));
        } else {
            const std::string ane_cache_key = derived_pack::hash(
                "dflash2-ane-v2:" + checkpoint_sha256_ + ":" + derived_pack::hash(st_bytes_sv));
            const std::filesystem::path ane_cache_dir = directory / ".tokspur_ane_cache";

            DFlash2FullMilSpec full_spec{};
            full_spec.hidden = hidden_size_;
            full_spec.intermediate_size = intermediate_size_;
            full_spec.num_layers = num_layers_;
            full_spec.q_heads = q_heads_;
            full_spec.kv_heads = kv_heads_;
            full_spec.head_dim = head_dim_;
            full_spec.sliding_window = sliding_window_;
            full_spec.block_size = 8u;
            full_spec.selector_rank = selector_rank_;
            full_spec.group_size = 16u;
            full_spec.rms_eps = rms_eps_;
            full_spec.layers = std::move(full_layer_weights);
            full_spec.final_norm_fp16 = convert_bf16_to_clamped_fp16(fnorm_bf16, hidden_size_, "norm.weight");
            full_spec.selector_proj_fp16 = convert_bf16_to_clamped_fp16(sel_proj_bf16, uint64_t(selector_rank_) * hidden_size_, "selector_proj");

            AneDrafterConfig ane_cfg{};
            ane_cfg.mode = AneOffloadMode::full;
            ane_cfg.compute_units = AneComputeUnits::cpu_and_ane;
            ane_cfg.allow_low_precision_gpu = false;
            ane_cfg.allow_cpu_fallback = false;

            const auto full_bundle = build_dflash2_full_mil_program(full_spec);
            const auto full_path = resolve_or_compile_cached_mil_model(
                full_bundle, ane_cache_dir, ane_cache_key + "_full_s8_v2");
            ane_full_ = std::make_unique<CoreMlAneDrafter>(full_path, ane_cfg);
            const auto rep_full = ane_full_->inspect_residency();
            enforce_ane_residency_gate(rep_full, "DFlash2 full S=8", 0.90);
            ane_residency_fraction_ = std::min(ane_residency_fraction_, rep_full.ane_cost_fraction);

            constexpr uint32_t kAneBlockRows = 8u;
            constexpr uint32_t kAneProposals = 7u;
            const uint32_t k_tot = sliding_window_ + 32u;

            const std::array<uint32_t, 4> hid_in_shape{1u, 1u, kAneBlockRows, hidden_size_};
            const std::array<uint32_t, 4> rope_shape{1u, 1u, kAneBlockRows, head_dim_};
            const std::array<uint32_t, 4> mask_shape{1u, 1u, kAneBlockRows, k_tot};
            const std::array<uint32_t, 4> final_shape{1u, 1u, kAneBlockRows, hidden_size_};
            const std::array<uint32_t, 4> sel_hid_shape{1u, 1u, kAneProposals, selector_rank_};

            ane_hidden_in_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), hid_in_shape, AneTensorDType::fp16);
            ane_rope_cos_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), rope_shape, AneTensorDType::fp16);
            ane_rope_sin_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), rope_shape, AneTensorDType::fp16);
            ane_attn_mask_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), mask_shape, AneTensorDType::fp16);
            ane_draft_final_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), final_shape, AneTensorDType::fp32);
            ane_selector_hidden_7_ = std::make_unique<IosurfaceMetalTensor>(gpu_.bridged_device(), sel_hid_shape, AneTensorDType::fp32);

            {
                std::vector<uint16_t> mask_fp16(hidden_size_);
                for (uint32_t c = 0; c < hidden_size_; ++c) {
                    mask_fp16[c] = fp32_to_clamped_fp16_bits(mask_embedding_[c], "mask_embedding");
                }
                auto guard = ane_hidden_in_->cpu_write_guard();
                for (uint32_t r = 1u; r < kAneBlockRows; ++r) {
                    std::memcpy(guard.row_ptr(r), mask_fp16.data(), hidden_size_ * sizeof(uint16_t));
                }
            }

            draft_final_ = track_workspace(gpu_.import_iosurface_buffer(
                ane_draft_final_->bridged_metal_buffer(),
                uint64_t(kAneBlockRows) * hidden_size_ * sizeof(float),
                "dflash2.ane_draft_final", ane_draft_final_->keepalive_token()));
            draft_selector_hidden_7_ = track_workspace(gpu_.import_iosurface_buffer(
                ane_selector_hidden_7_->bridged_metal_buffer(),
                uint64_t(kAneProposals) * selector_rank_ * sizeof(float),
                "dflash2.ane_selector_hidden7", ane_selector_hidden_7_->keepalive_token()));
        }

        draft_logits_7_ = track_workspace(gpu_.zeros(pos_rows * vocab_size_ * sizeof(float), "dflash2.logits7"));
        draft_top_ids_ = track_workspace(gpu_.zeros(pos_rows * 8ull * 16ull * sizeof(uint32_t), "dflash2.top_ids"));
        draft_top_vals_ = track_workspace(gpu_.zeros(pos_rows * 8ull * 16ull * sizeof(float), "dflash2.top_vals"));
        draft_selector_out_ = track_workspace(gpu_.zeros(host_selector_out_.size(), "dflash2.selector_out"));
    } catch (...) {
        for (auto it = owned_views_.rbegin(); it != owned_views_.rend(); ++it) {
            try { gpu_.release(*it); } catch (...) {}
        }
        throw;
    }
}

struct DFlash2RingWriteFailureGuard {
    DFlash2Drafter& drafter;
    bool active = true;
    void disarm() noexcept { active = false; }
    ~DFlash2RingWriteFailureGuard() noexcept {
        if (active) drafter.latch_ring_write_fault();
    }
};

DFlash2Drafter::~DFlash2Drafter() {
    drain_staged_ane_prime();
    for (auto it = owned_views_.rbegin(); it != owned_views_.rend(); ++it) {
        try { gpu_.release(*it); } catch (...) {}
    }
}

uint64_t DFlash2Drafter::prefill_point_bytes() const {
    if (prefill_point_) return prefill_point_->charge;
    return checked_add(ssd_cache_bytes(sliding_window_), PrefillPoint::host_bytes());
}

void DFlash2Drafter::prepare_prefill_point(uint64_t budget) {
    require(!prefill_point_ && !context_len_ && !restore_cursor_.active && !ring_faulted_ &&
            ane_mode_ == DFlash2AneMode::off && num_layers_ == 5 && sliding_window_ == kMaxSlidingWindow,
            "DFlash2 prefill point requires an empty Metal drafter");
    require(prefill_point_bytes() <= budget, "DFlash2 prefill point exceeds budget");
    auto point = std::make_unique<PrefillPoint>();
    const auto before = gpu_.memory().live_bytes;
    const auto initial = owned_views_.size();
    owned_views_.reserve(initial + 2 * num_layers_);
    const auto reserve = [&](uint64_t bytes) {
        const auto v = gpu_.zeros(bytes, "DFlash2 prefill point");
        owned_views_.push_back(v);
        return v;
    };
    try {
        for (uint32_t l = 0; l < num_layers_; ++l) {
            point->layers[l].key = reserve(layers_[l].ring_k.bytes);
            point->layers[l].value = reserve(layers_[l].ring_v.bytes);
        }
        const auto charged = gpu_.memory().live_bytes - before;
        point->charge = checked_add(charged, PrefillPoint::host_bytes());
        require(point->charge <= budget, "actual DFlash2 prefill point allocation exceeds budget");
        workspace_bytes_ = checked_add(workspace_bytes_, charged);
    } catch (...) {
        while (owned_views_.size() > initial) {
            gpu_.release(owned_views_.back());
            owned_views_.pop_back();
        }
        throw;
    }
    prefill_point_ = std::move(point);
}

uint64_t DFlash2Drafter::live_lane_bytes(uint32_t count) const {
    require(count >= 2 && count <= LiveLanes::max_count, "DFlash2 live lanes require two to four slots");
    if (live_lanes_) {
        require(live_lanes_->count == count, "DFlash2 live lane count changed");
        return live_lanes_->charge;
    }
    auto per_lane = checked_mul(2u, ssd_cache_bytes(sliding_window_));
    if (defer_context_) {
        // Match the graph's admission charge for each separate staging buffer.
        const auto page = uint64_t(getpagesize());
        const auto pages = checked_add(pending_context_.storage().bytes, page - 1) / page;
        per_lane = checked_add(per_lane, checked_mul(pages, page));
    }
    const auto views = LiveLanes::extra_views(count, num_layers_, defer_context_);
    // One page per worker and one independent latest checkpoint per slot.
    const auto snapshots = checked_mul(count + 1, ssd_cache_bytes(sliding_window_));
    const auto gpu_bytes = checked_add(checked_mul(count - 1, per_lane), snapshots);
    return checked_add(gpu_bytes, LiveLanes::host_bytes(count, views));
}

uint64_t DFlash2Drafter::prepare_live_lanes(uint32_t count, uint64_t byte_budget) {
    require(!live_lanes_ && prefill_point_ && !prefill_point_->cut && !context_len_ &&
            !pending_context_.rows() && !restore_cursor_.active && !ring_faulted_ &&
            ane_mode_ == DFlash2AneMode::off && !prompt_weight_.owner && !measured_budget_,
            "DFlash2 live lanes require an empty Metal drafter with a prefill point and static vocabulary");
    require(live_lane_bytes(count) <= byte_budget, "DFlash2 live lanes exceed budget");
    static_cast<void>(gpu_.last_profile());
    auto lanes = std::make_unique<LiveLanes>();
    lanes->count = count;
    const auto initial = owned_views_.size();
    const auto capacity = owned_views_.capacity();
    const auto extra_views = LiveLanes::extra_views(count, num_layers_, defer_context_);
    owned_views_.reserve(initial + extra_views);
    const auto before = gpu_.memory().live_bytes;
    const auto reserve = [&](uint64_t bytes) {
        const auto view = gpu_.zeros(bytes, "DFlash2 live lane");
        owned_views_.push_back(view);
        return view;
    };
    const auto fill = [&](auto& bank) {
        bank.tags.fill(kInvalidRingPos);
        for (uint32_t l = 0; l < num_layers_; ++l) {
            bank.layers[l].key = reserve(layers_[l].ring_k.bytes);
            bank.layers[l].value = reserve(layers_[l].ring_v.bytes);
        }
    };
    try {
        for (uint32_t i = 1; i < count; ++i) {
            auto& slot = lanes->inactive[i];
            slot = std::make_unique<LiveLanes::Lane>();
            fill(*slot);
            if (defer_context_) {
                slot->pending.prepare(reserve(pending_context_.storage().bytes),
                                      uint32_t(target_layer_ids_.size()) * hidden_size_, checkpoint_block_size_, tap_dtype_);
            }
            slot->point = std::make_unique<PrefillPoint>();
            const auto start = gpu_.memory().live_bytes;
            fill(*slot->point);
            slot->point->charge = checked_add(gpu_.memory().live_bytes - start, PrefillPoint::host_bytes());
        }
        uint64_t extra_labels = 0;
        const auto prepare_snapshot = [&](PrefillPoint& point) {
            auto& labels = point.controller.verify_budget.labels_;
            labels.reserve(DFlash2VerifyBudget::kLabels);
            const auto surplus = checked_mul(labels.capacity() - DFlash2VerifyBudget::kLabels,
                                             sizeof(DFlash2VerifyBudget::Label));
            extra_labels = checked_add(extra_labels, surplus);
            const auto start = gpu_.memory().live_bytes;
            fill(point);
            point.charge = checked_add(gpu_.memory().live_bytes - start,
                                       checked_add(PrefillPoint::host_bytes(), surplus));
        };
        prepare_snapshot(lanes->page);
        for (uint32_t i = 0; i < count; ++i) {
            lanes->latest[i] = std::make_unique<PrefillPoint>();
            prepare_snapshot(*lanes->latest[i]);
        }
        const auto gpu_bytes = gpu_.memory().live_bytes - before;
        const auto views = std::max(extra_views, owned_views_.capacity() - capacity);
        lanes->charge = checked_add(gpu_bytes, checked_add(LiveLanes::host_bytes(count, views), extra_labels));
        require(lanes->charge <= byte_budget, "actual DFlash2 live lane allocation exceeds budget");
        workspace_bytes_ = checked_add(workspace_bytes_, gpu_bytes);
    } catch (...) {
        while (owned_views_.size() > initial) {
            gpu_.release(owned_views_.back());
            owned_views_.pop_back();
        }
        throw;
    }
    live_lanes_ = std::move(lanes);
    reset_controller_state();
    seal_execution_configuration();
    return live_lanes_->charge;
}

void DFlash2Drafter::select_live_lane(uint32_t slot) {
    require(live_lanes_ && slot < live_lanes_->count, "invalid DFlash2 live lane");
    auto& lanes = *live_lanes_;
    if (slot == lanes.active) return;
    require(!restore_cursor_.active && !ring_faulted_ && !measured_budget_,
            "DFlash2 live lane switch requires a healthy drafter");
    static_cast<void>(gpu_.last_profile());
    auto& next = *lanes.inactive[slot];
    // Partial prefill may have skipped rows. Once a verification suffix has
    // been staged, all earlier rows in its attention window must be resident.
    const auto ready = [&](const DFlash2ContextStage& pending, uint32_t position,
                           const auto& tags, const PrefillPoint& point) {
        if (!pending.rows()) return true;
        if (!defer_context_ || !pending.storage().owner || pending.tap_dtype() != tap_dtype_ ||
            point.recording() || pending.rows() > checkpoint_block_size_ || pending.rows() > position ||
            pending.start() != position - pending.rows()) return false;
        for (uint32_t p = position - std::min(position, sliding_window_); p < pending.start(); ++p) {
            if (tags[p % sliding_window_] != p) return false;
        }
        return true;
    };
    require(ready(pending_context_, context_len_, ring_slot_pos_, *prefill_point_) &&
            ready(next.pending, next.position, next.tags, *next.point),
            "incomplete DFlash2 live lane pending context");
    for (uint32_t l = 0; l < num_layers_; ++l) {
        std::swap(layers_[l].ring_k, next.layers[l].key);
        std::swap(layers_[l].ring_v, next.layers[l].value);
    }
    ring_slot_pos_.swap(next.tags);
    std::swap(context_len_, next.position);
    std::swap(pending_context_, next.pending);
    std::swap(verify_budget_, next.controller.verify_budget);
    std::swap(consecutive_full_accepts_, next.controller.consecutive_full_accepts);
    std::swap(optimistic_burst_, next.controller.optimistic_burst);
    prefill_point_.swap(next.point);
    lanes.inactive[lanes.active] = std::move(lanes.inactive[slot]);
    lanes.active = slot;
}

BatchResult DFlash2Drafter::begin_prefill_point(uint32_t cut, uint32_t end) {
    require(prefill_point_ && !prefill_point_->cut && context_len_ <= cut && cut > 0 &&
            cut < end && end - cut <= 7 && end <= max_context_ && ring_window_clean(),
            "invalid DFlash2 prefill point or dirty inherited context");
    auto& point = *prefill_point_;
    point.controller = controller_state();
    point.tags.fill(kInvalidRingPos);
    BatchResult pre{};
    const uint32_t first = cut - std::min(cut, sliding_window_);
    if (context_len_ > first) {
        // The saved state must own all taps before the worker reuses them.
        // Materialize a pending suffix using its unmodified projection size.
        pre = flush_context();
        require(ring_window_clean(), "unmaterialized DFlash2 prefill prefix");
        if (live_lanes_) {
            // A child starts with a non-empty window. Keep its checkpoint
            // on Metal even when the assistant marker is in a later packet.
            copy_live_window(point, false);
        } else {
            std::array<GraphCopy, 10> copies{};
            for (uint32_t l = 0; l < num_layers_; ++l) {
                copies[2*l] = {layers_[l].ring_k, point.layers[l].key};
                copies[2*l+1] = {layers_[l].ring_v, point.layers[l].value};
            }
            gpu_.copy(copies);
        }
        point.record(first, context_len_ - first);
    }
    point.cut = cut;
    point.end = end;
    point.seal(context_len_);
    return pre;
}

uint32_t DFlash2Drafter::prefill_point_position() const noexcept {
    return prefill_point_ && prefill_point_->sealed && prefill_point_->cut < prefill_point_->end
        ? prefill_point_->cut : 0;
}

void DFlash2Drafter::discard_prefill_point() noexcept {
    invalidate_latest_after(0);
    if (prefill_point_) {
        prefill_point_->cut = prefill_point_->end = 0;
        prefill_point_->sealed = false;
        prefill_point_->controller = {};
    }
}

uint32_t DFlash2Drafter::restore_prefill_point() {
    const auto cut = prefill_point_position();
    require(cut && cut <= context_len_ && !ring_faulted_ && !restore_cursor_.active,
            "missing or stale DFlash2 prefill point");
    static_cast<void>(gpu_.last_profile()); // Require a drained graph before exchanging its buffers.
    auto& point = *prefill_point_;
    pending_context_.clear();
    for (uint32_t l = 0; l < num_layers_; ++l) {
        std::swap(layers_[l].ring_k, point.layers[l].key);
        std::swap(layers_[l].ring_v, point.layers[l].value);
    }
    ring_slot_pos_ = point.tags;
    context_len_ = cut;
    set_controller_state(std::move(point.controller));
    discard_prefill_point();
    return cut;
}

void DFlash2Drafter::copy_live_window(const PrefillPoint& point, bool restoring) {
    // Copy every physical slot unchanged. This preserves wrapped keys and
    // both contiguous and transposed values without reprojecting any rows.
    // Keep the ring on Metal. A host memcpy touches the entire saved
    // window between the recurrent restore and the first draft.
    const auto copy = [&](GpuView active, GpuView saved) {
        if (restoring) gpu_.copy_words(saved, active);
        else gpu_.copy_words(active, saved);
    };
    gpu_.begin();
    try {
        for (uint32_t l = 0; l < num_layers_; ++l) {
            const auto& saved = point.layers[l];
            copy(layers_[l].ring_k, saved.key);
            copy(layers_[l].ring_v, saved.value);
        }
        static_cast<void>(gpu_.submit());
    } catch (...) {
        try { gpu_.abort(); } catch (const FormatError&) {}
        throw;
    }
}

void DFlash2Drafter::capture_live_repeat_point() {
    require(live_lanes_ && prefill_point_ && !prefill_point_->cut && context_len_ &&
            context_len_ <= max_context_ && !pending_context_.rows() && ring_window_clean(),
            "DFlash2 repeat capture requires a free point and a materialized live prompt");
    auto& point = *prefill_point_;
    auto controller = controller_state();
    copy_live_window(point, false);
    point.controller = std::move(controller);
    point.tags = ring_slot_pos_;
    point.cut = point.end = context_len_;
    point.sealed = true;
}

uint32_t DFlash2Drafter::live_repeat_point_position() const noexcept {
    if (!live_lanes_ || !prefill_point_ || ring_faulted_ || restore_cursor_.active) return 0;
    const auto& point = *prefill_point_;
    if (!point.sealed || !point.cut || point.cut != point.end ||
        point.cut > context_len_ || point.cut > max_context_) return 0;
    return point.complete_window() ? point.cut : 0;
}

void DFlash2Drafter::capture_live_page() {
    require(live_lanes_ && !live_lanes_->page.sealed &&
            prefill_point_ && (!prefill_point_->cut ||
                (prefill_point_->recording() && context_len_ < prefill_point_->cut)) &&
            context_len_ >= 2048 && context_len_ % 512 == 0 && context_len_ <= max_context_ &&
            ane_mode_ == DFlash2AneMode::off && !pending_context_.rows() && ring_window_clean(),
            "DFlash2 page requires a free bank and a materialized live input boundary");
    capture_live_window(live_lanes_->page);
}

void DFlash2Drafter::capture_live_window(PrefillPoint& point) {
    require(verify_budget_.label_count() <= point.controller.verify_budget.labels_.capacity(),
            "DFlash2 snapshot controller exceeds its label storage");
    static_cast<void>(gpu_.last_profile());
    // A failed replacement must not leave the old frontier pointing at a
    // partially overwritten bank. Publish only after all Metal copies drain.
    point.sealed = false;
    point.cut = point.end = 0;
    point.controller.verify_budget = verify_budget_;
    point.controller.consecutive_full_accepts = consecutive_full_accepts_;
    point.controller.optimistic_burst = optimistic_burst_;
    copy_live_window(point, false);
    point.tags = ring_slot_pos_;
    point.cut = point.end = context_len_;
    point.sealed = true;
}

void DFlash2Drafter::capture_live_latest_point() {
    require(live_lanes_ && prefill_point_position() && prefill_point_->end <= context_len_ &&
            context_len_ <= max_context_ && ane_mode_ == DFlash2AneMode::off && ring_window_clean(),
            "DFlash2 latest capture requires a healthy live parent with a sealed prompt");
    const auto rows = pending_context_.rows();
    if (rows) {
        require(defer_context_ && rows <= checkpoint_block_size_ && rows <= context_len_ &&
                pending_context_.start() == context_len_ - rows, "invalid DFlash2 latest pending suffix");
        static_cast<void>(gpu_.last_profile());
        // The ordinary next draft projects exactly this span before reading
        // the ring. Drain it once here, without merging in a child suffix or
        // changing context_len_, the controller, or the pre-header point.
        static_cast<void>(flush_context());
        require(ring_window_clean() && !pending_context_.rows(), "incomplete DFlash2 latest window");
    }
    capture_live_window(*live_lanes_->latest[live_lanes_->active]);
}

uint32_t DFlash2Drafter::live_latest_point_position() const noexcept {
    if (!live_lanes_ || !prefill_point_position() || ring_faulted_ || restore_cursor_.active) return 0;
    const auto& point = *live_lanes_->latest[live_lanes_->active];
    return point.sealed && point.cut == point.end && point.cut >= prefill_point_->end &&
        point.cut <= context_len_ && point.complete_window() ? point.cut : 0;
}

void DFlash2Drafter::invalidate_latest_after(uint32_t position) noexcept {
    if (!live_lanes_) return;
    auto& point = *live_lanes_->latest[live_lanes_->active];
    if (position >= point.cut) return;
    point.sealed = false;
    point.cut = point.end = 0;
    point.controller.verify_budget.reset(); // Keep the precharged label storage.
}

uint32_t DFlash2Drafter::live_page_position() const noexcept {
    if (!live_lanes_ || ring_faulted_ || restore_cursor_.active || ane_mode_ != DFlash2AneMode::off) return 0;
    const auto& page = live_lanes_->page;
    return page.sealed && page.cut == page.end && page.cut >= 2048 && page.cut % 512 == 0 &&
        page.cut <= max_context_ && page.complete_window() ? page.cut : 0;
}

uint32_t DFlash2Drafter::restore_live_page() {
    const auto cut = live_page_position();
    require(cut && prefill_point_, "missing DFlash2 live page");
    restore_live_window(live_lanes_->page);
    discard_prefill_point();
    return cut;
}

void DFlash2Drafter::discard_live_page() noexcept {
    if (!live_lanes_) return;
    auto& page = live_lanes_->page;
    page.sealed = false;
    page.cut = page.end = 0;
    page.controller.verify_budget.reset(); // Keep the reserved label storage.
}

void DFlash2Drafter::restore_live_window(const PrefillPoint& point) {
    static_cast<void>(gpu_.last_profile()); // Require a drained graph before overwriting the active ring.
    // A restored controller can have more labels than this lane's last
    // controller. Reserve the charged storage before touching the ring.
    verify_budget_.labels_.reserve(point.controller.verify_budget.label_count());
    DFlash2RingWriteFailureGuard write_guard{*this};
    copy_live_window(point, true);
    pending_context_.clear();
    ring_slot_pos_ = point.tags;
    context_len_ = point.cut;
    verify_budget_ = point.controller.verify_budget;
    consecutive_full_accepts_ = point.controller.consecutive_full_accepts;
    optimistic_burst_ = point.controller.optimistic_burst;
    write_guard.disarm();
}

uint32_t DFlash2Drafter::restore_live_repeat_point() {
    const auto cut = live_repeat_point_position();
    require(cut, "missing or stale DFlash2 live repeat point");
    restore_live_window(*prefill_point_);
    return cut;
}

uint64_t DFlash2Drafter::inherit_live_prompt(uint32_t parent_slot, uint32_t cut, bool latest) {
    require(live_lanes_ && parent_slot < live_lanes_->count && parent_slot != live_lanes_->active &&
            prefill_point_ && !prefill_point_->cut && !context_len_ && !pending_context_.rows() &&
            !restore_cursor_.active && !ring_faulted_, "DFlash2 prompt inheritance requires a fresh live child");
    const auto& parent = live_lanes_->inactive[parent_slot];
    require(parent && parent->point, "missing DFlash2 live parent");
    // Neither selector reads the parent's mutable ring. That window can
    // have advanced, wrapped, or deferred its newest rows since capture.
    const auto& prompt = *parent->point;
    const auto& point = latest ? *live_lanes_->latest[parent_slot] : prompt;
    require(prompt.sealed && prompt.cut && prompt.cut < prompt.end && prompt.end - prompt.cut <= 7 &&
            (!latest || (prompt.end <= cut && point.end == cut)) && point.sealed && point.cut == cut &&
            point.end <= parent->position && parent->position <= max_context_ && point.complete_window(),
            "missing or stale DFlash2 live prompt point");
    const auto bytes = ssd_cache_bytes(sliding_window_);
    restore_live_window(point);
    return bytes;
}

void DFlash2Drafter::drain_staged_ane_prime() noexcept {
    if (ane_staged_future_.valid()) {
        try { ane_staged_future_.wait(); } catch (...) {}
        ane_staged_future_ = {};
    }
    ane_staged_rows_ = 0;
    ane_staged_pack_batch_ = {};
}

void DFlash2Drafter::invalidate_all_ring_slots() noexcept {
    ring_slot_pos_.fill(kInvalidRingPos);
}

void DFlash2Drafter::invalidate_ring_slots(uint32_t start_position, uint32_t rows) noexcept {
    if (rows == 0u) return;
    if (rows >= sliding_window_) {
        invalidate_all_ring_slots();
        return;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        ring_slot_pos_[(start_position + i) % sliding_window_] = kInvalidRingPos;
    }
}

void DFlash2Drafter::invalidate_ring_positions_from(uint32_t start_position) noexcept {
    for (auto& tag : ring_slot_pos_) {
        if (tag != kInvalidRingPos && tag >= start_position) {
            tag = kInvalidRingPos;
        }
    }
}

void DFlash2Drafter::mark_ring_slots_valid(uint32_t start_position, uint32_t rows) noexcept {
    if (rows == 0u) return;
    const uint32_t skip = rows > sliding_window_ ? (rows - sliding_window_) : 0u;
    const uint32_t first_kept = start_position + skip;
    const uint32_t kept = rows - skip;
    for (uint32_t i = 0; i < kept; ++i) {
        const uint32_t p = first_kept + i;
        ring_slot_pos_[p % sliding_window_] = p;
    }
}

void DFlash2Drafter::latch_ring_write_fault() noexcept {
    discard_prefill_point();
    discard_live_page();
    drain_staged_ane_prime();
    try { gpu_.abort(); } catch (...) {}
    restore_cursor_ = {};
    invalidate_all_ring_slots();
    ring_faulted_ = true;
}

void DFlash2Drafter::maybe_clear_ring_fault_on_full_window() noexcept {
    if (!ring_faulted_ || restore_cursor_.active || pending_context_.rows() > 0u) return;
    if (context_len_ < sliding_window_) return;
    const uint32_t first = first_absolute_position();
    for (uint32_t p = first; p < context_len_; ++p) {
        if (ring_slot_pos_[p % sliding_window_] != p) return;
    }
    ring_faulted_ = false;
}

void DFlash2Drafter::reset() noexcept {
    discard_prefill_point();
    drain_staged_ane_prime();
    context_len_ = 0;
    restore_cursor_ = {};
    ring_faulted_ = false;
    invalidate_all_ring_slots();
    pending_context_.clear();
    reset_controller_state();
}

bool DFlash2Drafter::ring_window_clean() const noexcept {
    if (ring_faulted_ || restore_cursor_.active) return false;
    const uint32_t rows = cache_rows();
    if (rows == 0u) return true;
    const uint32_t first = first_absolute_position();
    const uint32_t pend_rows = pending_context_.rows();
    const uint32_t pend_start = pending_context_.start();
    const uint32_t pend_end = pend_start + pend_rows;
    for (uint32_t p = first; p < context_len_; ++p) {
        if (pend_rows > 0u && p >= pend_start && p < pend_end) continue;
        if (ring_slot_pos_[p % sliding_window_] != p) return false;
    }
    return true;
}

uint64_t DFlash2Drafter::ssd_cache_bytes(uint32_t rows) const {
    require(rows <= sliding_window_, "DFlash2 checkpoint rows exceed ring capacity");
    return uint64_t(rows) * kv_heads_ * head_dim_ * sizeof(uint16_t) * 2 * num_layers_;
}

bool DFlash2Drafter::read_ssd_cache_span(uint64_t offset, std::span<std::byte> target) {
    if (restore_cursor_.active || ring_faulted_) return false;
    // Materialise pending accepted features before recording the context frontier. The same flush is already required before the next draft.
    if (pending_context_.rows() > 0u) {
        if (!ring_window_clean()) return false;
        static_cast<void>(flush_context());
    }
    if (!ring_window_clean()) return false;
    const DFlash2CheckpointLayout layout{
        first_absolute_position(), cache_rows(), sliding_window_, num_layers_, kv_heads_, head_dim_, max_context_,
        dflash2_metal_value_layout(kv_heads_, ane_mode_ == DFlash2AneMode::full)};
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
    if (gpu_.carrier_gpu_readback_enabled()) {
        std::vector<CarrierStateRead> reads; reads.reserve(8192);
        const bool valid = layout.visit(offset, target.size(), [&](uint32_t layer, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            if (reads.size() == 8192) return false;
            reads.push_back({value ? layers_[layer].ring_v : layers_[layer].ring_k, physical, bytes, request}); return true;
        });
        if (!valid) return false;
        if (!target.empty()) gpu_.read_carrier_state_segments(reads, target);
        return true;
    }
#endif
    return layout.visit(offset, target.size(), [&](uint32_t layer, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
        gpu_.read_bytes(value ? layers_[layer].ring_v : layers_[layer].ring_k, physical, target.subspan(size_t(request), size_t(bytes)));
        return true;
    });
}

bool DFlash2Drafter::write_ssd_cache_span(uint32_t first, uint32_t rows, uint64_t offset, std::span<const std::byte> source) {
    discard_prefill_point();
    const auto fail_active_restore = [&]() noexcept -> bool {
        if (restore_cursor_.active) {
            restore_cursor_ = {};
            invalidate_all_ring_slots();
            context_len_ = 0;
            ring_faulted_ = true;
        }
        return false;
    };
    const DFlash2CheckpointLayout layout{
        first, rows, sliding_window_, num_layers_, kv_heads_, head_dim_, max_context_,
        dflash2_metal_value_layout(kv_heads_, ane_mode_ == DFlash2AneMode::full)};
    if (!layout.valid() || offset > layout.bytes() || source.size() > layout.bytes() - offset) {
        return fail_active_restore();
    }
    if (rows == 0u) {
        if (offset != 0u || !source.empty()) return fail_active_restore();
        drain_staged_ane_prime();
        pending_context_.clear();
        restore_cursor_ = {};
        invalidate_all_ring_slots();
        ring_faulted_ = false;
        context_len_ = 0;
        return true;
    }
    if (source.empty()) {
        return fail_active_restore();
    }
    if (offset == 0u) {
        drain_staged_ane_prime();
        pending_context_.clear();
        invalidate_all_ring_slots();
        context_len_ = 0;
        restore_cursor_ = {true, first, rows, 0u};
    } else if (!restore_cursor_.active || restore_cursor_.first != first || restore_cursor_.rows != rows ||
               restore_cursor_.next_offset != offset || pending_context_.rows() > 0u) {
        return fail_active_restore();
    }
    bool ok = false;
    try {
        ok = layout.visit(offset, source.size(), [&](uint32_t layer, bool value, uint64_t physical, uint64_t request, uint64_t bytes) {
            gpu_.write_bytes(value ? layers_[layer].ring_v : layers_[layer].ring_k, physical, source.subspan(size_t(request), size_t(bytes)));
            return true;
        });
    } catch (...) {
        restore_cursor_ = {};
        invalidate_all_ring_slots();
        context_len_ = 0;
        ring_faulted_ = true;
        throw;
    }
    if (!ok) {
        return fail_active_restore();
    }
    restore_cursor_.next_offset += source.size();
    if (restore_cursor_.next_offset == layout.bytes()) {
        restore_cursor_ = {};
        context_len_ = first + rows;
        ring_faulted_ = false;
        mark_ring_slots_valid(first, rows);
    }
    return true;
}

void DFlash2Drafter::truncate(uint32_t position) {
    require(!restore_cursor_.active, "DFlash2 checkpoint restore is incomplete");
    require(position <= context_len_, "cannot extend DFlash2 context via truncate");
    if (prefill_point_ && (prefill_point_->recording() || position < prefill_point_->cut)) discard_prefill_point();
    invalidate_latest_after(position);
    context_len_ = position;
    invalidate_ring_positions_from(position);
    pending_context_.truncate(position);
    if (ane_staged_future_.valid()) {
        if (pending_context_.rows() == 0u) {
            drain_staged_ane_prime();
        } else {
            ane_staged_rows_ = pending_context_.rows();
        }
    }
    consecutive_full_accepts_ = 0;
    optimistic_burst_ = true;
}

void DFlash2Drafter::set_max_drafts(uint32_t max_drafts) {
    require(!execution_configuration_sealed_, "DFlash2 execution configuration is sealed");
    const uint32_t max_allowed = ane_mode_ == DFlash2AneMode::full
        ? std::min(checkpoint_block_size_ - 1u, 7u)
        : (checkpoint_block_size_ - 1u);
    require(max_drafts >= 1u && max_drafts <= max_allowed,
        "DFlash2 max_drafts exceeds checkpoint block capacity");
    max_drafts_ = max_drafts;
}

void DFlash2Drafter::set_proposal_schedule(DFlash2ProposalSchedule schedule) {
    require(!execution_configuration_sealed_, "DFlash2 execution configuration is sealed");
    require(uint32_t(schedule) <= 1u, "unsupported DFlash2 proposal_schedule");
    if (schedule != proposal_schedule_) {
        proposal_schedule_ = schedule;
        reset_controller_state();
    }
}

uint32_t DFlash2Drafter::burst_max_drafts() const noexcept {
    if (ane_mode_ == DFlash2AneMode::full || checkpoint_block_size_ < 16u) return std::min(max_drafts_, 7u);
    if (max_drafts_ > 7u) return std::min(max_drafts_, 15u);
    if (!measured_budget_ && adaptive_budget_ && max_drafts_ == 7u && gpu_.verify_nax_m8()) return 15u;
    return max_drafts_;
}

uint32_t DFlash2Drafter::effective_max_drafts() const noexcept {
    if (ane_mode_ == DFlash2AneMode::full || checkpoint_block_size_ < 16u) return std::min(max_drafts_, 7u);
    if (max_drafts_ > 7u) return std::min(max_drafts_, 15u);
    if (!measured_budget_ && adaptive_budget_ && max_drafts_ == 7u && gpu_.verify_nax_m8() && consecutive_full_accepts_ >= 1u) {
        return 15u;
    }
    return max_drafts_;
}

void DFlash2Drafter::note_lookup_round(uint32_t proposed, uint32_t accepted, bool stopped) noexcept {
    if (stopped || proposed == 0u) {
        consecutive_full_accepts_ = 0u;
        optimistic_burst_ = false;
    } else if (accepted == proposed && proposed >= 7u) {
        consecutive_full_accepts_ = std::min<uint32_t>(consecutive_full_accepts_ + 1u, 8u);
        optimistic_burst_ = true;
    } else if (accepted < proposed && accepted < 7u) {
        consecutive_full_accepts_ = 0u;
        optimistic_burst_ = false;
    }
}

void DFlash2Drafter::release_draft_vocab_gather() {
    active_output_weight_ = borrowed_output_weight_;
    active_output_vocab_ = vocab_size_;
    draft_token_ids_.clear();
    prompt_rows_ = 0;
    prompt_full_head_ = false;
    prompt_ids_.clear();
    for (GpuView* view : {&draft_row_token_ids_, &gathered_output_weight_, &prompt_weight_}) {
        if (!view->owner) continue;
        const auto found = std::find_if(owned_views_.begin(), owned_views_.end(), [&](const GpuView& owned) { return owned.slot == view->slot; });
        if (found != owned_views_.end()) owned_views_.erase(found);
        weight_bytes_ -= view->bytes;
        const GpuView released = *view;
        *view = {};
        gpu_.release(released);
    }
}

void DFlash2Drafter::configure_draft_vocab_slice(uint32_t slice_vocab) {
    require(!execution_configuration_sealed_, "DFlash2 execution configuration is sealed");
    release_draft_vocab_gather();
    if (slice_vocab == 0u || slice_vocab == vocab_size_) {
        active_output_weight_ = borrowed_output_weight_;
        active_output_vocab_ = vocab_size_;
        return;
    }
    require(slice_vocab >= 256u && slice_vocab < vocab_size_ && (slice_vocab % 32u) == 0u,
        "DFlash2 draft_vocab_slice must be 0, full vocabulary, or a multiple of 32 in [256, vocab_size)");
    active_output_weight_ = gpu_.suballocate_draft_output_slice(borrowed_output_weight_, slice_vocab, hidden_size_);
    active_output_vocab_ = slice_vocab;
}

void DFlash2Drafter::configure_draft_vocab_gather(std::span<const uint32_t> token_ids, bool prompt_delta) {
    require(!execution_configuration_sealed_, "DFlash2 execution configuration is sealed");
    require(token_ids.size() >= 256u && token_ids.size() < vocab_size_ && (token_ids.size() % 32u) == 0u,
        "DFlash2 gathered draft vocabulary must hold a multiple of 32 token IDs in [256, vocab_size)");
    for (size_t i = 0; i < token_ids.size(); ++i)
        require(token_ids[i] < vocab_size_ && (!i || token_ids[i] > token_ids[i - 1]),
            "DFlash2 gathered draft vocabulary must be strictly ascending token IDs inside the vocabulary");
    release_draft_vocab_gather();
    // The gathered copy and its table are part of the drafter's weights: the copy replaces the borrowed prefix view as the output projection.
    const auto track = [&](GpuView view) {
        owned_views_.push_back(view);
        weight_bytes_ = checked_add(weight_bytes_, view.bytes);
        return view;
    };
    gathered_output_weight_ = track(gpu_.gather_draft_output_slice(borrowed_output_weight_, token_ids, hidden_size_));
    if (prompt_delta) {
        require(token_ids.size() == 49152 && gpu_.prefill_weight_layout(borrowed_output_weight_) == PrefillWeightLayout::gguf,
            "prompt vocabulary requires a 49152-row base and a GGUF output projection");
        prompt_weight_ = track(gpu_.zeros(uint64_t(4096) * (hidden_size_ / 32u) * 34u, "dflash2.prompt_delta"));
        draft_row_token_ids_ = track(gpu_.zeros((token_ids.size() + 4096) * 4, "dflash2.draft_row_token_ids"));
        gpu_.write_bytes(draft_row_token_ids_, 0, std::as_bytes(token_ids));
        prompt_full_head_ = true;
    } else {
        draft_row_token_ids_ = track(gpu_.upload(std::as_bytes(token_ids), "dflash2.draft_row_token_ids", /*immutable=*/true));
    }
    draft_token_ids_.assign(token_ids.begin(), token_ids.end());
    active_output_weight_ = gathered_output_weight_;
    active_output_vocab_ = uint32_t(token_ids.size());
}

void DFlash2Drafter::refresh_prompt_vocab(std::span<const uint32_t> context) {
    require(prompt_weight_.owner, "prompt vocabulary is disabled");
    prompt_rows_ = 0;
    prompt_full_head_ = true;
    if (context.empty()) return;
    std::vector<uint8_t> seen(vocab_size_, 0);
    for (const auto id : draft_token_ids_) seen[id] = 1;
    std::vector<uint32_t> delta;
    delta.reserve(4096);
    for (const auto id : context) {
        require(id < vocab_size_, "invalid prompt token");
        if (seen[id]) continue;
        if (delta.size() == 4096) return; // Preserve coverage with the original head.
        seen[id] = 1;
        delta.push_back(id);
    }
    std::sort(delta.begin(), delta.end());
    if (!delta.empty() && delta != prompt_ids_) {
        gpu_.refresh_draft_rows(borrowed_output_weight_, prompt_weight_, delta, hidden_size_);
        gpu_.write_bytes(draft_row_token_ids_, draft_token_ids_.size() * 4, std::as_bytes(std::span(delta)));
    }
    prompt_ids_ = std::move(delta);
    prompt_rows_ = uint32_t(prompt_ids_.size());
    prompt_full_head_ = false;
}

void DFlash2Drafter::dense_proj(GpuView matrix, GpuRowsF32 in, GpuRowsF32 out, bool swiglu) {
    if (precision_ == DFlash2Precision::bf16) gpu_.dflash2_dense_bf16(matrix, in, out, swiglu);
    else gpu_.dflash2_dense_q8(matrix, in, out, swiglu);
}

void DFlash2Drafter::encode_ane_context_kv_scatter(
    GpuView prime_out_view, uint32_t bucket_n, uint32_t rows, uint32_t start_position) {
    const uint64_t kv_row_bytes = uint64_t(2u * kv_width()) * sizeof(uint16_t);
    const uint64_t layer_plane_bytes = uint64_t(bucket_n) * kv_row_bytes;
    const uint64_t active_bytes = uint64_t(rows) * kv_row_bytes;
    const bool fp16_ring = ane_mode_ == DFlash2AneMode::full;
    for (uint32_t l = 0; l < num_layers_; ++l) {
        const auto l_slice = gpu_.slice(prime_out_view, uint64_t(l) * layer_plane_bytes, active_bytes);
        gpu_.dflash2_context_kv_write_f16(
            l_slice, layers_[l].qk_norm_freq, layers_[l].ring_k, layers_[l].ring_v,
            rows, start_position, sliding_window_, rms_eps_, kv_heads_, fp16_ring);
    }
}

void DFlash2Drafter::launch_staged_ane_prime(uint32_t rows, uint32_t start_position) {
    if (ane_staged_future_.valid()) {
        try { ane_staged_future_.wait(); } catch (...) {}
        ane_staged_future_ = {};
    }
    const uint32_t target_concat = uint32_t(target_layer_ids_.size()) * hidden_size_;
    const uint64_t row_bytes = uint64_t(target_concat) * dflash2_tap_element_bytes(tap_dtype_);
    const auto in_slice = gpu_.slice(pending_context_.storage(), 0, uint64_t(rows) * row_bytes);

    struct ScopeGuard {
        MetalGraph& g;
        ~ScopeGuard() { try { g.set_dflash2_scope(false); } catch (...) {} }
    };
    TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context_pack", -1, start_position, rows);
    gpu_.begin();
    ScopeGuard guard{gpu_};
    gpu_.set_dflash2_scope(true);
    BatchResult pack_batch{};
    try {
        gpu_.dflash2_pack_taps_nchw_f16(
            in_slice, ane_prime32_in_view_, rows, target_concat, 32u, row_bytes,
            tap_dtype_ == DFlash2TapDtype::bf16);
        TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "pack_taps_nchw_32", {rows, target_concat, 32u, 0u});
        pack_batch = gpu_.submit();
    } catch (...) {
        try { gpu_.abort(); } catch (...) {}
        throw;
    }

    const std::array<AneNamedTensorBinding, 1> in_bind{{
        {"taps_nchw", ane_prime32_in_.get()},
    }};
    const std::array<AneNamedMutableTensorBinding, 1> out_bind{{
        {"context_kv", ane_prime32_out_.get()},
    }};
    ane_staged_future_ = ane_prime32_->predict_tensors_async(
        AneDrafterPhase::prime, in_bind, out_bind, rows);
    ane_staged_rows_ = rows;
    ane_staged_pack_batch_ = pack_batch;
}

BatchResult DFlash2Drafter::await_staged_ane_prime() {
    if (!pending_context_.rows()) return {};
    if (!ane_staged_future_.valid()) {
        launch_staged_ane_prime(pending_context_.rows(), pending_context_.start());
    }
    const auto ane_res = ane_staged_future_.get();
    ane_staged_future_ = {};
    ane_staged_rows_ = 0;
    BatchResult pre = ane_staged_pack_batch_;
    pre.wall_ms += ane_res.ane_predict_ms;
    ane_staged_pack_batch_ = {};
    return pre;
}

void DFlash2Drafter::encode_context_commit_chunk(GpuView captured_target_hidden, uint32_t rows, uint32_t start_position,
                                                   PrefillPoint* destination) {
    if (ane_mode_ != DFlash2AneMode::off) {
        encode_ane_context_kv_scatter(ane_prime32_out_view_, 32u, rows, start_position);
        return;
    }
    const uint32_t target_concat = uint32_t(target_layer_ids_.size()) * hidden_size_;
    const uint64_t row_bytes = uint64_t(target_concat) * dflash2_tap_element_bytes(tap_dtype_);
    const auto in_slice = gpu_.slice(captured_target_hidden, 0, uint64_t(rows) * row_bytes);
    const auto proj_slice = gpu_.slice(prime_projected_, 0, uint64_t(rows) * hidden_size_ * sizeof(float));
    const auto hid_slice = gpu_.slice(prime_hidden_, 0, uint64_t(rows) * hidden_size_ * sizeof(float));
    const auto kv_slice = gpu_.slice(prime_kv_, 0, uint64_t(rows) * (2 * kv_width()) * sizeof(float));

    const GpuRowsF32 in_rows{in_slice, rows, target_concat, row_bytes};
    const GpuRowsF32 proj_rows{proj_slice, rows, hidden_size_, uint64_t(hidden_size_) * sizeof(float)};
    const GpuRowsF32 hid_rows{hid_slice, rows, hidden_size_, uint64_t(hidden_size_) * sizeof(float)};
    const GpuRowsF32 kv_rows{kv_slice, rows, 2 * kv_width(), uint64_t(2 * kv_width()) * sizeof(float)};

    if (tap_dtype_ == DFlash2TapDtype::bf16) {
        require(precision_ == DFlash2Precision::q8_0, "BF16 DFlash2 tap staging requires q8_0 DFlash2 dense precision");
        gpu_.dflash2_dense_q8_bf16in(fc_proj_, in_rows, proj_rows, false);
    } else {
        dense_proj(fc_proj_, in_rows, proj_rows, false);
    }
    gpu_.rms_rows(proj_rows, hidden_norm_, hid_rows, hidden_size_, rms_eps_, true);
    const uint64_t kv_stride = uint64_t(2 * kv_width()) * sizeof(float);
    const uint64_t kv_chunk_bytes = uint64_t(rows) * kv_stride;
    if (uint64_t(num_layers_) * kv_chunk_bytes <= prime_kv_.bytes) {
        for (uint32_t l = 0; l < num_layers_; ++l) {
            const auto l_slice = gpu_.slice(prime_kv_, uint64_t(l) * kv_chunk_bytes, kv_chunk_bytes);
            dense_proj(layers_[l].kv_proj, hid_rows, GpuRowsF32{l_slice, rows, 2 * kv_width(), kv_stride}, false);
        }
        for (uint32_t l = 0; l < num_layers_; ++l) {
            const auto l_slice = gpu_.slice(prime_kv_, uint64_t(l) * kv_chunk_bytes, kv_chunk_bytes);
            gpu_.dflash2_context_kv_write(l_slice, layers_[l].qk_norm_freq,
                destination ? destination->layers[l].key : layers_[l].ring_k,
                destination ? destination->layers[l].value : layers_[l].ring_v,
                rows, start_position, sliding_window_, rms_eps_, kv_heads_);
        }
    } else {
        for (uint32_t l = 0; l < num_layers_; ++l) {
            dense_proj(layers_[l].kv_proj, hid_rows, kv_rows, false);
            gpu_.dflash2_context_kv_write(kv_slice, layers_[l].qk_norm_freq,
                destination ? destination->layers[l].key : layers_[l].ring_k,
                destination ? destination->layers[l].value : layers_[l].ring_v,
                rows, start_position, sliding_window_, rms_eps_, kv_heads_);
        }
    }
}

void DFlash2Drafter::stage_context_commit(GpuView captured_target_hidden, uint32_t rows, uint32_t start_position) {
    require(!restore_cursor_.active, "DFlash2 checkpoint restore is incomplete");
    require(!prefill_point_ || !prefill_point_->recording(), "cannot defer input during DFlash2 prefill capture");
    require(defer_context_, "DFlash2 deferred context is not enabled");
    require(rows > 0 && rows <= checkpoint_block_size_, "DFlash2 stage_context_commit row count exceeds block capacity");
    require(start_position == context_len_, "DFlash2 context continuity mismatch in stage_context_commit");
    const uint32_t target_concat = uint32_t(target_layer_ids_.size()) * hidden_size_;
    const uint64_t row_bytes = uint64_t(target_concat) * dflash2_tap_element_bytes(tap_dtype_);
    require(captured_target_hidden.bytes >= uint64_t(rows) * row_bytes, "DFlash2 captured target hidden buffer too small");
    pending_context_.stage(gpu_, captured_target_hidden, rows, start_position);
    if (ane_mode_ != DFlash2AneMode::off) {
        try {
            launch_staged_ane_prime(rows, start_position);
        } catch (...) {
            pending_context_.clear();
            throw;
        }
    }
    context_len_ = start_position + rows;
}

BatchResult DFlash2Drafter::flush_context() {
    if (!pending_context_.rows()) return {};
    require(!restore_cursor_.active, "DFlash2 checkpoint restore is incomplete");
    const uint32_t start = pending_context_.start();
    const uint32_t rows = pending_context_.rows();
    DFlash2RingWriteFailureGuard write_guard{*this};
    invalidate_ring_slots(start, rows);
    BatchResult pre{};
    if (ane_mode_ != DFlash2AneMode::off) {
        pre = await_staged_ane_prime();
    }
    struct ScopeGuard {
        MetalGraph& g;
        ~ScopeGuard() { try { g.set_dflash2_scope(false); } catch (...) {} }
    };
    TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, start, rows);
    gpu_.begin();
    ScopeGuard guard{gpu_};
    gpu_.set_dflash2_scope(true);
    encode_context_commit_chunk(pending_context_.storage(), rows, start);
    TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "flush_context", {rows, hidden_size_, num_layers_, 0});
    auto batch = gpu_.submit();
    batch.dispatches += pre.dispatches;
    batch.gpu_ms += pre.gpu_ms;
    batch.wall_ms += pre.wall_ms;
    batch.capture_executes += pre.capture_executes;
    mark_ring_slots_valid(start, rows);
    pending_context_.clear();
    maybe_clear_ring_fault_on_full_window();
    write_guard.disarm();
    return batch;
}

BatchResult DFlash2Drafter::commit_context(GpuView captured_target_hidden, uint32_t rows, uint32_t start_position,
                                           uint64_t remaining_after) {
    require(!restore_cursor_.active, "DFlash2 checkpoint restore is incomplete");
    require(rows > 0, "DFlash2 commit_context requires at least one row");
    require(start_position <= context_len_, "DFlash2 commit_context start_position leaves a context gap");
    const uint32_t target_concat = uint32_t(target_layer_ids_.size()) * hidden_size_;
    const uint64_t row_bytes = uint64_t(target_concat) * dflash2_tap_element_bytes(tap_dtype_);
    require(captured_target_hidden.bytes >= uint64_t(rows) * row_bytes, "DFlash2 captured target hidden buffer too small");
    auto* point = prefill_point_ && prefill_point_->recording() ? prefill_point_.get() : nullptr;
    if (point) {
        require(start_position == context_len_ && start_position < point->cut &&
                rows <= point->end - start_position && remaining_after <= point->end - start_position - rows,
                "DFlash2 prefill point requires contiguous input within the declared prompt");
    } else if (prefill_point_ && start_position < prefill_point_->cut) {
        discard_prefill_point();
    }
    const auto plan = dflash2_context_commit_plan(rows, remaining_after, sliding_window_);
    BatchResult total{};
    if (plan.discard_pending) {
        drain_staged_ane_prime();
        pending_context_.clear();
    } else {
        total = flush_context();
    }
    if (start_position < context_len_) {
        invalidate_latest_after(start_position);
        invalidate_ring_positions_from(start_position);
    }
    struct ScopeGuard {
        MetalGraph& g;
        ~ScopeGuard() { try { g.set_dflash2_scope(false); } catch (...) {} }
    };
    // The parent's last window can skip up to seven taps that are still
    // needed at the cut. Project only these previously unprojected rows,
    // while this packet's tap storage is valid, even on an all-skipped call.
    // Never move the parent's first row or change its projection geometry.
    if (point && plan.keep_from) {
        const auto gap = dflash2_prefill_span(point->cut, sliding_window_, start_position, plan.keep_from);
        if (gap.count) {
            require(gap.count <= point->end - point->cut && gap.count <= priming_cap_,
                    "DFlash2 prefill point exceeded its omitted-row bound");
            const auto input = gpu_.slice(captured_target_hidden, gap.offset * row_bytes, gap.count * row_bytes);
            const auto pos = start_position + gap.offset;
            DFlash2RingWriteFailureGuard repair{*this};
            gpu_.begin();
            ScopeGuard guard{gpu_};
            gpu_.set_dflash2_scope(true);
            encode_context_commit_chunk(input, gap.count, pos, point);
            const auto part = gpu_.submit();
            total.dispatches += part.dispatches;
            total.gpu_ms += part.gpu_ms;
            total.wall_ms += part.wall_ms;
            total.capture_executes += part.capture_executes;
            point->record(pos, gap.count);
            repair.disarm();
        }
    }
    const uint32_t kept_rows = rows - plan.keep_from;
    if (kept_rows == 0u) {
        context_len_ = start_position + rows;
        return total;
    }
    const uint32_t write_start = start_position + plan.keep_from;
    DFlash2RingWriteFailureGuard write_guard{*this};
    invalidate_ring_slots(write_start, kept_rows);

    if (ane_mode_ != DFlash2AneMode::off) {
        const auto add_batch = [&](const BatchResult& part) {
            total.dispatches += part.dispatches;
            total.wall_ms += part.wall_ms;
            total.gpu_ms += part.gpu_ms;
            total.capture_executes += part.capture_executes;
        };
        const bool bf16_in = tap_dtype_ == DFlash2TapDtype::bf16;
        if (kept_rows <= 32u) {
            const uint32_t pos = write_start;
            const auto in_slice = gpu_.slice(captured_target_hidden, uint64_t(plan.keep_from) * row_bytes, uint64_t(kept_rows) * row_bytes);
            {
                TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, pos, kept_rows);
                gpu_.begin();
                ScopeGuard guard{gpu_};
                gpu_.set_dflash2_scope(true);
                gpu_.dflash2_pack_taps_nchw_f16(in_slice, ane_prime32_in_view_, kept_rows, target_concat, 32u, row_bytes, bf16_in);
                TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "pack_taps_nchw_32", {kept_rows, target_concat, 32u, 0u});
                add_batch(gpu_.submit());
            }
            const std::array<AneNamedTensorBinding, 1> in_bind{{{"taps_nchw", ane_prime32_in_.get()}}};
            const std::array<AneNamedMutableTensorBinding, 1> out_bind{{{"context_kv", ane_prime32_out_.get()}}};
            auto fut = ane_prime32_->predict_tensors_async(AneDrafterPhase::prime, in_bind, out_bind, kept_rows);
            const auto ane_res = fut.get();
            total.wall_ms += ane_res.ane_predict_ms;
            {
                TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, pos, kept_rows);
                gpu_.begin();
                ScopeGuard guard{gpu_};
                gpu_.set_dflash2_scope(true);
                encode_ane_context_kv_scatter(ane_prime32_out_view_, 32u, kept_rows, pos);
                TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "commit_context_chunk", {kept_rows, target_concat, hidden_size_, num_layers_});
                add_batch(gpu_.submit());
            }
            mark_ring_slots_valid(pos, kept_rows);
            context_len_ = start_position + rows;
            maybe_clear_ring_fault_on_full_window();
            write_guard.disarm();
            return total;
        }

        // Chunked 512-row prefill pipeline overlapping GPU pack / KV scatter with ANE predict_tensors_async.
        struct ChunkSpan { uint32_t offset, count, pos, slot; };
        std::vector<ChunkSpan> chunks;
        for (uint32_t off = plan.keep_from, idx = 0u; off < rows; ++idx) {
            const uint32_t c = std::min<uint32_t>(512u, rows - off);
            chunks.push_back({off, c, start_position + off, ane_prime512_slots_ > 1u ? (idx & 1u) : 0u});
            off += c;
        }

        std::future<AnePredictResult> inflight;
        struct InflightCleanup {
            std::future<AnePredictResult>& f;
            ~InflightCleanup() {
                if (f.valid()) {
                    try { f.wait(); } catch (...) {}
                }
            }
        } cleanup{inflight};

        const auto launch_512 = [&](const ChunkSpan& cs) {
            const std::array<AneNamedTensorBinding, 1> in_b{{{"taps_nchw", ane_prime512_in_[cs.slot].get()}}};
            const std::array<AneNamedMutableTensorBinding, 1> out_b{{{"context_kv", ane_prime512_out_[cs.slot].get()}}};
            return ane_prime512_->predict_tensors_async(AneDrafterPhase::prime, in_b, out_b, cs.count);
        };

        {
            const auto& c0 = chunks[0];
            const auto in_slice = gpu_.slice(captured_target_hidden, uint64_t(c0.offset) * row_bytes, uint64_t(c0.count) * row_bytes);
            TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, c0.pos, c0.count);
            gpu_.begin();
            ScopeGuard guard{gpu_};
            gpu_.set_dflash2_scope(true);
            gpu_.dflash2_pack_taps_nchw_f16(in_slice, ane_prime512_in_views_[c0.slot], c0.count, target_concat, 512u, row_bytes, bf16_in);
            TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "pack_taps_nchw_512", {c0.count, target_concat, 512u, c0.slot});
            add_batch(gpu_.submit());
            inflight = launch_512(c0);
        }

        for (size_t idx = 1; idx < chunks.size(); ++idx) {
            const auto& prev = chunks[idx - 1u];
            const auto& cur = chunks[idx];
            const auto cur_in_slice = gpu_.slice(captured_target_hidden, uint64_t(cur.offset) * row_bytes, uint64_t(cur.count) * row_bytes);
            if (ane_prime512_slots_ > 1u) {
                // Pack chunk `idx` on GPU while chunk `idx - 1` executes on ANE.
                {
                    TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, cur.pos, cur.count);
                    gpu_.begin();
                    ScopeGuard guard{gpu_};
                    gpu_.set_dflash2_scope(true);
                    gpu_.dflash2_pack_taps_nchw_f16(cur_in_slice, ane_prime512_in_views_[cur.slot], cur.count, target_concat, 512u, row_bytes, bf16_in);
                    TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "pack_taps_nchw_512", {cur.count, target_concat, 512u, cur.slot});
                    add_batch(gpu_.submit());
                }
                const auto ane_res = inflight.get();
                total.wall_ms += ane_res.ane_predict_ms;
                inflight = launch_512(cur);

                // Scatter chunk `idx - 1` KV into ring buffers on GPU while chunk `idx` executes on ANE.
                {
                    TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, prev.pos, prev.count);
                    gpu_.begin();
                    ScopeGuard guard{gpu_};
                    gpu_.set_dflash2_scope(true);
                    encode_ane_context_kv_scatter(ane_prime512_out_views_[prev.slot], 512u, prev.count, prev.pos);
                    TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "commit_context_chunk", {prev.count, target_concat, hidden_size_, num_layers_});
                    add_batch(gpu_.submit());
                }
            } else {
                const auto ane_res = inflight.get();
                total.wall_ms += ane_res.ane_predict_ms;
                {
                    TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, prev.pos, prev.count);
                    gpu_.begin();
                    ScopeGuard guard{gpu_};
                    gpu_.set_dflash2_scope(true);
                    encode_ane_context_kv_scatter(ane_prime512_out_views_[0], 512u, prev.count, prev.pos);
                    gpu_.dflash2_pack_taps_nchw_f16(cur_in_slice, ane_prime512_in_views_[0], cur.count, target_concat, 512u, row_bytes, bf16_in);
                    TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "commit_context_chunk", {prev.count, target_concat, hidden_size_, num_layers_});
                    add_batch(gpu_.submit());
                }
                inflight = launch_512(cur);
            }
        }

        {
            const auto& last = chunks.back();
            const auto ane_res = inflight.get();
            total.wall_ms += ane_res.ane_predict_ms;
            TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, last.pos, last.count);
            gpu_.begin();
            ScopeGuard guard{gpu_};
            gpu_.set_dflash2_scope(true);
            encode_ane_context_kv_scatter(ane_prime512_out_views_[last.slot], 512u, last.count, last.pos);
            TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "commit_context_chunk", {last.count, target_concat, hidden_size_, num_layers_});
            add_batch(gpu_.submit());
        }

        mark_ring_slots_valid(write_start, kept_rows);
        context_len_ = start_position + rows;
        maybe_clear_ring_fault_on_full_window();
        write_guard.disarm();
        return total;
    }

    const uint32_t max_chunk = gpu_.prefill_dense_nax()
        ? priming_cap_
        : (tap_dtype_ == DFlash2TapDtype::bf16 ? 16u : std::min<uint32_t>(priming_cap_, 512u));

    for (uint32_t offset = plan.keep_from; offset < rows;) {
        const uint32_t chunk = std::min<uint32_t>(max_chunk, rows - offset);
        const uint32_t pos = start_position + offset;
        const auto in_slice = gpu_.slice(captured_target_hidden, uint64_t(offset) * row_bytes, uint64_t(chunk) * row_bytes);
        const auto proj_slice = gpu_.slice(prime_projected_, 0, uint64_t(chunk) * hidden_size_ * sizeof(float));
        const auto hid_slice = gpu_.slice(prime_hidden_, 0, uint64_t(chunk) * hidden_size_ * sizeof(float));
        const auto kv_slice = gpu_.slice(prime_kv_, 0, uint64_t(chunk) * (2 * kv_width()) * sizeof(float));

        const GpuRowsF32 in_rows{in_slice, chunk, target_concat, row_bytes};
        const GpuRowsF32 proj_rows{proj_slice, chunk, hidden_size_, uint64_t(hidden_size_) * sizeof(float)};
        const GpuRowsF32 hid_rows{hid_slice, chunk, hidden_size_, uint64_t(hidden_size_) * sizeof(float)};
        const GpuRowsF32 kv_rows{kv_slice, chunk, 2 * kv_width(), uint64_t(2 * kv_width()) * sizeof(float)};

        // RoPE/normalization reduce one row at a time. Scatter a subview of
        // the original projection, with its original absolute position, into
        // the point before prime_kv_ is reused by the next layer.
        const auto saved = point ? dflash2_prefill_span(point->cut, sliding_window_, pos, chunk)
                                 : DFlash2PrefillSpan{};
        const auto write_layer = [&](uint32_t l) {
            gpu_.dflash2_context_kv_write(kv_slice, layers_[l].qk_norm_freq, layers_[l].ring_k, layers_[l].ring_v,
                chunk, pos, sliding_window_, rms_eps_, kv_heads_);
            if (saved.count) {
                const auto source = gpu_.slice(kv_slice, saved.offset * kv_rows.stride_bytes,
                                                saved.count * kv_rows.stride_bytes);
                gpu_.dflash2_context_kv_write(source, layers_[l].qk_norm_freq, point->layers[l].key,
                    point->layers[l].value, saved.count, pos + saved.offset, sliding_window_, rms_eps_, kv_heads_);
            }
        };
        TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_context", -1, pos, chunk);
        gpu_.begin();
        ScopeGuard guard{gpu_};
        gpu_.set_dflash2_scope(true);
        if (precision_ == DFlash2Precision::bf16 || chunk <= 16u) {
            if (tap_dtype_ == DFlash2TapDtype::bf16) {
                require(precision_ == DFlash2Precision::q8_0, "BF16 DFlash2 tap staging requires q8_0 DFlash2 dense precision");
                gpu_.dflash2_dense_q8_bf16in(fc_proj_, in_rows, proj_rows, false);
            } else {
                dense_proj(fc_proj_, in_rows, proj_rows, false);
            }
            gpu_.rms_rows(proj_rows, hidden_norm_, hid_rows, hidden_size_, rms_eps_, true);
            for (uint32_t l = 0; l < num_layers_; ++l) {
                dense_proj(layers_[l].kv_proj, hid_rows, kv_rows, false);
                write_layer(l);
            }
        } else {
            if (tap_dtype_ == DFlash2TapDtype::bf16) {
                gpu_.dense_mm_q8_bf16in(PrefillWeightLayout::q8_lanes_v1, fc_proj_, in_rows, proj_rows);
            } else {
                gpu_.dense_mm_q8(PrefillWeightLayout::q8_lanes_v1, fc_proj_, in_rows, proj_rows, false);
            }
            gpu_.rms_rows(proj_rows, hidden_norm_, hid_rows, hidden_size_, rms_eps_, true);
            const bool can_reuse = gpu_.prefill_dense_nax();
            for (uint32_t l = 0; l < num_layers_; ++l) {
                gpu_.dense_mm_q8(PrefillWeightLayout::q8_lanes_v1, layers_[l].kv_proj, hid_rows, kv_rows, can_reuse && l > 0u);
                write_layer(l);
            }
        }
        TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "commit_context_chunk", {chunk, target_concat, hidden_size_, num_layers_});
        const auto part = gpu_.submit();
        total.dispatches += part.dispatches;
        total.wall_ms += part.wall_ms;
        total.gpu_ms += part.gpu_ms;
        total.capture_executes += part.capture_executes;
        if (saved.count) point->record(pos + saved.offset, saved.count);
        offset += chunk;
    }

    if (point) point->seal(start_position + rows);
    mark_ring_slots_valid(write_start, kept_rows);
    context_len_ = start_position + rows;
    maybe_clear_ring_fault_on_full_window();
    write_guard.disarm();
    return total;
}

DFlash2DraftResult DFlash2Drafter::draft_block8(uint32_t k, uint32_t base_position, uint32_t anchor_id,
                                                std::span<const float> anchor_row, SamplingPolicy policy,
                                                const SamplingRng& after_anchor, bool adaptive_budget,
                                                uint32_t max_verify_rows, Utf8MaskView mask_after_anchor) {
    require(k >= 1u && k <= 7u, "DFlash2 draft_block8 proposal count must be in 1..7");
    k = std::min(k, std::min(max_drafts_, 7u));
    return draft_block(k, base_position, anchor_id, anchor_row, policy, after_anchor, adaptive_budget,
                       std::min(max_verify_rows, 8u), mask_after_anchor);
}

DFlash2DraftResult DFlash2Drafter::draft_block(uint32_t k, uint32_t base_position, uint32_t anchor_id,
                                               std::span<const float> anchor_row, SamplingPolicy policy,
                                               const SamplingRng& after_anchor, bool adaptive_budget,
                                               uint32_t max_verify_rows, Utf8MaskView mask_after_anchor) {
    require(base_position == context_len_, "DFlash2 context frontier differs from target base position");
    require(!restore_cursor_.active, "DFlash2 checkpoint restore is incomplete");
    require(!ring_faulted_, "DFlash2 context ring faulted; reset or restore required");
    require(ring_window_clean(), "DFlash2 context ring window contains stale or unmaterialised rows");
    require(k >= 1u && k <= checkpoint_block_size_ - 1u, "DFlash2 draft_block proposal count out of bounds");
    k = std::min(k, burst_max_drafts());
    require(anchor_id < vocab_size_ && anchor_row.size() == hidden_size_, "DFlash2 anchor token or embedding mismatch");
    for (float v : anchor_row) require(finite_bits(v), "nonfinite DFlash2 anchor embedding");

    const uint64_t max_pos = k <= 7u ? 7ull : 15ull;
    const uint64_t sel_bytes = max_pos * (16ull * 8ull + 256ull * 4ull);
    const uint64_t hid_stride = uint64_t(hidden_size_) * sizeof(float);

    const auto base_vocab = prompt_full_head_ ? vocab_size_ : active_output_vocab_;
    const uint32_t out_vocab = base_vocab + prompt_rows_;
    const auto ids = prompt_full_head_ || !draft_row_token_ids_.bytes ? GpuView{} :
        gpu_.slice(draft_row_token_ids_, 0, uint64_t(out_vocab) * 4);
    const auto final_slice_k = gpu_.slice(draft_final_, hid_stride, uint64_t(k) * hid_stride);
    const auto logits_slice_k = gpu_.slice(draft_logits_7_, 0, uint64_t(k) * out_vocab * sizeof(float));
    const auto sel_hid_slice_k = gpu_.slice(draft_selector_hidden_7_, 0, uint64_t(k) * selector_rank_ * sizeof(float));
    const auto sel_out_slice = gpu_.slice(draft_selector_out_, 0, sel_bytes);
    const GpuRowsF32 final_rows_k{final_slice_k, k, hidden_size_, hid_stride};
    // The two projections share one row stride. The original top-16 selector
    // reads the exact logical width, so padding can never become a candidate.
    const auto stride = uint64_t(out_vocab) * sizeof(float);
    const auto delta_out = prompt_rows_ ? gpu_.slice(logits_slice_k, uint64_t(base_vocab) * 4,
        logits_slice_k.bytes - uint64_t(base_vocab) * 4) : GpuView{};
    const auto project = [&] {
        gpu_.dflash2_dense_q8(prompt_full_head_ ? borrowed_output_weight_ : active_output_weight_,
            final_rows_k, {logits_slice_k, k, base_vocab, stride}, false);
        if (prompt_rows_) gpu_.dflash2_dense_q8(prompt_weight_, final_rows_k, {delta_out, k, prompt_rows_, stride}, false);
    };
    const GpuRowsF32 sel_hid_rows_k{sel_hid_slice_k, k, selector_rank_, uint64_t(selector_rank_) * sizeof(float)};

    struct ScopeGuard {
        MetalGraph& g;
        ~ScopeGuard() { try { g.set_dflash2_scope(false); } catch (...) {} }
    };

    BatchResult batch{};
    if (ane_mode_ == DFlash2AneMode::full) {
        require(k <= 7u, "DFlash2 full ANE mode supports up to 7 draft proposals (S = 8)");
        if (pending_context_.rows() > 0u) {
            batch = flush_context();
        }

        // 1. Write row 0 anchor embedding, FP32-computed half-split RoPE tables, and FP16-safe -1e4 sliding-window mask.
        {
            auto hid_guard = ane_hidden_in_->cpu_write_guard();
            auto* row0 = static_cast<uint16_t*>(hid_guard.row_ptr(0));
            for (uint32_t c = 0; c < hidden_size_; ++c) {
                row0[c] = fp32_to_clamped_fp16_bits(anchor_row[c], "anchor_row");
            }
        }
        {
            auto cos_guard = ane_rope_cos_->cpu_write_guard();
            auto sin_guard = ane_rope_sin_->cpu_write_guard();
            for (uint32_t r = 0; r < 8u; ++r) {
                const float pos = static_cast<float>(base_position + r);
                auto* cos_row = static_cast<uint16_t*>(cos_guard.row_ptr(r));
                auto* sin_row = static_cast<uint16_t*>(sin_guard.row_ptr(r));
                for (uint32_t d = 0; d < 64u; ++d) {
                    const float angle = pos * inv_freq_[d];
                    const uint16_t c_bits = fp32_to_fp16_bits(std::cos(angle));
                    const float s_val = std::sin(angle);
                    cos_row[d] = c_bits;
                    cos_row[64u + d] = c_bits;
                    sin_row[d] = fp32_to_fp16_bits(-s_val);
                    sin_row[64u + d] = fp32_to_fp16_bits(s_val);
                }
            }
        }
        {
            const uint32_t k_tot = sliding_window_ + 32u;
            const uint16_t zero_bits = 0x0000u;
            const uint16_t mask_bits = fp32_to_fp16_bits(-10000.0f);
            auto mask_guard = ane_attn_mask_->cpu_write_guard();
            for (uint32_t r = 0; r < 8u; ++r) {
                auto* m_row = static_cast<uint16_t*>(mask_guard.row_ptr(r));
                std::fill(m_row, m_row + k_tot, mask_bits);
                const uint32_t query_pos = base_position + r;
                const uint32_t row_start =
                    query_pos >= (sliding_window_ - 1u) ? (query_pos - (sliding_window_ - 1u)) : 0u;
                const uint32_t committed_count = base_position - row_start;
                if (committed_count > 0u) {
                    const uint32_t first_slot = row_start % sliding_window_;
                    const uint32_t span1 = std::min(committed_count, sliding_window_ - first_slot);
                    std::fill(m_row + first_slot, m_row + first_slot + span1, zero_bits);
                    if (committed_count > span1) {
                        std::fill(m_row, m_row + (committed_count - span1), zero_bits);
                    }
                }
                const uint32_t max_blk_col = causal_ ? (r + 1u) : 8u;
                std::fill(m_row + sliding_window_, m_row + sliding_window_ + max_blk_col, zero_bits);
            }
        }

        // 2. Execute 5-layer dense S = 8 DFlash2 body + final_norm + selector_proj zero-copy on ANE.
        std::array<std::string, 10> ring_names;
        std::vector<AneNamedTensorBinding> full_inputs;
        full_inputs.reserve(4u + 2u * num_layers_);
        full_inputs.push_back({"hidden_in", ane_hidden_in_.get()});
        full_inputs.push_back({"rope_cos", ane_rope_cos_.get()});
        full_inputs.push_back({"rope_sin", ane_rope_sin_.get()});
        full_inputs.push_back({"attn_mask", ane_attn_mask_.get()});
        for (uint32_t l = 0; l < num_layers_; ++l) {
            ring_names[2u * l + 0u] = "ring_k_" + std::to_string(l);
            ring_names[2u * l + 1u] = "ring_v_" + std::to_string(l);
            full_inputs.push_back({ring_names[2u * l + 0u], ane_ring_k_[l].get()});
            full_inputs.push_back({ring_names[2u * l + 1u], ane_ring_v_[l].get()});
        }
        const std::array<AneNamedMutableTensorBinding, 2> full_outputs{{
            {"draft_final", ane_draft_final_.get()},
            {"draft_selector_hidden_7", ane_selector_hidden_7_.get()},
        }};
        const auto ane_res = ane_full_->predict_tensors(
            AneDrafterPhase::draft, full_inputs, full_outputs, 8u);
        batch.wall_ms += ane_res.ane_predict_ms;

        // 3. Execute borrowed/gathered Q8 output head + top-16 candidate selector zero-copy on Metal GPU.
        TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_draft", -1, base_position, k);
        gpu_.begin();
        ScopeGuard guard{gpu_};
        gpu_.set_dflash2_scope(true);
        try {
            project();
            TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dense_q8", "dflash2_output_logits", {k, hidden_size_, out_vocab, 8});
            gpu_.dflash2_select(logits_slice_k, draft_top_ids_, draft_top_vals_, sel_out_slice,
                sel_hid_slice_k, predecessor_codebook_, successor_codebook_, k, out_vocab, anchor_id, vocab_size_, ids);
            TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "draft_selector", {k, selector_rank_, out_vocab, 16});
        } catch (...) {
            try { gpu_.abort(); } catch (...) {}
            throw;
        }
        const auto head_batch = gpu_.submit();
        batch.dispatches += head_batch.dispatches;
        batch.gpu_ms += head_batch.gpu_ms;
        batch.wall_ms += head_batch.wall_ms;
        batch.capture_executes += head_batch.capture_executes;
    } else {
        const uint32_t pending_start = pending_context_.start();
        const uint32_t pending_rows = pending_context_.rows();
        const bool writing_ring = pending_rows > 0u;
        DFlash2RingWriteFailureGuard write_guard{*this, writing_ring};
        if (writing_ring) {
            invalidate_ring_slots(pending_start, pending_rows);
        }
        BatchResult staged_pre{};
        if (ane_mode_ == DFlash2AneMode::prime_only && writing_ring) {
            staged_pre = await_staged_ane_prime();
        }

        // A causal checkpoint cannot observe masked rows beyond the last proposal.
        const uint32_t block_rows = kv_heads_ == 2u ? k + 1u : (k <= 7u ? 8u : 16u);
        std::copy(anchor_row.begin(), anchor_row.end(), host_input_8_.begin());
        gpu_.write(gpu_.slice(draft_hidden_[0], 0, uint64_t(block_rows) * hid_stride),
                   std::as_bytes(std::span(host_input_8_).first(uint64_t(block_rows) * hidden_size_)));

        const GpuRowsF32 norm_rows{draft_norm_, block_rows, hidden_size_, hid_stride};
        const GpuRowsF32 dyn_rows{draft_dynamic_, block_rows, conv_width(), uint64_t(conv_width()) * sizeof(float)};
        const GpuRowsF32 conv_rows{draft_conv_, block_rows, hidden_size_, hid_stride};
        const GpuRowsF32 qkv_rows{draft_qkv_, block_rows, qkv_width(), uint64_t(qkv_width()) * sizeof(float)};
        const GpuRowsF32 attn_rows{draft_attn_out_, block_rows, query_width(), uint64_t(query_width()) * sizeof(float)};
        const GpuRowsF32 proj_rows{draft_proj_, block_rows, hidden_size_, hid_stride};
        const GpuRowsF32 inter_rows{draft_inter_, block_rows, intermediate_size_, uint64_t(intermediate_size_) * sizeof(float)};

        TOKSPUR_OPERATOR_CONTEXT(gpu_, "dflash2_draft", -1, base_position, k);
        gpu_.begin();
        ScopeGuard guard{gpu_};
        gpu_.set_dflash2_scope(true);
        try {
            if (writing_ring) {
                encode_context_commit_chunk(pending_context_.storage(), pending_rows, pending_start);
                TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "deferred_context_commit", {pending_rows, hidden_size_, num_layers_, 0});
            }
            gpu_.rms_rows(GpuRowsF32{draft_hidden_[0], block_rows, hidden_size_, hid_stride}, layers_[0].input_norm, norm_rows, hidden_size_, rms_eps_, true);
            for (uint32_t l = 0; l < num_layers_; ++l) {
                const uint32_t cur = l & 1u;
                const uint32_t nxt = cur ^ 1u;
                const auto& layer = layers_[l];

                dense_proj(layer.attn_conv_proj, norm_rows, dyn_rows, false);
                gpu_.dflash2_conv_f32(draft_norm_, draft_dynamic_, layer.attn_conv_base, draft_hidden_[cur], draft_conv_, hidden_size_, false, block_rows);
                dense_proj(layer.qkv_proj, conv_rows, qkv_rows, false);
                gpu_.dflash2_qkv_prepare(draft_qkv_, layer.qk_norm_freq, draft_queries_, draft_query_keys_, draft_query_values_, base_position, block_rows, rms_eps_, kv_heads_);
                gpu_.dflash2_attention(draft_queries_, layer.ring_k, layer.ring_v, draft_query_keys_, draft_query_values_, draft_partials_, draft_attn_out_, base_position, sliding_window_, block_rows, kv_heads_);
                dense_proj(layer.o_proj, attn_rows, proj_rows, false);
                gpu_.dflash2_conv_finish_rms_f32(draft_proj_, draft_dynamic_, layer.attn_conv_base, draft_hidden_[cur],
                    layer.post_attn_norm, draft_residual_, draft_norm_, hidden_size_, rms_eps_, block_rows);

                dense_proj(layer.mlp_conv_proj, norm_rows, dyn_rows, false);
                gpu_.dflash2_conv_f32(draft_norm_, draft_dynamic_, layer.mlp_conv_base, draft_residual_, draft_conv_, hidden_size_, false, block_rows);
                gpu_.dflash2_gate_up_swiglu(layer.gate_proj, layer.up_proj, conv_rows, inter_rows, precision_ == DFlash2Precision::bf16);
                dense_proj(layer.down_proj, inter_rows, proj_rows, false);
                const GpuView next_gains = (l + 1u < num_layers_) ? layers_[l + 1u].input_norm : final_norm_;
                const GpuView next_norm_out = (l + 1u < num_layers_) ? draft_norm_ : draft_final_;
                gpu_.dflash2_conv_finish_rms_f32(draft_proj_, draft_dynamic_, layer.mlp_conv_base, draft_residual_,
                    next_gains, draft_hidden_[nxt], next_norm_out, hidden_size_, rms_eps_, block_rows);
                if (l == 0u && gpu_.qwen4_dflash2_verify()) static_cast<void>(gpu_.commit_partial());
            }
            TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "draft_layers", {block_rows, hidden_size_, intermediate_size_, num_layers_});
            project();
            TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dense_q8", "dflash2_output_logits", {k, hidden_size_, out_vocab, 8});
            dense_proj(selector_proj_, final_rows_k, sel_hid_rows_k, false);
            gpu_.dflash2_select(logits_slice_k, draft_top_ids_, draft_top_vals_, sel_out_slice,
                sel_hid_slice_k, predecessor_codebook_, successor_codebook_, k, out_vocab, anchor_id, vocab_size_, ids);
            TOKSPUR_OPERATOR_CHECKPOINT(gpu_, "dflash2", "draft_selector", {k, selector_rank_, out_vocab, 16});
        } catch (...) {
            try { gpu_.abort(); } catch (...) {}
            throw;
        }
        try {
            batch = gpu_.submit();
            batch.dispatches += staged_pre.dispatches;
            batch.gpu_ms += staged_pre.gpu_ms;
            batch.wall_ms += staged_pre.wall_ms;
            batch.capture_executes += staged_pre.capture_executes;
            if (gpu_.last_profile().timings_valid && std::getenv("TOKSPUR_DUMP_VERIFY_PROFILE")) {
                std::map<std::string, std::pair<uint32_t, double>> agg;
                for (const auto& kt : gpu_.last_profile().kernels) {
                    auto& e = agg[kt.kernel];
                    e.first += 1;
                    e.second += kt.milliseconds;
                }
                std::cerr << "DRAFT_PROFILE sampled_ms=" << gpu_.last_profile().sampled_milliseconds
                          << " gpu_ms=" << batch.gpu_ms
                          << " dispatches=" << batch.dispatches;
                for (const auto& [kname, kv] : agg) {
                    std::cerr << " " << kname << "=" << kv.first << ":" << kv.second;
                }
                std::cerr << "\n";
            }
            if (writing_ring) {
                mark_ring_slots_valid(pending_start, pending_rows);
                pending_context_.clear();
                maybe_clear_ring_fault_on_full_window();
                write_guard.disarm();
            }
        } catch (...) {
            try { gpu_.abort(); } catch (...) {}
            throw;
        }
    }
    const auto host_sel_span = std::span(host_selector_out_).first(sel_bytes);
    gpu_.read(sel_out_slice, host_sel_span);

    DFlash2DraftResult out{};
    out.evaluated_proposals = k;
    out.proposal_begin_words = after_anchor.words_consumed();
    out.batch = batch;

    const bool qwen4_adaptive = checkpoint_block_size_ == 8u && gpu_.qwen4_dflash2_verify() && !optimistic_burst_;
    const DFlash2VerifyRowSelectionOptions selection_opts{
        base_position, k, max_verify_rows, adaptive_budget, qwen4_adaptive
    };
    auto selected = dflash2_adaptive_selector_proposals(
        host_sel_span, k, vocab_size_, base_position, anchor_id, policy, after_anchor,
        verify_budget_, selection_opts, measured_budget_, proposal_schedule_, mask_after_anchor);
    out.proposals = std::move(selected.proposals);
    out.confidences = selected.confidences;
    out.count = selected.count;
    out.random_after = std::move(selected.random_after);

    // Offline greedy trace only. Follow the first runner-up through its own
    // predecessor edges. This is a codebook rerank, not a second forward pass.
    if (policy.temperature == 0.0 && std::getenv("TOKSPUR_DFLASH2_TREE_TRACE")) {
        const auto* ids16 = reinterpret_cast<const uint32_t*>(host_sel_span.data());
        const auto* unary = reinterpret_cast<const float*>(ids16 + max_pos * 16);
        const auto* edges = unary + max_pos * 16;
        uint32_t prev = 0;
        out.trace_depth = std::min(3u, k);
        for (uint32_t pos = 0; pos < out.trace_depth; ++pos) {
            float best = -std::numeric_limits<float>::infinity();
            uint32_t chosen = 0;
            for (uint32_t i = 0; i < 16; ++i) {
                const auto id = ids16[pos * 16 + i];
                if (!pos && id == out.proposals[0].selected) continue;
                const float score = unary[pos * 16 + i] + edges[(pos * 16 + prev) * 16 + i];
                if (score > best || (score == best && id < ids16[pos * 16 + chosen])) {
                    chosen = i;
                    best = score;
                }
            }
            prev = chosen;
            out.trace_sibling[pos] = ids16[pos * 16 + chosen];
        }
    }

    return out;
}

void DFlash2Drafter::observe_verify_round(
    std::span<const float, DFlash2VerifyBudget::kPositions> confidences,
    uint32_t verify_rows, uint32_t accepted, double milliseconds, bool record_labels) {
    observe_verify_round_any(confidences, verify_rows, accepted, milliseconds, record_labels);
}

void DFlash2Drafter::observe_verify_round_any(
    std::span<const float> confidences,
    uint32_t verify_rows, uint32_t accepted, double milliseconds, bool record_labels) {
    require(verify_rows >= 1u && verify_rows <= 16u && accepted < verify_rows &&
        confidences.size() >= DFlash2VerifyBudget::kPositions,
        "invalid DFlash2 verify round outcome");
    const uint32_t proposed = verify_rows - 1u;
    if (!record_labels || proposed == 0u) {
        consecutive_full_accepts_ = 0u;
        optimistic_burst_ = false;
    } else if (accepted == proposed) {
        if (proposed >= 5u) {
            optimistic_burst_ = true;
        }
        if (proposed >= 7u) {
            consecutive_full_accepts_ = std::min<uint32_t>(consecutive_full_accepts_ + 1u, 8u);
        }
    } else if (accepted >= 7u) {
        consecutive_full_accepts_ = std::max<uint32_t>(consecutive_full_accepts_, 1u);
        optimistic_burst_ = true;
    } else {
        consecutive_full_accepts_ = 0u;
        optimistic_burst_ = false;
    }

    const std::span<const float, DFlash2VerifyBudget::kPositions> first7(
        confidences.data(), DFlash2VerifyBudget::kPositions);
    if (verify_rows <= DFlash2VerifyBudget::kBlockRows) {
        verify_budget_.observe(first7, verify_rows, accepted, milliseconds, record_labels);
    } else {
        verify_budget_.observe(first7, DFlash2VerifyBudget::kBlockRows,
            std::min<uint32_t>(accepted, DFlash2VerifyBudget::kPositions), 0.0, record_labels);
    }
}

namespace {

constexpr uint32_t kBudgetParams = 1u + DFlash2VerifyBudget::kPositions;
constexpr uint32_t kBudgetMaxIters = 16u;
// Stepped verify-row seed costs reflecting 1-row GEMV (r=1), narrow M4 NAX matmul2d(4,32,32) (r=2..4), and wide M8 NAX matmul2d(8,32,32) plus MoE union scaling (r=5..8).
constexpr std::array<double, DFlash2VerifyBudget::kBlockRows> kSeedCosts{0.60, 0.68, 0.71, 0.74, 0.83, 0.885, 0.942, 1.0};

using BudgetVector = std::array<double, kBudgetParams>;

double budget_logit(double p) noexcept {
    p = std::clamp(p, 1.0e-6, 1.0 - 1.0e-6);
    return std::log(p / (1.0 - p));
}

double budget_prior_precision(uint32_t index) noexcept {
    return index == 0u ? DFlash2VerifyBudget::kSlopePrecision : DFlash2VerifyBudget::kInterceptPrecision;
}

BudgetVector budget_parameters_of(const DFlash2VerifyBudget::Acceptance& a) noexcept {
    BudgetVector out{};
    out[0] = double(a.slope);
    for (uint32_t pos = 0; pos < DFlash2VerifyBudget::kPositions; ++pos) {
        out[1u + pos] = double(a.intercepts[pos]);
    }
    return out;
}

double budget_objective(std::span<const DFlash2VerifyBudget::Label> labels,
                        const BudgetVector& theta, const BudgetVector& prior) noexcept {
    double value = 0.0;
    for (const auto& label : labels) {
        const double z = theta[0] * double(label.feature) + theta[1u + label.position];
        const double margin = label.accepted ? z : -z;
        value += margin > 0.0 ? std::log1p(std::exp(-margin)) : (-margin + std::log1p(std::exp(margin)));
    }
    for (uint32_t i = 0; i < kBudgetParams; ++i) {
        const double diff = theta[i] - prior[i];
        value += 0.5 * budget_prior_precision(i) * diff * diff;
    }
    return value;
}

BudgetVector solve_spd_system(std::array<BudgetVector, kBudgetParams> h, BudgetVector g) noexcept {
    for (uint32_t col = 0; col < kBudgetParams; ++col) {
        uint32_t pivot = col;
        for (uint32_t row = col + 1u; row < kBudgetParams; ++row) {
            if (std::fabs(h[row][col]) > std::fabs(h[pivot][col])) pivot = row;
        }
        std::swap(h[col], h[pivot]);
        std::swap(g[col], g[pivot]);
        const double diag = std::fabs(h[col][col]) > 1.0e-12 ? h[col][col] : 1.0e-12;
        for (uint32_t row = col + 1u; row < kBudgetParams; ++row) {
            const double factor = h[row][col] / diag;
            for (uint32_t k = col; k < kBudgetParams; ++k) {
                h[row][k] -= factor * h[col][k];
            }
            g[row] -= factor * g[col];
        }
    }
    BudgetVector x{};
    for (uint32_t row = kBudgetParams; row-- > 0u;) {
        double sum = g[row];
        for (uint32_t k = row + 1u; k < kBudgetParams; ++k) {
            sum -= h[row][k] * x[k];
        }
        const double diag = std::fabs(h[row][row]) > 1.0e-12 ? h[row][row] : 1.0e-12;
        x[row] = sum / diag;
    }
    return x;
}

} // namespace

double DFlash2VerifyBudget::seed_cost(uint32_t rows) {
    require(rows >= 1u && rows <= kBlockRows, "invalid DFlash2VerifyBudget row count");
    return kSeedCosts[rows - 1u];
}

std::array<float, DFlash2VerifyBudget::kBlockRows + 1> DFlash2VerifyBudget::costs() const {
    std::array<float, kBlockRows + 1> result{};
    double weighted_seed = 0.0;
    for (uint32_t r = 1u; r <= kBlockRows; ++r) {
        weighted_seed += cost_.row_weight[r] * seed_cost(r);
    }
    if (cost_.weight <= 0.0 || weighted_seed <= 0.0) {
        for (uint32_t r = 1u; r <= kBlockRows; ++r) {
            result[r] = float(seed_cost(r));
        }
        return result;
    }
    const double base_scale = cost_.time / weighted_seed;
    const double floor_cost = 0.05 * (cost_.time / cost_.weight);
    double prev = floor_cost;
    for (uint32_t r = 1u; r <= kBlockRows; ++r) {
        const double prior_ms = base_scale * seed_cost(r);
        const double estimate = (cost_.row_time[r] + kPriorRowCycles * prior_ms) / (cost_.row_weight[r] + kPriorRowCycles);
        prev = std::max(estimate, prev);
        result[r] = float(prev);
    }
    return result;
}

uint32_t DFlash2VerifyBudget::choose_verify_rows(
    std::span<const float, kPositions> confidences, uint32_t max_rows) const {
    require(max_rows >= 1u && max_rows <= kBlockRows, "invalid DFlash2VerifyBudget max_rows");
    if (max_rows == 1u || explores()) return max_rows;
    const auto row_costs = costs();
    double survival = 1.0;
    double expected_tokens = 1.0;
    double best_efficiency = expected_tokens / std::max(double(row_costs[1]), 1.0e-9);
    uint32_t best_rows = 1u;
    for (uint32_t pos = 0; pos + 1u < max_rows; ++pos) {
        const double q = std::clamp(double(confidences[pos]), 1.0e-6, 1.0 - 1.0e-6);
        const double z = double(acceptance_.slope) * std::log(q / (1.0 - q)) + double(acceptance_.intercepts[pos]);
        const double p = 1.0 / (1.0 + std::exp(-z));
        survival *= p;
        expected_tokens += survival;
        const uint32_t rows = pos + 2u;
        const double efficiency = expected_tokens / std::max(double(row_costs[rows]), 1.0e-9);
        if (efficiency > best_efficiency) {
            best_efficiency = efficiency;
            best_rows = rows;
        }
    }
    return best_rows;
}

std::vector<DFlash2VerifyBudget::Label> DFlash2VerifyBudget::labels() const {
    std::vector<Label> ordered(labels_.begin() + std::ptrdiff_t(next_label_), labels_.end());
    ordered.insert(ordered.end(), labels_.begin(), labels_.begin() + std::ptrdiff_t(next_label_));
    return ordered;
}

DFlash2VerifyBudget::Acceptance DFlash2VerifyBudget::fit(
    std::span<const Label> labels, const Acceptance& start) {
    for (const auto& label : labels) {
        require(label.position < kPositions && std::isfinite(label.feature), "invalid DFlash2VerifyBudget label");
    }
    const BudgetVector prior = budget_parameters_of(Acceptance{});
    BudgetVector theta = budget_parameters_of(start);
    double current = budget_objective(labels, theta, prior);
    for (uint32_t iter = 0; iter < kBudgetMaxIters; ++iter) {
        BudgetVector grad{};
        std::array<BudgetVector, kBudgetParams> hess{};
        for (const auto& label : labels) {
            const uint32_t b = 1u + label.position;
            const double feat = double(label.feature);
            const double p = 1.0 / (1.0 + std::exp(-(theta[0] * feat + theta[b])));
            const double residual = p - (label.accepted ? 1.0 : 0.0);
            const double w = p * (1.0 - p);
            grad[0] += residual * feat;
            grad[b] += residual;
            hess[0][0] += w * feat * feat;
            hess[0][b] += w * feat;
            hess[b][0] += w * feat;
            hess[b][b] += w;
        }
        for (uint32_t i = 0; i < kBudgetParams; ++i) {
            const double prec = budget_prior_precision(i);
            grad[i] += prec * (theta[i] - prior[i]);
            hess[i][i] += prec;
        }
        const BudgetVector step = solve_spd_system(hess, grad);
        BudgetVector next{};
        double value = current;
        double scale = 1.0;
        bool moved = false;
        for (uint32_t halving = 0; halving < 30u && !moved; ++halving, scale *= 0.5) {
            for (uint32_t i = 0; i < kBudgetParams; ++i) {
                next[i] = theta[i] - scale * step[i];
            }
            value = budget_objective(labels, next, prior);
            moved = std::isfinite(value) && value <= current;
        }
        if (!moved) break;
        double largest = 0.0;
        for (uint32_t i = 0; i < kBudgetParams; ++i) {
            largest = std::max(largest, std::fabs(next[i] - theta[i]));
        }
        theta = next;
        current = value;
        if (largest < 1.0e-9) break;
    }
    Acceptance out{};
    out.slope = float(theta[0]);
    for (uint32_t pos = 0; pos < kPositions; ++pos) {
        out.intercepts[pos] = float(theta[1u + pos]);
    }
    return out;
}

void DFlash2VerifyBudget::observe(
    std::span<const float, kPositions> confidences,
    uint32_t verify_rows, uint32_t accepted, double milliseconds, bool record_labels) {
    require(verify_rows >= 1u && verify_rows <= kBlockRows && accepted < verify_rows,
        "invalid DFlash2VerifyBudget round outcome");
    if (std::isfinite(milliseconds) && milliseconds > 0.0) {
        double clamped_ms = milliseconds;
        if (cost_.weight > 0.0) {
            const double expected = std::max(double(costs()[verify_rows]), 1.0e-3);
            clamped_ms = std::clamp(milliseconds, 0.5 * expected, 2.0 * expected);
        }
        cost_.weight = kDecay * cost_.weight + 1.0;
        cost_.time = kDecay * cost_.time + clamped_ms;
        for (uint32_t r = 1u; r <= kBlockRows; ++r) {
            cost_.row_weight[r] *= kDecay;
            cost_.row_time[r] *= kDecay;
        }
        cost_.row_weight[verify_rows] += 1.0;
        cost_.row_time[verify_rows] += clamped_ms;
    }
    // Only positions actually verified against the target row (0 .. verify_rows - 2, up to the first rejection) receive labels.
    if (record_labels && verify_rows >= 2u) {
        const uint32_t last = std::min({accepted, verify_rows - 2u, kPositions - 1u});
        for (uint32_t pos = 0; pos <= last; ++pos) {
            const float c = confidences[pos];
            if (!(std::isfinite(c) && c >= 0.0f && c <= 1.0f)) continue;
            const Label label{pos, float(budget_logit(double(c))), pos < accepted};
            if (labels_.size() < kLabels) {
                labels_.push_back(label);
            } else {
                labels_[next_label_] = label;
                next_label_ = (next_label_ + 1u) % kLabels;
            }
        }
    }
    if ((++cycles_ % kRefitCycles) == 0u && !labels_.empty()) {
        acceptance_ = fit(labels(), acceptance_);
    }
}

} // namespace tokspur
