#pragma once

#include "tokspur/ane_drafter.hpp"
#include "tokspur/graph.hpp"
#include "tokspur/sampled_path.hpp"
#include "tokspur/speculative_controls.hpp"

#include <array>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tokspur {

struct DFlash2Options {
    DFlash2Precision precision = DFlash2Precision::q8_0;
    bool defer_context = false;
    bool bind_checkpoint_identity = true;
    uint32_t max_context = 65536;
    DFlash2TapDtype tap_dtype = DFlash2TapDtype::fp32;
    DFlash2ProposalSchedule proposal_schedule = DFlash2ProposalSchedule::stock;
    DFlash2AneMode ane_mode = DFlash2AneMode::off;
};

struct DFlash2DraftResult {
    std::array<uint32_t, 3> trace_sibling{};
    uint32_t trace_depth = 0;
    std::array<SampledProposalRow, 15> proposals{};
    std::array<float, 15> confidences{};
    uint32_t count = 0;
    uint32_t evaluated_proposals = 0;
    uint64_t proposal_begin_words = 0;
    SamplingRng random_after{0};
    BatchResult batch{};
};

// Host half of one draft. selector_out is the packed selector result (uint candidates[max_pos*16], float unary[max_pos*16], float edges[max_pos*16*16], max_pos = 7 or 15) whose candidates are token IDs in the full vocabulary, whichever draft vocabulary produced them. Each proposal carries the actual law it was drawn from; random_after has consumed one word per non-deterministic law.
struct DFlash2SelectorProposals {
    std::array<SampledProposalRow, 15> proposals{};
    std::array<float, 15> confidences{};
    SamplingRng random_after{0};
};
[[nodiscard]] DFlash2SelectorProposals dflash2_selector_proposals(std::span<const std::byte> selector_out, uint32_t count,
    uint32_t vocabulary, uint32_t base_position, uint32_t anchor_id, const SamplingPolicy& policy, const SamplingRng& after_anchor,
    DFlash2ProposalSchedule schedule = DFlash2ProposalSchedule::stock,
    Utf8MaskView mask_after_anchor = {});

// Compute deterministic, RNG-free expected controller confidences across evaluated positions by propagating exact SampledSparseLaw predecessor masses.
[[nodiscard]] std::array<float, 15> dflash2_selector_pre_draw_confidences(std::span<const std::byte> selector_out, uint32_t count,
    uint32_t vocabulary, uint32_t anchor_id, const SamplingPolicy& policy,
    DFlash2ProposalSchedule schedule = DFlash2ProposalSchedule::stock,
    Utf8MaskView mask_after_anchor = {});

// Adapted from incoai/splash 1.4.0 runtime/model/VerifyBudget.hpp (Apache-2.0).
class DFlash2VerifyBudget {
public:
    static constexpr uint32_t kPositions = 7;
    static constexpr uint32_t kBlockRows = 8;
    static constexpr uint32_t kLabels = 4096;
    static constexpr uint32_t kRefitCycles = 64;
    static constexpr uint32_t kExploreCycles = 32;
    static constexpr double kDecay = 0.97;
    static constexpr double kPriorCycles = 24.0;
    static constexpr double kPriorRowCycles = 6.0;
    static constexpr double kSlopePrecision = 50.0;
    static constexpr double kInterceptPrecision = 4.0;

    struct Acceptance {
        float slope = 0.7f;
        std::array<float, kPositions> intercepts{0.0f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f};
    };

    struct Label {
        uint32_t position = 0;
        float feature = 0.0f;
        bool accepted = false;
    };

    DFlash2VerifyBudget() = default;
    DFlash2VerifyBudget(const DFlash2VerifyBudget&) = default;
    DFlash2VerifyBudget& operator=(const DFlash2VerifyBudget&) = default;
    DFlash2VerifyBudget(DFlash2VerifyBudget&& other) noexcept;
    DFlash2VerifyBudget& operator=(DFlash2VerifyBudget&& other) noexcept;

    static double seed_cost(uint32_t rows);
    static Acceptance fit(std::span<const Label> labels, const Acceptance& start);

    [[nodiscard]] const Acceptance& acceptance() const noexcept { return acceptance_; }
    [[nodiscard]] uint64_t cycles() const noexcept { return cycles_; }
    [[nodiscard]] size_t label_count() const noexcept { return labels_.size(); }
    [[nodiscard]] std::vector<Label> labels() const;
    [[nodiscard]] bool explores() const noexcept { return (cycles_ % kExploreCycles) == (kExploreCycles - 1u); }
    [[nodiscard]] std::array<float, kBlockRows + 1> costs() const;
    [[nodiscard]] uint32_t choose_verify_rows(std::span<const float, kPositions> confidences, uint32_t max_rows) const;

    void observe(std::span<const float, kPositions> confidences, uint32_t verify_rows, uint32_t accepted,
                 double milliseconds, bool record_labels = true);
    void reset() noexcept {
        acceptance_ = Acceptance{};
        cost_ = CostStats{};
        labels_.clear();
        next_label_ = 0;
        cycles_ = 0;
    }

private:
    // The live drafter reserves snapshot label capacity at admission.
    friend class DFlash2Drafter;
    struct CostStats {
        double weight = 0.0;
        double time = 0.0;
        std::array<double, kBlockRows + 1> row_weight{};
        std::array<double, kBlockRows + 1> row_time{};
    };

    Acceptance acceptance_{};
    CostStats cost_{};
    std::vector<Label> labels_{};
    size_t next_label_ = 0;
    uint64_t cycles_ = 0;
};

inline DFlash2VerifyBudget::DFlash2VerifyBudget(DFlash2VerifyBudget&& other) noexcept
    : acceptance_(std::exchange(other.acceptance_, Acceptance{})),
      cost_(std::exchange(other.cost_, CostStats{})),
      labels_(std::move(other.labels_)),
      next_label_(std::exchange(other.next_label_, 0)),
      cycles_(std::exchange(other.cycles_, 0)) {}

inline DFlash2VerifyBudget& DFlash2VerifyBudget::operator=(DFlash2VerifyBudget&& other) noexcept {
    if (this != &other) {
        acceptance_ = std::exchange(other.acceptance_, Acceptance{});
        cost_ = std::exchange(other.cost_, CostStats{});
        labels_ = std::move(other.labels_);
        next_label_ = std::exchange(other.next_label_, 0);
        cycles_ = std::exchange(other.cycles_, 0);
    }
    return *this;
}

// Causal measured verification-width callback: receives (base_position, first_7_pre_draw_confidences, max_rows_cap)
// and must return an integer in [1, max_rows_cap] depending only on committed prefix data and causal controller state
// (never peeking at future proposal RNG draws).
using DFlash2MeasuredBudget = std::function<uint32_t(uint32_t, std::span<const float, 7>, uint32_t)>;

struct DFlash2ControllerState {
    DFlash2VerifyBudget verify_budget{};
    uint32_t consecutive_full_accepts = 0;
    bool optimistic_burst = true;
};

struct DFlash2VerifyRowSelectionOptions {
    uint32_t base_position = 0;
    uint32_t evaluated_proposals = 7;
    uint32_t max_verify_rows = 8;
    bool adaptive_budget = true;
    bool qwen4_adaptive = false;
};

[[nodiscard]] uint32_t dflash2_choose_verify_rows(std::span<const float, 15> confidences,
    const DFlash2VerifyBudget& verify_budget, const DFlash2VerifyRowSelectionOptions& options,
    const DFlash2MeasuredBudget& measured_budget = {});

struct DFlash2AdaptiveSelectorProposals {
    std::array<SampledProposalRow, 15> proposals{};
    std::array<float, 15> confidences{};
    uint32_t count = 0;
    SamplingRng random_after{0};
};

// Causal adaptive proposal selection: at positive temperature, choose the verification width from RNG-free pre-draw confidences before touching after_anchor, then draw only active_k = verify_rows - 1 proposals with zero RNG rewind.
[[nodiscard]] DFlash2AdaptiveSelectorProposals dflash2_adaptive_selector_proposals(
    std::span<const std::byte> selector_out, uint32_t evaluated_count, uint32_t vocabulary,
    uint32_t base_position, uint32_t anchor_id, const SamplingPolicy& policy, const SamplingRng& after_anchor,
    const DFlash2VerifyBudget& verify_budget, const DFlash2VerifyRowSelectionOptions& selection_options,
    const DFlash2MeasuredBudget& measured_budget = {},
    DFlash2ProposalSchedule schedule = DFlash2ProposalSchedule::stock,
    Utf8MaskView mask_after_anchor = {});

// The caller owns the fixed scratch allocation. Pending rows never borrow the target's reusable tap storage.
class DFlash2ContextStage {
public:
    void prepare(GpuView storage, uint32_t width, uint32_t max_rows = 8, DFlash2TapDtype tap_dtype = DFlash2TapDtype::fp32);
    void stage(MetalGraph& gpu, GpuView source, uint32_t rows, uint32_t start);
    void truncate(uint32_t position) noexcept;
    void clear() noexcept { rows_ = start_ = 0; }
    [[nodiscard]] GpuView storage() const noexcept { return storage_; }
    [[nodiscard]] uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] uint32_t start() const noexcept { return start_; }
    [[nodiscard]] DFlash2TapDtype tap_dtype() const noexcept { return tap_dtype_; }
private:
    GpuView storage_{};
    uint32_t width_ = 0, rows_ = 0, start_ = 0, max_rows_ = 8;
    DFlash2TapDtype tap_dtype_ = DFlash2TapDtype::fp32;
};

// Intersect one natural commit (or its omitted prefix) with the requested
// absolute window. Never change the dimensions of a parent projection.
struct DFlash2PrefillSpan {
    uint32_t offset = 0, count = 0;
};
[[nodiscard]] constexpr DFlash2PrefillSpan dflash2_prefill_span(
        uint32_t cut, uint32_t window, uint32_t base, uint32_t rows) noexcept {
    if (base >= cut) return {};
    const uint32_t first = cut - std::min(window, cut);
    const uint32_t lo = std::max(base, first) - base;
    const uint32_t hi = std::min(rows, cut - base);
    return lo < hi ? DFlash2PrefillSpan{lo, hi - lo} : DFlash2PrefillSpan{};
}

class DFlash2Drafter {
public:
    using EmbedFn = std::function<void(uint32_t token_id, std::span<float> destination)>;

    DFlash2Drafter(MetalGraph& gpu, const std::filesystem::path& directory, GpuView borrowed_output_weight,
                   uint32_t known_token_capacity, const EmbedFn& embed_token,
                   const DFlash2Options& options);

    DFlash2Drafter(MetalGraph& gpu, const std::filesystem::path& directory, GpuView borrowed_output_weight,
                   uint32_t known_token_capacity, const EmbedFn& embed_token,
                   DFlash2Precision precision = DFlash2Precision::q8_0, bool defer_context = false,
                   bool bind_checkpoint_identity = true, uint32_t max_context = 65536,
                   DFlash2TapDtype tap_dtype = DFlash2TapDtype::fp32,
                   DFlash2ProposalSchedule proposal_schedule = DFlash2ProposalSchedule::stock,
                   DFlash2AneMode ane_mode = DFlash2AneMode::off);
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    void reset() noexcept;
    [[nodiscard]] uint32_t first_absolute_position() const noexcept { return context_len_ - cache_rows(); }
    [[nodiscard]] uint32_t cache_rows() const noexcept { return std::min(context_len_, sliding_window_); }
    [[nodiscard]] bool ring_window_clean() const noexcept;
    [[nodiscard]] uint64_t ssd_cache_bytes(uint32_t rows) const;
    [[nodiscard]] uint64_t ssd_cache_bytes() const { return ssd_cache_bytes(cache_rows()); }
    bool read_ssd_cache_span(uint64_t offset, std::span<std::byte> target);
    bool write_ssd_cache_span(uint32_t first, uint32_t rows, uint64_t offset, std::span<const std::byte> source);
    void truncate(uint32_t position);
    void set_max_drafts(uint32_t max_drafts);
    [[nodiscard]] uint32_t max_drafts() const noexcept { return max_drafts_; }
    [[nodiscard]] uint32_t checkpoint_block_size() const noexcept { return checkpoint_block_size_; }
    [[nodiscard]] uint32_t effective_max_drafts() const noexcept;
    [[nodiscard]] uint32_t burst_max_drafts() const noexcept;
    void reset_burst_streak() noexcept { consecutive_full_accepts_ = 0; optimistic_burst_ = false; }
    void note_lookup_round(uint32_t proposed, uint32_t accepted, bool stopped) noexcept;
    void configure_draft_vocab_slice(uint32_t slice_vocab);
    [[nodiscard]] uint32_t draft_vocab_slice() const noexcept { return active_output_vocab_ < vocab_size_ ? active_output_vocab_ : 0u; }
    [[nodiscard]] uint32_t active_output_vocabulary() const noexcept { return active_output_vocab_; }
    // Gathered draft vocabulary: draft over these token IDs (strictly ascending, a multiple of 32 in [256, vocabulary)) instead of the first N. It replaces any slice, and a later configure_draft_vocab_slice replaces it.
    void configure_draft_vocab_gather(std::span<const uint32_t> token_ids, bool prompt_delta = false);
    void refresh_prompt_vocab(std::span<const uint32_t> context);
    [[nodiscard]] uint32_t prompt_vocab_rows() const noexcept { return prompt_rows_; }
    [[nodiscard]] bool prompt_full_head() const noexcept { return prompt_full_head_; }
    [[nodiscard]] std::span<const uint32_t> draft_vocab_gather() const noexcept { return draft_token_ids_; }

    // One preallocated Metal checkpoint. Arm after restoring the parent's
    // prefix, before committing any input. The caller owns target state and
    // must refresh the prompt vocabulary for the restored prefix + suffix.
    [[nodiscard]] uint64_t prefill_point_bytes() const;
    void prepare_prefill_point(uint64_t byte_budget);
    BatchResult begin_prefill_point(uint32_t cut, uint32_t end);
    [[nodiscard]] uint32_t prefill_point_position() const noexcept;
    uint32_t restore_prefill_point();
    void discard_prefill_point() noexcept;

    // The active context and its prefill point already fund slot zero.
    // Switching requires a drained packet boundary. Reset affects only the
    // selected slot. Both byte counts include the extra host metadata.
    [[nodiscard]] uint64_t live_lane_bytes(uint32_t count) const;
    [[nodiscard]] uint64_t prepare_live_lanes(uint32_t count, uint64_t byte_budget);
    void select_live_lane(uint32_t slot);

    // Seal the committed physical frontier independently of the pre-header
    // point. The caller excludes borrowers before replacing a snapshot.
    // Pending taps are committed once at their original projection width.
    void capture_live_latest_point();
    [[nodiscard]] uint32_t live_latest_point_position() const noexcept;

    // The caller pins and validates the parent generation before selecting
    // an empty child. Leave both sealed points intact for later siblings.
    // Returns physical ring bytes copied on Metal.
    [[nodiscard]] uint64_t inherit_live_prompt(uint32_t parent_slot, uint32_t cut, bool latest = false);

    // Reuse the selected lane's discarded marker storage for a full prompt.
    // Capture after flushing pending taps. Restore at a fresh request boundary
    // instead of reset(), discarding the prior generation's pending taps.
    // Each direction copies ssd_cache_bytes(sliding_window()) physical bytes.
    void capture_live_repeat_point();
    [[nodiscard]] uint32_t live_repeat_point_position() const noexcept;
    [[nodiscard]] uint32_t restore_live_repeat_point();

    // One immutable worker-wide page. Neither switching lanes nor resetting
    // a request can revoke it. The caller pins it from plan through reset.
    // Restore replaces only the selected lane's ring, pending taps and marker.
    void capture_live_page();
    [[nodiscard]] uint32_t live_page_position() const noexcept;
    [[nodiscard]] uint32_t restore_live_page();
    void discard_live_page() noexcept;

    void stage_context_commit(GpuView captured_target_hidden, uint32_t rows, uint32_t start_position);
    BatchResult flush_context();
    BatchResult commit_context(GpuView captured_target_hidden, uint32_t rows, uint32_t start_position,
                               uint64_t remaining_after = 0);

    DFlash2DraftResult draft_block(uint32_t k, uint32_t base_position, uint32_t anchor_id,
                                   std::span<const float> anchor_row, SamplingPolicy policy,
                                   const SamplingRng& after_anchor, bool adaptive_budget = true,
                                   uint32_t max_verify_rows = 8u,
                                   Utf8MaskView mask_after_anchor = {});

    DFlash2DraftResult draft_block8(uint32_t k, uint32_t base_position, uint32_t anchor_id,
                                    std::span<const float> anchor_row, SamplingPolicy policy,
                                    const SamplingRng& after_anchor, bool adaptive_budget = true,
                                    uint32_t max_verify_rows = 8u,
                                    Utf8MaskView mask_after_anchor = {});

    void observe_verify_round(std::span<const float, DFlash2VerifyBudget::kPositions> confidences,
                              uint32_t verify_rows, uint32_t accepted, double milliseconds,
                              bool record_labels = true);
    void observe_verify_round_any(std::span<const float> confidences,
                                  uint32_t verify_rows, uint32_t accepted, double milliseconds,
                                  bool record_labels = true);

    [[nodiscard]] const DFlash2VerifyBudget& verify_budget() const noexcept { return verify_budget_; }
    [[nodiscard]] uint32_t consecutive_full_accepts() const noexcept { return consecutive_full_accepts_; }
    [[nodiscard]] bool optimistic_burst() const noexcept { return optimistic_burst_; }
    [[nodiscard]] DFlash2ControllerState controller_state() const {
        return {verify_budget_, consecutive_full_accepts_, optimistic_burst_};
    }
    void set_controller_state(DFlash2ControllerState state) {
        // Preserve live label storage when the incoming controller is smaller.
        if (live_lanes_ && verify_budget_.labels_.capacity() > state.verify_budget.labels_.capacity())
            verify_budget_ = state.verify_budget;
        else
            verify_budget_ = std::move(state.verify_budget);
        consecutive_full_accepts_ = state.consecutive_full_accepts;
        optimistic_burst_ = state.optimistic_burst;
    }
    void reset_controller_state() noexcept {
        verify_budget_.reset();
        consecutive_full_accepts_ = 0;
        optimistic_burst_ = true;
    }
    void set_verify_budget(DFlash2VerifyBudget budget) {
        set_controller_state({std::move(budget), 0, true});
    }
    void reset_verify_budget() noexcept { reset_controller_state(); }
    using MeasuredBudget = DFlash2MeasuredBudget;
    void set_measured_budget(MeasuredBudget callback) { measured_budget_ = std::move(callback); }
    void set_adaptive_budget(bool enabled) noexcept { adaptive_budget_ = enabled; }
    [[nodiscard]] bool adaptive_budget() const noexcept { return adaptive_budget_; }

    [[nodiscard]] DFlash2Precision precision() const noexcept { return precision_; }
    [[nodiscard]] DFlash2TapDtype tap_dtype() const noexcept { return tap_dtype_; }
    [[nodiscard]] DFlash2ProposalSchedule proposal_schedule() const noexcept { return proposal_schedule_; }
    [[nodiscard]] DFlash2AneMode ane_mode() const noexcept { return ane_mode_; }
    [[nodiscard]] double ane_residency_fraction() const noexcept { return ane_residency_fraction_; }
    void set_proposal_schedule(DFlash2ProposalSchedule schedule);
    void seal_execution_configuration() noexcept { execution_configuration_sealed_ = true; }
    [[nodiscard]] bool execution_configuration_sealed() const noexcept { return execution_configuration_sealed_; }
    [[nodiscard]] bool deferred_context() const noexcept { return defer_context_; }
    [[nodiscard]] uint32_t deferred_context_rows() const noexcept { return pending_context_.rows(); }
    [[nodiscard]] std::span<const uint32_t> target_layer_ids() const noexcept { return target_layer_ids_; }
    [[nodiscard]] uint32_t context_len() const noexcept { return context_len_; }
    [[nodiscard]] uint32_t max_context() const noexcept { return max_context_; }
    [[nodiscard]] uint32_t sliding_window() const noexcept { return sliding_window_; }
    [[nodiscard]] uint32_t mask_token_id() const noexcept { return mask_token_id_; }
    [[nodiscard]] uint32_t vocabulary() const noexcept { return vocab_size_; }
    [[nodiscard]] uint64_t weight_bytes() const noexcept { return weight_bytes_; }
    [[nodiscard]] uint64_t workspace_bytes() const noexcept { return workspace_bytes_; }
    [[nodiscard]] uint32_t priming_batch_capacity() const noexcept { return priming_cap_; }
    [[nodiscard]] uint64_t priming_batch_bytes() const noexcept { return priming_batch_bytes_; }
    [[nodiscard]] const std::string& checkpoint_sha256() const noexcept { return checkpoint_sha256_; }
    // K/V ring representation identity (config, ANE mode, precision, tap dtype, V layout, and safetensors weights).
    [[nodiscard]] const std::string& state_identity_sha256() const noexcept { return state_identity_sha256_; }

private:
    static constexpr uint32_t kMaxSlidingWindow = 2048u;
    static constexpr uint32_t kInvalidRingPos = UINT32_MAX;

    struct RestoreCursor {
        bool active = false;
        uint32_t first = 0;
        uint32_t rows = 0;
        uint64_t next_offset = 0;
    };

    struct PrefillPoint;
    std::unique_ptr<PrefillPoint> prefill_point_;
    struct LiveLanes;
    std::unique_ptr<LiveLanes> live_lanes_;
    void copy_live_window(const PrefillPoint& point, bool restoring);
    void capture_live_window(PrefillPoint& point);
    void invalidate_latest_after(uint32_t position) noexcept;
    void restore_live_window(const PrefillPoint& point);

    friend struct DFlash2RingWriteFailureGuard;

    void dense_proj(GpuView matrix, GpuRowsF32 in, GpuRowsF32 out, bool swiglu = false);
    void release_draft_vocab_gather();
    void drain_staged_ane_prime() noexcept;
    void invalidate_all_ring_slots() noexcept;
    void invalidate_ring_slots(uint32_t start_position, uint32_t rows) noexcept;
    void invalidate_ring_positions_from(uint32_t start_position) noexcept;
    void mark_ring_slots_valid(uint32_t start_position, uint32_t rows) noexcept;
    void latch_ring_write_fault() noexcept;
    void maybe_clear_ring_fault_on_full_window() noexcept;
    void encode_context_commit_chunk(GpuView captured_target_hidden, uint32_t rows, uint32_t start_position,
                                     PrefillPoint* destination = nullptr);
    void launch_staged_ane_prime(uint32_t rows, uint32_t start_position);
    BatchResult await_staged_ane_prime();
    void encode_ane_context_kv_scatter(GpuView prime_out_view, uint32_t bucket_n, uint32_t rows, uint32_t start_position);

    DFlash2Precision precision_ = DFlash2Precision::q8_0;
    DFlash2TapDtype tap_dtype_ = DFlash2TapDtype::fp32;
    DFlash2ProposalSchedule proposal_schedule_ = DFlash2ProposalSchedule::stock;
    DFlash2AneMode ane_mode_ = DFlash2AneMode::off;
    double ane_residency_fraction_ = 0.0;
    bool causal_ = false;
    bool defer_context_ = false;
    DFlash2ContextStage pending_context_;
    struct LayerGpu {
        GpuView input_norm{};
        GpuView attn_conv_base{};
        GpuView attn_conv_proj{};
        GpuView qkv_proj{};
        GpuView kv_proj{};
        GpuView qk_norm_freq{};
        GpuView o_proj{};
        GpuView post_attn_norm{};
        GpuView mlp_conv_base{};
        GpuView mlp_conv_proj{};
        GpuView gate_proj{};
        GpuView up_proj{};
        GpuView down_proj{};
        GpuView ring_k{};
        GpuView ring_v{};
    };

    MetalGraph& gpu_;
    GpuView borrowed_output_weight_{};
    GpuView active_output_weight_{};
    uint32_t active_output_vocab_ = 248320;
    std::vector<uint32_t> draft_token_ids_; // Row r of a gathered active_output_weight_ is token draft_token_ids_[r]; empty otherwise.
    GpuView gathered_output_weight_{};
    GpuView prompt_weight_{};
    uint32_t prompt_rows_ = 0;
    bool prompt_full_head_ = false;
    std::vector<uint32_t> prompt_ids_;
    GpuView draft_row_token_ids_{};
    uint32_t max_drafts_ = 7;
    uint32_t checkpoint_block_size_ = 8;
    uint32_t consecutive_full_accepts_ = 0;

    uint32_t query_width() const { return q_heads_ * head_dim_; }
    uint32_t kv_width() const { return kv_heads_ * head_dim_; }
    uint32_t qkv_width() const { return query_width() + 2 * kv_width(); }
    uint32_t conv_width() const { return hidden_size_ / 4; }
    uint32_t hidden_size_ = 2560;
    uint32_t intermediate_size_ = 7680;
    uint32_t num_layers_ = 5;
    uint32_t q_heads_ = 32;
    uint32_t kv_heads_ = 8;
    uint32_t head_dim_ = 128;
    uint32_t sliding_window_ = 2048;
    uint32_t vocab_size_ = 248320;
    uint32_t mask_token_id_ = 248077;
    uint32_t selector_rank_ = 256;
    uint32_t selector_top_k_ = 16;
    uint32_t priming_cap_ = 2048;
    float rms_eps_ = 1e-6f;
    float rope_theta_ = 10000.0f;

    std::vector<uint32_t> target_layer_ids_;
    std::vector<float> mask_embedding_;
    std::vector<float> host_input_8_;
    std::vector<std::byte> host_selector_out_;
    std::string checkpoint_sha256_;
    std::string state_identity_sha256_;

    GpuView fc_proj_{};
    GpuView hidden_norm_{};
    GpuView final_norm_{};
    GpuView selector_proj_{};
    GpuView predecessor_codebook_{};
    GpuView successor_codebook_{};
    std::vector<LayerGpu> layers_;

    GpuView prime_projected_{};
    GpuView prime_hidden_{};
    GpuView prime_kv_{};

    std::array<GpuView, 2> draft_hidden_{};
    GpuView draft_norm_{};
    GpuView draft_dynamic_{};
    GpuView draft_conv_{};
    GpuView draft_qkv_{};
    GpuView draft_queries_{};
    GpuView draft_query_keys_{};
    GpuView draft_query_values_{};
    GpuView draft_partials_{};
    GpuView draft_attn_out_{};
    GpuView draft_proj_{};
    GpuView draft_residual_{};
    GpuView draft_inter_{};
    GpuView draft_final_{};
    GpuView draft_logits_7_{};
    GpuView draft_selector_hidden_7_{};
    GpuView draft_top_ids_{};
    GpuView draft_top_vals_{};
    GpuView draft_selector_out_{};

    std::array<float, 64> inv_freq_{};
    std::unique_ptr<CoreMlAneDrafter> ane_prime32_;
    std::unique_ptr<CoreMlAneDrafter> ane_prime512_;
    std::unique_ptr<CoreMlAneDrafter> ane_full_;

    std::unique_ptr<IosurfaceMetalTensor> ane_prime32_in_;
    std::unique_ptr<IosurfaceMetalTensor> ane_prime32_out_;
    GpuView ane_prime32_in_view_{};
    GpuView ane_prime32_out_view_{};

    uint32_t ane_prime512_slots_ = 0;
    std::array<std::unique_ptr<IosurfaceMetalTensor>, 2> ane_prime512_in_{};
    std::array<std::unique_ptr<IosurfaceMetalTensor>, 2> ane_prime512_out_{};
    std::array<GpuView, 2> ane_prime512_in_views_{};
    std::array<GpuView, 2> ane_prime512_out_views_{};

    std::future<AnePredictResult> ane_staged_future_;
    uint32_t ane_staged_rows_ = 0;
    BatchResult ane_staged_pack_batch_{};

    std::vector<std::unique_ptr<IosurfaceMetalTensor>> ane_ring_k_;
    std::vector<std::unique_ptr<IosurfaceMetalTensor>> ane_ring_v_;
    std::unique_ptr<IosurfaceMetalTensor> ane_hidden_in_;
    std::unique_ptr<IosurfaceMetalTensor> ane_rope_cos_;
    std::unique_ptr<IosurfaceMetalTensor> ane_rope_sin_;
    std::unique_ptr<IosurfaceMetalTensor> ane_attn_mask_;
    std::unique_ptr<IosurfaceMetalTensor> ane_draft_final_;
    std::unique_ptr<IosurfaceMetalTensor> ane_selector_hidden_7_;

    std::vector<GpuView> owned_views_;
    uint64_t weight_bytes_ = 0;
    uint64_t workspace_bytes_ = 0;
    uint64_t priming_batch_bytes_ = 0;
    uint32_t context_len_ = 0;
    std::array<uint32_t, kMaxSlidingWindow> ring_slot_pos_{};
    RestoreCursor restore_cursor_{};
    bool ring_faulted_ = false;
    bool execution_configuration_sealed_ = false;
    uint32_t max_context_ = 65536;
    bool adaptive_budget_ = false;
    bool optimistic_burst_ = true;
    DFlash2VerifyBudget verify_budget_{};
    MeasuredBudget measured_budget_;
};

} // namespace tokspur
