// Explicit DFlash2 block-8 non-causal masked speculative controller.
if (dflash2 && mtp_depth == 7) {
    const auto round_started = Clock::now();
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
    const auto round_dispatches_before = gpu.lifetime_dispatches();
    const auto round_commands_before = gpu.lifetime_command_buffers();
    const auto round_barriers_before = gpu.lifetime_barriers();
#endif
    const auto prime_before = mtp_prime_gpu_ms;
    const auto base = stack.position();
    const auto* pending = mtp_anchor.peek(base);
    require(sampler.matches(base) && dflash2->context_len() == base, "DFlash2 frontier differs");
    const bool is_v2 = mtp_request_carry && mtp_generation.is_v2();
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
    CarrierAction carrier_action(gpu, stack, carrier_mode, is_v2, !carrier_capture_path.empty(), mtp_generation.controller_state(), false, &carrier_packet_tail);
#endif
    auto random = sampler.random();
    const auto& current = retained.get(base);
    auto anchor = pending ? pending->id : sample(sampling_distribution(current.logits, sampler.options().policy, sampler.utf8_mask_view()), random);
    if (plain_start && generated.empty()) {
        ++agent_plain_starts;
        require(!pending && current.logits.size()==shape.vocabulary, "plain start requires target logits");
        if (std::find(start_frames.begin(),start_frames.end(),anchor)!=start_frames.end()) {
            // Choose before drafting. Removing the marker from the text later
            // would waste a position and leave a different committed history.
            anchor = agent_plain_token(current.logits, start_frames);
            ++agent_start_reselections;
        }
    }
    const uint8_t utf8_after_anchor = utf8_mask.advance_committed(sampler.utf8_state(), anchor);
    const auto anchor_score = pending ? pending->source_logit : current.logits[anchor];
    const bool anchor_stop = std::find(job.stops.begin(), job.stops.end(), anchor) != job.stops.end();
    const auto* carried_metrics = pending ? mtp_anchor.peek_metrics(base) : nullptr;
    const AnchorEntropyMetrics anchor_metrics = carried_metrics
        ? *carried_metrics
        : ((!pending && !current.logits.empty())
            ? compute_anchor_entropy_metrics(current.logits, sampler.options().policy)
            : AnchorEntropyMetrics{});
    const uint32_t burst_cap_k = measured_controller ? std::min(7u, dflash2->max_drafts()) : dflash2->effective_max_drafts();
    const uint32_t max_overflow_cap = dflash2_verify16 ? 15u : 7u;
    const AnchorWidthGate width_gate = decide_anchor_width_gate(
        anchor_metrics, mtp_depth, mtp_lookup_mode != MtpLookupMode::off,
        (dflash2_verify16 && burst_cap_k > 7u) ? 16u : 8u);
    MeasuredRoundObserver measured_observer(
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        carrier_mode == CarrierDiagnosticMode::off ? measured_controller.get() : nullptr, carrier_cost_replay,
#else
        measured_controller.get(),
#endif
        &mtp_generation.controller_state(), base, round_started, mtp_proposed, mtp_accepted,
        measured_packet_tail, generated, stop_id, job.generate);
    const uint32_t compute_remaining = is_v2 ? mtp_generation.compute_remaining() : (job.generate - i);
    const uint32_t max_context_steps = base < shape.attention.capacity ? (shape.attention.capacity - base) : 0u;
    const auto measured_action = measured_controller && dflash2_auto_draft && compute_remaining >= 2 && max_context_steps >= 2
        ? measured_controller->before_draft(base, std::min({verify_cost_profile->maximum_rows(), compute_remaining, max_context_steps})).rows : 0u;
    const bool is_ordinary_step = compute_remaining < 2 || max_context_steps < 2 || anchor_stop || measured_action == 1;

    if (is_ordinary_step) {
        dflash2->reset_burst_streak();
        {
            struct OrdinaryStepFlagGuard {
                bool& flag;
                ~OrdinaryStepFlagGuard() { flag = false; }
            } flag_guard{dflash2_ordinary_step};
            dflash2_ordinary_step = geometry.fused_projections;
            advance(anchor, live_prompt_marker.has_value());
        }
        sampler.publish(std::move(random));
        if (pending) ++mtp_carried_anchors;
        static_cast<void>(mtp_anchor.clear());
        generated.push_back(Json::integer(anchor));
        const auto& committed = retained.get(stack.position());
        batch_wall += milliseconds(round_started);
        batch_gpu += committed.batch.gpu_ms + mtp_prime_gpu_ms - prime_before;
        { TOKSPUR_CARRIER_PHASE(publication);
        std::cout << decorate(Json(Json::Object{{"event", Json("token")}, {"id", Json::integer(anchor)},
            {"source_logit", number(anchor_score)}, {"committed_prefix", Json::integer(stack.position())},
            {"entropy_words", Json::integer(sampler.random().words_consumed())}, {"gpu_profile", Json()}})).dump() << std::endl; }
        if (is_v2) {
            mtp_generation.commit_round(1, std::span(&anchor, 1), std::span(&anchor_score, 1),
                                       base, stack.position(), 1, anchor_stop, max_overflow_cap);
        }
        if (anchor_stop) {
            stop_id = anchor;
            retained.stopped(anchor);
            if (is_v2) mtp_generation.mark_stop_drained();
            break;
        }
        continue;
    }

    const bool apply_anchor_gate = dflash2_anchor_gate && dflash2->adaptive_budget();
    const uint32_t gated_cap_k = ((apply_anchor_gate && width_gate.max_dflash2_verify_rows <= 8u) || !dflash2_verify16)
        ? std::min(7u, burst_cap_k)
        : std::min(15u, burst_cap_k);
    const uint32_t max_k = std::min({gated_cap_k, compute_remaining - 1u, max_context_steps - 1u});
    const uint32_t lookup_max_k = std::min(7u, max_k);
    dequantize(token_table.type, files.tensor_bytes(token_table.name).subspan(uint64_t(anchor) * row_bytes, row_bytes),
        std::span(mtp_candidate_rows).first(channels));

    uint32_t lookup_bypass_k = 0;
    std::array<uint32_t, 7> lookup_proposed{};
    if (mtp_lookup && mtp_lookup_valid) {
        require(mtp_lookup->committed_length() == base, "DFlash2 lookup prefix differs from target frontier");
        mtp_lookup->append(mtp_lookup->epoch(), base, std::span(&anchor, 1));
        const bool allow_lkp = !apply_anchor_gate || (width_gate.allow_lookup && width_gate.max_lookup_width >= 1);
        const uint32_t max_lkp_w = !apply_anchor_gate ? lookup_max_k : width_gate.max_lookup_width;
        if (max_k <= 7u && allow_lkp && lookup_max_k >= 1) {
            const auto prop = mtp_lookup->propose(mtp_lookup->epoch(), base + 1);
            if (prop.outcome == LookupOutcome::proposed && prop.count >= 1) {
                const uint32_t limit = std::min({prop.count, lookup_max_k, max_lkp_w});
                uint32_t usable = 0;
                uint8_t lkp_utf8 = utf8_after_anchor;
                for (uint32_t t = 0; t < limit; ++t) {
                    if (sampler.options().policy.temperature > 0 && utf8_mask.enabled() &&
                        !utf8_mask.allows(lkp_utf8, prop.tokens[t])) {
                        break;
                    }
                    lookup_proposed[t] = prop.tokens[t];
                    usable = t + 1;
                    lkp_utf8 = utf8_mask.advance_committed(lkp_utf8, prop.tokens[t]);
                    if (std::find(job.stops.begin(), job.stops.end(), prop.tokens[t]) != job.stops.end()) {
                        break;
                    }
                }
                if (usable >= 2 || (usable == 1 && lookup_max_k == 1)) {
                    lookup_bypass_k = usable;
                }
            }
        }
    }

    const bool lookup_round = lookup_bypass_k > 0;
    PleAsyncScopeGuard ple_guard;
    NgramHistory ple_hist{};
    DFlash2DraftResult draft{};
    double draft_wall = 0.0;
    double draft_gpu = 0.0;
    if (lookup_round) {
        if (dflash2->deferred_context()) {
            const auto flush_started = Clock::now();
            mtp_prime_gpu_ms += dflash2->flush_context().gpu_ms;
            mtp_prime_wall_ms += milliseconds(flush_started);
        }
        const auto head_started = Clock::now();
        measured_observer.drafted_rows = lookup_bypass_k + 1;
        draft.count = lookup_bypass_k;
        draft.evaluated_proposals = lookup_bypass_k;
        draft.proposal_begin_words = random.words_consumed();
        draft.random_after = random;
        for (uint32_t t = 0; t < lookup_bypass_k; ++t) {
            const uint32_t tok = lookup_proposed[t];
            draft.proposals[t] = SampledProposalRow{
                base + 1u + t,
                t == 0u ? anchor : lookup_proposed[t - 1u],
                tok,
                SampledSparseLaw::from_grid_units(
                    shape.vocabulary, std::span(&tok, 1), std::span(&sampled_path_grid_size, 1)),
            };
            draft.confidences[t] = 1.0f;
        }
        draft_wall = milliseconds(head_started);
    } else {
        if (ple_async) {
            ple_hist = stack.committed_history();
            ple_guard.start(*ple_async, ple_hist, std::span(&anchor, 1), std::span(mtp_candidate_memory).first(channels));
        }
        const auto head_started = Clock::now();
        measured_observer.drafted_rows = max_k + 1;
        const uint32_t cap_verify_rows = apply_anchor_gate ? width_gate.max_dflash2_verify_rows : (1u + max_k);
        draft = dflash2->draft_block(max_k, base, anchor, std::span(mtp_candidate_rows).first(channels),
            sampler.options().policy, random, dflash2->adaptive_budget(), cap_verify_rows,
            {&utf8_mask, utf8_after_anchor});
        if (measured_controller) {
            measured_observer.probabilities = dflash_measured_probabilities(
                *dflash2, std::span<const float, 7>(draft.confidences.data(), 7));
        }
        draft_wall = milliseconds(head_started);
        draft_gpu = draft.batch.gpu_ms;
        if (ple_async) {
            ple_hist = ple_guard.finish();
        }
    }
    const auto observation_ms = [&](double wall) {
        if (measured_controller) return 0.0;
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        if (carrier_cost_replay.enabled()) return carrier_cost_replay.observation(mtp_generation.id(), base, wall);
#endif
        return dflash2_observation_ms(wall, sampler.options().policy.temperature == 0.0);
    };
    const uint32_t k = draft.count;
    if (!lookup_round) {
        mtp_head_calls += k;
        mtp_head_gpu_ms += draft_gpu;
        mtp_head_wall_ms += draft_wall;
    }
    mtp_proposed += k;

    if (k == 0u) {
        if (mtp_lookup && mtp_lookup_valid) {
            static_cast<void>(mtp_lookup->truncate(mtp_lookup->epoch(), base));
        }
        advance(anchor, live_prompt_marker.has_value());
        sampler.publish(std::move(random));
        if (pending) ++mtp_carried_anchors;
        static_cast<void>(mtp_anchor.clear());
        generated.push_back(Json::integer(anchor));
        const auto& committed = retained.get(stack.position());
        const double round_wall = milliseconds(round_started);
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        if (carrier_mode == CarrierDiagnosticMode::off) {
#endif
        dflash2->observe_verify_round_any(draft.confidences, 1u, 0u, observation_ms(round_wall), true);
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        }
#endif
        batch_wall += round_wall;
        batch_gpu += committed.batch.gpu_ms + draft_gpu + mtp_prime_gpu_ms - prime_before;
        { TOKSPUR_CARRIER_PHASE(publication);
        std::cout << decorate(Json(Json::Object{{"event", Json("token")}, {"id", Json::integer(anchor)},
            {"source_logit", number(anchor_score)}, {"committed_prefix", Json::integer(stack.position())},
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
            // This draft updates the controller but has no mtp_round record.
            {"round_wall_ms", number(round_wall)},
#endif
            {"entropy_words", Json::integer(sampler.random().words_consumed())}, {"gpu_profile", Json()}})).dump() << std::endl; }
        if (is_v2) {
            mtp_generation.commit_round(1, std::span(&anchor, 1), std::span(&anchor_score, 1),
                                       base, stack.position(), 1, false, max_overflow_cap);
        }
        continue;
    }

    std::array<uint32_t, 16> candidates{};
    candidates[0] = anchor;
    for (uint32_t t = 0; t < k; ++t) candidates[1 + t] = draft.proposals[t].selected;
    const auto cand_span = std::span<const uint32_t>(candidates).first(1 + k);
    if (ple_async) {
        if (lookup_round) {
            ple_guard.start(*ple_async, stack.committed_history(), cand_span,
                std::span(mtp_candidate_memory).first(uint64_t(1 + k) * channels));
        } else {
            ple_guard.start(*ple_async, ple_hist, cand_span.subspan(1),
                std::span(mtp_candidate_memory).subspan(channels, uint64_t(k) * channels));
        }
        for (uint32_t t = 1; t <= k; ++t) {
            dequantize(token_table.type, files.tensor_bytes(token_table.name).subspan(uint64_t(candidates[t]) * row_bytes, row_bytes),
                std::span(mtp_candidate_rows).subspan(uint64_t(t) * channels, channels));
        }
        static_cast<void>(ple_guard.finish());
    } else {
        std::array<uint64_t, 256> batch_ple_rows{};
        if (dflash2_verify16) {
            const auto staged = stack.sampled_verification16_lookups(cand_span);
            for (uint32_t t = 0; t <= k; ++t) {
                if (t) {
                    dequantize(token_table.type, files.tensor_bytes(token_table.name).subspan(uint64_t(candidates[t]) * row_bytes, row_bytes),
                        std::span(mtp_candidate_rows).subspan(uint64_t(t) * channels, channels));
                }
                std::copy(staged[t].rows.begin(), staged[t].rows.end(), batch_ple_rows.begin() + ptrdiff_t(t * 16));
            }
        } else {
            const auto staged = stack.sampled_verification8_lookups(cand_span);
            for (uint32_t t = 0; t <= k; ++t) {
                if (t) {
                    dequantize(token_table.type, files.tensor_bytes(token_table.name).subspan(uint64_t(candidates[t]) * row_bytes, row_bytes),
                        std::span(mtp_candidate_rows).subspan(uint64_t(t) * channels, channels));
                }
                std::copy(staged[t].rows.begin(), staged[t].rows.end(), batch_ple_rows.begin() + ptrdiff_t(t * 16));
            }
        }
        cache.gather(std::span<const uint64_t>(batch_ple_rows).first(size_t(1 + k) * 16),
                     std::span(mtp_candidate_memory).first(uint64_t(1 + k) * channels));
    }

    TargetDFlash2Selection selector{base, anchor, draft, sampler.options().policy, job.stops, {}, {}, shape.attention.capacity, hc_width, &utf8_mask, utf8_after_anchor};
    const auto verified = dflash2_verify16
        ? stack.verify_sampled16(cand_span,
            std::span(mtp_candidate_rows).first(uint64_t(1 + k) * channels),
            std::span(mtp_candidate_memory).first(uint64_t(1 + k) * channels),
            base, {TargetDFlash2Selection::choose, &selector, current_allow_topk()})
        : stack.verify_sampled8(cand_span,
            std::span(mtp_candidate_rows).first(uint64_t(1 + k) * channels),
            std::span(mtp_candidate_memory).first(uint64_t(1 + k) * channels),
            base, {TargetDFlash2Selection::choose, &selector, current_allow_topk()});
    require(selector.decision && selector.publication &&
        verified.committed == 1 + selector.decision->accepted &&
        selector.publication->prefix == stack.position(), "DFlash2 target/decision publication differs");
    auto& decision = *selector.decision;
    measured_observer.stopped = decision.stopped;
    if (mtp_lookup && mtp_lookup_valid && decision.accepted > 0) {
        mtp_lookup->append(mtp_lookup->epoch(), base + 1, cand_span.subspan(1, decision.accepted));
    }
    materialize_verified_logits_if_needed(verified, verified.committed,
        selector.publication->stopped, selector.publication->pending.has_value());
    mtp_spare->position = base;
    mtp_spare->batch = verified.verification;
    mtp_spare->batch.gpu_ms += verified.recovery.gpu_ms;
    mtp_spare->batch.wall_ms += verified.recovery.wall_ms;
    retained.exchange(mtp_spare, stack.position(), {});
    for (uint32_t t = 1; t <= verified.committed; ++t) {
        require(sampler.committed_input(base + t, cand_span[t - 1]), "DFlash2 target publication invalidated entropy");
    }

    const auto cap = stack.last_dflash_capture();
    require(cap.rows.owner && cap.count == verified.committed, "DFlash2 verification tap capture mismatch");
#ifdef TOKSPUR_DFLASH2_TAP_DUMP_ENABLED
    // The committed rows are the anchor and the accepted drafts, in order from the round's base position.
    dump_dflash2_taps(DFlash2TapDump::Source::verification, cap, base, cand_span.first(verified.committed));
#endif
    const auto prime_started = Clock::now();
    if (dflash2->deferred_context()) dflash2->stage_context_commit(cap.rows, verified.committed, base);
    else mtp_prime_gpu_ms += dflash2->commit_context(cap.rows, verified.committed, base).gpu_ms;
    mtp_prime_calls += verified.committed;
    mtp_prime_wall_ms += milliseconds(prime_started);

    sampler.publish(std::move(decision.random_after));
    if (pending) ++mtp_carried_anchors;
    mtp_anchor.publish(*selector.publication);
    ++mtp_rounds;
    if (lookup_round) {
        ++mtp_lookup_rounds;
        mtp_lookup_accepted += decision.accepted;
    }
    mtp_accepted += decision.accepted;
    mtp_recoveries += decision.accepted < k;
    const uint32_t count = verified.committed;
    require(stack.position() == base + count && sampler.matches(stack.position()) && dflash2->context_len() == stack.position(),
        "DFlash2 visible/physical/drafter frontier differs");
    const double round_wall = milliseconds(round_started);
    if (!lookup_round) {
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        if (carrier_mode == CarrierDiagnosticMode::off) {
#endif
        dflash2->observe_verify_round_any(draft.confidences, 1u + k, decision.accepted, observation_ms(round_wall), !decision.stopped);
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        }
#endif
    } else {
        dflash2->note_lookup_round(k, decision.accepted, decision.stopped);
    }
#ifdef TOKSPUR_PRIVATE_DFLASH2_PHASE_TIMING
    auto& totals = dflash2_phase_totals[1u + k];
    ++totals.rounds;
    totals.accepted += decision.accepted;
    totals.round_wall_ms += round_wall;
    totals.draft_wall_ms += draft_wall;
    totals.verification_wall_ms += verified.verification.wall_ms;
    totals.verification_gpu_ms += verified.verification.gpu_ms;
    totals.recovery_wall_ms += verified.recovery.wall_ms;
    totals.recovery_gpu_ms += verified.recovery.gpu_ms;
#endif
    batch_wall += round_wall;
    batch_gpu += verified.verification.gpu_ms + verified.recovery.gpu_ms + draft_gpu + mtp_prime_gpu_ms - prime_before;
    Json::Object round_obj{{"event", Json("mtp_round")}, {"base", Json::integer(base)},
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
        {"gpu_counters_before", Json(Json::Object{{"dispatches", Json::integer(round_dispatches_before)}, {"command_buffers", Json::integer(round_commands_before)}, {"barriers", Json::integer(round_barriers_before)}})},
#endif
        {"committed_prefix", Json::integer(stack.position())}, {"count", Json::integer(count)},
        {"accepted", Json::integer(decision.accepted)}, {"proposed", Json::integer(k)}};
    if (mtp_lookup) {
        round_obj.emplace_back("head_calls", Json::integer(lookup_round ? 0u : k));
        round_obj.emplace_back("prime_extra", Json::integer(0));
    }
    // The opt-in trace covers both direct and multi-packet audit replay.
    // The HTTP worker environment does not forward the tracing flag.
    if (!lookup_round && draft.trace_depth) {
        Json::Array primary, sibling;
        for (uint32_t t = 0; t < draft.evaluated_proposals; ++t)
            primary.push_back(Json::integer(draft.proposals[t].selected));
        for (uint32_t t = 0; t < draft.trace_depth; ++t)
            sibling.push_back(Json::integer(draft.trace_sibling[t]));
        round_obj.emplace_back("tree_anchor", Json::integer(anchor));
        round_obj.emplace_back("tree_primary", Json(std::move(primary)));
        round_obj.emplace_back("tree_sibling", Json(std::move(sibling)));
        round_obj.emplace_back("prompt_delta_rows", Json::integer(dflash2->prompt_vocab_rows()));
        round_obj.emplace_back("prompt_full_head", Json(dflash2->prompt_full_head()));
    }
    round_obj.emplace_back("draft_wall_ms", number(draft_wall));
    round_obj.emplace_back("draft_gpu_ms", number(draft_gpu));
    round_obj.emplace_back("verification_wall_ms", number(verified.verification.wall_ms));
    round_obj.emplace_back("verification_gpu_ms", number(verified.verification.gpu_ms));
    round_obj.emplace_back("recovery_wall_ms", number(verified.recovery.wall_ms));
    round_obj.emplace_back("recovery_gpu_ms", number(verified.recovery.gpu_ms));
    round_obj.emplace_back("materialization_wall_ms", number(0));
    round_obj.emplace_back("lookahead_anchor", Json(true));
    round_obj.emplace_back("used_carried_anchor", Json(bool(pending)));
    round_obj.emplace_back("pending_anchor", Json(bool(mtp_anchor.peek(stack.position()))));
    round_obj.emplace_back("round_wall_ms", number(round_wall));
    round_obj.emplace_back("timings_qualified", Json(false));
    std::cout << decorate(Json(std::move(round_obj))).dump() << '\n';

    std::array<uint32_t, 16> round_ids{};
    std::array<float, 16> round_scores{};
    for (uint32_t t = 0; t < count; ++t) {
        round_ids[t] = t ? decision.tokens[t - 1].id : anchor;
        round_scores[t] = t ? decision.tokens[t - 1].source_logit : anchor_score;
    }
    const uint32_t remaining_in_packet = job.generate - uint32_t(generated.size());
    const uint32_t emitted_now = is_v2 ? std::min(count, remaining_in_packet) : count;
    if (is_v2) {
        mtp_generation.commit_round(count, std::span(round_ids).first(count),
                                   std::span(round_scores).first(count),
                                   base, stack.position(), emitted_now,
                                   selector.publication->stopped, max_overflow_cap);
    }
    for (uint32_t t = 0; t < emitted_now; ++t) {
        TOKSPUR_CARRIER_PHASE(publication);
        const auto id = round_ids[t];
        const auto score = round_scores[t];
        generated.push_back(Json::integer(id));
        std::cout << decorate(Json(Json::Object{{"event", Json("token")}, {"id", Json::integer(id)},
            {"source_logit", number(score)}, {"committed_prefix", Json::integer(stack.position())},
            {"token_prefix", Json::integer(base + t + 1)},
            {"round_committed_prefix", Json::integer(stack.position())},
            {"entropy_words", Json::integer(sampler.random().words_consumed())},
            {"gpu_profile", Json()}})).dump() << '\n';
        if (selector.publication->stopped && t == count - 1) {
            stop_id = id;
            retained.stopped(id);
            if (is_v2) mtp_generation.mark_stop_drained();
        }
    }
    std::cout << std::flush;
    i += emitted_now - 1;
    if (stop_id) break;
    continue;
}
