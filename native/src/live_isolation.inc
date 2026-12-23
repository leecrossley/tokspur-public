// Carrier-only checkpoint and digest oracle. No serving switch enters here.
    const auto target_bytes = active ? stack.ssd_checkpoint_payload_bytes() : 0;
    const auto draft_bytes = active ? checkpoint_owner->ssd_cache_bytes() : 0;
    const auto image_bytes = checked_add(target_bytes, draft_bytes);
    const auto lookup_bytes = mtp_lookup ? mtp_lookup->charged_bytes() : 0;
    // One extra image covers the rollback transaction. Reserve extra room
    // for the full logits, controller labels and short histories in every slot.
    const uint64_t extra = checked_add(lookup_bytes, 4ull << 20);
    uint64_t occupied = checked_add(checked_add(parked.bytes, shared_prefix_cache.occupied_bytes),
                                    checked_add(live_target_bytes, live_draft_bytes));
    for (const auto& image : live_images) if (image)
        occupied = checked_add(occupied, checked_add(extra, image->target.size() + image->draft.size()));
    const auto needed = checked_add(checked_mul(image_bytes, prompt ? 3u : 2u), extra);
    require(checked_add(occupied, needed) <= parked_lane_budget_bytes &&
            cache_allocation_admitted(memory(), needed), "live test checkpoint exceeds budget");
    LivePacketImage saved;
    if (active) {
        saved.position = active;
        saved.first = checkpoint_owner->first_absolute_position();
        saved.rows = checkpoint_owner->cache_rows();
        saved.target.resize(size_t(target_bytes));
        saved.draft.resize(size_t(draft_bytes));
        require(checkpoint_owner->matches(active, saved.first, saved.rows) &&
                stack.read_ssd_checkpoint_span(0, saved.target) &&
                checkpoint_owner->read_ssd_cache_span(0, saved.draft), "live test snapshot failed");
        saved.controller = dflash2->controller_state();
    }
    if (!select) {
        const auto hash = [](std::span<const std::byte> bytes) {
            require(bytes.size() <= UINT32_MAX, "oversize diagnostic hash");
            std::array<uint8_t, 32> digest{};
            CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest.data());
            constexpr char digits[] = "0123456789abcdef";
            std::string result;
            for (uint8_t b : digest) { result += digits[b >> 4]; result += digits[b & 15]; }
            return Json(std::move(result));
        };
        if (prompt) {
            // Probe a real same-lineage interior restore while the ordinary
            // saved state is available for an exact round trip. No branch
            // may continue after a failed rollback.
            const auto cut = stack.prefill_point_position();
            require(cut && cut < active && cut == dflash2->prefill_point_position() &&
                    live_test_prompt.size() == active && live_test_prompt[cut] == *live_prompt_marker &&
                    !mtp_generation.active(), "no sealed live prompt to inspect");
            std::vector<std::byte> target(size_t(stack.ssd_checkpoint_payload_bytes(cut)));
            std::vector<std::byte> draft(size_t(checkpoint_owner->ssd_cache_bytes(
                std::min(cut, dflash2->sliding_window()))));
            const auto recover = [&] {
                if (!restore_shared_prefix_checkpoint(stack, active, saved.target, checkpoint_owner,
                        saved.first, saved.rows, saved.draft)) throw SharedPrefixRollbackError();
                dflash2->set_controller_state(std::move(saved.controller));
            };
            try {
                require(stack.restore_prefill_point() == cut && dflash2->restore_prefill_point() == cut &&
                        dflash2->ring_window_clean() && stack.read_ssd_checkpoint_span(0, target) &&
                        checkpoint_owner->read_ssd_cache_span(0, draft), "live prompt restore failed");
            } catch (...) {
                recover();
                throw;
            }
            recover();
            return Json(Json::Object{{"event", Json("live_prompt_digest")}, {"position", Json::integer(cut)},
                {"target", hash(target)}, {"draft", hash(draft)}});
        }
        std::vector<uint32_t> ancestry;
        if (mtp_lookup) {
            for (auto i = mtp_lookup->retained_begin(); i < active; ++i)
                ancestry.push_back(mtp_lookup->committed_token(i));
        }
        // Hash fields individually. Inactive padding in C++ objects is not state.
        std::vector<std::byte> meta;
        const auto add = [&](const auto& value) {
            const auto bytes = std::as_bytes(std::span(&value, 1));
            meta.insert(meta.end(), bytes.begin(), bytes.end());
        };
        const auto& budget = saved.controller.verify_budget;
        add(saved.controller.consecutive_full_accepts); add(saved.controller.optimistic_burst);
        add(budget.cycles()); add(budget.acceptance().slope); add(budget.acceptance().intercepts);
        add(budget.costs()); add(budget.label_count());
        for (const auto& l : budget.labels()) { add(l.position); add(l.feature); add(l.accepted); }
        add(mtp_generation.stop_queued()); add(mtp_generation.stop_drained());
        add(mtp_generation.continuation_allowed()); add(sampler.utf8_state());
        if (const auto* a = mtp_generation.carry().peek(active)) {
            add(a->id); add(a->source_logit); add(a->accepted_proposal);
        }
        if (const auto* a = mtp_generation.carry().peek_metrics(active)) {
            add(a->entropy_nats); add(a->normalized_entropy); add(a->top1_prob);
            add(a->top2_prob_margin); add(a->top2_logit_margin); add(a->top4_logit_margin);
            add(a->topk_count); add(a->valid);
        }
        auto copy = mtp_generation;
        while (copy.pending_overflow()) {
            const auto token = copy.pop_overflow();
            add(token.id); add(token.score); add(token.token_prefix); add(token.committed_prefix);
        }
        add(saved.first); add(saved.rows); add(session_generated_since_reset);
        add(prefilled_prompt_tokens_this_turn); add(save_retry_boundary);
        add(shared_prefix_cache.active_valid); add(mtp_lookup_valid);
        return Json(Json::Object{{"event", Json("live_digest")}, {"position", Json::integer(active)},
            {"target", hash(saved.target)}, {"draft", hash(saved.draft)}, {"auxiliary", hash(meta)},
            {"published", hash(std::as_bytes(std::span(lane_tokens)))},
            {"prompt", hash(std::as_bytes(std::span(live_test_prompt)))},
            {"prefix", hash(std::as_bytes(std::span(shared_prefix_cache.active_tokens)))},
            {"ancestry", hash(std::as_bytes(std::span(ancestry)))},
            {"generation", mtp_generation.metadata(active)}, {"sampling", sampling_json(sampler, active)},
            {"logits", Json(hc_exact_logits_hash(retained.get(active).logits))}});
    }
    const bool restore = bool(live_images[index]);
    auto fresh = std::make_unique<LivePacketImage>();
    if (!restore) {
        initialize(*fresh);
    }
    auto previous = std::make_unique<LivePacketImage>(std::move(saved));
    auto& next = restore ? *live_images[index] : *fresh;
    if (restore) {
        require(restore_shared_prefix_checkpoint(stack, next.position, next.target, checkpoint_owner,
                next.first, next.rows, next.draft), "live isolation restore failed");
        dflash2->set_controller_state(std::move(next.controller));
    } else {
        stack.reset();
        dflash2->reset();
        dflash2->reset_controller_state();
    }
    if (references) gpu.configure_flash_reference(restore ? references->rows(next.prompt) : FlashReferenceRows{});
    if (use_prompt_delta && restore) dflash2->refresh_prompt_vocab(next.prompt);
    // Publish CPU owners only after the target and draft are both installed.
    if (live_index) {
        exchange(*previous);
        live_images[*live_index] = std::move(previous);
    }
    exchange(next);
    live_images[index].reset();
    live_index = index;
    return Json(Json::Object{{"event", Json("live_switch")}, {"slot", Json::integer(index)},
        {"restored", Json(restore)}, {"position", Json::integer(stack.position())}});
