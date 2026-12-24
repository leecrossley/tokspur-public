// Internal identities are scoped to one worker. Client capabilities never
// cross this boundary. Match all fields, including on release after cancellation.
struct LiveRoot {
    uint32_t slot, cut;
    uint64_t epoch, generation;
    bool operator==(const LiveRoot&) const = default;
    bool same_parent(const LiveRoot& other) const {
        return slot == other.slot && epoch == other.epoch && generation == other.generation;
    }
};
const auto parse_live_root = [&](const Json& value) {
    const auto slot = field(value, "slot").unsigned_integer();
    const auto cut = field(value, "cut").unsigned_integer();
    const auto epoch = field(value, "epoch").unsigned_integer();
    const auto generation = field(value, "generation").unsigned_integer();
    require(value.object().size() == 4 && slot < live_gpu_lanes && cut && cut < target_context_length &&
            epoch && generation, "invalid live root identity");
    return LiveRoot{uint32_t(slot), uint32_t(cut), epoch, generation};
};
// One CPU protocol state per target/drafter bank. Only related branches
// exchange committed tail rows when binding the contiguous root bank.
struct LivePacketImage {
    // Unlike the swapped worker state, this plan is always indexed by slot.
    LivePrefillPlan prefill;
    std::optional<LiveRoot> binding;
    // Keep the last released parent identity on its owner slot, including
    // across later uses of this slot as a child of a different parent.
    std::pair<uint64_t, uint64_t> retired{};
    // Remain indexed by logical slot across switches. A plan reserves an
    // identity but cannot publish any prefix until its prefill is committed.
    std::vector<uint32_t> bound_ids;
    bool attached = false, sealed = false, aborted = false;
    uint32_t page_cut = 0;
    LivePageWidths page_widths{};
    bool page_hit = false;
    bool child(uint32_t slot) const { return binding && binding->slot != slot; }
    // The owner's binding retains the pre-header cut. Only a successful
    // seal extends its immutable ID prefix beyond the original input.
    bool owns(const LiveRoot& point) const {
        return binding && sealed && binding->same_parent(point) &&
               (binding->cut == point.cut ||
                (point.cut > prefill.length() && point.cut == bound_ids.size()));
    }
    // An exact, single-packet repeat borrows this slot's own KV, never a
    // peer's. The sealed recurrent and draft snapshots live in its point
    // banks. Retaining a forkable marker takes precedence over this cache.
    std::vector<uint32_t> repeat_ids;
    std::vector<float> repeat_logits;
    std::array<uint32_t, 2> repeat_policy{};
    uint32_t repeat_execution = 0;
    bool repeat_residual = false;
    uint32_t position = 0;
    uint32_t cut = 0, freeze = 0, fork = 0, predecessor = 0;
    size_t first_prompt = 0;
    bool root = false;
    FlashReferenceRows reference{};
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
    uint32_t first = 0, rows = 0;
    std::vector<std::byte> target, draft;
    std::vector<uint32_t> prompt;
    DFlash2ControllerState controller;
#endif
    TargetSampler sampler;
    CommittedResult<StackResult> retained;
    MtpGenerationCarry generation;
    std::unique_ptr<PromptLookup> lookup;
    std::vector<uint32_t> published, prefix;
    bool published_valid = false, prefix_valid = false, lookup_valid = false;
    bool generated = false, retry = false;
    uint32_t prefilled = 0;
    // Native V2 replies use cumulative, per-session counter deltas.
    uint64_t head_calls = 0, proposed = 0, prime_calls = 0, rounds = 0, accepted = 0, recoveries = 0;
    uint64_t lookup_rounds = 0, lookup_accepted = 0, carried = 0, discarded = 0, submits = 0;
    double head_gpu = 0, head_wall = 0, prime_gpu = 0, prime_wall = 0;
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
    double prefill_wall = 0;
    uint64_t prefill_dispatches = 0;
    PrefillTop10MixtureTelemetry mixture{};
    SavedPrefillTiming timing{};
#endif
};
std::array<std::unique_ptr<LivePacketImage>, 8> live_images;
std::optional<size_t> live_index;
FlashReferenceRows live_reference{};
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
std::vector<uint32_t> live_test_prompt;
#endif
uint64_t live_target_bytes = 0, live_draft_bytes = 0;
// These banks are preallocated. Retaining a prompt and any children must
// leave the same Metal charge after the last reference drains.
std::optional<uint64_t> live_before_roots;
// Include plans whose first packet hasn't reached the GPU. Any such
// reservation prevents resealing the parent, even with no KV borrower yet.
const auto live_points_compatible = [&](const LiveRoot& point, bool allow_siblings) {
    for (uint32_t i = 0; i < live_gpu_lanes; ++i) {
        const auto& peer = live_images[i]->binding;
        if (i != point.slot && peer && peer->same_parent(point) &&
            (!allow_siblings || *peer != point)) return false;
    }
    return true;
};
// One physical prefill packet owns the shared known-input buffers. Each
// stage drains its command buffer. Only the ordinary inherited reset packet
// may finish the sixth group, publish taps, prime DFlash2 and advance IDs.
constexpr uint32_t live_suffix_groups = 6;
struct LiveSuffix {
    uint32_t slot = 0, group = 0, marker = 0;
    uint64_t target_bytes = 0, draft_bytes = 0, dispatches = 0;
    double setup_ms = 0, advance_ms = 0;
} live_suffix;
// The worker owns one immutable document image, including the attention
// rows. A matching plan pins it until the reset packet drains. After that
// each active lane owns a private copy and the image can be replaced.
struct LivePage {
    LivePageWidths widths{};
    std::vector<uint32_t> ids;
    uint32_t slot = 0;
    std::array<uint32_t, 2> policy{};
    uint32_t execution = 0;
    bool residual = false;
    FlashReferenceRows reference{};
    bool published = false;

    bool matches(const std::array<uint32_t, 2>& kernels, uint32_t mode, bool reuse,
                 const FlashReferenceRows& rows) const {
        return policy == kernels && execution == mode && residual == reuse &&
               reference.bits == rows.bits && reference.end == rows.end;
    }
} live_page;
const auto live_page_reserved = [&] {
    return std::any_of(live_images.begin(), live_images.end(), [](const auto& image) {
        return image && image->page_hit;
    });
};
const auto discard_live_page = [&] {
    require(!live_page_reserved(), "cannot replace a reserved live document");
    if (live_page.ids.empty()) return;
    stack.discard_live_page();
    dflash2->discard_live_page();
    live_page.ids.clear();
    live_page.published = false;
};
const auto live_command = [&](const Json& body) -> Json {
    const auto* prepare = body.find("live_gpu_lanes");
    const auto* request = body.find("live_prefill_plan");
    const auto* release = body.find("live_release");
    const auto* root = body.find("live_root");
    const auto* stage = body.find("live_suffix_stage");
    const auto* cancel_page = body.find("live_cancel_page");
    const auto* seal = body.find("live_seal_latest");
    const bool valid_shape = stage
        ? root && body.find("slot") && body.object().size() == 3
        : (!root || request) && body.object().size() == ((prepare || request) ? (root ? 3u : 2u) : 1u);
    require(valid_shape && live_prompt_marker && dflash2 && !mtp && !broker && !branches &&
            !ssd_manager && !measured_controller && !lookup && mtp_request_carry && checkpoint_owner &&
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
            carrier_mode == CarrierDiagnosticMode::off &&
#endif
            !pressure_reset_required && !resident.rows && !transient_lane && parked_lane_budget_bytes && !agent_batch,
            "live switching requires an independent DFlash2 lane");
    if (seal) {
        const auto key = parse_live_root(*seal);
        const auto& generation = mtp_generation;
        const auto active = stack.position();
        require(body.object().size() == 1 && live_index && *live_index == key.slot &&
                !live_cut && !live_suffix.group && session_generated_since_reset &&
                lane_tokens_valid && lane_tokens.size() == active && active == key.cut &&
                retained.matches(active) && sampler.matches(active) && utf8_mask.enabled() && !sampler.utf8_state() &&
                !sampler.options().policy.temperature && dflash2->context_len() == active &&
                !generation.pending_overflow() &&
                (!generation.active() || (generation.is_v2() && !generation.stop_queued() &&
                    generation.committed() == generation.emitted())) &&
                (!mtp_lookup || (mtp_lookup_valid && mtp_lookup->committed_length() == active)),
                "latest requires a fully published live frontier");
        auto& owner = *live_images[key.slot];
        require(owner.binding && owner.binding->same_parent(key) && owner.sealed && !owner.aborted &&
                !owner.prefill.pending() && active > owner.prefill.length() &&
                owner.bound_ids.size() <= active &&
                std::equal(owner.bound_ids.begin(), owner.bound_ids.end(), lane_tokens.begin()) &&
                live_points_compatible(key, false) && !stack.live_prompt_children(key.slot),
                "unavailable or pinned latest frontier");
        files.assert_unchanged();
        own_memory_guard();
        const auto deferred = dflash2->deferred_context_rows();
        require(deferred <= 16, "invalid pending draft frontier");
        if (owner.bound_ids.size() != active) {
            // Only flush already committed taps. The pending speculative
            // anchor, verification policy and parent logits are untouched.
            static_cast<void>(gpu.last_profile());
            stack.capture_live_latest_point();
            dflash2->capture_live_latest_point();
        }
        require(stack.live_latest_point_position() == active && dflash2->live_latest_point_position() == active &&
                stack.prefill_point_position() == owner.binding->cut &&
                dflash2->prefill_point_position() == owner.binding->cut &&
                stack.position() == active && dflash2->context_len() == active &&
                !dflash2->deferred_context_rows() && retained.matches(active),
                "incomplete live answer capture");
        owner.bound_ids.assign(lane_tokens.begin(), lane_tokens.end());
        return Json(Json::Object{{"event", Json("live_seal_latest")}, {"slot", Json::integer(key.slot)},
            {"live_root", *seal}, {"position", Json::integer(active)}, {"deferred_rows", Json::integer(deferred)}});
    }
    if (cancel_page) {
        // Cancellation can arrive while a different lane is decoding. Drop
        // only this unconsumed plan, without binding or touching GPU state.
        const auto slot = cancel_page->unsigned_integer();
        require(body.object().size() == 1 && slot < live_gpu_lanes, "invalid live page cancellation");
        auto& image = *live_images[slot];
        require(image.page_hit && !image.binding && image.prefill.pending() && live_page.published,
                "no pending live page reservation");
        image.prefill = {};
        image.page_hit = false;
        image.page_cut = 0;
        return Json(Json::Object{{"event", Json("live_cancel_page")}, {"slot", Json::integer(slot)}});
    }
    if (stage) {
        const auto started = Clock::now();
        const auto dispatches = gpu.lifetime_dispatches();
        const auto group = stage->unsigned_integer();
        require(live_index && live_gpu_lanes && field(body, "slot").unsigned_integer() == *live_index &&
                group == live_suffix.group + 1 && group < live_suffix_groups &&
                (!live_suffix.group || live_suffix.slot == *live_index) && !mtp_generation.active() &&
                !overlap_prefill && native_prefill_final_logits && ple_overlap && shared_prefix_cache_enabled,
                "unexpected live suffix stage");
        const auto slot = uint32_t(*live_index);
        const auto& image = *live_images[slot];
        const auto key = parse_live_root(*root);
        const auto& source = *live_images[key.slot];
        const auto& plan = image.prefill;
        require(image.child(slot) && !image.attached && image.binding == key && source.owns(key) &&
                plan.pending() && !plan.restored() && plan.chunks().size() == 1 &&
                plan.inherited() == key.cut && plan.length() == image.bound_ids.size() && plan.length() > key.cut &&
                source.bound_ids.size() >= key.cut &&
                std::equal(source.bound_ids.begin(), source.bound_ids.begin() + key.cut, image.bound_ids.begin()),
                "unavailable live suffix plan");
        const auto ids = std::span(image.bound_ids).subspan(key.cut);
        require(ids.size() == plan.chunks().front().rows && ids.size() >= 2 && ids.size() <= 32 &&
                ids.size() <= ple_host_cap, "live suffix requires one short packet");
        files.assert_unchanged();
        own_memory_guard();
        if (parked_weight_residency) gpu.note_weight_activity();
        if (!live_suffix.group) {
            const auto marker = std::find(ids.rbegin(), ids.rend(), *live_prompt_marker);
            require(marker != ids.rend() && marker.base() - ids.begin() > 1,
                    "live suffix requires an interior marker");
            live_suffix.slot = slot;
            live_suffix.marker = uint32_t(marker.base() - ids.begin() - 1);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
            gpu.reset_prefill_top10_mixture_telemetry();
#endif
            if (references) {
                live_reference = references->rows(image.bound_ids);
                gpu.configure_flash_reference(live_reference);
            }
            stack.reset();
            dflash2->reset();
            const bool latest = key.cut != source.binding->cut;
            live_suffix.target_bytes = stack.inherit_live_prompt(key.slot, key.cut, latest);
            live_suffix.draft_bytes = dflash2->inherit_live_prompt(key.slot, key.cut, latest);
            const auto history = stack.committed_history();
            static_cast<void>(gather_known_dedup(ids, history, ple_chunk_ids, ple_gather_scratch,
                                                 known_rows, known_embeddings, true, true));
            require(history == stack.committed_history(), "paused gather moved token history");
            if (ple_async) cache.seed_from_dedup(ple_gather_scratch, std::span(known_embeddings).first(ids.size() * channels));
            stateless_prefill_ple_rows += ids.size() * 16;
        }
        require(stack.position() == key.cut && dflash2->context_len() == key.cut && !dflash2->deferred_context_rows(),
                "invalid live suffix frontier");
        const size_t elements = live_suffix.group ? 0 : ids.size() * channels;
        const auto advance = Clock::now();
        const auto result = stack.step_live_suffix(ids, std::span(known_rows).first(elements),
            std::span(known_embeddings).first(elements), live_suffix_groups, live_suffix.marker);
        require(!result && stack.position() == key.cut && !stack.prefill_point_position(),
                "premature live suffix publication");
        live_suffix.setup_ms += milliseconds_between(started, advance);
        live_suffix.advance_ms += milliseconds(advance);
        live_suffix.dispatches += gpu.lifetime_dispatches() - dispatches;
        ++live_suffix.group;
        return Json(Json::Object{{"event", Json("live_suffix_stage")}, {"slot", Json::integer(slot)},
            {"group", Json::integer(group)}, {"position", Json::integer(key.cut)},
            {"rows", Json::integer(ids.size())}, {"live_root", *root}});
    }
    if (request) {
        require(!live_suffix.group && live_gpu_lanes && live_index && !overlap_prefill && native_prefill_final_logits &&
                shared_prefix_cache_enabled && !mtp_generation.active(),
                "live plans require a selected, idle DFlash2 slot");
        const bool retain = field(body, "retain_live_prompt").boolean();
        const auto length = request->array().size();
        require(length > 0 && length <= target_context_length - 2, "invalid live prompt length");
        std::vector<uint32_t> ids;
        ids.reserve(length);
        for (const auto& token : request->array()) {
            const auto id = token.unsigned_integer();
            require(id < shape.vocabulary, "invalid live prompt token");
            ids.push_back(uint32_t(id));
        }
        auto& image = *live_images[*live_index];
        require(!image.binding, "release the previous live root before reusing this lane");
        // Replanning supersedes an abandoned generation on this slot only.
        image.page_hit = false;
        if (!live_page.published && live_page.slot == *live_index) discard_live_page();
        std::optional<LiveRoot> binding;
        if (root) {
            binding = parse_live_root(*root);
            require((binding->slot == *live_index) == retain && binding->cut < length,
                    "wrong live prompt owner or retention");
            if (retain)
                require(std::pair{binding->epoch, binding->generation} > image.retired,
                        "retired live prompt identity");
            const auto it = std::find(ids.rbegin(), ids.rend(), *live_prompt_marker);
            require(it != ids.rend(), "missing live assistant marker");
            const auto marker = size_t(it.base() - ids.begin()) - 1;
            require((retain ? marker == binding->cut : marker > binding->cut) && length - marker <= 7,
                    "wrong live prompt cut or suffix");
        }
        const bool hit = !root && !retain && length <= mtp_input_packet_max && image.repeat_ids == ids &&
            image.repeat_logits.size() == shape.vocabulary && image.repeat_policy == gpu.kernel_policy() &&
            image.repeat_execution == uint32_t(stack.execution()) && image.repeat_residual == stack.known_residual_reuse() &&
            stack.live_repeat_point_position() == length && dflash2->live_repeat_point_position() == length;
        const auto lcp = shared_prefix_best_lcp(shared_prefix_cache.recent_prefixes, ids,
            SharedPrefixCacheState::boundary_tokens, shared_prefix_cache.max_prefix_tokens);
        // Reuse whole commands in the first packet. Never introduce a split,
        // move the assistant header or change the original suffix grid.
        const auto checkpoint = prompt_checkpoint(length, 0);
        const auto marker = std::find(ids.rbegin(), ids.rend(), *live_prompt_marker);
        const bool candidate = !hit && !root && !retain && checkpoint >= 2048 && checkpoint % 512 == 0 &&
            checkpoint <= mtp_input_packet_max && checkpoint <= TextStack::live_page_capacity(target_context_length) &&
            checkpoint + 64 <= length && marker != ids.rend() &&
            size_t(marker.base() - ids.begin()) > checkpoint + 1;
        const bool match = candidate && live_page.published &&
            live_page.ids.size() == checkpoint && std::equal(live_page.ids.begin(), live_page.ids.end(), ids.begin()) &&
            live_page.matches(gpu.kernel_policy(), uint32_t(stack.execution()), stack.known_residual_reuse(),
                              references ? references->rows(ids) : FlashReferenceRows{}) &&
            stack.live_page_position() == checkpoint && dflash2->live_page_position() == checkpoint;
        auto& plan = image.prefill;
        if (binding) {
            if (!live_before_roots) {
                require(retain, "live child has no charged root");
                live_before_roots = gpu.memory().live_bytes;
            }
            image.bound_ids.assign(ids.begin(), ids.end());
            image.attached = image.sealed = image.aborted = false;
            image.binding = binding;
        }
        if (binding && !retain) {
            const auto& source = *live_images[binding->slot];
            require(source.owns(*binding) && source.bound_ids.size() >= binding->cut &&
                    live_points_compatible(*binding, true),
                    "unavailable live prompt parent");
            plan.prepare_child(prefill_partition, std::span(source.bound_ids).first(binding->cut),
                               std::move(ids), mtp_input_packet_max, checkpoint);
        } else {
            plan.prepare_prompt(prefill_partition, std::move(ids), mtp_input_packet_max,
                                checkpoint, lcp, retain, hit);
        }
        const auto widths = candidate ? plan.page_widths(checkpoint) : std::nullopt;
        image.page_cut = widths ? uint32_t(checkpoint) : 0;
        image.page_widths = widths.value_or(LivePageWidths{});
        image.page_hit = match && plan.restore_page(checkpoint, live_page.widths);
        Json::Array chunks;
        for (const auto& chunk : plan.chunks()) chunks.emplace_back(Json::integer(chunk.rows));
        Json::Object reply{{"event", Json("live_prefill_plan")}, {"slot", Json::integer(*live_index)},
            {"length", Json::integer(length)}, {"chunks", Json(std::move(chunks))},
            {"restored", Json::integer(hit ? length : image.page_hit ? image.page_cut : 0)}};
        if (root) {
            reply.emplace_back("live_root", *root);
            reply.emplace_back("inherited", Json::integer(plan.inherited()));
        }
        return Json(std::move(reply));
    }
    // Ordinary commands already enforce file identity and memory guards.
    // Also check before incurring the one-time allocation or digest cost.
    if (prepare || !live_gpu_lanes || !body.find("live_switch")) {
        files.assert_unchanged();
        own_memory_guard();
    }
    const auto active = stack.position();
    const auto* select = body.find("live_switch");
    const size_t index = select ? select->unsigned_integer() : 0;
    require(!select || (index < live_images.size() && live_index != index), "invalid live isolation slot");
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
    const auto* prompt = body.find("live_prompt_digest");
    // The carrier probe consumes both pre-header checkpoints. Restoring the
    // outer state afterwards cannot re-seal them for a subsequent child.
    require(!prompt || !live_gpu_lanes || (live_index && !live_images[*live_index]->binding),
            "cannot probe a bound live prompt");
    if (!release && (!select || (!prepare && !live_gpu_lanes))) {
        require(!live_cut && (select || ((prompt ? prompt : body.find("live_digest"))->boolean() && live_index && active)),
                "expected a complete prompt and active digest");
        require(live_index ? active != 0 : !active && select, "unexpected live isolation transition");
        if (active) {
            if (dflash2->deferred_context()) static_cast<void>(dflash2->flush_context());
            require(active <= 4096 && retained.matches(active) && sampler.matches(active) &&
                    !sampler.options().policy.temperature && dflash2->context_len() == active &&
                    dflash2->ring_window_clean() && lane_tokens_valid && !live_test_prompt.empty() &&
                    lane_tokens.size() + mtp_generation.pending_overflow() == active &&
                    (!mtp_lookup || (mtp_lookup_valid && mtp_lookup->committed_length() == active)),
                    "incomplete live packet boundary");
        }
    }
#else
    require(release || (select && (prepare || live_gpu_lanes)), "expected a negotiated live slot");
#endif
    const auto initialize = [&](LivePacketImage& image) {
        image.sampler = TargetSampler({}, target_context_length, &utf8_mask);
        image.generation.configure_controller_policy(mtp_generation.controller_policy());
        if (mtp_lookup) {
            image.lookup = std::make_unique<PromptLookup>(mtp_lookup->config());
            image.lookup_valid = true;
        }
    };
    const auto exchange = [&](LivePacketImage& image) {
        using std::swap;
        swap(sampler, image.sampler); swap(retained, image.retained);
        swap(mtp_generation, image.generation); swap(mtp_lookup, image.lookup);
        swap(mtp_lookup_valid, image.lookup_valid);
        swap(lane_tokens, image.published); swap(lane_tokens_valid, image.published_valid);
        swap(shared_prefix_cache.active_tokens, image.prefix);
        swap(shared_prefix_cache.active_valid, image.prefix_valid);
        swap(live_cut, image.cut); swap(first_prompt_at, image.first_prompt);
        swap(freeze_at, image.freeze); swap(fork_at, image.fork);
        swap(predecessor_at, image.predecessor); swap(root_restored, image.root);
        swap(live_reference, image.reference);
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
        swap(live_test_prompt, image.prompt);
#endif
        swap(session_generated_since_reset, image.generated);
        swap(save_retry_boundary, image.retry);
        swap(prefilled_prompt_tokens_this_turn, image.prefilled);
        swap(mtp_head_calls, image.head_calls); swap(mtp_proposed, image.proposed);
        swap(mtp_prime_calls, image.prime_calls); swap(mtp_rounds, image.rounds);
        swap(mtp_accepted, image.accepted); swap(mtp_recoveries, image.recoveries);
        swap(mtp_lookup_rounds, image.lookup_rounds); swap(mtp_lookup_accepted, image.lookup_accepted);
        swap(mtp_carried_anchors, image.carried); swap(mtp_discarded_anchors, image.discarded);
        swap(mtp_priming_batch_submits, image.submits);
        swap(mtp_head_gpu_ms, image.head_gpu); swap(mtp_head_wall_ms, image.head_wall);
        swap(mtp_prime_gpu_ms, image.prime_gpu); swap(mtp_prime_wall_ms, image.prime_wall);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM
        swap(last_prefill_wall_ms, image.prefill_wall); swap(last_prefill_dispatches, image.prefill_dispatches);
        swap(last_prefill_top10_mixture_stats, image.mixture); swap(last_prefill_timing, image.timing);
#endif
    };

    if (release) {
        require(live_index && live_gpu_lanes && !mtp_generation.active(), "live branch still generating");
        auto& image = *live_images[*live_index];
        const auto key = parse_live_root(*release);
        require(image.binding == key, "wrong live release identity");
        if (key.slot == *live_index) {
            require(live_points_compatible(key, false), "live parent still in use");
        }
        static_cast<void>(gpu.last_profile());
        const auto copied = stack.release_live_lane();
        if (live_suffix.group && live_suffix.slot == *live_index) live_suffix = {};
        dflash2->reset();
        // Reset counters to the same ready frontier as the wire peer. Reuse
        // the per-slot lookup allocation instead of allocating a fifth lane.
        LivePacketImage fresh;
        fresh.sampler = TargetSampler({}, target_context_length, &utf8_mask);
        fresh.generation.configure_controller_policy(mtp_generation.controller_policy());
        if (mtp_lookup) {
            static_cast<void>(mtp_lookup->reset());
            fresh.lookup = std::move(mtp_lookup);
            fresh.lookup_valid = true;
        }
        exchange(fresh);
        if (references) gpu.configure_flash_reference(live_reference);
        if (key.slot == *live_index) image.retired = {key.epoch, key.generation};
        image.binding.reset();
        image.bound_ids.clear();
        image.attached = image.sealed = image.aborted = false;
        image.prefill = {};
        image.repeat_ids.clear();
        image.repeat_logits.clear();
        image.position = 0;
        require(!stack.position() && !dflash2->context_len() && live_before_roots &&
                !stack.prefill_point_position() && !dflash2->prefill_point_position() &&
                !stack.live_latest_point_position() && !dflash2->live_latest_point_position() &&
                !dflash2->deferred_context_rows(), "live release did not drain");
        // A staged suffix already borrows its root even before the first
        // DONE. A planned but unstarted child has no physical reference yet.
        std::array<uint32_t, 4> borrowers{};
        bool bound = false;
        for (uint32_t i = 0; i < live_gpu_lanes; ++i) {
            const auto& peer = *live_images[i];
            if (!peer.binding) continue;
            bound = true;
            if (peer.child(i) && (peer.attached || (live_suffix.group && live_suffix.slot == i)))
                ++borrowers[peer.binding->slot];
        }
        for (uint32_t i = 0; i < live_gpu_lanes; ++i)
            require(stack.live_prompt_children(i) == borrowers[i], "live prompt reference count mismatch");
        if (!bound) {
            static_cast<void>(gpu.last_profile());
            require(gpu.memory().live_bytes == *live_before_roots, "live release changed the Metal charge");
            live_before_roots.reset();
        }
        return Json(Json::Object{{"event", Json("live_release")}, {"slot", Json::integer(*live_index)},
            {"live_root", *release}, {"position", Json::integer(0)}, {"copied_state_bytes", Json::integer(copied)}});
    }

    // Reserve all banks before the first prompt. The existing lane
    // allowance is used exclusively, with RAM parking disabled.
    if (prepare) {
        const auto n = prepare->unsigned_integer();
        require(select && !live_index && !active && !live_gpu_lanes && index == 0 &&
                n >= 2 && n <= 4 && target_context_length == 32768 && !use_prompt_delta &&
                parked.lanes.empty() && shared_prefix_cache.anchors.empty(),
                "expected an empty private worker and 2-4 independent GPU lanes");
        const auto count = uint32_t(n);
        const auto draft = dflash2->live_lane_bytes(count);
        const auto target = stack.live_lane_bytes(count);
        // Each extra lane retains its own lookup, sampler, history and logits.
        const auto extra = checked_add(mtp_lookup ? mtp_lookup->charged_bytes() : 0, 4ull << 20);
        const auto repeat = checked_add(checked_mul(shape.vocabulary, sizeof(float)),
                                        checked_mul(mtp_input_packet_max, sizeof(uint32_t)));
        const auto recent = checked_mul(SharedPrefixCacheState::max_recent_sessions,
                                        checked_mul(shared_prefix_cache.max_prefix_tokens, sizeof(uint32_t)));
        const auto ids = checked_mul(target_context_length, sizeof(uint32_t));
        const auto page = checked_add(sizeof(LivePage), checked_mul(mtp_input_packet_max, sizeof(uint32_t)));
        const auto host = checked_add(checked_add(recent, page), checked_mul(count, checked_add(extra, checked_add(repeat, ids))));
        const auto banks = checked_add(target, draft);
        const auto before = gpu.memory();
        require(checked_add(banks, host) <= parked_lane_budget_bytes &&
                banks <= before.budget - before.live_bytes &&
                cache_allocation_admitted(memory(), checked_add(banks, host)),
                "independent GPU lanes exceed the worker or lane budget");
        const auto budget = parked_lane_budget_bytes - host;
        live_page.ids.reserve(mtp_input_packet_max);
        for (uint32_t i = 0; i < count; ++i) {
            live_images[i] = std::make_unique<LivePacketImage>();
            initialize(*live_images[i]);
            live_images[i]->bound_ids.reserve(target_context_length);
            live_images[i]->repeat_ids.reserve(mtp_input_packet_max);
            live_images[i]->repeat_logits.reserve(shape.vocabulary);
        }
        live_target_bytes = stack.prepare_live_lanes(count, budget - draft);
        live_draft_bytes = dflash2->prepare_live_lanes(count, budget - live_target_bytes);
        own_memory_guard();
        live_gpu_lanes = count;
    }
    if (select && live_gpu_lanes) {
        // Incomplete prefill need not have logits or a complete draft window.
        // An aborted generation may have committed KV beyond its visible IDs.
        // Retain its physical frontier until a fresh reset of just this slot.
        // Staged taps belong to this generation. Their absolute interval
        // is checked against the draft position before the banks move.
        const auto valid_stage = [&]() {
            const auto rows = dflash2->deferred_context_rows();
            return !rows || (mtp_generation.active() && mtp_generation.is_v2() &&
                             !mtp_generation.stop_queued() && rows <= mtp_generation.committed());
        };
        require(index < live_gpu_lanes && valid_stage() &&
                dflash2->context_len() == active && !sampler.options().policy.temperature,
                "unknown GPU slot or invalid pending draft context");
        auto& next = *live_images[index];
        const bool restore = next.position != 0;
        const auto before = gpu.memory();
        const auto dispatches = gpu.lifetime_dispatches(), commands = gpu.lifetime_command_buffers();
        const auto start = Clock::now();
        static_cast<void>(gpu.last_profile());
        const auto drained = Clock::now();
        const auto copied = stack.select_live_lane(uint32_t(index), mtp_generation.active() && !mtp_generation.stop_queued());
        dflash2->select_live_lane(uint32_t(index));
        if (references) gpu.configure_flash_reference(next.reference);
        if (live_index) {
            auto& prev = *live_images[*live_index];
            prev.position = active;
            exchange(prev);
        }
        exchange(next);
        live_index = index;
        const auto bound = Clock::now();
        require(valid_stage() && stack.position() == next.position && dflash2->context_len() == next.position &&
                gpu.memory().allocations == before.allocations && gpu.memory().live_bytes == before.live_bytes &&
                (copied ? gpu.lifetime_dispatches() > dispatches && gpu.lifetime_command_buffers() > commands :
                          gpu.lifetime_dispatches() == dispatches && gpu.lifetime_command_buffers() == commands),
                "resident switch lost its position or unaccounted GPU work");
        return Json(Json::Object{{"event", Json("live_switch")}, {"slot", Json::integer(index)},
            {"restored", Json(restore)}, {"position", Json::integer(stack.position())},
            {"gpu_lanes", Json::integer(live_gpu_lanes)}, {"target_bytes", Json::integer(live_target_bytes)},
            {"draft_bytes", Json::integer(live_draft_bytes)}, {"copied_state_bytes", Json::integer(copied)},
            {"drain_ns", Json::integer(std::chrono::duration_cast<std::chrono::nanoseconds>(drained-start).count())},
            {"bind_ns", Json::integer(std::chrono::duration_cast<std::chrono::nanoseconds>(bound-drained).count())}});
    }
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
#include "live_isolation.inc"
#else
    throw FormatError("resident GPU lanes have not been prepared");
#endif
};
