#define main inherited_stack_entry
#include "test_stack.cpp"
#undef main
#include "tokspur/gdn_chunk.hpp"
#include "tokspur/moe_mm_many.hpp"
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
#include "tokspur/raw_decode.hpp"
#endif

namespace {
GpuMatrix stack_q8(Assets& a, uint32_t c, uint32_t r, uint32_t experts = 1) {
    std::vector<std::byte> data(uint64_t(c / 32) * r * experts * 34);
    for (uint64_t b = 0; b < data.size() / 34; ++b) {
        const uint16_t d = 0x1400; std::memcpy(data.data() + b * 34, &d, 2);
        for (uint32_t j = 0; j < 32; ++j) { const int8_t q = int8_t(int((b * 17 + j * 11) % 15) - 7); std::memcpy(data.data() + b * 34 + 2 + j, &q, 1); }
    }
    const auto v = a.g.upload(data, "generated chunked stack Q8", true); a.views.push_back(v); return {v, 8};
}
GpuMatrix stack_bf16(Assets& a, GpuMatrix w) {
    const auto bytes = a.g.read(w.view); std::vector<uint16_t> values(bytes.size() / 4);
    for (size_t i = 0; i < values.size(); ++i) { float x; std::memcpy(&x, bytes.data() + i * 4, 4); values[i] = finite_bf16(x); }
    const auto v = a.g.upload(std::as_bytes(std::span(values)), "generated chunked stack BF16", true); a.views.push_back(v); return {v, 30};
}
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
GpuMatrix stack_raw_routed(Assets& a, uint32_t type, uint32_t c, uint32_t r, uint32_t experts) {
    namespace raw = tokspur::raw_decode;
    const auto format = static_cast<raw::Format>(type); const auto qk = raw::block_columns(format), qb = raw::block_bytes(format);
    std::vector<uint8_t> bytes(uint64_t(c / qk) * r * experts * qb);
    for (size_t at = 0; at < bytes.size(); at += qb) {
        raw::write16(bytes.data() + at, type == 12 ? 0x0400 : 0x1400); raw::write16(bytes.data() + at + 2, type == 12 ? 0x0400 : 0x9400);
        if (type == 12) for (unsigned group = 0; group < 8; ++group) raw::set_q4_group(bytes.data() + at, group, 1 + group % 4, 1 + group % 3);
        for (unsigned column = 0; column < qk; ++column) raw::set_quant(format, bytes.data() + at, column, unsigned((at * 17 + column * 11) % (type == 12 ? 16 : 32)));
    }
    const auto v = a.g.upload(std::as_bytes(std::span(bytes)), "generated raw Q4_K/Q5_1 expert matrix", true); a.views.push_back(v); return {v, type};
}
#endif
void stack_compare(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), "chunked stack vocabulary extent"); double error = 0, signal = 0;
    for (size_t i = 0; i < a.size(); ++i) { require(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite chunked stack logits"); const double d = double(a[i]) - b[i]; error += d * d; signal += double(b[i]) * b[i]; }
    require(signal > 0 && error / signal <= 1e-6, "chunked generated stack fixed NMSE gate"); worst = std::max(worst, error / signal);
}
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
void tiled_prefill_case(MetalGraph& g, const StackWeights& weights, StackShape shape, StackPolicy policy, const NgramSpec& spec) {
    constexpr std::array<uint32_t, 6> tokens{0, 3, 6, 9, 12, 2};
    std::vector<float> rows(tokens.size() * 256), memory(tokens.size() * 4);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = float(int(i % 31) - 15) / 997;
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = float(int(i % 13) - 6) / 32;
    TextStack reference(g, weights, shape, policy, spec);
    std::array<std::vector<float>, 2> expected;
    for (size_t i = 0; i < tokens.size(); ++i) {
        auto r = reference.step(tokens[i], std::span(rows).subspan(i * 256, 256), std::span(memory).subspan(i * 4, 4));
        if (i % 3 == 2) expected[i / 3] = std::move(r.logits);
    }
    std::vector<std::byte> first_state;
    for (bool by_layer : {false, true}) {
        TextStack tiled(g, weights, shape, policy, spec, StackExecution::direct, 512);
        const auto before = g.memory();
        tiled.configure_known_layer_submissions(by_layer);
        if (by_layer) {
            tiled.prepare_tiled_prefill512();
            const auto prepared = g.memory().allocations;
            tiled.prepare_tiled_prefill512();
            require(prepared == before.allocations + 32 && g.memory().allocations == prepared, "tiled prefill preparation changed its allocation count");
        }
        for (size_t at : {0u, 3u}) {
            std::optional<CommandTiming> timing{std::in_place};
            auto r = tiled.step_known(std::span(tokens).subspan(at, 3), std::span(rows).subspan(at * 256, 3 * 256),
                std::span(memory).subspan(at * 4, 3 * 4), true, &timing);
            require(r.position == at && tiled.position() == at + 3 && timing.has_value() == !by_layer, "tiled prefill position or command timing differs");
            require(g.memory().allocations == before.allocations + 32, "tiled prefill allocated scratch more than once");
            stack_compare(r.logits, expected[at / 3]);
        }
        if (by_layer) {
            require(tiled.accepted_snapshot() == first_state, "per-layer submission changed committed tiled state");
            tiled.reset();
            tiled.configure_known_layer_submissions(false);
            tiled.prepare_chunked_prefill(GdnChunkMode::fused, 512ull << 20);
            require(g.memory().live_bytes == before.live_bytes + tiled.chunked_prefill_bytes(), "switching to chunked prefill retained tiled scratch");
        } else {
            first_state = tiled.accepted_snapshot();
        }
    }
}
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
void live_page_layout_case() {
    static_assert(TextStack::live_page_capacity(1024) == 1024);
    static_assert(TextStack::live_page_capacity(32768) == 8192);
    QsaShape q{256,4,2,32,2,32,32,4,16,32768};
    const auto partial = TextStack::live_page_layout(q, 19);
    require(partial.kv_bytes == 19 * 128 && partial.index_bytes == 4 * 64 &&
            partial.layer_bytes == 2 * 19 * 128 + 4 * 64, "live page partial index layout");
    const auto full = TextStack::live_page_layout(q, 8192);
    require(full.layer_bytes == 2 * 8192 * 128 + 2048 * 64, "live page capped layout");
    reject([&] { (void)TextStack::live_page_layout(q, 0); });
    reject([&] { (void)TextStack::live_page_layout(q, 8193); });
    q.capacity = 1024;
    reject([&] { (void)TextStack::live_page_layout(q, 1025); });
    q.head_width = q.kv_heads = UINT32_MAX;
    reject([&] { (void)TextStack::live_page_layout(q, 1024); });
}
#endif
void chunked_case(MetalGraph& g, GdnChunkMode mode, bool legacy_order = false, bool point = false) {
    const StackShape shape{{2,256,32},{256,1,2,128,point ? 128u : 32u,4},{256,4,2,32,2,32,32,4,16,1024},{256,64,16,10},{2,256,4,4,3},13,1};
    const NgramSpec spec{3,2,1,13,11,12,{3,5,7},{0,7,18,31},{7,11,13,17}};
    const StackPolicy policy{{0.08838835f,1e-6f,L2Mode::add_squared_epsilon,1e-6f},{QueryPacking::head_query_gate,RotaryPairs::split_half,1e-6f},RouterMode::softmax,true,{HashOrder::newest_first,NgramBoundary(0),true}};
    Assets a{g,std::mt19937(44),{},{},{}}; const std::array<uint32_t,2> attention_layers{1,2}; auto f=fixture(a,shape,3,attention_layers);
    for(auto& layer:f.weights.layers)std::visit([&](auto& w){
        for(auto* read:{&w.attention_read,&w.ffn_read}){read->down=stack_q8(a,512,32);read->up=stack_q8(a,32,512);}
        auto& m=w.ffn;m.gate=stack_q8(a,256,64,16);m.up=stack_q8(a,256,64,16);m.down=stack_q8(a,64,256,16);
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
        if (g.raw_decode_enabled()) { m.gate=stack_raw_routed(a,12,256,64,16);m.up=stack_raw_routed(a,12,256,64,16);m.down=stack_raw_routed(a,7,64,256,16); }
#endif
        m.shared_gate=stack_q8(a,256,64);m.shared_up=stack_q8(a,256,64);m.shared_down=stack_q8(a,64,256);
        if constexpr(std::is_same_v<std::decay_t<decltype(w)>,RecurrentWeights>){w.attention.qkv=stack_q8(a,256,uint32_t(gdn_qkv_count(shape.recurrent)));const auto width=shape.recurrent.value_heads*shape.recurrent.value_width;w.attention.gate=stack_q8(a,256,width);w.attention.output=stack_q8(a,width,256);}
        else{auto& q=w.attention;q.query_gate=stack_q8(a,256,256);q.key=stack_q8(a,256,64);q.value=stack_q8(a,256,64);q.output=stack_q8(a,128,256);q.index_query=stack_bf16(a,q.index_query);q.index_key=stack_bf16(a,q.index_key);}
    },layer);
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    auto& recurrent_weight=std::get<RecurrentWeights>(f.weights.layers[0]).attention.qkv;
    const auto mutable_trunk=g.upload(g.read(recurrent_weight.view),"generated mutable trunk Q8",false);a.views.push_back(mutable_trunk);recurrent_weight.view=mutable_trunk;
    const auto original_q8=stack_q8(a,256,shape.vocabulary);const auto mutable_head=g.upload(g.read(original_q8.view),"generated mutable Q8 vocabulary",false);a.views.push_back(mutable_head);f.weights.output={mutable_head,8};
#endif
    const auto base=g.memory().live_bytes;
    {
        TextStack serial(g,f.weights,shape,policy,spec),candidate(g,f.weights,shape,policy,spec,StackExecution::direct,512
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
            ,true
#endif
            );
        if(legacy_order)reject([&]{candidate.prepare_chunked_prefill(GdnChunkMode::cs64,512ull<<20,true);});
        candidate.prepare_chunked_prefill(mode,512ull<<20,legacy_order); require(candidate.chunked_prefill_enabled()&&candidate.chunked_prefill_bytes()>0,"chunked preparation unavailable");
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        candidate.prepare_final_hc_tap(64ull<<20);
        require(candidate.final_hc_tap_memory().capacity==512,"MTP input512 tap capacity");
        candidate.prepare_sampled_verification2(maximum_stack_verification_budget);
#endif
        reject([&]{candidate.prepare_transient_verification(64ull<<20);});reject([&]{candidate.prepare_transient_verification8(64ull<<20);});
        reject([&]{candidate.prepare_checkpoints({1,64ull<<20});});reject([&]{candidate.configure_known_layer_submissions(true);});
        reject([&] { candidate.prepare_tiled_prefill512(); });
        reject([&]{candidate.configure_known_grouped_ffn(false);});reject([&]{candidate.prepare_chunked_prefill(mode,512ull<<20);});
        constexpr uint32_t count=1024;std::vector<uint32_t> tokens(count);std::vector<float> rows(uint64_t(count)*256),memory(uint64_t(count)*4);auto history=empty_ngram_history(spec);
        for(uint32_t t=0;t<count;++t){tokens[t]=(t*3)%13;const auto ids=ngram_step(spec,policy.ngram,history,tokens[t]);history=ids.next;
            for(uint32_t j=0;j<256;++j)rows[uint64_t(t)*256+j]=float(int((t*13+j*7)%131)-65)/997;
            for(uint32_t j=0;j<4;++j)memory[uint64_t(t)*4+j]=float(int(ids.rows[j]%17)-8)/32;}
        std::optional<CommandTiming> timing;
        const auto run = [&](uint32_t at, uint32_t n) {
            return candidate.step_known(std::span(tokens).subspan(at, n), std::span(rows).subspan(uint64_t(at) * 256, uint64_t(n) * 256),
                std::span(memory).subspan(uint64_t(at) * 4, uint64_t(n) * 4), true, &timing);
        };
        const auto original_head=g.read(f.weights.output.view);auto bad=original_head;
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        const uint16_t inf=0x7c00;std::memcpy(bad.data(),&inf,2);
#else
        const float inf=INFINITY;std::memcpy(bad.data(),&inf,4);
#endif
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        if (point) {
            const auto charge = candidate.prefill_point_bytes();
            const auto before = g.memory().live_bytes;
            reject([&] { candidate.prepare_prefill_point(charge - 1); });
            const auto prior = candidate.chunked_prefill_bytes();
            candidate.prepare_prefill_point(charge + (1ull << 20));
            const auto actual = g.memory().live_bytes - before;
            require(actual >= charge && candidate.chunked_prefill_bytes() == prior + actual, "prefill point charge");
            const auto capture = [&](uint32_t base, uint32_t n, uint32_t cut) {
                return candidate.step_known_capture(std::span(tokens).subspan(base, n),
                    std::span(rows).subspan(base * 256, n * 256), std::span(memory).subspan(base * 4, n * 4),
                    true, &timing, cut);
            };
            reject([&] { capture(0, 8, 0); });
            reject([&] { capture(0, 8, 8); });
            const auto pristine = candidate.accepted_snapshot();
            const auto caches = candidate.chunked_cache_snapshot();
            g.write(f.weights.output.view, bad);
            reject([&] { capture(0, 8, 3); });
            g.write(f.weights.output.view, original_head);
            reject([&] { candidate.restore_prefill_point(); });
            require(candidate.accepted_snapshot() == pristine && candidate.chunked_cache_snapshot() == caches,
                    "failed capture published a partial transaction");
            for (uint32_t base : {0u, 3u}) for (uint32_t cut : {1u, 2u, 3u, 4u, 5u, 8u, 10u, 12u}) {
                constexpr uint32_t n = 17;
                const auto prime = [&] {
                    candidate.reset();
                    if (base) run(0, base);
                };
                prime();
                const auto control = run(base, n);
                const auto state = candidate.accepted_snapshot();
                const auto full = candidate.last_final_hc_rows();
                std::vector<float> hc(full.begin() + (cut - 1) * 512, full.begin() + cut * 512);
                const auto expected_history = candidate.lookups(std::span(tokens).subspan(base + n, 1));
                prime();
                const auto history_at_cut = candidate.lookups(std::span(tokens).subspan(base, cut)).back().next;
                const auto allocs = g.memory().allocations;
                const auto parent = capture(base, n, cut);
                require(parent.logits == control.logits && candidate.accepted_snapshot() == state &&
                        g.memory().allocations == allocs, "interior capture changed parent");
                require(candidate.lookup(tokens[base + n]).next == expected_history.front().next,
                        "interior capture changed parent history");
                require(candidate.restore_prefill_point() == base + cut &&
                        candidate.last_final_hc_count() == 1 &&
                        std::ranges::equal(hc, candidate.last_final_hc_rows()), "wrong prefill point row");
                const auto expected_next = ngram_step(spec, policy.ngram, history_at_cut, tokens[base + cut]);
                require(candidate.lookup(tokens[base + cut]).rows == expected_next.rows,
                        "wrong prefill point token ancestry");
                reject([&] { candidate.restore_prefill_point(); });
                const auto point_state = candidate.accepted_snapshot();
                const auto child = run(base + cut, 3);
                const auto resumed = candidate.accepted_snapshot();
                // Change every suffix embedding without changing the prefill
                // dimensions. The saved point and its continuation must agree.
                prime();
                auto suffix = std::span(rows).subspan((base + cut) * 256, (n - cut) * 256);
                for (float& x : suffix) x = -x;
                capture(base, n, cut);
                for (float& x : suffix) x = -x;
                candidate.restore_prefill_point();
                require(candidate.accepted_snapshot() == point_state, "suffix leaked into prefill point");
                require(run(base + cut, 3).logits == child.logits && candidate.accepted_snapshot() == resumed,
                        "prefill point continuation changed");
            }
            candidate.reset();
            run(0, 8);
            const auto saved = candidate.accepted_snapshot();
            const auto last = candidate.last_final_hc_residual();
            std::vector<float> expected_hc(last.begin(), last.end());
            require(!candidate.live_repeat_point_position(), "non-live stack exposed a repeat point");
            reject([&] { candidate.capture_live_repeat_point(); });
            reject([&] { candidate.restore_live_repeat_point(); });
            candidate.capture_current_prefill_point();
            const auto after = run(8, 3);
            run(11, 5);
            require(candidate.prefill_point_position() == 8 && candidate.restore_prefill_point() == 8,
                    "boundary point lost across appends");
            require(candidate.accepted_snapshot() == saved &&
                    std::ranges::equal(expected_hc, candidate.last_final_hc_residual()),
                    "boundary capture changed the prior target state");
            require(run(8, 3).logits == after.logits, "boundary restore changed continuation");
            candidate.capture_current_prefill_point();
            candidate.discard_prefill_point();
            run(11, 3);
            reject([&] { candidate.restore_prefill_point(); });
            candidate.reset();
            capture(0, 8, 3);
            candidate.reset();
            reject([&] { candidate.restore_prefill_point(); });

            // Publish just before, on and just after a pooled QSA index boundary.
            // The accepted snapshot covers history, the partial sum and all visible KV/index rows.
            const auto row = [&](uint32_t t) { return std::span(rows).subspan(t * 256, 256); };
            const auto ple = [&](uint32_t t) { return std::span(memory).subspan(t * 4, 4); };
            const auto ordinary = [&](uint32_t t) { return candidate.step(tokens[t], row(t), ple(t)); };
            const uint32_t boundary = 2 * shape.attention.compression;
            for (uint32_t t : {boundary - 2, boundary - 1, boundary}) {
                const auto prime = [&] { candidate.reset(); run(0, t); };
                prime();
                const auto expected = ordinary(t);
                const auto state = candidate.accepted_snapshot();
                const auto tap = candidate.last_final_hc_rows();
                const std::vector<float> hc(tap.begin(), tap.end());
                const auto next = ordinary(t + 1);
                const auto continued = candidate.accepted_snapshot();
                for (uint32_t pad : {t, t + 1}) {
                    prime();
                    const auto allocations = g.memory().allocations;
                    const auto before_step = candidate.accepted_snapshot();
                    reject([&] { candidate.step_masked_pair(tokens[t], row(t), ple(t), row(pad), ple(pad).first(3)); });
                    require(candidate.accepted_snapshot() == before_step, "invalid padding changed accepted state");
                    const auto result = candidate.step_masked_pair(tokens[t], row(t), ple(t), row(pad), ple(pad));
                    require(result.position == t && candidate.position() == t + 1 && result.logits == expected.logits &&
                            candidate.accepted_snapshot() == state && candidate.last_final_hc_count() == 1 &&
                            std::ranges::equal(hc, candidate.last_final_hc_rows()), "masked row changed active result");
                    require(result.batch.dispatches > expected.batch.dispatches && g.memory().allocations == allocations,
                            "masked pair skipped the physical second row or allocated scratch");
                    require(ordinary(t + 1).logits == next.logits && candidate.accepted_snapshot() == continued,
                            "masked row changed continuation");
                }
            }

            // Compare against isolated runs before any slot banks exist. Vary
            // token ancestry, the partial pool and the saved interior cut.
            struct Reference {
                uint32_t at, n, cut;
                std::vector<float> logits, next, child;
                std::vector<std::byte> state, continued, point, resumed;
            };
            std::array<Reference, 4> refs{};
            for (uint32_t i = 0; i < refs.size(); ++i) {
                auto& ref = refs[i];
                ref.at = 19 * i; ref.n = 11 + i; ref.cut = 3 + i;
                candidate.reset();
                ref.logits = capture(ref.at, ref.n, ref.cut).logits;
                ref.state = candidate.accepted_snapshot();
                ref.next = ordinary(ref.at + ref.n).logits;
                ref.continued = candidate.accepted_snapshot();
                candidate.restore_prefill_point();
                ref.point = candidate.accepted_snapshot();
                ref.child = run(ref.at + ref.cut, 3).logits;
                ref.resumed = candidate.accepted_snapshot();
            }
            // Two document cuts at rows 499 and 505 leave seven rows
            // before the 512-row packet boundary. Place the header inside
            // the next packet so the checkpoint includes both fragments.
            constexpr uint32_t document_end = 528, opener = 523, suffix_at = 817;
            const auto prefill_document = [&](bool retain, auto pause) {
                candidate.reset();
                uint32_t at = 0;
                for (uint32_t n : {499u, 6u, 7u}) {
                    const auto part = candidate.step_known(std::span(tokens).subspan(at, n),
                        std::span(rows).subspan(at * 256, n * 256), std::span(memory).subspan(at * 4, n * 4),
                        false, &timing);
                    at += n;
                    require(candidate.position() == at && !part.logits_available && part.logits.empty(),
                            "document fragment published logits or lost rows");
                    if (at == 499 || at == 512) pause(at);
                }
                return retain ? capture(at, document_end - at, opener - at) : run(at, document_end - at);
            };
            const auto uninterrupted = [](uint32_t) {};
            Reference doc{};
            doc.logits = prefill_document(false, uninterrupted).logits;
            doc.state = candidate.accepted_snapshot();
            doc.next = ordinary(document_end).logits;
            doc.continued = candidate.accepted_snapshot();
            // Restore the interior point of the full packet in isolation.
            // Shortening that packet to 11 rows would change its reductions.
            require(prefill_document(true, uninterrupted).logits == doc.logits && candidate.accepted_snapshot() == doc.state,
                    "document capture changed the isolated parent");
            require(candidate.restore_prefill_point() == opener, "wrong isolated document point");
            doc.point = candidate.accepted_snapshot();
            doc.child = run(suffix_at, 3).logits;
            doc.resumed = candidate.accepted_snapshot();
            const auto needed = candidate.live_lane_bytes(4);
            reject([&] { candidate.capture_live_latest_point(); });
            reject([&] { (void)candidate.prepare_live_lanes(4, needed); });
            candidate.reset();
            const auto empty = candidate.accepted_snapshot();
            const auto single = g.memory();
            reject([&] { (void)candidate.live_lane_bytes(1); });
            reject([&] { (void)candidate.live_lane_bytes(5); });
            reject([&] { candidate.select_live_lane(0); });
            reject([&] { (void)candidate.prepare_live_lanes(4, needed - 1); });
            require(g.memory().allocations == single.allocations && g.memory().live_bytes == single.live_bytes &&
                    candidate.accepted_snapshot() == empty, "underfunded lane preparation changed the stack");
            const auto charged = candidate.prepare_live_lanes(4, needed);
            const auto prepared = g.memory();
            // Three additional lanes, the independent page and all four
            // decode checkpoints packed into one allocation.
            require(charged == needed && charged > prepared.live_bytes - single.live_bytes &&
                    prepared.allocations == single.allocations + 5 &&
                    prepared.live_bytes > single.live_bytes && candidate.live_lane_bytes(4) == charged,
                    "live lane bank or metadata charge changed");
            reject([&] { candidate.capture_live_latest_point(); });
            reject([&] { (void)candidate.prepare_live_lanes(2, needed); });
            const auto select = [&](uint32_t slot) {
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
                const auto dispatches = g.lifetime_dispatches(), commands = g.lifetime_command_buffers();
#endif
                // Treat every populated slot as paused. The other slots
                // must still reproduce their solo logits and KV snapshots.
                candidate.select_live_lane(slot, candidate.position() != 0);
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
                require(g.lifetime_dispatches() == dispatches && g.lifetime_command_buffers() == commands,
                        "live switch submitted GPU work");
#endif
                require(g.memory().allocations == prepared.allocations && g.memory().live_bytes == prepared.live_bytes,
                        "live switch changed GPU charges");
            };
            for (uint32_t i = 0; i < refs.size(); ++i) {
                const auto& ref = refs[i];
                select(i);
                require(candidate.accepted_snapshot() == empty && !candidate.last_final_hc_count(),
                        "fresh live lane inherited state or output");
                require(capture(ref.at, ref.n, ref.cut).logits == ref.logits, "live prefill changed logits");
                select(i);
                reject([&] { candidate.select_live_lane(4); });
                require(candidate.accepted_snapshot() == ref.state && candidate.last_final_hc_count() == ref.n,
                        "reselection or invalid slot disturbed the current lane");
            }
            for (uint32_t i : {1u, 3u, 0u, 2u}) {
                const auto& ref = refs[i];
                select(i);
                require(!candidate.last_final_hc_count() && candidate.prefill_point_position() == ref.cut &&
                        candidate.accepted_snapshot() == ref.state, "live lane lost state or retained a stale tap");
                require(ordinary(ref.at + ref.n).logits == ref.next && candidate.accepted_snapshot() == ref.continued,
                        "switched lane continuation differs from solo");
                candidate.capture_live_latest_point();
            }
            for (uint32_t i : {0u, 2u, 3u, 1u}) {
                const auto& ref = refs[i];
                select(i);
                require(candidate.live_latest_point_position() == ref.n + 1 &&
                        candidate.accepted_snapshot() == ref.continued && candidate.restore_prefill_point() == ref.cut &&
                        candidate.accepted_snapshot() == ref.point, "switched live prompt point differs from solo");
                require(run(ref.at + ref.cut, 3).logits == ref.child && candidate.accepted_snapshot() == ref.resumed,
                        "switched prompt continuation differs from solo");
                candidate.reset();
                if (!i) {
                    // All three saved decode points must still be independent,
                    // even though their owners share one packed allocation.
                    for (uint32_t source : {2u, 3u, 1u}) {
                        require(candidate.inherit_live_prompt(source, refs[source].n + 1, true) &&
                                candidate.accepted_snapshot() == refs[source].continued,
                                "another slot overwrote the decode point");
                        require(!candidate.release_live_lane() && !candidate.live_prompt_children(source),
                                "empty tails moved KV or leaked a reference");
                    }
                }
            }
            select(0);
            const auto switched = prefill_document(true, [&](uint32_t at) {
                select(3);
                const auto& peer = refs[3];
                if (at == 499) {
                    require(capture(peer.at, peer.n, peer.cut).logits == peer.logits, "document disturbed peer input");
                } else {
                    require(ordinary(peer.at + peer.n).logits == peer.next, "document disturbed peer continuation");
                }
                select(0);
                require(candidate.position() == at, "document resumed at the wrong frontier");
            });
            require(switched.logits == doc.logits && candidate.accepted_snapshot() == doc.state &&
                    candidate.prefill_point_position() == opener, "switched document differs from plain solo");
            select(1);
            require(candidate.inherit_live_prompt(0, opener) && candidate.live_prompt_children(0) == 1 &&
                    candidate.accepted_snapshot() == doc.point, "document child inherited the wrong state");
            require(run(suffix_at, 3).logits == doc.child && candidate.accepted_snapshot() == doc.resumed,
                    "inherited document suffix differs from isolated replay");
            candidate.select_live_lane(0);
            require(candidate.accepted_snapshot() == doc.state && ordinary(document_end).logits == doc.next &&
                    candidate.accepted_snapshot() == doc.continued, "document child changed parent continuation");
            candidate.select_live_lane(1);
            require(candidate.accepted_snapshot() == doc.resumed, "parent decode overwrote document child");
            (void)candidate.release_live_lane();
            require(!candidate.live_prompt_children(0) && candidate.accepted_snapshot() == empty,
                    "document release leaked child state or reference");
            select(0);
            require(candidate.accepted_snapshot() == doc.continued && candidate.restore_prefill_point() == opener &&
                    candidate.accepted_snapshot() == doc.point, "document release changed parent or checkpoint");
            candidate.reset();
            select(3);
            require(candidate.accepted_snapshot() == refs[3].continued, "document child disturbed peer state");
            candidate.reset();
            // Keep each complete prompt in its own slot. Exercise an immediate
            // repeat, then repeated hits after other lanes have written KV.
            const auto repeat = [&](const Reference& ref) {
                const auto physical = candidate.chunked_cache_snapshot();
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
                const auto dispatches = g.lifetime_dispatches(), commands = g.lifetime_command_buffers();
#endif
                require(candidate.restore_live_repeat_point() == ref.n, "wrong live repeat frontier");
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
                // PLE history, one matrix/convolution pair and two partial pools.
                require(g.lifetime_dispatches() == dispatches + 5 && g.lifetime_command_buffers() == commands + 1,
                        "live repeat moved more than the packed state");
#endif
                require(candidate.live_repeat_point_position() == ref.n && !candidate.prefill_point_position() &&
                        !candidate.last_final_hc_count() && candidate.accepted_snapshot() == ref.state &&
                        candidate.chunked_cache_snapshot() == physical, "live repeat changed prompt, cache or taps");
                require(ordinary(ref.at + ref.n).logits == ref.next && candidate.accepted_snapshot() == ref.continued,
                        "live repeat changed continuation");
            };
            for (uint32_t i = 0; i < refs.size(); ++i) {
                const auto& ref = refs[i];
                select(i);
                reject([&] { candidate.capture_live_repeat_point(); });
                require(capture(ref.at, ref.n, ref.cut).logits == ref.logits, "repeat prefill changed logits");
                reject([&] { candidate.capture_live_repeat_point(); });
                reject([&] { candidate.restore_live_repeat_point(); });
                candidate.discard_prefill_point();
                candidate.capture_live_repeat_point();
                reject([&] { candidate.capture_live_latest_point(); });
                require(candidate.live_repeat_point_position() == ref.n && !candidate.prefill_point_position() &&
                        candidate.last_final_hc_count() == ref.n && candidate.accepted_snapshot() == ref.state,
                        "repeat capture disturbed the live prompt");
                reject([&] { candidate.capture_live_repeat_point(); });
                reject([&] { candidate.capture_current_prefill_point(); });
                reject([&] { capture(ref.at + ref.n, 8, 3); });
                repeat(ref);
                reject([&] { candidate.restore_prefill_point(); });
            }
            for (uint32_t i : {1u, 3u, 0u, 2u, 0u, 2u, 3u, 1u}) {
                const auto& ref = refs[i];
                select(i);
                require(candidate.accepted_snapshot() == ref.continued, "repeat changed another slot's reply");
                run(ref.at + ref.n + 1, 4 + i);
                repeat(ref);
            }
            for (uint32_t i = 0; i < refs.size(); ++i) {
                select(i);
                if (i % 2) candidate.discard_prefill_point();
                else candidate.reset();
                require(!candidate.live_repeat_point_position(), "retired repeat point still visible");
                reject([&] { candidate.restore_live_repeat_point(); });
            }
            // Replay the exact parent cuts in isolation before attaching
            // three siblings. Vary the parent bank, partial pool position,
            // tail lengths and the direction of the longest transfer.
            const auto siblings = [&](uint32_t owner, bool latest) {
                const auto& ref = refs[owner];
                const auto cut = latest ? ref.n : ref.cut;
                const auto& inherited = latest ? ref.state : ref.point;
                for (uint32_t i = 0; i < 4; ++i) {
                    select(i);
                    candidate.reset();
                    require(!candidate.live_latest_point_position(), "reset kept a decode checkpoint");
                }
                select(owner);
                std::array<std::vector<std::byte>, 4> branches;
                std::array<std::vector<float>, 4> answers;
                const auto suffix = [&](uint32_t i) { return run(127 + i * 29, 2 + i * 5); };
                for (uint32_t i = 0; i < 4; ++i) if (i != owner) {
                    candidate.reset();
                    capture(ref.at, ref.n, ref.cut);
                    if (latest) candidate.discard_prefill_point();
                    else candidate.restore_prefill_point();
                    answers[i] = suffix(i).logits;
                    branches[i] = candidate.accepted_snapshot();
                }
                candidate.reset();
                capture(ref.at, ref.n, ref.cut);
                const auto tap = candidate.last_final_hc_rows();
                const std::vector<float> hc(tap.begin(), tap.end());
                candidate.capture_live_latest_point();
                require(candidate.accepted_snapshot() == ref.state && candidate.live_latest_point_position() == ref.n &&
                        candidate.prefill_point_position() == ref.cut && std::ranges::equal(hc, candidate.last_final_hc_rows()),
                        "decode checkpoint changed parent state or output");
                reject([&] { (void)candidate.inherit_live_prompt(owner, ref.cut); });
                uint32_t children = 0;
                for (uint32_t i = 0; i < 4; ++i) if (i != owner) {
                    candidate.select_live_lane(i);
                    reject([&] { (void)candidate.inherit_live_prompt(owner, ref.cut + 1); });
                    reject([&] { (void)candidate.inherit_live_prompt(4, ref.cut); });
                    reject([&] { (void)candidate.inherit_live_prompt(owner, cut, !latest); });
                    if (children)
                        reject([&] { (void)candidate.inherit_live_prompt(owner, latest ? ref.cut : ref.n, !latest); });
                    require(candidate.accepted_snapshot() == empty && candidate.live_prompt_children(owner) == children,
                            "refused inheritance leaked state");
                    require(candidate.inherit_live_prompt(owner, cut, latest) &&
                            candidate.live_prompt_children(owner) == ++children &&
                            candidate.accepted_snapshot() == inherited && !candidate.last_final_hc_count(),
                            "borrowed prompt differs from isolated restore");
                    reject([&] { (void)candidate.inherit_live_prompt(owner, ref.cut); });
                    reject([&] { candidate.truncate_shared_kv(0); });
                    require(suffix(i).logits == answers[i] && candidate.accepted_snapshot() == branches[i],
                            "private sibling suffix differs from solo");
                }
                require(candidate.select_live_lane(owner) && candidate.accepted_snapshot() == ref.state,
                        "prompt child changed parent state");
                reject([&] { candidate.reset(); });
                reject([&] { candidate.discard_prefill_point(); });
                reject([&] { candidate.restore_prefill_point(); });
                require(ordinary(ref.at + ref.n).logits == ref.next && candidate.accepted_snapshot() == ref.continued,
                        "parent continuation changed with children");
                reject([&] { candidate.capture_live_latest_point(); });
                require(candidate.live_latest_point_position() == ref.n, "pinned checkpoint replaced");
                for (uint32_t i : {0u, 2u, 1u, 3u, 0u, 1u, 2u, 3u}) {
                    candidate.select_live_lane(i);
                    require(candidate.accepted_snapshot() == (i == owner ? ref.continued : branches[i]),
                            "shared bank lost the private tail or partial index");
                }
                for (uint32_t i : {3u, 1u, 2u, 0u}) if (i != owner) {
                    candidate.select_live_lane(i);
                    require(candidate.accepted_snapshot() == branches[i], "release changed a sibling");
                    candidate.reset();
                    require(candidate.live_prompt_children(owner) == --children && candidate.accepted_snapshot() == empty,
                            "borrower leaked after release");
                    run(291 + i * 8, 8);
                    candidate.select_live_lane(owner);
                    require(candidate.accepted_snapshot() == ref.continued, "recycled slot overwrote its former root");
                }
                candidate.capture_live_latest_point();
                require(candidate.live_latest_point_position() == ref.n + 1, "drained checkpoint did not advance");
                const auto peer = (owner + 1) % 4;
                select(peer);
                candidate.reset();
                reject([&] { (void)candidate.inherit_live_prompt(owner, ref.n, true); });
                require(candidate.inherit_live_prompt(owner, ref.n + 1, true) &&
                        candidate.accepted_snapshot() == ref.continued, "replacement point differs from parent");
                (void)candidate.release_live_lane();
                require(candidate.inherit_live_prompt(owner, ref.cut) && candidate.accepted_snapshot() == ref.point,
                        "decode point displaced prompt after drain");
                (void)candidate.release_live_lane();
                select(owner);
                require(!children && !candidate.live_prompt_children(owner) && candidate.restore_prefill_point() == ref.cut &&
                        !candidate.live_latest_point_position() &&
                        candidate.accepted_snapshot() == ref.point && g.memory().allocations == prepared.allocations &&
                        g.memory().live_bytes == prepared.live_bytes, "live branch charge or owner checkpoint leaked");
            };
            for (uint32_t owner = 0; owner < refs.size(); ++owner) {
                siblings(owner, false);
                siblings(owner, true);
            }
            // A partial pool, its running sum, all complete index rows and the
            // exact KV must survive the original slot's reuse and truncation.
            select(1);
            candidate.reset();
            reject([&] { candidate.capture_live_page(); });
            reject([&] { candidate.restore_live_page(); });
            run(115, 19);
            const auto document = candidate.accepted_snapshot();
            candidate.capture_live_page();
            reject([&] { candidate.capture_live_page(); });
            const auto tail_logits = capture(134, 12, 6).logits;
            const auto complete = candidate.accepted_snapshot();
            candidate.discard_prefill_point();
            candidate.capture_live_repeat_point();
            const auto replay_document = [&] {
                require(candidate.live_page_position() == 19 && candidate.restore_live_page() == 19 &&
                        candidate.accepted_snapshot() == document && !candidate.live_repeat_point_position() &&
                        !candidate.prefill_point_position() && !candidate.last_final_hc_count(),
                        "page restore kept stale state or lost document rows");
                require(capture(134, 12, 6).logits == tail_logits && candidate.accepted_snapshot() == complete,
                        "page restore changed suffix logits or KV");
            };
            select(0);
            candidate.reset();
            run(211, 20);
            reject([&] { candidate.capture_live_page(); });
            candidate.capture_live_repeat_point();
            replay_document();
            // Restoring into either end of an active explicit borrow is unsafe.
            select(2);
            candidate.reset();
            require(candidate.inherit_live_prompt(0, 25) != 0, "missing document suffix prompt");
            reject([&] { candidate.restore_live_page(); });
            candidate.select_live_lane(0);
            reject([&] { candidate.restore_live_page(); });
            candidate.select_live_lane(2);
            (void)candidate.release_live_lane();
            select(1);
            require(candidate.restore_live_repeat_point() == 31 && candidate.accepted_snapshot() == complete,
                    "foreign document restore displaced the original slot");
            candidate.reset();
            run(145, 25);
            const auto replacement = candidate.accepted_snapshot();
            reject([&] { candidate.capture_live_page(); });
            select(3);
            candidate.reset();
            replay_document();
            select(1);
            require(candidate.accepted_snapshot() == replacement, "page restore altered the replacement request");
            candidate.truncate_shared_kv(12);
            select(0);
            replay_document();
            select(1);
            replay_document();
            candidate.discard_live_page();
            select(3);
            require(!candidate.live_page_position(), "discarded document still visible");
            reject([&] { candidate.restore_live_page(); });
            candidate.reset();
            run(211, 3);
            const auto short_document = candidate.accepted_snapshot();
            candidate.capture_live_page();
            select(1);
            require(candidate.restore_live_page() == 3 && candidate.accepted_snapshot() == short_document,
                    "page without a complete index pool was not restored");
            candidate.discard_live_page();
            candidate.reset();
            require(g.memory().allocations == prepared.allocations && g.memory().live_bytes == prepared.live_bytes,
                    "page replacement changed live GPU charges");
            // The cut and the parent's first decode both straddle a partial
            // QSA pool. Three groups pause after GDN and after only one of
            // the two QSA layers has written its private suffix rows.
            constexpr uint32_t owner = 1, child = 0, sentinel = 2;
            const auto& root = refs[0];
            const auto& guard = refs[sentinel];
            for (uint32_t slot : {owner, child, sentinel}) {
                select(slot);
                candidate.reset();
            }
            capture(guard.at, guard.n, guard.cut);
            select(owner);
            capture(root.at, root.n, root.cut);
            const auto decode = [&](uint32_t index) {
                const auto t = root.at + root.n + index;
                return candidate.step_masked_pair(tokens[t], row(t), ple(t), row(t + 233), ple(t + 233));
            };
            std::array<std::vector<float>, 3> parent_logits;
            std::array<std::vector<std::byte>, 4> parent_state;
            parent_state[0] = root.state;
            for (uint32_t i = 0; i < parent_logits.size(); ++i) {
                parent_logits[i] = decode(i).logits;
                parent_state[i + 1] = candidate.accepted_snapshot();
            }
            const auto interrupted = [&](uint32_t n, uint32_t groups, uint32_t cancel_after,
                                         bool fail_last = false, bool latest = false) {
                constexpr uint32_t at = 387;
                const uint32_t marker = n > 4 ? n - 4 : 1;
                const uint32_t cut = latest ? root.n + 1 : root.cut;
                const auto& inherited = latest ? parent_state[1] : root.point;
                // Preserve both prefill cuts and the full physical packet width in the replay.
                candidate.reset();
                capture(root.at, root.n, root.cut);
                if (latest) {
                    decode(0);
                    candidate.discard_prefill_point();
                } else candidate.restore_prefill_point();
                const auto solo = capture(at, n, marker);
                const auto state = candidate.accepted_snapshot();
                const auto tap = candidate.last_final_hc_rows();
                const std::vector<float> hc(tap.begin(), tap.end());
                candidate.reset();
                capture(root.at, root.n, root.cut);
                if (latest) {
                    decode(0);
                    candidate.capture_live_latest_point();
                }
                select(child);
                require(candidate.inherit_live_prompt(owner, cut, latest) && candidate.live_prompt_children(owner) == 1 &&
                        candidate.accepted_snapshot() == inherited, "interrupted suffix inherited wrong point");
                const auto ids = std::span(tokens).subspan(at, n);
                uint32_t decoded = latest ? 1 : 0;
                for (uint32_t group = 0; group < groups; ++group) {
                    if (fail_last && group + 1 == groups) {
                        // Fail only after the other lane has decoded and the last layer has written KV.
                        g.write(f.weights.output.view, bad);
                        reject([&] { (void)candidate.step_live_suffix(ids, {}, {}, groups, marker); });
                        g.write(f.weights.output.view, original_head);
                        require(candidate.position() == cut && candidate.accepted_snapshot() == inherited &&
                                !candidate.prefill_point_position() && !candidate.last_final_hc_count(),
                                "failed final group published child output");
                        require(capture(at, n, marker).logits == solo.logits && candidate.accepted_snapshot() == state,
                                "failed child packet could not retry from its inherited position");
                        break;
                    }
                    const auto done = group ? candidate.step_live_suffix(ids, {}, {}, groups, marker)
                        : candidate.step_live_suffix(ids, std::span(rows).subspan(at * 256, n * 256),
                            std::span(memory).subspan(at * 4, n * 4), groups, marker);
                    if (group + 1 == groups) {
                        require(done && !cancel_after && done->position == cut && done->logits_available &&
                                done->batch.dispatches == solo.batch.dispatches && done->logits == solo.logits &&
                                candidate.position() == cut + n && candidate.accepted_snapshot() == state &&
                                candidate.prefill_point_position() == cut + marker &&
                                std::ranges::equal(hc, candidate.last_final_hc_rows()),
                                "resumed child differs from isolated full-width capture");
                        break;
                    }
                    require(!done && candidate.position() == cut && candidate.accepted_snapshot() == inherited &&
                            !candidate.prefill_point_position() && !candidate.last_final_hc_count(),
                            "partial suffix published state, marker or tap");
                    reject([&] { (void)candidate.step_live_suffix(std::span(tokens).subspan(at + 1, n),
                                                                 {}, {}, groups, marker); });
                    reject([&] { (void)candidate.step_live_suffix(ids, {}, {}, groups, marker + 1); });
                    reject([&] { (void)candidate.step(tokens[at], row(at), ple(at)); });
                    // A latest child can yield before either tail has any
                    // attention rows. That switch legitimately copies zero.
                    const auto moved = candidate.select_live_lane(owner);
                    require((latest || moved) && candidate.accepted_snapshot() == parent_state[decoded],
                            "paused child changed the parent's accepted state");
                    reject([&] { candidate.capture_live_latest_point(); });
                    reject([&] { (void)run(730, 5); });
                    require(decode(decoded).logits == parent_logits[decoded] &&
                            candidate.accepted_snapshot() == parent_state[decoded + 1],
                            "parent decode during a paused suffix differs from solo");
                    ++decoded;
                    require(candidate.select_live_lane(child, true) && candidate.position() == cut &&
                            candidate.accepted_snapshot() == inherited, "parent decode disturbed paused suffix");
                    if (group + 1 == cancel_after) break;
                }
                require(candidate.release_live_lane() && !candidate.live_prompt_children(owner) &&
                        !candidate.prefill_point_position() && candidate.accepted_snapshot() == empty,
                        "interrupted child release leaked state or reference");
                select(sentinel);
                require(candidate.accepted_snapshot() == guard.state && candidate.prefill_point_position() == guard.cut,
                        "interrupted child disturbed an unrelated lane");
                select(owner);
                require(candidate.accepted_snapshot() == parent_state[decoded] &&
                        candidate.live_latest_point_position() == (latest ? cut : 0) &&
                        candidate.restore_prefill_point() == root.cut && candidate.accepted_snapshot() == root.point,
                        "child release changed parent continuation or checkpoint");
            };
            interrupted(2, 2, 0);
            interrupted(25, 3, 1);
            interrupted(25, 3, 2);
            interrupted(25, 3, 0);
            interrupted(32, 2, 0);
            interrupted(29, 3, 0, true);
            interrupted(25, 3, 0, false, true);
            interrupted(25, 3, 2, false, true);
            interrupted(29, 3, 0, true, true);
            require(g.memory().allocations == prepared.allocations && g.memory().live_bytes == prepared.live_bytes,
                    "paused or aborted child changed live GPU accounting");
            // Leave a nonzero slot selected for the enclosing resource-leak check.
        } else
#endif
        {
        for(uint32_t at:{0u,512u}){
            const uint32_t n=at?37:512;const auto accepted=candidate.accepted_snapshot(),physical=candidate.chunked_cache_snapshot();g.write(f.weights.output.view,bad);
            reject([&]{static_cast<void>(run(at,n));});require(candidate.position()==at&&candidate.accepted_snapshot()==accepted,"failed chunked stack published state/history");
            require(candidate.chunked_cache_snapshot()==physical,"failed chunked stack did not restore full physical cache capacity");g.write(f.weights.output.view,original_head);
            const auto allocations=g.memory().allocations;const auto result=run(at,n);require(result.position==at&&candidate.position()==at+n&&g.memory().allocations==allocations,"chunked commit/allocation invariant");
            require(timing && timing->host_record_ms >= 0 && timing->host_flush_ms >= 0 && timing->host_commit_ms >= 0 && timing->host_wait_and_check_ms >= 0, "invalid single-command host intervals");
            const double host_ms = timing->host_record_ms + timing->host_flush_ms + timing->host_commit_ms + timing->host_wait_and_check_ms;
            require(std::abs(host_ms - result.batch.wall_ms) < 1e-6, "prefill command intervals do not account for stack wall time");
            require(!timing->metal_schedule_ms || (std::isfinite(*timing->metal_schedule_ms) && *timing->metal_schedule_ms >= 0), "invalid Metal scheduling interval");
            StackResult expected;for(uint32_t t=at;t<at+n;++t)expected=serial.step(tokens[t],std::span(rows).subspan(uint64_t(t)*256,256),std::span(memory).subspan(uint64_t(t)*4,4));
            stack_compare(result.logits,expected.logits);
        }
        candidate.reset();require(candidate.position()==0,"chunked reset prefix");const auto rerun=run(0,3);require(rerun.position==0&&candidate.position()==3,"chunked reset reuse");
        const auto single_accepted=candidate.accepted_snapshot(),single_physical=candidate.chunked_cache_snapshot();g.write(f.weights.output.view,bad);
        reject([&]{static_cast<void>(run(3,1));});require(candidate.position()==3&&candidate.accepted_snapshot()==single_accepted&&candidate.chunked_cache_snapshot()==single_physical,"ordinary single-input path lost physical rollback");
        require(!timing, "failed prefill retained command timing");
        timing.emplace();
        g.write(f.weights.output.view,original_head);const auto single=run(3,1);require(single.position==3&&candidate.position()==4,"ordinary single-input publication");
        require(!timing, "single-token fallback reported batched prefill clocks");
        serial.reset();StackResult single_reference;for(uint32_t t=0;t<4;++t)single_reference=serial.step(tokens[t],std::span(rows).subspan(uint64_t(t)*256,256),std::span(memory).subspan(uint64_t(t)*4,4));
        stack_compare(single.logits,single_reference.logits);
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
        const auto ids=std::span(tokens).subspan(4,3);const auto proposed=candidate.sampled_verification_depth2_lookups(ids);
        std::vector<float> verify_memory(12);for(uint32_t t=0;t<3;++t)for(uint32_t j=0;j<4;++j)verify_memory[t*4+j]=float(int(proposed[t].rows[j]%17)-8)/32;
        const auto verify_rows=std::span(rows).subspan(4*256,3*256);const auto accepted=candidate.accepted_snapshot();
        struct Choose { bool throwing=false;static uint32_t run(void* context,const StackSampledVerificationRows& r){
            require(r.count==3&&r.residual_width==512&&r.final_hc_rows.size()==3*512,"input512 verifier row geometry");
            for(auto logits:r.logits)for(auto v:logits)require(std::isfinite(v),"input512 nonfinite verifier logits");
            if(static_cast<Choose*>(context)->throwing)throw FormatError("generated selector refusal");return 1;}} choice{true};
        reject([&]{static_cast<void>(candidate.verify_sampled_depth2(ids,verify_rows,verify_memory,4,{Choose::run,&choice}));});
        require(candidate.position()==4&&candidate.accepted_snapshot()==accepted&&candidate.last_final_hc_count()==1,"input512 verifier refusal published state");
        choice.throwing=false;const auto allocations=g.memory().allocations;
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
        const auto decode_before = g.raw_decode_routes();
#endif
        const auto verified=candidate.verify_sampled_depth2(ids,verify_rows,verify_memory,4,{Choose::run,&choice});
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
        if (g.raw_decode_enabled()) { const auto routes=g.raw_decode_routes();require(routes[0]>decode_before[0]&&routes[1]>decode_before[1],"sampled input512 verifier bypassed raw Q4_K/Q5_1 routes"); }
#endif
        require(verified.committed==1&&candidate.position()==5&&candidate.last_final_hc_count()==1&&g.memory().allocations==allocations,"input512 verifier publication/allocation");
        const auto reference=serial.step(tokens[4],std::span(rows).subspan(4*256,256),std::span(memory).subspan(4*4,4));stack_compare(verified.logits,reference.logits);
        const auto continued=candidate.step(tokens[5],std::span(rows).subspan(5*256,256),std::span(memory).subspan(5*4,4));
        const auto ordinary=serial.step(tokens[5],std::span(rows).subspan(5*256,256),std::span(memory).subspan(5*4,4));stack_compare(continued.logits,ordinary.logits);

        // Compare the same trunk/chunk arithmetic with only final output work omitted. All HC rows remain host-visible for unchanged MTP priming.
        TextStack eager(g,f.weights,shape,policy,spec,StackExecution::direct,512,true);eager.prepare_chunked_prefill(mode,512ull<<20,legacy_order);eager.prepare_final_hc_tap(64ull<<20);
        // Reset ignores old suffix bytes, so initialise both complete physical capacities through the same valid lineage before comparing them.
        candidate.reset();for(uint32_t at:{0u,512u}){const auto input=std::span(tokens).subspan(at,512);const auto embedding_rows=std::span(rows).subspan(uint64_t(at)*256,512*256);const auto memory_rows=std::span(memory).subspan(uint64_t(at)*4,512*4);static_cast<void>(candidate.step_known(input,embedding_rows,memory_rows));static_cast<void>(eager.step_known(input,embedding_rows,memory_rows));}
#ifdef TOKSPUR_PRIVATE_Q8_THREE_ROWS
        if(g.q8_three_rows_enabled())for(uint32_t consumed:{1u,2u,3u}){
            candidate.reset();eager.reset();const auto deferred=candidate.step_known(std::span(tokens).first(512),std::span(rows).first(512*256),std::span(memory).first(512*4),false);
            require(!deferred.logits_available&&deferred.logits.empty()&&candidate.position()==512,"N3 capacity512 deferred prefix claimed logits");
            const auto final=candidate.step_known(std::span(tokens).subspan(512,1),std::span(rows).subspan(512*256,256),std::span(memory).subspan(512*4,4),true);
            require(final.logits_available&&candidate.position()==513,"N3 capacity512 final tail omitted logits");
            static_cast<void>(eager.step_known(std::span(tokens).first(512),std::span(rows).first(512*256),std::span(memory).first(512*4),false));
            static_cast<void>(eager.step_known(std::span(tokens).subspan(512,1),std::span(rows).subspan(512*256,256),std::span(memory).subspan(512*4,4),true));
            require(candidate.accepted_snapshot()==eager.accepted_snapshot(),"N3 verifier control starts from different input512 state");
            const auto proposals=std::span(tokens).subspan(513,3);const auto lookup=candidate.sampled_verification_depth2_lookups(proposals);std::vector<float> input_memory(12);
            for(uint32_t t=0;t<3;++t)for(uint32_t j=0;j<4;++j)input_memory[t*4+j]=float(int(lookup[t].rows[j]%17)-8)/32;
            const auto input_rows=std::span(rows).subspan(513*256,3*256);const auto before=candidate.accepted_snapshot();const std::vector<float> hc(candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end());
            struct SelectN3{uint32_t consumed;bool throwing=false;static uint32_t choose(void* p,const StackSampledVerificationRows& r){auto& self=*static_cast<SelectN3*>(p);require(r.count==3,"N3 capacity512 verifier lost row count");if(self.throwing)throw FormatError("generated N3 selector failure");return self.consumed;}} selection{consumed,true};
            reject([&]{static_cast<void>(candidate.verify_sampled_depth2(proposals,input_rows,input_memory,513,{SelectN3::choose,&selection}));});
            require(candidate.position()==513&&candidate.accepted_snapshot()==before&&std::equal(hc.begin(),hc.end(),candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end()),"N3 selector failure published accepted state/HC");
            selection.throwing=false;struct CancelN3{uint32_t polls=0;static bool requested(void* p){return ++static_cast<CancelN3*>(p)->polls==2;}} cancel;
            reject([&]{static_cast<void>(candidate.verify_sampled_depth2(proposals,input_rows,input_memory,513,{SelectN3::choose,&selection},{CancelN3::requested,&cancel}));});
            require(candidate.position()==513&&candidate.accepted_snapshot()==before,"N3 post-execution cancellation published accepted state");
            const auto routes_before=g.q8_three_rows_routes();const auto out=candidate.verify_sampled_depth2(proposals,input_rows,input_memory,513,{SelectN3::choose,&selection});const auto routes=g.q8_three_rows_routes();
            require(out.committed==consumed&&candidate.position()==513+consumed&&routes[0]>routes_before[0],"N3 input512 verification did not complete genuine three-row dispatches");
            StackResult expected;std::vector<float> expected_hc;for(uint32_t t=513;t<513+consumed;++t){expected=eager.step(tokens[t],std::span(rows).subspan(uint64_t(t)*256,256),std::span(memory).subspan(uint64_t(t)*4,4));const auto tap=eager.last_final_hc_residual();expected_hc.insert(expected_hc.end(),tap.begin(),tap.end());}
            require(std::equal(out.logits.begin(),out.logits.end(),expected.logits.begin(),expected.logits.end())&&candidate.accepted_snapshot()==eager.accepted_snapshot()&&std::equal(expected_hc.begin(),expected_hc.end(),candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end()),"N3 input512 sampled commit changed exact logits, accepted state or HC rows");
            const uint32_t next=513+consumed;const auto continued=candidate.step(tokens[next],std::span(rows).subspan(uint64_t(next)*256,256),std::span(memory).subspan(uint64_t(next)*4,4));const auto control=eager.step(tokens[next],std::span(rows).subspan(uint64_t(next)*256,256),std::span(memory).subspan(uint64_t(next)*4,4));require(continued.logits==control.logits&&candidate.accepted_snapshot()==eager.accepted_snapshot(),"N3 rejected-tail overwrite or later ordinary continuation changed");
        }
#endif
        const auto original_trunk=g.read(mutable_trunk);auto broken_trunk=original_trunk;const uint16_t invalid_scale=0x7c00;std::memcpy(broken_trunk.data(),&invalid_scale,2);
        const uint64_t final_dispatches=3+g.gemv_dispatches(f.weights.mixer.down.encoding,512,32)+g.gemv_dispatches(f.weights.mixer.up.encoding,32,512)+g.gemv_dispatches(f.weights.output.encoding,256,shape.vocabulary);
        for(const auto& plan:std::vector<std::vector<uint32_t>>{{1,511,512},{512,512},{512,37}}){
            candidate.reset();eager.reset();uint32_t at=0;
            for(size_t packet=0;packet<plan.size();++packet){const auto n=plan[packet];const bool final=packet+1==plan.size();
                const auto input=std::span(tokens).subspan(at,n);const auto embeddings=std::span(rows).subspan(uint64_t(at)*256,uint64_t(n)*256);const auto memories=std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4);
                const auto expected=eager.step_known(input,embeddings,memories);const auto state=candidate.accepted_snapshot(),physical=candidate.chunked_cache_snapshot();const std::vector<float> old_hc(candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end());
                g.write(mutable_trunk,broken_trunk);reject([&]{static_cast<void>(candidate.step_known(input,embeddings,memories,final));});g.write(mutable_trunk,original_trunk);
                require(candidate.position()==at&&candidate.accepted_snapshot()==state&&candidate.chunked_cache_snapshot()==physical,"deferred/final failure lost published state or physical QSA rollback");
                require(std::equal(old_hc.begin(),old_hc.end(),candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end()),"deferred failure published candidate final HC rows");
                if(!final)g.write(f.weights.output.view,bad);const auto allocations=g.memory().allocations;
#ifdef TOKSPUR_PRIVATE_GDN_LEGACY_BATCH
                const auto encoded_before=g.gdn_legacy_batch_encoded_calls();
#endif
                const auto actual=candidate.step_known(input,embeddings,memories,final);if(!final)g.write(f.weights.output.view,original_head);
#ifdef TOKSPUR_PRIVATE_GDN_LEGACY_BATCH
                require(g.gdn_legacy_batch_encoded_calls()-encoded_before==(legacy_order&&n>1?1u:0u),"generated old-order route did not encode exactly the actual recurrent layer count");
#endif
                require(actual.logits_available==final&&(final?actual.logits==expected.logits:actual.logits.empty()),"deferred/final logits readiness or exact final result differs");
                require(actual.batch.dispatches+(final?0:final_dispatches)==expected.batch.dispatches&&g.memory().allocations==allocations,"deferred dispatch/allocation accounting differs from independent final output plan");
                require(candidate.accepted_snapshot()==eager.accepted_snapshot()&&candidate.chunked_cache_snapshot()==eager.chunked_cache_snapshot(),"omitting final output changed accepted trunk state or physical cache");
                require(candidate.last_final_hc_count()==n&&std::equal(candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end(),eager.last_final_hc_rows().begin(),eager.last_final_hc_rows().end()),"omitting final output changed HC rows used for MTP priming");
                at+=n;
            }
            if(at<tokens.size()){const auto actual=candidate.step(tokens[at],std::span(rows).subspan(uint64_t(at)*256,256),std::span(memory).subspan(uint64_t(at)*4,4));const auto expected=eager.step(tokens[at],std::span(rows).subspan(uint64_t(at)*256,256),std::span(memory).subspan(uint64_t(at)*4,4));require(actual.logits_available&&actual.logits==expected.logits,"ordinary continuation after deferred prefill changed");}
        }

#endif
        }
    }
#ifdef TOKSPUR_PRIVATE_PREFILL_CHUNK
    if (!point && mode == GdnChunkMode::fused && !legacy_order && std::get<RecurrentWeights>(f.weights.layers.front()).ffn.gate.encoding == 8)
        tiled_prefill_case(g, f.weights, shape, policy, spec);
#endif
    require(g.memory().live_bytes==base,"chunked stack resource leak");
}
#if defined(TOKSPUR_PRIVATE_PREFILL_HC_DOWN_F32) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
// The accepted snapshot is typed in the existing stable order: exact prefix/history, F32 state, then visible BF16 QSA cache rows.
void hc_down_state_compare(std::span<const std::byte> actual, std::span<const std::byte> expected, StackShape shape, uint32_t prefix) {
    require(actual.size() == expected.size(), "HC down accepted-state snapshot extent");
    size_t offset = sizeof(uint32_t) + sizeof(NgramHistory{}.previous);
    require(actual.size() >= offset && std::equal(actual.begin(), actual.begin() + offset, expected.begin()), "HC down prefix/history changed");
    const auto part = [&](uint64_t count, bool bf16) {
        const auto bytes = checked_mul(count, bf16 ? 2 : 4); require(bytes <= actual.size() - offset, "HC down state section extent");
        double error = 0, signal = 0;
        for (uint64_t i = 0; i < count; ++i) {
            float x, y;
            if (bf16) { uint16_t a, b; std::memcpy(&a, actual.data() + offset + i * 2, 2); std::memcpy(&b, expected.data() + offset + i * 2, 2); x = read_bf16(a); y = read_bf16(b); }
            else { std::memcpy(&x, actual.data() + offset + i * 4, 4); std::memcpy(&y, expected.data() + offset + i * 4, 4); }
            require(std::isfinite(x) && std::isfinite(y), "nonfinite HC down accepted state"); const double d = double(x) - y; error += d * d; signal += double(y) * y;
        }
        const auto nmse = signal ? error / signal : error; require(nmse <= 1e-6, "HC down accepted-state fixed NMSE gate"); worst = std::max(worst, nmse); offset += bytes;
    };
    part(uint64_t(shape.memory.branches) * shape.memory.channels * (shape.memory.kernel - 1) * shape.memory.dilation, false);
    part(gdn_state_count(shape.recurrent), false); part(gdn_qkv_count(shape.recurrent) * (shape.recurrent.kernel - 1), false);
    part(shape.attention.index_width, false);
    part(uint64_t(prefix) * shape.attention.kv_heads * shape.attention.head_width, true);
    part(uint64_t(prefix) * shape.attention.kv_heads * shape.attention.head_width, true);
    part(uint64_t(prefix / shape.attention.compression) * shape.attention.index_width, true);
    require(offset == actual.size(), "HC down accepted-state decoder omitted bytes");
}
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
struct OperatorStateEvidence {
    std::vector<std::vector<std::byte>> logits, hc, accepted, physical;
    std::vector<uint32_t> prefixes;
    std::vector<bool> ready;
    bool operator==(const OperatorStateEvidence&) const = default;
};
struct OperatorStateSink {
    uint64_t owner=0,physical_batches=0,closed_owners=0; BatchResult sum{};
    static bool emit(void* p,const OperatorCheckpointRecord& tag,const BatchResult* physical,const BatchResult& total) noexcept {
        try {
            auto& self=*static_cast<OperatorStateSink*>(p);if(self.owner!=tag.owner_batch){self.owner=tag.owner_batch;self.sum={};}
            if(physical){++self.physical_batches;self.sum.dispatches+=physical->dispatches;self.sum.wall_ms+=physical->wall_ms;self.sum.gpu_ms+=physical->gpu_ms;}
            require(total.dispatches==self.sum.dispatches&&total.wall_ms==self.sum.wall_ms&&total.gpu_ms==self.sum.gpu_ms,"stack diagnostic owner rollup differs from its physical batches");
            if(tag.owner_final)++self.closed_owners;return true;
        }catch(...){return false;}
    }
};
#endif
void hc_down_actual_state_case(const char* library, bool enabled, bool concurrent
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
    ,OperatorStateEvidence* evidence=nullptr,bool diagnostic=false
#ifdef TOKSPUR_PRIVATE_DENSE_Q8_STAGED
    ,bool staged_dense=false
#ifdef TOKSPUR_PRIVATE_HC_ROWS
    ,bool hc_rows=false
#endif
#endif
#endif
    ) {
    // Actual HC width/rank, coupled trunk channels and minimal supported core/FFN dimensions. Old F32 fixture weights remain owned.
    const StackShape shape{{4,2560,320},{2560,1,2,128,32,4},{2560,4,2,32,2,32,32,4,16,1024},{2560,32,2,1},{4,2560,4,4,3},13,1};
    const StackPolicy policy{{0.08838835f,1e-6f,L2Mode::add_squared_epsilon,1e-6f},{QueryPacking::head_query_gate,RotaryPairs::split_half,1e-6f},RouterMode::softmax,true,{HashOrder::newest_first,NgramBoundary(0),true}};
    const NgramSpec spec{3,2,1,13,11,12,{3,5,7},{0,7,18,31},{7,11,13,17}};
    constexpr uint64_t graph_budget = 1ull << 30;
    MetalGraph g(library, graph_budget); g.configure_small_gemv(16); g.configure_block_gemv(3); g.configure_hc_exact(HcExactMode::combined);
    g.configure_prefill_dense_f32(true); g.configure_prefill_grouped_f32(true); g.configure_prefill_hc_down_f32(enabled);
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
    g.configure_concurrent_dispatch(concurrent);
#else
    require(!concurrent, "HC down concurrent fixture requires the concurrent build");
#endif
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
    OperatorStateSink checkpoint_sink;if(diagnostic)g.configure_operator_checkpoints(OperatorStateSink::emit,&checkpoint_sink,16384);
#ifdef TOKSPUR_PRIVATE_DENSE_Q8_STAGED
    if(staged_dense){
#ifndef TOKSPUR_PRIVATE_HC_DOWN_STAGED
        require(!enabled,"operator staged state control requires HC down off");
#endif
        g.configure_prefill_dense_staged_f32(true);
    }
#ifdef TOKSPUR_PRIVATE_HC_ROWS
    if(hc_rows){require(staged_dense,"HC row state control requires staged dense");g.configure_prefill_hc_rows(true);}
#endif
#endif
#endif
    const auto expected_hc_down = [&](uint32_t n) {
#if defined(TOKSPUR_PRIVATE_HC_DOWN_STAGED) && defined(TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS)
        return enabled && (staged_dense ? n >= 2 && n <= 512 : n == 512);
#else
        return enabled && n == 512;
#endif
    };
    const auto initial = g.memory().live_bytes;
    {
        Assets a{g,std::mt19937(44),{},{},{}}; const std::array<uint32_t,1> attention_layers{1}; auto f = fixture(a,shape,2,attention_layers);
        for (auto& layer : f.weights.layers) std::visit([&](auto& w) {
            for (auto* read : {&w.attention_read,&w.ffn_read}) { read->down=stack_q8(a,10240,320); read->up=stack_q8(a,320,10240); }
            auto& m=w.ffn; m.gate=stack_q8(a,2560,32,2); m.up=stack_q8(a,2560,32,2); m.down=stack_q8(a,32,2560,2);
            m.shared_gate=stack_q8(a,2560,32); m.shared_up=stack_q8(a,2560,32); m.shared_down=stack_q8(a,32,2560);
            if constexpr (std::is_same_v<std::decay_t<decltype(w)>,RecurrentWeights>) {
                w.attention.qkv=stack_q8(a,2560,uint32_t(gdn_qkv_count(shape.recurrent))); w.attention.gate=stack_q8(a,2560,64); w.attention.output=stack_q8(a,64,2560);
            } else {
                auto& q=w.attention; q.query_gate=stack_q8(a,2560,256); q.key=stack_q8(a,2560,64); q.value=stack_q8(a,2560,64); q.output=stack_q8(a,128,2560);
                q.index_query=stack_bf16(a,q.index_query); q.index_key=stack_bf16(a,q.index_key);
            }
        }, layer);
        auto& recurrent_weight=std::get<RecurrentWeights>(f.weights.layers[0]).attention.qkv;
        const auto mutable_trunk=g.upload(g.read(recurrent_weight.view),"generated actual-HC mutable trunk Q8",false); a.views.push_back(mutable_trunk); recurrent_weight.view=mutable_trunk;
        const auto q8_head=stack_q8(a,2560,shape.vocabulary); const auto mutable_head=g.upload(g.read(q8_head.view),"generated actual-HC mutable head Q8",false); a.views.push_back(mutable_head); f.weights.output={mutable_head,8};
        const auto original_head=g.read(mutable_head), original_trunk=g.read(mutable_trunk); auto bad_head=original_head,bad_trunk=original_trunk; const uint16_t invalid=0x7c00;
        std::memcpy(bad_head.data(),&invalid,2); std::memcpy(bad_trunk.data(),&invalid,2);
        uint64_t retained_host_payload=0; for (const auto& v:a.floats) retained_host_payload+=v.capacity()*sizeof(float); for (const auto& v:a.doubles) retained_host_payload+=v.capacity()*sizeof(double);
        const auto base=g.memory().live_bytes;
        constexpr uint32_t count=550; std::vector<uint32_t> tokens(count); std::vector<float> rows(uint64_t(count)*2560),memory(uint64_t(count)*4); auto history=empty_ngram_history(spec);
        for(uint32_t t=0;t<count;++t) { tokens[t]=(t*3)%13; const auto ids=ngram_step(spec,policy.ngram,history,tokens[t]); history=ids.next;
            for(uint32_t j=0;j<2560;++j) rows[uint64_t(t)*2560+j]=float(int((t*13+j*7)%131)-65)/997;
            for(uint32_t j=0;j<4;++j) memory[uint64_t(t)*4+j]=float(int(ids.rows[j]%17)-8)/32;
        }
        {
            TextStack candidate(g,f.weights,shape,policy,spec,StackExecution::direct,512,true); candidate.prepare_chunked_prefill(GdnChunkMode::fused,512ull<<20); candidate.prepare_final_hc_tap(64ull<<20);
            const auto run=[&](uint32_t at,uint32_t n,bool emit=true) {
                const auto routes=g.hc_exact_routes(); const auto allocations=g.memory().allocations;
                const auto encoded_before=g.prefill_hc_down_f32_encoded_calls();
                auto out=candidate.step_known(std::span(tokens).subspan(at,n),std::span(rows).subspan(uint64_t(at)*2560,uint64_t(n)*2560),std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4),emit);
                const auto after=g.hc_exact_routes(); require(after[0]-routes[0]==(expected_hc_down(n)?0:4ull*n),"actual-HC active/fallback physical route count");
                require(g.prefill_hc_down_f32_encoded_calls()-encoded_before==(expected_hc_down(n)?4u:0u),"actual-HC encoded route count differs from its four eligible call sites");
                require(g.memory().allocations==allocations,"actual-HC chunk allocated during encoding");
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
                if(evidence){const auto lb=std::as_bytes(std::span(out.logits)),hb=std::as_bytes(candidate.last_final_hc_rows());evidence->logits.emplace_back(lb.begin(),lb.end());evidence->hc.emplace_back(hb.begin(),hb.end());evidence->accepted.push_back(candidate.accepted_snapshot());evidence->physical.push_back(candidate.chunked_cache_snapshot());evidence->prefixes.push_back(candidate.position());evidence->ready.push_back(out.logits_available);}
#endif
                return out;
            };
            const auto fail=[&](uint32_t at,uint32_t n,bool emit,bool trunk) {
                const auto accepted=candidate.accepted_snapshot(),physical=candidate.chunked_cache_snapshot(); const std::vector<float> hc(candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end()); const auto routes=g.hc_exact_routes();
                const auto encoded_before=g.prefill_hc_down_f32_encoded_calls();
                g.write(trunk?mutable_trunk:mutable_head,trunk?bad_trunk:bad_head);
                reject([&] { static_cast<void>(candidate.step_known(std::span(tokens).subspan(at,n),std::span(rows).subspan(uint64_t(at)*2560,uint64_t(n)*2560),std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4),emit)); });
                g.write(trunk?mutable_trunk:mutable_head,trunk?original_trunk:original_head);
                const auto encoded_after=g.prefill_hc_down_f32_encoded_calls();
                require(encoded_after>=encoded_before&&encoded_after-encoded_before<=(expected_hc_down(n)?4u:0u),"failed actual-HC encoded calls rewound or crossed their eligible boundary");
                require(candidate.position()==at&&candidate.accepted_snapshot()==accepted&&candidate.chunked_cache_snapshot()==physical,"actual-HC failure lost accepted state or physical QSA rollback");
                require(std::equal(hc.begin(),hc.end(),candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end())&&g.hc_exact_routes()==routes,"actual-HC failure published HC rows or successful routes");
            };
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
            if(evidence){
                fail(0,512,true,false);static_cast<void>(run(0,512));fail(512,37,true,false);static_cast<void>(run(512,37));fail(549,1,true,false);static_cast<void>(run(549,1));
                const auto encoded=g.prefill_hc_down_f32_encoded_calls();candidate.reset();require(g.prefill_hc_down_f32_encoded_calls()==encoded,"diagnostic reset rewound encoded lifetime");
                fail(0,512,false,true);static_cast<void>(run(0,512,false));static_cast<void>(run(512,1,true));
                require(evidence->prefixes==std::vector<uint32_t>({512,549,550,512,513}),"diagnostic state evidence lost its bounded lineage");
            }else
#endif
            {
            {
                TextStack serial(g,f.weights,shape,policy,spec); serial.prepare_final_hc_tap(1ull<<20);
                for (uint32_t at : {0u,512u}) {
                    const uint32_t n=at?37:512; fail(at,n,true,false); const auto actual=run(at,n); std::vector<float> hc; hc.reserve(uint64_t(n)*10240); StackResult expected;
                    for(uint32_t t=at;t<at+n;++t) { expected=serial.step(tokens[t],std::span(rows).subspan(uint64_t(t)*2560,2560),std::span(memory).subspan(uint64_t(t)*4,4)); const auto tap=serial.last_final_hc_residual(); hc.insert(hc.end(),tap.begin(),tap.end()); }
                    require(actual.logits_available&&candidate.position()==at+n&&candidate.last_final_hc_count()==n,"actual-HC chunk publication/readiness");
                    stack_compare(actual.logits,expected.logits); stack_compare(candidate.last_final_hc_rows(),hc); hc_down_state_compare(candidate.accepted_snapshot(),serial.accepted_snapshot(),shape,at+n);
                }
                fail(549,1,true,false); const auto actual=run(549,1); const auto expected=serial.step(tokens[549],std::span(rows).subspan(549*2560,2560),std::span(memory).subspan(549*4,4)); stack_compare(actual.logits,expected.logits); hc_down_state_compare(candidate.accepted_snapshot(),serial.accepted_snapshot(),shape,550);
                const auto encoded_reset_before=g.prefill_hc_down_f32_encoded_calls(); candidate.reset(); require(g.prefill_hc_down_f32_encoded_calls()==encoded_reset_before,"reset rewound the HC down encoded lifetime"); serial.reset(); require(candidate.position()==0,"actual-HC reset prefix"); const auto reset=run(0,3); StackResult ordinary;
                for(uint32_t t=0;t<3;++t) ordinary=serial.step(tokens[t],std::span(rows).subspan(uint64_t(t)*2560,2560),std::span(memory).subspan(uint64_t(t)*4,4));
                stack_compare(reset.logits,ordinary.logits); stack_compare(candidate.last_final_hc_residual(),serial.last_final_hc_residual()); hc_down_state_compare(candidate.accepted_snapshot(),serial.accepted_snapshot(),shape,3);
            }
            {
                candidate.reset(); TextStack eager(g,f.weights,shape,policy,spec,StackExecution::direct,512,true); eager.prepare_chunked_prefill(GdnChunkMode::fused,512ull<<20); eager.prepare_final_hc_tap(64ull<<20);
                for(uint32_t at : {0u,512u}) {
                    const uint32_t n=at?1:512; const bool final=at!=0; fail(at,n,final,!final);
                    const auto expected=eager.step_known(std::span(tokens).subspan(at,n),std::span(rows).subspan(uint64_t(at)*2560,uint64_t(n)*2560),std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4));
                    if(!final)g.write(mutable_head,bad_head); const auto actual=run(at,n,final); if(!final)g.write(mutable_head,original_head);
                    require(actual.logits_available==final&&(final?actual.logits==expected.logits:actual.logits.empty()),"actual-HC deferred/final readiness changed");
                    require(candidate.accepted_snapshot()==eager.accepted_snapshot()&&candidate.last_final_hc_count()==n&&std::equal(candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end(),eager.last_final_hc_rows().begin(),eager.last_final_hc_rows().end()),"actual-HC deferred path changed exact same-policy state or HC rows");
                }
            }
            }
        }
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
        if(diagnostic)require(checkpoint_sink.physical_batches>checkpoint_sink.closed_owners&&checkpoint_sink.closed_owners>=5,"diagnostic stack did not exercise genuine checkpointed owners");
#endif
        require(g.memory().live_bytes==base,"actual-HC stack fixture leaked resources");
        std::cout<<"Actual-HC generated state mode="<<(enabled?"on":"off")<<" concurrent="<<concurrent<<" graph_budget="<<graph_budget<<" retained_fixture_gpu_bytes="<<base-initial<<" retained_host_reference_payload_bytes="<<retained_host_payload<<" graph_peak_bytes="<<g.memory().peak_bytes<<" worst_fixed_nmse="<<worst<<" no model/fidelity or timing admission\n";
    }
    require(g.memory().live_bytes==initial,"actual-HC fixture assets leaked");
}
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
#ifdef TOKSPUR_PRIVATE_DENSE_Q8_STAGED
#ifdef TOKSPUR_PRIVATE_HC_ROWS
#ifdef TOKSPUR_PRIVATE_HC_DOWN_STAGED
#include "route_attribution_controls.inc"
#include "kernel_search_capture_controls.inc"
#include "kernel_step2_controls.inc"
void operator_hc_down_staged_state_pair(const char* library, bool concurrent) {
    const StackShape shape{{4,2560,320},{2560,1,2,128,32,4},{2560,4,2,32,2,32,32,4,16,1024},{2560,32,2,1},{4,2560,4,4,3},13,1};
    OperatorStateEvidence baseline, ordinary;
    hc_down_actual_state_case(library, false, concurrent, &baseline, false, true, true);
    for (bool diagnostic : {false, true}) {
        OperatorStateEvidence candidate; hc_down_actual_state_case(library, true, concurrent, &candidate, diagnostic, true, true);
        require(candidate.prefixes == baseline.prefixes && candidate.ready == baseline.ready && candidate.logits.size() == baseline.logits.size(), "staged HC down changed publication boundaries");
        const auto compare = [](const std::vector<std::byte>& actual, const std::vector<std::byte>& expected) {
            require(actual.size() == expected.size() && actual.size() % sizeof(float) == 0, "staged HC down F32 evidence extent");
            if (actual.empty()) return;
            std::vector<float> a(actual.size() / sizeof(float)), b(expected.size() / sizeof(float));
            std::memcpy(a.data(), actual.data(), actual.size()); std::memcpy(b.data(), expected.data(), expected.size()); stack_compare(a, b);
        };
        for (size_t i = 0; i < candidate.logits.size(); ++i) {
            compare(candidate.logits[i], baseline.logits[i]); compare(candidate.hc[i], baseline.hc[i]);
            hc_down_state_compare(candidate.accepted[i], baseline.accepted[i], shape, candidate.prefixes[i]);
        }
        if (!diagnostic) ordinary = candidate;
        else require(candidate == ordinary, "staged HC down diagnostic changed exact same-policy state or physical cache");
    }
    std::cout << "Staged HC down off/on generated full-logit and accepted-state NMSE gates pass; failed submissions restore exact physical cache within each policy; concurrent=" << concurrent << " worst_fixed_nmse=" << worst << " no model or latency admission\n";
}
#endif
void operator_hc_rows_state_pair(const char* library,bool concurrent){
    OperatorStateEvidence baseline;hc_down_actual_state_case(library,false,concurrent,&baseline,false,true,false);
    for(bool diagnostic:{false,true}){OperatorStateEvidence candidate;hc_down_actual_state_case(library,false,concurrent,&candidate,diagnostic,true,true);require(candidate==baseline,"HC rows changed exact logits, HC, accepted state or physical rollback");}
    std::cout<<"Generated exact HC row batching full-state and physical-rollback pair pass; concurrent="<<concurrent<<" no model or timing admission\n";
}
#ifdef TOKSPUR_PRIVATE_MOE_ROUTER_WINDOW
OperatorStateEvidence router_window_actual_state_case(const char* library,bool router_window,bool concurrent,bool diagnostic) {
    const StackShape shape{{4,2560,320},{2560,1,2,128,32,4},{2560,4,2,32,2,32,32,4,16,1024},{2560,32,512,10},{4,2560,4,4,3},13,1};
    const StackPolicy policy{{0.08838835f,1e-6f,L2Mode::add_squared_epsilon,1e-6f},{QueryPacking::head_query_gate,RotaryPairs::split_half,1e-6f},RouterMode::softmax,true,{HashOrder::newest_first,NgramBoundary(0),true}};
    const NgramSpec spec{3,2,1,13,11,12,{3,5,7},{0,7,18,31},{7,11,13,17}};
    MetalGraph g(library,2ull<<30);g.configure_small_gemv(16);g.configure_block_gemv(3);g.configure_hc_exact(HcExactMode::combined);
    g.configure_prefill_dense_f32(true);g.configure_prefill_grouped_f32(true);g.configure_prefill_dense_staged_f32(true);g.configure_prefill_hc_rows(true);
    g.configure_prefill_router_window(router_window);
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
    g.configure_concurrent_dispatch(concurrent);
#else
    require(!concurrent,"router window concurrent fixture requires the concurrent build");
#endif
    OperatorStateSink checkpoint_sink;if(diagnostic)g.configure_operator_checkpoints(OperatorStateSink::emit,&checkpoint_sink,16384);
    const auto initial=g.memory().live_bytes;
    OperatorStateEvidence evidence;
    {
        Assets a{g,std::mt19937(44),{},{},{}};auto small=shape;small.experts.experts=2;small.experts.selected=1;const std::array<uint32_t,1> attention_layers{1};auto f=fixture(a,small,2,attention_layers);
        for(auto& layer:f.weights.layers)std::visit([&](auto& w){
            for(auto* read:{&w.attention_read,&w.ffn_read}){read->down=stack_q8(a,10240,320);read->up=stack_q8(a,320,10240);}
            auto& m=w.ffn;m.router=a.matrix(2560*512).first;m.gate=stack_q8(a,2560,32,512);m.up=stack_q8(a,2560,32,512);m.down=stack_q8(a,32,2560,512);m.shared_gate=stack_q8(a,2560,32);m.shared_up=stack_q8(a,2560,32);m.shared_down=stack_q8(a,32,2560);
            if constexpr(std::is_same_v<std::decay_t<decltype(w)>,RecurrentWeights>){w.attention.qkv=stack_q8(a,2560,uint32_t(gdn_qkv_count(shape.recurrent)));w.attention.gate=stack_q8(a,2560,64);w.attention.output=stack_q8(a,64,2560);}
            else {auto& q=w.attention;q.query_gate=stack_q8(a,2560,256);q.key=stack_q8(a,2560,64);q.value=stack_q8(a,2560,64);q.output=stack_q8(a,128,2560);q.index_query=stack_bf16(a,q.index_query);q.index_key=stack_bf16(a,q.index_key);}
        },layer);
        auto& recurrent_weight=std::get<RecurrentWeights>(f.weights.layers[0]).attention.qkv;
        const auto mutable_trunk=g.upload(g.read(recurrent_weight.view),"generated router-window mutable trunk Q8",false);a.views.push_back(mutable_trunk);recurrent_weight.view=mutable_trunk;
        const auto q8_head=stack_q8(a,2560,shape.vocabulary);const auto mutable_head=g.upload(g.read(q8_head.view),"generated router-window mutable head Q8",false);a.views.push_back(mutable_head);f.weights.output={mutable_head,8};
        const auto original_head=g.read(mutable_head),original_trunk=g.read(mutable_trunk);auto bad_head=original_head,bad_trunk=original_trunk;const uint16_t invalid=0x7c00;
        std::memcpy(bad_head.data(),&invalid,2);std::memcpy(bad_trunk.data(),&invalid,2);
        const auto base=g.memory().live_bytes;
        constexpr uint32_t count=550;std::vector<uint32_t> tokens(count);std::vector<float> rows(uint64_t(count)*2560),memory(uint64_t(count)*4);auto history=empty_ngram_history(spec);
        for(uint32_t t=0;t<count;++t){tokens[t]=(t*3)%13;const auto ids=ngram_step(spec,policy.ngram,history,tokens[t]);history=ids.next;
            for(uint32_t j=0;j<2560;++j)rows[uint64_t(t)*2560+j]=float(int((t*13+j*7)%131)-65)/997;
            for(uint32_t j=0;j<4;++j)memory[uint64_t(t)*4+j]=float(int(ids.rows[j]%17)-8)/32;
        }
        {
            TextStack candidate(g,f.weights,shape,policy,spec,StackExecution::direct,512,true);candidate.prepare_chunked_prefill(GdnChunkMode::fused,512ull<<20);candidate.prepare_final_hc_tap(64ull<<20);
            const auto run=[&](uint32_t at,uint32_t n,bool emit=true){
                const auto allocations=g.memory().allocations;const auto encoded_before=g.router_window_encoded();
                auto out=candidate.step_known(std::span(tokens).subspan(at,n),std::span(rows).subspan(uint64_t(at)*2560,uint64_t(n)*2560),std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4),emit);
                const auto encoded_after=g.router_window_encoded();const uint64_t expected_delta=(router_window&&n>=2&&n<=512)?2u:0u;
                for(size_t i=0;i<4;++i)require(encoded_after[i]-encoded_before[i]==expected_delta,"router window encoded call delta differs");
                require(g.memory().allocations==allocations,"router window chunk allocated during encoding");
                const auto lb=std::as_bytes(std::span(out.logits)),hb=std::as_bytes(candidate.last_final_hc_rows());
                evidence.logits.emplace_back(lb.begin(),lb.end());evidence.hc.emplace_back(hb.begin(),hb.end());evidence.accepted.push_back(candidate.accepted_snapshot());evidence.physical.push_back(candidate.chunked_cache_snapshot());evidence.prefixes.push_back(candidate.position());evidence.ready.push_back(out.logits_available);
                return out;
            };
            const auto fail=[&](uint32_t at,uint32_t n,bool emit,bool trunk){
                const auto accepted=candidate.accepted_snapshot(),physical=candidate.chunked_cache_snapshot();const std::vector<float> hc(candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end());
                const auto encoded_before=g.router_window_encoded();
                g.write(trunk?mutable_trunk:mutable_head,trunk?bad_trunk:bad_head);
                reject([&]{static_cast<void>(candidate.step_known(std::span(tokens).subspan(at,n),std::span(rows).subspan(uint64_t(at)*2560,uint64_t(n)*2560),std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4),emit));});
                g.write(trunk?mutable_trunk:mutable_head,trunk?original_trunk:original_head);
                const auto encoded_after=g.router_window_encoded();const uint64_t max_delta=(router_window&&n>=2&&n<=512)?2u:0u;
                for(size_t i=0;i<4;++i)require(encoded_after[i]>=encoded_before[i]&&encoded_after[i]-encoded_before[i]<=max_delta,"failed router window encoded calls rewound or crossed boundary");
                require(candidate.position()==at&&candidate.accepted_snapshot()==accepted&&candidate.chunked_cache_snapshot()==physical,"router window failure lost accepted state or physical QSA rollback");
                require(std::equal(hc.begin(),hc.end(),candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end()),"router window failure published HC rows");
            };
            fail(0,512,true,false);static_cast<void>(run(0,512));fail(512,37,true,false);static_cast<void>(run(512,37));fail(549,1,true,false);static_cast<void>(run(549,1));
            const auto encoded=g.router_window_encoded();candidate.reset();require(g.router_window_encoded()==encoded,"router window reset rewound encoded lifetime");
            fail(0,512,false,true);static_cast<void>(run(0,512,false));static_cast<void>(run(512,1,true));
            require(evidence.prefixes==std::vector<uint32_t>({512,549,550,512,513}),"router window state evidence lost its bounded lineage");
        }
        if(diagnostic)require(checkpoint_sink.physical_batches>checkpoint_sink.closed_owners&&checkpoint_sink.closed_owners>=5,"router window diagnostic stack did not exercise genuine checkpointed owners");
        require(g.memory().live_bytes==base,"router window stack fixture leaked resources");
    }
    require(g.memory().live_bytes==initial,"router window fixture assets leaked");
    return evidence;
}
void operator_router_window_state_pair(const char* library,bool concurrent){
    const auto baseline=router_window_actual_state_case(library,false,concurrent,false);
    for(bool diagnostic:{false,true}){const auto candidate=router_window_actual_state_case(library,true,concurrent,diagnostic);require(candidate==baseline,"router window changed exact logits, HC, accepted state or physical rollback");}
    std::cout<<"Generated exact MoE router window full-state and physical-rollback pair pass; concurrent="<<concurrent<<" no model or timing admission\n";
}
#ifdef TOKSPUR_PRIVATE_HC_DOWN_WINDOW
OperatorStateEvidence hc_down_window_actual_state_case(const char* library,bool hc_down_window,bool concurrent,bool diagnostic) {
    const StackShape shape{{4,2560,320},{2560,1,2,128,32,4},{2560,4,2,32,2,32,32,4,16,1024},{2560,32,512,10},{4,2560,4,4,3},13,1};
    const StackPolicy policy{{0.08838835f,1e-6f,L2Mode::add_squared_epsilon,1e-6f},{QueryPacking::head_query_gate,RotaryPairs::split_half,1e-6f},RouterMode::softmax,true,{HashOrder::newest_first,NgramBoundary(0),true}};
    const NgramSpec spec{3,2,1,13,11,12,{3,5,7},{0,7,18,31},{7,11,13,17}};
    MetalGraph g(library,2ull<<30);g.configure_small_gemv(16);g.configure_block_gemv(3);g.configure_hc_exact(HcExactMode::combined);
    g.configure_prefill_dense_f32(true);g.configure_prefill_grouped_f32(true);g.configure_prefill_dense_staged_f32(true);g.configure_prefill_hc_rows(true);
    g.configure_prefill_router_window(true);g.configure_prefill_hc_down_window(hc_down_window);
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
    g.configure_concurrent_dispatch(concurrent);
#else
    require(!concurrent,"HC down window concurrent fixture requires the concurrent build");
#endif
    OperatorStateSink checkpoint_sink;if(diagnostic)g.configure_operator_checkpoints(OperatorStateSink::emit,&checkpoint_sink,16384);
    const auto initial=g.memory().live_bytes;
    OperatorStateEvidence evidence;
    {
        Assets a{g,std::mt19937(44),{},{},{}};auto small=shape;small.experts.experts=2;small.experts.selected=1;const std::array<uint32_t,1> attention_layers{1};auto f=fixture(a,small,2,attention_layers);
        for(auto& layer:f.weights.layers)std::visit([&](auto& w){
            for(auto* read:{&w.attention_read,&w.ffn_read}){read->down=stack_q8(a,10240,320);read->up=stack_q8(a,320,10240);}
            auto& m=w.ffn;m.router=a.matrix(2560*512).first;m.gate=stack_q8(a,2560,32,512);m.up=stack_q8(a,2560,32,512);m.down=stack_q8(a,32,2560,512);m.shared_gate=stack_q8(a,2560,32);m.shared_up=stack_q8(a,2560,32);m.shared_down=stack_q8(a,32,2560);
            if constexpr(std::is_same_v<std::decay_t<decltype(w)>,RecurrentWeights>){w.attention.qkv=stack_q8(a,2560,uint32_t(gdn_qkv_count(shape.recurrent)));w.attention.gate=stack_q8(a,2560,64);w.attention.output=stack_q8(a,64,2560);}
            else {auto& q=w.attention;q.query_gate=stack_q8(a,2560,256);q.key=stack_q8(a,2560,64);q.value=stack_q8(a,2560,64);q.output=stack_q8(a,128,2560);q.index_query=stack_bf16(a,q.index_query);q.index_key=stack_bf16(a,q.index_key);}
        },layer);
        auto& recurrent_weight=std::get<RecurrentWeights>(f.weights.layers[0]).attention.qkv;
        const auto mutable_trunk=g.upload(g.read(recurrent_weight.view),"generated hc-down-window mutable trunk Q8",false);a.views.push_back(mutable_trunk);recurrent_weight.view=mutable_trunk;
        const auto q8_head=stack_q8(a,2560,shape.vocabulary);const auto mutable_head=g.upload(g.read(q8_head.view),"generated hc-down-window mutable head Q8",false);a.views.push_back(mutable_head);f.weights.output={mutable_head,8};
        const auto original_head=g.read(mutable_head),original_trunk=g.read(mutable_trunk);auto bad_head=original_head,bad_trunk=original_trunk;const uint16_t invalid=0x7c00;
        std::memcpy(bad_head.data(),&invalid,2);std::memcpy(bad_trunk.data(),&invalid,2);
        const auto base=g.memory().live_bytes;
        constexpr uint32_t count=550;std::vector<uint32_t> tokens(count);std::vector<float> rows(uint64_t(count)*2560),memory(uint64_t(count)*4);auto history=empty_ngram_history(spec);
        for(uint32_t t=0;t<count;++t){tokens[t]=(t*3)%13;const auto ids=ngram_step(spec,policy.ngram,history,tokens[t]);history=ids.next;
            for(uint32_t j=0;j<2560;++j)rows[uint64_t(t)*2560+j]=float(int((t*13+j*7)%131)-65)/997;
            for(uint32_t j=0;j<4;++j)memory[uint64_t(t)*4+j]=float(int(ids.rows[j]%17)-8)/32;
        }
        {
            TextStack candidate(g,f.weights,shape,policy,spec,StackExecution::direct,512,true);candidate.prepare_chunked_prefill(GdnChunkMode::fused,512ull<<20);candidate.prepare_final_hc_tap(64ull<<20);
            const auto run=[&](uint32_t at,uint32_t n,bool emit=true){
                const auto allocations=g.memory().allocations;const auto encoded_before=g.hc_down_window_encoded();
                auto out=candidate.step_known(std::span(tokens).subspan(at,n),std::span(rows).subspan(uint64_t(at)*2560,uint64_t(n)*2560),std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4),emit);
                const auto encoded_after=g.hc_down_window_encoded();const uint64_t expected_delta=(hc_down_window&&n>=2&&n<=512)?4u:0u;
                require(encoded_after-encoded_before==expected_delta,"HC down window encoded call delta differs");
                require(g.memory().allocations==allocations,"HC down window chunk allocated during encoding");
                const auto lb=std::as_bytes(std::span(out.logits)),hb=std::as_bytes(candidate.last_final_hc_rows());
                evidence.logits.emplace_back(lb.begin(),lb.end());evidence.hc.emplace_back(hb.begin(),hb.end());evidence.accepted.push_back(candidate.accepted_snapshot());evidence.physical.push_back(candidate.chunked_cache_snapshot());evidence.prefixes.push_back(candidate.position());evidence.ready.push_back(out.logits_available);
                return out;
            };
            const auto fail=[&](uint32_t at,uint32_t n,bool emit,bool trunk){
                const auto accepted=candidate.accepted_snapshot(),physical=candidate.chunked_cache_snapshot();const std::vector<float> hc(candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end());
                const auto encoded_before=g.hc_down_window_encoded();
                g.write(trunk?mutable_trunk:mutable_head,trunk?bad_trunk:bad_head);
                reject([&]{static_cast<void>(candidate.step_known(std::span(tokens).subspan(at,n),std::span(rows).subspan(uint64_t(at)*2560,uint64_t(n)*2560),std::span(memory).subspan(uint64_t(at)*4,uint64_t(n)*4),emit));});
                g.write(trunk?mutable_trunk:mutable_head,trunk?original_trunk:original_head);
                const auto encoded_after=g.hc_down_window_encoded();const uint64_t max_delta=(hc_down_window&&n>=2&&n<=512)?4u:0u;
                require(encoded_after>=encoded_before&&encoded_after-encoded_before<=max_delta,"failed HC down window encoded calls rewound or crossed boundary");
                require(candidate.position()==at&&candidate.accepted_snapshot()==accepted&&candidate.chunked_cache_snapshot()==physical,"HC down window failure lost accepted state or physical QSA rollback");
                require(std::equal(hc.begin(),hc.end(),candidate.last_final_hc_rows().begin(),candidate.last_final_hc_rows().end()),"HC down window failure published HC rows");
            };
            fail(0,512,true,false);static_cast<void>(run(0,512));fail(512,37,true,false);static_cast<void>(run(512,37));fail(549,1,true,false);static_cast<void>(run(549,1));
            const auto encoded=g.hc_down_window_encoded();candidate.reset();require(g.hc_down_window_encoded()==encoded,"HC down window reset rewound encoded lifetime");
            fail(0,512,false,true);static_cast<void>(run(0,512,false));static_cast<void>(run(512,1,true));
            require(evidence.prefixes==std::vector<uint32_t>({512,549,550,512,513}),"HC down window state evidence lost its bounded lineage");
        }
        if(diagnostic)require(checkpoint_sink.physical_batches>checkpoint_sink.closed_owners&&checkpoint_sink.closed_owners>=5,"HC down window diagnostic stack did not exercise genuine checkpointed owners");
        require(g.memory().live_bytes==base,"HC down window stack fixture leaked resources");
    }
    require(g.memory().live_bytes==initial,"HC down window fixture assets leaked");
    return evidence;
}
void operator_hc_down_window_state_pair(const char* library,bool concurrent){
    const auto baseline=hc_down_window_actual_state_case(library,false,concurrent,false);
    for(bool diagnostic:{false,true}){const auto candidate=hc_down_window_actual_state_case(library,true,concurrent,diagnostic);require(candidate==baseline,"HC down window changed exact logits, HC, accepted state or physical rollback");}
    std::cout<<"Generated exact HC down window full-state and physical-rollback pair pass; concurrent="<<concurrent<<" no model or timing admission\n";
}
#include "qsa_sparse_controls.inc"
#include "gdn_ported_controls.inc"
#endif
#endif
#endif
void operator_staged_dense_state_pair(const char* library,bool concurrent){
    OperatorStateEvidence baseline;hc_down_actual_state_case(library,false,concurrent,&baseline,false,false);
    for(bool diagnostic:{false,true}){OperatorStateEvidence candidate;hc_down_actual_state_case(library,false,concurrent,&candidate,diagnostic,true);require(candidate==baseline,"operator staged dense changed exact full logits, HC, accepted state, readiness or complete physical rollback");}
    std::cout<<"Generated operator staged dense exact state/physical rollback OFF/ON pair pass; concurrent="<<concurrent<<" HCdown=off no model or timing admission\n";
}
#endif
void operator_checkpoint_state_pair(const char* library,bool concurrent){
    for(bool enabled:{false,true}){OperatorStateEvidence ordinary,diagnostic;hc_down_actual_state_case(library,enabled,concurrent,&ordinary,false);hc_down_actual_state_case(library,enabled,concurrent,&diagnostic,true);require(ordinary==diagnostic,"diagnostic OFF/ON changed exact full logits, HC rows, accepted state or complete physical cache");}
    std::cout<<"Generated diagnostic OFF/ON exact full-state and physical-rollback pair pass; concurrent="<<concurrent<<" no model or timing admission\n";
}
#endif

#if defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_DENSE_Q8_STAGED) && defined(TOKSPUR_PRIVATE_HC_ROWS) && defined(TOKSPUR_PRIVATE_RAW_DECODE)
void qwen4_chunked_prefill_case(const char* library) {
    // Full Qwen4 geometry: channels = 2048, branches = 4, width = 8192, rank = 256,
    // GDN value_heads = 32, QSA query_heads = 16 / kv_heads = 2 (GQA 8:1),
    // MoE experts = 256 / selected = 8 / hidden = 512, BF16 GDN alpha/beta,
    // mixed BF16 & Q8_0 HC blocks, and raw Q4_K GGUF MoE weights.
    const StackShape shape{
        {4, 2048, 256},
        {2048, 16, 32, 128, 128, 4},
        {2048, 16, 2, 256, 4, 128, 64, 4, 2048, 1024},
        {2048, 512, 256, 8},
        {4, 2048, 2048, 4, 3},
        64,
        1
    };
    const StackPolicy policy{
        {0.08838835f, 1e-6f, L2Mode::add_squared_epsilon, 1e-6f},
        {QueryPacking::head_query_gate, RotaryPairs::split_half, 1e-6f},
        RouterMode::softmax,
        true,
        {HashOrder::newest_first, NgramBoundary(0), true}
    };
    const NgramSpec spec{3, 2, 512, 64, 52, 56, {3, 5, 7}, {0, 7, 18, 31}, {7, 11, 13, 17}};

    const auto make_q8_bytes = [](uint32_t c, uint32_t r, uint32_t seed) {
        std::vector<std::byte> data(uint64_t(c / 32u) * r * 34ull);
        constexpr uint64_t period_blocks = 257ull;
        std::vector<std::byte> tile(period_blocks * 34ull);
        for (uint64_t b = 0; b < period_blocks; ++b) {
            const uint16_t d = 0x1400;
            std::memcpy(tile.data() + b * 34ull, &d, 2);
            for (uint32_t j = 0; j < 32u; ++j) {
                const int8_t q = int8_t(int(((b + seed) * 17ull + j * 11ull) % 15ull) - 7);
                std::memcpy(tile.data() + b * 34ull + 2ull + j, &q, 1);
            }
        }
        for (size_t off = 0; off < data.size(); off += tile.size()) {
            const size_t n = std::min(tile.size(), data.size() - off);
            std::memcpy(data.data() + off, tile.data(), n);
        }
        return data;
    };
    const auto make_bf16_bytes = [](uint32_t c, uint32_t r, uint32_t seed) {
        std::vector<uint16_t> values(uint64_t(c) * r);
        uint32_t rng = 0x9e3779b9u + seed * 1013u;
        for (auto& v : values) {
            rng = rng * 1664525u + 1013904223u;
            const float x = float(int(rng % 2001u) - 1000) / 50000.0f;
            v = finite_bf16(x);
        }
        const auto bytes = std::as_bytes(std::span(values));
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    };
    const auto make_f32_vec = [](size_t count, float bias, uint32_t seed) {
        std::vector<float> out(count);
        uint32_t rng = 0x73746131u + seed * 997u;
        for (auto& x : out) {
            rng = rng * 1664525u + 1013904223u;
            x = float(int(rng % 2001u) - 1000) / 50000.0f + bias;
        }
        return out;
    };
    const auto make_q4k_bytes = [](uint32_t c, uint32_t r, uint32_t experts, uint32_t seed) {
        namespace raw = tokspur::raw_decode;
        constexpr auto format = raw::Format::q4_k;
        const uint64_t total_blocks = uint64_t(c / 256u) * r * experts;
        constexpr uint64_t period_blocks = 257ull;
        std::vector<uint8_t> tile(period_blocks * 144ull);
        for (uint64_t b = 0; b < period_blocks; ++b) {
            uint8_t* dst = tile.data() + b * 144ull;
            raw::write16(dst, 0x0400);
            raw::write16(dst + 2, 0x0400);
            for (unsigned group = 0; group < 8u; ++group)
                raw::set_q4_group(dst, group, 1u + (group + seed) % 4u, 1u + (group + b) % 3u);
            for (unsigned col = 0; col < 256u; ++col)
                raw::set_quant(format, dst, col, unsigned(((b + seed) * 17ull + col * 11ull) % 16ull));
        }
        std::vector<std::byte> out(total_blocks * 144ull);
        for (size_t off = 0; off < out.size(); off += tile.size()) {
            const size_t n = std::min(tile.size(), out.size() - off);
            std::memcpy(out.data() + off, tile.data(), n);
        }
        return out;
    };

    // Deterministic host weight payloads shared identically across the 8-row and 512-row arms.
    const uint32_t c = shape.residual.channels, b = shape.residual.branches, rk = shape.residual.rank, width = b * c;
    const uint32_t gdn_raw = uint32_t(gdn_qkv_count(shape.recurrent));
    const uint32_t gdn_val = shape.recurrent.value_heads * shape.recurrent.value_width;
    const uint32_t qsa_q = shape.attention.query_heads * shape.attention.head_width;
    const uint32_t qsa_kv = shape.attention.kv_heads * shape.attention.head_width;
    const uint32_t qsa_iq = shape.attention.index_heads * shape.attention.index_width;

    const auto l0_ar_gains = make_f32_vec(width, 1.0f, 1), l0_fr_gains = make_f32_vec(width, 1.0f, 2);
    const auto l0_ar_down = make_bf16_bytes(width, rk, 3), l0_ar_up = make_bf16_bytes(rk, width, 4), l0_ar_inj = make_bf16_bytes(width, b, 5);
    const auto l0_fr_down = make_q8_bytes(width, rk, 6), l0_fr_up = make_q8_bytes(rk, width, 7), l0_fr_inj = make_q8_bytes(width, b, 8);
    const auto l0_qkv = make_q8_bytes(c, gdn_raw, 9), l0_gate = make_q8_bytes(c, gdn_val, 10), l0_out = make_q8_bytes(gdn_val, c, 11);
    const auto l0_alpha = make_bf16_bytes(c, shape.recurrent.value_heads, 12), l0_beta = make_bf16_bytes(c, shape.recurrent.value_heads, 13);
    const auto l0_conv = make_f32_vec(uint64_t(gdn_raw) * shape.recurrent.kernel, 0.0f, 14);
    const auto l0_rates = make_f32_vec(shape.recurrent.value_heads, -1.0f, 15), l0_dt = make_f32_vec(shape.recurrent.value_heads, 0.0f, 16);
    const auto l0_gains = make_f32_vec(shape.recurrent.value_width, 1.0f, 17);

    const auto l1_ar_gains = make_f32_vec(width, 1.0f, 18), l1_fr_gains = make_f32_vec(width, 1.0f, 19);
    const auto l1_ar_down = make_q8_bytes(width, rk, 20), l1_ar_up = make_q8_bytes(rk, width, 21), l1_ar_inj = make_q8_bytes(width, b, 22);
    const auto l1_fr_down = make_bf16_bytes(width, rk, 23), l1_fr_up = make_bf16_bytes(rk, width, 24), l1_fr_inj = make_bf16_bytes(width, b, 25);
    const auto l1_qg = make_q8_bytes(c, qsa_q * 2u, 26), l1_k = make_q8_bytes(c, qsa_kv, 27), l1_v = make_q8_bytes(c, qsa_kv, 28), l1_o = make_q8_bytes(qsa_q, c, 29);
    const auto l1_iq = make_bf16_bytes(c, qsa_iq, 30), l1_ik = make_bf16_bytes(c, shape.attention.index_width, 31);
    const auto l1_qn = make_f32_vec(shape.attention.head_width, 1.0f, 32), l1_kn = make_f32_vec(shape.attention.head_width, 1.0f, 33);
    const auto l1_iqn = make_f32_vec(shape.attention.index_width, 1.0f, 34), l1_ikn = make_f32_vec(shape.attention.index_width, 1.0f, 35);
    const auto l1_freq = rotary_frequencies(shape.attention.rotary_width, 10000000.0f);

    const auto moe_router0 = make_f32_vec(uint64_t(c) * shape.experts.experts, 0.0f, 36);
    const auto moe_router1 = make_f32_vec(uint64_t(c) * shape.experts.experts, 0.0f, 37);
    const auto moe_srouter0 = make_f32_vec(c, 0.0f, 38), moe_srouter1 = make_f32_vec(c, 0.0f, 39);
    const auto moe_gate = make_q4k_bytes(c, shape.experts.hidden, shape.experts.experts, 40);
    const auto moe_up = make_q4k_bytes(c, shape.experts.hidden, shape.experts.experts, 41);
    const auto moe_down = make_q4k_bytes(shape.experts.hidden, c, shape.experts.experts, 42);
    const auto moe_sg = make_q8_bytes(c, shape.experts.hidden, 43), moe_su = make_q8_bytes(c, shape.experts.hidden, 44), moe_sd = make_q8_bytes(shape.experts.hidden, c, 45);

    const auto ple_k = make_q8_bytes(shape.memory.embedding, width, 46), ple_v = make_q8_bytes(shape.memory.embedding, c, 47);
    const auto ple_kn = make_f32_vec(width, 1.0f, 48), ple_qn = make_f32_vec(width, 1.0f, 49), ple_cn = make_f32_vec(width, 1.0f, 50);
    const auto ple_conv = make_f32_vec(uint64_t(width) * shape.memory.kernel, 0.0f, 51);
    const auto mix_gains = make_f32_vec(width, 1.0f, 52);
    const auto mix_down = make_bf16_bytes(width, rk, 53), mix_up = make_bf16_bytes(rk, width, 54);
    const auto head_q8 = make_q8_bytes(c, shape.vocabulary, 55);

    constexpr uint32_t total_tokens = 544u; // 512-row prefill chunk + 32-row tail (divisible by 8 for exact 8-row reference).
    std::vector<uint32_t> tokens(total_tokens);
    std::vector<float> rows(uint64_t(total_tokens) * c), memory(uint64_t(total_tokens) * shape.memory.embedding);
    auto history = empty_ngram_history(spec);
    for (uint32_t t = 0; t < total_tokens; ++t) {
        tokens[t] = (t * 7u + 3u) % shape.vocabulary;
        const auto ids = ngram_step(spec, policy.ngram, history, tokens[t]);
        history = ids.next;
        for (uint32_t j = 0; j < c; ++j)
            rows[uint64_t(t) * c + j] = float(int((t * 13u + j * 7u) % 131u) - 65) / 997.0f;
        for (uint32_t j = 0; j < shape.memory.embedding; ++j)
            memory[uint64_t(t) * shape.memory.embedding + j] = float(int((ids.rows[j % 4u] + j * 5u) % 17u) - 8) / 128.0f;
    }

    struct UploadedStack {
        std::vector<GpuView> views;
        StackWeights weights;
        GpuView mutable_trunk{}, mutable_head{};
        MetalGraph& g;
        ~UploadedStack() { for (auto v : views) g.release(v); }
        GpuView add_bytes(std::span<const std::byte> data, bool immutable = true) {
            const auto v = g.upload(data, "Qwen4 chunked stack fixture", immutable);
            views.push_back(v);
            return v;
        }
        GpuView add_f32(std::span<const float> data, bool immutable = true) {
            return add_bytes(std::as_bytes(data), immutable);
        }
    };
    const auto upload_weights = [&](UploadedStack& u) {
        const GpuMatrix shared_gate{u.add_bytes(moe_gate), 12}, shared_up{u.add_bytes(moe_up), 12}, shared_down{u.add_bytes(moe_down), 12};
        const GpuMatrix sg{u.add_bytes(moe_sg), 8}, su{u.add_bytes(moe_su), 8}, sd{u.add_bytes(moe_sd), 8};
        u.mutable_trunk = u.add_bytes(l0_qkv, false);
        u.mutable_head = u.add_bytes(head_q8, false);

        RecurrentWeights rw{
            {u.add_f32(l0_ar_gains), {u.add_bytes(l0_ar_down), 30}, {u.add_bytes(l0_ar_up), 30}, {u.add_bytes(l0_ar_inj), 30}},
            {u.add_f32(l0_fr_gains), {u.add_bytes(l0_fr_down), 8}, {u.add_bytes(l0_fr_up), 8}, {u.add_bytes(l0_fr_inj), 8}},
            {{u.mutable_trunk, 8}, {u.add_bytes(l0_gate), 8}, {u.add_bytes(l0_alpha), 30}, {u.add_bytes(l0_beta), 30},
             {u.add_bytes(l0_out), 8}, u.add_f32(l0_conv), u.add_f32(l0_rates), u.add_f32(l0_dt), u.add_f32(l0_gains)},
            {{u.add_f32(moe_router0), 0}, shared_gate, shared_up, shared_down, sg, su, sd, {u.add_f32(moe_srouter0), 0}}
        };
        AttentionLayerWeights aw{
            {u.add_f32(l1_ar_gains), {u.add_bytes(l1_ar_down), 8}, {u.add_bytes(l1_ar_up), 8}, {u.add_bytes(l1_ar_inj), 8}},
            {u.add_f32(l1_fr_gains), {u.add_bytes(l1_fr_down), 30}, {u.add_bytes(l1_fr_up), 30}, {u.add_bytes(l1_fr_inj), 30}},
            {{u.add_bytes(l1_qg), 8}, {u.add_bytes(l1_k), 8}, {u.add_bytes(l1_v), 8}, {u.add_bytes(l1_o), 8},
             {u.add_bytes(l1_iq), 30}, {u.add_bytes(l1_ik), 30},
             u.add_f32(l1_qn), u.add_f32(l1_kn), u.add_f32(l1_iqn), u.add_f32(l1_ikn), u.add_f32(l1_freq)},
            {{u.add_f32(moe_router1), 0}, shared_gate, shared_up, shared_down, sg, su, sd, {u.add_f32(moe_srouter1), 0}}
        };
        u.weights.layers.emplace_back(rw);
        u.weights.layers.emplace_back(aw);
        u.weights.memory = {{u.add_bytes(ple_k), 8}, {u.add_bytes(ple_v), 8},
            u.add_f32(ple_kn), u.add_f32(ple_qn), u.add_f32(ple_cn), u.add_f32(ple_conv)};
        u.weights.mixer = {u.add_f32(mix_gains), {u.add_bytes(mix_down), 30}, {u.add_bytes(mix_up), 30}};
        u.weights.output = {u.mutable_head, 8};
    };

    const auto compare_span = [&](std::span<const float> actual, std::span<const float> expected, double limit, const char* what) {
        require(actual.size() == expected.size() && !actual.empty(), what);
        double err = 0.0, sig = 0.0;
        for (size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(actual[i]) && std::isfinite(expected[i]), what);
            const double d = double(actual[i]) - double(expected[i]);
            err += d * d;
            sig += double(expected[i]) * double(expected[i]);
        }
        const double nmse = sig > 0.0 ? err / sig : err;
        require(nmse <= limit, what);
        worst = std::max(worst, nmse);
        return nmse;
    };
    const auto compare_state = [&](std::span<const std::byte> actual, std::span<const std::byte> expected, uint32_t prefix, double limit) {
        require(actual.size() == expected.size(), "Qwen4 accepted-state snapshot extent");
        size_t offset = sizeof(uint32_t) + sizeof(NgramHistory{}.previous);
        require(actual.size() >= offset && std::equal(actual.begin(), actual.begin() + offset, expected.begin()),
            "Qwen4 accepted-state prefix/history mismatch");
        const auto part = [&](uint64_t count, bool bf16) {
            const auto bytes = checked_mul(count, bf16 ? 2 : 4);
            require(bytes <= actual.size() - offset, "Qwen4 accepted-state section extent");
            double err = 0.0, sig = 0.0;
            for (uint64_t i = 0; i < count; ++i) {
                float x = 0.0f, y = 0.0f;
                if (bf16) {
                    uint16_t a_bits = 0, b_bits = 0;
                    std::memcpy(&a_bits, actual.data() + offset + i * 2, 2);
                    std::memcpy(&b_bits, expected.data() + offset + i * 2, 2);
                    x = read_bf16(a_bits);
                    y = read_bf16(b_bits);
                } else {
                    std::memcpy(&x, actual.data() + offset + i * 4, 4);
                    std::memcpy(&y, expected.data() + offset + i * 4, 4);
                }
                require(std::isfinite(x) && std::isfinite(y), "nonfinite Qwen4 accepted state");
                const double d = double(x) - double(y);
                err += d * d;
                sig += double(y) * double(y);
            }
            const double nmse = sig > 0.0 ? err / sig : err;
            require(nmse <= limit, "Qwen4 accepted-state NMSE exceeded limit");
            worst = std::max(worst, nmse);
            offset += bytes;
        };
        part(uint64_t(shape.memory.branches) * shape.memory.channels * (shape.memory.kernel - 1) * shape.memory.dilation, false);
        part(gdn_state_count(shape.recurrent), false);
        part(gdn_qkv_count(shape.recurrent) * (shape.recurrent.kernel - 1), false);
        part(shape.attention.index_width, false);
        part(uint64_t(prefix) * shape.attention.kv_heads * shape.attention.head_width, true);
        part(uint64_t(prefix) * shape.attention.kv_heads * shape.attention.head_width, true);
        part(uint64_t(prefix / shape.attention.compression) * shape.attention.index_width, true);
        require(offset == actual.size(), "Qwen4 accepted-state decoder omitted bytes");
    };

    // Reference arm: 8-row step_known using Qwen4 known-tile batching (verify_raw_q4_k_gate_up + verify_raw_q4_k_rows).
    std::vector<float> ref_logits_512, ref_hc_512, ref_logits_544, ref_hc_544;
    std::vector<std::byte> ref_state_512, ref_state_544;
    {
        MetalGraph g(library, 2ull << 30);
        g.configure_small_gemv(16);
        g.configure_block_gemv(3);
        g.configure_hc_exact(HcExactMode::combined);
        g.configure_qsa_stage_v8(true);
        g.configure_qsa_channel_chronological(true);
        if (g.supports_metal4()) {
            g.configure_verify_nax(true, true);
            g.configure_verify_nax_m8(true);
            g.configure_verify_hc_gdn_fused(true);
            const std::array<std::pair<uint32_t, PrefillWeightLayout>, 1> moe_layouts{{{12u, PrefillWeightLayout::gguf}}};
            g.prepare_verify_nax(moe_layouts);
            require(g.qwen4_known_batch_ready(), "Qwen4 8-row step_known reference did not activate qwen4_known_batch_ready");
        } else {
            g.configure_raw_decode(true);
        }
        g.prepare_q8_matvec_many_all();
        {
            UploadedStack u{{}, {}, {}, {}, g};
            upload_weights(u);
            TextStack ref8(g, u.weights, shape, policy, spec, StackExecution::direct, 8, true);
            ref8.prepare_known_qsa_rows(true);
            ref8.prepare_final_hc_tap(8ull << 20);
            ref_hc_512.reserve(512ull * width);
            for (uint32_t at = 0; at < 512u; at += 8u) {
                auto out = ref8.step_known(
                    std::span(tokens).subspan(at, 8u),
                    std::span(rows).subspan(uint64_t(at) * c, 8ull * c),
                    std::span(memory).subspan(uint64_t(at) * shape.memory.embedding, 8ull * shape.memory.embedding),
                    true);
                const auto hc = ref8.last_final_hc_rows();
                ref_hc_512.insert(ref_hc_512.end(), hc.begin(), hc.end());
                if (at + 8u == 512u) ref_logits_512 = std::move(out.logits);
            }
            ref_state_512 = ref8.accepted_snapshot();
            ref_hc_544.reserve(32ull * width);
            for (uint32_t at = 512u; at < total_tokens; at += 8u) {
                auto out = ref8.step_known(
                    std::span(tokens).subspan(at, 8u),
                    std::span(rows).subspan(uint64_t(at) * c, 8ull * c),
                    std::span(memory).subspan(uint64_t(at) * shape.memory.embedding, 8ull * shape.memory.embedding),
                    true);
                const auto hc = ref8.last_final_hc_rows();
                ref_hc_544.insert(ref_hc_544.end(), hc.begin(), hc.end());
                if (at + 8u == total_tokens) ref_logits_544 = std::move(out.logits);
            }
            ref_state_544 = ref8.accepted_snapshot();
        }
        require(g.q8_tile64_cache_stats().registered_candidates == 0u, "Qwen4 8-row reference leaked Q8_tile64 entries");
    }

    // Operator-level 0-ULP proof on the full 256-expert Qwen4 MoE block: 512-row encode_moe_mm_many vs 64 x 8-row encode_moe_mm_many.
    {
        MetalGraph g(library, 2ull << 30);
        g.configure_small_gemv(16);
        g.configure_block_gemv(3);
        g.configure_hc_exact(HcExactMode::combined);
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_grouped_f32(true);
        g.configure_prefill_dense_staged_f32(true);
        {
            UploadedStack u{{}, {}, {}, {}, g};
            upload_weights(u);
            const auto& moe_w = std::get<RecurrentWeights>(u.weights.layers[0]).ffn;
            const MoeMmLayouts layouts{PrefillWeightLayout::gguf, PrefillWeightLayout::gguf, PrefillWeightLayout::gguf,
                PrefillWeightLayout::gguf, PrefillWeightLayout::gguf, PrefillWeightLayout::gguf};
            prepare_moe_mm_many(g, moe_w, shape.experts, layouts);
            const auto base_bytes = g.memory().live_bytes;
            auto moe_scratch = allocate_moe_mm_many_scratch(g, shape.experts, 512u, false);
            const auto in_gpu = g.upload(std::as_bytes(std::span(rows).first(512ull * c)), "Qwen4 MoE 512 input", true);
            const auto out_512 = g.zeros(512ull * c * sizeof(float), "Qwen4 MoE 512 output");
            const auto out_by8 = g.zeros(512ull * c * sizeof(float), "Qwen4 MoE 64x8 output");

            const uint64_t expected_512 = moe_mm_many_dispatches(g, moe_w, shape.experts, 512u);
            g.begin();
            encode_moe_mm_many(g, moe_w, moe_scratch, {in_gpu, 512u, c, uint64_t(c) * 4ull},
                {out_512, 512u, c, uint64_t(c) * 4ull}, shape.experts, policy.router, policy.normalize_selected, layouts);
            const auto b512 = g.submit();
            require(b512.dispatches == expected_512, "Qwen4 512-row encode_moe_mm_many dispatch count mismatch");

            uint64_t expected_by8 = 0;
            g.begin();
            for (uint32_t at = 0; at < 512u; at += 8u) {
                expected_by8 += moe_mm_many_dispatches(g, moe_w, shape.experts, 8u);
                const auto in_s = g.slice(in_gpu, uint64_t(at) * c * 4ull, 8ull * c * 4ull);
                const auto out_s = g.slice(out_by8, uint64_t(at) * c * 4ull, 8ull * c * 4ull);
                encode_moe_mm_many(g, moe_w, moe_scratch, {in_s, 8u, c, uint64_t(c) * 4ull},
                    {out_s, 8u, c, uint64_t(c) * 4ull}, shape.experts, policy.router, policy.normalize_selected, layouts);
            }
            const auto b8 = g.submit();
            require(b8.dispatches == expected_by8, "Qwen4 64x8-row encode_moe_mm_many dispatch count mismatch");
            require(g.read(out_512) == g.read(out_by8),
                "Qwen4 256-expert 512-row encode_moe_mm_many differed from 64x8-row encode_moe_mm_many (expected 0-ULP parity)");
            g.release(out_by8);
            g.release(out_512);
            g.release(in_gpu);
            for (auto v : moe_scratch.views()) g.release(v);
            require(g.memory().live_bytes == base_bytes, "Qwen4 MoE 0-ULP check leaked GPU resources");
        }
    }

    // Full-stack 512-row chunked step_known arms:
    //   0) FP32 staged dense + FMA grouped Q4_K + HC rows + fused HC consumer
    //   1) NAX dense + FMA grouped Q4_K + HC rows + fused HC consumer (qsa_prefill_fused = false)
    //   2) NAX dense + FMA grouped Q4_K + HC rows + fused HC consumer (qsa_prefill_fused = true)
    for (const int arm : {0, 1, 2}) {
        const bool nax_dense = arm >= 1;
        const bool qsa_fused = arm == 2;
        const double tol = nax_dense ? 2e-4 : 1e-6;
        MetalGraph g(library, 2ull << 30);
        if (nax_dense && !g.supports_metal4()) continue;
        g.configure_small_gemv(16);
        g.configure_block_gemv(3);
        g.configure_hc_exact(HcExactMode::combined);
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_grouped_f32(true);
        if (nax_dense) g.configure_prefill_dense_nax(true);
        else g.configure_prefill_dense_staged_f32(true);
        g.configure_prefill_hc_rows(true);
        g.configure_hc_consumer_fused(true);
        g.configure_qsa_prefill_fused(qsa_fused);
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
        g.configure_concurrent_dispatch(true);
#endif
        UploadedStack u{{}, {}, {}, {}, g};
        upload_weights(u);
        const auto orig_head = g.read(u.mutable_head), orig_trunk = g.read(u.mutable_trunk);
        auto bad_head = orig_head, bad_trunk = orig_trunk;
        const uint16_t inf16 = 0x7c00;
        std::memcpy(bad_head.data(), &inf16, 2);
        std::memcpy(bad_trunk.data(), &inf16, 2);
        {
            TextStack candidate(g, u.weights, shape, policy, spec, StackExecution::direct, 512, true);
            candidate.prepare_chunked_prefill(GdnChunkMode::fused, nax_dense ? (1792ull << 20) : (512ull << 20));
            candidate.prepare_final_hc_tap(64ull << 20);
            require(candidate.chunked_prefill_enabled(), "Qwen4 chunked prefill did not enable");

            // Poisoned trunk rollback check before 512-row prefill.
            const auto state0 = candidate.accepted_snapshot(), phys0 = candidate.chunked_cache_snapshot();
            g.write(u.mutable_trunk, bad_trunk);
            reject([&] {
                static_cast<void>(candidate.step_known(
                    std::span(tokens).first(512u),
                    std::span(rows).first(512ull * c),
                    std::span(memory).first(512ull * shape.memory.embedding),
                    true));
            });
            g.write(u.mutable_trunk, orig_trunk);
            require(candidate.position() == 0u && candidate.accepted_snapshot() == state0 &&
                candidate.chunked_cache_snapshot() == phys0,
                "Qwen4 failed 512-row prefill corrupted accepted state or physical QSA cache");

            const auto alloc_before = g.memory().allocations;
            const uint64_t fused_before = g.hc_consumer_fused_calls();
            const auto out512 = candidate.step_known(
                std::span(tokens).first(512u),
                std::span(rows).first(512ull * c),
                std::span(memory).first(512ull * shape.memory.embedding),
                true);
            require(g.memory().allocations == alloc_before && candidate.position() == 512u && out512.logits_available,
                "Qwen4 512-row chunked step_known allocation or position invariant failed");
            require(g.hc_consumer_fused_calls() - fused_before == 2u,
                "Qwen4 2048-channel HC consumer fusion did not fire on both layers");

            const double nmse_l512 = compare_span(out512.logits, ref_logits_512, tol, "Qwen4 512-row logits parity failed");
            const double nmse_hc512 = compare_span(candidate.last_final_hc_rows(), ref_hc_512, tol, "Qwen4 512-row final HC rows parity failed");
            compare_state(candidate.accepted_snapshot(), ref_state_512, 512u, tol);

            // Poisoned head rollback check before 32-row continuation chunk.
            const auto state512 = candidate.accepted_snapshot(), phys512 = candidate.chunked_cache_snapshot();
            g.write(u.mutable_head, bad_head);
            reject([&] {
                static_cast<void>(candidate.step_known(
                    std::span(tokens).subspan(512u, 32u),
                    std::span(rows).subspan(512ull * c, 32ull * c),
                    std::span(memory).subspan(512ull * shape.memory.embedding, 32ull * shape.memory.embedding),
                    true));
            });
            g.write(u.mutable_head, orig_head);
            require(candidate.position() == 512u && candidate.accepted_snapshot() == state512 &&
                candidate.chunked_cache_snapshot() == phys512,
                "Qwen4 failed 32-row continuation corrupted accepted state or physical QSA cache");

            const auto out544 = candidate.step_known(
                std::span(tokens).subspan(512u, 32u),
                std::span(rows).subspan(512ull * c, 32ull * c),
                std::span(memory).subspan(512ull * shape.memory.embedding, 32ull * shape.memory.embedding),
                true);
            require(g.memory().allocations == alloc_before && candidate.position() == total_tokens && out544.logits_available,
                "Qwen4 32-row chunked continuation invariant failed");
            const double nmse_l544 = compare_span(out544.logits, ref_logits_544, tol, "Qwen4 544-row logits parity failed");
            compare_span(candidate.last_final_hc_rows(), ref_hc_544, tol, "Qwen4 544-row final HC rows parity failed");
            compare_state(candidate.accepted_snapshot(), ref_state_544, total_tokens, tol);

            std::cout << "PASS Qwen4 chunked prefill512 arm=" << (nax_dense ? (qsa_fused ? "nax+qsa_fused" : "nax") : "f32_staged")
                      << " dispatches_512=" << out512.batch.dispatches
                      << " dispatches_32=" << out544.batch.dispatches
                      << " nmse_logits_512=" << nmse_l512
                      << " nmse_hc_512=" << nmse_hc512
                      << " nmse_logits_544=" << nmse_l544 << '\n';
        }
    }
}
#endif
#endif
}
int main(int argc,char**argv){try{
#ifdef TOKSPUR_PRIVATE_HTTP_PREFILL512
    if (argc == 2 && std::string(argv[1]) == "live-page-layout") {
        live_page_layout_case();
        std::cout << "Live document page layout checks passed\n";
        return 0;
    }
    if (argc == 3 && std::string(argv[2]) == "prefill-point") {
        live_page_layout_case();
        MetalGraph g(argv[1], 512ull << 20);
        g.configure_small_gemv(16); g.configure_block_gemv(3);
        chunked_case(g, GdnChunkMode::fused, false, true);
        std::cout << "Generated prefill point checks passed, 16 cuts and continuations, four live lanes, 12 prompt children, 6 interrupted suffix cases, crossed document continuation\n";
        return 0;
    }
#endif
#if defined(TOKSPUR_PRIVATE_PREFILL_HC_DOWN_F32) && defined(TOKSPUR_PRIVATE_HTTP_PREFILL512)
#ifdef TOKSPUR_PRIVATE_OPERATOR_CHECKPOINTS
#ifdef TOKSPUR_PRIVATE_DENSE_Q8_STAGED
#ifdef TOKSPUR_PRIVATE_HC_ROWS
#ifdef TOKSPUR_PRIVATE_HC_DOWN_STAGED
#ifdef TOKSPUR_PRIVATE_ROUTE_ATTRIBUTION
#ifdef TOKSPUR_PRIVATE_ROUTE_LOCK
#ifdef TOKSPUR_PRIVATE_KERNEL_SEARCH_CAPTURE
    if(argc>=3&&std::string(argv[2])=="kernel-search-capture"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"kernel capture controls usage");kernel_capture_controls(argv[1],argc==4);return 0;}
#endif
#ifdef TOKSPUR_PRIVATE_KERNEL_QSA_F32
    if(argc>=3&&std::string(argv[2])=="kernel-qsa-step2"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"QSA step-2 controls usage");kernel_step2_controls(argv[1],argc==4,false);return 0;}
#ifdef TOKSPUR_PRIVATE_KERNEL_GROUPED_FP16
    if(argc>=3&&std::string(argv[2])=="kernel-grouped-step2"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"grouped step-2 controls usage");kernel_step2_controls(argv[1],argc==4,true);return 0;}
    if(argc>=3&&std::string(argv[2])=="kernel-grouped-route-lock"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"grouped route-lock controls usage");kernel_grouped_route_lock_controls(argv[1],argc==4);return 0;}
#endif
#endif
    if(argc>=3&&std::string(argv[2])=="route-lock"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"route-lock controls usage");route_lock_controls(argv[1],argc==4);return 0;}
#endif
    if(argc>=3&&std::string(argv[2])=="route-attribution"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"route controls usage");route_attribution_controls(argv[1],argc==4);return 0;}
#endif
    if(argc>=3&&std::string(argv[2])=="operator-hc-down-staged-state"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB operator-hc-down-staged-state [concurrent]");operator_hc_down_staged_state_pair(argv[1],argc==4);return 0;}
#endif
    if(argc>=3&&std::string(argv[2])=="operator-hc-rows-state"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB operator-hc-rows-state [concurrent]");operator_hc_rows_state_pair(argv[1],argc==4);return 0;}
#ifdef TOKSPUR_PRIVATE_MOE_ROUTER_WINDOW
    if(argc>=3&&std::string(argv[2])=="operator-router-window-state"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB operator-router-window-state [concurrent]");operator_router_window_state_pair(argv[1],argc==4);return 0;}
#ifdef TOKSPUR_PRIVATE_HC_DOWN_WINDOW
    if(argc>=3&&std::string(argv[2])=="operator-hc-down-window-state"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB operator-hc-down-window-state [concurrent]");operator_hc_down_window_state_pair(argv[1],argc==4);return 0;}
#ifdef TOKSPUR_PRIVATE_QSA_SPARSE
    if(argc>=3&&std::string(argv[2])=="qsa-sparse-step5"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB qsa-sparse-step5 [concurrent]");qsa_sparse_step5_controls(argv[1],argc==4);return 0;}
    if(argc>=3&&std::string(argv[2])=="qsa-route-attribution"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB qsa-route-attribution [concurrent]");qsa_route_attribution_controls(argv[1],argc==4);return 0;}
#endif
#ifdef TOKSPUR_PRIVATE_GDN_PORTED
    if(argc>=3&&std::string(argv[2])=="gdn-ported-step5"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB gdn-ported-step5 [concurrent]");gdn_ported_step5_controls(argv[1],argc==4);return 0;}
    if(argc>=3&&std::string(argv[2])=="gdn-route-attribution"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB gdn-route-attribution [concurrent]");gdn_route_attribution_controls(argv[1],argc==4);return 0;}
#endif
#endif
#endif
#endif
    if(argc>=3&&std::string(argv[2])=="operator-staged-dense-state"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB operator-staged-dense-state [concurrent]");operator_staged_dense_state_pair(argv[1],argc==4);return 0;}
#endif
    if(argc>=3&&std::string(argv[2])=="operator-checkpoints-state"){require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB operator-checkpoints-state [concurrent]");operator_checkpoint_state_pair(argv[1],argc==4);return 0;}
#endif
    if(argc>=3&&(std::string(argv[2])=="hc-down-f32-state-off"||std::string(argv[2])=="hc-down-f32-state-on")) {
        require(argc==3||(argc==4&&std::string(argv[3])=="concurrent"),"usage: test-chunked_stack OWNED_METALLIB hc-down-f32-state-off|hc-down-f32-state-on [concurrent]");
        hc_down_actual_state_case(argv[1],std::string(argv[2])=="hc-down-f32-state-on",argc==4); return 0;
    }
#if defined(TOKSPUR_PRIVATE_GROUPED_MM_F32) && defined(TOKSPUR_PRIVATE_DENSE_Q8_STAGED) && defined(TOKSPUR_PRIVATE_HC_ROWS) && defined(TOKSPUR_PRIVATE_RAW_DECODE)
    if (argc == 3 && std::string(argv[2]) == "qwen4-prefill512") {
        qwen4_chunked_prefill_case(argv[1]);
        return 0;
    }
#endif
#endif
if(argc<2||argc>6)throw std::runtime_error("usage: test-chunked_stack OWNED_METALLIB [f32|matmul-f32|old-order] [n3] [concurrent] [raw-decode]");MetalGraph g(argv[1],512ull<<20);bool legacy_order=false;
    for(int i=2;i<argc;++i){
#ifdef TOKSPUR_PRIVATE_RAW_DECODE
        if(std::string(argv[i])=="raw-decode"){g.configure_raw_decode(true);continue;}
#endif
#ifdef TOKSPUR_PRIVATE_Q8_THREE_ROWS
        if(std::string(argv[i])=="n3"){g.configure_q8_three_rows(true);continue;}
#endif
#ifdef TOKSPUR_PRIVATE_GDN_LEGACY_BATCH
        if(std::string(argv[i])=="old-order"){legacy_order=true;g.configure_prefill_dense_f32(true);g.configure_prefill_grouped_f32(true);continue;}
#endif
        if(std::string(argv[i])=="f32")g.configure_prefill_dense_f32(true);
#ifdef TOKSPUR_PRIVATE_GROUPED_MM_F32
        else if(std::string(argv[i])=="matmul-f32"){g.configure_prefill_dense_f32(true);g.configure_prefill_grouped_f32(true);}
#endif
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
        else if(std::string(argv[i])=="concurrent")g.configure_concurrent_dispatch(true);
#endif
        else throw FormatError("unsupported test mode");}g.configure_small_gemv(16);g.configure_block_gemv(3);
    chunked_case(g,GdnChunkMode::fused,legacy_order);if(!legacy_order)chunked_case(g,GdnChunkMode::cs64);std::cout<<"Generated chunked stack checks "<<checks<<", worst logit NMSE "<<worst<<" pass; full physical cache rollback, no model admission\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
