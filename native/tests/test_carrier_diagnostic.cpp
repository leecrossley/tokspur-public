// The model-free diagnostic suite also runs in the ordinary CPU build.
#ifndef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
#define TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC 1
#endif
#include "tokspur/carrier_cost_replay.hpp"
#include "tokspur/carrier_diagnostic.hpp"
#include "tokspur/json.hpp"
#include "tokspur/mtp_anchor_state.hpp"
#include <bit>
#include <charconv>
#include <iostream>
#include <stdexcept>

template<class F> void refuses(F action) {
    try { action(); } catch (const tokspur::FormatError&) { return; }
    throw std::runtime_error("diagnostic admitted an invalid transition");
}
int main() {
    using namespace tokspur;
    static_assert(dflash2_observation_ms(4.5, false) == 4.5);
    static_assert(dflash2_observation_ms(4.5, true) == 0.0);
    {
        CarrierCostReplay replay;
        if (replay.enabled() || !replay.complete() || replay.observation(3, 9, 4.5) != 4.5) return 1;
        replay.configure(parse_json(R"({"schema":1,"observations_ms":[1.25,2.5]})"));
        if (replay.complete() || replay.observation(0, 0, 8) != 1.25 || replay.observation(0, 0, 9) != 2.5 ||
            !replay.complete()) return 1;
        refuses([&] { replay.observation(0, 0, 4); });
        refuses([&] { replay.configure(parse_json(R"({"schema":1,"observations_ms":[3]})")); });
    }
    {
        CarrierCostReplay replay;
        replay.configure(parse_json(R"({"schema":2,"controller":"dflash2","requests":[
            {"id":41,"observations":[[200,4],[202,5],[204,6],[208,7],[213,8]]},
            {"id":42,"observations":[[200,1.25]]},{"id":43,"observations":[]}]})"));
        refuses([&] { replay.observation(41, 200, 9); });
        refuses([&] { replay.begin_packet(41, false, false); });
        refuses([&] { replay.begin_packet(41, true, true); });
        refuses([&] { replay.begin_packet(0, true, false); });
        refuses([&] { replay.begin_packet(44, true, false); });
        replay.begin_packet(41, true, false);
        refuses([&] { replay.begin_packet(42, true, false); });
        refuses([&] { replay.observation(42, 200, 9); });
        refuses([&] { replay.observation(41, 202, 9); });
        if (replay.observation(41, 200, 90) != 4) return 1;
        refuses([&] { replay.end_packet(41, true); });
        replay.end_packet(41, false);
        replay.begin_packet(42, true, false);
        if (replay.observation(42, 200, 90) != 1.25) return 1;
        refuses([&] { replay.observation(42, 202, 90); });
        refuses([&] { replay.end_packet(41, false); });
        replay.end_packet(42, true);
        refuses([&] { replay.begin_packet(42, false, false); });
        refuses([&] { replay.begin_packet(41, true, false); });
        replay.begin_packet(41, false, false);
        if (replay.observation(41, 202, 90) != 5 || replay.observation(41, 204, 90) != 6 ||
            replay.observation(41, 208, 90) != 7 || replay.observation(41, 213, 90) != 8) return 1;
        replay.end_packet(41, true);
        if (replay.complete()) return 1;
        // A generation containing only an ordinary tail updates no row costs.
        replay.begin_packet(43, true, false);
        replay.end_packet(43, true);
        if (!replay.complete()) return 1;
    }
    {
        CarrierCostReplay replay;
        replay.configure(parse_json(R"({"schema":2,"controller":"measured","requests":[{"id":9,"observations":[[1,0.125],[2,32]]}]})"));
        replay.begin_packet(9, true, true);
        if (replay.observation(9, 1, 90) != 0.125) return 1;
        replay.end_packet(9, false);
        replay.begin_packet(9, false, true);
        if (replay.observation(9, 2, 90) != 32 || replay.complete()) return 1;
        replay.end_packet(9, true);
        if (!replay.complete()) return 1;
    }
    for (auto bad : {
        R"({"schema":1,"observations_ms":[1,2,3,4,5]})",
        R"({"schema":2,"controller":"measured","requests":[]})",
        R"({"schema":2,"controller":"measured","requests":[{"id":4,"observations":[[1,2],[3,4]]}]})",
        R"({"schema":2,"controller":"dflash2","requests":[{"id":4,"observations":[[8,2],[8,3]]}]})",
        R"({"schema":2,"controller":"dflash2","requests":[{"id":4,"observations":[[8,0]]}]})",
        R"({"schema":2,"controller":"dflash2","requests":[{"id":4,"observations":[]},{"id":4,"observations":[]}]})",
    }) refuses([&] { CarrierCostReplay replay; replay.configure(parse_json(bad)); });
    for (uint32_t before = 0; before < 4; ++before) {
        if (carrier_single_action_yield(before, before) || !carrier_single_action_yield(before, before + 1)) return 1;
        refuses([&] { carrier_single_action_yield(before, before + 2); });
    }
    refuses([] { carrier_single_action_yield(2, 1); });
    {
        CarrierDiagnosticWindow totals;
        totals.prepare(CarrierDiagnosticMode::batch, 1, false);
        if (totals.records_dispatches()) return 1;
        totals.begin(true);
        for (uint32_t i = 0; i < 8; ++i) totals.batch(16384);
        totals.end();
        refuses([&] { totals.begin(true); });
        for (auto mode : {CarrierDiagnosticMode::dispatch, CarrierDiagnosticMode::replay}) {
            CarrierDiagnosticWindow invalid;
            refuses([&] { invalid.prepare(mode, 1, false); });
        }
        CarrierDiagnosticWindow invalid;
        invalid.prepare(CarrierDiagnosticMode::batch, 1, false); invalid.begin(true);
        refuses([&] { invalid.batch(16384, 1); });
    }
    {
        const std::array<uint32_t, 2> ids{8, 9}; const std::array<float, 2> scores{.2f, .3f};
        MtpGenerationCarry carry;
        carry.admit({.id=1, .remaining=16, .begin=true, .remaining_compute=16, .total_budget=16, .v2=true}, 8, 100, {});
        carry.commit_round(2, ids, scores, 100, 102, 2, false);
        refuses([&] { static_cast<void>(carry.finish(2, 102, false)); });
        refuses([&] { static_cast<void>(carry.finish_diagnostic_action(1, 102, false)); });
        refuses([&] { static_cast<void>(carry.finish_diagnostic_action(2, 103, false)); });
        if (carry.finish_diagnostic_action(2, 102, false) || !carry.active() || carry.remaining() != 14) return 1;
        refuses([&] { static_cast<void>(carry.finish_diagnostic_action(2, 102, false)); });
        static_cast<void>(carry.abort({.id=1, .abort=true}));
        MtpGenerationCarry old;
        old.admit({.id=1, .remaining=16, .begin=true}, 8, 100, {});
        old.commit_round(2, ids, scores, 100, 102, 2, false);
        refuses([&] { static_cast<void>(old.finish_diagnostic_action(2, 102, false)); });
        MtpGenerationCarry overflow;
        overflow.admit({.id=1, .remaining=16, .begin=true, .remaining_compute=16, .total_budget=16, .v2=true}, 8, 100, {});
        overflow.commit_round(2, ids, scores, 100, 102, 1, false);
        refuses([&] { static_cast<void>(overflow.finish_diagnostic_action(1, 102, false)); });
    }
    for (auto limit : {0u, 5u}) { CarrierDiagnosticWindow w; refuses([&] { w.prepare(CarrierDiagnosticMode::batch, limit); }); }
    for (auto bad : {0u, 8193u}) {
        CarrierDiagnosticWindow w; w.prepare(CarrierDiagnosticMode::batch, 4); w.begin(true);
        refuses([&] { w.batch(bad); }); if (w.valid()) return 1;
        refuses([&] { w.batch(1); }); refuses([&] { w.end(); });
    }
    { CarrierDiagnosticWindow w; w.prepare(CarrierDiagnosticMode::batch, 4); refuses([&] { w.begin(false); }); if (w.valid()) return 1; }
    CarrierDiagnosticWindow w; w.prepare(CarrierDiagnosticMode::batch, 4);
    for (unsigned a = 0; a < 4; ++a) {
        if (!w.begin(true)) return 1;
        for (unsigned b = 0; b < 8; ++b) w.batch(8192);
        w.end();
    }
    refuses([&] { w.begin(true); }); if (w.valid() || w.actions() != 4) return 1;
    { CarrierDiagnosticWindow exhausted; exhausted.prepare(CarrierDiagnosticMode::batch, 1); exhausted.begin(true);
      for (unsigned b = 0; b < 8; ++b) { exhausted.before_batch(); exhausted.batch(1); } refuses([&] { exhausted.before_batch(); }); }
    refuses([] { carrier_diagnostic_mode("enabled"); });
    for (uint32_t rows = 1; rows <= 7; ++rows) if (carrier_ordinary_history_steps(Json(true), rows) != rows) return 1;
    refuses([] { carrier_ordinary_history_steps(Json(true), 0); });
    refuses([] { carrier_ordinary_history_steps(Json(true), 8); });
    refuses([] { carrier_ordinary_history_steps(Json(false), 1); });
    for (uint32_t rows = 1; rows <= 8; ++rows) for (uint32_t accepted = 1; accepted <= rows; ++accepted)
        if (carrier_component_prefix(Json(Json::Object{{"accepted_prefix", Json::integer(accepted)}}), rows) != accepted) return 1;
    for (const auto input : {"{}", "{\"accepted_prefix\":0}", "{\"accepted_prefix\":3}", "{\"accepted_prefix\":1,\"force_decision\":true}"})
        refuses([&] { carrier_component_prefix(parse_json(input), 2); });
    // The native JSON encoder preserves the binary64 observations used by replay.
    for (const uint64_t bits : {0x3fd5555555555555ull, 0x40b123456789abcdull, 0x0010000000000000ull}) {
        const double value = std::bit_cast<double>(bits);
        const auto parsed = parse_json(Json::number(value).dump()); const auto lexeme = parsed.number_lexeme(); double decoded = 0;
        const auto result = std::from_chars(lexeme.data(), lexeme.data() + lexeme.size(), decoded);
        if (result.ec != std::errc{} || std::bit_cast<uint64_t>(decoded) != bits) return 1;
    }
    // Staircase mode, site parsing, 32-action window, monotonic spin, and knee slack estimator.
    if (carrier_diagnostic_mode("staircase") != CarrierDiagnosticMode::staircase) return 1;
    if (carrier_staircase_site("post-early-commit") != CarrierStaircaseSite::post_early_commit ||
        carrier_staircase_site("pre-wait") != CarrierStaircaseSite::pre_wait) return 1;
    if (carrier_staircase_site_name(CarrierStaircaseSite::post_early_commit) != "post-early-commit" ||
        carrier_staircase_site_name(CarrierStaircaseSite::pre_wait) != "pre-wait") return 1;
    refuses([] { carrier_staircase_site("post-wait"); });
    for (auto bad_limit : {0u, 33u}) {
        CarrierDiagnosticWindow sw;
        refuses([&] { sw.prepare(CarrierDiagnosticMode::staircase, bad_limit); });
    }
    {
        CarrierDiagnosticWindow sw;
        sw.prepare(CarrierDiagnosticMode::staircase, CarrierDiagnosticWindow::maximum_staircase_actions, false);
        if (sw.records_dispatches() || sw.mode() != CarrierDiagnosticMode::staircase) return 1;
        for (uint32_t rung = 0; rung < CarrierDiagnosticWindow::maximum_staircase_actions; ++rung) {
            if (!sw.begin(true)) return 1;
            sw.batch(512);
            sw.end();
        }
        if (sw.actions() != 32) return 1;
        refuses([&] { sw.begin(true); });
    }
    {
        if (carrier_spin_delay_us(0.0) != 0.0) return 1;
        const double spun = carrier_spin_delay_us(80.0);
        if (!(spun >= 79.0 && spun < 20000.0)) return 1;
        refuses([] { static_cast<void>(carrier_spin_delay_us(-1.0)); });
        refuses([] { static_cast<void>(carrier_spin_delay_us(200000.0)); });
    }
    {
        // Exact sub-step knee recovery: true baseline W0 = 2000 us, true slack S = 350 us.
        const std::array<StaircaseSample, 8> exact_rungs{{
            {0.0, 2000.0}, {100.0, 2000.0}, {200.0, 2000.0}, {300.0, 2000.0},
            {400.0, 2050.0}, {500.0, 2150.0}, {600.0, 2250.0}, {700.0, 2350.0},
        }};
        const auto knee = estimate_staircase_knee(exact_rungs);
        if (knee.saturated || std::abs(knee.estimated_slack_us - 350.0) > 1e-6 ||
            std::abs(knee.baseline_wall_us - 2000.0) > 1e-6 ||
            std::abs(estimated_slack_us(exact_rungs) - 350.0) > 1e-6) return 1;

        // Zero slack: W(d) = 1500 + d.
        const std::array<StaircaseSample, 5> zero_slack{{
            {0.0, 1500.0}, {100.0, 1600.0}, {200.0, 1700.0}, {300.0, 1800.0}, {400.0, 1900.0},
        }};
        if (std::abs(estimated_slack_us(zero_slack)) > 1e-6) return 1;

        // Saturated window (all rungs hidden inside GPU time): slack >= max_delay.
        const std::array<StaircaseSample, 5> flat_rungs{{
            {0.0, 2400.0}, {100.0, 2400.0}, {200.0, 2400.0}, {300.0, 2400.0}, {400.0, 2400.0},
        }};
        const auto sat = estimate_staircase_knee(flat_rungs);
        if (!sat.saturated || std::abs(sat.estimated_slack_us - 400.0) > 1e-6) return 1;

        const std::array<StaircaseSample, 1> single{{{0.0, 1000.0}}};
        refuses([&] { static_cast<void>(estimated_slack_us(single)); });
        const std::array<StaircaseSample, 2> duplicate_d{{{100.0, 1000.0}, {100.0, 1010.0}}};
        refuses([&] { static_cast<void>(estimated_slack_us(duplicate_d)); });
    }
    std::cout << "carrier diagnostic bounds, poisoning, v2, staircase and timing round-trip passed\n";
}
