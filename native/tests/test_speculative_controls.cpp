#include "tokspur/speculative_controls.hpp"

#include <array>
#include <iostream>

namespace {
using namespace tokspur;
unsigned tap_checks = 0;
void check(bool result, const char* why) { ++tap_checks; if (!result) throw FormatError(why); }
template<class F> void refuse(F&& action) {
    bool rejected = false;
    try { action(); } catch (const FormatError&) { rejected = true; }
    check(rejected, "invalid DFlash tap plan admitted");
}

void tap_budgets() {
    struct Case { uint32_t capacity; uint64_t known_bytes, budget; };
    // Five target layers of width 2560, plus the separately resident eight-row verification bank.
    const std::array cases{
        Case{0, 409600, 8ull << 20}, Case{8, 409600, 8ull << 20},
        Case{512, 26214400, 48ull << 20}, Case{1024, 52428800, 64ull << 20},
        Case{2048, 104857600, 160ull << 20}};
    for (const auto& test : cases) {
        const auto budget = dflash2_tap_budget(test.capacity);
        const auto plan = dflash2_tap_plan(test.capacity, 5, 2560, budget);
        check(budget == test.budget, "DFlash tap startup budget changed");
        check(plan.known_capacity == (test.capacity ? test.capacity : 8), "DFlash tap ordinary capacity differs");
        check(plan.known_bytes == test.known_bytes && plan.verify_bytes == 409600, "DFlash tap bank extents differ from target geometry");
        const auto exact = test.known_bytes + 409600;
        check(dflash2_tap_plan(test.capacity, 5, 2560, exact).known_bytes == test.known_bytes, "exact tap bank budget refused");
        refuse([&] { static_cast<void>(dflash2_tap_plan(test.capacity, 5, 2560, exact - 1)); });

        const auto bf16_plan8 = dflash2_tap_plan(test.capacity, 5, 2560, budget, 8, DFlash2TapDtype::bf16);
        check(bf16_plan8.known_bytes == test.known_bytes / 2 && bf16_plan8.verify_bytes == 204800,
              "BF16 DFlash tap bank 8-row extents differ from exact half-size target geometry");
        const auto bf16_exact8 = bf16_plan8.known_bytes + bf16_plan8.verify_bytes;
        check(dflash2_tap_plan(test.capacity, 5, 2560, bf16_exact8, 8, DFlash2TapDtype::bf16).known_bytes == test.known_bytes / 2,
              "exact BF16 8-row tap bank budget refused");
        refuse([&] { static_cast<void>(dflash2_tap_plan(test.capacity, 5, 2560, bf16_exact8 - 1, 8, DFlash2TapDtype::bf16)); });

        const auto budget16 = dflash2_tap_budget(test.capacity, 16);
        const auto bf16_plan16 = dflash2_tap_plan(test.capacity, 5, 2560, budget16, 16, DFlash2TapDtype::bf16);
        check(bf16_plan16.known_bytes == test.known_bytes / 2 && bf16_plan16.verify_bytes == 409600,
              "BF16 DFlash tap bank 16-row extents differ from exact half-size target geometry");
        const auto bf16_exact16 = bf16_plan16.known_bytes + bf16_plan16.verify_bytes;
        check(dflash2_tap_plan(test.capacity, 5, 2560, bf16_exact16, 16, DFlash2TapDtype::bf16).verify_bytes == 409600,
              "exact BF16 16-row tap bank budget refused");
        refuse([&] { static_cast<void>(dflash2_tap_plan(test.capacity, 5, 2560, bf16_exact16 - 1, 16, DFlash2TapDtype::bf16)); });
    }
    check(dflash2_tap_plan(2048, 5, 2560, 160ull << 20, 16, DFlash2TapDtype::fp32).known_bytes == (100ull << 20) &&
          dflash2_tap_plan(2048, 5, 2560, 160ull << 20, 16, DFlash2TapDtype::bf16).known_bytes == (50ull << 20),
          "2048-row known tap bank must drop from 100 MiB (FP32) to 50 MiB (BF16)");
    refuse([] { static_cast<void>(dflash2_tap_plan(8, 5, 2560, 8ull << 20, 8, static_cast<DFlash2TapDtype>(2))); });
    // This was the capacity-1024 startup budget before the repair. It cannot hold both banks.
    refuse([] { static_cast<void>(dflash2_tap_plan(1024, 5, 2560, 48ull << 20)); });
    for (const uint32_t capacity : {1u, 7u, 9u, 513u, 1023u, 1025u, 2049u, UINT32_MAX})
        refuse([&] { static_cast<void>(dflash2_tap_plan(capacity, 5, 2560, 160ull << 20)); });
    for (const uint32_t slots : {0u, 17u, UINT32_MAX})
        refuse([&] { static_cast<void>(dflash2_tap_plan(8, slots, 2560, 8ull << 20)); });
    for (const uint32_t width : {0u, 3u, UINT32_MAX - 3})
        refuse([&] { static_cast<void>(dflash2_tap_plan(2048, 16, width, maximum_dflash2_tap_budget_bytes)); });
    for (const uint64_t budget : {uint64_t(0), maximum_dflash2_tap_budget_bytes + 1, UINT64_MAX})
        refuse([&] { static_cast<void>(dflash2_tap_plan(8, 5, 2560, budget)); });
    const auto small = dflash2_tap_plan(8, 16, 32, 32768);
    check(small.known_bytes == 16384 && small.verify_bytes == 16384, "generated small tap geometry differs");
}
}

int main() {
    using namespace tokspur;
    try {
        if (parse_dflash2_precision("q8_0") != DFlash2Precision::q8_0 || parse_dflash2_precision("bf16") != DFlash2Precision::bf16 ||
            parse_dflash2_tap_dtype("fp32") != DFlash2TapDtype::fp32 || parse_dflash2_tap_dtype("bf16") != DFlash2TapDtype::bf16 ||
            parse_dflash2_proposal_schedule("stock") != DFlash2ProposalSchedule::stock || parse_dflash2_proposal_schedule("horizon") != DFlash2ProposalSchedule::horizon ||
            parse_dflash2_ane_mode("off") != DFlash2AneMode::off || parse_dflash2_ane_mode("prime-only") != DFlash2AneMode::prime_only ||
            parse_dflash2_ane_mode("full") != DFlash2AneMode::full ||
            dflash2_ane_mode_name(DFlash2AneMode::off) != "off" ||
            dflash2_ane_mode_name(DFlash2AneMode::prime_only) != "prime-only" ||
            dflash2_ane_mode_name(DFlash2AneMode::full) != "full" ||
            parse_native_speculative_depth("1") != 1 || parse_native_speculative_depth("2") != 2 || parse_native_speculative_depth("3") != 3 || parse_native_speculative_depth("7") != 7) throw FormatError("supported speculative control changed");
        if (dflash2_default_max_drafts != 7 || dflash2_width4_max_drafts != 3 || dflash2_default_vocab_slice != 32768) throw FormatError("DFlash2 speculative constants changed");
        for (uint32_t k = 1; k <= 15; ++k) {
            const std::string s = std::to_string(k);
            if (parse_dflash2_max_drafts(s) != k) throw FormatError("parse_dflash2_max_drafts mismatch");
        }
        if (parse_dflash2_vocab_slice("0") != 0 || parse_dflash2_vocab_slice("full") != 0 || parse_dflash2_vocab_slice("256") != 256 || parse_dflash2_vocab_slice("32768") != 32768 || parse_dflash2_vocab_slice("65536") != 65536) throw FormatError("parse_dflash2_vocab_slice mismatch");
        unsigned refused = 0;
        for (const auto value : {"fp16", "", "Q8_0", "BF16"}) {
            try { static_cast<void>(parse_dflash2_precision(value)); } catch (const FormatError&) { ++refused; }
        }
        for (const auto value : {"fp16", "", "FP32", "BF16"}) {
            try { static_cast<void>(parse_dflash2_tap_dtype(value)); } catch (const FormatError&) { ++refused; }
        }
        for (const auto value : {"conf_only", "", "STOCK", "HORIZON"}) {
            try { static_cast<void>(parse_dflash2_proposal_schedule(value)); } catch (const FormatError&) { ++refused; }
        }
        for (const auto value : {"0", "4", "8", "", "02", "03"}) {
            try { static_cast<void>(parse_native_speculative_depth(value)); } catch (const FormatError&) { ++refused; }
        }
        for (const auto value : {"0", "16", "", "03", "-1"}) {
            try { static_cast<void>(parse_dflash2_max_drafts(value)); } catch (const FormatError&) { ++refused; }
        }
        for (const auto value : {"", "00", "32", "224", "32769", "032768", "2097152"}) {
            try { static_cast<void>(parse_dflash2_vocab_slice(value)); } catch (const FormatError&) { ++refused; }
        }
        for (const auto value : {"", "prime_only", "OFF", "FULL", "auto", "1"}) {
            try { static_cast<void>(parse_dflash2_ane_mode(value)); } catch (const FormatError&) { ++refused; }
        }
        if (refused != 36) throw FormatError("unsupported speculative control admitted");
        // Gathered draft vocabulary: ascending IDs and inclusive ranges give one token ID per draft row.
        const auto gathered = parse_dflash2_vocab_gather("0-222,300,400-431", 1000);
        if (gathered.size() != 256 || gathered.front() != 0 || gathered[222] != 222 || gathered[223] != 300 || gathered[224] != 400 || gathered.back() != 431) throw FormatError("parse_dflash2_vocab_gather mismatch");
        if (parse_dflash2_vocab_gather("0-255", 257).size() != 256 || parse_dflash2_vocab_gather("0-123,126-176,197-201,213-32767,248044-248076", 248320).size() != 32768) throw FormatError("parse_dflash2_vocab_gather count mismatch");
        unsigned gather_refused = 0;
        for (const auto value : {"", "0-254", "0-256", "0-255,", ",0-255", "0-255,255", "0-100,50-204", "300-45", "0-222,300,400-431,1000", "0-222,300,400-431,x", "0-0255", "00-255", "0-255 ", "0--255", "-255", "0-222,300,400-430"}) {
            try { static_cast<void>(parse_dflash2_vocab_gather(value, 1000)); } catch (const FormatError&) { ++gather_refused; }
        }
        try { static_cast<void>(parse_dflash2_vocab_gather("0-255", 256)); } catch (const FormatError&) { ++gather_refused; }
        try { static_cast<void>(parse_dflash2_vocab_gather("0-255", 0)); } catch (const FormatError&) { ++gather_refused; }
        if (gather_refused != 18) throw FormatError("unsupported gathered draft vocabulary admitted");
        const auto frequency = resolve_dflash2_vocab_gather("fr48k", 248320);
        if (frequency.size() != 49152 || frequency.back() != 248076 ||
            frequency != resolve_dflash2_vocab_gather("fr48k-prompt", 248320))
            throw FormatError("frequency preset rows differ");
        const auto ctrl32k = resolve_dflash2_vocab_gather("control32k", 248320);
        if (ctrl32k.size() != 32768 || ctrl32k[32734] != 32734 || ctrl32k[32735] != 248044 || ctrl32k.back() != 248076) {
            throw FormatError("control32k preset mismatch");
        }
        const auto qwen98k = resolve_dflash2_vocab_gather("qwen4-98k", 248320);
        if (qwen98k.size() != 98304 || qwen98k[98270] != 98270 || qwen98k[98271] != 248044 || qwen98k.back() != 248076) {
            throw FormatError("qwen4-98k preset mismatch");
        }
        std::vector<std::string> synthetic_tokens(248320, "a");
        // Encode Hiragana 'あ' (\xe3\x81\x82 -> U+00E3, U+0123, U+0124 -> \xc3\xa3\xc4\xa3\xc4\xa4) and Kanji '契' (\xe5\xa5\x91 -> U+00E5, U+00A5, U+0133 -> \xc3\xa5\xc2\xa5\xc4\xb3).
        synthetic_tokens[40000] = "\xc3\xa3\xc4\xa3\xc4\xa4";
        synthetic_tokens[150000] = "\xc3\xa5\xc2\xa5\xc4\xb3\xc3\xa5\xc2\xa5\xc4\xb3";
        synthetic_tokens[46701] = "\xc3\xa2\xc4\xb3"; // Partial UTF-8 \xe2\x91
        const auto cjk48k = resolve_dflash2_vocab_gather("cjk48k", 248320, synthetic_tokens);
        const auto cjk64k = resolve_dflash2_vocab_gather("cjk64k", 248320, synthetic_tokens);
        const auto cjk80k = resolve_dflash2_vocab_gather("cjk80k", 248320, synthetic_tokens);
        if (cjk48k.size() != 49152 || cjk64k.size() != 65536 || cjk80k.size() != 81920) {
            throw FormatError("CJK preset row counts mismatch");
        }
        const auto has_id = [](const std::vector<uint32_t>& vec, uint32_t id) {
            for (uint32_t x : vec) if (x == id) return true;
            return false;
        };
        if (!has_id(cjk48k, 40000) || !has_id(cjk48k, 150000) || !has_id(cjk48k, 46701) || !has_id(cjk48k, 248068) || !has_id(cjk48k, 248069)) {
            throw FormatError("cjk48k missed Japanese, partial UTF-8 or <think> control tokens");
        }
        // Test qwen4-32k preset: prefix 0..16383, controls 248044..248076, printable ASCII + \t\n\r scan in 16384..98304, sequential fill fallback.
        std::vector<std::string> qwen4_tokens(248320, "\xc3\xa3\xc4\xa3\xc4\xa4"); // default non-ASCII Hiragana 'あ'
        qwen4_tokens[20000] = "hello";
        qwen4_tokens[25000] = "\xc4\xa0world\xc4\x8a"; // GPT-2 byte spelling for " world\n" (0x20 -> U+0120 -> \xc4\xa0, 0x0a -> U+010A -> \xc4\x8a)
        qwen4_tokens[30000] = "\xc4\x89\xc4\x8d~"; // GPT-2 byte spelling for "\t\r~" (0x09 -> U+0109, 0x0d -> U+010D)
        qwen4_tokens[35000] = "\xc4\x80"; // NUL byte 0x00 -> U+0100 (non-printable, must not be selected by ASCII scan)
        qwen4_tokens[99000] = "outside_scan_window";
        const auto qwen32k_fallback = resolve_dflash2_vocab_gather("qwen4-32k", 248320, qwen4_tokens);
        if (qwen32k_fallback.size() != 32768 || qwen32k_fallback.front() != 0 || qwen32k_fallback[16383] != 16383 || qwen32k_fallback.back() != 248076) {
            throw FormatError("qwen4-32k fallback shape mismatch");
        }
        for (size_t i = 1; i < qwen32k_fallback.size(); ++i) {
            if (qwen32k_fallback[i] <= qwen32k_fallback[i - 1]) {
                throw FormatError("qwen4-32k fallback IDs not strictly ascending");
            }
        }
        // Fallback filled 16384..32731 plus the three ASCII tokens > 32731? Wait: 20000, 25000, 30000 are all < 32735; let's also place an ASCII token at 70000!
        qwen4_tokens[70000] = "identifier_70k";
        qwen4_tokens[70001] = "\xc4\x9f"; // 0x1f control byte (rejected by ASCII scan)
        const auto qwen32k = resolve_dflash2_vocab_gather("qwen4-32k", 248320, qwen4_tokens);
        if (qwen32k.size() != 32768 || !has_id(qwen32k, 70000) || has_id(qwen32k, 70001) || has_id(qwen32k, 35000) || has_id(qwen32k, 99000) || !has_id(qwen32k, 248044) || !has_id(qwen32k, 248068) || !has_id(qwen32k, 248076)) {
            throw FormatError("qwen4-32k ASCII scan or control coverage mismatch");
        }
        // Also test when > 16351 printable ASCII tokens exist in 16384..98304 (e.g. synthetic_tokens where almost all are "a" except 40000 and 46701).
        const auto qwen32k_dense = resolve_dflash2_vocab_gather("qwen4-32k", 248320, synthetic_tokens);
        if (qwen32k_dense.size() != 32768 || has_id(qwen32k_dense, 40000) || has_id(qwen32k_dense, 46701)) {
            throw FormatError("qwen4-32k dense ASCII scan overflowed past 32768");
        }
        unsigned preset_refused = 0;
        try { admit_dflash2_vocab_gather("control32k", 65536); } catch (const FormatError&) { ++preset_refused; }
        try { admit_dflash2_vocab_gather("qwen4-98k", 98304); } catch (const FormatError&) { ++preset_refused; }
        try { admit_dflash2_vocab_gather("qwen4-32k", 65536); } catch (const FormatError&) { ++preset_refused; }
        try { static_cast<void>(resolve_dflash2_vocab_gather("cjk48k", 248320, {})); } catch (const FormatError&) { ++preset_refused; }
        try { static_cast<void>(resolve_dflash2_vocab_gather("qwen4-32k", 248320, {})); } catch (const FormatError&) { ++preset_refused; }
        if (preset_refused != 5) throw FormatError("invalid named preset admitted");
        tap_budgets();
        std::cout << "speculative controls: supported modes and 36 unsupported-mode refusals passed; " << tap_checks << " DFlash tap planning checks, no GPU execution\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
