#include "tokspur/attention_math.hpp"
#include "tokspur/flash_reference.hpp"
#include "tokspur/gguf.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>

namespace {
size_t checks = 0;
void require(bool b, const char* s) { ++checks; if (!b) throw std::runtime_error(s); }
void reject(const std::function<void()>& f) {
    ++checks; try { f(); } catch (const tokspur::FormatError&) { return; }
    throw std::runtime_error("invalid attention reference accepted");
}
}
int main() {
    try {
        using namespace tokspur;
        const QsaShape actual{2560, 24, 2, 256, 4, 128, 64, 4, 2048, 65536};
        // Independent boundary table: tokens2048 and2051 need no selection;
        // token2052 starts selection, then each merge depth changes separately.
        for (const auto [position, wanted] : std::array<std::pair<uint32_t, uint64_t>, 10>{{
            {0,18}, {3,21}, {2047,21}, {2050,18}, {2051,25}, {2052,22},
            {4095,25}, {4099,26}, {8195,27}, {65535,29}}})
            require(qsa_dispatches(actual, position) == wanted, "QSA context dispatch boundary");
        reject([&] { static_cast<void>(qsa_dispatches(actual, 65536)); });
        for (uint32_t bits = 0; bits < 65536; ++bits) {
            const auto value = read_bf16(uint16_t(bits));
            if (std::isfinite(value)) require(finite_bf16(value) == bits, "exact BF16 value changed");
        }
        for (uint32_t top = 0x3f00; top < 0x4000; ++top) {
            const auto tie = std::bit_cast<float>((top << 16) | 0x8000u);
            require(finite_bf16(tie) == top + (top & 1), "BF16 halfway tie not nearest even");
            require(finite_bf16(std::nextafter(tie, 0.0f)) == top, "BF16 lower midpoint neighbor");
            require(finite_bf16(std::nextafter(tie, 2.0f)) == top + 1, "BF16 upper midpoint neighbor");
        }
        reject([] { static_cast<void>(finite_bf16(std::numeric_limits<float>::infinity())); });
        reject([] { static_cast<void>(finite_bf16(std::numeric_limits<float>::max())); });
        const std::array<double, 8> packed{1, 2, 3, 4, 5, 6, 7, 8};
        const auto split = split_query_reference(packed, 2, 2, QueryPacking::head_query_gate);
        require(split.query == std::vector<double>({1, 2, 5, 6}) && split.gate == std::vector<double>({3, 4, 7, 8}), "head-local query/gate packing");
        const auto flat = split_query_reference(packed, 2, 2, QueryPacking::all_queries_then_gates);
        require(flat.query == std::vector<double>({1, 2, 3, 4}) && flat.gate == std::vector<double>({5, 6, 7, 8}), "global query/gate packing");
        {
            // Two distinct terms on separate lines corroborate a distant identifier.
            constexpr std::array<std::string_view, 16> vocab{
                ".", "Ġloading", "Ġpermit", "ĠA", "l", "p", "h", "a", "Ċ", "Ġthe",
                "Ġdock", "Ġzone", "Ġready", "9", "ĠB", ","};
            const FlashReference reference(vocab);
            std::vector<uint32_t> ids(500000, 0);
            const std::array<uint32_t, 5> word{3,4,5,6,7};
            const auto put = [&](size_t i, uint32_t term) {
                std::copy(word.begin(), word.end(), ids.begin()+i);
                ids[i+5] = term;
                ids[i+6] = 8;
            };
            put(100, 1); put(280000, 2);
            ids[499970] = 1; ids[499971] = 9; ids[499972] = 2; put(499973, 0);
            const auto fires = [&](size_t length) {
                return reference.rows(std::span(ids).first(length)).end != 0;
            };
            const auto marked = reference.rows(ids);
            require(marked.end == ids.size() &&
                    marked.bits == std::array<uint32_t, 4>{(1u << 22) - 1, 0, 0, 0}, "distinct distant reference");
            require(!FlashReference{}.rows(ids).end, "disabled distant reference");
            ids.resize(500100, 0);
            const auto extended = reference.rows(ids);
            require(extended.bits == std::array<uint32_t, 4>{0, 0, 0xfc000000u, 0x03ffffffu},
                    "32-token reference duration across mask words");
            ids.resize(500000);
            require(!fires(499978) && fires(499979), "word boundary before reference");
            ids.back() = 13;
            require(fires(ids.size()), "later tokens cannot cancel reference");
            ids[499978] = 13;
            require(!fires(ids.size()), "partial identifier in query");
            ids[499978] = 0;
            put(320000, 1);
            require(fires(ids.size()), "a repeated hint after a match is not a reversal");
            ids[320000] = 0;
            put(100, 13);
            require(!fires(ids.size()), "partial identifier in archive");
            put(100, 2);
            require(!fires(ids.size()), "one repeated hint");
            put(100, 1);
            std::swap(ids[499970], ids[499972]);
            require(!fires(ids.size()), "reversed evidence order");
            std::swap(ids[499970], ids[499972]);
            ids[499971] = 8;
            require(!fires(ids.size()), "hint from a previous line");
            ids[499971] = 9;
            put(499600, 2);
            require(!fires(ids.size()), "local repetition");
            ids[499600] = 14;
            put(10000, 1); put(20000, 1); put(30000, 1);
            require(!fires(ids.size()), "common word");
            require(!fires(flash_next_native_context), "within native context");

            // Vary only distances, holding the query and vocabulary fixed.
            constexpr auto reach = flash_next_native_context;
            constexpr auto margin = 3 * reach / 8;
            const auto chain = [&](uint32_t left, uint32_t right, uint32_t middle = 1) {
                ids.assign(maximum_qwen4_context, 0);
                put(0, 1);
                put(left, middle);
                put(left + right, 2);
                const auto query = ids.size() - 20;
                ids[query - 2] = 1;
                ids[query - 1] = 2;
                put(query, 0);
                return fires(ids.size());
            };
            require(chain(reach, reach), "two-window evidence boundary");
            require(!chain(reach, reach + 1), "slight overflow beyond two windows");
            require(!chain(reach + margin / 2, reach + margin / 2 - 1), "below combined gap margin");
            require(chain(reach + margin / 2, reach + margin / 2), "at combined gap margin");
            require(chain(reach, reach + 1, 2), "local corroboration with a later repetition");
            require(!chain(reach + 1, reach, 2), "corroboration outside native reach");
            require(chain(2 * reach, reach / 2), "longest supported link");
            require(!chain(2 * reach + 1, reach / 2), "isolated evidence");
            require(!chain(reach + margin, reach, 9), "unrelated mention cannot bridge a gap");
            require(chain(reach + margin, reach), "repeated hint can bridge a gap");
        }
        // At theta 1e7 the 32- and 1-rotation boundaries are 14.241 and
        // 21.122. The reference ramp therefore spans indices 14 through 22.
        const auto scaled = flash_yarn_frequencies();
        require(scaled.size() == 32, "YaRN frequency count");
        for (uint32_t i = 0; i < 32; ++i) {
            const double blend = i <= 14 ? 1.0 : i >= 22 ? 0.25 : 1.0 - (i-14)*0.75/8;
            const auto ref = std::pow(10., -7.*i/32) * blend;
            require(std::abs(scaled[i]-ref) < 2e-7*ref, "YaRN correction ramp");
        }
        for (uint32_t width : {128u, 256u}) {
            std::vector<float> gains(width, 1.0f);
            flash_yarn_scale_gains(gains);
            for (uint32_t i = 0; i < width; ++i)
                require(std::abs(gains[i] - (i < 64 ? 1.138629436 : 1.0)) < 1e-7, "partial YaRN magnitude");
            gains[17] = std::numeric_limits<float>::max();
            reject([&] {flash_yarn_scale_gains(gains);});
        }
        reject([] {flash_yarn_scale_gains({});});
        const auto freq = rotary_frequencies(4, 10000);
        require(freq == std::vector<float>({1, 0.01f}), "rotary frequency formula");
        require(rotary_reference(packed, 1, 8, 0, freq, RotaryPairs::split_half) == std::vector<double>(packed.begin(), packed.end()), "zero-position rotary changed data");
        for (const auto pairs : {RotaryPairs::split_half, RotaryPairs::adjacent}) {
            const auto rotated = rotary_reference(packed, 1, 8, 59000, freq, pairs);
            double before = 0, after = 0;
            for (size_t i = 0; i < 4; ++i) { before += packed[i] * packed[i]; after += rotated[i] * rotated[i]; }
            require(std::abs(before - after) < 1e-10, "rotary norm changed");
            for (size_t i = 4; i < 8; ++i) require(rotated[i] == packed[i], "partial rotary touched nonrotary channels");
        }
        std::array<double, 2> sum{0, 0};
        for (uint32_t n = 0; n < 8; ++n) {
            const auto step = index_accumulate_reference(sum, std::array<double, 2>{double(n), double(n * 2)}, n, 4);
            require(step.complete == (n % 4 == 3), "block completion boundary");
            if (step.complete) require(step.pooled == (n == 3 ? std::vector<double>({1.5, 3}) : std::vector<double>({5.5, 11})), "pooling must precede normalization/position");
            std::copy(step.next_sum.begin(), step.next_sum.end(), sum.begin());
        }
        for (const uint32_t count : {1, 511, 512, 513, 16384, 65536}) {
            std::vector<double> scores(count);
            for (uint32_t i = 0; i < count; ++i) scores[i] = i % 17;
            const auto ids = select_blocks_reference(scores, 512);
            require(ids.size() == std::min(count, 512u), "top-block count");
            for (size_t i = 1; i < ids.size(); ++i) require(ids[i] > ids[i - 1], "selected IDs not canonical/unique");
        }
        const QsaShape s{2, 2, 1, 2, 1, 2, 2, 2, 2, 8};
        std::vector<uint16_t> keys(16), values(16);
        for (uint32_t t = 0; t < 8; ++t) { values[2 * t] = finite_bf16(float(t)); values[2 * t + 1] = finite_bf16(float(2 * t)); }
        const std::array<double, 4> query{0, 0, 0, 0};
        const auto out = sparse_attention_reference(query, keys, values, std::array<uint32_t, 1>{1}, 5, s);
        // Selected block 1 is tokens 2,3; incomplete tail token 4 is always added.
        require(out == std::vector<double>({3, 6, 3, 6}), "uniform sparse attention/tail calculation");
        reject([&] { static_cast<void>(sparse_attention_reference(query, keys, values, std::array<uint32_t, 1>{2}, 5, s)); });
        reject([&] { auto shape = s; shape.token_budget = 3; validate_qsa_shape(shape); });
        std::cout << "Attention math checks passed: " << checks << '\n';
    } catch (const std::exception& e) { std::cerr << "Attention math check failed: " << e.what() << '\n'; return 1; }
}
