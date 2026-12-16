#include "tokspur/sampling.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/prepared_sampling.hpp"
#include "tokspur/response.hpp"
#include "tokspur/tokenizer.hpp"
#include "tokspur/utf8_mask.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <utility>

namespace {
size_t checks = 0;
void require(bool value, const char* message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const char* message) {
    require(std::abs(actual - expected) <= 2e-14, message);
}
void rejected(const std::function<void()>& action) {
    ++checks;
    try { action(); } catch (const tokspur::FormatError&) { return; }
    throw std::runtime_error("invalid sampling input accepted");
}
void support(const tokspur::SamplingDistribution& actual, const std::vector<uint32_t>& expected) {
    require(std::vector<uint32_t>(actual.support().begin(), actual.support().end()) == expected,
            "sampling support/order differs");
    double sum = 0;
    for (size_t i = 0; i < actual.vocabulary(); ++i) {
        const auto p = actual.probability(uint32_t(i));
        require(std::isfinite(p) && p >= 0 && p <= 1, "invalid dense probability");
        const bool retained = std::find(expected.begin(), expected.end(), uint32_t(i)) != expected.end();
        require(retained ? p > 0 : p == 0, "dense/support disagreement");
        sum += p;
    }
    near(sum, 1, "probabilities not normalized");
}
} // namespace

int main() {
    try {
        using tokspur::sampling_distribution;
        using tokspur::SamplingPolicy;
        const auto inf = std::numeric_limits<double>::infinity();
        const auto nan = std::numeric_limits<double>::quiet_NaN();
        const auto largest = std::numeric_limits<double>::max();
        const auto tiny = std::numeric_limits<double>::denorm_min();
        const std::array<double, 5> ties{3, 3, 2, 1, 3};
        auto greedy = sampling_distribution(ties);
        support(greedy, {0});
        require(greedy.deterministic(), "greedy is not deterministic");
        auto tied = sampling_distribution(ties, {1, 2, 1, 0});
        support(tied, {0, 1});
        near(tied.probability(0), 0.5, "top-k tie mass");
        support(sampling_distribution(ties, {1, 0, 1, 1}), {0, 1, 4});
        support(sampling_distribution(ties, {0, 1, 0.25, 1}), {0});
        const std::array<float, 5> float_ties{3, 3, 2, 1, 3};
        require(sampling_distribution(float_ties, {1, 2, 1, 0}).probabilities()[0] == 0.5,
                "float sampling overload differs");

        // Ratios 8:4:2:1 permit an independently calculable normalization.
        const std::array<double, 4> powers{std::log(8.0), std::log(4.0), std::log(2.0), 0};
        const auto all = sampling_distribution(powers, {1, 0, 1, 0});
        support(all, {0, 1, 2, 3});
        for (size_t i = 0; i < 4; ++i) near(all.probability(uint32_t(i)), double(8U >> i) / 15,
                                           "softmax ratio golden");
        const auto top_two = sampling_distribution(powers, {1, 2, 1, 0});
        support(top_two, {0, 1});
        near(top_two.probability(0), 2.0 / 3, "top-k normalization golden");
        support(sampling_distribution(powers, {1, 99, 1, 0}), {0, 1, 2, 3});
        const auto minimum = sampling_distribution(powers, {1, 0, 1, 0.3});
        support(minimum, {0, 1});
        near(minimum.probability(1), 1.0 / 3, "min-p golden");
        const auto nucleus = sampling_distribution(powers, {1, 0, 0.7, 0});
        support(nucleus, {0, 1});
        near(nucleus.probability(0), 2.0 / 3, "top-p golden");
        // Top-p applies after top-k/min-p: after each first cut, max mass=2/3.
        support(sampling_distribution(powers, {1, 2, 0.6, 0}), {0});
        support(sampling_distribution(powers, {1, 0, 0.6, 0.3}), {0});
        const auto hot = sampling_distribution(powers, {0.5, 0, 1, 0});
        for (size_t i = 0; i < 4; ++i) near(hot.probability(uint32_t(i)), double(64U >> (2 * i)) / 85,
                                           "temperature ratio golden");

        // Exact binary probability boundaries, including both ends of [0,1).
        const std::array<double, 4> equal{0, 0, 0, 0};
        const auto uniform = sampling_distribution(equal, {1, 0, 1, 0});
        support(sampling_distribution(equal, {1, 0, 0.5, 0}), {0, 1});
        support(sampling_distribution(equal, {1, 0, std::nextafter(0.5, 1.0), 0}), {0, 1, 2});
        support(sampling_distribution(equal, {1, 0, tiny, 0}), {0});
        const std::array<double, 2> min_equal{0, -std::log(2.0)};
        support(sampling_distribution(min_equal, {1, 0, 1, 0.5}), {0, 1});
        support(sampling_distribution(min_equal, {1, 0, 1, std::nextafter(0.5, 1.0)}), {0});
        require(tokspur::sample_at(uniform, 0) == 0, "zero draw not first interval");
        require(tokspur::sample_at(uniform, std::nextafter(0.25, 0.0)) == 0, "lower boundary interval");
        require(tokspur::sample_at(uniform, 0.25) == 1, "CDF tie is not right interval");
        require(tokspur::sample_at(uniform, 0.5) == 2, "CDF half boundary");
        require(tokspur::sample_at(uniform, 0.75) == 3, "CDF final boundary");
        require(tokspur::sample_at(uniform, std::nextafter(1.0, 0.0)) == 3, "largest valid draw");
        for (size_t i = 0; i < 4096; ++i)
            require(tokspur::sample_at(uniform, double(i) / 4096) == i / 1024, "exact uniform CDF partition");

        // Huge/tiny finite logits and temperatures must not overflow softmax.
        const std::array<double, 2> opposite{largest, -largest};
        const auto broad = sampling_distribution(opposite, {largest, 0, 1, 0});
        support(broad, {0, 1});
        near(broad.probability(1), std::exp(-2.0) / (1 + std::exp(-2.0)), "cross-zero overflow guard");
        support(sampling_distribution(opposite, {1, 0, 1, 0}), {0});
        support(sampling_distribution(powers, {tiny, 0, 1, 0}), {0});
        const std::array<double, 3> huge_equal{largest, largest, largest};
        const auto huge_uniform = sampling_distribution(huge_equal, {tiny, 0, 1, 0});
        support(huge_uniform, {0, 1, 2});
        near(huge_uniform.probability(0), 1.0 / 3, "huge equal logits");
        const std::array<double, 3> negative{-largest, -largest, -largest};
        near(sampling_distribution(negative, {1, 0, 1, 0}).probability(0), 1.0 / 3, "negative huge offset");
        const std::array<double, 1> singleton{-largest};
        support(sampling_distribution(singleton, {tiny, 0, tiny, 1}), {0});
        const std::array<double, 3> normalized_underflow{0, 0, std::log(tiny)};
        support(sampling_distribution(normalized_underflow, {1, 0, 1, 0}), {0, 1});

        // Randomized independent direct-exp reference, deliberately moderate
        // values so it need not use the production max-shift calculation.
        std::mt19937 fixture(0x73616d70);
        for (size_t trial = 0; trial < 500; ++trial) {
            const size_t count = 1 + fixture() % 128;
            std::vector<double> logits(count), weights(count);
            const double temperature = 0.25 + double(fixture() % 8) / 4;
            const uint32_t k = fixture() % (count + 1);
            const double p = double(1 + fixture() % 16) / 16;
            const double m = double(fixture() % 9) / 8;
            std::vector<uint32_t> ids(count);
            std::iota(ids.begin(), ids.end(), 0);
            for (size_t i = 0; i < count; ++i) {
                logits[i] = double(int(fixture() % 33) - 16) / 8;
                weights[i] = std::exp(logits[i] / temperature);
            }
            std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return logits[a] > logits[b]; });
            if (k) ids.resize(std::min(size_t(k), ids.size()));
            // Avoid randomized cutpoints exactly on a transcendental equality:
            // precise equal-boundary behaviour is covered by the binary cases.
            std::erase_if(ids, [&](auto id) { return weights[id] / weights[ids[0]] < m - 1e-15; });
            double total = 0;
            for (const auto id : ids) total += weights[id];
            double cumulative = 0;
            size_t prefix = 0;
            do { cumulative += weights[ids[prefix++]]; } while (prefix < ids.size() && cumulative < p * total - 1e-13);
            ids.resize(prefix);
            total = 0;
            for (const auto id : ids) total += weights[id];
            const auto actual = sampling_distribution(logits, {temperature, k, p, m});
            support(actual, ids);
            for (const auto id : ids) near(actual.probability(id), weights[id] / total, "independent filtered reference");
            std::vector<double> shifted = logits;
            for (auto& value : shifted) value += 64;
            const auto offset = sampling_distribution(shifted, {temperature, k, p, m});
            require(actual.support().size() == offset.support().size(), "offset changes support");
            for (size_t i = 0; i < count; ++i) near(actual.probability(uint32_t(i)), offset.probability(uint32_t(i)), "offset changes mass");
        }

        tokspur::SamplingRng random(0x746f6b73707572);
        const auto initial = random;
        for (size_t i = 0; i < 100; ++i) require(tokspur::sample(greedy, random) == 0, "greedy draw changed");
        require(random == initial && random.words_consumed() == 0, "greedy consumed entropy");
        const auto sharp = sampling_distribution(powers, {tiny, 0, 1, 0});
        static_cast<void>(tokspur::sample(sharp, random));
        require(random == initial, "stochastic point mass consumed entropy");
        std::mt19937_64 engine(random.seed());
        for (size_t i = 0; i < 10000; ++i) {
            const double expected = double(engine() >> 11) * 0x1p-53;
            require(random.uniform() == expected, "RNG unit mapping differs from specified bits");
            require(random.words_consumed() == i + 1, "RNG count differs");
        }
        auto checkpoint = random;
        std::array<uint32_t, 1000> sequence{};
        for (auto& id : sequence) id = tokspur::sample(all, random);
        require(random.words_consumed() == checkpoint.words_consumed() + sequence.size(), "one-word sampling count");
        auto replay = checkpoint;
        for (const auto id : sequence) require(tokspur::sample(all, replay) == id, "RNG checkpoint replay changed");
        require(replay == random, "replayed entropy state differs");
        // Reject an unpublished speculative transaction by discarding its copy.
        auto speculative = checkpoint;
        static_cast<void>(tokspur::sample(all, speculative));
        require(checkpoint.words_consumed() + 1 == speculative.words_consumed(), "private entropy transaction count");
        require(checkpoint.words_consumed() == 10000, "private transaction mutated original");

        // Deterministic empirical check complements exact CDF partitions; the
        // finite seeded sequence is not a statistical claim about model output.
        tokspur::SamplingRng empirical(0x637075);
        std::array<size_t, 4> bins{};
        for (size_t i = 0; i < 120000; ++i) ++bins[tokspur::sample(all, empirical)];
        for (size_t i = 0; i < bins.size(); ++i)
            require(std::abs(double(bins[i]) - 120000 * all.probability(uint32_t(i))) < 800,
                    "seeded sampling histogram out of broad bounds");

        for (const auto value : {nan, inf, -inf}) {
            const std::array<double, 2> bad{0, value};
            rejected([&] { static_cast<void>(sampling_distribution(bad)); });
            rejected([&] { static_cast<void>(sampling_distribution(bad, {1, 1, 1, 0})); });
        }
        for (const auto value : {nan, inf, -inf, -1.0})
            rejected([&] { static_cast<void>(sampling_distribution(ties, {value, 0, 1, 0})); });
        for (const auto value : {nan, inf, -inf, -1.0, 0.0, 1.01})
            rejected([&] { static_cast<void>(sampling_distribution(ties, {0, 0, value, 0})); });
        for (const auto value : {nan, inf, -inf, -1.0, 1.01})
            rejected([&] { static_cast<void>(sampling_distribution(ties, {0, 0, 1, value})); });
        rejected([&] { static_cast<void>(sampling_distribution(ties, {0, uint32_t(tokspur::maximum_sampling_vocabulary + 1), 1, 0})); });
        rejected([&] { static_cast<void>(sampling_distribution(std::span<const double>{})); });
        const std::vector<float> oversized(tokspur::maximum_sampling_vocabulary + 1, 0);
        rejected([&] { static_cast<void>(sampling_distribution(oversized)); });
        rejected([&] { static_cast<void>(all.probability(4)); });
        for (const auto value : {nan, inf, -inf, -tiny, -1.0, 1.0, 1.01})
            rejected([&] { static_cast<void>(tokspur::sample_at(all, value)); });
        auto movable = uniform;
        auto moved = std::move(movable);
        require(moved.vocabulary() == 4, "distribution move lost data");
        // The standard permits a moved-from container to be empty or retain
        // data. If empty, it must be safely refused without advancing entropy.
        if (movable.vocabulary() == 0 || movable.support().empty()) {
            const auto before = random;
            rejected([&] { static_cast<void>(tokspur::sample(movable, random)); });
            require(random == before, "refused sample advanced entropy");
        }
        const std::vector<float> maximum_vocab(tokspur::maximum_sampling_vocabulary, 0);
        const auto bounded = sampling_distribution(maximum_vocab, {1, 1, 1, 0});
        require(bounded.vocabulary() == tokspur::maximum_sampling_vocabulary && bounded.deterministic(),
                "maximum vocabulary boundary refused");
        // Full sorting is an independent selection oracle for the small-k
        // heap, including exact ties and both sides of its capacity boundary.
        for (const uint32_t count : {1U, 31U, 67U, 513U, 248320U}) {
            std::vector<float> values(count);
            for (uint32_t i = 0; i < count; ++i)
                values[i] = float(int((uint64_t(i) * 73 + 11) % 17) - 8) / 16;
            const std::vector<double> wide(values.begin(), values.end());
            std::vector<uint32_t> ordered(count);
            std::iota(ordered.begin(), ordered.end(), 0);
            std::sort(ordered.begin(), ordered.end(), [&](uint32_t a, uint32_t b) {
                return values[a] > values[b] || (values[a] == values[b] && a < b);
            });
            const auto float_greedy = sampling_distribution(values);
            require(float_greedy.deterministic() && float_greedy.support().front() == ordered.front(), "float greedy scan differs from full-sort oracle");
            tokspur::SamplingRng greedy_random(44);
            const auto greedy_before = greedy_random;
            require(tokspur::sample(float_greedy, greedy_random) == ordered.front() && greedy_random == greedy_before, "float greedy scan consumed entropy or changed token");
            const auto filtered_float = sampling_distribution(values, {.75, 20, .95, .125});
            const auto filtered_double = sampling_distribution(wide, {.75, 20, .95, .125});
            require(std::ranges::equal(filtered_float.support(), filtered_double.support()), "float filtered support differs from double oracle");
            require(std::ranges::equal(filtered_float.probabilities(), filtered_double.probabilities()), "float filtered masses differ from double oracle");
            for (const uint32_t k : {0U, 1U, 20U, 64U, 65U}) {
                auto expected = ordered;
                if (k && k < count) expected.resize(k);
                const auto small = sampling_distribution(values, {1, k, 1, 0});
                const auto large = sampling_distribution(wide, {1, k, 1, 0});
                require(std::vector<uint32_t>(small.support().begin(), small.support().end()) == expected,
                        "float top-k differs from full-sort oracle");
                require(std::vector<uint32_t>(large.support().begin(), large.support().end()) == expected,
                        "double top-k differs from full-sort oracle");
                require(std::equal(small.probabilities().begin(), small.probabilities().end(),
                                   large.probabilities().begin()), "dtype changes exact binary-input masses");
                tokspur::SamplingRng a(44), b(44);
                for (uint32_t draw = 0; draw < 9; ++draw)
                    require(tokspur::sample(small, a) == tokspur::sample(large, b), "dtype changes sampled token");
                require(a == b, "dtype changes complete entropy state");
            }
        }
        // A request without top_k ranks the whole vocabulary on every row. Float
        // rows rank it by radix and double rows by comparison sort, so exact
        // agreement checks the order, its ties and every mass against the sort.
        std::mt19937 ranked_fixture(0x72616e6b);
        for (const uint32_t count : {65U, 2047U, 2049U, 4099U, 248320U}) {
            for (uint32_t shape = 0; shape < 5; ++shape) {
                std::vector<float> values(count);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t word = ranked_fixture();
                    if (shape == 0) values[i] = std::ldexp(float(int32_t(word >> 8) - (1 << 23)), -19); // dense in [-16, 16)
                    else if (shape == 1) values[i] = (word & 1) ? -0.0f : 0.0f;                        // signed zeros only
                    else if (shape == 2) values[i] = float(int(word % 7) - 3) * 1e30f;                 // both signs, far apart
                    else if (shape == 3) values[i] = -std::ldexp(float(word >> 8) + 1, -120);          // negative, near zero
                    else values[i] = word % 4099 ? std::ldexp(float(int32_t(word >> 8) - (1 << 23)), -21) : 12 + float(word % 5); // peaked head
                }
                const std::vector<double> wide(values.begin(), values.end());
                // A min-p of one keeps exactly the tokens tied with the maximum: the cut's equality boundary.
                std::vector<SamplingPolicy> policies{{1, 0, 1, 0}, {0.7, 0, 0.95, 0}, {1, count - 1, 1, 0}, {1, 0, 1, 1}};
                if (count < 248320U) policies.insert(policies.end(),
                    {{1, 0, 0.9, 0.01}, {0.02, 0, 1, 0}, {1, 65, 1, 0}, {1.3, 1000, 0.5, 0.001}, {1e30, 0, 1, 0}});
                for (const auto& policy : policies) {
                    const auto ranked = sampling_distribution(values, policy);
                    const auto sorted = sampling_distribution(wide, policy);
                    require(std::ranges::equal(ranked.support(), sorted.support()), "radix ranking differs from comparison sort");
                    require(std::ranges::equal(ranked.support_probabilities(), sorted.support_probabilities()),
                            "radix-ranked masses differ from comparison sort");
                    require(std::ranges::equal(ranked.probabilities(), sorted.probabilities()),
                            "radix-ranked dense masses differ from comparison sort");
                    tokspur::SamplingRng a(45), b(45);
                    for (uint32_t draw = 0; draw < 9; ++draw)
                        require(tokspur::sample(ranked, a) == tokspur::sample(sorted, b), "radix ranking changes sampled token");
                    require(a == b, "radix ranking changes entropy state");
                }
            }
        }
        for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::denorm_min()}) {
            // An invalid entry is refused before a wide ranking, wherever it sits.
            for (const size_t position : {size_t(0), size_t(2048), size_t(4098)}) {
                std::vector<float> bad(4099, -1); bad[position] = value;
                rejected([&] { static_cast<void>(sampling_distribution(bad, {1, 0, 1, 0})); });
                rejected([&] { static_cast<void>(sampling_distribution(bad, {1, 100, 0.9, 0})); });
            }
        }
        for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity()}) {
            std::vector<float> bad(100, -1); bad.back() = value;
            rejected([&] { static_cast<void>(sampling_distribution(bad, {1, 20, 1, 0})); });
        }
        const float subnormal_f = std::numeric_limits<float>::denorm_min();
        std::vector<float> subnormal_logits(10, 0.0f); subnormal_logits[3] = subnormal_f;
        rejected([&] { static_cast<void>(sampling_distribution(subnormal_logits)); });
        const double subnormal_d = std::numeric_limits<double>::denorm_min();
        std::vector<double> subnormal_d_logits(10, 0.0); subnormal_d_logits[3] = subnormal_d;
        rejected([&] { static_cast<void>(sampling_distribution(subnormal_d_logits)); });

        // Invalid entries must be rejected in the initial selection, vector scan and scalar tail, even when they cannot win.
        for (const float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), subnormal_f, -subnormal_f}) {
            for (const size_t position : {0u, 20u, 64u, 128u, 192u}) {
                std::vector<float> bad(193, -1.0f);
                bad[position] = value;
                rejected([&] { static_cast<void>(sampling_distribution(bad)); });
                rejected([&] { static_cast<void>(sampling_distribution(bad, {1, 20, .95, 0})); });
            }
        }

        const std::array<float, 4> signed_zero_ties{-0.0f, +0.0f, -0.0f, +0.0f};
        const auto sz_dist = sampling_distribution(signed_zero_ties, {1, 4, 1, 0});
        support(sz_dist, {0, 1, 2, 3});
        near(sz_dist.probability(0), 0.25, "signed zero tie probability 0");
        near(sz_dist.probability(1), 0.25, "signed zero tie probability 1");
        near(sz_dist.probability(2), 0.25, "signed zero tie probability 2");
        near(sz_dist.probability(3), 0.25, "signed zero tie probability 3");

        // CPU logit top-k row bit-exact parity (raw signed-zero bits, tie-break order,
        // non-finite and subnormal fault columns) + 248K vocabulary timing across scalar, NEON, SME2.
        {
            using tokspur::CpuSimdBackend;
            std::vector<CpuSimdBackend> backends{CpuSimdBackend::scalar};
#if defined(__aarch64__)
            backends.push_back(CpuSimdBackend::neon);
#endif
            if (tokspur::cpu_has_sme2()) backends.push_back(CpuSimdBackend::sme2);

            auto assert_topk_identical = [&](const tokspur::GpuLogitTopKRow& a, const tokspur::GpuLogitTopKRow& b) {
                require(a.vocabulary == b.vocabulary && a.count == b.count &&
                        a.first_nonfinite_col == b.first_nonfinite_col &&
                        a.first_subnormal_col == b.first_subnormal_col,
                        "cpu_logit_topk_row metadata mismatch");
                for (uint32_t k = 0; k < a.count; ++k) {
                    require(a.ids[k] == b.ids[k] &&
                            std::bit_cast<uint32_t>(a.logits[k]) == std::bit_cast<uint32_t>(b.logits[k]),
                            "cpu_logit_topk_row entry/bits mismatch");
                }
            };

            for (const size_t vocab : {size_t(17), size_t(64), size_t(65), size_t(248320)}) {
                std::vector<float> row(vocab);
                std::mt19937 rng(0x544f504bu ^ uint32_t(vocab));
                for (size_t i = 0; i < vocab; ++i) {
                    const uint32_t w = rng();
                    if ((w % 997u) == 0u) row[i] = (i & 1u) ? -0.0f : +0.0f;
                    else row[i] = float(int(w % 2049u) - 1024) * 0.015625f;
                }
                if (vocab >= 128) {
                    row[vocab - 3] = -0.0f;
                    row[vocab - 2] = +0.0f;
                    row[vocab / 2] = 42.5f;
                }
                const auto ref = tokspur::cpu_logit_topk_row_with_backend(row, CpuSimdBackend::scalar);
                for (const auto be : backends) {
                    if (be == CpuSimdBackend::scalar) continue;
                    const auto cand = tokspur::cpu_logit_topk_row_with_backend(row, be);
                    assert_topk_identical(cand, ref);
                }

                // Fault column tracking in initial 64, middle block, and scalar tail.
                if (vocab >= 200) {
                    for (const size_t pos : {size_t(3), size_t(129), vocab - 1}) {
                        auto nf_row = row;
                        nf_row[pos] = -std::numeric_limits<float>::infinity();
                        const auto nf_ref = tokspur::cpu_logit_topk_row_with_backend(nf_row, CpuSimdBackend::scalar);
                        require(nf_ref.first_nonfinite_col == pos, "expected nonfinite fault col");
                        for (const auto be : backends) {
                            assert_topk_identical(tokspur::cpu_logit_topk_row_with_backend(nf_row, be), nf_ref);
                        }

                        auto sub_row = row;
                        sub_row[pos] = -subnormal_f;
                        const auto sub_ref = tokspur::cpu_logit_topk_row_with_backend(sub_row, CpuSimdBackend::scalar);
                        require(sub_ref.first_subnormal_col == pos, "expected subnormal fault col");
                        for (const auto be : backends) {
                            assert_topk_identical(tokspur::cpu_logit_topk_row_with_backend(sub_row, be), sub_ref);
                        }
                    }
                }
            }

            // Benchmark 248,320-logit top-k scan across scalar, NEON, and SME2.
            using Clock = std::chrono::steady_clock;
            constexpr size_t kVocab = 248320;
            std::vector<float> bench_logits(kVocab);
            std::mt19937 bench_rng(0x3234384bu);
            for (size_t i = 0; i < kVocab; ++i) {
                const uint32_t w = bench_rng();
                bench_logits[i] = (w % 2048u == 0u)
                    ? (8.0f + float(w % 17u) * 0.25f)
                    : (float(int(w % 1025u) - 900) * 0.015625f);
            }
            auto time_topk = [&](CpuSimdBackend be) -> double {
                for (int w = 0; w < 3; ++w) {
                    const auto r = tokspur::cpu_logit_topk_row_with_backend(bench_logits, be);
                    if (r.count != 64) throw std::runtime_error("bench topk count");
                }
                double best_us = std::numeric_limits<double>::infinity();
                for (int it = 0; it < 20; ++it) {
                    const auto t0 = Clock::now();
                    const auto r = tokspur::cpu_logit_topk_row_with_backend(bench_logits, be);
                    const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                    if (r.ids[0] >= kVocab) throw std::runtime_error("bench topk id");
                    best_us = std::min(best_us, us);
                }
                return best_us;
            };
            const double t_scalar = time_topk(CpuSimdBackend::scalar);
            double t_neon = t_scalar;
#if defined(__aarch64__)
            t_neon = time_topk(CpuSimdBackend::neon);
#endif
            std::cout << std::fixed << std::setprecision(1)
                      << "Bench 248K cpu_logit_topk_row: scalar=" << t_scalar << " us";
#if defined(__aarch64__)
            std::cout << " neon=" << t_neon << " us (" << std::setprecision(2) << (t_scalar / t_neon) << "x)";
#endif
            if (tokspur::cpu_has_sme2()) {
                const double t_sme2 = time_topk(CpuSimdBackend::sme2);
                std::cout << std::setprecision(1) << " sme2=" << t_sme2 << " us ("
                          << std::setprecision(2) << (t_scalar / t_sme2) << "x vs scalar, "
                          << (t_neon / t_sme2) << "x vs neon)";
            }
            std::cout << '\n';
        }

        // 8-state RFC 3629 UTF-8 continuation-state DFA and masked direct CPU sampling (#147).
        {
            using namespace tokspur;
            // 1. Exhaustive 8 x 256 byte transition verification matching ResponseParser::accept_control_utf8.
            for (uint32_t b = 0; b < 256; ++b) {
                const uint8_t expected0 =
                    (b >= 0x01 && b <= 0x7F) ? 0u :
                    (b >= 0xC2 && b <= 0xDF) ? 1u :
                    (b == 0xE0) ? 4u :
                    ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) ? 2u :
                    (b == 0xED) ? 5u :
                    (b == 0xF0) ? 6u :
                    (b >= 0xF1 && b <= 0xF3) ? 3u :
                    (b == 0xF4) ? 7u : kUtf8InvalidState;
                require(utf8_dfa_step(0u, uint8_t(b)) == expected0, "UTF-8 DFA state 0 mismatch");
                require(utf8_dfa_step(1u, uint8_t(b)) == ((b >= 0x80 && b <= 0xBF) ? 0u : kUtf8InvalidState), "UTF-8 DFA state 1 mismatch");
                require(utf8_dfa_step(2u, uint8_t(b)) == ((b >= 0x80 && b <= 0xBF) ? 1u : kUtf8InvalidState), "UTF-8 DFA state 2 mismatch");
                require(utf8_dfa_step(3u, uint8_t(b)) == ((b >= 0x80 && b <= 0xBF) ? 2u : kUtf8InvalidState), "UTF-8 DFA state 3 mismatch");
                require(utf8_dfa_step(4u, uint8_t(b)) == ((b >= 0xA0 && b <= 0xBF) ? 1u : kUtf8InvalidState), "UTF-8 DFA state 4 (0xE0 overlong) mismatch");
                require(utf8_dfa_step(5u, uint8_t(b)) == ((b >= 0x80 && b <= 0x9F) ? 1u : kUtf8InvalidState), "UTF-8 DFA state 5 (0xED surrogate) mismatch");
                require(utf8_dfa_step(6u, uint8_t(b)) == ((b >= 0x90 && b <= 0xBF) ? 2u : kUtf8InvalidState), "UTF-8 DFA state 6 (0xF0 overlong) mismatch");
                require(utf8_dfa_step(7u, uint8_t(b)) == ((b >= 0x80 && b <= 0x8F) ? 2u : kUtf8InvalidState), "UTF-8 DFA state 7 (0xF4 ceiling) mismatch");
            }
            require(utf8_dfa_step(8u, 0x41u) == kUtf8InvalidState, "out-of-range UTF-8 state accepted");

            // 2. Build a GGUF BPE vocabulary with all 256 byte singletons, multi-byte CJK/emoji pieces,
            //    control tokens (types 3 and 4), and reserved [PAD...] entries.
            std::vector<std::string> owned_spellings;
            std::vector<uint64_t> token_types;
            for (uint32_t b = 0; b < 256; ++b) {
                const char raw_b = static_cast<char>(b);
                owned_spellings.push_back(byte_level_encode(std::string_view(&raw_b, 1)));
                token_types.push_back(1u);
            }
            const auto add_bpe = [&](std::string_view raw_bytes) -> uint32_t {
                const auto id = uint32_t(owned_spellings.size());
                owned_spellings.push_back(byte_level_encode(raw_bytes));
                token_types.push_back(1u);
                return id;
            };
            const auto add_special = [&](std::string_view literal, uint64_t kind) -> uint32_t {
                const auto id = uint32_t(owned_spellings.size());
                owned_spellings.emplace_back(literal);
                token_types.push_back(kind);
                return id;
            };
            const uint32_t id_nihon_lead2 = add_bpe("\xE6\x97");         // first 2 bytes of "日" (0 -> 1)
            const uint32_t id_cross_cjk = add_bpe("\x97\xA5\xE8");       // tail of "日" + lead of "語" (2 -> 2)
            const uint32_t id_go_tail2 = add_bpe("\xAA\x9E");            // last 2 bytes of "語" (2 -> 0)
            const uint32_t id_emoji_lead2 = add_bpe("\xF0\x9F");         // first 2 bytes of "🚀" (0 -> 2)
            const uint32_t id_emoji_tail2 = add_bpe("\x9A\x80");         // last 2 bytes of "🚀" (2 -> 0)
            const uint32_t id_overlong_e0 = add_bpe("\xE0\x80\xAF");     // overlong '/' (invalid everywhere)
            const uint32_t id_surrogate_ed = add_bpe("\xED\xA0\x80");    // U+D800 surrogate (invalid everywhere)
            const uint32_t id_overlong_f0 = add_bpe("\xF0\x80\x80\x80"); // overlong 4-byte (invalid everywhere)
            const uint32_t id_overflow_f4 = add_bpe("\xF4\x90\x80\x80"); // U+110000 > U+10FFFF (invalid everywhere)
            const uint32_t id_max_scalar = add_bpe("\xF4\x8F\xBF\xBF");  // U+10FFFF (0 -> 0)
            const uint32_t id_im_end = add_special("<|im_end|>", 3u);
            const uint32_t id_tool_call = add_special("<tool_call>", 4u);
            const uint32_t id_think_close = add_special("</think>", 4u);
            const uint32_t pad_num = uint32_t(owned_spellings.size());
            const uint32_t id_pad_matching = add_special("[PAD" + std::to_string(pad_num) + "]", 1u);
            const uint32_t id_pad_unused = add_special("[PAD_RESERVED]", 5u);

            std::vector<std::string_view> spelling_views;
            spelling_views.reserve(owned_spellings.size());
            for (const auto& s : owned_spellings) spelling_views.emplace_back(s);
            const auto mask = Utf8TokenMask::from_gguf(spelling_views, token_types);
            require(mask.enabled() && mask.vocabulary() == owned_spellings.size(), "Utf8TokenMask::from_gguf failed");

            // 0x00 rejected in all states; ASCII 0x41 ('A') allowed only at s == 0.
            for (uint8_t s = 0; s < kUtf8StateCount; ++s) {
                require(!mask.allows(s, 0x00u), "NUL byte allowed by UTF-8 mask");
                require(mask.allows(s, 0x41u) == (s == 0u), "ASCII byte state gating wrong");
                require(!mask.allows(s, id_overlong_e0) && !mask.allows(s, id_surrogate_ed) &&
                        !mask.allows(s, id_overlong_f0) && !mask.allows(s, id_overflow_f4),
                        "overlong or surrogate multi-byte token allowed");
                require(!mask.allows(s, id_pad_matching) && !mask.allows(s, id_pad_unused),
                        "reserved [PAD] slot allowed by UTF-8 mask");
                require(mask.allows(s, id_im_end) == (s == 0u) &&
                        mask.allows(s, id_tool_call) == (s == 0u) &&
                        mask.allows(s, id_think_close) == (s == 0u),
                        "control token must be allowed only at clean boundary s == 0");
            }
            require(mask.next_state(0u, id_im_end) == 0u && mask.next_state(0u, id_max_scalar) == 0u,
                    "clean boundary transition wrong");
            require(mask.next_state(0u, id_nihon_lead2) == 1u && mask.next_state(1u, 0xA5u) == 0u,
                    "split 3-byte Japanese '日' transition wrong");
            require(mask.next_state(0u, 0xE6u) == 2u &&
                    mask.next_state(2u, id_cross_cjk) == 2u &&
                    mask.next_state(2u, id_go_tail2) == 0u,
                    "cross-scalar Japanese '日語' multi-byte transition wrong");
            require(mask.next_state(0u, id_emoji_lead2) == 2u && mask.next_state(2u, id_emoji_tail2) == 0u,
                    "split 4-byte emoji '🚀' transition wrong");

            // 3. Verify advance_committed repair parity against ResponseParser::accept_control_utf8 across all 8 states.
            const std::array<std::string_view, 8> state_prefixes{{
                "", "\xC2", "\xE1", "\xF1", "\xE0", "\xED", "\xF0", "\xF4"
            }};
            const std::array<std::pair<uint32_t, std::string_view>, 12> probes{{
                {0x41u, "A"},
                {0x00u, std::string_view("\x00", 1)},
                {0x80u, "\x80"},
                {0x90u, "\x90"},
                {0xA5u, "\xA5"},
                {0xE6u, "\xE6"},
                {0xEDu, "\xED"},
                {0xF0u, "\xF0"},
                {0xF4u, "\xF4"},
                {id_nihon_lead2, "\xE6\x97"},
                {id_cross_cjk, "\x97\xA5\xE8"},
                {id_emoji_lead2, "\xF0\x9F"},
            }};
            for (uint8_t s = 0; s < kUtf8StateCount; ++s) {
                require(utf8_dfa_advance_bytes(0u, state_prefixes[s]) == s, "test state prefix mismatch");
                for (const auto& [tok_id, raw_tok] : probes) {
                    const uint8_t end_state = mask.advance_committed(s, tok_id);
                    ResponseParser parser({}, false, {}, false, true);
                    parser.enable_control_tokens();
                    if (!state_prefixes[s].empty()) static_cast<void>(parser.feed(state_prefixes[s]));
                    static_cast<void>(parser.feed(raw_tok));
                    require(parser.has_incomplete_utf8() == (end_state != 0u),
                            "advance_committed incomplete-UTF8 parity mismatch with ResponseParser");
                }
            }

            // 4. Direct top_k=20 sampling where ranks 0..44 are invalid mid-UTF-8 continuations and rank 45 is valid (0xA5):
            //    rank 45 is selected cleanly with no nonfinite-logit error, assembling valid Japanese UTF-8 with zero U+FFFD.
            std::vector<float> mid_utf8_logits(owned_spellings.size(), -30.0f);
            // Put 45 invalid candidates in state 1 (ASCII 0x21..0x49, lead bytes, control tokens, overlongs) at top ranks 0..44.
            std::vector<uint32_t> top_invalid;
            for (uint32_t b = 0x21u; b <= 0x49u; ++b) top_invalid.push_back(b); // 41 ASCII tokens
            top_invalid.push_back(id_im_end);
            top_invalid.push_back(id_tool_call);
            top_invalid.push_back(0xE6u);
            top_invalid.push_back(0x00u);
            require(top_invalid.size() == 45u, "expected 45 invalid top-ranked tokens");
            for (size_t rank = 0; rank < top_invalid.size(); ++rank) {
                mid_utf8_logits[top_invalid[rank]] = 50.0f - float(rank) * 0.5f;
            }
            // Rank 45 is valid continuation byte 0xA5 (completing "\xE6\x97" -> "日").
            mid_utf8_logits[0xA5u] = 20.0f;
            const SamplingPolicy jp_policy{1.0, 20, 0.95, 0.0};
            const Utf8MaskView state1_view{&mask, 1u};
            const auto masked_dist = sampling_distribution(mid_utf8_logits, jp_policy, state1_view);
            for (uint32_t id : masked_dist.support()) {
                require(mask.allows(1u, id), "masked top_k=20 distribution admitted invalid UTF-8 continuation");
            }
            require(!masked_dist.support().empty() && masked_dist.support()[0] == 0xA5u,
                    "rank-45 valid continuation was not promoted to rank 0 after UTF-8 filtering");
            {
                const SamplingPolicy single_valid_policy{1.0, 1, 1.0, 0.0};
                SamplingRng rng(123);
                const uint32_t chosen = sample(sampling_distribution(mid_utf8_logits, single_valid_policy, state1_view), rng);
                require(chosen == 0xA5u, "rank-45 valid continuation not selected under top_k=1");
                const std::string assembled = std::string("\xE6\x97", 2) + static_cast<char>(chosen);
                require(assembled == "日" && replace_invalid_utf8(assembled).find("\xef\xbf\xbd") == std::string::npos,
                        "assembled Japanese scalar contained U+FFFD");
            }

            // Greedy temperature == 0 must remain 100% untouched even when state1_view is passed.
            {
                const auto greedy_dist = sampling_distribution(mid_utf8_logits, {0.0, 20, 0.95, 0.0}, state1_view);
                support(greedy_dist, {top_invalid[0]});
            }

            // SamplingRowScan fast path parity (both with valid candidates and with 0-valid-candidates fallback).
            {
                auto scan = SamplingRowScan::inspect(mid_utf8_logits, [] {});
                const auto scanned_dist = sampling_distribution_after_scan(mid_utf8_logits, jp_policy, scan, state1_view);
                require(std::ranges::equal(scanned_dist.support(), masked_dist.support()) &&
                        std::ranges::equal(scanned_dist.support_probabilities(), masked_dist.support_probabilities()),
                        "sampling_distribution_after_scan diverged under UTF-8 mask");

                // Build a mask where NO token is valid in state 1 (only control tokens in vocab).
                const std::array<std::string_view, 3> ctrl_only_raw{"<a/>", "<b/>", "<c/>"};
                const std::array<uint32_t, 3> ctrl_only_types{3u, 4u, 3u};
                const auto empty_s1_mask = Utf8TokenMask::from_raw_bytes(ctrl_only_raw, ctrl_only_types);
                const std::array<float, 3> ctrl_logits{3.0f, 2.0f, 1.0f};
                const auto unmasked_ctrl = sampling_distribution(ctrl_logits, {1.0, 2, 1.0, 0.0});
                const auto fallback_ctrl = sampling_distribution(ctrl_logits, {1.0, 2, 1.0, 0.0}, {&empty_s1_mask, 1u});
                require(std::ranges::equal(fallback_ctrl.support(), unmasked_ctrl.support()) &&
                        std::ranges::equal(fallback_ctrl.support_probabilities(), unmasked_ctrl.support_probabilities()),
                        "0-valid-tokens row failed to fall back cleanly to unmasked distribution");
                auto fb_scan = SamplingRowScan::inspect(ctrl_logits, [] {});
                const auto fb_scanned = sampling_distribution_after_scan(ctrl_logits, {1.0, 2, 1.0, 0.0}, fb_scan, {&empty_s1_mask, 1u});
                require(std::ranges::equal(fb_scanned.support(), unmasked_ctrl.support()) &&
                        std::ranges::equal(fb_scanned.support_probabilities(), unmasked_ctrl.support_probabilities()),
                        "0-valid-tokens scanned row failed to fall back cleanly");
            }

            // Full-vocabulary top_k == 0 radix ranking (float) vs comparison sort (double) parity under UTF-8 mask,
            // and nonfinite/subnormal rejection on masked-out entries.
            {
                constexpr size_t kWide = 4099;
                std::vector<std::string_view> wide_raw(kWide);
                std::vector<uint32_t> wide_types(kWide, 1u);
                for (size_t i = 0; i < kWide; ++i) {
                    if (i % 5 == 0) { wide_raw[i] = "<ctrl>"; wide_types[i] = 3u; }
                    else if (i % 3 == 0) wide_raw[i] = "A";
                    else if (i % 3 == 1) wide_raw[i] = "\x80";
                    else wide_raw[i] = "\xA5\x9E";
                }
                const auto wide_mask = Utf8TokenMask::from_raw_bytes(wide_raw, wide_types);
                std::vector<float> wide_f(kWide);
                std::mt19937 wrng(0x55544638u);
                for (size_t i = 0; i < kWide; ++i) {
                    wide_f[i] = float(int(wrng() % 2049u) - 1024) * 0.015625f;
                }
                const std::vector<double> wide_d(wide_f.begin(), wide_f.end());
                for (const uint8_t s : {uint8_t(0), uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(5)}) {
                    for (const auto& pol : {SamplingPolicy{1.0, 0, 1.0, 0.0}, SamplingPolicy{0.8, 0, 0.92, 0.01}, SamplingPolicy{1.0, 20, 0.95, 0.0}}) {
                        const auto df = sampling_distribution(wide_f, pol, {&wide_mask, s});
                        const auto dd = sampling_distribution(wide_d, pol, {&wide_mask, s});
                        require(std::ranges::equal(df.support(), dd.support()) &&
                                std::ranges::equal(df.support_probabilities(), dd.support_probabilities()),
                                "float radix / double sort diverged under UTF-8 mask");
                        for (uint32_t id : df.support()) require(wide_mask.allows(s, id), "wide masked support contained invalid token");
                    }
                }
                // Poisoning a masked-out token (index 0 is a control token, masked out at s == 1) with -inf/NaN/subnormal must STILL throw FormatError.
                for (const float bad_val : {-std::numeric_limits<float>::infinity(),
                                            std::numeric_limits<float>::infinity(),
                                            std::numeric_limits<float>::quiet_NaN(),
                                            std::numeric_limits<float>::denorm_min()}) {
                    auto poisoned = wide_f;
                    poisoned[0] = bad_val;
                    rejected([&] { static_cast<void>(sampling_distribution(poisoned, {1.0, 20, 0.95, 0.0}, {&wide_mask, 1u})); });
                    rejected([&] { static_cast<void>(sampling_distribution(poisoned, {1.0, 0, 0.95, 0.0}, {&wide_mask, 1u})); });
                }
            }
        }

        std::cout << "Owned sampling checks passed: " << checks << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Owned sampling check failed: " << error.what() << '\n';
        return 1;
    }
}
