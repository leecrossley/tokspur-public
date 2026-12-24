#pragma once
#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
#include "tokspur/gguf.hpp"
#include "tokspur/json.hpp"
#include <charconv>
#include <cmath>
#include <map>

namespace tokspur {
// Owned by the diagnostic worker. Each generation owns a cursor across packet
// switches. Observations are keyed by physical base for DFlash2 and by action
// number for the measured controller (including its delayed packet tail).
class CarrierCostReplay {
    struct Sample { uint64_t key; double ms; };
    struct Tape {
        std::vector<Sample> samples;
        size_t used = 0;
        bool started = false, finished = false;
    };
    std::map<uint64_t, Tape> requests_;
    Tape legacy_;
    bool measured_ = false;
    uint64_t active_ = 0;

    static double cost(const Json& value) {
        const auto text = value.number_lexeme();
        double ms = 0;
        const auto result = std::from_chars(text.data(), text.data() + text.size(), ms);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !std::isfinite(ms) || ms <= 0)
            throw FormatError("invalid controller timing observation");
        return ms;
    }
public:
    static constexpr size_t maximum_bytes = 16 * 1024 * 1024;
    static constexpr size_t maximum_requests = 4096, maximum_actions = 32768;
    static constexpr size_t maximum_samples = 8 * maximum_actions;

    void configure(const Json& value) {
        if (enabled() || !value.find("schema")) throw FormatError("invalid or repeated controller timing replay");
        const auto schema = value.find("schema")->unsigned_integer();
        if (schema == 1 && value.find("observations_ms")) {
            // Retain the original four-action probe format for archived replays.
            const auto& times = value.find("observations_ms")->array();
            if (times.empty() || times.size() > 4) throw FormatError("controller timing replay bound");
            for (const auto& time : times) legacy_.samples.push_back({0, cost(time)});
            return;
        }
        if (schema != 2 || !value.find("controller") || !value.find("requests"))
            throw FormatError("invalid controller timing replay schema");
        const auto controller = value.find("controller")->string();
        if (controller != "dflash2" && controller != "measured") throw FormatError("unknown timing replay controller");
        measured_ = controller == "measured";
        const auto& requests = value.find("requests")->array();
        if (requests.empty() || requests.size() > maximum_requests) throw FormatError("controller timing replay request bound");
        size_t total = 0;
        for (const auto& request : requests) {
            const auto* id = request.find("id");
            const auto* samples = request.find("observations");
            if (!id || !id->unsigned_integer() || !samples || request.object().size() != 2)
                throw FormatError("invalid controller timing request");
            auto [it, inserted] = requests_.try_emplace(id->unsigned_integer());
            if (!inserted) throw FormatError("duplicate controller timing request");
            auto& out = it->second.samples;
            const auto& times = samples->array();
            if (times.size() > maximum_actions || times.size() > maximum_samples - total)
                throw FormatError("controller timing replay bound");
            total += times.size();
            out.reserve(times.size());
            for (const auto& time : times) {
                const auto& pair = time.array();
                if (pair.size() != 2) throw FormatError("invalid controller timing observation");
                const auto key = pair[0].unsigned_integer();
                if (measured_ ? key != out.size() + 1 : key > 1048576 || (!out.empty() && key <= out.back().key))
                    throw FormatError("controller timing replay order");
                out.push_back({key, cost(pair[1])});
            }
        }
    }
    void begin_packet(uint64_t id, bool begin, bool measured) {
        if (requests_.empty()) return;
        auto it = requests_.find(id);
        if (active_ || it == requests_.end() || measured != measured_ || it->second.finished || it->second.started == begin)
            throw FormatError("controller timing request binding differs");
        it->second.started = true;
        active_ = id;
    }
    double observation(uint64_t id, uint64_t key, double live) {
        if (!enabled()) return live;
        if (!requests_.empty() && (!active_ || active_ != id)) throw FormatError("wrong controller timing request");
        auto& tape = requests_.empty() ? legacy_ : requests_.at(id);
        if (tape.used == tape.samples.size()) throw FormatError("controller timing replay exhausted");
        const auto& sample = tape.samples[tape.used];
        if (active_ && key != sample.key) throw FormatError("controller timing replay frontier differs");
        ++tape.used;
        return sample.ms;
    }
    void end_packet(uint64_t id, bool finished) {
        if (requests_.empty()) return;
        if (!active_ || active_ != id) throw FormatError("wrong controller timing packet");
        auto& tape = requests_.at(id);
        if (finished && tape.used != tape.samples.size()) throw FormatError("controller timing request has unused observations");
        tape.finished = finished;
        active_ = 0;
    }
    [[nodiscard]] bool enabled() const noexcept { return !requests_.empty() || !legacy_.samples.empty(); }
    [[nodiscard]] bool complete() const noexcept {
        for (const auto& request : requests_) if (!request.second.finished) return false;
        return !active_ && legacy_.used == legacy_.samples.size();
    }
};
} // namespace tokspur
#endif

namespace tokspur {
// Verification width can change the reduction order of committed rows.
// Verify width affects reduction order. Greedy requests learn acceptance
// with fixed row costs so scheduling cannot change the next width.
inline constexpr double dflash2_observation_ms(double wall_ms, bool greedy) noexcept {
    return greedy ? 0.0 : wall_ms;
}
} // namespace tokspur
