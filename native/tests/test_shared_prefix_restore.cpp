#include "tokspur/resident_rows.hpp"
#include "tokspur/shared_prefix_restore.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <string>

using namespace tokspur;

namespace {
unsigned checks = 0;
void check(bool value, const char* why) { ++checks; if (!value) throw std::runtime_error(why); }

void resident_lifetime() {
    struct Lane {
        uint64_t lineage = 0;
        uint32_t resident = 0;
        uint64_t ram_bytes() const { return 3; }
    };
    ResidentRows cache;
    check(!cache.boundary(4096, true) && !cache.boundary(12288, false), "short prompt shared");
    check(cache.boundary(8192, true) == 6144 && cache.boundary(8193, true) == 8192,
          "no private tail at exact boundary");
    check(cache.predecessor(61459, cache.boundary(61459, true)) == 59392,
          "question crossing the last page lost its predecessor");
    check(!cache.predecessor(61440, cache.boundary(61440, true)) &&
          !cache.predecessor(8193, 8192) && !cache.predecessor(61459, 0) &&
          cache.predecessor(61952, 61440) == 59392 && !cache.predecessor(61953, 61440),
          "unexpected predecessor checkpoint");
    std::vector<uint32_t> original(1048473, 110), sibling(original);
    sibling[1048393] = 28;
    check(cache.fork(original, sibling, true) == 1048393, "lost exact million-token fork");
    check(cache.limit(1046528, 1945, 1048393) == 1865, "split missed the final partial chunk");
    check(cache.limit(1048393, 80, 1048393) == 80, "fork lost progress");
    check(cache.fork(original, original, true) == 0, "identical retry changed its boundary");
    sibling[4095] = 31;
    check(!cache.fork(original, sibling, true), "short prefix forked");
    check(cache.limit(8192, 3, 8193) == 1, "single-row fork skipped");
    Lane lane;
    cache.begin(8192);
    cache.tag(lane, 8193);
    check(cache.valid(lane, 8193) && !cache.valid(lane, 8191), "resident prefix size mismatch");
    std::vector<Lane> entries{{}, lane, lane};
    uint64_t bytes = 9;
    cache.extend(32768);
    check(cache.valid(lane, 8193), "growing a branch lost its ancestor");
    Lane child;
    cache.tag(child, 33000);
    entries.push_back(child);
    bytes += 3;
    cache.rewind(8192);
    check(!cache.valid(child, 33000), "rewind kept a writable descendant");
    cache.retire(entries, bytes, cache.rows);
    check(entries.size() == 3 && bytes == 9, "prune retired ancestor");
    cache.retire(entries, bytes);
    cache.clear();
    check(!cache.valid(lane, 8193) && bytes == 3 && entries.size() == 1, "incomplete retirement");
    cache.begin(8192);
    check(!cache.valid(lane, 8193) && cache.valid(entries.front(), 1), "stale lineage reused");
}

enum class Fault { none, refuse, exception };
struct Store {
    std::array<std::byte, 8> bytes{};
    std::array<Fault, 2> faults{};
    unsigned writes = 0, resets = 0;
    bool refuse_read = false;
    bool read(std::span<std::byte> output) const {
        if (refuse_read) return false;
        std::copy(bytes.begin(), bytes.end(), output.begin());
        return true;
    }
    bool write(std::span<const std::byte> input) {
        const auto fault = writes < faults.size() ? faults[writes] : Fault::none;
        ++writes;
        if (!input.empty()) bytes[0] = input[0];
        if (fault == Fault::exception) throw FormatError("injected partial checkpoint write");
        if (fault == Fault::refuse) return false;
        if (!input.empty()) std::copy(input.begin(), input.end(), bytes.begin());
        return true;
    }
    void clear() { ++resets; bytes.fill(std::byte{0}); }
};
struct Stack {
    Store state;
    uint32_t prefix = 0;
    uint32_t position() const { return prefix; }
    uint64_t ssd_checkpoint_payload_bytes(uint32_t) const { return state.bytes.size(); }
    bool read_ssd_checkpoint_span(uint64_t, std::span<std::byte> bytes) const { return state.read(bytes); }
    bool write_ssd_checkpoint_span(uint32_t target, uint64_t, std::span<const std::byte> bytes) {
        prefix = target;
        return state.write(bytes);
    }
    void reset() { prefix = 0; state.clear(); }
};
struct Mtp {
    Store state;
    uint32_t first = 7, rows = 0;
    uint32_t first_absolute_position() const { return first; }
    uint32_t cache_rows() const { return rows; }
    uint64_t ssd_cache_bytes(uint32_t count) const { return count ? state.bytes.size() : 0; }
    bool read_ssd_cache_span(uint64_t, std::span<std::byte> bytes) const { return state.read(bytes); }
    bool write_ssd_cache_span(uint32_t start, uint32_t count, uint64_t, std::span<const std::byte> bytes) {
        first = start; rows = count;
        return state.write(bytes);
    }
    void reset(uint32_t start) { first = start; rows = 0; state.clear(); }
};
const std::array<std::byte, 8> anchor_stack{std::byte{10}, std::byte{11}, std::byte{12}, std::byte{13}, std::byte{14}, std::byte{15}, std::byte{16}, std::byte{17}};
const std::array<std::byte, 8> anchor_mtp{std::byte{20}, std::byte{21}, std::byte{22}, std::byte{23}, std::byte{24}, std::byte{25}, std::byte{26}, std::byte{27}};

void seed(Stack& stack, Mtp& mtp, bool empty) {
    stack.prefix = empty ? 0 : 12;
    mtp.first = 7; mtp.rows = empty ? 0 : 5;
    stack.state.bytes.fill(empty ? std::byte{0} : std::byte{2});
    mtp.state.bytes.fill(empty ? std::byte{0} : std::byte{3});
}

void failed_restore(bool empty, bool fail_stack, Fault failure) {
    Stack stack; Mtp mtp; seed(stack, mtp, empty);
    const auto old_stack = stack.state.bytes, old_mtp = mtp.state.bytes;
    const auto old_prefix = stack.prefix, old_first = mtp.first, old_rows = mtp.rows;
    (fail_stack ? stack.state : mtp.state).faults[0] = failure;
    bool returned_false = false, threw = false;
    try { returned_false = !restore_shared_prefix_checkpoint(stack, 512, anchor_stack, &mtp, 1, 511, anchor_mtp); }
    catch (const FormatError&) { threw = true; }
    check(failure == Fault::exception ? threw : returned_false, "failed apply lost its refusal/exception");
    check(stack.prefix == old_prefix && stack.state.bytes == old_stack, "partial restore changed prior stack payload/frontier");
    check(mtp.first == old_first && mtp.rows == old_rows && mtp.state.bytes == old_mtp, "partial restore changed prior MTP bytes/frontier");
    check(empty ? stack.state.resets == 1 : stack.state.writes == 2, "stack rollback did not run");
    check(empty ? mtp.state.resets == 1 : mtp.state.writes == unsigned(fail_stack ? 1 : 2), "MTP rollback did not run");
    // Execute a fresh restore on the same participants, without rebuilding or resetting them.
    stack.state.faults = {}; mtp.state.faults = {};
    check(restore_shared_prefix_checkpoint(stack, 512, anchor_stack, &mtp, 1, 511, anchor_mtp), "retry after restored failure was refused");
    check(stack.prefix == 512 && mtp.first == 1 && mtp.rows == 511 && stack.state.bytes == anchor_stack && mtp.state.bytes == anchor_mtp, "retry published an inconsistent pair");
}

void rollback_failures() {
    for (bool stack_rollback : {false, true}) for (Fault fault : {Fault::refuse, Fault::exception}) {
        Stack stack; Mtp mtp; seed(stack, mtp, false);
        mtp.state.faults[0] = Fault::refuse;
        (stack_rollback ? stack.state : mtp.state).faults[1] = fault;
        bool fatal = false, continued = false;
        try {
            static_cast<void>(restore_shared_prefix_checkpoint(stack, 512, anchor_stack, &mtp, 1, 511, anchor_mtp));
            continued = true;
        } catch (const SharedPrefixRollbackError&) { fatal = true; }
        check(fatal && !continued, "failed rollback permitted cold continuation");
        check(stack.state.writes == 2 && mtp.state.writes == 2, "rollback failure skipped the other participant");
    }
}

void refusal_and_success() {
    Stack stack; Mtp mtp; seed(stack, mtp, false);
    stack.state.refuse_read = true;
    check(!restore_shared_prefix_checkpoint(stack, 512, anchor_stack, &mtp, 1, 511, anchor_mtp), "failed stack snapshot admitted restore");
    check(!stack.state.writes && !mtp.state.writes, "snapshot failure mutated state");
    stack.state.refuse_read = false; mtp.state.refuse_read = true;
    check(!restore_shared_prefix_checkpoint(stack, 512, anchor_stack, &mtp, 1, 511, anchor_mtp), "failed MTP snapshot admitted restore");
    check(!stack.state.writes && !mtp.state.writes, "MTP snapshot failure mutated stack");
    mtp.state.refuse_read = false;
    check(!restore_shared_prefix_checkpoint(stack, 512, std::span(anchor_stack).first(7), &mtp, 1, 511, anchor_mtp), "short stack payload admitted");
    check(!restore_shared_prefix_checkpoint(stack, 512, anchor_stack, &mtp, 1, 511, std::span(anchor_mtp).first(7)), "short MTP payload admitted");
    check(!stack.state.writes && !mtp.state.writes, "malformed payload mutated state");
    check(restore_shared_prefix_checkpoint(stack, 512, anchor_stack, &mtp, 1, 511, anchor_mtp), "valid pair restore failed");
    check(stack.state.writes == 1 && mtp.state.writes == 1, "successful restore performed rollback");
    check(stack.state.bytes == anchor_stack && mtp.state.bytes == anchor_mtp, "successful restore changed payload bytes");
    check(restore_shared_prefix_checkpoint(stack, 1024, anchor_stack), "stack-only restore failed");
    Mtp* absent = nullptr;
    check(restore_shared_prefix_checkpoint(stack, 2048, anchor_stack, absent), "optional MTP restore failed");
    check(!restore_shared_prefix_checkpoint(stack, 2048, anchor_stack, absent, 1, 511, anchor_mtp), "MTP payload without owner admitted");

}

void split_candidate_lcp() {
    const std::vector<uint32_t> tokens{10, 11, 12, 13, 14, 15};
    const auto candidate = std::span(tokens);
    for (size_t match = 0; match <= tokens.size(); ++match) {
        std::vector<std::vector<uint32_t>> recent{{}, {9, 11}, tokens};
        if (match < tokens.size()) recent.back()[match] = 99;
        recent.emplace_back(tokens.begin(), tokens.begin() + match);
        for (size_t split = 0; split <= tokens.size(); ++split) {
            for (size_t limit = 0; limit <= tokens.size() + 1; ++limit) {
                for (size_t boundary = 0; boundary <= tokens.size() + 1; ++boundary) {
                    const size_t exact = std::min(match, limit);
                    const size_t expected = boundary && exact >= boundary ? exact : 0;
                    check(shared_prefix_best_lcp(recent, candidate.first(split), boundary, limit, candidate.subspan(split)) == expected,
                        "split packet changed the exact common prefix");
                }
            }
        }
    }
}

void sub2k_nax_slice_clamping_and_exact_lcp() {
    std::vector<std::vector<uint32_t>> recent;
    std::vector<uint32_t> p1(1484);
    for (uint32_t i = 0; i < p1.size(); ++i) p1[i] = 1000 + i;
    // Cold first session: no recent prefixes, so wide 2,048-row NAX slice stays unclamped (1,484 rows in one pass).
    check(shared_prefix_best_lcp(recent, p1, 512, 2048) == 0, "cold session reported non-zero LCP");
    check(clamp_chunk_to_shared_prefix_boundary(1484, 0, 0, 512) == 1484, "cold session unnecessarily split sub-2K NAX slice");

    recent.push_back(p1);
    // Repeated identical 1,484-token contract prompt: exact LCP is 1,484, 512-aligned boundary is 1,024.
    const size_t exact_lcp = shared_prefix_best_lcp(recent, p1, 512, 2048);
    check(exact_lcp == 1484, "identical 1,484-token prompt failed to report exact LCP");
    const size_t boundary = (exact_lcp / 512) * 512;
    check(boundary == 1024, "1,484-token LCP boundary was not 1,024");
    check(clamp_chunk_to_shared_prefix_boundary(1484, 0, boundary, 512) == 1024, "wide NAX slice stepped past 1,024 shared-prefix boundary");
    check(clamp_chunk_to_shared_prefix_boundary(460, 1024, boundary, 512) == 460, "tail chunk after 1,024 boundary was altered");

    // Follow-up question sharing the first 1,350 contract tokens out of 1,490 total tokens.
    std::vector<uint32_t> p2 = p1;
    p2.resize(1490, 9999);
    for (size_t i = 1350; i < p2.size(); ++i) p2[i] = uint32_t(50000 + i);
    const size_t partial_lcp = shared_prefix_best_lcp(recent, p2, 512, 2048);
    check(partial_lcp == 1350, "partial contract LCP mismatch");
    check(clamp_chunk_to_shared_prefix_boundary(1490, 0, (partial_lcp / 512) * 512, 512) == 1024, "partial contract failed to clamp at 1,024");

    // Below-512 common prefix must never split a wide NAX slice.
    std::vector<uint32_t> p3 = p1;
    for (size_t i = 400; i < p3.size(); ++i) p3[i] = uint32_t(80000 + i);
    check(shared_prefix_best_lcp(recent, p3, 512, 2048) == 0, "sub-512 prefix should not qualify for shared-prefix capture");
    check(clamp_chunk_to_shared_prefix_boundary(1484, 0, 0, 512) == 1484, "sub-512 prefix altered NAX slice");
}
struct TestAnchor {
    std::vector<uint32_t> tokens;
    uint64_t last_access_tick, bytes;
    uint64_t ram_bytes() const { return bytes; }
};

void short_prompts() {
    using Tokens = std::vector<uint32_t>;
    std::vector<TestAnchor> anchors;
    const auto admit = [&](uint64_t bytes, uint64_t available, uint64_t limit, uint64_t need) {
        return short_prompt_admission(anchors, 512, 6, bytes, available, limit, need);
    };
    check(!admit(0, 60, 5, 6).admit, "small byte cap ignored");
    check(!admit(0, 5, 10, 6).admit, "shared byte cap ignored");
    check(admit(0, 6, 6, 6).admit, "exact fit rejected");
    anchors.push_back({Tokens(512, 4), 1, 40});
    check(!admit(40, 45, 20, 6).admit, "short entry displaced a long prefix");
    check(!admit(40, 60, 20, 6).victim, "spare slot caused eviction");
    for (auto tick : {6u, 7u, 2u, 3u}) anchors.push_back({Tokens(300, 7), tick, 4});
    check(admit(56, 90, 50, 4).victim == 3, "fifth entry did not pick oldest short prefix");
    check(admit(56, 56, 16, 4).victim == 3, "LRU space was not reclaimed");
    check(!admit(56, 56, 16, 5).admit, "over-budget replacement admitted");
    check(!admit(56, 90, 16, 5).admit, "short budget ignored on replacement");
    check(!admit(1, 90, 16, 4).admit, "inconsistent occupancy admitted");
    Tokens next(300, 7);
    check(short_prompt_split(anchors, next, 512) == 0, "exact retry split");
    next[167] = 1;
    check(short_prompt_split(anchors, next, 512) == 160, "shared stem not aligned");
    next[127] = 1;
    check(short_prompt_split(anchors, next, 512) == 0, "common greeting forced a split");
    next.assign(136, 7);
    next.back() = 3;
    check(short_prompt_split(anchors, next, 512) == 128, "eight-token tail missed");
    next.erase(next.begin());
    check(short_prompt_split(anchors, next, 512) == 0, "small tail forced a split");
    next.assign(512, 7);
    check(short_prompt_split(anchors, next, 512) == 0, "long prompt split by short policy");
    next.assign(200, 4); next.back() = 1;
    check(short_prompt_split(anchors, next, 512) == 0, "long anchor trained short split");
}

}

int main() {
    try {
        for (bool empty : {false, true}) for (bool fail_stack : {false, true}) for (Fault fault : {Fault::refuse, Fault::exception}) failed_restore(empty, fail_stack, fault);
        resident_lifetime(); rollback_failures(); refusal_and_success(); split_candidate_lcp(); sub2k_nax_slice_clamping_and_exact_lcp(); short_prompts();
        std::cout << "Shared-prefix production transaction checks=" << checks << "; fault-injected checkpoint interfaces, no GPU state qualification\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
