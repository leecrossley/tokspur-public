#include "tokspur/resident_rows.hpp"
#include "tokspur/checkpoint_bytes.hpp"
#include "tokspur/shared_prefix_restore.hpp"
#include "tokspur/prefill_partition.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <vector>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <string>

using namespace tokspur;

namespace {
unsigned checks = 0;
void check(bool value, const char* why) { ++checks; if (!value) throw std::runtime_error(why); }

void checkpoint_bytes() {
    constexpr size_t large = 64u << 20;
    CheckpointBytes image;
    for (const size_t n : std::array<size_t, 6>{0, 17, large - 1, large, large + 1, (256u << 20) + 3}) {
        image.allocate(n);
        auto data = image.view();
        check(data.size() == n && std::all_of(data.begin(), data.end(), [](auto b) { return b == std::byte{}; }),
              "incomplete checkpoint initialisation");
        if (n) data.back() = std::byte{37};
        CheckpointBytes moved(std::move(image));
        check(image.view().empty() && moved.view().data() == data.data(), "checkpoint moved by copy");
        image.allocate(17);
        image = std::move(moved);
        check(moved.view().empty() && image.size() == n && (!n || std::as_const(image).view().back() == std::byte{37}),
              "checkpoint lost its tail");
    }

    // Evicting an anchor move-assigns its successor over a populated slot.
    std::vector<CheckpointBytes> slots(3);
    slots[0].allocate(large + 7);
    slots[1].allocate(23);
    slots[2].allocate(large);
    slots[1].view().front() = std::byte{12};
    slots[2].view().back() = std::byte{93};
#ifdef __APPLE__
    const auto tail = reinterpret_cast<mach_vm_address_t>(slots[0].view().data() + large);
    const auto read_tail = [tail] {
        std::byte byte{};
        mach_vm_size_t copied{};
        return mach_vm_read_overwrite(mach_task_self(), tail, 1, reinterpret_cast<mach_vm_address_t>(&byte), &copied);
    };
    check(read_tail() == KERN_SUCCESS, "missing partial page");
#endif
    slots.erase(slots.begin());
#ifdef __APPLE__
    check(read_tail() == KERN_INVALID_ADDRESS, "evicted mapping still present");
#endif
    check(slots[0].size() == 23 && slots[0].view().front() == std::byte{12}, "heap successor lost");
    check(slots[1].size() == large && slots[1].view().back() == std::byte{93}, "mapped successor lost");
}

void private_suffix_isolation() {
    const auto identity = [](size_t rows) { return rows; };
    // Flash-Next processes 4K rows and accepts 8K logical packets. The
    // last page used by two questions must finish in its own dispatch.
    for (const bool async : {false, true}) {
        const PrefillPartition grid{4096, 512, false, async, true};
        for (const size_t cut : {2048u, 8704u, 25600u}) {
            const auto base = cut / grid.cap * grid.cap;
            for (size_t suffix = 64; suffix < grid.page + 64; ++suffix) {
                const auto end = cut + suffix;
                const auto point = first_prompt_boundary(end, grid.page, 0, [](size_t) { return true; });
                check(point == cut, "unexpected first reusable page");
                const auto parent = grid.rows(base, end - base, point, 0, 0, false, identity);
                const auto recompute = grid.rows(base, end - base, 0, cut, 0, false, identity);
                check(parent == cut - base && parent == recompute, "private rows entered prefix dispatch");
                check(grid.rows(cut, suffix, 0, cut, 0, false, identity) == suffix,
                      "restored question partition changed");
            }
        }
        check(grid.rows(10240, 2070, 11776, 10240, 0, false, identity) == 1536,
              "PLE alignment lost a checkpoint before the final packet");
        check(grid.rows(8192, 689, 0, 0, 0, false, identity) == 689, "uncached packet split");
    }
}

void first_checkpoint() {
    ResidentFamily family;
    const auto first = family.acquire(1, 37);
    check(first && family.acquire(3, 37) == first && family.root.rows == 37, "live sibling split its root");
    const auto refuse = [&](auto fn) {
        try { fn(); } catch (const std::logic_error&) { ++checks; return; }
        check(false, "invalid live root reference accepted");
    };
    refuse([&]{ family.acquire(3, 37); });
    refuse([&]{ family.acquire(2, 38); });
    refuse([&]{ family.acquire(8, 37); });
    refuse([&]{ family.release(0, first); });
    family.release(3, first);
    check(family.owns(1, first) && family.root.rows == 37, "released a sibling's root");
    family.release(1, first);
    check(!family.root.rows && !family.borrowers, "pinned a drained root");
    const auto second = family.acquire(1, 37);
    refuse([&]{ family.release(1, first); });
    check(second != first && family.owns(1, second), "stale release reached a new family");
    family.release(1, second);
    const auto unlimited = [](size_t length, size_t page) {
        return tokspur::first_prompt_boundary(length, page, 0, [](size_t) { return true; });
    };
    check(!unlimited(512, 0) && !unlimited(2048, 2048), "no private tail");
    check(!unlimited(2048 + 63, 512), "insufficient private tail");
    check(unlimited(2048 + 64, 512) == 2048, "first checkpoint skipped");
    check(unlimited(25700, 512) == 25600, "wide final chunk");
    check(!ResidentRows::reached(0, 0, true), "disabled root");
    check(!ResidentRows::reached(4096, 3584, true), "early root");
    check(ResidentRows::reached(4096, 4096, true), "missed exact live root");
    check(!ResidentRows::reached(4096, 4164, true), "restored root grew into private tail");
    check(ResidentRows::reached(4096, 4164, false), "ordinary root behaviour changed");
    for (const bool metal4 : {true, false}) {
        const size_t end = metal4 ? 4096u : 12288u;
        for (const size_t length : std::array<size_t, 6>{2111, 2112, 2281, 2292, end, end + 1}) {
            const auto root = ResidentRows::boundary(length, metal4);
            const auto page = first_prompt_boundary(length, 512, root, [&](size_t) {
                check(!root, "resident root charged twice");
                return true;
            });
            if (length == end + 1) check(root == end && !page, "resident root duplicated");
            else if (length < 2112) check(!root && !page, "short suffix exposed");
            else check(!root && page >= 2048 && page + 64 <= length, "missing shared page");
        }
    }
    for (size_t step : {2048u, 4096u}) {
        check(unlimited(25700, step) == 24576, "checkpoint beyond first packet");
        check(unlimited(8192, step) == 8192 - step, "exact chunk needs a private tail");
    }
    for (size_t page : {512u, 2048u, 4096u}) {
        for (size_t cap : {0u, 2047u, 2048u, 4096u, 40959u, 40960u, 59400u, 65536u}) {
            size_t probes = 0;
            auto point = tokspur::first_prompt_boundary(59874, page, 0, [&](size_t n) {
                ++probes;
                check(n % page == 0 && n >= 2048 && n <= 59874 - 64, "invalid probe");
                return n <= cap;
            });
            const size_t expected = std::min<size_t>(cap, 59874 - 64) / page * page;
            check(point == (expected >= 2048 ? expected : 0), "checkpoint ignored budget");
            check(probes <= 8, "excessive checkpoint probes");
        }
    }
}

void live_partitions() {
    const PrefillPartition grid{4096, 512, true, true, true};
    LivePrefillPlan a, b;
    const auto sizes = [&](size_t length, std::initializer_list<size_t> expected) {
        const auto checkpoint = first_prompt_boundary(length, 512, 0, [](size_t) { return true; });
        a.prepare(grid, length, 8192, checkpoint);
        check(a.chunks().size() == expected.size(), "wrong chunk count");
        size_t i = 0;
        for (const auto n : expected) check(a.chunks()[i++].rows == n, "changed arithmetic partition");
    };
    sizes(513, {511, 2});
    sizes(2049, {2049});
    sizes(2290, {2048, 242});
    sizes(4097, {3584, 511, 2});
    sizes(8192, {4096, 3584, 512});
    sizes(8195, {4096, 3584, 512, 3});
    for (const bool fused : {false, true}) {
        const PrefillPartition variant{4096, 512, fused, true, true};
        for (size_t length = 1; length <= 32766; ++length) {
            const auto checkpoint = first_prompt_boundary(length, 512, 0, [](size_t n) { return n <= 12288; });
            a.prepare(variant, length, 8192, checkpoint);
            size_t pos = 0;
            bool captured = !checkpoint;
            for (const auto& chunk : a.chunks()) {
                const size_t packet = std::min(length - pos, 8192 - pos % 8192);
                check(chunk.rows && chunk.rows <= std::min<size_t>(4096, packet), "invalid physical slice");
                check(chunk.remaining_after == packet - chunk.rows, "lost logical packet remainder");
                pos += chunk.rows;
                captured |= pos == checkpoint;
            }
            check(pos == length && captured, "incomplete prefill plan");
        }
    }

    auto rejects = [&](auto operation) {
        try { operation(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted a malformed live prefill");
    };
    rejects([&] { a.prepare(grid, 0, 8192, 0); });
    rejects([&] { a.prepare(grid, 32767, 8192, 0); });
    rejects([&] { a.prepare(grid, 513, 0, 0); });
    rejects([&] { a.prepare(grid, 513, 8192, 513); });
    std::vector<uint32_t> ids(8195, 7);
    std::span<const uint32_t> full(ids);
    sizes(ids.size(), {4096, 3584, 512, 3});
    b.prepare(grid, 513, 8192, 0);
    check(a.consume(987, true, false, full.first(4096), full).remaining_after == 4096, "wrong DFlash debt");
    check(b.consume(0, true, false, full.first(511), full.first(513)).rows == 511, "other slot changed");
    const auto next = full.subspan(4096, 3584);
    rejects([&] { (void)a.consume(4095, false, false, next, {}); });
    rejects([&] { (void)a.consume(4096, true, false, next, {}); });
    rejects([&] { (void)a.consume(4096, false, true, next, {}); });
    rejects([&] { (void)a.consume(4096, false, false, next.first(512), {}); });
    ids[4200] = 8;
    rejects([&] { (void)a.consume(4096, false, false, next, {}); });
    ids[4200] = 7;
    check(a.consume(4096, false, false, next, {}).remaining_after == 512, "middle packet");
    check(a.consume(7680, false, false, full.subspan(7680, 512), {}).remaining_after == 0, "packet end");
    check(a.consume(8192, false, true, full.last(3), {}).rows == 3 && !a.pending(), "lost final header");
    rejects([&] { (void)a.consume(8192, false, true, full.last(3), {}); });
    b.prepare(grid, 17, 8192, 0); // cancel the other request after its first chunk
    check(b.consume(511, true, true, full.first(17), {}).rows == 17 && !b.pending(), "fresh reset lost");

    // An unrelated cold input fits one pass. The changed question follows
    // the serial prefix clamp even if there is no actual cache hit.
    std::vector<uint32_t> prompt(2048, 17);
    const auto earlier = prompt;
    prompt[2020] = 13;
    const auto lcp = shared_prefix_best_lcp(std::array{earlier}, prompt, 512, 32768);
    check(lcp == 2020, "wrong shared prompt boundary");
    a.prepare_prompt(grid, prompt, 8192, 0, lcp, false, false);
    b.prepare_prompt(grid, earlier, 8192, 0, 0, true, false);
    check(!a.restored() && a.chunks().size() == 2 && a.chunks()[0].rows == 1536 &&
          a.chunks()[1].rows == 512, "changed question lost the serial LCP clamp");
    check(b.chunks().size() == 1 && b.chunks()[0].rows == 2048, "cold prompt split unconditionally");
    const auto page = std::span(prompt).first(1536);
    rejects([&] { (void)a.consume(0, true, false, page, earlier); });
    rejects([&] { (void)a.consume(0, true, false, page, prompt, true); });
    check(a.consume(0, true, false, page, prompt).remaining_after == 512, "wrong changed-question debt");
    rejects([&] { (void)b.consume(0, true, true, earlier, {}); });
    check(b.consume(0, true, true, earlier, {}, true).rows == 2048, "lost retained cut");
    check(a.consume(1536, false, true, std::span(prompt).last(512), {}).remaining_after == 0,
          "changed question did not finish");
    rejects([&] { a.prepare_prompt(grid, prompt, 8192, 0, 2048, true, true); });
    rejects([&] { a.prepare_prompt(grid, prompt, 1024, 0, 2048, false, true); });
    rejects([&] { a.prepare_prompt(grid, prompt, 8192, 0, 2049, false, false); });
    a.prepare_prompt(grid, prompt, 8192, 0, lcp, false, true);
    check(a.restored() && a.chunks().size() == 1, "whole repeat split");
    rejects([&] { (void)a.consume(2240, true, true, earlier, {}); });
    rejects([&] { (void)a.consume(2240, true, true, prompt, {}, true); });
    check(a.consume(2240, true, true, prompt, {}).rows == 2048 && !a.pending(),
          "exact reset rejected after consuming an unrelated response");
    rejects([&] { (void)a.consume(2048, true, true, prompt, {}); });
    a.prepare_prompt(grid, earlier, 8192, 0, 0, false, false);
    check(!a.restored(), "replaced plan retained a stale hit");

    // A partial restore consumes a single packet of original IDs. An
    // incompatible reduction grid must leave the cold plan untouched.
    for (size_t length : {2291u, 4095u, 4096u, 4097u, 8192u, 8195u}) {
        const auto cut = first_prompt_boundary(length, 512, 0, [](size_t) { return true; });
        const std::vector<uint32_t> input(length, 73);
        const std::span<const uint32_t> all(input);
        a.prepare_prompt(grid, input, 8192, cut, 0, false, false);
        const auto saved = a.page_widths(cut);
        check(saved.has_value() && !a.page_widths(cut + 1), "missing natural document grid");
        b.prepare_prompt(grid, input, 8192, cut, length - 40, false, false);
        auto wrong = *saved;
        ++wrong[0];
        check(!b.restore_page(cut, wrong) && b.page_widths(cut) == saved,
              "changed reduction order accepted or cold plan damaged");
        check(b.restore_page(cut, *saved) && !b.restored(), "expected partial restore");
        check(b.consume(172, true, false, all.first(cut), all).remaining_after ==
              std::min<size_t>(length, 8192) - cut, "lost packet offset on restore");
        check(!b.restore_page(cut, *saved), "restored twice during prefill");
        size_t pos = 0;
        for (const auto& chunk : a.chunks()) {
            if (pos >= cut) {
                const auto next = b.consume(pos, false, pos + chunk.rows == length,
                                            all.subspan(pos, chunk.rows), {});
                check(next.rows == chunk.rows && next.remaining_after == chunk.remaining_after,
                      "restored suffix grid differs from cold replay");
            }
            pos += chunk.rows;
        }
        check(!b.pending(), "restored suffix incomplete");
        b.prepare_prompt(grid, input, 8192, cut, 0, true, false);
        check(!b.restore_page(cut, *saved), "restored a retained prompt");
        b.prepare_child(grid, all.first(42), input, 8192, cut);
        check(!b.restore_page(cut, *saved), "restored a child");
        b.prepare_prompt(grid, input, 1024, cut, 0, false, false);
        check(!b.page_widths(cut), "restore crossed the first logical packet");
    }
}

void live_child_partitions() {
    const PrefillPartition grid{4096, 512, true, true, true};
    const auto rejects = [](auto operation) {
        try { operation(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted a malformed live child");
    };
    // A cut one token before a packet boundary starts a fresh suffix
    // packet. The 512-aligned checkpoint is still measured from row zero.
    constexpr size_t cut = 8191, packet = 8192;
    std::vector<uint32_t> ids(cut + packet + 3);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t(i);
    const std::span<const uint32_t> full(ids);
    const auto prefix = full.first(cut);
    const auto suffix = full.subspan(cut);
    const auto checkpoint = first_prompt_boundary(ids.size(), 512, 0, [](size_t) { return true; });
    LivePrefillPlan child;
    child.prepare_child(grid, prefix, ids, packet, checkpoint);
    check(child.inherited() == cut && child.length() == ids.size() && !child.restored(),
          "child plan lost its absolute base");
    const std::array<LivePrefillChunk, 4> expected{{{4096, 4096}, {3585, 511}, {511, 0}, {3, 0}}};
    check(child.chunks().size() == expected.size(), "child packet starts before or after cut");
    size_t pos = cut;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto chunk = child.chunks()[i];
        const bool final = i + 1 == expected.size();
        check(chunk.rows == expected[i].rows && chunk.remaining_after == expected[i].remaining_after,
              "child lost absolute checkpoint or suffix packet remainder");
        const auto input = full.subspan(pos, chunk.rows);
        rejects([&] { (void)child.consume(pos, true, final, input, final ? std::span<const uint32_t>{} : full); });
        rejects([&] { (void)child.consume(pos - 1, false, final, input, {}); });
        rejects([&] { (void)child.consume(pos, false, !final, input, {}); });
        rejects([&] { (void)child.consume(pos, false, final, input, full); });
        rejects([&] { (void)child.consume(pos, false, final, input, {}, true); });
        rejects([&] { (void)child.consume(pos, false, final, prefix.first(chunk.rows), {}); });
        ids[pos] ^= 1;
        rejects([&] { (void)child.consume(pos, false, final, input, {}); });
        ids[pos] ^= 1;
        check(child.consume(pos, false, final, input, {}).rows == chunk.rows, "valid child chunk rejected");
        pos += chunk.rows;
    }
    check(!child.pending() && pos == ids.size() && pos - child.inherited() == suffix.size(),
          "child replayed inherited IDs or skipped suffix rows");
    rejects([&] { (void)child.consume(pos - 3, false, true, suffix.last(3), {}); });

    auto changed = ids;
    ++changed[cut - 1];
    rejects([&] { child.prepare_child(grid, prefix, changed, packet, checkpoint); });
    rejects([&] { child.prepare_child(grid, {}, ids, packet, checkpoint); });
    rejects([&] { child.prepare_child(grid, full, ids, packet, checkpoint); });
    rejects([&] { child.prepare_child(grid, prefix, {1}, packet, 0); });
    rejects([&] { child.prepare_child(grid, prefix, ids, 0, checkpoint); });
    rejects([&] { child.prepare_child(grid, prefix, ids, packet, ids.size()); });
    auto too_long = ids;
    too_long.resize(32767);
    rejects([&] { child.prepare_child(grid, prefix, too_long, packet, checkpoint); });

    // A checkpoint below the cut must not be revisited. At absolute
    // position 3584, the asynchronous PLE path aligns to the next 4K row.
    std::vector<uint32_t> aligned(ids.begin(), ids.begin() + 3584 + 2049);
    child.prepare_child(grid, full.first(3584), aligned, packet, 2048);
    check(child.chunks().size() == 5 && child.chunks()[0].rows == 512 &&
          child.chunks()[3].rows == 511 && child.chunks()[4].rows == 2,
          "child alignment or single-row tail policy changed");

    // Reusing the slot in either direction must clear repeat, retention
    // and inherited state. Even a one-chunk suffix is never a reset.
    const std::vector<uint32_t> short_ids{8, 7, 6, 5};
    const std::span<const uint32_t> short_prompt(short_ids);
    child.prepare_prompt(grid, short_ids, packet, 0, 4, false, true);
    child.prepare_child(grid, short_prompt.first(3), short_ids, packet, 0);
    check(!child.restored() && child.chunks().size() == 1 && child.chunks()[0].rows == 1,
          "child inherited a stale repeat");
    rejects([&] { (void)child.consume(3, true, true, short_prompt.last(1), {}); });
    check(child.consume(3, false, true, short_prompt.last(1), {}).rows == 1, "one-token child rejected");
    child.prepare_prompt(grid, short_ids, packet, 0, 0, true, false);
    check(!child.inherited() && child.consume(4, true, true, short_prompt, {}, true).rows == 4,
          "parent kept a stale child base");
    child.prepare_child(grid, short_prompt.first(1), short_ids, packet, 0);
    rejects([&] { (void)child.consume(1, false, true, short_prompt.last(3), {}, true); });
    check(child.consume(1, false, true, short_prompt.last(3), {}).rows == 3,
          "child kept a stale parent retention request");
}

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
        checkpoint_bytes();
        private_suffix_isolation(); first_checkpoint(); live_partitions(); live_child_partitions();
        resident_lifetime(); rollback_failures(); refusal_and_success(); split_candidate_lcp(); sub2k_nax_slice_clamping_and_exact_lcp(); short_prompts();
        std::cout << "Shared-prefix production transaction checks=" << checks << "; fault-injected checkpoint interfaces, no GPU state qualification\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
