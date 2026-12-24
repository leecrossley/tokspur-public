#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace tokspur {

// Only the worker which owns the QSA allocation may mint these references.
// Token equality alone is insufficient: different chunk boundaries can round
// differently. A retired epoch can never be restored into a new allocation.
struct ResidentRows {
    uint64_t epoch = 0, parked = 0, restored = 0;
    uint32_t rows = 0;

    static uint32_t boundary(size_t length, bool metal4) {
        if (length <= (metal4 ? 4096u : 12288u)) return 0;
        return uint32_t((length - 1) / 2048 * 2048);
    }
    // A RAM hit can resume at or beyond the planned boundary. In live
    // mode the next chunk can end *after* the fork point, in a private
    // question or assistant header. Never promote that tail to a root.
    static bool reached(uint32_t planned, uint32_t position, bool live) {
        return planned && (live ? position == planned : position >= planned);
    }
    // A short final question can begin on the previous page. Keep its
    // predecessor as well, without splitting a chunk or moving the best
    // checkpoint for a sibling that shares the whole page.
    static uint32_t predecessor(size_t length, uint32_t boundary) {
        if (boundary < 16384 || length <= boundary || length - boundary > 512) return 0;
        return boundary - 2048;
    }
    // A recurrent checkpoint cannot be cut retroactively. Once a sibling
    // reveals the exact fork, stop the next prefill there and seal it.
    // Leave at least one token to compute logits on the private branch.
    static uint32_t fork(std::span<const uint32_t> a, std::span<const uint32_t> b, bool metal4) {
        const auto n = std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin();
        return n >= (metal4 ? 4096 : 12288) && size_t(n) < a.size() ? uint32_t(n) : 0;
    }
    static size_t limit(size_t start, size_t count, uint32_t fork_at) {
        return start < fork_at ? std::min(count, fork_at - start) : count;
    }
    void begin(uint32_t n) {
        if (!n || rows || epoch == UINT64_MAX) throw std::logic_error("invalid resident prefix transition");
        ++epoch;
        rows = n;
    }
    // Grow the same immutable branch without invalidating shorter ancestors.
    // Before growing a second time the owner must prune any cut-back handles.
    void extend(uint32_t n) {
        if (!rows) return begin(n);
        if (n <= rows) throw std::logic_error("invalid resident extension");
        rows = n;
    }
    void rewind(uint32_t n) {
        if (n > rows) throw std::logic_error("invalid resident rewind");
        rows = n;
    }
    template<class T> void tag(T& item, uint32_t size) const {
        if (rows > size) throw std::logic_error("resident rows exceed snapshot");
        item.lineage = rows ? epoch : 0;
        item.resident = rows;
    }
    template<class T> bool valid(const T& item, uint32_t size) const {
        if (!item.resident) return !item.lineage;
        return item.lineage == epoch && item.resident <= rows && item.resident <= size;
    }
    template<class T> void retire(std::vector<T>& entries, uint64_t& bytes, uint32_t keep = 0) const {
        std::erase_if(entries, [&](const T& item) {
            if (item.resident <= keep) return false;
            bytes -= item.ram_bytes();
            return true;
        });
    }
    void clear() { rows = 0; }
};

// A family borrows the same physical rows until its last child drains.
// The parent owns its checkpoint independently. A slot can borrow at most
// once, and an old release must never retire a new family on the same bank.
struct ResidentFamily {
    ResidentRows root{};
    uint32_t borrowers = 0;
    uint64_t acquire(uint32_t slot, uint32_t cut) {
        if (slot >= 8 || !cut || (borrowers & (1u << slot)) || (borrowers && cut != root.rows))
            throw std::logic_error("invalid resident borrower");
        if (!borrowers) root.begin(cut);
        borrowers |= 1u << slot;
        return root.epoch;
    }
    bool owns(uint32_t slot, uint64_t epoch) const {
        return slot < 8 && (borrowers & (1u << slot)) && epoch == root.epoch;
    }
    void release(uint32_t slot, uint64_t epoch) {
        if (!owns(slot, epoch)) throw std::logic_error("stale resident borrower");
        borrowers &= ~(1u << slot);
        if (!borrowers) root.clear();
    }
};

// The disk codec always uses a complete prefix. Only the RAM restore
// transaction uses this view, and abbreviated restores start from reset.
template<class Stack> struct ResidentCheckpointView {
    Stack& stack;
    uint32_t resident;
    uint32_t position() const { return stack.position(); }
    uint64_t ssd_checkpoint_payload_bytes(uint32_t n) const {
        return stack.ssd_checkpoint_payload_bytes(n, resident);
    }
    bool read_ssd_checkpoint_span(uint64_t offset, std::span<std::byte> bytes) const {
        return !resident && stack.read_ssd_checkpoint_span(offset, bytes);
    }
    bool write_ssd_checkpoint_span(uint32_t n, uint64_t offset, std::span<const std::byte> bytes) {
        return (!resident || (!stack.position() && !offset)) &&
            stack.write_ssd_checkpoint_span(n, offset, bytes, resident);
    }
    void reset() { stack.reset(); }
};

} // namespace tokspur
