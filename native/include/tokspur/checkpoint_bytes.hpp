#pragma once

#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <utility>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#endif

namespace tokspur {

// The heap can retain evicted snapshots even after the cache releases
// them. Give large Apple payloads their own mappings and unmap on eviction.
class CheckpointBytes {
    struct Release {
        size_t mapped_bytes;
        void operator()(std::byte* data) const noexcept {
#ifdef __APPLE__
            if (mapped_bytes) {
                if (munmap(data, mapped_bytes) != 0) std::terminate();
                return;
            }
#endif
            delete[] data;
        }
    };
    using Storage = std::unique_ptr<std::byte[], Release>;
    static Storage acquire(size_t size) {
#ifdef __APPLE__
        if (size >= (64ull << 20)) {
            auto* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (ptr != MAP_FAILED) return Storage(static_cast<std::byte*>(ptr), Release{size});
            // A failed mapping can still use the existing heap allocation path.
        }
#endif
        return Storage(new std::byte[size], Release{0});
    }
    Storage storage_{nullptr, Release{0}};
    size_t size_ = 0;

public:
    CheckpointBytes() = default;
    CheckpointBytes(CheckpointBytes&& other) noexcept
        : storage_(std::move(other.storage_)), size_(std::exchange(other.size_, 0)) {}
    CheckpointBytes& operator=(CheckpointBytes&& other) noexcept {
        if (this != &other) {
            storage_ = std::move(other.storage_);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }
    void allocate(size_t size) {
        auto storage = acquire(size);
        // Prepare disjoint ranges in parallel, then copy GPU state on its owner thread.
#ifdef __APPLE__
        if (size >= (64ull << 20)) {
            const size_t parts = size >= (256ull << 20) ? 4 : 2;
            struct Work { std::byte* data; size_t length, stride, parts; };
            Work work{storage.get(), size, size / parts, parts};
            const auto queue = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
            dispatch_apply_f(parts, queue, &work, [](void* context, size_t i) {
                const auto& w = *static_cast<const Work*>(context);
                const auto offset = i * w.stride;
                const auto count = i + 1 == w.parts ? w.length - offset : w.stride;
                std::memset(w.data + offset, 0, count);
            });
        } else
#endif
        {
            std::memset(storage.get(), 0, size);
        }
        storage_ = std::move(storage);
        size_ = size;
    }
    [[nodiscard]] size_t size() const { return size_; }
    [[nodiscard]] std::span<std::byte> view() { return {storage_.get(), size_}; }
    [[nodiscard]] std::span<const std::byte> view() const { return {storage_.get(), size_}; }
};

} // namespace tokspur
