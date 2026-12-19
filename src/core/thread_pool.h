#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace tf {

inline size_t workerCount() {
    unsigned int hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<size_t>(hc) : 4;
}

template <typename Fn>
inline void parallelFor(size_t count, size_t minGrain, Fn&& fn) {
    if (count == 0) return;
    size_t threads = workerCount();
    if (threads <= 1 || count < minGrain * 2) {
        fn(static_cast<size_t>(0), count);
        return;
    }
    size_t numChunks = std::min(threads * 4, (count + minGrain - 1) / minGrain);
    size_t chunkSize = (count + numChunks - 1) / numChunks;
    std::atomic<size_t> nextChunk{0};

    size_t spawnCount = std::min(threads, numChunks);
    std::vector<std::thread> workers;
    workers.reserve(spawnCount - 1);

    auto worker = [&]() {
        while (true) {
            size_t c = nextChunk.fetch_add(1, std::memory_order_relaxed);
            size_t begin = c * chunkSize;
            if (begin >= count) break;
            size_t end = std::min(begin + chunkSize, count);
            fn(begin, end);
        }
    };

    for (size_t t = 1; t < spawnCount; ++t) workers.emplace_back(worker);
    worker();
    for (auto& w : workers) w.join();
}

} // namespace tf
