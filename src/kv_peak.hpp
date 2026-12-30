#pragma once

#include "scheduler.hpp"
#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>

namespace flow {
// One round feeds up to 64 prompt tokens, or one decode token, per active
// sequence. The final prompt chunk produces the first sample. Charge it too,
// so an isolated request still reserves exactly prompt + output limit.
inline constexpr int prompt_chunk = 64;

inline int prefill_rounds(const Request& r) {
    return (r.prompt + prompt_chunk - 1) / prompt_chunk;
}

inline int last_round(const Request& r) {
    return prefill_rounds(r) + r.limit - 1;
}

inline int kv_positions(const Request& r, int round) {
    return std::min(prompt_chunk * round, r.prompt) + std::max(0, round - prefill_rounds(r));
}

inline int kv_bound(const Request& r, int ahead) {
    const int round = r.progress + ahead;
    if (round > last_round(r)) return 0;
    return kv_positions(r,round) + (round >= prefill_rounds(r));
}

// Until a sequence must retire, the combined bound is nondecreasing. Its
// maximum occurs at one of at most four last rounds, even if some end together.
// Early EOS or cancellation can only lower the live positions at a fixed round.
class KvPeak {
    std::array<const Request*, 4> rows{};
    int size = 0;
public:
    void add(const Request& r) {
        if (size == int(rows.size())) throw std::logic_error("too many KV sequences");
        rows[size++] = &r;
    }

    int positions() const {
        int peak = 0;
        for (int i=0; i<size; ++i) {
            const int horizon = last_round(*rows[i]) - rows[i]->progress;
            if (horizon <= 0) throw std::logic_error("completed sequence still active");
            int total = 0;
            for (int j=0; j<size; ++j) total += kv_bound(*rows[j],horizon);
            peak = std::max(peak,total);
        }
        return peak;
    }
};

inline int kv_peak(std::span<const Request> live, const Request* next = nullptr,
                   const Request* protected_job = nullptr) {
    KvPeak batch;
    for (const auto& r : live) batch.add(r);
    if (next) batch.add(*next);
    if (protected_job) batch.add(*protected_job);
    return batch.positions();
}
}
