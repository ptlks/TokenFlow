#pragma once
#include "prefix_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <optional>
#include <vector>

namespace flow {
class Telemetry {
public:
    static constexpr int window = 128;
    struct Completion {
        double wait_ms{}, service_ms{};
        std::optional<double> first_token_ms, tpot_ms;
        int skips{};
    };
    struct Load {
        int active{}, reserved{}, positions{};
        int peak{}, peak_reserved{}, peak_positions{};
        PrefixPool::Stats prefixes{};
    };
    struct Snapshot {
        Load load{};
        int count{}, max_skips{};
        int first_token_samples = 0, tpot_samples = 0;
        std::optional<double> wait_p95, service_p95, first_token_p95, tpot_p95;
    };

    void update(int active, int reserved, int positions, PrefixPool::Stats prefixes={}) {
        std::lock_guard guard(mutex);
        load = {active, reserved, positions, std::max(load.peak, active),
                std::max(load.peak_reserved, reserved), std::max(load.peak_positions, positions),prefixes};
    }

    void finish(Completion item) {
        std::lock_guard guard(mutex);
        recent[next] = item;
        next = (next + 1) % window;
        count = std::min(count + 1, window);
    }

    Snapshot snapshot() const {
        Snapshot out;
        std::array<Completion, window> copy;
        {
            std::lock_guard guard(mutex);
            out.load = load;
            out.count = count;
            std::copy_n(recent.begin(), count, copy.begin());
        }
        // The network thread sorts a copy. No sorting or allocation on decode.
        std::vector<double> waits, service, first, tpot;
        for (int i = 0; i < out.count; ++i) {
            const auto& x = copy[i];
            waits.push_back(x.wait_ms);
            service.push_back(x.service_ms);
            if (x.first_token_ms) first.push_back(*x.first_token_ms);
            if (x.tpot_ms) tpot.push_back(*x.tpot_ms);
            out.max_skips = std::max(out.max_skips,x.skips);
        }
        out.wait_p95 = p95(waits);
        out.service_p95 = p95(service);
        out.first_token_samples = static_cast<int>(first.size());
        out.tpot_samples = static_cast<int>(tpot.size());
        out.first_token_p95 = p95(first);
        out.tpot_p95 = p95(tpot);
        return out;
    }

private:
    static std::optional<double> p95(std::vector<double>& values) {
        if (values.empty()) return {};
        std::ranges::sort(values);
        const double at = (values.size()-1) * 0.95;
        const auto lo = static_cast<std::size_t>(at);
        const auto hi = static_cast<std::size_t>(std::ceil(at));
        return std::lerp(values[lo], values[hi], at-lo);
    }
    mutable std::mutex mutex;
    Load load;
    int next{}, count{};
    std::array<Completion, window> recent{};
};
}
