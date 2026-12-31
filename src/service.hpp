#pragma once
#include "scheduler.hpp"
#include "admission.hpp"
#include "prefix_defer.hpp"
#include "prefix_pool.hpp"
#include "telemetry.hpp"
#include "write_window.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace flow {
inline double now_ms() {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Job {
    Id id{};
    int limit{};
    bool include_usage{};
    std::string cache_key;
    std::vector<std::string> turns; // user, assistant, ..., user
    std::atomic_bool cancelled{};
    double arrival{};
    std::function<void(int, std::string, bool)> send;
};

struct Channel {
    int budget = 8192;
    int slots = 4, engine_slots = 4, batch_size = 256;
    int step_tokens = 0, chunk_tokens = 64;
    int prefix_limit = 0, prefix_slots = 4, prefix_alignment = 1;
    EvictPolicy prefix_evict = EvictPolicy::lru;
    bool prefix_generated = false;
    int prefix_defer_ms = 0;
    bool prefix_defer_v2 = false;
    std::atomic_int prefix_deferred{}, prefix_defer_active{}, prefix_defer_timeout{},
                    prefix_defer_completed{}, prefix_defer_hits{}, prefix_defer_cancelled{},
                    prefix_defer_over_cap{}, prefix_defer_low_gain{}, prefix_defer_revised{};
    std::atomic_int peak_step_tokens{};
    std::atomic<std::uint64_t> prefill_tokens{}, decode_tokens{};
    bool profile = false, request_timing = false;
    std::string prefill_test;
    std::string policy;
    Admission admission;
    double started = now_ms();
    Telemetry telemetry;
    WriteStats output;
    std::atomic_int reorders{};
    std::atomic_int queue_full{}, queue_expired{}, queue_predicted{};
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::shared_ptr<Job>> inbox;
    std::atomic_int outstanding{}, completed{}, cancelled{}, rejected{},
                    steps{}, tokens{}, bypasses{}, opportunities{}, blocked{}, calibrated{};
    std::atomic_bool stop{};
    std::atomic<double> margin{0.2};

    void request_stop() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        ready.notify_all();
    }

    void cancel_unfinished(Job& job) {
        job.cancelled = true;
        ++cancelled;
        --outstanding;
    }

    void cancel_inbox() {
        std::lock_guard lock(mutex);
        for (auto& job : inbox) cancel_unfinished(*job);
        inbox.clear();
    }
};

// One instance per request. Upgrading a live wait changes its budget but
// has no active-state edge, so it cannot count as a second deferral.
struct PrefixAccounting {
    bool active{}, over_cap{}, low_gain{};
    void observe(Channel& bus, const PrefixWait& wait) {
        if (wait.reason==DeferReason::over_cap && !over_cap) {
            ++bus.prefix_defer_over_cap;
            over_cap=true;
        }
        if (wait.reason==DeferReason::low_gain && !low_gain) {
            ++bus.prefix_defer_low_gain;
            low_gain=true;
        }
        if (active==wait.active()) return;
        active=wait.active();
        if (active) {
            ++bus.prefix_deferred;
            ++bus.prefix_defer_active;
        } else {
            --bus.prefix_defer_active;
            switch (wait.reason) {
                case DeferReason::timeout: ++bus.prefix_defer_timeout; break;
                case DeferReason::completed: ++bus.prefix_defer_completed; break;
                case DeferReason::cancelled: ++bus.prefix_defer_cancelled; break;
                case DeferReason::revised: ++bus.prefix_defer_revised; break;
                default: break;
            }
        }
    }
};

// Shutdown never transfers KV to another request. A failed backend release
// must not prevent the remaining slots and counters from being settled.
inline void cancel_requests(Channel& bus, Scheduler& scheduler, auto& requests,
                            auto&& release_slot, std::exception_ptr& failure) {
    const double now = now_ms();
    for (auto& [id,state] : requests) {
        release_prefix_wait(state.prefix_wait,DeferReason::cancelled,now);
        state.prefix_accounting.observe(bus,state.prefix_wait);
        scheduler.remove(id);
        if (state.slot >= 0) {
            try { release_slot(state.slot); }
            catch (...) { if (!failure) failure = std::current_exception(); }
        }
        bus.cancel_unfinished(*state.job);
    }
    requests.clear();
}
void serve(Channel& channel, unsigned short port, std::function<void()> engine);
}
