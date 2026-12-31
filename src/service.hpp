#pragma once
#include "scheduler.hpp"
#include "admission.hpp"
#include "telemetry.hpp"
#include "write_window.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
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
    int prefix_defer_ms = 0;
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
};
void serve(Channel& channel, unsigned short port, std::function<void()> engine);
}
