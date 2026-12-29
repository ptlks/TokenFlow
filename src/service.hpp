#pragma once
#include "scheduler.hpp"
#include "admission.hpp"
#include "telemetry.hpp"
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
    std::vector<std::string> turns; // user, assistant, ..., user
    std::atomic_bool cancelled{};
    double arrival{};
    std::function<void(int, std::string, bool)> send;
};

struct Channel {
    int budget = 8192;
    std::string policy;
    Admission admission;
    const double started = now_ms();
    Telemetry telemetry;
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
