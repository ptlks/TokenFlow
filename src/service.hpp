#pragma once
#include "scheduler.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

namespace flow {
inline double now_ms() {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Job {
    Id id{};
    int limit{};
    std::string prompt;
    std::atomic_bool cancelled{};
    double arrival{};
    std::function<void(int, std::string, bool)> send;
};

struct Channel {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::shared_ptr<Job>> inbox;
    std::atomic_int outstanding{}, active{}, reserved{}, completed{}, cancelled{}, rejected{},
                    peak{}, steps{}, tokens{}, bypasses{}, opportunities{}, blocked{}, calibrated{};
    std::atomic_bool stop{};
    std::atomic<double> margin{0.2};
};
void serve(Channel& channel, unsigned short port, std::function<void()> engine);
}
