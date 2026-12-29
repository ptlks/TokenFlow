// Cost of a single projected_wait call, including the scheduler copy.
// Build in Release. Fixtures and remaining times are prepared before timing.
#include "admission.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace flow;
using Clock = std::chrono::steady_clock;

namespace {
constexpr double now = 1200;
constexpr int slots = 4;
constexpr int fixtures = 256;
constexpr int rounds = 20;

struct Sample {
    Scheduler scheduler;
    std::map<Id,double> remaining;
    Request candidate;
};

Sample prepare(Policy policy, int depth, std::mt19937& rng) {
    Sample s{Scheduler({8192,slots,policy}),{},{}};
    auto job = [&](Id id, double arrival) {
        constexpr std::array<int,3> lengths{32,96,256};
        int prompt = 8 + int(rng()%248);
        int limit = lengths[rng()%lengths.size()];
        return Request{id,prompt,limit,arrival,20.0+limit*12,0,0};
    };
    for (int i=1;i<=slots;++i) {
        auto req = job(i,0);
        s.scheduler.submit(req);
        s.remaining[i] = 1 + rng()%int(req.estimate);
    }
    s.scheduler.step(0);
    if (s.scheduler.active().size()!=slots) throw std::logic_error("unexpected fixture");
    for (int i=0;i<depth;++i) s.scheduler.submit(job(i+slots+1,now-30*(depth-i)));
    s.candidate = job(depth+slots+1,now);
    return s;
}

void measure(Policy policy, int depth) {
    Admission gate{Gate::predict,2000};
    std::mt19937 rng(20261228);
    std::vector<Sample> samples;
    for (int i=0;i<fixtures;++i) samples.push_back(prepare(policy,depth,rng));
    std::vector<double> us;
    us.reserve(rounds*fixtures);
    double total = 0;
    for (int r=-1;r<rounds;++r) {
        for (const auto& s : samples) {
            auto start = Clock::now();
            double prediction = gate.projected_wait(s.scheduler,s.candidate,now,s.remaining);
            auto end = Clock::now();
            if (r<0) continue;
            total += prediction;
            us.push_back(std::chrono::duration<double,std::micro>(end-start).count());
        }
    }
    std::ranges::sort(us);
    auto p = [&](double q) {
        double pos = q*(us.size()-1);
        return std::lerp(us[std::size_t(pos)],us[std::size_t(std::ceil(pos))],pos-std::floor(pos));
    };
    std::cout << (policy==Policy::fcfs ? "fcfs":"adaptive") << ',' << depth << ','
              << us.size() << ',' << p(.5) << ',' << p(.95) << ',' << p(.99) << ','
              << total/us.size() << '\n';
}
}

int main() {
    std::cout << "policy,waiting_before,calls,p50_us,p95_us,p99_us,mean_estimated_wait_ms\n"
              << std::fixed << std::setprecision(3);
    for (int depth : {0,4,12,27})
        for (auto policy : {Policy::fcfs, Policy::adaptive}) measure(policy,depth);
}
