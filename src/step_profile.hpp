#pragma once
#include "service.hpp"
#include <array>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace flow {
// Diagnostic output goes to a separate numeric stream. The worker measures
// elapsed time; process+sync includes the backend, host calls and CUDA waits.
// CPU time is for the inference thread only, not the I/O thread or GPU.
class StepProfile {
    double origin;
    bool allocation;
    static double cpu_ms() {
        timespec t{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) throw std::runtime_error("thread clock");
        return t.tv_sec*1000.+t.tv_nsec/1e6;
    }
public:
    struct Frame {
        double begin=0, cpu=0, decision=0, chosen=0, process=0, synchronized=0;
        Id low=0, high=0;
        int width=0, prefill=0, decode=0, reserved=0, positions=0;
        std::array<Id,8> ids{};
        std::array<int,8> grants{};
    };
    explicit StepProfile(const Channel& bus) : origin(bus.started), allocation(bus.prefill_test=="allocation") {
        std::cout << std::setprecision(17);
        if (allocation) {
            std::cout << "P4 " << bus.slots << ' ' << bus.engine_slots << ' ' << bus.batch_size
                      << " 2048 " << bus.chunk_tokens << ' ' << bus.step_tokens << '\n';
            return;
        }
        if (!bus.prefill_test.empty()) {
            std::cout << "P3 " << bus.slots << ' ' << bus.engine_slots << ' ' << bus.batch_size
                      << " 2048 " << bus.prefill_test << ' ' << bus.step_tokens << '\n';
            return;
        }
        // slot_report.events matches P1 verbatim and counts every line as a frame.
        // Keep custom settings in a companion header on the diagnostic stream.
        if (!bus.step_tokens && bus.chunk_tokens!=64)
            std::clog << "P1 " << bus.slots << ' ' << bus.engine_slots << ' ' << bus.batch_size
                      << " chunk_tokens=" << bus.chunk_tokens << '\n';
        std::cout << (bus.step_tokens?"P2 ":"P1 ") << bus.slots << ' ' << bus.engine_slots << ' ' << bus.batch_size;
        if (bus.step_tokens) std::cout << ' ' << bus.step_tokens;
        std::cout << '\n';
    }
    void start(Frame& f) const {
        f.cpu=cpu_ms();
        f.begin=now_ms();
    }
    void emit(const Frame& f) const {
        const double end=now_ms();
        const double work=cpu_ms()-f.cpu;
        std::cout << "R " << f.low << ' ' << f.high << ' ' << f.width << ' ' << f.prefill << ' ' << f.decode
                  << ' ' << f.reserved << ' ' << f.positions << ' ' << f.begin-origin
                  << ' ' << f.decision-f.begin << ' ' << f.chosen-f.decision
                  << ' ' << f.process-f.chosen << ' ' << f.synchronized-f.process
                  << ' ' << end-f.synchronized << ' ' << work;
        // Report grants in scheduler order. -1 is decode, +1 is a prompt token.
        if (allocation) for (int i=0;i<f.width;++i)
            std::cout << ' ' << f.ids[i] << ' ' << f.grants[i];
        std::cout << '\n';
    }
};
}
