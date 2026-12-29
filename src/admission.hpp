#pragma once
#include "scheduler.hpp"
#include <map>
#include <string>
#include <string_view>

namespace flow {

// An admission decision never interrupts a running sequence.
enum class Gate { off, expire, predict, shadow, risk_shadow, consensus };

struct Admission {
    Gate mode = Gate::off;
    int limit_ms = 0;
    static Admission parse(std::string_view millis, std::string_view mode);
    const char* name() const;
    static constexpr int draws = 32;
    static constexpr int quorum = 3*draws/4;
    bool scenarios() const { return mode == Gate::risk_shadow || mode == Gate::consensus; }
    bool estimates() const { return mode == Gate::predict || mode == Gate::shadow || scenarios(); }
    bool deny_forecast(double wait, int expired_draws=0) const {
        return wait >= limit_ms && (mode == Gate::predict ||
            (mode == Gate::consensus && expired_draws >= quorum));
    }
    bool expired(double arrival, double now) const {
        return mode != Gate::off && now - arrival >= limit_ms;
    }

    // Simulate on a copy of the live queue, assuming no future arrivals.
    // remaining_ms must contain one residual cost per running sequence.
    // Optional costs for waiting jobs apply only AFTER virtual dispatch.
    // Return total wait since arrival, including time before tokenization.
    double projected_wait(Scheduler shadow, const Request& candidate, double now,
                          const std::map<Id,double>& remaining_ms) const;
    // Forecast again in place, preserving the request's queue position and skips.
    double review_wait(Scheduler shadow, Id id, double now,
                       const std::map<Id,double>& remaining_ms) const;
};

}
