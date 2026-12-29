#pragma once
#include "admission.hpp"
#include "length.hpp"
#include "online.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <random>

namespace flow {
struct Progress {
    int position;
    int generated;
    bool cancelled;
};

// Build only from state available at arrival. Each job gets its own
// permutation so "long" samples don't all occur in the same virtual queue.
inline int forecast_expirations(const Admission& gate, const Scheduler& live,
                                const Request& candidate, double now, int width,
                                const LengthHistory& history, const Online& speed,
                                const std::map<Id,Progress>& progress) {
    if (live.active().empty() && live.waiting().empty())
        return now-candidate.arrival >= gate.limit_ms ? Admission::draws : 0;
    std::mt19937 random(static_cast<std::uint32_t>(candidate.id) ^ 0x54464c57u);
    std::array<std::map<Id,double>,Admission::draws> costs;
    auto sample = [&](const Request& req, Progress p) {
        if (p.cancelled) {
            for (auto& run : costs) run.emplace(req.id,0);
            return;
        }
        auto steps = history.quantiles<Admission::draws>(req.prompt,req.limit,p.generated);
        std::shuffle(steps.begin(),steps.end(),random);
        for (std::size_t i=0;i<costs.size();++i)
            costs[i].emplace(req.id,speed.cost(req.prompt,p.position,steps[i],width));
    };
    for (const auto& req : live.active()) sample(req,progress.at(req.id));
    for (const auto& req : live.waiting()) sample(req,{});
    int expired = 0;
    for (const auto& run : costs)
        expired += gate.projected_wait(live,candidate,now,run) >= gate.limit_ms;
    return expired;
}
}
