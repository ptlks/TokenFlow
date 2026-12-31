#include "admission.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace flow {

Admission Admission::parse(std::string_view millis, std::string_view mode) {
    int limit = 0;
    if (millis.empty() || millis.find_first_not_of("0123456789") != std::string_view::npos)
        throw std::invalid_argument("invalid queue limit");
    auto result = std::from_chars(millis.data(), millis.data()+millis.size(), limit);
    if (result.ec != std::errc{} || limit >= 120000)
        throw std::invalid_argument("queue limit outside [0,119999] ms");
    if (mode.empty()) mode = limit ? "predict" : "off";
    if (!limit && mode == "off") return {};
    if (limit && mode == "expire") return {Gate::expire,limit};
    if (limit && mode == "predict") return {Gate::predict,limit};
    if (limit && mode == "shadow") return {Gate::shadow,limit};
    if (limit && mode == "risk-shadow") return {Gate::risk_shadow,limit};
    if (limit && mode == "consensus") return {Gate::consensus,limit};
    throw std::invalid_argument("use 0 off, or a positive limit with expire, predict, shadow, risk-shadow or consensus");
}

const char* Admission::name() const {
    switch (mode) {
        case Gate::expire: return "expire";
        case Gate::predict: return "predict";
        case Gate::shadow: return "shadow";
        case Gate::risk_shadow: return "risk-shadow";
        case Gate::consensus: return "consensus";
        default: return "off";
    }
}

double Admission::projected_wait(Scheduler shadow, const Request& candidate, double now,
                                 const std::map<Id,double>& remaining_ms) const {
    shadow.submit(candidate);
    return review_wait(std::move(shadow),candidate.id,now,remaining_ms);
}

double Admission::review_wait(Scheduler shadow, Id target, double now,
                              const std::map<Id,double>& remaining_ms) const {
    if (!std::isfinite(now)) throw std::invalid_argument("invalid review time");
    auto found = std::ranges::find(shadow.waiting(),target,&Request::id);
    if (found == shadow.waiting().end()) throw std::invalid_argument("request is not waiting");
    // step() mutates the vectors, so do not keep a reference into the queue.
    const Request candidate = *found;
    std::map<Id,double> finish;
    for (const auto& item : shadow.active()) {
        auto it = remaining_ms.find(item.id);
        if (it == remaining_ms.end() || !std::isfinite(it->second) || it->second < 0)
            throw std::invalid_argument("missing or invalid remaining cost");
        finish[item.id] = now + it->second;
    }
    // At least one old request finishes or expires at each event. Keep the
    // candidate past its own deadline so a rejected prediction is observable.
    const auto events = shadow.waiting().size() + shadow.active().size();
    for (std::size_t step=0; step<events; ++step) {
        for (auto it=finish.begin(); it!=finish.end();) {
            if (it->second <= now) {
                shadow.remove(it->first);
                it = finish.erase(it);
            } else ++it;
        }
        if (mode != Gate::off) {
            std::vector<Id> stale;
            for (const auto& item : shadow.waiting())
                if (item.id != candidate.id && now >= item.arrival + limit_ms)
                    stale.push_back(item.id);
            for (Id id : stale) shadow.remove(id);
        }
        shadow.step(now);
        double next = std::numeric_limits<double>::infinity();
        for (const auto& item : shadow.active()) {
            if (item.id == candidate.id) return now - candidate.arrival;
            auto it = finish.find(item.id);
            if (it == finish.end()) {
                // Don't let the scheduler see a sampled future service time.
                // Its priority still uses the real arrival-time estimate.
                auto sample = remaining_ms.find(item.id);
                double duration = sample == remaining_ms.end() ? item.estimate : sample->second;
                if (!std::isfinite(duration) || duration <= 0)
                    throw std::invalid_argument("invalid simulated service time");
                it = finish.emplace(item.id, now + duration).first;
            }
            next = std::min(next, it->second);
        }
        if (mode != Gate::off) {
            for (const auto& item : shadow.waiting())
                if (item.id != candidate.id) next = std::min(next, item.arrival + limit_ms);
        }
        if (!std::isfinite(next) || next <= now)
            throw std::logic_error("no progress in admission forecast");
        for (const auto& item : shadow.active())
            shadow.update(item.id, std::max(0.0, item.early - (next-now)));
        now = next;
    }
    throw std::logic_error("admission forecast exhausted queue");
}
}
