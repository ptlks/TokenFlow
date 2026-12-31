#pragma once
#include "online.hpp"
#include "prefix_pool.hpp"
#include "scheduler.hpp"
#include <algorithm>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace flow {
enum class DeferReason {
    none, batch, waiting, over_cap, low_gain, revised, timeout, completed, cancelled
};

inline const char* defer_reason_name(DeferReason reason) {
    switch (reason) {
        case DeferReason::batch: return "batch";
        case DeferReason::waiting: return "waiting";
        case DeferReason::over_cap: return "over_cap";
        case DeferReason::low_gain: return "low_gain";
        case DeferReason::revised: return "revised";
        case DeferReason::timeout: return "timeout";
        case DeferReason::completed: return "completed";
        case DeferReason::cancelled: return "cancelled";
        default: return "none";
    }
}

struct PrefixEstimate {
    Id parent;
    double remaining_ms, saving_ms;
    auto score(double budget) const {
        return std::pair{remaining_ms<=budget,saving_ms-remaining_ms};
    }
};

struct PrefixWait {
    DeferReason reason=DeferReason::none;
    Id parent{};
    bool entered{}, parent_hit{};
    double started_ms{}, deadline_ms{}, defer_ms{}, overrun_ms{};
    std::optional<PrefixEstimate> estimate{};
    bool active() const { return reason==DeferReason::waiting; }
};

struct PrefixJob {
    Id id;
    double arrival;
    PrefixPool::Input input;
    int limit, pos, produced;
    bool cancelled{};
};

struct PrefixCandidate {
    PrefixJob job;
    PrefixWait& wait;
};

inline std::optional<PrefixEstimate> prefix_estimate(const PrefixPool& pool, const Online& speed,
        int width, const PrefixJob& parent, const PrefixJob& child, int idle) {
    if (parent.cancelled || child.cancelled || parent.id>=child.id || parent.arrival>child.arrival)
        return {};
    const int shared=pool.reusable(parent.input,child.input);
    if (!shared) return {};
    const int prompt=int(child.input.tokens.size());
    // Compare only the extra prefill work avoided over an immediate idle hit.
    // The first sample comes from the final prompt chunk in either case.
    const double saving=speed.cost(prompt,idle,1,width)-speed.cost(prompt,std::max(idle,shared),1,width);
    const double remaining=speed.cost(int(parent.input.tokens.size()),parent.pos,
                                      parent.limit-parent.produced,width);
    return PrefixEstimate{parent.id,remaining,saving};
}

inline void release_prefix_wait(PrefixWait& wait, DeferReason reason, double now) {
    if (!wait.active()) return;
    wait.reason=reason;
    wait.defer_ms=now-wait.started_ms;
    wait.overrun_ms=std::max(0.0,now-wait.deadline_ms);
}

// Candidates follow scheduler order. A batch exclusion lasts one decision
// only. A wait on an active parent, once entered, can never be renewed.
inline std::vector<Id> prefix_holds(const PrefixPool& pool, const Online& speed, int width,
        std::span<const PrefixJob> active, std::span<const PrefixCandidate> waiting,
        double now, int defer_ms, int admission_limit_ms=0) {
    std::vector<Id> held;
    if (defer_ms<=0) return held;
    const int cap=admission_limit_ms ? std::min(defer_ms,admission_limit_ms) : defer_ms;
    std::vector<const PrefixJob*> eligible;
    for (const auto& candidate : waiting) {
        const auto& child=candidate.job;
        auto& wait=candidate.wait;
        const double deadline=wait.entered ? wait.deadline_ms : child.arrival+cap;
        if (now>=deadline) release_prefix_wait(wait,DeferReason::timeout,now);
        if (child.cancelled) {
            release_prefix_wait(wait,DeferReason::cancelled,now);
            continue;
        }
        if (child.input.key.empty()) continue;
        if ((wait.entered && !wait.active()) || now>=deadline) {
            eligible.push_back(&child);
            continue;
        }
        const double budget=deadline-now;
        const int idle=pool.best_idle(child.input);
        std::optional<PrefixEstimate> estimate;
        for (const auto& parent : active) {
            if (wait.entered && parent.id!=wait.parent) continue;
            auto e=prefix_estimate(pool,speed,width,parent,child,idle);
            // Prefer feasible parents, then the largest net saving.
            if (e && (!estimate || e->score(budget)>estimate->score(budget))) estimate=e;
        }
        if (wait.active() && !estimate) {
            release_prefix_wait(wait,DeferReason::cancelled,now);
        } else if (estimate) {
            wait.estimate=estimate;
            const bool over=estimate->remaining_ms>budget;
            if (!over && estimate->remaining_ms<estimate->saving_ms) {
                if (!wait.entered) {
                    wait.entered=true;
                    wait.parent=estimate->parent;
                    wait.started_ms=now;
                    wait.deadline_ms=deadline;
                    wait.reason=DeferReason::waiting;
                }
                held.push_back(child.id);
                continue;
            }
            if (wait.active()) release_prefix_wait(wait,DeferReason::revised,now);
            else wait.reason=over ? DeferReason::over_cap : DeferReason::low_gain;
        } else {
            wait.estimate.reset();
            wait.reason=DeferReason::none;
        }
        if (!wait.entered && std::ranges::any_of(eligible,[&](const PrefixJob* prior) {
                return pool.reusable(prior->input,child.input)>idle;
            })) {
            wait.reason=DeferReason::batch;
            held.push_back(child.id);
        } else eligible.push_back(&child);
    }
    return held;
}
}
