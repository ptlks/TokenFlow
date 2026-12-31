#pragma once
#include "online.hpp"
#include "prefix_pool.hpp"
#include "scheduler.hpp"
#include <algorithm>
#include <array>
#include <cmath>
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
    int decision_width{}, decision_waiting{}, decode_jobs{};
    int parent_produced{}, parent_prefill_left{};
    double effective_saving_ms{}, budget_ms{};
    bool fits() const { return remaining_ms<=budget_ms; }
    auto score() const {
        return std::pair{fits(),effective_saving_ms-remaining_ms};
    }
};

struct PrefixWait {
    DeferReason reason=DeferReason::none;
    Id parent{};
    bool entered{}, parent_hit{};
    double started_ms{}, deadline_ms{}, defer_ms{}, overrun_ms{};
    std::optional<PrefixEstimate> estimate{};
    bool congestion_entered{};
    bool active() const { return reason==DeferReason::waiting; }
};

inline DeferReason defer_cancel_reason(const PrefixWait& wait, double now) {
    return wait.active() && now>=wait.deadline_ms ? DeferReason::timeout : DeferReason::cancelled;
}

struct PrefixJob {
    Id id;
    double arrival;
    PrefixPool::Input input;
    int limit, pos, produced;
    bool cancelled{};
    int reserve{};
};

struct PrefixDeferPolicy {
    int slots = 0;
    bool congestion = false;
    int free_kv = -1; // Negative skips the KV check in CPU-only simulations.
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
    PrefixEstimate e{parent.id,remaining,saving};
    e.decision_width=width;
    e.parent_produced=parent.produced;
    e.parent_prefill_left=std::max(0,int(parent.input.tokens.size())-parent.pos);
    e.effective_saving_ms=saving;
    return e;
}

inline void release_prefix_wait(PrefixWait& wait, DeferReason reason, double now) {
    if (!wait.active()) return;
    wait.reason=reason;
    wait.defer_ms=now-wait.started_ms;
    wait.overrun_ms=std::max(0.0,now-wait.deadline_ms);
}

inline bool prefix_decoding(const PrefixJob& job) {
    return !job.cancelled && job.produced>0 && job.pos>=int(job.input.tokens.size());
}

inline double prefix_congestion_gain(double saving, int saved_chunks, int decode_jobs,
                                     double mixed_ms, double decode_ms, int defer_ms) {
    // Charge at most one extra defer window for concurrent decoder stalls.
    const double delta=std::max(0.0,mixed_ms-decode_ms);
    return saving+std::min(double(defer_ms),double(decode_jobs)*saved_chunks*delta);
}

// Candidates follow scheduler order. A batch exclusion lasts one decision
// only. A wait on an active parent, once entered, can never be renewed.
inline std::vector<Id> prefix_holds(const PrefixPool& pool, const Online& speed, int width,
        std::span<const PrefixJob> active, std::span<const PrefixCandidate> waiting,
        double now, int defer_ms, int admission_limit_ms=0, PrefixDeferPolicy policy={}) {
    std::vector<Id> held;
    if (defer_ms<=0) return held;
    const int cap=admission_limit_ms ? std::min(defer_ms,admission_limit_ms) : defer_ms;
    const int running=int(active.size());
    const bool v2=policy.congestion && policy.slots>0;
    const bool pressure=v2 && policy.slots>=2 && running>=policy.slots-1;
    const int decode_jobs=v2 ? int(std::ranges::count_if(active,prefix_decoding)) : 0;
    const double mixed_ms=v2 ? speed.cost(1,0,1,width) : 0.0;
    const double decode_ms=v2 ? speed.cost(1,1,1,width) : 0.0;
    std::vector<const PrefixJob*> eligible;
    int free_kv=policy.free_kv;
    auto mark_eligible=[&](const PrefixJob& job) {
        eligible.push_back(&job);
        if (v2 && free_kv>=0) free_kv-=job.reserve;
    };
    // A completed sequence can transfer its KV to only one child. Reserve
    // existing bindings first, even when their owners are later in the queue.
    std::array<Id,8> claimed_parents{};
    int claimed=0;
    auto is_claimed=[&](Id id) {
        const auto end=claimed_parents.begin()+claimed;
        return std::find(claimed_parents.begin(),end,id)!=end;
    };
    for (const auto& candidate : waiting) {
        const auto& wait=candidate.wait;
        if (wait.active() && !candidate.job.cancelled && now<wait.deadline_ms &&
            !is_claimed(wait.parent) && std::ranges::find(active,wait.parent,&PrefixJob::id)!=active.end())
            claimed_parents.at(claimed++)=wait.parent;
    }
    for (const auto& candidate : waiting) {
        const auto& child=candidate.job;
        auto& wait=candidate.wait;
        const double deadline=wait.entered ? wait.deadline_ms : child.arrival+cap;
        const bool expired=now>=deadline;
        if (child.cancelled) {
            release_prefix_wait(wait,defer_cancel_reason(wait,now),now);
            continue;
        }
        if (child.input.key.empty()) {
            if (v2) mark_eligible(child);
            continue;
        }
        // Mirror the FCFS scan, including ordinary requests with no cache key.
        // A KV miss blocks the rest of this round, even if a later job fits.
        const bool turn=running+int(eligible.size())<policy.slots &&
                        (policy.free_kv<0 || child.reserve<=free_kv);
        if ((wait.entered && !wait.active()) || (!wait.entered && v2 && !turn)) {
            mark_eligible(child);
            continue;
        }
        // Only an existing v1 wait can upgrade at full occupancy. Always
        // anchor that upgrade at its original start, including on a late poll.
        const bool extend=pressure && !wait.congestion_entered;
        double extended=deadline;
        if (extend) {
            extended=(wait.entered ? wait.started_ms : now)+2.0*defer_ms;
            if (admission_limit_ms) extended=std::min(extended,child.arrival+admission_limit_ms);
        }
        if (expired && now>=extended) {
            release_prefix_wait(wait,DeferReason::timeout,now);
            mark_eligible(child);
            continue;
        }
        const int idle=pool.best_idle(child.input);
        std::optional<PrefixEstimate> estimate;
        bool congestion=false;
        // A late v2 upgrade must reclaim its original parent if still free.
        const bool needs_claim=!wait.entered || expired;
        for (const auto& parent : active) {
            if (wait.entered && parent.id!=wait.parent) continue;
            if (needs_claim && is_claimed(parent.id)) continue;
            auto e=prefix_estimate(pool,speed,width,parent,child,idle);
            if (!e) continue;
            if (v2 && (!std::isfinite(e->remaining_ms) || !std::isfinite(e->saving_ms))) continue;
            // Once congestion mode is entered, dropping pressure alone does not
            // revoke externality gain and dump a cold start back into the batch.
            const bool use_gain=v2 && (pressure || wait.congestion_entered) &&
                                prefix_decoding(parent) && e->saving_ms>0;
            const bool v1_ok=!wait.congestion_entered && !expired &&
                             e->remaining_ms<=deadline-now && e->remaining_ms<e->saving_ms;
            if (expired && !use_gain) continue;
            e->decision_waiting=int(waiting.size());
            e->decode_jobs=decode_jobs;
            bool needs_v2=false;
            if (v1_ok) {
                e->budget_ms=deadline-now;
                e->effective_saving_ms=e->saving_ms;
            } else if (use_gain) {
                const int saved_chunks=mixed_ms>0 ? int(std::llround(e->saving_ms/mixed_ms)) : 0;
                e->budget_ms=(extend ? extended : deadline)-now;
                e->effective_saving_ms=prefix_congestion_gain(
                    e->saving_ms,saved_chunks,decode_jobs,mixed_ms,decode_ms,defer_ms);
                needs_v2=extend;
            } else {
                e->budget_ms=deadline-now;
                e->effective_saving_ms=e->saving_ms;
            }
            // Each parent has its own budget. A prefill-only parent still
            // competes under v1, even alongside a decoding parent.
            if (!estimate || e->score()>estimate->score()) {
                estimate=e;
                congestion=needs_v2;
            }
        }
        if (wait.active() && !estimate) {
            release_prefix_wait(wait,defer_cancel_reason(wait,now),now);
        } else if (estimate) {
            wait.estimate=estimate;
            const bool over=!estimate->fits();
            if (!over && estimate->remaining_ms<estimate->effective_saving_ms) {
                if (!wait.entered) {
                    wait.entered=true;
                    wait.parent=estimate->parent;
                    wait.started_ms=now;
                    wait.deadline_ms=deadline;
                    wait.reason=DeferReason::waiting;
                }
                if (needs_claim) claimed_parents.at(claimed++)=wait.parent;
                if (congestion) {
                    wait.congestion_entered=true;
                    wait.deadline_ms=extended;
                }
                held.push_back(child.id);
                continue;
            }
            if (wait.active()) release_prefix_wait(wait,expired ? DeferReason::timeout : DeferReason::revised,now);
            else wait.reason=over ? DeferReason::over_cap : DeferReason::low_gain;
        } else {
            wait.estimate.reset();
            wait.reason=DeferReason::none;
        }
        if (!wait.entered && !expired && std::ranges::any_of(eligible,[&](const PrefixJob* prior) {
                return pool.reusable(prior->input,child.input)>idle;
            })) {
            wait.reason=DeferReason::batch;
            held.push_back(child.id);
        } else mark_eligible(child);
    }
    return held;
}
}
