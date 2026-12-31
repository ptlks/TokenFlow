#pragma once
#include "online.hpp"
#include "prefix_pool.hpp"
#include "scheduler.hpp"
#include "token_plan.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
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
    int step_tokens = 0;
    std::uint64_t turn = 0;
};

struct SharedPrefixCost {
    double parent_wait_ms{};
    double immediate_ttft_ms{};
    double resumed_ttft_ms{};
    double stall_credit_ms{};
};

struct PrefixCandidate {
    PrefixJob job;
    PrefixWait& wait;
};

inline int prefix_parent_reuse(const PrefixPool& pool, const PrefixJob& parent,
                               const PrefixJob& child) {
    if (parent.cancelled || child.cancelled || parent.id>=child.id || parent.arrival>child.arrival)
        return 0;
    return pool.reusable(parent.input,child.input);
}

inline std::optional<PrefixEstimate> prefix_estimate(const PrefixPool& pool, const Online& speed,
        int width, const PrefixJob& parent, const PrefixJob& child, int idle) {
    const int shared=prefix_parent_reuse(pool,parent,child);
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

// Preceding jobs carry their jointly previewed idle grants in pos. Only
// remaining prompt work matters once a sequence reaches decode.
inline std::optional<SharedPrefixCost> estimate_shared_prefix(
        const Online& speed, std::span<const PrefixJob> active,
        std::span<const PrefixJob* const> preceding, const PrefixJob& child,
        Id parent, int idle_reuse, int parent_reuse, const PrefixDeferPolicy& policy) {
    if (policy.slots<1 || policy.slots>8 || active.size()>std::size_t(policy.slots) ||
        policy.step_tokens<policy.slots || policy.step_tokens>512 ||
        child.cancelled || child.limit<1 || !std::isfinite(child.arrival) ||
        idle_reuse<0 || parent_reuse<=0 ||
        std::size_t(std::max(idle_reuse,parent_reuse))>=child.input.tokens.size() ||
        child.input.tokens.size()>std::size_t(std::numeric_limits<int>::max())) return {};

    struct SimJob {
        int left, produced, limit;
        bool background, is_parent, is_child;
    };
    struct Scenario {
        std::array<SimJob,8> jobs{};
        int width{}, rounds{};
        bool parent_done{}, sampled{};
        double elapsed{}, stall{};
    };
    Scenario initial;
    bool found=false;
    auto append=[&](const PrefixJob& job, bool running) {
        if (!std::isfinite(job.arrival) || job.pos<0 || job.produced<0 ||
            job.input.tokens.size()>std::size_t(std::numeric_limits<int>::max())) return false;
        if (job.cancelled || job.produced>=job.limit) return true;
        const bool is_parent=running && job.id==parent;
        found|=is_parent;
        // Freeze the cohort at the decision, including a decoding parent.
        initial.jobs[initial.width++]={std::max(0,int(job.input.tokens.size())-job.pos),
            job.produced,job.limit,running && prefix_decoding(job),is_parent,false};
        return true;
    };
    for (const auto& job : active) if (!append(job,true)) return {};
    if (!found || initial.width>=policy.slots) return {};
    for (const auto* job : preceding) {
        if (initial.width>=policy.slots-1) break; // Leave room for immediate admission.
        if (!job || !append(*job,false)) return {};
    }
    auto admit=[&](Scenario& s, int reused) {
        s.jobs[s.width++]={int(child.input.tokens.size())-reused,0,child.limit,false,false,true};
    };
    auto advance=[&](Scenario& s) {
        if (s.rounds>=128 || s.width<1 || s.width>policy.slots) return false;
        std::array<int,8> left{};
        int background=0;
        bool prefill=false;
        for (int i=0;i<s.width;++i) {
            left[i]=s.jobs[i].left;
            prefill|=left[i]>0;
            background+=s.jobs[i].background;
        }
        const auto plan=plan_tokens(std::span(left).first(s.width),policy.step_tokens,
                                    policy.turn+s.rounds);
        ++s.rounds;
        const double ms=speed.round_ms(s.width,prefill);
        const double decode=speed.round_ms(s.width,false);
        if (!std::isfinite(ms) || !std::isfinite(decode)) return false;
        s.elapsed+=ms;
        if (prefill) s.stall+=background*std::max(0.0,ms-decode);
        if (!std::isfinite(s.elapsed) || !std::isfinite(s.stall)) return false;

        int kept=0;
        for (int i=0;i<s.width;++i) {
            auto job=s.jobs[i];
            if (job.left) job.left-=plan[i];
            if (!job.left) { // The final prompt token already produces a sample.
                ++job.produced;
                if (job.is_child) s.sampled=true;
            }
            if (job.produced<job.limit) s.jobs[kept++]=job;
            else if (job.is_parent) s.parent_done=true;
        }
        s.width=kept;
        return true;
    };

    SharedPrefixCost cost;
    auto immediate=initial;
    admit(immediate,idle_reuse);
    while (!immediate.sampled) if (!advance(immediate)) return {};
    cost.immediate_ttft_ms=immediate.elapsed;
    // Close both stall windows at the later of parent retirement and child
    // first sample. Keep advancing a sampled child normally until retirement.
    while (!immediate.parent_done) if (!advance(immediate)) return {};

    auto deferred=initial;
    while (!deferred.parent_done) if (!advance(deferred)) return {};
    cost.parent_wait_ms=deferred.elapsed;
    deferred.elapsed=0; // Keep the turn, round limit and stall across both phases.
    admit(deferred,std::max(idle_reuse,parent_reuse));
    while (!deferred.sampled) if (!advance(deferred)) return {};
    cost.resumed_ttft_ms=deferred.elapsed;
    cost.stall_credit_ms=immediate.stall-deferred.stall;
    if (!std::isfinite(cost.parent_wait_ms+cost.resumed_ttft_ms) ||
        !std::isfinite(cost.stall_credit_ms)) return {};
    return cost;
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
    const bool shared=v2 && policy.step_tokens>0;
    if (policy.step_tokens && (!shared || policy.slots>8 || running>policy.slots ||
            width<1 || width>8 || policy.step_tokens<policy.slots ||
            policy.step_tokens>512 || !std::isfinite(now))) return held;
    const bool pressure=v2 && policy.slots>=2 && running>=policy.slots-1;
    const int decode_jobs=v2 ? int(std::ranges::count_if(active,prefix_decoding)) : 0;
    const double mixed_ms=v2 && !shared ? speed.cost(1,0,1,width) : 0.0;
    const double decode_ms=v2 && !shared ? speed.cost(1,1,1,width) : 0.0;
    std::vector<const PrefixJob*> eligible;
    std::array<PrefixJob,8> previewed{};
    std::array<const PrefixJob*,8> preceding{};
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
        const bool can_admit=running+int(eligible.size())<policy.slots &&
                             (policy.free_kv<0 || child.reserve<=free_kv);
        if ((wait.entered && !wait.active()) || (!wait.entered && v2 && !can_admit)) {
            mark_eligible(child);
            continue;
        }
        if (shared && !can_admit) {
            // A live binding can outlast its free slot. There is no feasible
            // immediate batch to compare, so never extend on this poll.
            const auto parent=std::ranges::find(active,wait.parent,&PrefixJob::id);
            if (!expired && parent!=active.end() && !parent->cancelled && parent->produced<parent->limit) {
                held.push_back(child.id);
                continue;
            }
            release_prefix_wait(wait,defer_cancel_reason(wait,now),now);
            mark_eligible(child);
            continue;
        }
        // Anchor a v1 upgrade at its original start, including on a late poll.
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
        int idle;
        if (shared) {
            // The FCFS admission check bounds this batch by the available slots.
            std::array<PrefixPool::Input,8> inputs{};
            for (std::size_t i=0;i<eligible.size();++i) inputs[i]=eligible[i]->input;
            inputs[eligible.size()]=child.input;
            const auto grants=pool.preview(std::span(inputs).first(eligible.size()+1));
            for (std::size_t i=0;i<eligible.size();++i) {
                previewed[i]=*eligible[i];
                previewed[i].pos=grants[i].reused;
                preceding[i]=&previewed[i];
            }
            idle=grants[eligible.size()].reused;
        } else idle=pool.best_idle(child.input);
        std::optional<PrefixEstimate> estimate;
        bool congestion=false;
        // A late v2 upgrade must reclaim its original parent if still free.
        const bool needs_claim=!wait.entered || expired;
        for (const auto& parent : active) {
            if (wait.entered && parent.id!=wait.parent) continue;
            if (needs_claim && is_claimed(parent.id)) continue;
            std::optional<PrefixEstimate> e;
            double stall_credit=0;
            if (shared) {
                const int reuse=prefix_parent_reuse(pool,parent,child);
                if (!reuse) continue;
                const auto cost=estimate_shared_prefix(speed,active,std::span(preceding).first(eligible.size()),
                                                       child,parent.id,idle,reuse,policy);
                if (!cost) continue;
                e=PrefixEstimate{parent.id,cost->parent_wait_ms,
                                 cost->immediate_ttft_ms-cost->resumed_ttft_ms};
                e->decision_width=width;
                e->parent_produced=parent.produced;
                e->parent_prefill_left=std::max(0,int(parent.input.tokens.size())-parent.pos);
                stall_credit=cost->stall_credit_ms;
            } else e=prefix_estimate(pool,speed,width,parent,child,idle);
            if (!e) continue;
            if (v2 && (!std::isfinite(e->remaining_ms) || !std::isfinite(e->saving_ms))) continue;
            // Once congestion mode is entered, dropping pressure alone does not
            // revoke externality gain and dump a cold start back into the batch.
            const bool use_gain=v2 && (pressure || wait.congestion_entered) &&
                                prefix_decoding(parent) && e->saving_ms>0;
            const bool v1_ok=!wait.congestion_entered && !expired && e->saving_ms>0 &&
                             e->remaining_ms<=deadline-now && e->remaining_ms<e->saving_ms;
            if (expired && !use_gain) continue;
            e->decision_waiting=int(waiting.size());
            e->decode_jobs=decode_jobs;
            bool needs_v2=false;
            if (!v1_ok && use_gain) {
                e->budget_ms=(extend ? extended : deadline)-now;
                if (shared) {
                    e->effective_saving_ms=e->saving_ms+
                        std::min(double(defer_ms),std::max(0.0,stall_credit));
                } else {
                    const int saved_chunks=mixed_ms>0 ? int(std::llround(e->saving_ms/mixed_ms)) : 0;
                    e->effective_saving_ms=prefix_congestion_gain(
                        e->saving_ms,saved_chunks,decode_jobs,mixed_ms,decode_ms,defer_ms);
                }
                needs_v2=extend;
            } else {
                e->budget_ms=deadline-now;
                e->effective_saving_ms=e->saving_ms;
            }
            if (shared && (!std::isfinite(e->budget_ms) || !std::isfinite(e->effective_saving_ms))) continue;
            // Each parent has its own budget. A prefill-only parent still
            // competes under v1, even alongside a decoding parent.
            if (!estimate || e->score()>estimate->score()) {
                estimate=e;
                congestion=needs_v2;
            }
        }
        if (wait.active() && !estimate) {
            const auto parent=std::ranges::find(active,wait.parent,&PrefixJob::id);
            const bool parent_live=parent!=active.end() && !parent->cancelled && parent->produced<parent->limit;
            const auto reason=expired ? DeferReason::timeout :
                              (shared && parent_live) ? DeferReason::revised :
                              defer_cancel_reason(wait,now);
            release_prefix_wait(wait,reason,now);
        } else if (estimate) {
            wait.estimate=estimate;
            const bool over=!estimate->fits();
            if (!over && estimate->saving_ms>0 && estimate->remaining_ms<estimate->effective_saving_ms) {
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
