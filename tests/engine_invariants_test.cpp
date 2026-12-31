#include "scenarios.hpp"
#include "service.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace flow;
using Tokens = std::vector<std::int32_t>;

void check(bool ok, std::source_location at=std::source_location::current()) {
    if (!ok) throw std::runtime_error("engine invariant at line "+std::to_string(at.line()));
}

struct State {
    int session{}, slot=-1, pos{}, produced{};
    Tokens input, committed_answer;
    PrefixWait wait;
    PrefixAccounting accounting;
};

// Shadow the backend independently of PrefixPool, including the contents left
// by trim. A reused sequence must contain the actual prefix of its new owner.
struct Sequence {
    Tokens kv;
    Id source{};
    int prompt{};
};

class Simulation {
    static constexpr int capacity=704, slots=4, prefix_slots=6, prefix_limit=320;
    static constexpr std::array<std::string_view,6> keys{"","a","b","c","d","e"};
    Channel bus;
    Scheduler scheduler{{capacity,slots,Policy::fcfs}};
    PrefixPool pool;
    Online speed;
    LengthHistory history;
    std::map<Id,State> jobs;
    std::array<Sequence,prefix_slots> sequences;
    std::array<Tokens,keys.size()> dialogue;
    std::mt19937 rng;
    double now=0;
    Id submitted=0;
    std::uint64_t failed_acquires=0, failed_retires=0, lookups=0, hits=0, reused=0;
    std::uint64_t retired_positions=0;
    int followup=0, generated_hits=0;
    bool saw_congestion=false;

    int pick(int n) { return int(rng()%n); }

    auto trim(std::uint64_t& failures) {
        return [this,&failures](int slot, int keep) {
            auto& kv=sequences.at(slot).kv;
            check(keep>=0 && keep<=int(kv.size()) && keep%64==0);
            // As in infer(), keep==0 releases unconditionally. A failed
            // partial trim must discard the entire sequence.
            if (keep && bus.prefix_generated && pick(10)==0) {
                ++failures;
                kv.clear();
                return false;
            }
            kv.resize(keep);
            return true;
        };
    }

    void arrive(int session) {
        auto& s=jobs[++submitted];
        s.session=session;
        const auto& previous=dialogue[session];
        if (session && !previous.empty() && previous.size()<256 && (session==followup || pick(2))) {
            s.input=previous;
            s.input.resize(previous.size()+1+pick(32),session);
        } else {
            // Include prompts just short of alignment: a committed answer
            // can turn the final partial chunk into a reusable chunk.
            const int boundary=64*(1+pick(4));
            s.input.assign(boundary+(pick(2) ? -1 : 1),session);
        }
        const int prompt=int(s.input.size()), limit=4*(1+pick(3));
        const int width=std::min(slots,1+int(scheduler.active().size()));
        const auto f=speed.predict(prompt,limit,0,0,width);
        const auto length=history.predict(prompt,limit);
        check(std::isfinite(f.typical) && f.typical>0 && std::isfinite(f.early) &&
              std::isfinite(f.late) && f.early>=0 && f.early<=f.late);
        check(length.steps>=1 && length.steps<=limit && length.at_risk>=0 && length.at_risk<=256);
        scheduler.submit({submitted,prompt,limit,now,f.typical,f.early,f.late});
        ++bus.outstanding;
    }

    enum class Outcome { completed, cancelled, expired };

    void release(State& s, DeferReason reason) {
        release_prefix_wait(s.wait,reason,now);
        s.accounting.observe(bus,s.wait);
        check(std::isfinite(s.wait.defer_ms) && s.wait.defer_ms>=0);
        check(std::isfinite(s.wait.overrun_ms) && s.wait.overrun_ms>=0);
    }

    void retire(Id id, Outcome outcome) {
        auto& s=jobs.at(id);
        check(scheduler.remove(id));
        const bool complete=outcome==Outcome::completed;
        const bool cache=complete && s.session;
        if (s.slot>=0) {
            retired_positions+=s.pos;
            Tokens tokens;
            if (complete) {
                check(s.input.size()+s.committed_answer.size()==std::size_t(s.pos));
                check(int(s.committed_answer.size())+1==s.produced);
                tokens=committed_prefix_tokens(s.input,s.committed_answer,s.pos,bus.prefix_generated);
                check(tokens==(bus.prefix_generated ? sequences.at(s.slot).kv : s.input));
                if (cache) {
                    dialogue[s.session]=tokens;
                    // Issue the next turn promptly when the answer completed
                    // a chunk. Other arrivals still compete for the same KV.
                    if (tokens.size()<256 && tokens.size()/64>s.input.size()/64)
                        followup=s.session;
                }
            }
            const PrefixPool::Input cached=cache ? PrefixPool::Input{keys[s.session],tokens,id}
                                                 : PrefixPool::Input{};
            pool.retire(s.slot,cached,capacity-scheduler.used(),trim(failed_retires));
            for (const auto& req : scheduler.waiting()) {
                auto& child=jobs.at(req.id);
                if (!child.wait.active() || child.wait.parent!=id) continue;
                release(child,cache ? DeferReason::completed : defer_cancel_reason(child.wait,now));
            }
        }
        release(s,defer_cancel_reason(s.wait,now));
        if (complete) ++bus.completed;
        else if (outcome==Outcome::expired) {
            ++bus.queue_expired;
            ++bus.rejected;
        }
        else ++bus.cancelled;
        --bus.outstanding;
        jobs.erase(id);
    }

    void dispatch() {
        auto view=[&](const Request& req) {
            const auto& s=jobs.at(req.id);
            return PrefixJob{req.id,req.arrival,{keys[s.session],s.input},req.limit,
                             s.pos,s.produced,false,req.reserve()};
        };
        std::vector<PrefixJob> running;
        std::vector<PrefixCandidate> waiting;
        for (const auto& r : scheduler.active()) running.push_back(view(r));
        for (const auto& r : scheduler.waiting()) waiting.push_back({view(r),jobs.at(r.id).wait});
        const PrefixDeferPolicy policy{slots,bus.prefix_defer_v2,capacity-scheduler.used(),
                                       bus.step_tokens,std::uint64_t(bus.steps.load())};
        const auto held=prefix_holds(pool,speed,std::max(1,int(running.size())),running,waiting,
                                     now,bus.prefix_defer_ms,bus.admission.limit_ms,policy);
        for (const auto& [job,wait] : waiting) {
            jobs.at(job.id).accounting.observe(bus,wait);
            if (wait.active()) check(std::ranges::find(held,job.id)!=held.end());
            saw_congestion|=wait.congestion_entered;
            if (wait.estimate) {
                const auto& e=*wait.estimate;
                check(std::isfinite(e.remaining_ms) && std::isfinite(e.saving_ms) &&
                      std::isfinite(e.effective_saving_ms) && std::isfinite(e.budget_ms));
            }
        }
        scheduler.step(now,held);

        std::array<PrefixPool::Input,slots> needs{};
        std::array<Id,slots> fresh{};
        int n=0;
        for (const auto& r : scheduler.active()) {
            if (jobs.at(r.id).slot>=0) continue;
            check(std::ranges::find(held,r.id)==held.end());
            needs[n]=view(r).input;
            fresh[n++]=r.id;
        }
        const auto grants=pool.acquire(std::span(needs).first(n),capacity-scheduler.used(),trim(failed_acquires));
        for (int i=0;i<n;++i) {
            auto& s=jobs.at(fresh[i]);
            const auto g=grants[i];
            auto& seq=sequences.at(g.slot);
            check(g.reused==int(seq.kv.size()) && seq.kv.size()<s.input.size());
            check(std::ranges::equal(seq.kv,std::span(s.input).first(g.reused)));
            check(g.source==(g.reused ? seq.source : 0));
            lookups+=s.session!=0;
            hits+=g.reused>0;
            reused+=g.reused;
            if (g.reused>seq.prompt) ++generated_hits;
            if (s.wait.reason==DeferReason::completed && g.reused && g.source==s.wait.parent) {
                s.wait.parent_hit=true;
                ++bus.prefix_defer_hits;
            }
            seq.source=fresh[i];
            seq.prompt=int(s.input.size());
            s.slot=g.slot;
            s.pos=g.reused;
        }
    }

    void verify() const {
        int positions=0, reserved=0, idle=0, bindings=0;
        std::array<bool,prefix_slots> occupied{}, claimed_parents{};
        for (const auto& r : scheduler.active()) {
            const auto& s=jobs.at(r.id);
            check(!s.wait.active() && !occupied.at(s.slot));
            occupied[s.slot]=true;
            check(s.pos==int(sequences[s.slot].kv.size()) && s.pos>=0 && s.pos<=r.reserve());
            positions+=s.pos;
            reserved+=r.reserve();
        }
        for (int i=0;i<prefix_slots;++i)
            if (!occupied[i]) idle+=int(sequences[i].kv.size());
        for (const auto& r : scheduler.waiting()) {
            const auto& s=jobs.at(r.id);
            check(s.slot==-1 && s.wait.active()==s.accounting.active);
            if (!s.wait.active()) continue;
            const auto& parent=jobs.at(s.wait.parent);
            check(parent.slot>=0 && occupied.at(parent.slot) && !claimed_parents.at(parent.slot));
            claimed_parents[parent.slot]=true;
            ++bindings;
        }
        const auto& m=pool.metrics();
        check(positions>=0 && positions<=reserved && reserved==scheduler.used() && reserved<=capacity);
        check(idle==m.idle && idle<=prefix_limit && reserved+idle<=capacity);
        check(m.hits<=m.lookups && m.hits==hits && m.lookups==lookups);
        check(m.reused==reused && m.fallbacks==failed_acquires+failed_retires);
        check(retired_positions+positions==bus.prefill_tokens+bus.decode_tokens+m.reused);
        check(bus.prefix_defer_hits<=bus.prefix_defer_completed);
        check(bus.prefix_defer_active==bindings);
        check(bus.prefix_deferred==bindings+bus.prefix_defer_completed+bus.prefix_defer_timeout+
                                   bus.prefix_defer_cancelled+bus.prefix_defer_revised);
        check(jobs.size()==scheduler.active().size()+scheduler.waiting().size());
        check(bus.outstanding==int(jobs.size()));
        check(bus.rejected==bus.queue_expired);
        check(submitted==jobs.size()+bus.completed+bus.cancelled+bus.rejected);
    }

    void advance() {
        const auto& active=scheduler.active();
        const int width=int(active.size());
        check(width>0 && width<=slots);
        std::array<int,slots> left{}, plan{};
        for (int i=0;i<width;++i)
            left[i]=std::max(0,active[i].prompt-jobs.at(active[i].id).pos);
        if (bus.step_tokens) {
            const auto grants=plan_tokens(std::span(left).first(width),bus.step_tokens,bus.steps.load());
            std::copy_n(grants.begin(),width,plan.begin());
        } else {
            for (int i=0;i<width;++i) plan[i]=left[i] ? std::min(64,left[i]) : 1;
        }
        int fed=0;
        bool prefill=false;
        std::vector<Id> completed;
        for (int i=0;i<width;++i) {
            const auto& r=active[i];
            auto& s=jobs.at(r.id);
            auto& kv=sequences.at(s.slot).kv;
            check(plan[i]>=1 && plan[i]<=std::max(1,left[i]));
            if (left[i]) {
                prefill=true;
                bus.prefill_tokens+=plan[i];
                const auto start=s.input.begin()+s.pos;
                kv.insert(kv.end(),start,start+plan[i]);
            } else {
                // Only the previous sample reaches KV. EOS or the limit
                // sample itself never becomes part of the cached sequence.
                check(s.produced>0);
                ++bus.decode_tokens;
                const auto previous=-int(r.id*16+s.produced);
                kv.push_back(previous);
                s.committed_answer.push_back(previous);
            }
            s.pos+=plan[i];
            fed+=plan[i];
            if (s.pos<r.prompt) continue;
            ++s.produced;
            const bool eos=pick(7)==0;
            if (eos || s.produced==r.limit) {
                speed.finish(r.prompt,r.limit,s.produced);
                history.add(r.prompt,s.produced,eos);
                completed.push_back(r.id);
            }
        }
        check(fed<=(bus.step_tokens ? bus.step_tokens : width*64));
        const double elapsed=(prefill ? 19 : 6)+2*width+pick(8);
        speed.observe(width,prefill,elapsed);
        now+=elapsed;
        ++bus.steps;
        verify();
        for (Id id : completed) retire(id,Outcome::completed);
        scheduler.advance_round();
    }

    void poll(bool arrivals) {
        if (arrivals) {
            if (pick(20)==0) now+=125; // late poll past a defer deadline
            for (const auto* queue : {&scheduler.active(),&scheduler.waiting()}) {
                if (!queue->empty() && pick(12)==0)
                    retire(queue->at(pick(int(queue->size()))).id,Outcome::cancelled);
            }
            if (followup) {
                arrive(followup);
                followup=0;
            }
            if (jobs.empty() || (jobs.size()<10 && pick(100)<(bus.step_tokens ? 21 : 32))) {
                int session=pick(int(keys.size()));
                const auto& active=scheduler.active();
                if (!active.empty() && pick(2))
                    session=jobs.at(active[pick(int(active.size()))].id).session;
                arrive(session);
                if (pick(3)==0) arrive(session); // siblings competing for one parent
                if (pick(4)==0) arrive(pick(int(keys.size())));
            }
        }
        std::vector<Id> expired;
        for (const auto& r : scheduler.waiting())
            if (bus.admission.expired(r.arrival,now)) expired.push_back(r.id);
        for (Id id : expired) retire(id,Outcome::expired);
        dispatch();
        verify();
        if (!jobs.empty()) advance();
        verify();
    }

public:
    Simulation(EvictPolicy policy, int budget, bool v2, bool generated, unsigned seed)
        : pool(prefix_slots,prefix_limit,64,policy), speed(budget,64), rng(seed) {
        bus.step_tokens=budget;
        bus.prefix_defer_v2=v2;
        bus.prefix_defer_ms=100;
        bus.prefix_generated=generated;
        bus.admission={Gate::expire,240};
    }

    void run() {
        const int rounds=bus.prefix_generated ? 2048 : 512;
        for (int i=0;i<rounds;++i) poll(true);
        for (int i=0;i<256 && !jobs.empty();++i) poll(false);
        check(scheduler.active().empty() && scheduler.waiting().empty() && scheduler.used()==0);
        check(bus.outstanding==0 && bus.prefix_defer_active==0);
        check(bus.steps>=500 && bus.completed>0 && bus.cancelled>0 && bus.queue_expired>0);
        check(hits>0 && pool.metrics().evictions>0 && bus.prefix_defer_hits>0);
        if (bus.prefix_generated)
            check(generated_hits>0 && failed_acquires>0 && failed_retires>0 && saw_congestion);
    }
};

void admission_queues() {
    std::mt19937 rng(12003);
    LengthHistory history;
    Online speed(64,64);
    bool saw_partial=false;
    for (int i=0;i<128;++i) {
        const int sampled=1+rng()%16;
        history.add(128,sampled,rng()%4!=0);
    }
    for (int trial=0;trial<64;++trial) {
        const int width=1+rng()%3;
        const Config cfg{640,width,Policy::adaptive};
        Scheduler live(cfg), clean(cfg);
        const Admission gate{Gate::risk_shadow,100+int(rng()%600)};
        const double now=100;
        std::map<Id,Progress> progress, survivors;
        std::map<Id,double> remaining;
        auto cost=[&](const Request& r, Progress p) {
            const auto length=history.predict(r.prompt,r.limit,p.generated);
            return speed.cost(r.prompt,p.position,length.steps,width);
        };
        auto request=[&](Id id) {
            Request r{id,33+int(rng()%128),16,now-double(rng()%50),1,0,0};
            r.estimate=cost(r,{});
            return r;
        };
        // Build an independent queue that never received the cancelled jobs.
        // This keeps the candidate ID and the per-survivor draws identical.
        for (int i=0;i<width;++i) {
            const auto r=request(i+1);
            live.submit(r);
            const int generated=rng()%12;
            Progress p{generated ? r.prompt+generated-1 : int(rng()%r.prompt),
                       generated,rng()%3==0};
            progress.emplace(r.id,p);
            if (!p.cancelled) {
                clean.submit(r);
                survivors.emplace(r.id,p);
                remaining.emplace(r.id,cost(r,p));
            }
        }
        live.step(now);
        clean.step(now);
        const int count=2+rng()%5;
        for (int i=0;i<count;++i) {
            const auto r=request(width+i+1);
            live.submit(r);
            const bool cancel=i==trial%count || rng()%3==0;
            progress[r.id]={0,0,cancel};
            if (!cancel) clean.submit(r);
        }
        const auto candidate=request(100+trial);
        AdmissionSnapshot view(live,[&](Id id) { return progress.at(id); },cost);
        check(view.queue.waiting().size()==clean.waiting().size());
        for (const auto& r : view.queue.waiting()) check(!progress.at(r.id).cancelled);
        for (const auto& r : live.active())
            check(view.remaining.at(r.id)==(progress.at(r.id).cancelled ? 0 : remaining.at(r.id)));
        const double wait=gate.projected_wait(view.queue,candidate,now,view.remaining);
        check(std::isfinite(wait) && wait>=0);
        check(wait==gate.projected_wait(clean,candidate,now,remaining));
        const int expired=forecast_expirations(gate,view.queue,candidate,now,width,history,speed,view.progress);
        check(expired>=0 && expired<=Admission::draws);
        saw_partial|=expired>0 && expired<Admission::draws;
        check(expired==forecast_expirations(gate,clean,candidate,now,width,history,speed,survivors));
        check(int(live.active().size())==width && int(live.waiting().size())==count);
    }
    check(saw_partial);
}
}

int main() try {
    unsigned seed=12012;
    for (auto policy : {EvictPolicy::lru,EvictPolicy::freq,EvictPolicy::density,EvictPolicy::decay}) {
        Simulation(policy,0,false,false,seed++).run();
        Simulation(policy,0,true,false,seed++).run();
        Simulation(policy,64,true,false,seed++).run();
        if (policy==EvictPolicy::density || policy==EvictPolicy::decay)
            Simulation(policy,64,true,true,seed++).run();
    }
    admission_queues();
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
