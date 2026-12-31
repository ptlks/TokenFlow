#include "prefix_defer.hpp"
#include <array>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>

using namespace flow;
using Tokens=std::vector<std::int32_t>;

static void check(bool ok, std::source_location at=std::source_location::current()) {
    if (!ok) throw std::runtime_error("prefix defer invariant at line "+std::to_string(at.line()));
}

int main() {
    const Tokens tokens(129,1);
    const PrefixPool pool(3,256,64);
    const Online speed;
    const PrefixJob parent{1,0,{"k",tokens},2,129,1};
    const PrefixJob child{2,0,{"k",tokens},8,0,0};
    std::array active{parent};
    PrefixWait wait;
    std::array waiting{PrefixCandidate{child,wait}};
    auto holds=[&](double now, int cap=300, int expire=0) {
        return prefix_holds(pool,speed,2,active,waiting,now,cap,expire);
    };
    const std::vector<Id> only_child{2};
    check(std::string(defer_reason_name(DeferReason::over_cap))=="over_cap");
    check(std::string(defer_reason_name(DeferReason::low_gain))=="low_gain");
    check(holds(0,0).empty() && !wait.entered && !wait.estimate);
    for (int n : {31,32,62,63,64}) {
        Tokens other=tokens;
        other[n]=2;
        PrefixPool::Input in{"k",other};
        check(PrefixPool(1,256).reusable(parent.input,in)==(n>=32 ? n : 0));
        check(pool.reusable(parent.input,in)==(n>=64 ? 64 : 0));
        check(PrefixPool(1,256,31).reusable(parent.input,in)==(n>=62 ? 62 : 0));
        auto variant=child;
        variant.input=in;
        check(prefix_estimate(pool,speed,2,parent,variant,0).has_value()==(n>=64));
        auto aligned=prefix_estimate(PrefixPool(1,256,31),Online(0,31),2,parent,variant,0);
        check(aligned.has_value()==(n>=62));
        if (aligned) check(aligned->saving_ms==64);
    }
    for (auto key : {"","other"}) {
        waiting[0].job.input.key=key;
        check(holds(0).empty() && !wait.entered);
    }
    waiting[0].job=child;
    active[0].id=3;
    check(holds(0).empty());
    active[0]=parent;
    active[0].cancelled=true;
    check(holds(0).empty());
    active[0]=parent;

    // Two 64-token chunks can be skipped. The parent still needs one decode.
    check(holds(0,13).empty() && wait.reason==DeferReason::over_cap && !wait.entered);
    check(holds(0,14)==only_child && wait.active() && wait.parent==1);
    check(wait.estimate && wait.estimate->remaining_ms==14 && wait.estimate->saving_ms==64);
    check(holds(1,300).empty() && wait.reason==DeferReason::revised && wait.deadline_ms==14);
    check(holds(2).empty() && wait.defer_ms==1);
    wait={};
    active[0].pos=64;
    active[0].produced=0;
    active[0].limit=1;
    check(holds(0).empty() && wait.reason==DeferReason::low_gain);
    check(wait.estimate && wait.estimate->remaining_ms==wait.estimate->saving_ms);
    active[0].limit=2;
    check(holds(0).empty() && wait.estimate && wait.estimate->remaining_ms>wait.estimate->saving_ms);
    active[0]=parent;
    check(holds(1)==only_child && wait.active());
    active[0].limit=6;
    check(holds(2).empty() && wait.reason==DeferReason::revised);
    active[0]=parent;
    check(holds(3).empty() && wait.reason==DeferReason::revised);

    // A better parent appearing later cannot replace an existing binding.
    wait={};
    waiting[0].job.id=4;
    std::array parents{parent,parent};
    parents[0].limit=3;
    parents[1].id=3;
    check(prefix_holds(pool,speed,2,parents,waiting,0,300)==std::vector<Id>{4});
    check(wait.parent==3);
    parents[0].limit=2;
    parents[1].limit=3;
    check(prefix_holds(pool,speed,2,parents,waiting,1,300)==std::vector<Id>{4});
    check(wait.parent==3 && wait.estimate && wait.estimate->remaining_ms==28);
    parents[1].cancelled=true;
    check(prefix_holds(pool,speed,2,parents,waiting,2,300).empty());
    check(wait.reason==DeferReason::cancelled && wait.parent==3);
    waiting[0].job=child;

    // A ready prefix competes with the parent, even on a retry of one turn.
    PrefixPool cached(2,256,64);
    auto trim=[](int,int) { return true; };
    const std::array needs{child.input};
    auto slot=cached.acquire(needs,256,trim)[0].slot;
    cached.retire(slot,{"k",tokens,10},256,trim);
    wait={};
    check(prefix_holds(cached,speed,2,active,waiting,0,300).empty());
    check(!wait.entered && wait.estimate && wait.estimate->saving_ms==0);
    slot=cached.acquire(needs,256,trim)[0].slot;
    cached.retire(slot,{"k",tokens,10},64,trim);
    check(prefix_holds(cached,speed,2,active,waiting,1,300)==only_child);
    check(wait.estimate && wait.estimate->saving_ms==32);
    slot=cached.acquire(needs,256,trim)[0].slot;
    cached.retire(slot,{"k",tokens,11},256,trim);
    check(prefix_holds(cached,speed,2,active,waiting,2,300).empty());
    check(wait.reason==DeferReason::revised && wait.defer_ms==1);

    // A same-batch exclusion does not start the clock or bind a parent.
    // The first keyed job and unrelated work can both enter this round.
    PrefixWait first, second, third;
    auto unrelated=child;
    unrelated.id=3;
    unrelated.input.key="other";
    std::array batch{PrefixCandidate{parent,first},PrefixCandidate{child,second},
                     PrefixCandidate{unrelated,third}};
    check(prefix_holds(pool,speed,2,{},batch,0,0).empty());
    auto held=prefix_holds(pool,speed,2,{},batch,0,300);
    check(held==only_child && !first.entered && !second.entered && !third.entered);
    check(second.reason==DeferReason::batch && !second.parent);
    Scheduler scheduler({1024,2,Policy::fcfs});
    for (Id id=1;id<=3;++id) scheduler.submit({id,129,8,0,100,0,0});
    scheduler.step(0,held);
    check(scheduler.active().size()==2 && scheduler.active()[0].id==1 && scheduler.active()[1].id==3);
    check(scheduler.waiting().size()==1 && scheduler.waiting()[0].id==2);
    check(prefix_holds(pool,speed,2,{},batch,300,300).empty());
    batch[0].job.cancelled=true;
    check(prefix_holds(pool,speed,2,{},batch,1,300).empty());
    batch[0].job=parent;
    check(prefix_holds(pool,speed,2,active,std::span(batch).subspan(1),2,300)==only_child);
    check(second.entered && second.started_ms==2 && second.deadline_ms==300);
    // An unrelated job behind an active wait also gets a free slot.
    scheduler.remove(3);
    scheduler.submit({4,129,8,2,100,0,0});
    scheduler.step(2,only_child);
    check(scheduler.active().size()==2 && scheduler.active()[1].id==4);
    check(scheduler.waiting().size()==1 && scheduler.waiting()[0].id==2);
    release_prefix_wait(second,DeferReason::completed,3);
    check(prefix_holds(pool,speed,2,{},batch,4,300).empty());

    // A short final decode still fits just before the deadline. The next
    // decision or the retirement notification may arrive a whole batch late.
    Online fast;
    for (int i=0;i<3;++i) fast.observe(2,false,1);
    wait={};
    Online tiny;
    for (int i=0;i<30;++i) tiny.observe(2,false,0.01);
    check(prefix_holds(pool,tiny,2,active,waiting,299.875,300)==only_child);
    check(prefix_holds(pool,tiny,2,active,waiting,300,300).empty());
    check(wait.reason==DeferReason::timeout && wait.defer_ms==0.125 && !wait.overrun_ms);
    for (auto reason : {DeferReason::timeout,DeferReason::completed,DeferReason::cancelled}) {
        for (double end : {300.0,300.25,347.0}) {
            wait={};
            check(prefix_holds(pool,fast,2,active,waiting,290,300)==only_child);
            if (reason==DeferReason::timeout) check(holds(end).empty());
            else release_prefix_wait(wait,reason,end);
            check(wait.entered && !wait.active() && wait.reason==reason);
            check(wait.defer_ms==end-290 && wait.overrun_ms==end-300);
            release_prefix_wait(wait,DeferReason::cancelled,end+1);
            check(holds(end+2,1000).empty() && wait.reason==reason && wait.defer_ms==end-290);
        }
    }
    wait={};
    waiting[0].job.arrival=50;
    check(holds(60,300,23).empty() && wait.reason==DeferReason::over_cap);
    check(holds(60,300,24)==only_child && wait.deadline_ms==74);
    check(holds(74,300,24).empty() && wait.reason==DeferReason::timeout);
    wait={};
    check(holds(60,24,300)==only_child && wait.deadline_ms==74);
    active[0].cancelled=true;
    check(holds(61).empty() && wait.reason==DeferReason::cancelled && wait.defer_ms==1);
    active[0]=parent;
    waiting[0].job=child;

    // Vary the remaining work, queue age and retirement order. Once the
    // parent is bound neither a new prediction nor a new parent may renew it.
    std::mt19937 rng(4321);
    for (int run=0;run<1000;++run) {
        wait={};
        const int cap=1+rng()%300, expire=1+rng()%400;
        double now=rng()%30;
        bool released=false;
        int entries=0;
        while (now<450) {
            active[0].limit=2+rng()%6;
            const bool before=wait.active();
            if (before && rng()%5==0)
                release_prefix_wait(wait,rng()%2 ? DeferReason::completed : DeferReason::cancelled,now);
            auto result=holds(now,cap,expire);
            if (!before && wait.active()) ++entries;
            check(entries<=1 && (result==only_child)==wait.active());
            if (released) check(result.empty());
            if (wait.active()) {
                check(wait.entered && wait.parent==parent.id && wait.deadline_ms==std::min(cap,expire));
                check(now<wait.deadline_ms && wait.estimate &&
                      wait.estimate->remaining_ms<=wait.deadline_ms-now &&
                      wait.estimate->remaining_ms<wait.estimate->saving_ms);
            } else if (before) {
                check(wait.defer_ms==now-wait.started_ms);
                check(wait.overrun_ms==std::max(0.0,now-wait.deadline_ms));
                released=true;
            }
            now+=1+rng()%50;
        }
        check(!wait.active());
    }
}
