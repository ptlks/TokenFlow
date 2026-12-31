#include "prefix_defer.hpp"
#include "service.hpp"
#include <algorithm>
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

static void test_congestion_gain() {
    const Tokens tokens(1025,1);
    const Online speed;
    const PrefixPool pool(4,1024,64);
    const PrefixJob parent{1,0,{"k",tokens},2,1025,1};
    const PrefixJob other{2,0,{"other",tokens},2,1025,1};
    const PrefixJob child{5,0,{"k",tokens},8,0,0};
    const std::vector<Id> held{child.id};
    std::array active{parent,other,other};
    active[2].id=3;
    PrefixWait wait;
    std::array waiting{PrefixCandidate{child,wait}};
    auto decide=[&](int width, int slots, double now=0, bool v2=true) {
        return prefix_holds(pool,speed,width,std::span(active).first(width),waiting,
                            now,300,0,{slots,v2});
    };

    // T06-T09: synthetic 4-slot and 2-slot boundary cases using Online's
    // deterministic cold-start costs. Vary both shared work and decode length.
    auto shared=[&](int chunks) {
        active[0].input.tokens=std::span(tokens).first(chunks*64);
        active[0].pos=chunks*64;
    };
    shared(4);
    active[0].limit=20; // R=304 > 300 (v1 over_cap), S=160, K=4, delta=40-16=24, G=160+min(300,3*4*24)=448.
    check(decide(3,4,0,false).empty() && wait.reason==DeferReason::over_cap);
    check(decide(3,4)==held && wait.congestion_entered && wait.estimate);
    check(wait.estimate->remaining_ms==304 && wait.estimate->saving_ms==160);
    check(wait.estimate->effective_saving_ms==448 && wait.estimate->decode_jobs==3);
    check(wait.estimate->decision_width==3 && wait.estimate->decision_waiting==1);
    check(wait.estimate->parent_produced==1 && !wait.estimate->parent_prefill_left);
    // Once congestion mode is entered, dropping pressure alone keeps the wait
    // active if R < G still holds (width=2: R=266 < G=272); only when R genuinely exceeds G does it release (width=1: R=228 > G=152).
    check(decide(2,4,10)==held && wait.congestion_entered && wait.deadline_ms==600);
    check(decide(1,4,15).empty() && wait.reason==DeferReason::revised);
    check(decide(3,4,16).empty() && wait.deadline_ms==600 && wait.congestion_entered);

    wait={};
    shared(9);
    active[0].limit=39; // Even G=660 cannot buy a 608 ms wait.
    check(decide(3,4).empty() && wait.reason==DeferReason::over_cap && !wait.entered);
    active[0].produced=0;
    active[0].pos-=64;
    active[0].limit=19; // A parent in prefill only gets the v1 budget.
    check(decide(3,4).empty() && wait.estimate && wait.estimate->budget_ms==300);
    check(wait.estimate->decode_jobs==2 && wait.estimate->parent_prefill_left==64);
    check(wait.estimate->effective_saving_ms==wait.estimate->saving_ms);
    active[0].limit=1;
    check(decide(3,4)==held && !wait.congestion_entered && wait.deadline_ms==300);

    wait={};
    active[0]=parent;
    shared(7);
    // At width=1, mixed=25, decode=12, delta=13: S=175, G=175+7*13=266.
    // Use R=252 (limit=22): v1 low_gain/over_cap fails (252>=175), v2 succeeds (252<266).
    active[0].limit=22;
    check(decide(1,4).empty() && wait.reason==DeferReason::low_gain);
    check(decide(1,2)==held && wait.congestion_entered && wait.estimate && wait.estimate->decode_jobs==1);
    check(wait.estimate->effective_saving_ms==266 && wait.deadline_ms==600);
    active[0].cancelled=true;
    check(decide(1,2,20).empty() && wait.reason==DeferReason::cancelled);
    active[0].cancelled=false;
    check(decide(1,2,21).empty() && wait.defer_ms==20);

    // When v1 already succeeds under pressure, stay in pure v1 (no premature v2 upgrade).
    wait={};
    active[0]=parent;
    shared(7);
    active[0].limit=5; // R=48 < S=175 and <= 300.
    check(decide(1,2)==held && !wait.congestion_entered && wait.deadline_ms==300);

    wait={};
    shared(6);
    // At width=1, K=6, S=150, G=150+6*13=228. R=228 (limit=20) is not profitable.
    active[0].limit=20;
    check(decide(1,2).empty() && wait.reason==DeferReason::low_gain && !wait.entered);
    shared(16);
    // At width=1, K=16, S=400, G=400+min(300,16*13)=608.
    active[0].limit=52;
    check(decide(1,2).empty() && wait.reason==DeferReason::over_cap);
    active[0].limit=51; // R=600 fits both <608 and <=600.
    check(decide(1,2)==held && wait.estimate && wait.estimate->remaining_ms==600);
    check(decide(1,2,1).empty() && wait.reason==DeferReason::revised);

    // T14-T15: zero incremental saving, mixed<=decode, uncapped and saturated externality.
    check(prefix_congestion_gain(0,0,3,40,16,300)==0 && prefix_congestion_gain(50,2,0,40,16,300)==50);
    check(prefix_congestion_gain(50,2,3,16,20,300)==50);
    check(prefix_congestion_gain(160,4,3,40,16,300)==448 && prefix_congestion_gain(500,10,3,80,26,300)==800);
    check(prefix_congestion_gain(500,10,3,80,26,17)==517);
    PrefixPool cached(2,1024,64);
    auto trim=[](int,int) { return true; };
    const std::array needs{child.input};
    int slot=cached.acquire(needs,1024,trim)[0].slot;
    cached.retire(slot,child.input,1024,trim);
    wait={};
    active[0]=parent;
    check(prefix_holds(cached,speed,3,active,waiting,0,300,0,{4,true}).empty());
    check(!wait.entered && wait.estimate && !wait.estimate->effective_saving_ms);

    // After v1 expires, skip only the prefill parent. A larger but infeasible
    // saving must not mask the feasible decoding parent, in either scan order.
    active[0].produced=0;
    active[0].pos=961;
    active[1].input=parent.input;
    active[1].limit=39;
    active[2].input={"k",std::span(tokens).first(128)};
    for (int i=0;i<2;++i) {
        wait={};
        check(decide(3,4,700)==held && wait.parent==3 && wait.deadline_ms==1300);
        check(wait.estimate && wait.estimate->decode_jobs==2);
        std::ranges::reverse(active);
    }
}

static void test_congestion_budget() {
    const Tokens tokens(129,1);
    const PrefixPool pool(4,256,64);
    const Online speed;
    const PrefixJob parent{1,0,{"k",tokens},2,129,1};
    const PrefixJob other{2,0,{"other",tokens},2,129,1};
    const PrefixJob child{4,50,{"k",tokens},8,0,0,false,137};
    PrefixWait wait;
    std::array waiting{PrefixCandidate{child,wait}};
    std::array active{parent};
    const std::vector<Id> held{child.id};
    auto decide=[&](double now, int expire=0, int free_kv=-1, int defer=300) {
        return prefix_holds(pool,speed,1,active,waiting,now,defer,expire,{2,true,free_kv});
    };

    // T01: the second switch alone cannot even start an estimate.
    check(decide(50,0,-1,0).empty());
    check(!wait.entered && !wait.congestion_entered && !wait.estimate &&
          wait.reason==DeferReason::none && !wait.started_ms && !wait.deadline_ms);

    // T10-T13: natural queueing consumes admission time, never the 2D clock.
    check(decide(800)==held && wait.congestion_entered && wait.started_ms==800);
    check(wait.deadline_ms==1400 && wait.estimate && wait.estimate->budget_ms==600);
    check(decide(1388)==held && wait.deadline_ms==1400 && wait.estimate->budget_ms==12);
    check(decide(1400).empty() && wait.reason==DeferReason::timeout);
    check(wait.defer_ms==600 && !wait.overrun_ms && decide(1500).empty());
    wait={};
    check(decide(800,762)==held && wait.deadline_ms==812);
    check(decide(815,762).empty() && wait.reason==DeferReason::timeout);
    check(wait.defer_ms==15 && wait.overrun_ms==3);
    wait={};
    check(decide(800,761).empty() && !wait.entered && wait.reason==DeferReason::over_cap);
    check(decide(811,761).empty() && !wait.entered);

    // T19: a full scheduler, an earlier FCFS request (even unkeyed), or
    // insufficient KV all postpone the first opportunity to take a slot.
    wait={};
    std::array full{parent,other};
    check(prefix_holds(pool,speed,2,full,waiting,60,300,0,{2,true}).empty());
    check(!wait.entered && !wait.started_ms);
    PrefixWait prior;
    std::array queue{PrefixCandidate{other,prior},PrefixCandidate{child,wait}};
    for (auto key : {"other",""}) {
        queue[0].job.input.key=key;
        check(prefix_holds(pool,speed,1,active,queue,70,300,0,{2,true}).empty());
        check(!wait.entered && !wait.congestion_entered);
    }
    check(decide(80,0,136).empty() && !wait.entered);
    check(decide(800,0,137)==held && wait.started_ms==800 && wait.deadline_ms==1400);

    // The earlier unkeyed job leaves a second slot, but must reserve KV.
    wait={};
    queue[0].job.reserve=100;
    check(prefix_holds(pool,speed,1,active,queue,60,300,0,{3,true,236}).empty());
    check(!wait.entered);
    check(prefix_holds(pool,speed,1,active,queue,70,300,0,{3,true,237})==held);
    check(wait.active() && !wait.congestion_entered && wait.deadline_ms==350);

    // The held job claims the only matching parent. Cancelling it frees
    // the binding without consuming a slot or the successor's KV budget.
    wait={};
    prior={};
    queue[0].job=child;
    queue[0].job.id=3;
    check(prefix_holds(pool,speed,1,active,queue,800,300,0,{2,true,137})==
          std::vector<Id>{3});
    check(prior.congestion_entered && prior.parent==parent.id);
    check(prior.estimate && prior.estimate->decision_waiting==2);
    check(!wait.entered && !wait.estimate && !wait.parent);
    queue[0].job.cancelled=true;
    check(prefix_holds(pool,speed,1,active,queue,810,300,0,{2,true,137})==held);
    check(prior.reason==DeferReason::cancelled && wait.started_ms==810);

    // T21: count exactly the active-state edges used by the server. A new
    // matching parent and a full scheduler must not rebind or restart a wait.
    wait={};
    auto better=parent;
    better.id=3;
    std::array running{parent,other,better};
    Channel bus;
    PrefixAccounting accounting;
    auto step=[&](int width, double now) {
        auto result=prefix_holds(pool,speed,width,std::span(running).first(width),
                                 waiting,now,300,0,{3,true});
        accounting.observe(bus,wait);
        return result;
    };
    check(step(1,100)==held && !wait.congestion_entered && wait.deadline_ms==350);
    running[0].limit=3;
    check(step(3,330)==held && wait.congestion_entered && wait.deadline_ms==700);
    check(step(3,500)==held && wait.deadline_ms==700 && wait.started_ms==100);
    check(wait.parent==1 && bus.prefix_deferred==1 && bus.prefix_defer_active==1);
    check(step(3,701).empty() && wait.reason==DeferReason::timeout && wait.overrun_ms==1);
    check(step(2,702).empty() && bus.prefix_deferred==1 && bus.prefix_defer_active==0);
    check(wait.parent==1 && bus.prefix_defer_timeout==1 && bus.prefix_defer_revised==0);

    // A late first pressure observation can only use the *remaining* 2D
    // budget, even if the original arrival-based window is already spent.
    wait={};
    accounting={};
    check(step(1,100)==held && !wait.congestion_entered);
    check(step(2,400)==held && wait.deadline_ms==700 && wait.estimate);
    check(wait.estimate->budget_ms==300 && wait.started_ms==100);
    release_prefix_wait(wait,DeferReason::completed,405);
    accounting.observe(bus,wait);
    check(step(2,406).empty() && bus.prefix_deferred==2 && bus.prefix_defer_active==0);
    check(bus.prefix_defer_completed==1 && bus.prefix_defer_timeout==1);
}

static void test_exclusive_parent() {
    const Tokens tokens(129,1);
    const PrefixPool pool(4,256,64);
    const Online speed;
    const PrefixJob parent{1,0,{"k",tokens},2,129,1};
    const PrefixJob child{3,0,{"k",tokens},8,0,0};
    std::array parents{parent,parent};
    parents[1].id=2;
    parents[1].limit=3;
    PrefixWait first, second;
    std::array queue{PrefixCandidate{child,first},PrefixCandidate{child,second}};
    queue[1].job.id=4;
    const auto one=std::span(parents).first(1);
    check(prefix_holds(pool,speed,1,one,queue,0,300)==std::vector<Id>{3});
    check(first.active() && first.parent==1 && !second.entered && !second.estimate);

    // The owner can be behind a newly eligible candidate in scheduler order.
    first={};
    check(prefix_holds(pool,speed,1,one,std::span(queue).last(1),10,300)==std::vector<Id>{4});
    check(prefix_holds(pool,speed,1,one,queue,20,300)==std::vector<Id>{4});
    check(!first.entered && second.parent==1 && second.started_ms==10);
    check(prefix_holds(pool,speed,2,parents,queue,30,300)==std::vector<Id>{3,4});
    check(first.parent==2 && second.parent==1 && second.started_ms==10);

    // A cancelled owner later in the queue cannot block a new claim.
    first={};
    queue[1].job.cancelled=true;
    check(prefix_holds(pool,speed,1,one,queue,40,300)==std::vector<Id>{3});
    check(first.parent==1 && second.reason==DeferReason::cancelled);

    // An expired v1 wait may upgrade under pressure only if its parent
    // remains available. Test both orders at the original deadline.
    queue[1].job.cancelled=false;
    for (int owner : {0,1}) {
        first={};
        second={};
        check(prefix_holds(pool,speed,1,one,std::span(queue).subspan(owner,1),10,300).size()==1);
        check(prefix_holds(pool,speed,1,one,queue,300,300,0,{2,true})==std::vector<Id>{3});
        check(first.active() && first.congestion_entered && first.parent==1);
        check(!second.active() && second.reason==(owner ? DeferReason::timeout : DeferReason::none));
    }
}

static void test_cancel_reason() {
    const Tokens tokens(129,1);
    const PrefixPool pool(2,256,64);
    const Online speed;
    const PrefixJob parent{1,0,{"k",tokens},2,129,1};
    const PrefixJob child{2,0,{"k",tokens},8,0,0};
    check(defer_cancel_reason(PrefixWait{},300)==DeferReason::cancelled);
    for (double now : {99.0,100.0,105.0}) {
        const auto expected=now<100 ? DeferReason::cancelled : DeferReason::timeout;
        for (bool cancel_child : {false,true}) {
            std::array active{parent};
            PrefixWait wait;
            std::array queue{PrefixCandidate{child,wait}};
            Channel bus;
            PrefixAccounting accounting;
            check(prefix_holds(pool,speed,1,active,queue,10,100,500)==std::vector<Id>{2});
            accounting.observe(bus,wait);
            check(defer_cancel_reason(wait,now)==expected && bus.prefix_defer_active==1);
            queue[0].job.cancelled=cancel_child;
            active[0].cancelled=!cancel_child;
            check(prefix_holds(pool,speed,1,active,queue,now,100,500).empty());
            check(wait.reason==expected && wait.defer_ms==now-10);
            check(wait.overrun_ms==std::max(0.0,now-100));
            accounting.observe(bus,wait);
            release_prefix_wait(wait,defer_cancel_reason(wait,now+1),now+1);
            accounting.observe(bus,wait);
            check(wait.reason==expected && bus.prefix_deferred==1 && bus.prefix_defer_active==0);
            check(bus.prefix_defer_timeout==(now>=100) && bus.prefix_defer_cancelled==(now<100));
        }
    }
}

int main() {
    test_congestion_gain();
    test_congestion_budget();
    test_exclusive_parent();
    test_cancel_reason();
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
