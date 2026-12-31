#include "scheduler.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <random>
#include <source_location>
#include <string>
#include <stdexcept>

using namespace flow;

void check(bool condition, std::source_location at = std::source_location::current()) {
    if (!condition) throw std::runtime_error("invariant violated at line "+std::to_string(at.line()));
}

Scheduler scenario(Policy policy, double late = 70, bool cooldown = false) {
    Scheduler engine({8192, 4, policy,4,2000,true,cooldown});
    engine.submit({1, 4000, 96, 0, 300, 300, 400});
    engine.submit({2, 2000, 48, 0, 100, 100, 120});
    engine.step(0);
    engine.submit({3, 3500, 84, 1, 200, 150, 250});
    engine.submit({4, 1000, 24, 1, 50, 20, late});
    engine.step(1);
    return engine;
}

int main() {
    const std::array<Id,2> deferred{1,3};
    Scheduler filtered({100,3,Policy::fcfs});
    for (Id id=1;id<=5;++id) filtered.submit({id,10,10,0,10,1,10});
    filtered.step(0,deferred);
    check(filtered.active().size()==3 && filtered.active()[0].id==2 &&
          filtered.active()[1].id==4 && filtered.active()[2].id==5);
    check(filtered.waiting().size()==2 && filtered.waiting()[0].id==1 &&
          filtered.waiting()[0].skips==3 && filtered.waiting()[1].id==3 &&
          filtered.waiting()[1].skips==2 && filtered.metrics().reorders==3);
    filtered.remove(2);
    filtered.remove(4);
    filtered.step(1,deferred);
    check(filtered.active().size()==1);
    filtered.step(2);
    check(filtered.active()[1].id==1 && filtered.active()[2].id==3);
    check(!filtered.metrics().bypasses && !filtered.metrics().opportunities &&
          !filtered.metrics().blocked_rounds && !filtered.metrics().observed_rounds);
    Scheduler tight({100,4,Policy::fcfs});
    tight.submit({9,69,1,0,10,1,10});
    tight.submit({1,59,1,0,10,1,10});
    tight.submit({2,39,1,0,10,1,10});
    tight.submit({4,9,1,0,10,1,10});
    tight.step(0,deferred);
    check(tight.active().size()==1 && tight.waiting().size()==3 && tight.metrics().opportunities==1 &&
          !tight.metrics().bypasses);
    tight.remove(9);
    tight.step(1,deferred);
    check(tight.used()==50 && tight.waiting().front().skips==2 && !tight.metrics().bypasses);
    {
        const std::array<Id,1> head_deferred{1};
        Scheduler stalled({200,4,Policy::fcfs});
        stalled.submit({10,99,1,0,10,1,10}); // admitted, reserves 100 KV
        stalled.step(0);
        check(stalled.used()==100);
        stalled.submit({1,9,1,0,10,1,10});    // deferred
        stalled.submit({2,100,1,0,10,1,10});  // eligible, 101 > 100 free
        stalled.submit({3,49,1,0,10,1,10});   // eligible, 50 <= 100 free
        stalled.step(1,head_deferred);
        check(stalled.active().size()==1 && stalled.waiting().size()==3);
        check(stalled.metrics().opportunities==1 && stalled.metrics().bypasses==0);
        check(stalled.waiting()[0].id==1 && stalled.waiting()[1].id==2 &&
              stalled.waiting()[2].id==3);
    }
    for (double invalid_now : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()}) {
        Scheduler guard({100,2,Policy::fcfs});
        guard.submit({1,9,1,0,10,1,10});
        bool rejected=false;
        try { guard.step(invalid_now); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected && guard.active().empty() && guard.waiting().size()==1);
        rejected=false;
        try { guard.step(invalid_now,{}); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected && guard.active().empty() && guard.waiting().size()==1);
    }
    {
        Scheduler guard({100,2,Policy::fcfs});
        guard.submit({1,49,1,0,10,1,10});
        guard.step(0);
        check(guard.active().size()==1);
        for (double invalid_early : {std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity(),
                                     -std::numeric_limits<double>::infinity(), -1.0}) {
            bool rejected=false;
            try { guard.update(1,invalid_early); }
            catch (const std::invalid_argument&) { rejected=true; }
            check(rejected);
        }
    }
    for (auto policy : {Policy::sjf,Policy::hrrn,Policy::fit,Policy::guarded,Policy::bounded,Policy::adaptive}) {
        Scheduler other_policy({100,2,policy});
        other_policy.step(0,{});
        bool rejected=false;
        try { other_policy.step(0,deferred); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
    Scheduler fill({100,4,Policy::guarded});
    for (Id id=1; id<=4; ++id) fill.submit({id,10,10,0,10,1,10});
    fill.step(0);
    check(fill.active().size()==4 && fill.waiting().empty());
    check(scenario(Policy::fcfs).used() == 6144);
    check(scenario(Policy::fit, 90).used() == 7168);
    check(scenario(Policy::guarded, 90).used() == 6144);
    Scheduler cold({8192,4,Policy::guarded});
    for (auto req : {Request{1,4000,96,0,300,0,0},Request{2,2000,48,0,100,0,0},
                     Request{3,3500,84,0,200,0,0},Request{4,1000,24,0,50,0,0}})
        cold.submit(req);
    cold.step(0);
    check(cold.used()==6144);
    auto engine = scenario(Policy::guarded);
    check(engine.used() == 7168 && engine.metrics().bypasses == 1);
    engine.remove(2);
    engine.step(101);
    check(engine.metrics().blocked_rounds == 1);
    engine.remove(4);
    engine.step(131);
    check(engine.metrics().margin > 0.2 && engine.active().back().id == 3);
    check(!engine.remove(4));
    auto protected_queue = scenario(Policy::guarded,70,true);
    protected_queue.remove(2);
    protected_queue.step(101);
    protected_queue.remove(4);
    protected_queue.step(131);
    protected_queue.remove(3);
    protected_queue.submit({5,2000,48,132,100,100,120});
    protected_queue.submit({6,3500,84,132,200,150,250});
    protected_queue.submit({7,1000,24,132,50,20,60});
    protected_queue.step(132);
    protected_queue.step(133);
    check(protected_queue.waiting().size()==2);
    protected_queue.remove(6);
    protected_queue.submit({8,3500,84,134,200,150,250});
    protected_queue.remove(7);
    protected_queue.submit({9,1000,24,134,50,20,60});
    protected_queue.step(134);
    check(protected_queue.active().back().id==9 && protected_queue.waiting().front().id==8);
    auto other = scenario(Policy::guarded);
    other.remove(1);
    other.step(101);
    check(other.metrics().blocked_rounds == 0 && other.waiting().empty());
    auto cancelled = scenario(Policy::guarded);
    check(cancelled.remove(3));
    cancelled.step(110);
    check(cancelled.waiting().empty());
    auto aged = scenario(Policy::guarded, 90);
    aged.remove(4);
    aged.submit({5, 128, 8, 2010, 10, 5, 15});
    aged.step(2010);
    check(aged.waiting().size() == 2);
    Scheduler capped({100, 4, Policy::guarded, 1});
    capped.submit({1, 69, 1, 0, 100, 90, 120});
    capped.submit({2, 49, 1, 0, 100, 90, 120});
    capped.submit({3, 9, 1, 0, 4, 2, 6});
    capped.submit({4, 9, 1, 0, 4, 2, 6});
    capped.step(0);
    capped.step(1);
    check(capped.metrics().bypasses == 1 && capped.waiting().size() == 2);
    for (auto invalid : {Request{1, 5, 5, 0, 10, 1, 11}, Request{9, 90, 11, 0, 10, 1, 11}}) {
        bool rejected = false;
        try { capped.submit(invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected);
    }
    for (auto policy : {Policy::sjf, Policy::hrrn}) {
        Scheduler scheduler({100, 1, policy});
        scheduler.submit({1, 2, 10, 0, 100, 70, 110});
        scheduler.submit({2, 5, 8, 99, 10, 5, 20});
        scheduler.step(100);
        check(scheduler.active().front().id == (policy == Policy::sjf ? 2u : 1u));
    }
    for (int limit : {0, 1, 4}) {
        Scheduler bounded({100, 4, Policy::bounded, limit});
        bounded.submit({1,69,1,0,9,0,0});
        bounded.submit({2,49,1,1,10,0,0});
        for (Id id=3; id<=12; ++id) bounded.submit({id,9,1,1,1,0,0});
        bounded.step(1);
        for (int tick=2; tick<=8; ++tick) {
            auto active = bounded.active();
            for (auto req : active) if (req.id != 1) bounded.remove(req.id);
            bounded.step(tick);
        }
        check(bounded.waiting().front().id == 2 && bounded.waiting().front().skips == limit);
        check(bounded.metrics().bypasses == limit);
        bounded.remove(1);
        bounded.step(9);
        check(bounded.active().front().id == 2);
    }
    for (int limit : {0,1,4}) {
        Scheduler adaptive({100,1,Policy::adaptive,limit,100});
        adaptive.submit({1,20,20,0,100,0,0});
        adaptive.submit({2,20,20,1,10,0,0});
        adaptive.step(2);
        check(adaptive.active().front().id == (limit ? 2u : 1u));
        check(adaptive.metrics().reorders == (limit ? 1 : 0));
        check(adaptive.metrics().bypasses == 0);
        adaptive.remove(adaptive.active().front().id);
        adaptive.submit({3,20,20,100,1,0,0});
        adaptive.step(101);
        check(adaptive.active().front().id != 3);
    }
    Scheduler idle({100,2,Policy::adaptive});
    idle.submit({1,20,20,0,100,0,0});
    idle.submit({2,20,20,0,10,0,0});
    idle.step(0);
    check(idle.active().size()==2 && idle.metrics().reorders==0);
    std::mt19937 rng(2026);
    // On any pass after the first, an older job that fits right now must
    // still fit after the new job, unless an even earlier one wins first.
    for (int slots : {1,2,4}) {
        Config cfg{100,slots,Policy::adaptive};
        cfg.protect_ready = true;
        Scheduler turn(cfg);
        for (Id tick=1; tick<=3000; ++tick) {
            if (!turn.active().empty()) turn.remove(turn.active()[rng()%turn.active().size()].id);
            if (turn.waiting().size()<20)
                for (Id k=0;k<3;++k)
                    turn.submit({3*tick+k,1+int(rng()%95),1,double(tick),1+double(rng()%100),0,0});
            auto before = turn.waiting();
            int free = cfg.capacity-turn.used();
            auto running = turn.active().size();
            turn.step(tick);
            check(!turn.active().empty() && turn.used()<=cfg.capacity && int(turn.active().size())<=slots);
            for (auto pos=running;pos<turn.active().size();++pos) {
                auto& winner = turn.active()[pos];
                auto chosen = std::ranges::find(before,winner.id,&Request::id);
                check(chosen!=before.end() && winner.skips<=4);
                for (auto it=before.begin();it!=chosen;++it) {
                    if (it->skips && it->reserve()<=free) {
                        check(int(pos)+1<slots);
                        check(it->reserve()<=free-winner.reserve());
                    }
                    ++it->skips;
                }
                free-=winner.reserve();
                before.erase(chosen);
            }
        }
    }
    for (auto policy : {Policy::fcfs, Policy::sjf, Policy::hrrn, Policy::fit, Policy::guarded, Policy::bounded, Policy::adaptive}) {
        Scheduler scheduler({100, 4, policy});
        for (Id tick = 1; tick <= 2000; ++tick) {
            if (!scheduler.active().empty()) scheduler.remove(scheduler.active()[rng()%scheduler.active().size()].id);
            scheduler.submit({tick, 1 + int(rng()%80), 20, double(tick), 10, 5, 15});
            scheduler.step(tick);
            check(scheduler.used() <= 100 && scheduler.active().size() <= 4);
            if (policy == Policy::bounded || policy == Policy::guarded || policy == Policy::adaptive) {
                for (const auto& req : scheduler.active()) check(req.skips <= 4);
                for (const auto& req : scheduler.waiting()) check(req.skips <= 4);
            }
        }
    }
    std::cout << "Scheduling scenarios and 23000 randomized steps passed\n";
}
