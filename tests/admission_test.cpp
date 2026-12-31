#include "admission.hpp"
#include "scenarios.hpp"
#include <iostream>
#include <limits>
#include <random>
#include <source_location>
#include <stdexcept>

using namespace flow;
void check(bool condition, std::source_location at = std::source_location::current()) {
    if (!condition) throw std::runtime_error("admission test at line " + std::to_string(at.line()));
}
Request job(Id id, int reserve, double ms, double arrival=0) {
    return {id,reserve-1,1,arrival,ms,0,0};
}

int main() {
    auto gate = Admission::parse("2000","");
    check(gate.mode==Gate::predict && !gate.expired(10,2009.999) && gate.expired(10,2010));
    check(!Admission::parse("0","off").expired(0,100000));
    check(Admission::parse("45","expire").limit_ms==45);
    auto shadow = Admission::parse("2000","shadow");
    check(shadow.estimates() && !shadow.deny_forecast(2500) && shadow.expired(0,2000));
    check(gate.estimates() && gate.deny_forecast(2000) && !gate.deny_forecast(1999.9));
    auto observe = Admission::parse("50","risk-shadow");
    auto consensus = Admission::parse("50","consensus");
    check(observe.scenarios() && !observe.deny_forecast(60,32));
    check(consensus.estimates() && !consensus.deny_forecast(49.99,32));
    check(!consensus.deny_forecast(50,23) && consensus.deny_forecast(50,24));
    {
        Scheduler live({100,1,Policy::adaptive});
        Request busy{1,4,12,0,60,0,0};
        Request target{2,4,12,0,60,0,0};
        live.submit(busy);
        live.step(0);
        LengthHistory h;
        Online speed;
        auto sample = [&] {
            return forecast_expirations(observe,live,target,0,1,h,speed,{{1,{4,1,false}}});
        };
        check(sample()==32);  // no history, all costs run up to the cap
        for (int i=0;i<8;++i) {
            h.add(4,3,true);
            h.add(4,10,true);
        }
        // 16 samples cost two more tokens (24 ms), 16 cost nine (108 ms).
        check(sample()==16 && sample()==16);
        check(forecast_expirations(observe,live,target,0,1,h,speed,{{1,{4,1,true}}})==0);
        check(live.active().size()==1 && live.waiting().empty());
        // Sampled durations change the release time but not SJF priority.
        Scheduler ordered({100,1,Policy::sjf});
        ordered.submit(job(3,10,5));
        check(observe.projected_wait(ordered,job(4,10,10),0,{{3,42}})==42);
        check(observe.projected_wait(ordered,job(4,10,3),0,{{3,1}})==0);
        check(ordered.waiting().front().estimate==5 && ordered.active().empty());
    }
    {
        Scheduler live({100,1,Policy::adaptive});
        live.submit({1,4,2,0,12,0,0});
        live.step(0);
        live.submit({2,4,12,0,157,0,0,4}); // Protected head cannot be bypassed.
        const auto target = job(3,5,25);
        LengthHistory history;
        Online speed;
        auto snapshot = [&](bool cancel_head, bool cancel_active=false) {
            return AdmissionSnapshot(live,[&](Id id) {
                return id==1 ? Progress{4,1,cancel_active} : Progress{0,0,id==2 && cancel_head};
            },[](const Request& req,Progress) { return req.estimate; });
        };
        auto forecast = [&](const AdmissionSnapshot& view) {
            const double wait = consensus.projected_wait(view.queue,target,5,view.remaining);
            const int expired = forecast_expirations(consensus,view.queue,target,5,1,
                                                       history,speed,view.progress);
            return std::pair{wait,expired};
        };
        auto [blocked,late] = forecast(snapshot(false));
        check(late==Admission::draws && consensus.deny_forecast(blocked,late));
        auto [wait,expired] = forecast(snapshot(true));
        check(wait==17 && expired==0 && !consensus.deny_forecast(wait,expired));
        check(forecast(snapshot(true,true))==std::pair{5.0,0});
        live.submit(target);
        const auto review = snapshot(true);
        check(shadow.review_wait(review.queue,target.id,5,review.remaining)==17);
        check(live.waiting().size()==2 && live.waiting().front().id==2);
    }
    for (auto [n,m] : {std::pair{"120000","expire"},{"-1","predict"},{"0","predict"},
                        {"2x","expire"},{"1","off"},{"1","typo"},{"",""},{"99999999999",""}}) {
        bool failed = false;
        try { Admission::parse(n,m); }
        catch (const std::invalid_argument&) { failed = true; }
        check(failed);
    }
    Scheduler fcfs({100,2,Policy::fcfs});
    check(gate.projected_wait(fcfs,job(1,20,5),3,{})==3);
    fcfs.submit(job(1,40,100));
    fcfs.submit(job(2,40,80));
    fcfs.step(0);
    fcfs.submit(job(3,25,50));
    auto original = fcfs.metrics();
    // At +5, job 3 runs. At +10, both slots and enough KV become available for 4.
    check(gate.projected_wait(fcfs,job(4,50,70,10),13,{{1,5},{2,10}})==13);
    check(gate.projected_wait(fcfs,job(4,80,70),0,{{1,5},{2,10}})==55);
    check(fcfs.waiting().size()==1 && fcfs.active().size()==2 && fcfs.used()==80);
    check(fcfs.metrics().opportunities==original.opportunities && fcfs.waiting().front().skips==0);
    // Expiry of a large head can open a slot without an active job finishing.
    Scheduler held({100,2,Policy::fcfs});
    held.submit(job(1,60,100));
    held.step(0);
    held.submit(job(2,60,100));
    check(gate.projected_wait(held,job(3,10,50,1999),1999,{{1,100}})==1);
    check(gate.projected_wait(held,job(3,10,50,1999),2000,{{1,0}})==1);
    bool missing = false;
    try { gate.projected_wait(held,job(3,10,50),1,{}); }
    catch (const std::invalid_argument&) { missing=true; }
    check(missing);
    Scheduler review({100,1,Policy::fcfs});
    review.submit(job(1,50,1400));
    review.step(0);
    review.submit(job(2,50,300,10));
    review.submit(job(3,50,800,20));
    check(shadow.review_wait(review,2,1020,{{1,50}})==1060);
    check(shadow.review_wait(review,3,1020,{{1,50}})==1350);
    check(review.waiting()[0].id==2 && review.waiting()[1].id==3);
    bool not_waiting = false;
    try { shadow.review_wait(review,1,1020,{{1,50}}); }
    catch(const std::invalid_argument&) { not_waiting=true; }
    check(not_waiting);
    for (double invalid_now : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()}) {
        bool rejected=false;
        try { shadow.review_wait(review,2,invalid_now,{{1,50}}); }
        catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
    bool negative_remaining=false;
    try { shadow.review_wait(review,2,1020,{{1,-1}}); }
    catch (const std::invalid_argument&) { negative_remaining=true; }
    check(negative_remaining);
    for (auto policy : {Policy::adaptive,Policy::sjf,Policy::fcfs}) {
        Scheduler s({100,1,policy});
        s.submit(job(1,10,500));
        check(gate.projected_wait(s,job(2,10,10),0,{})==(policy==Policy::fcfs ? 500 : 0));
        check(s.active().empty() && s.waiting().size()==1 && s.metrics().reorders==0);
    }
    // Independent tick simulation with known costs and no future arrivals.
    std::mt19937 rng(20261228);
    for (auto policy : {Policy::fcfs, Policy::adaptive, Policy::bounded, Policy::sjf,
                        Policy::hrrn, Policy::fit, Policy::guarded}) {
        for (int i=0;i<200;++i) {
            Scheduler s({100,4,policy});
            std::map<Id,double> remaining;
            for (Id id=1;id<=10;++id) s.submit(job(id,2+rng()%97,1+rng()%9));
            auto next = job(11,2+rng()%97,1+rng()%9);
            double predicted = gate.projected_wait(s,next,0,{});
            check(predicted>=0 && predicted<=90);
            if (policy==Policy::guarded) continue; // backfills can also start between releases
            s.submit(next);
            double observed = -1;
            for (int t=0;t<=90 && observed<0;++t) {
                for (auto& [id,until] : remaining) if (t==until) s.remove(id);
                s.step(t);
                for (const auto& req : s.active()) {
                    if (req.id==next.id) observed=t;
                    remaining.try_emplace(req.id,t+req.estimate);
                }
            }
            check(predicted==observed);
        }
    }
    std::cout<<"admission limits, virtual schedule and 1400 randomized queues passed\n";
}
