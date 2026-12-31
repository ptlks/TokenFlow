#include "kv_peak.hpp"
#include <iostream>
#include <random>
#include <source_location>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <map>

using namespace flow;
namespace {
void check(bool ok, std::source_location here = std::source_location::current()) {
    if (!ok) throw std::runtime_error("KV invariant failed at line "+std::to_string(here.line()));
}
Request make(Id id,int n,int k,double cost=10) {
    return {id,n,k,0,cost,0,0};
}
Config setup(int cap, int slots=4) {
    Config cfg{cap,slots,Policy::adaptive};
    cfg.peak_reservation = cfg.protect_ready = true;
    return cfg;
}

// Independent model of the server loop. Each iteration feeds the next prompt
// chunk or the last generated token and then samples if the prompt is complete.
struct Cursor {
    int input, cap, pos=0, samples=0;
    explicit Cursor(const Request& r) : input(r.prompt),cap(r.limit) {
        for (int i=0; i<r.progress; ++i) feed();
    }
    int feed() {
        if (samples==cap) return 0;
        pos += pos<input ? std::min(input-pos,64) : 1;
        samples += pos>=input;
        return pos+(samples>0);
    }
};

int brute(const std::vector<Request>& batch) {
    std::vector<Cursor> states;
    for (auto& r: batch) states.emplace_back(r);
    int maximum=0;
    for (;;) {
        int next=0;
        for (auto& s: states) next+=s.feed();
        if (!next) return maximum;
        maximum=std::max(maximum,next);
    }
}

void oracle() {
    std::mt19937 rng(20261230);
    for (int t=0;t<12000;++t) {
        std::vector<Request> batch;
        int count=1+rng()%4;
        for (int i=0;i<count;++i) {
            auto r=make(1+i,1+rng()%1024,1+rng()%512);
            r.progress=rng()%((r.prompt+63)/64+r.limit-1);
            batch.push_back(r);
        }
        check(brute(batch)==kv_peak(batch));
    }
}

void example() {
    // A needs 20+32 and B needs 20+256. At round 32 they occupy at
    // most 52+52. Only B remains at round 256. The peak is 276, not 328.
    auto a=make(1,20,32), b=make(2,20,256);
    Scheduler peak(setup(276)), fixed({276,4,Policy::adaptive});
    for (auto* s : {&peak,&fixed}) {
        s->submit(a); s->submit(b); s->step(0);
    }
    check(peak.active().size()==2 && peak.used()==276);
    check(fixed.active().size()==1 && fixed.used()==52);
    peak.remove(1);
    check(peak.used()==276);
    // Staggered equal limits. With 100 rounds left for B, adding another
    // 20+256 costs 276+120 at the first retirement. One position less fails.
    for (int capacity : {395,396}) {
        Scheduler s(setup(capacity));
        s.submit(b); s.step(0);
        for (int i=0;i<156;++i) s.advance_round();
        s.submit(make(3,20,256)); s.step(157);
        check(s.active().size()==(capacity==395 ? 1 : 2));
        check(s.used()==(capacity==395 ? 276 : 396));
    }
    // Two sequences that can finish on the same round cannot share a cell.
    for (int prompt : {1,63,64,65,127,128,129,4095}) {
        auto r=make(1,prompt,1);
        check(kv_peak({},&r,&r)==2*(prompt+1));
    }
}

void simultaneous_cancellation() {
    // The final decode of one job coincides with the final prompt chunk
    // of another. Both are cancelled during that batch, before sampling.
    for (Id first : {1,2}) {
        Scheduler s(setup(256));
        s.submit(make(1,20,2));
        s.submit(make(2,65,1));
        s.submit(make(3,129,4));
        s.step(0);
        check(s.active().size()==3);
        s.advance_round();
        for (const auto& r : s.active())
            check((r.progress+1==last_round(r))==(r.id!=3));
        // retire() queries used() after each removal, including the first.
        check(s.remove(first));
        check(s.used()==brute(s.active()));
        check(s.remove(3-first));
        check(s.used()==133);
        s.advance_round();
        check(s.active().size()==1 && s.active()[0].id==3 && s.active()[0].progress==2);
        check(s.used()==brute(s.active()));
    }
}

void mixed() {
    std::mt19937 rng(6464);
    Scheduler s(setup(640));
    std::map<Id,Cursor> progress;
    Id next=1;
    for (int tick=0;tick<6000;++tick) {
        if (s.waiting().size()<10 && rng()%5==0)
            s.submit(make(next++,1+rng()%300,1+rng()%310,1+rng()%200));
        const auto before=s.active();
        const auto pending=s.waiting();
        s.step(tick);
        std::vector<Request> prefix=before;
        for (std::size_t n=before.size();n<s.active().size();++n) {
            const auto& admitted=s.active()[n];
            for (const auto& w : pending) {
                if (w.id>=admitted.id) break;
                if (std::ranges::find(prefix,w.id,&Request::id)!=prefix.end()) continue;
                bool skipped=w.skips || std::ranges::any_of(prefix,[&](auto& r){
                    return r.id>w.id && std::ranges::find(before,r.id,&Request::id)==before.end();
                });
                if (!skipped || kv_peak(prefix,&w)>640) continue;
                check(n+1<4 && kv_peak(prefix,&admitted,&w)<=640);
            }
            prefix.push_back(admitted);
        }
        check(s.used()<=640 && s.used()==brute(s.active()));
        int written=0;
        std::vector<Id> done;
        for (const auto& r : s.active()) {
            auto& c=progress.try_emplace(r.id,r).first->second;
            check(c.pos==kv_positions(r,r.progress));
            check(c.feed()>0 && r.skips<=4);
            written+=c.pos;
            if (c.samples==r.limit || rng()%65==0) done.push_back(r.id);
        }
        check(written<=s.used());
        for (auto id : done) { progress.erase(id); check(s.remove(id)); }
        s.advance_round();
    }
}
}

int main() {
    example(); simultaneous_cancellation(); oracle(); mixed();
    std::cout << "Verified 12000 KV peaks and 6000 scheduling rounds\n";
}
