#include "prefix_pool.hpp"
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

using flow::EvictPolicy;
using flow::PrefixPool;
using Tokens=std::vector<std::int32_t>;
using Input=PrefixPool::Input;
using Request=std::array<Input,1>;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("prefix invariant");
}

// Each request has one extra token to evaluate after an aligned hit.
struct PoolTrace {
    int budget;
    PrefixPool pool;
    Tokens tokens;
    std::array<int,8> held{};
    std::vector<std::pair<int,int>> trims;

    PoolTrace(EvictPolicy policy,int budget,int align=64)
        : budget(budget),pool(8,budget,align,policy),tokens(budget+1,1) {}

    Input input(std::string_view key,int n) const {
        return {key,std::span(tokens).first(n+1)};
    }
    bool operator()(int slot,int keep) {
        check(held[slot]>=keep);
        held[slot]=keep;
        trims.emplace_back(slot,keep);
        return true;
    }
    void check_idle(int allowed) const {
        const int idle=pool.metrics().idle;
        check(idle<=allowed && idle==std::accumulate(held.begin(),held.end(),0));
    }
    int turn(std::string_view key,int n,int expected) {
        trims.clear();
        const Request req{input(key,n)};
        const auto grant=pool.acquire(req,budget,*this)[0];
        check(grant.reused==expected && held[grant.slot]==expected);
        held[grant.slot]=n+1;
        pool.retire(grant.slot,req[0],budget,*this);
        check_idle(budget);
        return grant.slot;
    }
};

static void check_hot_sessions(EvictPolicy policy,int budget) {
    PoolTrace t(policy,budget);
    for (int round=0;round<3;++round)
        for (auto key : {"H1","H2","H3"}) t.turn(key,128,round ? 128 : 0);
    const int long_slot=t.turn("L1",768,0);
    const bool tight=budget==1024;
    const bool lose_first=tight && policy==EvictPolicy::lru;
    const bool lose_long=tight && policy!=EvictPolicy::lru;
    const auto& stats=t.pool.metrics();
    check(stats.evictions==(tight ? 1u : 0u));
    check(stats.idle==(lose_long ? 384 : lose_first ? 1024 : 1152));
    check(t.pool.best_idle(t.input("L1",768))==(lose_long ? 0 : 768));
    if (lose_long) {
        check(t.trims==std::vector<std::pair<int,int>>{{long_slot,768},{long_slot,0}});
        check(t.held[long_slot]==0);
        // Previewing a full batch would throw if any slot were still active.
        t.pool.preview(std::array<Input,8>{});
    }
    // Ask together so an H1 miss cannot displace H2 before its lookup.
    const std::array followups{t.input("H1",128),t.input("H2",128),t.input("H3",128)};
    const auto before=stats.reused;
    const auto grants=t.pool.acquire(followups,budget,t);
    check(grants[0].reused==(lose_first ? 0 : 128));
    check(grants[1].reused==128 && grants[2].reused==128);
    check(stats.reused-before==(lose_first ? 256u : 384u));
    for (int i=0;i<3;++i) t.pool.retire(grants[i].slot,{},budget,t);
    t.check_idle(budget);
    check(stats.idle==(lose_long ? 0 : 768));
}

static void check_hotspot_shift(EvictPolicy policy) {
    PoolTrace warm(policy,1024);
    for (int round=0;round<4;++round)
        for (auto key : {"A1","A2","A3"}) warm.turn(key,256,round ? 256 : 0);
    const auto before=warm.pool.metrics();
    check(before.reused==2304 && before.evictions==0 && before.idle==768);
    constexpr std::array<std::string_view,3> group{"B1","B2","B3"};
    const bool lru=policy==EvictPolicy::lru;
    const bool decay=policy==EvictPolicy::decay;
    const bool locked=!lru && !decay;
    {
        // Original B1/B2/B3 rotation. A1 and A2 go cold on visits 6 and 7,
        // leaving all three B prefixes resident before visit 8.
        auto t=warm;
        const int misses=lru ? 3 : decay ? 7 : 24;
        for (int i=0;i<24;++i) {
            const int slot=t.turn(group[i%3],256,i<misses ? 0 : 256);
            check(t.held[slot]==256);
            if (decay && i==6)
                for (auto key : group) check(t.pool.best_idle(t.input(key,256))==256);
        }
        const auto& stats=t.pool.metrics();
        check(stats.reused==(lru ? 7680u : decay ? 6656u : 2304u));
        check(stats.evictions==(lru ? 2u : decay ? 6u : 23u));
        if (locked)
            for (auto key : {"A1","A2","A3"}) check(t.pool.best_idle(t.input(key,256))==256);
    }
    for (int burst : {3,8}) {
        // With three consecutive turns, B2 arrives while every A is still
        // warm. With eight, the old hits have aged out before B2 arrives.
        auto t=warm;
        const bool delayed=decay && burst==3;
        for (auto key : group) {
            int first_kept=0;
            if (locked && key!="B1") first_kept=burst;
            if (delayed && key=="B2") first_kept=2;
            for (int i=0;i<burst;++i) {
                const int slot=t.turn(key,256,i>first_kept ? 256 : 0);
                check(t.held[slot]==(i>=first_kept ? 256 : 0));
            }
        }
        for (int round=burst;round<8;++round)
            for (auto key : group) t.turn(key,256,(locked && key!="B1") ? 0 : 256);
        const auto& stats=t.pool.metrics();
        check(stats.reused==(locked ? 4096u : delayed ? 7168u : 7680u));
        check(stats.evictions==(locked ? 16u : delayed ? 4u : 2u));
    }
}

static void check_small_scan(EvictPolicy policy) {
    PoolTrace t(policy,1024);
    constexpr std::array<std::string_view,3> hot{"H1","H2","H3"};
    for (int round=0;round<3;++round)
        for (auto key : hot) t.turn(key,128,round ? 128 : 0);
    const auto before=t.pool.metrics();
    const bool lru=policy==EvictPolicy::lru;
    // Five fresh scans between rounds keep each hot hit within eight
    // keyed visits. The scans qualify for probation but have no hits.
    for (int round=0;round<8;++round) {
        for (int i=0;i<5;++i) {
            t.turn("scan"+std::to_string(5*round+i),256,0);
            if (!lru)
                for (auto key : hot) check(t.pool.best_idle(t.input(key,128))==128);
        }
        for (auto key : hot) t.turn(key,128,lru ? 0 : 128);
    }
    const auto& stats=t.pool.metrics();
    check(stats.reused-before.reused==(lru ? 0u : 3072u));
    check(stats.evictions==(lru ? 62u : 38u));
}

static void check_decay_scores() {
    // Against one fresh chunk, 2/4/8 older chunks win just before each
    // halving and tie just after it. Equal retained sizes isolate the weights.
    for (int boundary : {8,16,24}) {
        for (int d : {boundary-1,boundary}) {
            // The filler forces an eviction while far is still on probation.
            // Zero-length gaps advance keyed history but not the retirement clock.
            PoolTrace t(EvictPolicy::decay,1024);
            const int reused=64<<(boundary/8);
            t.turn("far",reused,0);
            t.turn("filler",64,0);
            const int far=t.turn("far",512,reused);
            t.turn("filler",64,64);
            for (int i=3;i<d;++i) t.turn("gap",0,0);
            t.turn("recent",64,0);
            const int recent=t.turn("recent",512,64);
            check(t.held[far]==(d<boundary ? 512 : 0));
            check(t.held[recent]==(d<boundary ? 0 : 512));
        }
    }
    {
        // Reinsert the far key after cancellation so its retirement is newer.
        // Equal hits at d=24 and d=1 must favor the latter despite the ages.
        PoolTrace t(EvictPolicy::decay,64);
        t.turn("far",64,0);
        const auto hit=t.pool.acquire(Request{t.input("far",64)},64,t)[0];
        check(hit.reused==64);
        t.pool.retire(hit.slot,{},64,t);
        for (int i=0;i<21;++i) t.turn("gap",0,0);
        t.turn("recent",64,0);
        const int recent=t.turn("recent",64,64);
        const int far=t.turn("far",64,0);
        check(t.held[recent]==64 && t.held[far]==0);
    }
    // 9/18 ties 1/2, but 9/19 loses even though the long prefix is newer.
    for (int chunks : {18,19}) {
        PoolTrace t(EvictPolicy::decay,19*64);
        const int s=t.turn("short",128,0);
        t.turn("long",64,0);
        const int l=t.turn("long",chunks*64,64);
        check(t.held[s]==(chunks==18 ? 0 : 128));
        check(t.held[l]==(chunks==18 ? 18*64 : 0));
    }
}

static void check_decay_probation() {
    // A high score cannot save a stale prefix once both clocks expire.
    for (int distance : {7,8}) for (int age : {3,4}) {
        PoolTrace t(EvictPolicy::decay,512);
        t.turn("old",128,0);
        const int old=t.turn("old",128,128);
        for (int i=age;i<distance;++i) t.turn("gap",0,0);
        t.turn("small",128,0);
        if (age==4) t.turn("small",128,128);
        t.turn("tiny",64,0);
        const int scan=t.turn("scan",256,0);
        const bool warm=distance<8 || age<4;
        check(t.held[old]==(warm ? 128 : 0));
        check(t.held[scan]==(warm ? 0 : 256));
    }
    for (int free : {512,511}) {
        PoolTrace t(EvictPolicy::decay,1024);
        for (auto key : {"A","B","C","D"}) {
            t.turn(key,128,0);
            t.turn(key,128,128);
        }
        for (int i=0;i<8;++i) t.turn("gap",0,0);
        const Request req{t.input("new",256)};
        const int slot=t.pool.acquire(req,1024,t)[0].slot;
        t.held[slot]=257;
        // At half the current budget, the new prefix outlasts stale A and B.
        // With one less free token it is cold and loses on density.
        t.pool.retire(slot,req[0],free,t);
        t.check_idle(free);
        check(t.pool.metrics().evictions==2 && t.held[slot]==(free==512 ? 256 : 0));
    }
    // A budget cut can evict even the only idle prefix.
    PoolTrace t(EvictPolicy::decay,512);
    const int only=t.turn("only",256,0);
    const auto grant=t.pool.acquire(Request{},0,t)[0];
    check(t.held[only]==0 && t.pool.metrics().evictions==1);
    t.check_idle(0);
    t.pool.retire(grant.slot,{},0,t);
    t.check_idle(0);
}

static void check_window(EvictPolicy policy) {
    PoolTrace t(policy,128);
    const int old=t.turn("old",128,0);
    t.turn("old",128,128);
    t.turn("old",128,128);
    const PrefixPool& view=t.pool;
    for (int i=0;i<32;++i) {
        check(!view.preview(Request{t.input("miss",128)})[0].reused);
        t.turn("",128,0);
    }
    check(view.metrics().lookups==3);
    // The last real hit remains in the window through 31 keyed misses.
    for (int i=1;i<=31;++i) {
        t.turn("cold"+std::to_string(i),128,0);
        check(t.held[old]==128);
    }
    for (int i=0;i<32;++i)
        check(view.preview(Request{t.input("old",128)})[0].reused==128);
    const int next=t.turn("new",128,0);
    check(t.held[old]==0 && t.held[next]==128 && view.metrics().evictions==32);
    t.turn("new",128,128);
    t.turn("old",128,0);
    check(t.held[next]==128 && view.metrics().hits==3);
}

static void check_eviction_policies() {
    for (const auto& [name,policy] : {std::pair{"lru",EvictPolicy::lru},
                                     std::pair{"freq",EvictPolicy::freq},
                                     std::pair{"density",EvictPolicy::density},
                                     std::pair{"decay",EvictPolicy::decay}}) {
        check(flow::parse_evict_policy(name)==policy);
        check(std::string_view(flow::evict_policy_name(policy))==name);
        check_hot_sessions(policy,1024);
        check_hot_sessions(policy,2048);
        check_hotspot_shift(policy);
        check_small_scan(policy);

        // Equal scores, reverse slot order. A shrinking budget evicts C then B.
        PoolTrace t(policy,384);
        for (auto key : {"A","B","C"}) t.turn(key,128,0);
        const int c=t.turn("C",128,128);
        const int b=t.turn("B",128,128);
        const int a=t.turn("A",128,128);
        t.trims.clear();
        const auto grant=t.pool.acquire(Request{},128,t)[0];
        check(t.trims==std::vector<std::pair<int,int>>{{c,0},{b,0}});
        check(t.held[a]==128 && t.pool.metrics().evictions==2);
        t.check_idle(128);
        t.pool.retire(grant.slot,{},128,t);
        t.check_idle(128);
    }
    for (auto name : {"","LRU","frequency","density ","decay ","other"}) {
        try {
            flow::parse_evict_policy(name);
            check(false);
        } catch (const std::invalid_argument&) {}
    }
    check_decay_scores();
    check_decay_probation();
    for (auto policy : {EvictPolicy::freq,EvictPolicy::density,EvictPolicy::decay})
        check_window(policy);

    for (auto policy : {EvictPolicy::freq,EvictPolicy::density}) {
        // L has more hits, but after growth its density is 3/7 versus S's 1/2.
        PoolTrace growth(policy,448);
        const int s=growth.turn("S",128,0);
        growth.turn("L",64,0);
        growth.turn("L",64,64);
        const int l=growth.turn("L",448,64);
        check(growth.held[s]==(policy==EvictPolicy::freq ? 0 : 128));
        check(growth.held[l]==(policy==EvictPolicy::freq ? 448 : 0));

        // Two one-chunk hits beat one three-chunk hit for freq. Density
        // ties at 3/3 and 4/4, so the older B loses despite its two hits.
        PoolTrace tie(policy,384);
        const int older=tie.turn("B",64,0);
        tie.turn("B",64,64);
        tie.turn("B",192,64);
        tie.turn("A",192,0);
        const int newer=tie.turn("A",256,192);
        check(tie.held[older]==(policy==EvictPolicy::freq ? 192 : 0));
        check(tie.held[newer]==(policy==EvictPolicy::freq ? 0 : 256));

        // A failed trim is a miss. Repeated lookups alone cannot protect A.
        PoolTrace fallback(policy,128);
        const int a=fallback.turn("A",128,0);
        const Request req{fallback.input("A",128)};
        const auto grant=fallback.pool.acquire(req,128,[&](int i,int keep) {
            check(i==a && keep==128);
            fallback.held[i]=0;
            return false;
        })[0];
        check(grant.reused==0 && fallback.pool.metrics().fallbacks==1);
        fallback.held[a]=129;
        fallback.pool.retire(a,req[0],128,fallback);
        fallback.turn("B",128,0);
        check(fallback.held[a]==0);
    }
    {
        PoolTrace t(EvictPolicy::density,768);
        const int l=t.turn("L1",768,0);
        for (int i=0;i<3;++i) t.turn("L1",768,768);
        const int s=t.turn("short",128,0);
        check(t.held[l]==768 && t.held[s]==0);
    }
    for (auto policy : {EvictPolicy::density,EvictPolicy::decay}) {
        // (weight*65536+1)*65536 wraps to 65536 in 32 bits, falsely tying the scores.
        constexpr int n=2*65536;
        PoolTrace t(policy,n,2);
        const int hot=t.turn("hot",n,0);
        t.turn("hot",n,n);
        // Keep both entries in the cold tier so decay also compares products.
        if (policy==EvictPolicy::decay)
            for (int i=0;i<8;++i) t.turn("gap",0,0);
        const int cold=t.turn("cold",n,0);
        check(t.held[hot]==n && t.held[cold]==0);
    }
}

int main() {
    check_eviction_policies();
    std::array<int,8> held{};
    auto trim=[&](int i,int keep) {
        check(held[i]>=keep);
        held[i]=keep;
        return true;
    };
    {
        const Tokens prompt(250,1);
        const Request first={Input{"chat",prompt}};
        auto check_turn=[&](const Tokens& sampled,bool generated,int expected,
                            int cap=1024,int free=1024) {
            const int produced=int(sampled.size());
            const auto committed=std::span(sampled).first(produced-1);
            const int pos=int(prompt.size())+produced-1;
            const auto completed=flow::committed_prefix_tokens(prompt,committed,pos,generated);
            Tokens next=prompt;
            next.insert(next.end(),sampled.begin(),sampled.end());
            next.push_back(101);
            check(completed.size()==(generated ? std::size_t(pos) : prompt.size()));
            check(std::equal(completed.begin(),completed.end(),next.begin()));

            PrefixPool cache(1,cap,64);
            const int slot=cache.acquire(first,0,trim)[0].slot;
            held[slot]=pos;
            cache.retire(slot,{"chat",completed,42},free,trim);
            check(held[slot]==expected && cache.metrics().idle==expected);
            check(expected<=std::min(cap,free) && cache.metrics().evictions==0);
            const Request followup={Input{"chat",next}};
            auto hit=cache.acquire(followup,0,trim)[0];
            check(hit.reused==expected && hit.source==(expected ? 42u : 0u));
            check(cache.metrics().idle==0 && held[hit.slot]==expected);
            cache.retire(hit.slot,{},free,trim);
            check(held[hit.slot]==0 && cache.metrics().idle==0);
        };

        // EOS (0) counts as a sample but never enters KV.
        const Tokens short_turn{2,3,4,5,6,7,0};
        Tokens long_turn(100);
        std::iota(long_turn.begin(),long_turn.end(),2);
        long_turn.back()=0;
        check_turn(short_turn,true,256);  // keep == pos
        check_turn(long_turn,true,320);   // 250 + 99, rounded down
        check_turn({0},true,192);
        check_turn(long_turn,false,192);

        // At max_tokens=6 the last visible token would incorrectly fill a block.
        check_turn({2,3,4,5,6,7},true,192);
        check_turn(long_turn,true,256,300,512);
        check_turn(long_turn,true,192,512,255);
        check_turn(long_turn,true,0,512,63);

        const auto committed=std::span(short_turn).first(6);
        for (int pos : {-1,255,257}) {
            try {
                flow::committed_prefix_tokens(prompt,committed,pos,true);
                check(false);
            } catch (const std::logic_error& error) {
                check(std::string_view(error.what())=="committed KV token count mismatch");
            }
        }
        check(flow::committed_prefix_tokens(prompt,committed,250,false)==prompt);
    }
    Tokens a(100,1), b=a;
    b[61]=2;
    const Request one={Input{"user",a}};
    const PrefixPool capped(1,70,31);
    check(capped.reusable(one[0],one[0])==62);
    check(capped.reusable(one[0],{"user",b})==0);
    check(capped.reusable(one[0],{"other",a})==0);
    check(capped.reusable(one[0],{"user",{}})==0);
    check(PrefixPool(1,0).reusable(one[0],one[0])==0);
    {
        PrefixPool lru(2,256);
        const PrefixPool& view=lru;
        const std::array inputs{Input{"new",a,11},Input{"old",b,12}};
        const auto slots=lru.acquire(inputs,256,trim);
        for (int i : {1,0}) {
            held[slots[i].slot]=100;
            lru.retire(slots[i].slot,inputs[i],256,trim);
        }
        const auto before=view.metrics();
        const auto kv=held;
        for (int i=0;i<3;++i) {
            const auto old=view.preview(Request{inputs[1]})[0];
            check(old.slot==slots[1].slot && old.reused==99 && old.source==12);
        }
        const auto& after=view.metrics();
        check(before.lookups==after.lookups && before.hits==after.hits &&
              before.reused==after.reused && before.evictions==after.evictions &&
              before.fallbacks==after.fallbacks && before.idle==after.idle && held==kv);
        // Previewing a hit must not promote the oldest slot.
        const auto miss=view.preview(one)[0];
        check(miss.slot==slots[1].slot && !miss.reused && !miss.source);
        check(lru.acquire(one,256,trim)[0].slot==miss.slot);
        try {
            view.preview(inputs);
            check(false);
        } catch (const std::logic_error& error) {
            check(std::string_view(error.what())=="no idle sequence");
        }
        check(view.preview(Request{inputs[0]})[0].source==11 && view.metrics().idle==100);
    }
    for (int chunk : {31,64}) {
        PrefixPool aligned(1,1024,chunk);
        for (int n : {31,32,62,63,64,65,93,94,128,129,400,784}) {
            Tokens prompt(n,1);
            Request req={Input{"scope",prompt}};
            aligned.acquire(req,0,trim);
            held[0]=n;
            aligned.retire(0,req[0],1024,trim);
            const int expected=(n-1)/chunk*chunk;
            check(aligned.acquire(req,0,trim)[0].reused==(expected>=PrefixPool::minimum ? expected : 0));
            aligned.retire(0,{},1024,trim);
        }
    }
    // Unaligned tails must not inflate idle accounting and trigger eviction.
    {
        PrefixPool tails(2,128,64);
        Tokens first(65,1), second(65,2);
        const std::array<Input,2> sessions{Input{"left",first},Input{"right",second}};
        auto owned=tails.acquire(sessions,0,trim);
        for (int i=0;i<2;++i) held[owned[i].slot]=65;
        for (int i=0;i<2;++i)
            tails.retire(owned[i].slot,{sessions[i].key,sessions[i].tokens,20u+unsigned(i)},128,trim);
        check(tails.metrics().idle==128 && tails.metrics().evictions==0);
        check(tails.best_idle(sessions[0])==64 && tails.best_idle(sessions[1])==64);
        auto reused=tails.acquire(sessions,0,trim);
        check(reused[0].reused==64 && reused[1].reused==64);
        check(reused[0].source==20 && reused[1].source==21);
        for (int i=0;i<2;++i) check(held[reused[i].slot]==64);
    }
    PrefixPool pool(2,200);
    int id=pool.acquire(one,200,trim)[0].slot;
    held[id]=110;
    pool.retire(id,{"user",a,42},200,trim);
    check(held[id]==100 && pool.metrics().idle==100);
    for (int i=0;i<3;++i) {
        check(pool.best_idle(one[0])==99 && pool.best_idle({"user",b})==61);
        check(pool.best_idle({"other",a})==0 && pool.best_idle({"",a})==0);
    }
    const auto& stats=pool.metrics();
    check(stats.lookups==1 && !stats.hits && !stats.reused && !stats.evictions &&
          !stats.fallbacks && stats.idle==100 && held[id]==100);
    auto hit=pool.acquire(one,200,trim)[0];
    check(hit.source==42 && pool.best_idle(one[0])==0);
    check(hit.slot==id && hit.reused==99 && held[id]==99 && pool.metrics().idle==0);
    held[id]=110;
    pool.retire(id,one[0],200,trim);
    const Request other={Input{"other",a}};
    auto miss=pool.acquire(other,200,trim)[0];
    check(miss.reused==0 && miss.slot!=id && pool.metrics().idle==100);
    pool.retire(miss.slot,{},200,trim);
    const Request variant={Input{"user",b}};
    hit=pool.acquire(variant,0,trim)[0];
    check(hit.slot==id && hit.reused==61 && !hit.source);
    // Cancellation after a hit must discard every position.
    pool.retire(hit.slot,{},200,trim);
    check(held[id]==0 && pool.metrics().idle==0);
    auto no_key=pool.acquire(one,200,trim)[0];
    held[no_key.slot]=100;
    pool.retire(no_key.slot,Input{"",a},200,trim);
    check(pool.metrics().idle==0);

    // A and B have 61 shared tokens. A greedy assignment would match C
    // (60 common tokens with each) to A and lose the 99-token exact hit.
    Tokens c=a;
    c[60]=3;
    std::array<Input,2> both={one[0],variant[0]};
    auto start=pool.acquire(both,0,trim);
    for (int i=0;i<2;++i) {
        held[start[i].slot]=100;
        pool.retire(start[i].slot,{both[i].key,both[i].tokens,10u+unsigned(i)},200,trim);
    }
    check(pool.best_idle(one[0])==99 && pool.best_idle(variant[0])==99);
    auto opt=pool.acquire(std::array<Input,2>{Input{"user",c},one[0]},0,trim);
    check(opt[0].reused==60 && opt[1].reused==99);
    check(opt[0].source==11 && opt[1].source==10);
    for (int i=0;i<2;++i) {
        held[opt[i].slot]=100;
        pool.retire(opt[i].slot,both[i],200,trim);
    }
    // No budget for idle prefixes after assigning one request.
    hit=pool.acquire(one,0,trim)[0];
    check(hit.reused==99 && pool.metrics().idle==0 && held[1-hit.slot]==0);
    held[hit.slot]=100;
    pool.retire(hit.slot,{"user",a,77},65,trim);
    check(pool.metrics().idle==65);
    auto failure=[&](int i,int) {held[i]=0;return false;};
    check(pool.best_idle(one[0])==65);
    auto fallback=pool.acquire(one,0,failure)[0];
    check(!fallback.reused && !fallback.source);
    check(pool.metrics().fallbacks==1 && pool.metrics().idle==0);

    // Exhaustively verify the optimum on small random batches against
    // every permutation, with repeated keys, divergent lengths and misses.
    std::mt19937 rng(8312);
    for (int iter=0;iter<800;++iter) {
        int n=1+rng()%6, width=1+rng()%n;
        PrefixPool test(n,1024);
        std::array<Tokens,12> data{};
        std::array<Input,12> input{};
        for (int j=0;j<n+width;++j) {
            data[j].assign(64+rng()%64,1);
            for (int k=32;k<64;k+=8) data[j][k]=rng()%3;
            input[j]={rng()%4 ? "one" : "two",data[j],unsigned(j+1)};
        }
        auto supply=test.acquire(std::span(input).first(n),0,trim);
        for (int j=0;j<n;++j) {
            held[supply[j].slot]=int(data[j].size());
            test.retire(supply[j].slot,input[j],1024,trim);
        }
        const auto batch=std::span(input).subspan(n,width);
        const auto preview=test.preview(batch);
        auto given=test.acquire(batch,32,trim);
        int score=0;
        for (int i=0;i<width;++i) {
            check(preview[i].slot==given[i].slot && preview[i].reused==given[i].reused &&
                  preview[i].source==given[i].source);
            check(given[i].source==(given[i].reused ? unsigned(given[i].slot+1) : 0u));
            score+=given[i].reused;
        }
        std::vector<int> perm(n);
        std::iota(perm.begin(),perm.end(),0);
        int expected=0;
        do {
            int value=0;
            for (int i=0;i<width;++i) if (input[n+i].key==input[perm[i]].key) {
                auto& query=data[n+i];
                auto& cached=data[perm[i]];
                auto common=std::mismatch(query.begin(),query.end()-1,cached.begin(),cached.end());
                value+=int(common.first-query.begin());
            }
            expected=std::max(expected,value);
        } while (std::next_permutation(perm.begin(),perm.end()));
        check(score==expected && test.metrics().idle==0);
    }
}
