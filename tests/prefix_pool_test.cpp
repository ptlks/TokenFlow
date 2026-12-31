#include "prefix_pool.hpp"
#include <numeric>
#include <random>
#include <stdexcept>

using flow::PrefixPool;
using Tokens=std::vector<std::int32_t>;
using Input=PrefixPool::Input;
using Request=std::array<Input,1>;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("prefix invariant");
}

int main() {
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
