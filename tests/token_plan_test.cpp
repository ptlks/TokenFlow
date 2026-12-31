#include "token_plan.hpp"
#include "online.hpp"
#include <numeric>
#include <random>
#include <stdexcept>

using namespace flow;
namespace {
void check(bool ok) { if (!ok) throw std::runtime_error("token planning invariant"); }
}

int main() {
    std::array<int,4> mixed{0,1000,1,0};
    auto a=plan_tokens(mixed,64,0);
    check(a[0]==1 && a[1]==61 && a[2]==1 && a[3]==1);
    std::array<int,3> odd{50,0,50};
    auto b=plan_tokens(odd,10,0);
    auto c=plan_tokens(odd,10,1);
    check(b[0]==5 && b[2]==4 && c[0]==4 && c[2]==5);
    std::array<int,4> uneven{100,100,100,1};
    check(plan_tokens(uneven,9,0)==std::array<int,8>{3,3,2,1});
    try { plan_tokens(mixed,3,1); check(false); } catch (const std::invalid_argument&) {}
    // A reclaimed short prompt must not bias which long prompt gets the
    // remaining extra token across turns.
    {
        const std::array<int,3> loaded{100,100,1};
        int extra_a=0, extra_b=0;
        for (std::uint64_t turn=0; turn<200; ++turn) {
            auto grant=plan_tokens(loaded,4,turn);
            check(grant[2]==1 && grant[0]>=1 && grant[1]>=1 && grant[0]+grant[1]==3);
            extra_a+=grant[0]-1;
            extra_b+=grant[1]-1;
        }
        check(extra_a-extra_b<=1 && extra_b-extra_a<=1);
    }
    Online predictor(32);
    check(predictor.cost(64,0,1,4)==8*48);
    check(Online(0,31).cost(63,0,1,4)==3*48);
    check(Online(0,32).cost(63,0,1,4)==2*48);
    try { Online invalid(0,0); check(false); } catch (const std::invalid_argument&) {}
    std::array<int,4> pair{0,0,784,784};
    check(plan_tokens(pair,64,0)==std::array<int,8>{1,1,31,31});
    pair.back()=19;
    check(plan_tokens(pair,64,1)==std::array<int,8>{1,1,43,19});
    check(plan_tokens(std::span(pair).first(3),64,2)==std::array<int,8>{1,1,62});
    std::mt19937 rng(7329);
    for (int k=0;k<30000;++k) {
        int n=1+rng()%8, budget=n+rng()%(513-n);
        std::array<int,8> left{};
        int demand=0;
        for (int i=0;i<n;++i) {
            left[i]=rng()%3 ? rng()%4096 : 0;
            demand+=std::max(1,left[i]);
        }
        auto given=plan_tokens(std::span(left).first(n),budget,k);
        check(std::accumulate(given.begin(),given.end(),0)==std::min(budget,demand));
        for (int i=0;i<n;++i) {
            check(given[i]>=1 && given[i]<=std::max(1,left[i]));
            if (left[i]>given[i]) for (int j=0;j<n;++j)
                check(given[j]<=given[i]+1);
        }
    }
}
