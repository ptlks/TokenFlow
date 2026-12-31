#include "online.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <random>
int main() {
    flow::Online model;
    auto cold = model.predict(64,32,0,0,1);
    if (cold.early || cold.late || cold.typical != 25 + 31*12) throw std::runtime_error("cold");
    for (int index=0; index<20; ++index) model.finish(64,32,6);
    auto warm = model.predict(64,32,65,2,1);
    if (warm.early != 48 || warm.late != 48) throw std::runtime_error("conditional");
    model.observe(1,false,22);
    if (std::abs(model.predict(64,32,65,2,1).typical - 56) > 1e-9) throw std::runtime_error("feedback");
    if (model.predict(64,32,70,7,1).late || model.predict(64,64,0,0,1).late)
        throw std::runtime_error("fallback");
    auto rejected = [](auto&& call) {
        try { call(); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    {
        flow::Online guarded;
        auto before = guarded.predict(64,32,0,0,1);
        for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(), -1.0}) {
            if (!rejected([&] { guarded.observe(1,false,bad); }))
                throw std::runtime_error("observe accepted invalid latency");
            if (!rejected([&] { guarded.observe(1,true,bad); }))
                throw std::runtime_error("observe accepted invalid latency");
            if (!rejected([&] { guarded.cost(64,0,bad,1); }))
                throw std::runtime_error("cost accepted invalid steps");
        }
        auto after = guarded.predict(64,32,0,0,1);
        if (after.typical!=before.typical || after.early!=before.early || after.late!=before.late)
            throw std::runtime_error("rejected observation changed forecast");
    }

    // Match the original filter-and-sort implementation after duplicate
    // insertions, window eviction and many different generation checkpoints.
    flow::Online rolling;
    std::deque<int> history;
    std::mt19937 rng(104);
    for (int i=0; i<1000; ++i) {
        int sample = 1 + rng()%64;
        rolling.finish(100,64,sample);
        history.push_back(sample);
        if (history.size()>128) history.pop_front();
        for (int n=0; n<10; ++n) {
            int generated = rng()%64;
            std::vector<int> remaining;
            for (int size : history)
                if (size>generated) remaining.push_back(size-generated);
            std::ranges::sort(remaining);
            auto expected = [&](int p) {
                if (remaining.size()<20) return p==50 ? (64-generated)*14 : 0;
                return remaining[(remaining.size()-1)*p/100]*14;
            };
            auto f = rolling.predict(100,64,100+generated,generated,2);
            if (f.early!=expected(20) || f.typical!=expected(50) || f.late!=expected(90))
                throw std::runtime_error("conditional percentile mismatch");
        }
    }
}
