#pragma once
#include <algorithm>
#include <array>
#include <deque>
#include <stdexcept>
#include <utility>

namespace flow {

// The duration of one request is measured in sampled steps (including EOS).
// A limit-hit is right-censored: it contributes to the risk set, not to EOS.
class LengthHistory {
    static constexpr int maximum = 512;
    static constexpr int window = 256;
    struct Group {
        std::deque<std::pair<int,bool>> events;
        std::array<int,maximum+1> ended{}, observed{};
        void change(int n, bool eos, int amount) {
            observed[n] += amount;
            if (eos) ended[n] += amount;
        }
    };
    std::array<Group,3> groups;
    static int group(int prompt) {
        return prompt <= 256 ? 0 : prompt <= 1024 ? 1 : 2;
    }

public:
    struct Estimate {
        double steps;
        int at_risk;
    };

    void add(int prompt, int sampled, bool eos) {
        if (prompt < 1 || sampled < 1 || sampled > maximum)
            throw std::invalid_argument("invalid sample");
        auto& g = groups[group(prompt)];
        if (g.events.size() == window) {
            auto [size, ended] = g.events.front();
            g.change(size, ended, -1);
            g.events.pop_front();
        }
        g.events.emplace_back(sampled,eos);
        g.change(sampled,eos,1);
    }

private:
    // A single conditional survival curve supplies both the mean and the
    // stratified samples. Missing tail mass stays at the caller's cap.
    template<class Visitor>
    Estimate walk(int prompt, int limit, int generated, Visitor after_step) const {
        if (prompt < 1 || generated < 0 || limit <= generated || limit > maximum)
            throw std::invalid_argument("invalid remaining horizon");
        const auto& g = groups[group(prompt)];
        int risk = int(g.events.size());
        for (int t=1; t<=generated; ++t) risk -= g.observed[t];
        int support = risk;
        // A live request has survived all generated steps. With little evidence,
        // retain the entire remaining horizon as a conservative estimate.
        if (support < 8) return {double(limit-generated),support};
        double survival = 1, steps = 0;
        for (int t=generated+1; t<=limit; ++t) {
            steps += survival;
            // No data beyond the last censoring time: carry survival forward.
            if (risk) survival *= double(risk-g.ended[t])/risk;
            after_step(t-generated,1-survival);
            risk -= g.observed[t];
        }
        return {std::clamp(steps,1.0,double(limit-generated)),support};
    }

public:
    Estimate predict(int prompt, int limit, int generated = 0) const {
        return walk(prompt,limit,generated,[](int,double){});
    }

    template<std::size_t N>
    std::array<int,N> quantiles(int prompt, int limit, int generated = 0) const {
        static_assert(N>0);
        std::array<int,N> result{};
        std::size_t i = 0;
        walk(prompt,limit,generated,[&](int step, double cdf) {
            while (i<N && (i+0.5)/N <= cdf) result[i++] = step;
        });
        while (i<N) result[i++] = limit-generated;
        return result;
    }
};
}
