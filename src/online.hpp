#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <map>
#include <stdexcept>
#include <vector>

namespace flow {
struct Forecast {
    double typical, early, late;
};

class Online {
    // Update the ordering once per completion. A running job can request
    // hundreds of conditional percentiles before the next sample arrives.
    struct Samples {
        std::deque<int> recent;
        std::vector<int> sorted;
        void add(int n) {
            if (recent.size() == 128) {
                sorted.erase(std::ranges::lower_bound(sorted,recent.front()));
                recent.pop_front();
            }
            recent.push_back(n);
            sorted.insert(std::ranges::upper_bound(sorted,n),n);
        }
    };
    std::map<std::pair<int,int>,Samples> lengths;
    std::array<double,9> decode{0,12,14,16,18,20,22,24,26};
    std::array<double,9> mixed{0,25,32,40,48,56,64,72,80};
    int step_budget, chunk_tokens;
    static auto bucket(int prompt, int limit) {
        return std::pair{prompt <= 256 ? 0 : prompt <= 1024 ? 1 : 2, limit};
    }
public:
    explicit Online(int budget=0, int chunk=64) : step_budget(budget), chunk_tokens(chunk) {
        if (chunk <= 0) throw std::invalid_argument("invalid prompt chunk");
    }
    double round_ms(int width, bool prefill) const {
        if (width<1 || width>8) throw std::invalid_argument("invalid batch width");
        return (prefill ? mixed : decode).at(width);
    }
    double cost(int prompt, int pos, double steps, int batch) const {
        // Conservative equal share estimate. Actual decode traffic and
        // completed short prompts can leave a larger share for this request.
        if (batch<1 || batch>8) throw std::invalid_argument("invalid batch width");
        if (!std::isfinite(steps) || steps < 0)
            throw std::invalid_argument("invalid cost steps");
        const int share = step_budget ? std::max(1,step_budget/batch) : chunk_tokens;
        const int chunks = (std::max(0,prompt-pos)+share-1)/share;
        return chunks*mixed.at(batch) + std::max(0.0,steps-(chunks>0))*decode.at(batch);
    }
    void finish(int prompt, int limit, int produced) {
        lengths[bucket(prompt,limit)].add(produced);
    }
    void observe(int active, bool prefill, double ms) {
        if (active<1 || active>8) throw std::invalid_argument("invalid batch width");
        if (!std::isfinite(ms) || ms < 0)
            throw std::invalid_argument("invalid observed latency");
        auto& mean = (prefill ? mixed : decode).at(active);
        mean = 0.8*mean + 0.2*ms;
    }
    Forecast predict(int prompt, int limit, int pos, int generated, int batch) const {
        auto sample = lengths.find(bucket(prompt,limit));
        auto fallback = [&] { return Forecast{cost(prompt,pos,limit-generated,batch),0,0}; };
        if (sample == lengths.end()) return fallback();
        const auto& sorted = sample->second.sorted;
        auto first = std::ranges::upper_bound(sorted,generated);
        auto count = sorted.end() - first;
        if (count < 20) return fallback();
        auto percentile = [&](int percent) {
            return cost(prompt,pos,first[(count-1)*percent/100]-generated,batch);
        };
        return {percentile(50),percentile(20),percentile(90)};
    }
};
}
