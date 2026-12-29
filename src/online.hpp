#pragma once
#include <algorithm>
#include <array>
#include <deque>
#include <map>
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
    std::array<double,5> decode{0,12,14,16,18};
    std::array<double,5> mixed{0,25,32,40,48};
    static auto bucket(int prompt, int limit) {
        return std::pair{prompt <= 256 ? 0 : prompt <= 1024 ? 1 : 2, limit};
    }
public:
    double cost(int prompt, int pos, double steps, int batch) const {
        const int chunks = (std::max(0,prompt-pos)+63)/64;
        return chunks*mixed.at(batch) + std::max(0.0,steps-(chunks>0))*decode.at(batch);
    }
    void finish(int prompt, int limit, int produced) {
        lengths[bucket(prompt,limit)].add(produced);
    }
    void observe(int active, bool prefill, double ms) {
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
