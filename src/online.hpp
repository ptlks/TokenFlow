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
    std::map<std::pair<int,int>,std::deque<int>> lengths;
    std::array<double,5> decode{0,12,14,16,18};
    std::array<double,5> mixed{0,25,32,40,48};
    static auto bucket(int prompt, int limit) {
        return std::pair{prompt <= 256 ? 0 : prompt <= 1024 ? 1 : 2, limit};
    }
public:
    void finish(int prompt, int limit, int produced) {
        auto& samples = lengths[bucket(prompt,limit)];
        samples.push_back(produced);
        if (samples.size() > 128) samples.pop_front();
    }
    void observe(int active, bool prefill, double ms) {
        auto& mean = (prefill ? mixed : decode).at(active);
        mean = 0.8*mean + 0.2*ms;
    }
    Forecast predict(int prompt, int limit, int pos, int generated, int batch) const {
        std::vector<int> remaining;
        auto sample = lengths.find(bucket(prompt,limit));
        if (sample != lengths.end())
            for (int size : sample->second) if (size > generated) remaining.push_back(size-generated);
        int chunks = (std::max(0,prompt-pos)+63)/64;
        auto cost = [&](int tokens) {
            return chunks*mixed.at(batch) + std::max(0,tokens-(chunks>0))*decode.at(batch);
        };
        if (remaining.size() < 20) return {cost(limit-generated),0,0};
        std::sort(remaining.begin(),remaining.end());
        auto percentile = [&](int percent) {
            return cost(remaining[(remaining.size()-1)*percent/100]);
        };
        return {percentile(50),percentile(20),percentile(90)};
    }
};
}
