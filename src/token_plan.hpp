#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace flow {
// left[i] is the number of unprocessed prompt tokens, zero for decode.
// Each active sequence must advance. Reserve one position per decoder, then
// distribute all remaining cells fairly, reclaiming shares of short prompts.
inline std::array<int,8> plan_tokens(std::span<const int> left, int budget, std::uint64_t turn) {
    if (left.empty() || left.size()>8 || budget<int(left.size()) || budget>512)
        throw std::invalid_argument("invalid step token budget");
    std::array<int,8> out{}, order{};
    int n=0;
    for (int i=0; i<int(left.size()); ++i) {
        if (left[i]<0) throw std::invalid_argument("negative remaining prompt");
        if (left[i]) order[n++]=i;
        else { out[i]=1; --budget; }
    }
    if (!n) return out;
    while (n) {
        const int share=budget/n;
        int next=0;
        for (int j=0;j<n;++j) {
            int i=order[j];
            if (left[i]<=share) {
                out[i]=left[i];
                budget-=left[i];
            } else order[next++]=i;
        }
        // Divide the remainder only once. Giving the first sequence an
        // extra token after each short prompt leaves a systematic bias.
        if (next==n) {
            std::rotate(order.begin(),order.begin()+turn%n,order.begin()+n);
            for (int j=0;j<n;++j) out[order[j]]=share+(j<budget%n);
            break;
        }
        n=next;
    }
    return out;
}
}
