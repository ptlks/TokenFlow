#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace flow {
enum class EvictPolicy { lru, freq, density, decay };

inline const char* evict_policy_name(EvictPolicy p) {
    switch (p) {
        case EvictPolicy::lru: return "lru";
        case EvictPolicy::freq: return "freq";
        case EvictPolicy::density: return "density";
        case EvictPolicy::decay: return "decay";
    }
    throw std::invalid_argument("invalid prefix eviction policy");
}

inline EvictPolicy parse_evict_policy(std::string_view s) {
    if (s=="lru") return EvictPolicy::lru;
    if (s=="freq") return EvictPolicy::freq;
    if (s=="density") return EvictPolicy::density;
    if (s=="decay") return EvictPolicy::decay;
    throw std::invalid_argument("TOKENFLOW_PREFIX_EVICT must be lru, freq, density or decay");
}

inline std::vector<std::int32_t> committed_prefix_tokens(
        std::span<const std::int32_t> input, std::span<const std::int32_t> committed_answer,
        int pos, bool include_generated) {
    if (!include_generated) return {input.begin(),input.end()};
    if (pos<0 || input.size()+committed_answer.size()!=std::size_t(pos))
        throw std::logic_error("committed KV token count mismatch");
    std::vector<std::int32_t> tokens;
    tokens.reserve(pos);
    tokens.insert(tokens.end(),input.begin(),input.end());
    tokens.insert(tokens.end(),committed_answer.begin(),committed_answer.end());
    return tokens;
}

// An idle sequence can keep a prefix of a completed request. A hit takes
// ownership of that same sequence. There is no copy and no active KV sharing.
// The backend callback trim(slot, keep) must leave exactly [0,keep) on success
// and clear the entire sequence on failure.
class PrefixPool {
public:
    struct Input {
        std::string_view key;
        std::span<const std::int32_t> tokens;
        std::uint64_t source{};
    };
    struct Grant { int slot=0, reused=0; std::uint64_t source{}; };
    struct Stats {
        int idle=0;
        std::uint64_t lookups=0, hits=0, reused=0, evictions=0, fallbacks=0;
    };
    static constexpr int minimum=32;
private:
    struct Slot {
        bool active=false;
        std::uint64_t age=0;
        std::string key;
        std::vector<std::int32_t> prompt;
        std::uint64_t source{};
    };
    struct Access {
        std::string key;
        int reused_chunks=0;
    };
    struct EvictionRank {
        int slot=-1;
        std::uint64_t age=0, num=0, den=1;
        bool warm=false;

        bool operator<(const EvictionRank& other) const {
            if (warm!=other.warm) return !warm;
            const auto left=num*other.den, right=other.num*den;
            if (left!=right) return left<right;
            if (age!=other.age) return age<other.age;
            return slot<other.slot;
        }
    };
    int width, limit, alignment;
    EvictPolicy policy;
    std::array<Slot,8> slots;
    static constexpr std::size_t window=32;
    std::array<Access,window> history{};
    std::size_t next_access=0;
    Stats stats;
    std::uint64_t clock=0;

    int common(const Slot& s, const Input& in) const {
        return reusable({s.key,s.prompt},in);
    }
    void forget(int i) {
        auto& s=slots[i];
        stats.idle-=int(s.prompt.size());
        s=Slot{};
    }
    EvictionRank eviction_rank(int k, int allowed) const {
        const auto& slot=slots[k];
        EvictionRank rank{k,slot.age};
        if (policy==EvictPolicy::lru) return rank;
        if (policy==EvictPolicy::density || policy==EvictPolicy::decay) {
            rank.num=1;
            rank.den=std::max<std::uint64_t>(1,slot.prompt.size()/alignment);
        }
        if (policy==EvictPolicy::decay) {
            bool recent_hit=false;
            // next_access points past the newest keyed access, including misses.
            for (std::size_t d=0;d<window;++d) {
                const auto& entry=history[(next_access+window-1-d)%window];
                if (entry.reused_chunks<=0 || entry.key!=slot.key) continue;
                if (d<8) recent_hit=true;
                const auto weight=8u>>(d/8);
                rank.num+=std::uint64_t(entry.reused_chunks)*weight;
            }
            const bool probation=int(slot.prompt.size())<=allowed/2 && (clock-slot.age)<4;
            rank.warm=recent_hit || probation;
            return rank;
        }
        for (const auto& entry : history) {
            if (entry.reused_chunks<=0 || entry.key!=slot.key) continue;
            rank.num+=policy==EvictPolicy::freq ? 1 : entry.reused_chunks;
        }
        return rank;
    }
    void evict(int allowed, auto& trim) {
        while (stats.idle>allowed) {
            EvictionRank victim;
            for (int k=0;k<width;++k) {
                if (slots[k].prompt.empty()) continue;
                const auto rank=eviction_rank(k,allowed);
                if (victim.slot<0 || rank<victim) victim=rank;
            }
            const int i=victim.slot;
            if (i<0 || slots[i].prompt.empty()) throw std::logic_error("invalid idle KV accounting");
            trim(i,0);
            forget(i);
            ++stats.evictions;
        }
    }
public:
    PrefixPool(int n, int tokens, int align=1, EvictPolicy policy=EvictPolicy::lru)
        : width(n),limit(tokens),alignment(align),policy(policy) {
        if (n<1 || n>8 || tokens<0 || align<1) throw std::invalid_argument("prefix pool configuration");
    }
    const Stats& metrics() const { return stats; }
    int reusable(Input cached, Input candidate) const {
        if (candidate.key.empty() || candidate.key!=cached.key) return 0;
        // No cached logits. Re-evaluate the last token and any partial chunk.
        const int end=std::min({limit,int(cached.tokens.size()),int(candidate.tokens.size())-1});
        int n=0;
        while (n<end && cached.tokens[n]==candidate.tokens[n]) ++n;
        n-=n%alignment;
        return n>=minimum ? n : 0;
    }
    int best_idle(Input candidate) const {
        int best=0;
        for (int i=0;i<width;++i)
            if (!slots[i].active) best=std::max(best,common(slots[i],candidate));
        return best;
    }

    // Assign a newly admitted batch together. Maximizing total shared length
    // avoids an early short match taking the only slot useful to a later request.
    std::array<Grant,8> preview(std::span<const Input> in) const {
        std::array<Grant,8> out{};
        std::array<int,8> ids{};
        int n=0;
        for (int i=0;i<width;++i) if (!slots[i].active) ids[n++]=i;
        if (in.size()>std::size_t(n)) throw std::logic_error("no idle sequence");
        if (in.empty()) return out;
        const int count=int(in.size());
        if (stats.idle) {
            // Prefer unused slots, then older entries for equal scores.
            std::stable_sort(ids.begin(),ids.begin()+n,[&](int a,int b){
                return slots[a].age<slots[b].age;
            });
            int weight[8][8]{};
            for (int r=0;r<count;++r) for (int c=0;c<n;++c)
                weight[r][c]=common(slots[ids[c]],in[r]);
            int best[256]{}, choice[256]{};
            for (unsigned mask=(1u<<n)-1; ; --mask) {
                const int r=std::popcount(mask);
                if (r<count) {
                    best[mask]=-1;
                    for (int c=0;c<n;++c) if (!(mask & (1u<<c))) {
                        const int value=weight[r][c]+best[mask|(1u<<c)];
                        if (value>best[mask]) {
                            best[mask]=value;
                            choice[mask]=c;
                        }
                    }
                }
                if (!mask) break;
            }
            unsigned mask=0;
            for (int r=0;r<count;++r) {
                const int c=choice[mask];
                const int reused=weight[r][c];
                out[r]={ids[c],reused,reused ? slots[ids[c]].source : 0};
                mask|=1u<<c;
            }
        } else {
            for (int r=0;r<count;++r) out[r].slot=ids[r];
        }
        return out;
    }

    std::array<Grant,8> acquire(std::span<const Input> in, int free, auto&& trim) {
        if (free<0) throw std::logic_error("negative free KV");
        auto out=preview(in);
        if (in.empty()) return out;
        for (std::size_t r=0;r<in.size();++r) {
            auto& [i,reused,source]=out[r];
            if (limit && !in[r].key.empty()) ++stats.lookups;
            if (!slots[i].prompt.empty()) {
                if (!reused) ++stats.evictions;
                if (!trim(i,reused)) {
                    ++stats.fallbacks;
                    reused=0;
                    source=0;
                }
                forget(i);
            }
            slots[i].active=true;
            if (reused) {
                ++stats.hits;
                stats.reused+=reused;
            }
            // Keyed misses advance the window too. Record actual reuse after trim fallback.
            if (policy!=EvictPolicy::lru && !in[r].key.empty()) {
                auto& entry=history[next_access];
                entry.key=in[r].key;
                entry.reused_chunks=reused/alignment;
                next_access=(next_access+1)%history.size();
            }
        }
        evict(std::min(limit,free),trim);
        return out;
    }

    // Pass an empty input on timeout, cancellation or an unkeyed request.
    void retire(int i, Input in, int free, auto&& trim) {
        if (free<0 || i<0 || i>=width || !slots[i].active)
            throw std::logic_error("invalid sequence retirement");
        const int allowed=std::min(limit,free);
        int n=in.key.empty() ? 0 : std::min(allowed,int(in.tokens.size()));
        n-=n%alignment;
        const int keep=n>=minimum ? n : 0;
        auto& slot=slots[i];
        slot.active=false;
        if (!trim(i,keep)) {
            ++stats.fallbacks;
        } else if (keep) {
            slot.key=in.key;
            slot.prompt.assign(in.tokens.begin(),in.tokens.begin()+keep);
            slot.age=++clock;
            slot.source=in.source;
            stats.idle+=keep;
        }
        evict(allowed,trim);
    }
};
}
