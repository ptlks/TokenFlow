#include "scheduler.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace flow {
Scheduler::Scheduler(Config cfg) : config(cfg) {
    if (cfg.capacity <= 0 || cfg.slots <= 0 || cfg.skip_limit < 0 || !(cfg.wait_limit >= 0))
        throw std::invalid_argument("invalid configuration");
}

int Scheduler::used() const {
    int total = 0;
    for (const auto& req : running) total += req.reserve();
    return total;
}

void Scheduler::submit(Request req) {
    auto same = [&](const Request& item) { return item.id == req.id; };
    if (!req.id || req.prompt < 1 || req.limit < 1 || req.prompt > config.capacity - req.limit ||
        !(req.estimate > 0 && req.early >= 0 && req.late >= req.early) ||
        !std::isfinite(req.arrival + req.estimate + req.late) ||
        std::ranges::any_of(queue, same) || std::ranges::any_of(running, same))
        throw std::invalid_argument("invalid or duplicate request");
    queue.push_back(req);
}

void Scheduler::close_record() {
    if (head && rounds && config.feedback && config.policy == Policy::guarded) {
        if (config.cooldown && double(blocked)/rounds >= 0.25) protect_next = true;
        pressure = 0.8 * pressure + 0.2 * blocked / rounds;
        stats.margin = std::clamp(stats.margin + 0.2 * (pressure - 0.05), 0.0, 0.8);
    }
    original.clear();
    head = 0;
    rounds = blocked = 0;
}

bool Scheduler::remove(Id id) {
    if (protected_head == id) protected_head = 0;
    auto same = [id](const Request& req) { return req.id == id; };
    if (head == id) close_record();
    std::erase(original, id);
    return std::erase_if(running, same) || std::erase_if(queue, same);
}

void Scheduler::update(Id id, double early) {
    if (!std::isfinite(early) || early < 0) throw std::invalid_argument("invalid prediction");
    for (auto& req : running) {
        if (req.id == id) {
            req.early = early;
            return;
        }
    }
    throw std::invalid_argument("unknown active request");
}

void Scheduler::admit(std::size_t index) {
    if (index) ++stats.reorders;
    if (protected_head == queue[index].id) protected_head = 0;
    if (queue[index].id == head) close_record();
    for (std::size_t pos = 0; pos < index; ++pos) ++queue[pos].skips;
    running.push_back(queue[index]);
    queue.erase(queue.begin() + index);
}

bool Scheduler::safe(const Request& candidate) const {
    auto releases = running;
    std::ranges::sort(releases, {}, &Request::early);
    int free = config.capacity - used();
    if (!releases.empty() && (releases.front().early == 0 || protected_head == queue.front().id)) {
        auto smallest = std::ranges::min_element(releases, {}, &Request::reserve);
        return free - candidate.reserve() + smallest->reserve() >= queue.front().reserve();
    }
    for (const auto& req : releases) {
        free += req.reserve();
        if (free >= queue.front().reserve()) {
            return free - candidate.reserve() >= queue.front().reserve() ||
                   (candidate.late > 0 && candidate.late <= req.early * (1 - stats.margin));
        }
    }
    return false;
}

std::size_t Scheduler::adaptive_choice(double now, int free) const {
    const auto& first = queue.front();
    const bool stuck = first.reserve() > free;
    const int available = config.slots - int(running.size());
    const double load = std::max(0, int(queue.size()) - available) / double(queue.size());
    std::size_t choice = stuck ? queue.size() : 0;
    if (!stuck && load == 0) return choice;
    double best = stuck ? -INFINITY : 0;
    double debt = 0;
    int preserve = 0;
    // A candidate crosses every earlier request. The most delayed of them
    // sets the required gain, and any protected request stops the scan.
    for (std::size_t i=1; i<queue.size(); ++i) {
        const auto& prior = queue[i-1];
        double waited = std::max(0.0, now-prior.arrival);
        if (prior.skips >= config.skip_limit || waited >= config.wait_limit) break;
        // After a pass, don't take a runnable predecessor's last opportunity.
        // The largest reservation suffices to keep each individually feasible.
        // We don't reserve their sum or withhold KV while none of them fit.
        if (config.protect_ready && prior.skips>0 && prior.reserve()<=free) {
            if (available==1) break;
            preserve = std::max(preserve,prior.reserve());
        }
        debt = std::max({debt, waited/config.wait_limit, double(prior.skips)/config.skip_limit});
        const auto& candidate = queue[i];
        if (candidate.reserve() > free-preserve) continue;
        double gain = 1 - candidate.estimate/first.estimate;
        // When the head cannot fit, prefer the earliest feasible request at
        // low load. Otherwise require a positive net gain over FCFS.
        double score = load*gain - debt;
        if (score > best) {
            best = score;
            choice = i;
        }
    }
    return choice;
}

std::size_t Scheduler::choose(double now, int free) const {
    auto policy = config.policy;
    if (policy == Policy::adaptive) return adaptive_choice(now,free);
    if (policy != Policy::sjf && policy != Policy::hrrn && queue.front().reserve() <= free)
        return 0;
    if (policy == Policy::fcfs) return queue.size();

    std::size_t choice = queue.size();
    double best = -INFINITY;
    for (std::size_t pos = 0; pos < queue.size(); ++pos) {
        const auto& req = queue[pos];
        // Every earlier request would gain one skip, not just the head.
        if ((policy == Policy::guarded || policy == Policy::bounded) && pos > 0) {
            const auto& prior = queue[pos - 1];
            if (prior.skips >= config.skip_limit) break;
            if (policy == Policy::guarded &&
                (pos > 16 || now - prior.arrival >= config.wait_limit)) break;
        }
        if (req.reserve() > free || (policy == Policy::guarded && !safe(req))) continue;
        if (policy == Policy::fit || policy == Policy::bounded) return pos;
        double score = policy == Policy::sjf ? -req.estimate : (now - req.arrival) / req.estimate;
        if (score > best) {
            best = score;
            choice = pos;
        }
    }
    return choice;
}

void Scheduler::step(double now) {
    if (head) {
        int reference = 0;
        for (const auto& req : running)
            if (std::ranges::find(original, req.id) != original.end()) reference += req.reserve();
        int threshold = config.capacity - queue.front().reserve();
        if (used() > threshold || int(running.size()) >= config.slots) {
            ++rounds;
            ++stats.observed_rounds;
            if (reference <= threshold) {
                ++blocked;
                ++stats.blocked_rounds;
            }
        }
    }
    while (!queue.empty() && int(running.size()) < config.slots) {
        int free = config.capacity - used();
        bool stuck = queue.front().reserve() > free;
        if (stuck && std::ranges::any_of(queue, [free](const auto& req){ return req.reserve() <= free; })) {
            ++stats.opportunities;
            if (protect_next) {
                protected_head = queue.front().id;
                protect_next = false;
            }
        }
        auto choice = choose(now, free);
        if (choice == queue.size()) return;
        if (choice && stuck && !head) {
            head = queue.front().id;
            for (const auto& req : running) original.push_back(req.id);
        }
        if (choice && stuck) ++stats.bypasses;
        admit(choice);
        // Guarded admits at most one backfill per decode round. Ordinary
        // head admissions can still fill all the available slots.
        if (stuck && config.policy == Policy::guarded) return;
    }
}
}
