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
        auto policy = config.policy;
        if (policy == Policy::fcfs && stuck) return;
        if (!stuck && policy != Policy::sjf && policy != Policy::hrrn) {
            admit(0);
            continue;
        }
        std::size_t choice = queue.size();
        double best = -INFINITY;
        for (std::size_t pos = 0; pos < queue.size(); ++pos) {
            const auto& req = queue[pos];
            if (policy == Policy::guarded && pos > 0) {
                const auto& prior = queue[pos - 1];
                if (pos > 16 || prior.skips >= config.skip_limit ||
                    now - prior.arrival >= config.wait_limit) break;
            }
            if (req.reserve() > free || (policy == Policy::guarded && !safe(req))) continue;
            double score = policy == Policy::sjf ? -req.estimate : (now - req.arrival) / req.estimate;
            if (score > best) {
                best = score;
                choice = pos;
            }
            if (policy == Policy::fit) break;
        }
        if (choice == queue.size()) return;
        if (choice && stuck && !head) {
            head = queue.front().id;
            for (const auto& req : running) original.push_back(req.id);
        }
        if (choice && stuck) ++stats.bypasses;
        admit(choice);
        if (policy == Policy::guarded) return;
    }
}
}
