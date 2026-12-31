#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace flow {
using Id = std::uint64_t;
enum class Policy { fcfs, sjf, hrrn, fit, guarded, bounded, adaptive };

struct Request {
    Id id;
    int prompt;
    int limit;
    double arrival;
    double estimate;
    double early;
    double late;
    int skips = 0;
    int progress = 0; // successful model rounds since admission, for peak reservations
    int reserve() const { return prompt + limit; }
};

struct Config {
    int capacity;
    int slots;
    Policy policy;
    int skip_limit = 4;
    double wait_limit = 2000;
    bool feedback = true;
    bool cooldown = false;
    bool use_length_history = true;
    bool protect_ready = false;
    bool peak_reservation = false;
};

struct Stats {
    int opportunities = 0;
    int bypasses = 0;
    int reorders = 0;
    int blocked_rounds = 0;
    int observed_rounds = 0;
    double margin = 0.2;
};

class Scheduler {
    Config config;
    std::vector<Request> queue, running;
    std::vector<Id> original;
    Stats stats;
    Id head = 0;
    Id protected_head = 0;
    bool protect_next = false;
    int rounds = 0, blocked = 0;
    double pressure = 0.05;
    void close_record();
    void admit(std::size_t index);
    bool safe(const Request& candidate) const;
    bool fits(const Request& candidate, int free) const;
    std::size_t choose(double now, int free) const;
    std::size_t adaptive_choice(double now, int free) const;
public:
    explicit Scheduler(Config cfg);
    void submit(Request request);
    bool remove(Id id);
    void update(Id id, double early);
    void step(double now);
    void step(double now, std::span<const Id> deferred);
    // Call once per successful synchronous model batch, never on a mere poll.
    void advance_round();
    int used() const;
    const auto& active() const { return running; }
    const auto& waiting() const { return queue; }
    const auto& metrics() const { return stats; }
};
}
