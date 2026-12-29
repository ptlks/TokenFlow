#include "scheduler.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace flow;
struct Row {
    Request req;
    int duration;
};

struct Options {
    int capacity = 8192;
    int slots = 4;
    int skip_limit = 4;
    int wait_limit = 2000;
    bool detail = false;
    std::string policy;
};

struct Variant {
    std::string_view name;
    Policy policy;
};
constexpr Variant variants[] = {
    {"fcfs", Policy::fcfs}, {"sjf", Policy::sjf}, {"hrrn", Policy::hrrn},
    {"fit", Policy::fit}, {"bounded", Policy::bounded}, {"adaptive", Policy::adaptive},
    {"adaptive-turn", Policy::adaptive},
    {"fixed", Policy::guarded}, {"feedback", Policy::guarded}
};

Options options(int argc, char** argv) {
    if (argc < 2) throw std::runtime_error(
        "usage: replay trace.tsv [--policy NAME] [--detail] [--skip-limit N] "
        "[--wait-limit TICKS] [--capacity N] [--slots N]");
    Options opts;
    for (int i=2; i<argc; ++i) {
        std::string_view flag = argv[i];
        if (flag == "--detail") {
            opts.detail = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("missing value for " + std::string(flag));
        std::string_view arg = argv[i];
        if (flag == "--policy") {
            if (std::ranges::find(variants, arg, &Variant::name) == std::end(variants))
                throw std::invalid_argument("unknown policy: " + std::string(arg));
            opts.policy = arg;
            continue;
        }
        int value = 0;
        auto [ptr, error] = std::from_chars(arg.data(), arg.data()+arg.size(), value);
        if (error != std::errc{} || ptr != arg.data()+arg.size() || value < 0)
            throw std::invalid_argument("expected nonnegative integer for " + std::string(flag));
        if (flag == "--capacity") opts.capacity = value;
        else if (flag == "--slots") opts.slots = value;
        else if (flag == "--skip-limit") opts.skip_limit = value;
        else if (flag == "--wait-limit") opts.wait_limit = value;
        else throw std::invalid_argument("unknown option: " + std::string(flag));
    }
    return opts;
}

std::vector<Row> read_trace(const char* file) {
    std::ifstream input(file);
    std::vector<Row> rows;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        fields >> std::ws;
        if (fields.eof() || fields.peek() == '#') continue;
        Row row{};
        auto& req = row.req;
        if (fields.peek() == '-' || !(fields >> req.id >> req.arrival >> req.prompt >> req.limit >>
              req.estimate >> req.early >> req.late >> row.duration) ||
            row.duration < 1 || !(req.arrival >= 0 && req.arrival <= 1e12) ||
            (!rows.empty() && req.arrival < rows.back().req.arrival))
            throw std::runtime_error("invalid trace row: " + line);
        fields >> std::ws;
        if (!fields.eof() && fields.peek() != '#')
            throw std::runtime_error("unexpected trace column: " + line);
        rows.push_back(row);
    }
    if (rows.empty()) throw std::runtime_error("missing or empty trace");
    return rows;
}

void replay(Variant variant, const std::vector<Row>& rows, const Options& opts) {
    auto [name, policy] = variant;
    Config cfg{opts.capacity, opts.slots, policy, opts.skip_limit, double(opts.wait_limit),
               name != "fixed"};
    cfg.protect_ready = name=="adaptive-turn";
    Scheduler engine(cfg);
    std::map<Id,int> duration;
    std::map<Id,std::int64_t> start, end;
    for (const auto& row : rows)
        if (!duration.emplace(row.req.id, row.duration).second) throw std::runtime_error("duplicate id");
    std::size_t next = 0;
    std::int64_t now = 0;
    while (end.size() < rows.size()) {
        if (engine.active().empty() && engine.waiting().empty() && next < rows.size())
            now = std::max(now, std::int64_t(std::ceil(rows[next].req.arrival)));
        while (next < rows.size() && rows[next].req.arrival <= now)
            engine.submit(rows[next++].req);
        auto current = engine.active();
        for (const auto& req : current) {
            if (now - start.at(req.id) == duration.at(req.id)) {
                engine.remove(req.id);
                end[req.id] = now;
            } else {
                engine.update(req.id, std::max(0.0, req.early - 1));
            }
        }
        // Decisions are reconstructed from the waiting queue only in detail
        // mode. The scheduler itself never receives the trace's actual duration.
        std::vector<Request> before;
        int free = opts.capacity - engine.used();
        if (opts.detail) before = engine.waiting();
        engine.step(now);
        for (const auto& req : engine.active()) {
            if (!start.try_emplace(req.id, now).second || !opts.detail) continue;
            auto found = std::ranges::find(before, req.id, &Request::id);
            if (found == before.end()) throw std::logic_error("admission missing from queue");
            auto passed = found - before.begin();
            auto reason = !passed ? "head" : before.front().reserve() > free ? "backfill" : "priority";
            std::cout << name << ',' << req.id << ',' << req.arrival << ',' << now << ','
                      << now + duration.at(req.id) << ',' << now - req.arrival << ','
                      << req.skips << ',' << passed << ',' << reason << ',' << before.front().id
                      << ',' << free << ',' << req.reserve() << ',' << req.estimate << '\n';
            before.erase(found);
            free -= req.reserve();
        }
        ++now;
    }
    if (opts.detail) return;
    std::vector<double> latency;
    double worst = 0;
    for (const auto& row : rows) {
        latency.push_back(end.at(row.req.id)-row.req.arrival);
        worst = std::max(worst, start.at(row.req.id)-row.req.arrival);
    }
    auto& stats = engine.metrics();
    std::cout << name << ',' << rows.size() << ','
              << std::accumulate(latency.begin(), latency.end(), 0.0) / latency.size()
              << ',' << worst << ',' << stats.opportunities << ',' << stats.bypasses
              << ',' << stats.blocked_rounds << ',' << stats.margin << '\n';
}

int main(int argc, char** argv) try {
    auto opts = options(argc, argv);
    auto trace = read_trace(argv[1]);
    if (opts.detail)
        std::cout << "policy,id,arrival,start,finish,wait,skips,passed,reason,head,free_before,reserve,estimate\n";
    else
        std::cout << "policy,requests,mean_ticks,max_wait_ticks,opportunities,bypasses,blocked_ticks,margin\n";
    for (auto variant : variants)
        if (opts.policy.empty() || opts.policy == variant.name) replay(variant, trace, opts);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
