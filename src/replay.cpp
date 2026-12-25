#include "scheduler.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace flow;
struct Row {
    Request req;
    int duration;
};

std::vector<Row> read_trace(const char* file) {
    std::ifstream input(file);
    std::vector<Row> rows;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') continue;
        std::istringstream fields(line);
        Row row{};
        auto& req = row.req;
        if (!(fields >> req.id >> req.arrival >> req.prompt >> req.limit >>
              req.estimate >> req.early >> req.late >> row.duration) ||
            row.duration < 1 || req.arrival < 0 ||
            (!rows.empty() && req.arrival < rows.back().req.arrival))
            throw std::runtime_error("invalid trace row: " + line);
        rows.push_back(row);
    }
    if (rows.empty()) throw std::runtime_error("missing or empty trace");
    return rows;
}

void replay(std::string name, Policy policy, const std::vector<Row>& rows) {
    Scheduler engine({8192, 4, policy, 4, 2000, name != "fixed"});
    std::map<Id,int> duration, start, end;
    for (const auto& row : rows)
        if (!duration.emplace(row.req.id, row.duration).second) throw std::runtime_error("duplicate id");
    std::size_t next = 0;
    int now = 0;
    while (end.size() < rows.size()) {
        if (engine.active().empty() && engine.waiting().empty() && next < rows.size())
            now = std::max(now, int(rows[next].req.arrival));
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
        engine.step(now);
        for (const auto& req : engine.active()) start.try_emplace(req.id, now);
        ++now;
    }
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
    if (argc != 2) throw std::runtime_error("usage: replay trace.tsv");
    auto trace = read_trace(argv[1]);
    std::cout << "policy,requests,mean_ticks,max_wait_ticks,opportunities,bypasses,blocked_ticks,margin\n";
    replay("fcfs", Policy::fcfs, trace);
    replay("sjf", Policy::sjf, trace);
    replay("hrrn", Policy::hrrn, trace);
    replay("fit", Policy::fit, trace);
    replay("fixed", Policy::guarded, trace);
    replay("feedback", Policy::guarded, trace);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
