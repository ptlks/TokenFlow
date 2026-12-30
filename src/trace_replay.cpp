// Offline audit of TF1, TF2 and TF3 traces. Future outcomes are read only after the
// arrival-time estimator and every observed dispatch have been reproduced.
#include "admission.hpp"
#include "kv_peak.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>

using namespace flow;
namespace {
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<class T> T read(std::istream& in) {
    T value{};
    require(bool(in>>value),"missing field");
    return value;
}

struct Job {
    Request req;
    Scheduler snapshot;
    std::size_t tick;
    double observed_at, projected, mixed, decode;
    std::map<Id,double> remaining;
    std::map<Id,int> generated;
    bool dispatched = false, expired = false;
    std::size_t start = 0, end = 0;
    double wait = 0, finish = 0;
    int skips = 0, sampled = 0;
};

class Audit {
    Scheduler live;
    Admission gate;
    std::vector<double> clock;
    std::map<Id,Job> jobs;
    double last = 0;
    int completed = 0, expired = 0;

    double timestamp(std::istream& in) {
        auto time = read<double>(in);
        require(time>=last && std::isfinite(time),"non-monotone clock");
        return last = time;
    }

    void arrival(std::istream& in) {
        auto id = read<Id>(in);
        auto at = read<double>(in);
        auto now = timestamp(in);
        require(at>=0 && at<=now && (jobs.empty() || id>jobs.rbegin()->first),"bad arrival order");
        Request req{id,read<int>(in),read<int>(in),at,read<double>(in),0,0};
        Job job{req,live,clock.size(),now,read<double>(in),read<double>(in),read<double>(in),{},{}};
        require(job.mixed>0 && job.decode>0 && !gate.expired(at,now),"invalid forecast input");
        require(read<std::size_t>(in)==live.active().size(),"active count mismatch");
        for (const auto& r : live.active()) {
            require(read<Id>(in)==r.id,"active ID mismatch");
            job.remaining[r.id] = read<double>(in);
            const int pos = read<int>(in), produced = read<int>(in);
            const auto ticks = int(clock.size()-jobs.at(r.id).start);
            const auto chunks = (r.prompt+63)/64;
            require(pos==std::min(64*ticks,r.prompt)+std::max(0,ticks-chunks) &&
                    produced==std::max(0,ticks-chunks+1),"token progress mismatch");
            job.generated[r.id] = produced;
        }
        require(read<std::size_t>(in)==live.waiting().size(),"waiting count mismatch");
        for (const auto& w : live.waiting())
            require(read<Id>(in)==w.id && read<int>(in)==w.skips,"waiting order or skips mismatch");
        auto predicted = gate.projected_wait(live,req,now,job.remaining);
        require(std::abs(predicted-job.projected)<1e-5,"forecast mismatch");
        live.submit(req);
        jobs.emplace(id,std::move(job));
    }

    void step(std::istream& in) {
        const double now = timestamp(in);
        std::vector<Id> stale;
        for (const auto& r : live.waiting()) {
            if (!gate.expired(r.arrival,now)) continue;
            auto& j = jobs.at(r.id);
            j.expired = true;
            j.skips = r.skips;
            j.wait = now-r.arrival;
            ++expired;
            stale.push_back(r.id);
        }
        for (Id id : stale) live.remove(id);
        live.step(now);
        require(read<std::size_t>(in)==live.active().size(),"dispatch count mismatch");
        for (const auto& r : live.active()) {
            require(read<Id>(in)==r.id && read<int>(in)==r.skips,"dispatch order or skips mismatch");
            auto& j = jobs.at(r.id);
            if (j.dispatched) continue;
            j.dispatched = true;
            j.start = clock.size();
            j.wait = now-r.arrival;
            j.skips = r.skips;
        }
        clock.push_back(now);
        live.advance_round(); // F records remove finished sequences before the next decision
    }

    void finish(std::istream& in) {
        auto id = read<Id>(in);
        auto& j = jobs.at(id);
        require(j.dispatched && !j.sampled && live.remove(id),"invalid release");
        j.finish = timestamp(in);
        j.sampled = read<int>(in);
        j.end = clock.size(); // first eligible tick for slot reuse
        require(j.sampled>0 && j.sampled<=j.req.limit &&
            j.end-j.start==std::size_t((j.req.prompt+63)/64+j.sampled-1),"decode rounds mismatch");
        ++completed;
    }

    // Freeze the observed wall clock and each measured job's number of rounds.
    // Omit every future arrival, including later requests in the same inbox batch.
    // If this starts a job that never ran, its duration is unknown. Do not invent it.
    std::optional<double> without_future(const Job& j) const {
        auto s = j.snapshot;
        s.submit(j.req);
        std::map<Id,std::size_t> reuse;
        for (const auto& a : s.active()) reuse[a.id] = jobs.at(a.id).end;
        for (std::size_t t=j.tick;t<clock.size();++t) {
            const auto now = clock[t];
            if (gate.expired(j.req.arrival,now)) return now-j.req.arrival;
            for (auto it=reuse.begin();it!=reuse.end();) {
                if (it->second<=t) {
                    s.remove(it->first);
                    it = reuse.erase(it);
                } else ++it;
            }
            std::vector<Id> stale;
            for (const auto& w : s.waiting())
                if (gate.expired(w.arrival,now)) stale.push_back(w.id);
            for (auto id : stale) s.remove(id);
            s.step(now);
            for (const auto& a : s.active())
                if (a.id==j.req.id) return now-j.req.arrival;
            for (const auto& a : s.active()) {
                if (reuse.contains(a.id)) continue;
                const auto& other = jobs.at(a.id);
                if (!other.dispatched) return {};
                reuse[a.id] = t + other.end-other.start;
            }
            s.advance_round();
        }
        return {};
    }

public:
    Audit(Config cfg, int limit) : live(cfg), gate{Gate::shadow,limit} {
        require(cfg.capacity<=8192 && cfg.slots<=4 && limit>0 && limit<120000,"bad header");
    }

    void verify(std::istream& file) {
        bool closed = false;
        for (std::string line;std::getline(file,line);) {
            require(!closed,"events after trailer");
            std::istringstream in(line);
            switch (read<char>(in)) {
                case 'A': arrival(in); break;
                case 'T': step(in); break;
                case 'F': finish(in); break;
                case 'Z':
                    require(read<int>(in)==completed && read<int>(in)==expired && read<int>(in)==0,
                            "unexpected completion, expiry or cancellation count");
                    closed = true;
                    break;
                default: throw std::runtime_error("unknown event");
            }
            require((in>>std::ws).eof(),"extra fields");
        }
        require(closed && !jobs.empty() && live.waiting().empty() && live.active().empty() &&
                jobs.size()==std::size_t(completed+expired),"incomplete trace");
    }

    void report() const {
        std::cout<<"trace_id,prompt,limit,arrival_ms,observed_ms,active,waiting,used,skips,"
                    "point_ms,active_steps_ms,active_release_ms,known_service_ms,"
                    "unserved_ahead,no_future_ms,actual_ms,expired,sampled,service_ms\n";
        std::cout << std::fixed << std::setprecision(6);
        for (const auto& [id,j] : jobs) {
            auto costs = j.remaining;
            auto project = [&] {
                return gate.projected_wait(j.snapshot,j.req,j.observed_at,costs);
            };
            for (const auto& a : j.snapshot.active()) {
                const auto& other = jobs.at(a.id);
                int chunks = std::max(0,(a.prompt+63)/64-int(j.tick-other.start));
                int steps = other.sampled-j.generated.at(a.id);
                costs[a.id] = chunks*j.mixed + (steps-(chunks>0))*j.decode;
            }
            const auto lengths = project();
            for (const auto& a : j.snapshot.active())
                costs[a.id] = jobs.at(a.id).finish-j.observed_at;
            const auto releases = project();
            int unknown = 0;
            for (const auto& w : j.snapshot.waiting()) {
                const auto& other = jobs.at(w.id);
                if (other.dispatched) costs[w.id] = other.finish-clock[other.start];
                else ++unknown;
            }
            const auto service = project();
            const auto isolated = without_future(j);
            std::cout << id << ',' << j.req.prompt << ',' << j.req.limit << ',' << j.req.arrival
                      << ',' << j.observed_at << ',' << j.snapshot.active().size() << ','
                      << j.snapshot.waiting().size() << ',' << j.snapshot.used() << ',' << j.skips
                      << ',' << j.projected << ',' << lengths << ',' << releases << ',' << service
                      << ',' << unknown << ',';
            if (isolated) std::cout << *isolated;
            std::cout << ',' << j.wait << ',' << j.expired << ',' << j.sampled << ',';
            if (j.dispatched) std::cout << j.finish-clock[j.start];
            std::cout << '\n';
        }
        std::cerr << jobs.size()<<" jobs, "<<clock.size()<<" scheduler rounds verified\n";
    }
};
}

int main(int argc,char** argv) try {
    if (argc!=2) throw std::runtime_error("usage: dispatch_replay FILE.trace");
    std::ifstream input(argv[1]);
    std::string line;
    require(bool(std::getline(input,line)),"cannot read trace");
    std::istringstream header(line);
    const auto format = read<std::string>(header);
    require(format=="TF1" || format=="TF2" || format=="TF3","unknown trace format");
    Config cfg{read<int>(header),read<int>(header),Policy::adaptive,read<int>(header),read<double>(header)};
    const int deadline = read<int>(header);
    if (format!="TF1") {
        auto protect = read<int>(header);
        require(protect==0 || protect==1,"bad protection flag");
        cfg.protect_ready = protect;
        if (format=="TF3") {
            require(read<int>(header)==prompt_chunk,"unsupported chunk size");
            cfg.peak_reservation = true;
        }
    }
    Audit audit(cfg,deadline);
    require((header>>std::ws).eof(),"extra header fields");
    audit.verify(input);
    audit.report();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
