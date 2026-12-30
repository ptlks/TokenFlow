#pragma once
#include "admission.hpp"
#include "online.hpp"
#include "kv_peak.hpp"
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace flow {
// Opt-in numeric event stream for adaptive / shadow. The benchmark redirects
// stdout into a fresh file. Never include the prompt, token IDs or user text.
class DispatchTrace {
    double origin;
public:
    static bool enabled() {
        const auto* flag = std::getenv("TOKENFLOW_TRACE");
        return flag && std::string_view(flag)=="1";
    }

    explicit DispatchTrace(double start, const Config& cfg, const Admission& gate) : origin(start) {
        if (gate.mode!=Gate::shadow || cfg.policy!=Policy::adaptive || !cfg.use_length_history)
            throw std::invalid_argument("request tracing requires adaptive with shadow admission");
        std::cout << std::setprecision(17) << (cfg.peak_reservation ? "TF3 " : "TF2 ")
                  << cfg.capacity << ' ' << cfg.slots << ' '
                  << cfg.skip_limit << ' ' << cfg.wait_limit << ' ' << gate.limit_ms
                  << ' ' << int(cfg.protect_ready);
        if (cfg.peak_reservation) std::cout << ' ' << prompt_chunk;
        std::cout << '\n';
    }

    template<class States>
    void arrival(const Scheduler& s, const Request& r, double now, double projected,
                 const Online& speed, int width, const States& states,
                 const std::map<Id,double>& remaining) const {
        std::cout << "A " << r.id << ' ' << r.arrival-origin << ' ' << now-origin
                  << ' ' << r.prompt << ' ' << r.limit << ' ' << r.estimate << ' ' << projected
                  << ' ' << speed.cost(1,0,1,width) << ' ' << speed.cost(1,1,1,width)
                  << ' ' << s.active().size();
        for (const auto& a : s.active()) {
            const auto& st = states.at(a.id);
            std::cout << ' ' << a.id << ' ' << remaining.at(a.id) << ' ' << st.pos << ' ' << st.produced;
        }
        std::cout << ' ' << s.waiting().size();
        for (const auto& w : s.waiting()) std::cout << ' ' << w.id << ' ' << w.skips;
        std::cout << '\n';
    }

    void step(double now, const Scheduler& s) const {
        std::cout << "T " << now-origin << ' ' << s.active().size();
        for (const auto& a : s.active()) std::cout << ' ' << a.id << ' ' << a.skips;
        std::cout << '\n';
    }

    void finish(Id id, double now, int sampled) const {
        std::cout << "F " << id << ' ' << now-origin << ' ' << sampled << '\n';
    }
};
}
