#include "telemetry.hpp"
#include <cmath>
#include <stdexcept>

void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected rolling telemetry");
}

int main() {
    flow::Telemetry t;
    auto empty = t.snapshot();
    check(!empty.wait_p95 && !empty.first_token_p95 && !empty.tpot_p95 && !empty.count);
    t.update(4,4096,200,{256,12,4,300,3,0});
    auto live=t.snapshot().load;
    check(live.reserved+live.prefixes.idle==4352 && live.prefixes.lookups==12 &&
          live.prefixes.hits==4 && live.prefixes.reused==300 && live.prefixes.evictions==3);
    t.update(2,2048,500);
    t.update(0,0,0);
    t.finish({10, 50, 11, {}, 8});
    t.finish({30, 70, {}, {}, 4});
    auto two = t.snapshot();
    check(two.load.active == 0 && two.load.positions == 0 && two.load.reserved == 0);
    check(two.load.peak == 4 && two.load.peak_reserved == 4096 && two.load.peak_positions == 500);
    check(two.wait_p95 == 29 && two.service_p95 == 69 && two.max_skips == 8);
    check(two.first_token_p95 == 11 && !two.tpot_p95);
    for (int i=0; i<flow::Telemetry::window; ++i) t.finish({double(i), 4, {}, 3, 1});
    auto full = t.snapshot();
    check(full.count == 128 && full.max_skips == 1 && full.tpot_p95 == 3);
    check(!full.first_token_p95 && std::abs(*full.wait_p95 - 120.65)<1e-8);
}
