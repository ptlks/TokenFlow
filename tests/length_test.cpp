#include "length.hpp"
#include <cmath>
#include <stdexcept>
#include <iostream>

void check(bool result) {
    if (!result) throw std::runtime_error("length estimator invariant");
}

int main() {
    flow::LengthHistory h;
    check(h.predict(20,48).steps == 48);
    for (int i=0;i<4;++i) {
        h.add(20,2,true);
        h.add(20,2,false);
        h.add(20,6,true);
    }
    // At 2, four of twelve stop and four are censored. At 6 all
    // four remaining observations stop. E[min(T,9)] = 2 + 4*2/3.
    check(std::abs(h.predict(20,9).steps - 14.0/3) < 1e-9);
    check(h.predict(20,2).steps == 2);
    check(h.predict(20,10,2).at_risk == 4);
    check(h.predict(20,10,2).steps == 8);
    check(h.quantiles<3>(20,9) == std::array{2,6,6});
    check(h.quantiles<3>(20,4) == std::array{2,4,4});
    check(h.quantiles<3>(20,10,2) == std::array{8,8,8});
    check(h.predict(400,9).at_risk == 0);
    for (int i=0;i<256;++i) h.add(20,40,true);
    check(h.predict(20,512,32).steps == 8);
    check(h.predict(20,512).at_risk == 256);
    for (int i=0;i<256;++i) h.add(20,48,false);
    check(h.predict(20,256).steps == 256);
    check(h.predict(20,512,511).steps == 1);
    check(h.quantiles<4>(20,100,4) == std::array{96,96,96,96});
    flow::LengthHistory tail;
    for (int i=0;i<8;++i) {
        tail.add(20,1,true);
        tail.add(20,4,true);
        tail.add(20,6,false);
    }
    check(tail.quantiles<4>(20,12,2)==std::array{2,2,10,10});
    std::cout << "cold start, EOS, censoring, conditional length and eviction passed\n";
}
