#include "online.hpp"
#include <cmath>
#include <stdexcept>
int main() {
    flow::Online model;
    auto cold = model.predict(64,32,0,0,1);
    if (cold.early || cold.late || cold.typical != 25 + 31*12) throw std::runtime_error("cold");
    for (int index=0; index<20; ++index) model.finish(64,32,6);
    auto warm = model.predict(64,32,65,2,1);
    if (warm.early != 48 || warm.late != 48) throw std::runtime_error("conditional");
    model.observe(1,false,22);
    if (std::abs(model.predict(64,32,65,2,1).typical - 56) > 1e-9) throw std::runtime_error("feedback");
    if (model.predict(64,32,70,7,1).late || model.predict(64,64,0,0,1).late)
        throw std::runtime_error("fallback");
}
