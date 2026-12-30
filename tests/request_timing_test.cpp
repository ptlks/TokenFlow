#include "request_timing.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

void check(bool b) { if (!b) throw std::runtime_error("request timing invariant"); }
int main() {
    flow::RequestTiming t;
    t.begin(10,25,28);
    t.admit(78);
    t.observe(64,false,6);
    t.observe(32,false,5);
    t.observe(0,true,3); // The first token's text was empty, a later one emits text.
    t.first_text(99);
    t.observe(0,true,4);
    t.first_text(108);
    check(t.inbox_ms()==15 && t.tokenize_ms()==3 && t.queue_ms()==50);
    check(t.first_text_server_ms()==t.inbox_ms()+t.tokenize_ms()+t.queue_ms()+t.first_text_service_ms());
    check(t.first_text_service_ms()==21 && t.model_before_text_ms==14);
    check(t.rounds_before_text==3 && t.rounds==4 && t.prefill_rounds==2 && t.decode_rounds==2);
    check(t.prefill_tokens==96 && t.decode_tokens==2 && t.model_ms==18);
    for (int k=0;k<6;++k) {
        bool caught=false;
        try {
            if (k==0) t.observe(0,false,1);
            if (k==1) t.observe(2,true,1);
            if (k==2) t.observe(2,false,-1);
            if (k==3) t.observe(2,false,std::numeric_limits<double>::infinity());
            if (k==4) t.begin(10,8,12);
            if (k==5) t.admit(27);
        } catch (const std::logic_error&) { caught=true; }
        check(caught);
    }
}
