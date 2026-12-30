#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace flow {
// All clocks belong to the inference thread, except arrival (same steady
// clock, network thread). Model time includes a complete synchronized batch.
// It is inclusive for every participating request and must not be summed
// across requests as GPU utilization or standalone request cost.
struct RequestTiming {
    double received{}, pulled{}, tokenized{}, admitted{}, text{};
    double model_ms{}, model_before_text_ms{};
    int prefill_tokens{}, decode_tokens{}, rounds{}, rounds_before_text{};
    int prefill_rounds{}, decode_rounds{};

    void begin(double arrival, double start, double end) {
        if (!(arrival<=start && start<=end) || !std::isfinite(arrival+start+end))
            throw std::logic_error("invalid tokenization clock");
        received=arrival; pulled=start; tokenized=end;
    }
    void admit(double now) {
        if (now<tokenized || !std::isfinite(now)) throw std::logic_error("invalid admission clock");
        admitted=now;
    }
    void observe(int input, bool decode, double elapsed) {
        if ((input>0)==decode || input<0 || !std::isfinite(elapsed) || elapsed<0)
            throw std::logic_error("invalid model observation");
        ++rounds;
        model_ms+=elapsed;
        prefill_tokens+=input;
        decode_tokens+=decode;
        prefill_rounds+=(input>0);
        decode_rounds+=decode;
    }
    void first_text(double now) {
        if (text) return;
        if (now<admitted || !std::isfinite(now)) throw std::logic_error("invalid first text clock");
        text=now;
        model_before_text_ms=model_ms;
        rounds_before_text=rounds;
    }
    double inbox_ms() const { return pulled-received; }
    double tokenize_ms() const { return tokenized-pulled; }
    double queue_ms() const { return admitted-tokenized; }
    double first_text_service_ms() const { return text-admitted; }
    double first_text_server_ms() const { return text-received; }
};
}
