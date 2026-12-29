#include "service.hpp"
#include "llama_utils.hpp"
#include "online.hpp"
#include "length.hpp"
#include "scenarios.hpp"
#include "dispatch_trace.hpp"
#include <boost/json.hpp>
#include <array>
#include <map>
#include <optional>

namespace json = boost::json;
using namespace flow;

struct State {
    std::shared_ptr<Job> job;
    Tokens input;
    int slot = -1, pos = 0, produced = 0, row = -1;
    llama_token next{};
    std::string pending{};
    double admitted{}, first{}, last{};
    int visible{};
    LengthHistory::Estimate length{};
    double cap_ms{}, median_ms{}, mean_ms{};
    double remaining32{};
    std::optional<double> projected_wait{};
    std::optional<int> expired_draws{};
    double scenario_us{};
    std::optional<double> reviewed_wait{};
    double review_at{};
    bool traced{};
    void queue_fields(json::object& out) const {
        if (traced) out["trace_id"] = job->id;
        if (projected_wait) out["predicted_wait_ms"] = *projected_wait;
        if (expired_draws) {
            out["expired_draws"] = *expired_draws;
            out["draws"] = Admission::draws;
            out["scenario_us"] = scenario_us;
        }
        if (reviewed_wait) {
            out["review_at_ms"] = review_at;
            out["reviewed_wait_ms"] = *reviewed_wait;
        }
    }
};

std::string frame(Id id, const std::string& text, const char* reason = nullptr,
                  json::object stats = {}) {
    json::object choice{{"index",0},{"delta",json::object{{"content",text}}},
                        {"finish_reason",reason ? json::value(reason) : json::value(nullptr)}};
    json::object chunk{{"id","tf-"+std::to_string(id)},{"object","chat.completion.chunk"},
                       {"choices",json::array{choice}}};
    if (reason) chunk["tokenflow"] = std::move(stats);
    return "data: " + json::serialize(chunk) + "\n\n";
}

std::string complete_bytes(std::string& buffer, bool last) {
    std::string output;
    std::size_t offset = 0;
    while (offset < buffer.size()) {
        unsigned char lead = buffer[offset];
        int length = lead < 128 ? 1 : lead >= 194 && lead <= 223 ? 2 :
                     lead >= 224 && lead <= 239 ? 3 : lead >= 240 && lead <= 244 ? 4 : 0;
        if (offset+length > buffer.size() && !last) break;
        bool valid = length && offset+length <= buffer.size();
        for (int index=1; valid && index<length; ++index)
            valid = (buffer[offset+index] & 0xc0) == 0x80;
        if (valid && length >= 3) {
            unsigned char second = buffer[offset+1];
            valid = !(lead==224 && second<160) && !(lead==237 && second>=160) &&
                    !(lead==240 && second<144) && !(lead==244 && second>=144);
        }
        if (valid) {
            output.append(buffer,offset,length);
            offset += length;
        } else {
            output += "\xef\xbf\xbd";
            ++offset;
        }
    }
    buffer.erase(0,offset);
    return output;
}

void infer(Channel& bus,llama_context* ctx,const llama_model* model,Config config) {
    Scheduler scheduler(config);
    Online predictor;
    LengthHistory lengths;
    auto vocab = llama_model_get_vocab(model);
    auto batch = own<llama_batch_ext_free>(llama_batch_ext_init(ctx));
    auto greedy = own<llama_sampler_free>(llama_sampler_init_greedy());
    std::array<bool,4> taken{};
    std::map<Id,State> requests;
    auto publish = [&] {
        int positions = 0;
        for (const auto& req : scheduler.active()) positions += requests.at(req.id).pos;
        bus.telemetry.update(int(scheduler.active().size()),scheduler.used(),positions);
    };
    auto retire = [&](Id id) {
        auto& state = requests.at(id);
        if (state.slot >= 0) {
            release(ctx,state.slot);
            taken[state.slot] = false;
        }
        scheduler.remove(id);
        requests.erase(id);
        publish();
        --bus.outstanding;
    };
    const auto gate = bus.admission;
    std::optional<DispatchTrace> trace;
    if (DispatchTrace::enabled()) trace.emplace(bus.started,config,gate);
    auto reject = [&](const State& state, double now, bool early) {
        json::object error{{"error","queue wait limit"}, {"max_queue_ms",gate.limit_ms},
            {"reason",early ? "queue_predicted" : "queue_expired"},
            {"wait_ms",now-state.job->arrival}};
        state.queue_fields(error);
        if (early) ++bus.queue_predicted;
        else ++bus.queue_expired;
        ++bus.rejected;
        state.job->send(429,json::serialize(error),true);
    };
    auto remaining = [&] {
        std::map<Id,double> times;
        for (const auto& req : scheduler.active()) {
            const auto& state = requests.at(req.id);
            if (state.job->cancelled) {
                times[req.id] = 0;
            } else if (config.policy == Policy::adaptive) {
                const double steps = config.use_length_history
                    ? lengths.predict(req.prompt,req.limit,state.produced).steps
                    : req.limit - state.produced;
                times[req.id] = predictor.cost(req.prompt,state.pos,steps,config.slots);
            } else {
                times[req.id] = predictor.predict(req.prompt,req.limit,state.pos,
                                                  state.produced,config.slots).typical;
            }
        }
        return times;
    };
    while (!bus.stop) {
        std::deque<std::shared_ptr<Job>> arrivals;
        {
            std::unique_lock lock(bus.mutex);
            if (requests.empty()) bus.ready.wait(lock,[&]{return bus.stop || !bus.inbox.empty();});
            if (bus.stop) break;
            for (int count=0; count<4 && !bus.inbox.empty(); ++count) {
                arrivals.push_back(bus.inbox.front());
                bus.inbox.pop_front();
            }
        }
        // Remove disconnected clients before making a copy for admission.
        std::vector<Id> finished;
        for (auto& [id,state] : requests) {
            if (state.job->cancelled) {
                finished.push_back(id);
                ++bus.cancelled;
            } else if (state.slot >= 0 && config.policy == Policy::guarded) {
                auto estimate = predictor.predict(state.input.size(),state.job->limit,state.pos,
                                                  state.produced,scheduler.active().size());
                scheduler.update(id,estimate.early);
            }
        }
        for (auto id : finished) retire(id);
        finished.clear();
        // No decode takes place between arrivals in this group.
        std::optional<std::map<Id,double>> residuals;
        for (auto& job : arrivals) {
            if (job->cancelled) {
                ++bus.cancelled;
                --bus.outstanding;
                continue;
            }
            auto input = encode(model,job->turns);
            int length = input.size();
            if (length + job->limit > std::min(4096,config.capacity)) {
                job->send(413,R"({"error":"prompt + max_tokens exceeds sequence or KV budget"})",true);
                ++bus.rejected;
                --bus.outstanding;
                continue;
            }
            int width = std::min(4,1+int(scheduler.active().size()));
            auto estimate = predictor.predict(length,job->limit,0,0,width);
            if (estimate.late) ++bus.calibrated;
            State state{job,std::move(input)};
            state.length = lengths.predict(length,job->limit);
            state.median_ms = estimate.typical;
            state.mean_ms = predictor.cost(length,0,state.length.steps,width);
            state.cap_ms = predictor.cost(length,0,job->limit,width);
            // Compare all candidates at the same batch width; forecasts for
            // evaluation above retain the actual width estimate at arrival.
            double cost = estimate.typical;
            if (config.policy == Policy::adaptive) {
                double steps = config.use_length_history ? state.length.steps : job->limit;
                cost = predictor.cost(length,0,steps,config.slots);
            }
            Request candidate{job->id,length,job->limit,job->arrival,cost,estimate.early,estimate.late};
            if (gate.estimates()) {
                const auto now = now_ms();
                if (!gate.expired(job->arrival,now)) {
                    if (!residuals) residuals = remaining();
                    state.projected_wait = gate.projected_wait(scheduler,candidate,now,*residuals);
                    if (trace) {
                        trace->arrival(scheduler,candidate,now,*state.projected_wait,predictor,
                                       config.slots,requests,*residuals);
                        state.traced = true;
                    }
                    // Measure all jobs in risk-shadow. Consensus can short-circuit
                    // when the point estimate already says to let this job wait.
                    if (gate.mode == Gate::risk_shadow || (gate.mode == Gate::consensus &&
                            *state.projected_wait >= gate.limit_ms)) {
                        const double start = now_ms();
                        std::map<Id,Progress> progress;
                        for (const auto& active : scheduler.active()) {
                            const auto& s = requests.at(active.id);
                            progress.emplace(active.id,Progress{s.pos,s.produced,s.job->cancelled.load()});
                        }
                        state.expired_draws = forecast_expirations(gate,scheduler,candidate,now,
                            config.slots,lengths,predictor,progress);
                        state.scenario_us = (now_ms()-start)*1000;
                    }
                }
                if (!state.projected_wait || gate.deny_forecast(*state.projected_wait,state.expired_draws.value_or(0))) {
                    reject(state,now_ms(),state.projected_wait.has_value());
                    --bus.outstanding;
                    continue;
                }
            }
            scheduler.submit(candidate);
            requests.emplace(job->id,std::move(state));
            // Once an SSE header is sent HTTP 429 is no longer possible.
            if (gate.mode == Gate::off) job->send(200,": accepted\n\n",false);
        }
        if (gate.mode == Gate::shadow) {
            // The second forecast observes only the current queue. It never
            // rejects a request or affects scheduler priority.
            const double checkpoint = now_ms();
            for (const auto& req : scheduler.waiting()) {
                auto& state = requests.at(req.id);
                const double age = checkpoint-req.arrival;
                if (state.reviewed_wait || age < gate.limit_ms*0.5 ||
                    age >= gate.limit_ms || state.job->cancelled) continue;
                if (!residuals) residuals = remaining();
                state.review_at = age;
                state.reviewed_wait = gate.review_wait(scheduler,req.id,checkpoint,*residuals);
            }
        }
        const double decision_ms = now_ms();
        for (auto& [id,state] : requests) {
            if (state.job->cancelled) {
                finished.push_back(id);
                ++bus.cancelled;
            } else if (state.slot < 0 && gate.expired(state.job->arrival,decision_ms)) {
                reject(state,decision_ms,false);
                finished.push_back(id);
            } else if (decision_ms-state.job->arrival>120000) {
                state.job->send(200,"data: {\"error\":\"timeout\"}\n\ndata: [DONE]\n\n",true);
                finished.push_back(id);
                ++bus.cancelled;
            }
        }
        for (auto id : finished) retire(id);
        finished.clear();
        scheduler.step(decision_ms);
        if (trace) trace->step(decision_ms,scheduler);
        auto& active = scheduler.active();
        int width = active.size();
        publish();
        bus.bypasses = scheduler.metrics().bypasses;
        bus.reorders = scheduler.metrics().reorders;
        bus.opportunities = scheduler.metrics().opportunities;
        bus.blocked = scheduler.metrics().blocked_rounds;
        bus.margin = scheduler.metrics().margin;
        if (!width) continue;
        llama_batch_ext_clear(batch.get());
        bool prefill = false;
        for (auto& req : active) {
            auto& state = requests.at(req.id);
            if (state.slot < 0) {
                state.admitted = decision_ms;
                if (gate.mode != Gate::off) state.job->send(200,": accepted\n\n",false);
                state.slot = std::find(taken.begin(),taken.end(),false)-taken.begin();
                taken.at(state.slot) = true;
            }
            state.row = -1;
            int left = req.prompt - state.pos;
            prefill |= left > 0;
            int count = left>0 ? std::min(64,left) : 1;
            for (int index=0; index<count; ++index) {
                auto token = left>0 ? state.input[state.pos] : state.next;
                int row = llama_batch_ext_add_token(batch.get(),state.slot,token);
                if (row<0 || !llama_batch_ext_set_pos(batch.get(),row,&state.pos))
                    throw std::runtime_error("batch rejected");
                if (++state.pos>=req.prompt) {
                    if (!llama_batch_ext_set_output_logits(batch.get(),row,true))
                        throw std::runtime_error("output rejected");
                    state.row = row;
                }
            }
        }
        double started = now_ms();
        int status = llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get());
        if (status) throw std::runtime_error("process error "+std::to_string(status));
        llama_synchronize(ctx);
        predictor.observe(width,prefill,now_ms()-started);
        publish();
        ++bus.steps;
        for (auto& req : active) {
            auto& state = requests.at(req.id);
            if (state.row<0 || state.job->cancelled) continue;
            state.next = llama_sampler_sample(greedy.get(),ctx,state.row);
            ++state.produced;
            bool eos = llama_vocab_is_eog(vocab,state.next);
            if (!eos) {
                state.last = now_ms();
                if (++state.visible == 1) state.first = state.last;
                char bytes[4096];
                int count = llama_token_to_piece(vocab,state.next,bytes,sizeof bytes,0,false);
                if (count<0) throw std::runtime_error("token too large");
                state.pending.append(bytes,count);
                ++bus.tokens;
            }
            bool last = eos || state.produced == req.limit;
            if (!last && state.produced == 32) {
                state.remaining32 = lengths.predict(req.prompt,req.limit,32).steps;
            }
            auto text = complete_bytes(state.pending,last);
            if (!text.empty()) state.job->send(200,frame(req.id,text),false);
            if (last) {
                predictor.finish(req.prompt,req.limit,state.produced);
                lengths.add(req.prompt,state.produced,eos);
                const double completed = now_ms();
                if (trace) trace->finish(req.id,completed,state.produced);
                Telemetry::Completion sample{state.admitted-req.arrival,completed-state.admitted,
                                             {},{},req.skips};
                if (state.visible) sample.first_token_ms = state.first-req.arrival;
                if (state.visible>1) sample.tpot_ms = (state.last-state.first)/(state.visible-1);
                bus.telemetry.finish(sample);
                json::object stats{{"prompt",req.prompt},{"tokens",state.visible},
                    {"wait_ms",sample.wait_ms},{"service_ms",sample.service_ms},
                    {"estimate_ms",req.estimate},{"upper_ms",req.late},{"skips",req.skips}};
                stats["cap_ms"] = state.cap_ms;
                stats["median_ms"] = state.median_ms;
                stats["mean_ms"] = state.mean_ms;
                stats["predicted_steps"] = state.length.steps;
                stats["support"] = state.length.at_risk;
                state.queue_fields(stats);
                if (state.remaining32) stats["remaining32"] = state.remaining32;
                if (sample.tpot_ms) stats["tpot_ms"] = *sample.tpot_ms;
                auto tail = frame(req.id,"",eos ? "stop" : "length",std::move(stats));
                if (state.job->include_usage) {
                    // A sampled end token counts towards usage, but isn't visible text.
                    json::object usage{{"prompt_tokens",req.prompt},{"completion_tokens",state.produced},
                                       {"total_tokens",req.prompt + state.produced}};
                    json::object event{{"id","tf-"+std::to_string(req.id)},{"object","chat.completion.chunk"},
                                       {"choices",json::array{}},{"usage",std::move(usage)}};
                    tail += "data: " + json::serialize(event) + "\n\n";
                }
                state.job->send(200,tail+"data: [DONE]\n\n",true);
                ++bus.completed;
                finished.push_back(req.id);
            }
        }
        for (auto id : finished) retire(id);
    }
    if (trace) std::cout << "Z " << bus.completed.load() << ' ' << bus.queue_expired.load()
                         << ' ' << bus.cancelled.load() << std::endl;
}

int main(int argc,char** argv) try {
    if (argc<5 || argc>8) throw std::runtime_error(
        "usage: tokenflow model backend port policy [kv_budget [max_queue_ms [off|expire|predict|shadow|risk-shadow|consensus]]]");
    auto admission = Admission::parse(argc>=7 ? argv[6] : "0", argc==8 ? argv[7] : "");
    if (admission.scenarios() && std::string_view(argv[4])!="adaptive")
        throw std::invalid_argument("risk-shadow and consensus require adaptive");
    std::string budget = argc>=6 ? argv[5] : "8192";
    if (budget.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("invalid KV budget");
    int capacity = std::stoi(budget);
    if (capacity < 2 || capacity > 8192) throw std::invalid_argument("KV budget outside [2,8192]");
    const std::map<std::string,Policy> policies{{"fcfs",Policy::fcfs},{"fit",Policy::fit},
        {"sjf",Policy::sjf},{"hrrn",Policy::hrrn},{"guarded",Policy::guarded},{"fixed",Policy::guarded},
        {"cooldown",Policy::guarded},{"bounded",Policy::bounded},
        {"adaptive",Policy::adaptive},{"adaptive-cap",Policy::adaptive},
        {"adaptive-one",Policy::adaptive},{"adaptive-turn",Policy::adaptive}};
    auto policy = policies.at(argv[4]);
    int port = std::stoi(argv[3]);
    if (port<1 || port>65535) throw std::invalid_argument("port");
    ggml_backend_load_all_from_path(argv[2]);
    llama_backend_init();
    if (!llama_supports_gpu_offload()) throw std::runtime_error("GPU backend missing");
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    auto model = own<llama_model_free>(llama_model_load_from_file(argv[1], params));
    auto options = llama_context_default_params();
    options.n_ctx = 8192;
    options.n_seq_max = 4;
    options.kv_unified = true;
    options.n_batch = 256;
    options.n_ubatch = 256;
    auto context = own<llama_free>(llama_init_from_model(model.get(), options));
    auto ctx = context.get();


    if (llama_n_ctx_seq(ctx)<4096 || llama_n_ctx(ctx)<8192 || llama_n_batch(ctx)<256 ||
        llama_n_seq_max(ctx)<4) throw std::runtime_error("unexpected context limits");
    Channel bus;
    std::string name = argv[4];
    bus.budget = capacity;
    bus.policy = name;
    bus.admission = admission;
    Config config{capacity,4,policy,4,2000,name!="fixed",name=="cooldown"};
    config.use_length_history = name != "adaptive-cap";
    config.protect_ready = name=="adaptive-turn";
    if (name=="adaptive-one") config.skip_limit = 1;
    serve(bus,port,[&]{infer(bus,ctx,model.get(),config);});
    context.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
