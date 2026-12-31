#include "service.hpp"
#include "llama_utils.hpp"
#include "online.hpp"
#include "length.hpp"
#include "scenarios.hpp"
#include "dispatch_trace.hpp"
#include "kv_peak.hpp"
#include "step_profile.hpp"
#include "token_plan.hpp"
#include "prefix_pool.hpp"
#include "prefix_defer.hpp"
#include "request_timing.hpp"
#include <boost/json.hpp>
#include <array>
#include <map>
#include <optional>

namespace json = boost::json;
using namespace flow;

struct State {
    std::shared_ptr<Job> job;
    Tokens input;
    Tokens committed_answer{};
    int slot = -1, pos = 0, produced = 0, row = -1;
    llama_token next{};
    std::string pending{};
    double admitted{}, first{}, last{};
    int visible{};
    int reused{};
    bool keep_prefix{};
    PrefixWait prefix_wait{};
    PrefixAccounting prefix_accounting{};
    RequestTiming timing{};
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
    Online predictor(bus.step_tokens,bus.chunk_tokens);
    LengthHistory lengths;
    auto vocab = llama_model_get_vocab(model);
    auto batch = own<llama_batch_ext_free>(llama_batch_ext_init(ctx));
    auto greedy = own<llama_sampler_free>(llama_sampler_init_greedy());
    PrefixPool prefixes(bus.prefix_slots,bus.prefix_limit,bus.prefix_alignment,bus.prefix_evict);
    auto trim = [&](int slot,int keep) {
        if (keep>0) {
            auto mem=llama_get_memory(ctx);
            if (llama_memory_seq_rm(mem,slot,keep,-1) &&
                llama_memory_seq_pos_min(mem,slot)==0 &&
                llama_memory_seq_pos_max(mem,slot)==keep-1) return true;
        }
        release(ctx,slot);
        return !keep;
    };
    std::map<Id,State> requests;
    std::deque<std::shared_ptr<Job>> arrivals;
    auto account = [&](State& state) {
        state.prefix_accounting.observe(bus,state.prefix_wait);
    };
    auto publish = [&] {
        int positions = 0;
        for (const auto& req : scheduler.active()) positions += requests.at(req.id).pos;
        // Readers must not combine a new reservation with an old idle balance.
        bus.telemetry.update(int(scheduler.active().size()),scheduler.used(),positions,prefixes.metrics());
    };
    enum class Outcome { cancelled, completed, expired };
    struct Finished { Id id; Outcome outcome = Outcome::cancelled; };
    auto retire = [&](Finished item, double decision=0) {
        const auto id = item.id;
        auto& state = requests.at(id);
        scheduler.remove(id);
        if (state.slot >= 0) {
            // Sending the final frame can still cancel a slow or disconnected client.
            if (item.outcome!=Outcome::completed || state.job->cancelled) state.keep_prefix=false;
            Tokens completed_tokens;
            PrefixPool::Input cached{};
            if (state.keep_prefix && bus.prefix_generated) {
                completed_tokens=committed_prefix_tokens(state.input,state.committed_answer,state.pos,true);
                cached={state.job->cache_key,completed_tokens,id};
            } else if (state.keep_prefix) {
                cached={state.job->cache_key,state.input,id};
            }
            prefixes.retire(state.slot,cached,config.capacity-scheduler.used(),trim);
        }
        if (bus.prefix_defer_ms) {
            const double now=decision ? decision : now_ms();
            if (state.prefix_wait.active()) {
                auto& wait=state.prefix_wait;
                release_prefix_wait(wait,defer_cancel_reason(wait,now),now);
                account(state);
            }
            if (state.slot>=0) for (const auto& req : scheduler.waiting()) {
                auto& child=requests.at(req.id);
                auto& wait=child.prefix_wait;
                if (!wait.active() || wait.parent!=id) continue;
                const auto reason=state.keep_prefix && !child.job->cancelled
                    ? DeferReason::completed : defer_cancel_reason(wait,now);
                release_prefix_wait(wait,reason,now);
                account(child);
            }
        }
        publish();
        // Commit terminal counters only once retirement has succeeded.
        if (item.outcome==Outcome::completed) ++bus.completed;
        else if (item.outcome==Outcome::expired) {
            ++bus.queue_expired;
            ++bus.rejected;
        } else ++bus.cancelled;
        requests.erase(id);
        --bus.outstanding;
    };
    const auto gate = bus.admission;
    constexpr double request_timeout_ms=120000;
    auto send_timeout = [](Job& job) {
        job.send(200,"data: {\"error\":\"timeout\"}\n\ndata: [DONE]\n\n",true);
    };
    std::optional<DispatchTrace> trace;
    std::optional<StepProfile> profile;
    if (bus.profile) profile.emplace(bus);
    const bool whole_prompt = bus.prefill_test=="whole";
    if (DispatchTrace::enabled()) trace.emplace(bus.started,config,gate);
    auto reject = [&](const State& state, double now, bool early) {
        json::object error{{"error","queue wait limit"}, {"max_queue_ms",gate.limit_ms},
            {"reason",early ? "queue_predicted" : "queue_expired"},
            {"wait_ms",now-state.job->arrival}};
        state.queue_fields(error);
        state.job->send(429,json::serialize(error),true);
    };
    auto snapshot = [&] {
        return AdmissionSnapshot(scheduler,[&](Id id) {
            const auto& state = requests.at(id);
            return Progress{state.pos,state.produced,state.job->cancelled.load()};
        },[&](const Request& req,Progress p) {
            if (config.policy == Policy::adaptive) {
                const double steps = config.use_length_history
                    ? lengths.predict(req.prompt,req.limit,p.generated).steps
                    : req.limit - p.generated;
                return predictor.cost(req.prompt,p.position,steps,config.slots);
            }
            return predictor.predict(req.prompt,req.limit,p.position,p.generated,config.slots).typical;
        });
    };
    auto run_batch = [&] {
        {
            std::unique_lock lock(bus.mutex);
            if (requests.empty()) bus.ready.wait(lock,[&]{return bus.stop || !bus.inbox.empty();});
            if (bus.stop) return;
            for (int count=0; count<4 && !bus.inbox.empty(); ++count) {
                arrivals.push_back(bus.inbox.front());
                bus.inbox.pop_front();
            }
        }
        StepProfile::Frame times;
        if (profile) profile->start(times);
        // Remove disconnected clients before making a copy for admission.
        std::vector<Finished> finished;
        for (auto& [id,state] : requests) {
            if (state.job->cancelled) {
                finished.push_back({id});
            } else if (state.slot >= 0 && config.policy == Policy::guarded) {
                auto estimate = predictor.predict(state.input.size(),state.job->limit,state.pos,
                                                  state.produced,scheduler.active().size());
                scheduler.update(id,estimate.early);
            }
        }
        for (auto item : finished) retire(item);
        finished.clear();
        // Keep each pulled job here until it is settled or owned by requests,
        // including when encoding, forecasting or sending a response throws.
        while (!arrivals.empty()) {
            auto job = arrivals.front();
            if (job->cancelled) {
                bus.cancel_unfinished(*job);
                arrivals.pop_front();
                continue;
            }
            const double pulled=bus.request_timing ? now_ms() : 0;
            auto input = encode(model,job->turns);
            const double encoded=bus.request_timing ? now_ms() : 0;
            int length = input.size();
            if (length + job->limit > std::min(4096,config.capacity)) {
                job->send(413,R"({"error":"prompt + max_tokens exceeds sequence or KV budget"})",true);
                ++bus.rejected;
                --bus.outstanding;
                arrivals.pop_front();
                continue;
            }
            int width = std::min(config.slots,1+int(scheduler.active().size()));
            auto estimate = predictor.predict(length,job->limit,0,0,width);
            if (estimate.late) ++bus.calibrated;
            State state{job,std::move(input)};
            if (bus.request_timing) state.timing.begin(job->arrival,pulled,encoded);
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
                    const auto view = snapshot();
                    state.projected_wait = gate.projected_wait(view.queue,candidate,now,view.remaining);
                    if (trace) {
                        trace->arrival(view.queue,candidate,now,*state.projected_wait,predictor,
                                       config.slots,requests,view.remaining);
                        state.traced = true;
                    }
                    // Measure all jobs in risk-shadow. Consensus can short-circuit
                    // when the point estimate already says to let this job wait.
                    if (gate.mode == Gate::risk_shadow || (gate.mode == Gate::consensus &&
                            *state.projected_wait >= gate.limit_ms)) {
                        const double start = now_ms();
                        state.expired_draws = forecast_expirations(gate,view.queue,candidate,now,
                            config.slots,lengths,predictor,view.progress);
                        state.scenario_us = (now_ms()-start)*1000;
                    }
                }
                if (!state.projected_wait || gate.deny_forecast(*state.projected_wait,state.expired_draws.value_or(0))) {
                    reject(state,now_ms(),state.projected_wait.has_value());
                    if (state.projected_wait) ++bus.queue_predicted;
                    else ++bus.queue_expired;
                    ++bus.rejected;
                    --bus.outstanding;
                    arrivals.pop_front();
                    continue;
                }
            }
            requests.emplace(job->id,std::move(state));
            arrivals.pop_front();
            scheduler.submit(candidate);
            // Once an SSE header is sent HTTP 429 is no longer possible.
            if (gate.mode == Gate::off) job->send(200,": accepted\n\n",false);
        }
        if (gate.mode == Gate::shadow && !scheduler.waiting().empty()) {
            // The second forecast observes only the current queue. It never
            // rejects a request or affects scheduler priority.
            const double checkpoint = now_ms();
            auto due = [&](const Request& req) {
                const double age = checkpoint-req.arrival;
                return age >= gate.limit_ms*0.5 && age < gate.limit_ms && !requests.at(req.id).reviewed_wait;
            };
            if (std::ranges::any_of(scheduler.waiting(),due)) {
                const auto view = snapshot();
                for (const auto& req : view.queue.waiting()) {
                    if (!due(req)) continue;
                    auto& state = requests.at(req.id);
                    state.review_at = checkpoint-req.arrival;
                    state.reviewed_wait = gate.review_wait(view.queue,req.id,checkpoint,view.remaining);
                }
            }
        }
        const double decision_ms = now_ms();
        for (auto& [id,state] : requests) {
            if (state.job->cancelled) {
                finished.push_back({id});
            } else if (state.slot < 0 && gate.expired(state.job->arrival,decision_ms)) {
                reject(state,decision_ms,false);
                finished.push_back({id,Outcome::expired});
            } else if (decision_ms-state.job->arrival>request_timeout_ms) {
                send_timeout(*state.job);
                finished.push_back({id});
            }
        }
        for (auto item : finished) retire(item,decision_ms);
        finished.clear();
        if (profile) times.decision = now_ms();
        const auto turn=static_cast<std::uint64_t>(bus.steps.load());
        if (bus.prefix_defer_ms) {
            std::vector<PrefixJob> running;
            std::vector<PrefixCandidate> waiting;
            auto view = [&](const Request& req) {
                const auto& s=requests.at(req.id);
                return PrefixJob{req.id,req.arrival,{s.job->cache_key,s.input},
                                 req.limit,s.pos,s.produced,s.job->cancelled.load(),req.reserve()};
            };
            for (const auto& req : scheduler.active()) running.push_back(view(req));
            for (const auto& req : scheduler.waiting())
                waiting.push_back({view(req),requests.at(req.id).prefix_wait});
            const int width=std::clamp(int(running.size()),1,config.slots);
            const PrefixDeferPolicy policy{config.slots,bus.prefix_defer_v2,
                                           config.capacity-scheduler.used(),bus.step_tokens,turn};
            auto deferred=prefix_holds(prefixes,predictor,width,running,waiting,
                                       decision_ms,bus.prefix_defer_ms,gate.limit_ms,policy);
            for (const auto& req : scheduler.waiting()) account(requests.at(req.id));
            scheduler.step(decision_ms,deferred);
        } else scheduler.step(decision_ms);
        if (profile) times.chosen = now_ms();
        if (trace) trace->step(decision_ms,scheduler);
        auto& active = scheduler.active();
        int width = active.size();
        // The scheduler reserves full prompts. Assign idle sequences first,
        // then divide this step's budget using only the remaining suffixes.
        std::array<PrefixPool::Input,8> needs{};
        std::array<State*,8> fresh{};
        int n=0;
        for (const auto& req:active) {
            auto& state=requests.at(req.id);
            if (state.slot>=0) continue;
            needs[n]={state.job->cache_key,state.input};
            fresh[n++]=&state;
        }
        if (n) {
            auto grants=prefixes.acquire(std::span(needs).first(n),config.capacity-scheduler.used(),trim);
            // Record all owners before timing or sending can throw mid-batch.
            for (int i=0;i<n;++i) fresh[i]->slot=grants[i].slot;
            for (int i=0;i<n;++i) {
                auto& state=*fresh[i];
                state.admitted=decision_ms;
                if (bus.request_timing) state.timing.admit(decision_ms);
                state.pos=state.reused=grants[i].reused;
                auto& wait=state.prefix_wait;
                if (wait.reason==DeferReason::completed && grants[i].reused>0 &&
                    grants[i].source==wait.parent) {
                    wait.parent_hit=true;
                    ++bus.prefix_defer_hits;
                }
                if (gate.mode!=Gate::off) state.job->send(200,": accepted\n\n",false);
            }
        }
        publish();
        bus.bypasses = scheduler.metrics().bypasses;
        bus.reorders = scheduler.metrics().reorders;
        bus.opportunities = scheduler.metrics().opportunities;
        bus.blocked = scheduler.metrics().blocked_rounds;
        bus.margin = scheduler.metrics().margin;
        if (!width) return;
        llama_batch_ext_clear(batch.get());
        bool prefill = false;
        std::array<int,8> fed_input{};
        std::array<int,8> planned{};
        if (bus.step_tokens) {
            std::array<int,8> left{};
            for (int i=0; i<width; ++i)
                left[i]=std::max(0,active[i].prompt-requests.at(active[i].id).pos);
            planned=plan_tokens(std::span(left).first(width),bus.step_tokens,turn);
        }
        int seq=0;
        for (auto& req : active) {
            auto& state = requests.at(req.id);
            state.row = -1;
            int left = req.prompt - state.pos;
            prefill |= left > 0;
            int count = bus.step_tokens ? planned[seq] :
                (left>0 ? (whole_prompt ? left : std::min(bus.chunk_tokens,left)) : 1);
            fed_input[seq]=left>0 ? count : 0;
            if (left>0) times.prefill+=count;
            else ++times.decode;
            if (profile) {
                times.ids[seq]=req.id;
                times.grants[seq]=left>0 ? count : -1;
                times.low = times.low ? std::min(times.low,req.id) : req.id;
                times.high = std::max(times.high,req.id);
                times.positions += state.pos+count;
            }
            ++seq;
            // The peak bound relies on exactly one chunk or decode token
            // per active sequence. Fail before feeding a mismatched batch.
            if (config.peak_reservation &&
                (state.pos != kv_positions(req,req.progress) ||
                 state.pos+count != kv_positions(req,req.progress+1)))
                throw std::logic_error("unexpected sequence progress");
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
        if (profile) { times.width=width; times.reserved=scheduler.used(); }
        double started = now_ms();
        int status = llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get());
        if (status) throw std::runtime_error("process error "+std::to_string(status));
        llama_synchronize(ctx);
        const double synced = now_ms();
        if (profile) { times.process=started; times.synchronized=synced; }
        predictor.observe(width,prefill,synced-started);
        bus.prefill_tokens+=times.prefill;
        bus.decode_tokens+=times.decode;
        const int step=times.prefill+times.decode;
        if (step>bus.peak_step_tokens) bus.peak_step_tokens=step;
        publish();
        ++bus.steps;
        seq=0;
        for (auto& req : active) {
            auto& state = requests.at(req.id);
            const int input=fed_input[seq];
            if (bus.request_timing) {
                state.timing.observe(input,input==0,synced-started);
            }
            // The decode batch just committed the previous sample to KV.
            if (bus.prefix_generated && !state.job->cache_key.empty() && input==0)
                state.committed_answer.push_back(state.next);
            ++seq;
            // Retire all terminal sequences before advancing peak reservations,
            // including cancellations during a prefill chunk with no logits.
            if (state.job->cancelled) {
                finished.push_back({req.id});
                continue;
            }
            if (synced-state.job->arrival>request_timeout_ms) {
                send_timeout(*state.job);
                finished.push_back({req.id});
                continue;
            }
            if (state.row<0) continue;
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
            if (!text.empty()) {
                if (bus.request_timing) state.timing.first_text(now_ms());
                state.job->send(200,frame(req.id,text),false);
            }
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
                if (profile) stats["profile_id"] = req.id;
                if (bus.request_timing) {
                    const auto& t=state.timing;
                    json::object detail{{"inbox_ms",t.inbox_ms()},{"tokenize_ms",t.tokenize_ms()},
                        {"queue_ms",t.queue_ms()},{"model_batch_ms",t.model_ms},
                        {"prefill_tokens",t.prefill_tokens},{"decode_tokens",t.decode_tokens},
                        {"prefill_rounds",t.prefill_rounds},{"decode_rounds",t.decode_rounds}};
                    if (t.text) {
                        detail["first_text_server_ms"]=t.first_text_server_ms();
                        detail["first_text_service_ms"]=t.first_text_service_ms();
                        detail["first_text_model_batch_ms"]=t.model_before_text_ms;
                        detail["first_text_rounds"]=t.rounds_before_text;
                    }
                    stats["timing_v1"]=std::move(detail);
                }
                if (bus.prefix_limit) {
                    stats["reused_prompt_tokens"]=state.reused;
                    if (bus.prefix_generated)
                        stats["committed_answer_tokens"]=int(state.committed_answer.size());
                    state.keep_prefix=!state.job->cache_key.empty() && !state.job->cancelled;
                }
                if (bus.prefix_defer_ms>0 && !state.job->cache_key.empty()) {
                    const auto& wait=state.prefix_wait;
                    json::object detail{{"reason",defer_reason_name(wait.reason)},{"defer_ms",wait.defer_ms},
                                        {"overrun_ms",wait.overrun_ms},{"parent_hit",wait.parent_hit}};
                    if (bus.prefix_defer_v2) detail["congestion_entered"]=wait.congestion_entered;
                    if (wait.estimate) {
                        detail["remaining_ms"]=wait.estimate->remaining_ms;
                        detail["saving_ms"]=wait.estimate->saving_ms;
                        if (bus.prefix_defer_v2) {
                            const auto& e=*wait.estimate;
                            detail["decision_width"]=e.decision_width;
                            detail["decision_waiting"]=e.decision_waiting;
                            detail["decode_jobs"]=e.decode_jobs;
                            detail["parent_produced"]=e.parent_produced;
                            detail["parent_prefill_left"]=e.parent_prefill_left;
                            detail["effective_saving_ms"]=e.effective_saving_ms;
                            detail["budget_ms"]=e.budget_ms;
                        }
                    }
                    stats["prefix_defer_v1"]=std::move(detail);
                }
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
                finished.push_back({req.id,Outcome::completed});
            }
        }
        for (auto item : finished) retire(item);
        scheduler.advance_round();
        if (profile) profile->emit(times);
    };
    std::exception_ptr failure;
    try {
        while (!bus.stop) run_batch();
    } catch (...) {
        failure = std::current_exception();
    }
    bus.request_stop();
    cancel_requests(bus,scheduler,requests,[&](int slot){ release(ctx,slot); },failure);
    for (auto& job : arrivals) bus.cancel_unfinished(*job);
    arrivals.clear();
    bus.cancel_inbox();
    publish();
    if (profile) std::cout << "Z " << bus.steps.load() << ' ' << bus.completed.load()
                           << ' ' << bus.cancelled.load() << std::endl;
    if (trace) std::cout << "Z " << bus.completed.load() << ' ' << bus.queue_expired.load()
                         << ' ' << bus.cancelled.load() << std::endl;
    if (failure) std::rethrow_exception(failure);
}

int env_int(const char* key,int fallback,int low,int high) {
    const auto raw=std::getenv(key);
    if (!raw) return fallback;
    std::string s=raw;
    if (s.empty() || s.size()>5 || s.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument(key);
    const int n=std::stoi(s);
    if (n<low || n>high) throw std::invalid_argument(key);
    return n;
}

int main(int argc,char** argv) try {
    if (argc<5 || argc>8) throw std::runtime_error(
        "usage: tokenflow model backend port policy [kv_budget [max_queue_ms [off|expire|predict|shadow|risk-shadow|consensus]]]");
    auto admission = Admission::parse(argc>=7 ? argv[6] : "0", argc==8 ? argv[7] : "");
    if (std::string_view(argv[4])=="adaptive-peak" && admission.estimates())
        throw std::invalid_argument("adaptive-peak requires off or expire admission");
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
        {"adaptive-one",Policy::adaptive},{"adaptive-turn",Policy::adaptive},
        {"adaptive-peak",Policy::adaptive}};
    auto policy = policies.at(argv[4]);
    Channel bus;
    bus.slots=env_int("TOKENFLOW_SLOTS",4,1,8);
    bus.engine_slots=env_int("TOKENFLOW_ENGINE_SLOTS",std::max(4,bus.slots),bus.slots,8);
    bus.batch_size=std::max(256,bus.engine_slots*prompt_chunk);
    bus.profile=env_int("TOKENFLOW_PROFILE",0,0,1);
    bus.request_timing=env_int("TOKENFLOW_TIMING",0,0,1);
    bus.chunk_tokens=env_int("TOKENFLOW_CHUNK_TOKENS",prompt_chunk,1,prompt_chunk);
    bus.prefix_limit=env_int("TOKENFLOW_PREFIX_TOKENS",0,0,capacity);
    if (const auto mode=std::getenv("TOKENFLOW_PREFIX_EVICT"); mode && *mode)
        bus.prefix_evict=parse_evict_policy(mode);
    if (bus.prefix_evict!=EvictPolicy::lru && !bus.prefix_limit)
        throw std::invalid_argument("TOKENFLOW_PREFIX_EVICT requires TOKENFLOW_PREFIX_TOKENS");
    bus.prefix_generated=env_int("TOKENFLOW_PREFIX_GENERATED",0,0,1);
    if (bus.prefix_generated && !bus.prefix_limit)
        throw std::invalid_argument("TOKENFLOW_PREFIX_GENERATED requires TOKENFLOW_PREFIX_TOKENS");
    if (bus.prefix_limit && env_int("TOKENFLOW_PREFIX_ALIGN",1,0,1))
        bus.prefix_alignment=bus.chunk_tokens;
    const int effective_min=((PrefixPool::minimum+bus.prefix_alignment-1)/bus.prefix_alignment)
                            *bus.prefix_alignment;
    if (bus.prefix_limit && bus.prefix_limit<effective_min)
        throw std::invalid_argument("TOKENFLOW_PREFIX_TOKENS must be 0 or at least "+
                                    std::to_string(effective_min)+" for this alignment");
    // Extra engine sequence IDs can retain idle KV. They never raise the
    // scheduler's active limit and cannot consume the next job's reservation.
    bus.prefix_slots=env_int("TOKENFLOW_PREFIX_SLOTS",bus.slots,bus.slots,
                             bus.prefix_limit ? bus.engine_slots : bus.slots);
    if (bus.prefix_limit && (DispatchTrace::enabled() || bus.profile ||
            std::string_view(argv[4])=="adaptive-peak"))
        throw std::invalid_argument("prefix cache requires fixed KV reservation and tracing off");
    bus.step_tokens=env_int("TOKENFLOW_STEP_TOKENS",0,0,bus.batch_size);
    bus.prefix_defer_ms=env_int("TOKENFLOW_PREFIX_DEFER_MS",0,0,1000);
    bus.prefix_defer_v2=env_int("TOKENFLOW_PREFIX_DEFER_V2",0,0,1);
    if (bus.prefix_defer_ms) {
        if (bus.step_tokens && !bus.prefix_defer_v2)
            throw std::invalid_argument("prefix defer with TOKENFLOW_STEP_TOKENS requires TOKENFLOW_PREFIX_DEFER_V2=1");
        if (bus.prefix_limit<PrefixPool::minimum || policy!=Policy::fcfs ||
                (admission.mode!=Gate::off && admission.mode!=Gate::expire))
            throw std::invalid_argument("prefix defer requires prefix cache, FCFS and off or expire");
    }
    if (bus.chunk_tokens!=prompt_chunk && (bus.step_tokens || DispatchTrace::enabled() ||
            std::string_view(argv[4])=="adaptive-peak"))
        throw std::invalid_argument("custom chunk conflicts with shared budget, peak or dispatch replay");
    if (const auto mode=std::getenv("TOKENFLOW_PREFILL_TEST"); mode && *mode) {
        bus.prefill_test=mode;
        const bool original = (bus.prefill_test=="whole" || bus.prefill_test=="fixed" ||
                               bus.prefill_test=="shared") && bus.chunk_tokens==prompt_chunk &&
                               bus.step_tokens==(bus.prefill_test=="shared" ? 64 : 0);
        if (!bus.profile || policy!=Policy::fcfs || admission.mode!=Gate::off ||
            bus.slots!=4 || bus.engine_slots!=4 || capacity!=8192 ||
            (!original && bus.prefill_test!="allocation"))
            throw std::invalid_argument("invalid prefill comparison settings");
        // Identical allocation for all arms. With full reservation, even a
        // batch of entirely new prompts fits into the 8192-position pool.
        bus.batch_size=8192;
    }
    if (bus.step_tokens && bus.step_tokens<bus.slots)
        throw std::invalid_argument("at least one token per active slot required");
    if (bus.step_tokens && (DispatchTrace::enabled() || std::string_view(argv[4])=="adaptive-peak"))
        throw std::invalid_argument("peak reservations and dispatch replay require fixed prompt chunks");
    if (DispatchTrace::enabled() && (bus.profile || bus.slots>4))
        throw std::invalid_argument("dispatch tracing needs <=4 slots and profiling off");
    if (std::string_view(argv[4])=="adaptive-peak" && bus.slots>4)
        throw std::invalid_argument("adaptive-peak supports up to four slots");
    int port = std::stoi(argv[3]);
    if (port<1 || port>65535) throw std::invalid_argument("port");
    ggml_backend_load_all_from_path(argv[2]);
    llama_backend_init();
    struct BackendGuard {
        ~BackendGuard() { llama_backend_free(); }
    } backend;
    if (!llama_supports_gpu_offload()) throw std::runtime_error("GPU backend missing");
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    auto model = own<llama_model_free>(llama_model_load_from_file(argv[1], params));
    auto options = llama_context_default_params();
    options.n_ctx = 8192;
    options.n_seq_max = bus.engine_slots;
    options.kv_unified = true;
    options.n_batch = bus.batch_size;
    options.n_ubatch = bus.prefill_test.empty() ? bus.batch_size : 2048;
    auto context = own<llama_free>(llama_init_from_model(model.get(), options));
    auto ctx = context.get();


    if (llama_n_ctx_seq(ctx)<4096 || llama_n_ctx(ctx)<8192 || llama_n_batch(ctx)<unsigned(bus.batch_size) ||
        llama_n_ubatch(ctx)<options.n_ubatch || llama_n_seq_max(ctx)<unsigned(bus.engine_slots))
        throw std::runtime_error("unexpected context limits");
    bus.started = now_ms();
    std::string name = argv[4];
    bus.budget = capacity;
    bus.policy = name;
    bus.admission = admission;
    Config config{capacity,bus.slots,policy,4,2000,name!="fixed",name=="cooldown"};
    config.use_length_history = name != "adaptive-cap";
    config.peak_reservation = name=="adaptive-peak";
    config.protect_ready = name=="adaptive-turn" || config.peak_reservation;
    if (name=="adaptive-one") config.skip_limit = 1;
    serve(bus,port,[&]{infer(bus,ctx,model.get(),config);});
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
