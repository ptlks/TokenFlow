#include "service.hpp"
#include "llama_utils.hpp"
#include "online.hpp"
#include <boost/json.hpp>
#include <array>
#include <map>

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
    auto vocab = llama_model_get_vocab(model);
    auto batch = own<llama_batch_ext_free>(llama_batch_ext_init(ctx));
    auto greedy = own<llama_sampler_free>(llama_sampler_init_greedy());
    std::array<bool,4> taken{};
    std::map<Id,State> requests;
    auto retire = [&](Id id) {
        auto& state = requests.at(id);
        if (state.slot >= 0) {
            release(ctx,state.slot);
            taken[state.slot] = false;
        }
        scheduler.remove(id);
        requests.erase(id);
        --bus.outstanding;
        bus.active = scheduler.active().size();
        bus.reserved = scheduler.used();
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
        for (auto& job : arrivals) {
            if (job->cancelled) {
                ++bus.cancelled;
                --bus.outstanding;
                continue;
            }
            auto input = encode(model,job->prompt.c_str());
            int length = input.size();
            if (length + job->limit > 4096) {
                job->send(413,R"({"error":"prompt + max_tokens exceeds 4096"})",true);
                ++bus.rejected;
                --bus.outstanding;
                continue;
            }
            int width = std::min(4,1+int(scheduler.active().size()));
            auto estimate = predictor.predict(length,job->limit,0,0,width);
            if (estimate.late) ++bus.calibrated;
            scheduler.submit({job->id,length,job->limit,job->arrival,
                              estimate.typical,estimate.early,estimate.late});
            requests.emplace(job->id,State{job,std::move(input)});
            job->send(200,": accepted\n\n",false);
        }
        std::vector<Id> finished;
        for (auto& [id,state] : requests) {
            if (state.job->cancelled || now_ms()-state.job->arrival>120000) {
                if (!state.job->cancelled) state.job->send(200,"data: {\"error\":\"timeout\"}\n\ndata: [DONE]\n\n",true);
                finished.push_back(id);
                ++bus.cancelled;
            } else if (state.slot >= 0) {
                auto estimate = predictor.predict(state.input.size(),state.job->limit,state.pos,
                                                  state.produced,scheduler.active().size());
                scheduler.update(id,estimate.early);
            }
        }
        for (auto id : finished) retire(id);
        finished.clear();
        scheduler.step(now_ms());
        auto& active = scheduler.active();
        int width = active.size();
        bus.active = width;
        bus.peak = std::max(bus.peak.load(),width);
        bus.reserved = scheduler.used();
        bus.bypasses = scheduler.metrics().bypasses;
        bus.opportunities = scheduler.metrics().opportunities;
        bus.blocked = scheduler.metrics().blocked_rounds;
        bus.margin = scheduler.metrics().margin;
        if (!width) continue;
        llama_batch_ext_clear(batch.get());
        bool prefill = false;
        for (auto& req : active) {
            auto& state = requests.at(req.id);
            if (state.slot < 0) {
                state.admitted = now_ms();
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
            auto text = complete_bytes(state.pending,last);
            if (!text.empty()) state.job->send(200,frame(req.id,text),false);
            if (last) {
                predictor.finish(req.prompt,req.limit,state.produced);
                json::object stats{{"prompt",req.prompt},{"tokens",state.visible},
                    {"wait_ms",state.admitted-req.arrival},{"service_ms",now_ms()-state.admitted},
                    {"estimate_ms",req.estimate},{"upper_ms",req.late},{"skips",req.skips}};
                if (state.visible>1) stats["tpot_ms"] = (state.last-state.first)/(state.visible-1);
                state.job->send(200,frame(req.id,"",eos ? "stop" : "length",std::move(stats))+"data: [DONE]\n\n",true);
                ++bus.completed;
                finished.push_back(req.id);
            }
        }
        for (auto id : finished) retire(id);
    }
}

int main(int argc,char** argv) try {
    if (argc!=5) throw std::runtime_error("usage: tokenflow model backend port policy");
    const std::map<std::string,Policy> policies{{"fcfs",Policy::fcfs},{"fit",Policy::fit},
        {"sjf",Policy::sjf},{"hrrn",Policy::hrrn},{"guarded",Policy::guarded},{"fixed",Policy::guarded},
        {"cooldown",Policy::guarded}};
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
    Config config{8192,4,policy,4,2000,name!="fixed",name=="cooldown"};
    serve(bus,port,[&]{infer(bus,ctx,model.get(),config);});
    context.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
