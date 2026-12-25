#include "llama_utils.hpp"

struct Stream {
    int slot;
    Tokens prompt;
    int max_new;
    int pos = 0;
    int output = -1;
    Tokens generated{};
    double first_ms = 0;
    double end_ms = 0;
};


void run(llama_context* ctx, const llama_vocab* vocab, std::vector<Stream>& streams, bool cancel = false,
         flow::Policy policy = flow::Policy::fcfs) {
    flow::Scheduler scheduler({8192, 4, policy});
    for (const auto& stream : streams) {
        int length = stream.prompt.size();
        if (length + stream.max_new > int(llama_n_ctx_seq(ctx)))
            throw std::runtime_error("sequence exceeds context");
        double estimate = (length + 63) / 64 + stream.max_new;
        scheduler.submit({flow::Id(stream.slot + 1), length, stream.max_new, 0, estimate, 0, 0});
    }
    auto batch = own<llama_batch_ext_free>(llama_batch_ext_init(ctx));
    auto sampler = own<llama_sampler_free>(llama_sampler_init_greedy());
    auto start = Clock::now();
    auto elapsed = [&]{ return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); };
    for (int round = 0;; ++round) {
        scheduler.step(elapsed());
        llama_batch_ext_clear(batch.get());
        bool work = false;
        for (auto& stream : streams) {
            stream.output = -1;
            if (stream.pos < 0) continue;
            if (!std::ranges::any_of(scheduler.active(), [&](const auto& req) {
                return req.id == flow::Id(stream.slot + 1);
            })) continue;
            work = true;
            int length = stream.prompt.size();
            int chunk = stream.pos < length ? std::min(64, length - stream.pos) : 1;
            for (int index = 0; index < chunk; ++index) {
                auto token = stream.pos < length ? stream.prompt[stream.pos] : stream.generated.back();
                int row = llama_batch_ext_add_token(batch.get(), stream.slot, token);
                if (row < 0 || !llama_batch_ext_set_pos(batch.get(), row, &stream.pos))
                    throw std::runtime_error("invalid batch entry");
                if (++stream.pos >= length) {
                    if (!llama_batch_ext_set_output_logits(batch.get(), row, true))
                        throw std::runtime_error("logits unavailable");
                    stream.output = row;
                }
            }
        }
        if (!work) {
            if (!scheduler.waiting().empty()) throw std::runtime_error("stalled scheduler");
            break;
        }
        int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (status != 0) throw std::runtime_error("decode error " + std::to_string(status));
        for (auto& stream : streams) {
            if (stream.pos < 0) continue;
            bool finished = cancel && round == 0 && stream.slot == 1;
            if (!finished && stream.output >= 0) {
                auto token = llama_sampler_sample(sampler.get(), ctx, stream.output);
                if (stream.generated.empty()) stream.first_ms = elapsed();
                stream.generated.push_back(token);
                finished = llama_vocab_is_eog(vocab, token) || int(stream.generated.size()) >= stream.max_new;
            }
            if (finished) {
                release(ctx, stream.slot);
                scheduler.remove(stream.slot + 1);
                stream.end_ms = elapsed();
                stream.pos = -1;
            }
        }
    }
    std::cout << "elapsed_ms=" << elapsed() << " opportunities=" << scheduler.metrics().opportunities
              << " bypasses=" << scheduler.metrics().bypasses;
    for (auto& stream : streams) {
        std::cout << " slot=" << stream.slot << " prompt=" << stream.prompt.size()
                  << " first_ms=" << stream.first_ms << " end_ms=" << stream.end_ms << " output_ids=";
        for (auto token : stream.generated) std::cout << token << ',';
    }
    std::cout << '\n';
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: probe model.gguf backend_dir");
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
    auto vocab = llama_model_get_vocab(model.get());
    std::cout << "ctx=" << llama_n_ctx(ctx) << " per_seq=" << llama_n_ctx_seq(ctx)
              << " slots=" << llama_n_seq_max(ctx) << " batch=" << llama_n_batch(ctx) << '\n';
    Stream first{0, encode(model.get(), "Answer only with the number: 17 + 25 = ?"), 16};
    std::string text;
    for (int repeat = 0; repeat < 20; ++repeat) text += "The city is Beijing. ";
    text += "Which city? Respond with just its name.";
    Stream second{1, encode(model.get(), text.c_str()), 16};
    std::vector<Stream> solo1{first}, solo2{second}, pair{first,second}, aborted{first,second}, reused{second};
    run(ctx, vocab, solo1);
    run(ctx, vocab, solo2);
    run(ctx, vocab, pair);
    run(ctx, vocab, aborted, true);
    run(ctx, vocab, reused);
    bool matches = pair[0].generated == solo1[0].generated && pair[1].generated == solo2[0].generated &&
                   aborted[0].generated == solo1[0].generated && aborted[1].generated.empty() &&
                   reused[0].generated == solo2[0].generated;
    std::cout << "greedy_match=" << matches << '\n';
    if (llama_n_ctx_seq(ctx) >= 4096) {
        auto sized = [&](int slot, int size) {
            auto prompt = first.prompt;
            prompt.insert(prompt.begin() + 3, size - prompt.size(), second.prompt[5]);
            return Stream{slot, std::move(prompt), 16};
        };
        std::vector<Stream> trace{sized(0, 4080), sized(1, 2032), sized(2, 3568), sized(3, 1008)};
        auto fit = trace;
        std::cout << "synthetic_fcfs ";
        run(ctx, vocab, trace);
        std::cout << "synthetic_fit ";
        run(ctx, vocab, fit, false, flow::Policy::fit);
    }
    context.reset();
    model.reset();
    llama_backend_free();
    return matches ? 0 : 2;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
