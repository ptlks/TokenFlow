#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include "scheduler.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Tokens = std::vector<llama_token>;
using Clock = std::chrono::steady_clock;
template<auto Destroy, class Object>
auto own(Object* object) {
    if (!object) throw std::runtime_error("llama allocation failed");
    return std::unique_ptr<Object, decltype(Destroy)>(object, Destroy);
}

inline Tokens encode(const llama_model* model, const char* input) {
    llama_chat_message message{"user", input};
    auto tmpl = llama_model_chat_template(model, nullptr);
    std::string formatted(16384, '\0');
    int bytes = llama_chat_apply_template(tmpl, &message, 1, true, formatted.data(), formatted.size());
    if (bytes <= 0 || bytes > int(formatted.size())) throw std::runtime_error("template failure");
    Tokens tokens(bytes + 16);
    int count = llama_tokenize(llama_model_get_vocab(model), formatted.data(), bytes,
                               tokens.data(), tokens.size(), true, true);
    if (count <= 0) throw std::runtime_error("tokenization failed");
    tokens.resize(count);
    return tokens;
}

inline void release(llama_context* ctx, int slot) {
    auto memory = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(memory, slot, 0, -1) || llama_memory_seq_pos_max(memory, slot) >= 0)
        throw std::runtime_error("sequence cleanup failed");
}
