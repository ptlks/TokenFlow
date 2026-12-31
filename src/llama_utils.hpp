#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include "scheduler.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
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

inline Tokens encode(const llama_model* model, const std::vector<std::string>& turns) {
    std::vector<llama_chat_message> messages;
    for (const auto& turn : turns)
        messages.push_back({messages.size()%2 == 0 ? "user" : "assistant", turn.c_str()});
    auto tmpl = llama_model_chat_template(model, nullptr);
    std::string formatted(16384, '\0');
    auto apply = [&] {
        return llama_chat_apply_template(tmpl, messages.data(), messages.size(), true,
                                         formatted.data(), formatted.size());
    };
    // Bound backend-reported allocations well above the 12 KB HTTP input limit.
    constexpr int max_encoded_size = 1 << 20;
    int bytes = apply();
    if (bytes > max_encoded_size) throw std::runtime_error("chat template too large");
    if (bytes > int(formatted.size())) {
        formatted.resize(bytes + 1);
        bytes = apply();
    }
    if (bytes <= 0 || bytes > max_encoded_size || bytes > int(formatted.size()))
        throw std::runtime_error("template failure");
    Tokens tokens(std::min(bytes + 16,max_encoded_size));
    const auto* vocab = llama_model_get_vocab(model);
    auto tokenize = [&] {
        return llama_tokenize(vocab,formatted.data(),bytes,tokens.data(),int(tokens.size()),true,true);
    };
    int count = tokenize();
    if (count < 0) {
        if (count == std::numeric_limits<int>::min())
            throw std::overflow_error("token count overflow");
        if (-count > max_encoded_size) throw std::runtime_error("token count too large");
        tokens.resize(-count);
        count = tokenize();
    }
    if (count <= 0 || count > int(tokens.size())) throw std::runtime_error("tokenization failed");
    tokens.resize(count);
    return tokens;
}

inline void release(llama_context* ctx, int slot) {
    if (slot < 0) throw std::invalid_argument("invalid sequence slot");
    auto memory = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(memory, slot, 0, -1) || llama_memory_seq_pos_max(memory, slot) >= 0)
        throw std::runtime_error("sequence cleanup failed");
}
