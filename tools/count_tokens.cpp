// Apply the same template and tokenizer as the server, without allocating model
// weights. Input is one JSON array of alternating user/assistant turns per line.
#include "llama_utils.hpp"
#include <boost/json.hpp>

int main(int argc, char** argv) try {
    if (argc!=2) throw std::runtime_error("usage: count_tokens model.gguf");
    auto params=llama_model_default_params();
    params.vocab_only=true;
    params.n_gpu_layers=0;
    auto model=own<llama_model_free>(llama_model_load_from_file(argv[1],params));
    std::string line;
    while (std::getline(std::cin,line)) {
        auto turns=boost::json::parse(line);
        auto& a=turns.as_array();
        if (a.size()%2!=1 || a.size()>63) throw std::invalid_argument("invalid turn count");
        std::vector<std::string> items;
        std::size_t total=0;
        for (auto& v : a) {
            auto& s=v.as_string();
            total+=s.size();
            if (s.empty() || total>12000 || s.find('\0')!=s.npos)
                throw std::invalid_argument("invalid turn");
            items.emplace_back(s.data(),s.size());
        }
        std::cout << encode(model.get(),items).size() << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
