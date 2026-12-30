#pragma once
#include <atomic>
#include <cstddef>
#include <memory>
#include <utility>

namespace flow {
struct WriteStats {
    std::atomic_size_t frames{}, bytes{}, overflows{};
};

// Per connection. Only the inference worker reserves credits. The I/O thread
// or destruction of a pending handler can give them back. One credit covers
// posting to the executor, queueing AND the in-flight socket write.
class WriteWindow {
    struct State {
        WriteStats& totals;
        std::atomic_size_t frames{}, bytes{};
        std::atomic_bool stopped{};
        explicit State(WriteStats& counters) : totals(counters) {}
    };
    std::shared_ptr<State> state;
public:
    static constexpr std::size_t max_frames=64, max_bytes=256*1024;

    class Credit {
        friend class WriteWindow;
        std::shared_ptr<State> owner;
        std::size_t size{};
        Credit(std::shared_ptr<State> s, std::size_t n) : owner(std::move(s)), size(n) {
            ++owner->frames;
            owner->bytes+=n;
            ++owner->totals.frames;
            owner->totals.bytes+=n;
        }
    public:
        Credit() = default;
        Credit(const Credit&) = delete;
        Credit& operator=(const Credit&) = delete;
        Credit(Credit&&) noexcept = default;
        ~Credit() {
            if (!owner) return;
            owner->totals.bytes-=size;
            --owner->totals.frames;
            owner->bytes-=size;
            --owner->frames;
        }
        explicit operator bool() const { return bool(owner); }
    };

    explicit WriteWindow(WriteStats& stats) : state(std::make_shared<State>(stats)) {}
    bool stop() { return !state->stopped.exchange(true); }

    Credit acquire(std::size_t bytes) {
        if (state->stopped || state->frames>=max_frames ||
            bytes>max_bytes-state->bytes.load()) return {};
        return Credit(state,bytes);
    }
};
}
