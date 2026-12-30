#include "write_window.hpp"
#include <deque>
#include <limits>
#include <stdexcept>
using namespace flow;
void check(bool ok) { if (!ok) throw std::runtime_error("unexpected write credit"); }

int main() {
    WriteStats stats;
    std::deque<WriteWindow::Credit> queued;
    {
        WriteWindow window(stats);
        for (std::size_t i=0; i<WriteWindow::max_frames; ++i) {
            queued.push_back(window.acquire(1));
            check(bool(queued.back()));
        }
        check(!window.acquire(1) && stats.frames==64 && stats.bytes==64);
        queued.pop_front();
        {
            auto posting=window.acquire(100);
            check(bool(posting) && stats.frames==64 && stats.bytes==163);
        }
        check(stats.frames==63 && stats.bytes==63);
        queued.clear();
        check(!window.acquire(std::numeric_limits<std::size_t>::max()));
        queued.push_back(window.acquire(WriteWindow::max_bytes));
        check(stats.bytes==WriteWindow::max_bytes && !window.acquire(1));
        check(window.stop() && !window.stop() && !window.acquire(0));
        WriteWindow other(stats);
        check(bool(other.acquire(42)));
    }
    // A posted handler can outlive its session. Destruction returns its
    // credit even if the executor never ran the handler.
    check(stats.frames==1);
    queued.clear();
    check(stats.frames==0 && stats.bytes==0);
}
