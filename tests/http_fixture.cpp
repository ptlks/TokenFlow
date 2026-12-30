// Real Boost.Asio service, synthetic producer. No model or GPU required.
#include "service.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace flow;
using namespace std::chrono_literals;

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    Channel bus;
    bus.policy="fixture";
    serve(bus,std::stoi(argv[1]),[&] {
        while (!bus.stop) {
            std::shared_ptr<Job> item;
            {
                std::unique_lock lock(bus.mutex);
                bus.ready.wait(lock,[&]{return bus.stop || !bus.inbox.empty();});
                if (bus.stop) break;
                item=std::move(bus.inbox.front());
                bus.inbox.pop_front();
            }
            const auto& mode=item->turns.at(0);
            if (mode=="hold") {
                while (!bus.stop && !item->cancelled) std::this_thread::sleep_for(2ms);
            } else if (mode=="flood") {
                item->send(200,": accepted\n\n",false);
                const std::string frame="data: "+std::string(8192,'x')+"\n\n";
                for (int n=0;n<4096 && !item->cancelled && !bus.stop;++n)
                    item->send(200,frame,false);
            } else if (!item->cancelled) {
                item->send(200,": ok\n\n",false);
                item->send(200,"data: [DONE]\n\n",true);
            }
            if (mode=="hold" || mode=="flood") ++bus.cancelled;
            else ++bus.completed;
            --bus.outstanding;
        }
    });
    if (bus.output.frames || bus.output.bytes) throw std::runtime_error("credits left after shutdown");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
