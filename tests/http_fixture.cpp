// Real Boost.Asio service, synthetic producer. No model or GPU required.
#include "service.hpp"
#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>
using namespace flow;
using namespace std::chrono_literals;

std::shared_ptr<Job> take(Channel& bus) {
    std::unique_lock lock(bus.mutex);
    bus.ready.wait(lock,[&]{return bus.stop || !bus.inbox.empty();});
    if (bus.stop) return {};
    auto item=std::move(bus.inbox.front());
    bus.inbox.pop_front();
    return item;
}

// Keep one slot occupied, one prefix waiter and one untouched inbox entry
// until the HTTP test signals shutdown.
void stop_loaded(Channel& bus,const std::shared_ptr<Job>& active) {
    struct Pending {
        std::shared_ptr<Job> job;
        int slot=-1;
        PrefixWait prefix_wait{};
        PrefixAccounting prefix_accounting{};
    };
    Scheduler scheduler({bus.budget,1,Policy::fcfs});
    std::map<Id,Pending> requests;
    int positions=4;
    auto publish=[&] {
        bus.telemetry.update(int(scheduler.active().size()),scheduler.used(),positions);
    };
    scheduler.submit({active->id,4,8,active->arrival,10,0,0});
    scheduler.step(now_ms());
    requests.emplace(active->id,Pending{active,0});
    publish();
    auto waiting=take(bus);
    if (!waiting || waiting->turns.at(0)!="waiting") throw std::runtime_error("missing waiter");
    scheduler.submit({waiting->id,4,8,waiting->arrival,10,0,0});
    auto& child=requests.emplace(waiting->id,Pending{waiting}).first->second;
    child.prefix_wait.reason=DeferReason::waiting;
    child.prefix_wait.parent=active->id;
    child.prefix_accounting.observe(bus,child.prefix_wait);
    {
        std::unique_lock lock(bus.mutex);
        bus.ready.wait(lock,[&]{return bus.stop.load();});
        if (bus.inbox.size()!=1 || bus.inbox.front()->turns.at(0)!="inbox")
            throw std::runtime_error("missing inbox job");
    }
    // io.run() has stopped. Destruction of the queued handler must refund this credit.
    active->send(200,": pending\n\n",false);
    if (!bus.output.frames || !bus.output.bytes) throw std::runtime_error("missing write credit");
    std::exception_ptr failure;
    cancel_requests(bus,scheduler,requests,[&](int slot) {
        if (slot!=0 || !positions) throw std::runtime_error("invalid slot release");
        positions=0;
    },failure);
    if (failure) std::rethrow_exception(failure);
    if (!active->cancelled || !waiting->cancelled || !scheduler.waiting().empty() || !requests.empty())
        throw std::runtime_error("unfinished scheduled jobs");
    // Leave the last job to serve()'s post-join fallback.
    publish();
}

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    Channel bus;
    bus.policy="fixture";
    int expected_cancelled=-1;
    serve(bus,std::stoi(argv[1]),[&] {
        std::shared_ptr<Job> completed;
        while (auto item=take(bus)) {
            // The client reads through EOF before making its next request.
            if (completed && completed->cancelled) throw std::runtime_error("final write cancelled job");
            const auto& mode=item->turns.at(0);
            if (mode=="active") {
                expected_cancelled=bus.cancelled.load()+3;
                return stop_loaded(bus,item);
            }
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
                completed=item;
            }
            if (mode=="hold" || mode=="flood") ++bus.cancelled;
            else ++bus.completed;
            --bus.outstanding;
        }
    });
    const auto load=bus.telemetry.snapshot().load;
    if (!bus.inbox.empty() || bus.outstanding || load.active || load.reserved || load.positions ||
        bus.prefix_defer_active || bus.output.frames || bus.output.bytes)
        throw std::runtime_error("resources left after shutdown");
    if (expected_cancelled>=0 && (bus.cancelled!=expected_cancelled || bus.prefix_defer_cancelled!=1))
        throw std::runtime_error("wrong shutdown cancellation count");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
