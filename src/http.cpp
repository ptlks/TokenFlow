#include "service.hpp"
#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/json.hpp>
#include <csignal>
#include <iostream>
#include <thread>

namespace flow {
namespace net = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace json = boost::json;
using tcp = net::ip::tcp;

class Session : public std::enable_shared_from_this<Session> {
    beast::tcp_stream stream;
    Channel& bus;
    beast::flat_buffer buffer;
    http::request_parser<http::string_body> parser;
    std::weak_ptr<Job> pending;
    std::deque<std::string> writes;
    char byte{};
    bool done = false, closed = false, started = false;
    inline static Id counter = 0;

    void close() {
        if (closed) return;
        closed = true;
        if (auto job = pending.lock()) job->cancelled = true;
        beast::error_code ignored;
        stream.socket().close(ignored);
    }

    void flush() {
        stream.expires_after(std::chrono::seconds(15));
        net::async_write(stream,net::buffer(writes.front()),
            [self=shared_from_this()](beast::error_code error,std::size_t) {
                if (error) return self->close();
                self->writes.pop_front();
                if (!self->writes.empty()) self->flush();
                else if (self->done) self->close();
            });
    }

    void output(int status, std::string body, bool last) {
        if (closed || done) return;
        if (writes.size() >= 64) return close();
        if (!started) {
            std::string type = status == 200 && !last ? "text/event-stream" : "application/json";
            body = "HTTP/1.1 " + std::to_string(status) + (status==200 ? " OK" : " Error") +
                   "\r\nContent-Type: " + type + "; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            started = true;
        }
        done = last;
        writes.push_back(std::move(body));
        if (writes.size() == 1) flush();
    }

    void request() {
        auto& req = parser.get();
        if (req.method()==http::verb::get && req.target()=="/metrics") {
            json::object stats{
                {"active",bus.active.load()}, {"reserved",bus.reserved.load()},
                {"outstanding",bus.outstanding.load()}, {"peak",bus.peak.load()},
                {"completed",bus.completed.load()}, {"cancelled",bus.cancelled.load()},
                {"rejected",bus.rejected.load()}, {"steps",bus.steps.load()},
                {"tokens",bus.tokens.load()}, {"bypasses",bus.bypasses.load()},
                {"opportunities",bus.opportunities.load()}, {"blocked",bus.blocked.load()},
                {"calibrated",bus.calibrated.load()}, {"margin",bus.margin.load()}};
            return output(200,json::serialize(stats),true);
        }
        if (req.method()!=http::verb::post || req.target()!="/v1/chat/completions")
            return output(404,R"({"error":"unknown route"})",true);
        auto job = std::make_shared<Job>();
        try {
            auto body = json::parse(req.body());
            auto& messages = body.at("messages").as_array();
            if (messages.size()!=1 || messages[0].at("role").as_string()!="user" ||
                !body.at("stream").as_bool()) throw std::invalid_argument("format");
            auto& content = messages[0].at("content").as_string();
            job->prompt.assign(content.data(),content.size());
            auto limit = body.as_object().contains("max_tokens") ? body.at("max_tokens").as_int64() : 128;
            if (limit<1 || limit>512 || content.empty() || content.size()>12000 ||
                job->prompt.find('\0')!=std::string::npos) throw std::invalid_argument("range");
            job->limit = int(limit);
        } catch (const std::exception&) {
            ++bus.rejected;
            return output(400,R"({"error":"expected stream=true, one user message and max_tokens in [1,512]"})",true);
        }
        if (bus.outstanding >= 32) {
            ++bus.rejected;
            return output(429,R"({"error":"queue full"})",true);
        }
        job->id = ++counter;
        job->arrival = now_ms();
        pending = job;
        auto self = shared_from_this();
        job->send = [self,executor=stream.get_executor()](int code,std::string msg,bool last) {
            net::post(executor,[self,code,data=std::move(msg),last]() mutable {
                self->output(code,std::move(data),last);
            });
        };
        stream.expires_never();
        stream.socket().async_read_some(net::buffer(&byte,1),
            [self](beast::error_code,std::size_t){self->close();});
        ++bus.outstanding;
        {
            std::lock_guard lock(bus.mutex);
            bus.inbox.push_back(job);
        }
        bus.ready.notify_one();
    }
public:
    Session(tcp::socket socket,Channel& channel) : stream(std::move(socket)),bus(channel) {}
    void start() {
        stream.expires_after(std::chrono::seconds(10));
        parser.body_limit(65536);
        http::async_read(stream,buffer,parser,[self=shared_from_this()](beast::error_code error,std::size_t) {
            if (error) return self->close();
            self->request();
        });
    }
};

void serve(Channel& bus,unsigned short port,std::function<void()> engine) {
    net::io_context io;
    tcp::acceptor acceptor(io,{net::ip::make_address("127.0.0.1"),port});
    net::signal_set signals(io,SIGINT,SIGTERM);
    signals.async_wait([&](auto,auto){io.stop();});
    std::function<void()> accept = [&] {
        acceptor.async_accept([&](beast::error_code error,tcp::socket socket) {
            if (!error) std::make_shared<Session>(std::move(socket),bus)->start();
            if (acceptor.is_open()) accept();
        });
    };
    accept();
    std::cout << "Ready http://127.0.0.1:" << port << std::endl;
    std::exception_ptr failure;
    std::thread worker([&] {
        try { engine(); }
        catch (...) { failure = std::current_exception(); io.stop(); }
    });
    io.run();
    {
        std::lock_guard lock(bus.mutex);
        bus.stop = true;
    }
    bus.ready.notify_one();
    worker.join();
    bus.inbox.clear();
    if (failure) std::rethrow_exception(failure);
}
}
