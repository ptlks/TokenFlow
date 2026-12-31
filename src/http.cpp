#include "service.hpp"
#include "monitor.hpp"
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
    struct Write {
        std::string body;
        WriteWindow::Credit credit;
    };
    WriteWindow window;
    std::deque<Write> writes;
    char byte{};
    bool done = false, closed = false, started = false;
    inline static Id counter = 0;

    void close() {
        if (closed) return;
        closed = true;
        window.stop();
        if (auto job = pending.lock()) job->cancelled = true;
        beast::error_code ignored;
        stream.socket().close(ignored);
    }

    void flush() {
        stream.expires_after(std::chrono::seconds(15));
        net::async_write(stream,net::buffer(writes.front().body),
            [self=shared_from_this()](beast::error_code error,std::size_t) {
                if (error) return self->close();
                self->writes.pop_front();
                if (!self->writes.empty()) self->flush();
                else if (self->done) {
                    // A successful final write may beat the worker's cancellation check at retirement.
                    self->pending.reset();
                    self->close();
                }
            });
    }

    void output(int status, std::string body, bool last, bool html = false,
                WriteWindow::Credit credit = {}) {
        if (closed || done) return;
        if (!started) {
            std::string type = html ? "text/html" : status == 200 && !last ? "text/event-stream" : "application/json";
            const char* reason = status==200 ? " OK" : status==413 ? " Payload Too Large" : " Error";
            // A rejected upload can still have unread bytes when the socket closes.
            const auto length = status==413 ? "Content-Length: " + std::to_string(body.size()) + "\r\n" : "";
            body = "HTTP/1.1 " + std::to_string(status) + reason +
                   "\r\nContent-Type: " + type + "; charset=utf-8\r\n" + length +
                   "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            started = true;
        }
        done = last;
        writes.push_back({std::move(body),std::move(credit)});
        if (writes.size() == 1) flush();
    }

    void request() {
        auto& req = parser.get();
        if (req.method()==http::verb::get && req.target()=="/monitor")
            return output(200,monitor_html,true,true);
        if (req.method()==http::verb::get && req.target()=="/metrics") {
            auto snapshot = bus.telemetry.snapshot();
            const auto& live = snapshot.load;
            auto optional = [](std::optional<double> x) {
                return x ? json::value(*x) : json::value(nullptr);
            };
            int outstanding = std::max(bus.outstanding.load(),live.active);
            json::object stats{
                {"kv_budget",bus.budget}, {"multi_turn",true},
                {"policy",bus.policy}, {"uptime_ms",now_ms()-bus.started}, {"slots",bus.slots},
                {"engine_slots",bus.engine_slots},{"max_batch_tokens",bus.batch_size},{"profiling",bus.profile},
                {"request_timing",bus.request_timing},
                {"step_token_budget",bus.step_tokens},{"peak_step_tokens",bus.peak_step_tokens.load()},
                {"prefill_test",bus.prefill_test},{"chunk_tokens",bus.chunk_tokens},
                {"prefix_limit",bus.prefix_limit},{"prefix_slots",bus.prefix_slots},
                {"prefix_alignment",bus.prefix_alignment},
                {"prefix_evict",evict_policy_name(bus.prefix_evict)},
                {"prefix_generated",bus.prefix_generated},
                {"prefix_defer_ms",bus.prefix_defer_ms},
                {"prefix_defer_v2",bus.prefix_defer_v2},
                {"prefix_deferred",bus.prefix_deferred.load()},
                {"prefix_defer_active",bus.prefix_defer_active.load()},
                {"prefix_defer_timeout",bus.prefix_defer_timeout.load()},
                {"prefix_defer_completed",bus.prefix_defer_completed.load()},
                {"prefix_defer_hits",bus.prefix_defer_hits.load()},
                {"prefix_defer_cancelled",bus.prefix_defer_cancelled.load()},
                {"prefix_defer_over_cap",bus.prefix_defer_over_cap.load()},
                {"prefix_defer_low_gain",bus.prefix_defer_low_gain.load()},
                {"prefix_defer_revised",bus.prefix_defer_revised.load()},
                {"idle_prefix_tokens",live.prefixes.idle},
                {"prefix_lookups",live.prefixes.lookups},{"prefix_hits",live.prefixes.hits},
                {"reused_prompt_tokens",live.prefixes.reused},
                {"prefix_evictions",live.prefixes.evictions},{"prefix_fallbacks",live.prefixes.fallbacks},
                {"prefill_tokens",bus.prefill_tokens.load()},{"decode_tokens",bus.decode_tokens.load()},
                {"admission",bus.admission.name()}, {"max_queue_ms",bus.admission.limit_ms},
                {"queue_full",bus.queue_full.load()}, {"queue_expired",bus.queue_expired.load()},
                {"queue_predicted",bus.queue_predicted.load()},
                {"active",live.active}, {"reserved",live.reserved}, {"positions",live.positions},
                {"peak_reserved",live.peak_reserved}, {"peak_positions",live.peak_positions},
                {"outstanding",outstanding}, {"queued",outstanding-live.active}, {"peak",live.peak},
                {"recent",json::object{{"count",snapshot.count}, {"window",Telemetry::window},
                    {"max_skips",snapshot.max_skips}, {"wait_p95_ms",optional(snapshot.wait_p95)},
                    {"service_p95_ms",optional(snapshot.service_p95)},
                    {"first_token_samples",snapshot.first_token_samples},
                    {"tpot_samples",snapshot.tpot_samples},
                    {"first_token_p95_ms",optional(snapshot.first_token_p95)},
                    {"tpot_p95_ms",optional(snapshot.tpot_p95)}}},
                {"completed",bus.completed.load()}, {"cancelled",bus.cancelled.load()},
                {"pending_frames",bus.output.frames.load()}, {"pending_bytes",bus.output.bytes.load()},
                {"write_overflows",bus.output.overflows.load()},
                {"rejected",bus.rejected.load()}, {"steps",bus.steps.load()},
                {"tokens",bus.tokens.load()}, {"bypasses",bus.bypasses.load()},
                {"reorders",bus.reorders.load()},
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
            if (messages.size()%2 != 1 || messages.size()>63 ||
                !body.at("stream").as_bool()) throw std::invalid_argument("format");
            std::size_t bytes = 0;
            for (const auto& turn : messages) {
                auto expected = job->turns.size()%2 == 0 ? "user" : "assistant";
                const auto& content = turn.at("content").as_string();
                if (turn.at("role").as_string()!=expected || content.empty() ||
                    content.find('\0')!=json::string::npos)
                    throw std::invalid_argument("invalid turn");
                bytes += content.size();
                if (bytes>12000) throw std::invalid_argument("messages too large");
                job->turns.emplace_back(content.data(),content.size());
            }
            auto limit = body.as_object().contains("max_tokens") ? body.at("max_tokens").as_int64() : 128;
            if (limit<1 || limit>512) throw std::invalid_argument("range");
            job->limit = int(limit);
            if (auto key=body.as_object().if_contains("prompt_cache_key"); key && !key->is_null()) {
                const auto* s=key->if_string();
                if (!s || s->empty() || s->size()>96 || s->find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")!=json::string::npos) {
                    ++bus.rejected;
                    return output(400,R"({"error":"invalid prompt_cache_key"})",true);
                }
                if (bus.prefix_limit) job->cache_key.assign(s->data(),s->size());
            }
            if (auto options = body.as_object().if_contains("stream_options"); options && !options->is_null()) {
                if (auto usage = options->as_object().if_contains("include_usage"))
                    job->include_usage = usage->as_bool();
            }
        } catch (const std::exception&) {
            ++bus.rejected;
            return output(400,R"({"error":"expected stream=true, alternating user/assistant ending in user (max 63 messages, 12000 bytes), max_tokens in [1,512] and optional boolean stream_options.include_usage"})",true);
        }
        if (bus.outstanding >= 32) {
            ++bus.rejected;
            ++bus.queue_full;
            return output(429,R"({"error":"queue full","reason":"queue_full"})",true);
        }
        job->id = ++counter;
        job->arrival = now_ms();
        pending = job;
        auto self = shared_from_this();
        job->send = [self,owner=std::weak_ptr<Job>(job),executor=stream.get_executor()]
                    (int code,std::string msg,bool last) {
            auto credit=self->window.acquire(msg.size());
            if (!credit) {
                if (self->window.stop()) {
                    ++self->bus.output.overflows;
                    if (auto item=owner.lock()) item->cancelled=true;
                    // The client may have already received an SSE 200 header.
                    // Close only this stream and never block the inference worker.
                    net::post(executor,[self]{self->close();});
                }
                return;
            }
            net::post(executor,[self,code,data=std::move(msg),last,credit=std::move(credit)]() mutable {
                self->output(code,std::move(data),last,false,std::move(credit));
            });
        };
        stream.expires_never();
        stream.socket().async_read_some(net::buffer(&byte,1),
            [self](beast::error_code,std::size_t){self->close();});
        {
            std::lock_guard lock(bus.mutex);
            if (bus.stop) return close();
            bus.inbox.push_back(job);
            ++bus.outstanding;
        }
        bus.ready.notify_one();
    }
public:
    Session(tcp::socket socket,Channel& channel) : stream(std::move(socket)),bus(channel),window(bus.output) {}
    void start() {
        stream.expires_after(std::chrono::seconds(10));
        parser.body_limit(65536);
        http::async_read(stream,buffer,parser,[self=shared_from_this()](beast::error_code error,std::size_t) {
            if (error==http::error::body_limit) {
                ++self->bus.rejected;
                return self->output(413,R"({"error":"payload too large"})",true);
            }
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
    std::clog << "Ready http://127.0.0.1:" << port << std::endl;
    std::exception_ptr failure;
    auto record_failure = [&] {
        std::lock_guard lock(bus.mutex);
        if (!failure) failure = std::current_exception();
    };
    {
        std::thread worker([&] {
            try { engine(); }
            catch (...) { record_failure(); }
            io.stop();
        });
        struct Shutdown {
            Channel& bus;
            std::thread& worker;
            ~Shutdown() {
                bus.request_stop();
                if (worker.joinable()) worker.join();
                // The engine may have exited before it could pull any jobs.
                bus.cancel_inbox();
            }
        } shutdown{bus,worker};
        try { io.run(); }
        catch (...) { record_failure(); }
    }
    if (failure) std::rethrow_exception(failure);
}
}
