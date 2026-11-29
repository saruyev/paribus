// ws-sidecar: one resident whisper.cpp model answering the paribus sidecar protocol v1.
//
//   ws-sidecar --model ggml-large-v3-turbo.bin [--workers N] [--ctx-params '{"use_gpu":true}']
//
// stdin and stdout carry only protocol frames (4-byte little-endian length, then JSON;
// a `run` frame is followed by its float32 samples). Everything else, whisper.cpp's own
// logs included, goes to stderr. The main thread reads requests; N worker threads run
// them on the one model, each with its own whisper_state, and answer in any order.

#include <bit>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

#include "whisper.h"
#include "ws.h"

static_assert(std::endian::native == std::endian::little,
              "the protocol is little-endian; this host is not");

namespace paribus {
namespace {

constexpr int kProtocol = 1;

// What the command line asks for.
struct Options {
    std::string model;
    int workers = 1;
    json ctx_params = json::object();
};

// Parse argv. Throws std::invalid_argument on anything it does not know.
Options parse_options(int argc, char ** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
        const std::string value = argv[++i];
        if (arg == "--model") {
            options.model = value;
        } else if (arg == "--workers") {
            options.workers = std::stoi(value);
            if (options.workers < 1) throw std::invalid_argument("--workers must be >= 1");
        } else if (arg == "--ctx-params") {
            options.ctx_params = json::parse(value);
        } else {
            throw std::invalid_argument("unknown option " + arg);
        }
    }
    if (options.model.empty()) throw std::invalid_argument("--model is required");
    return options;
}

// Read exactly `size` bytes; false on a clean end of input before the first byte.
// Throws std::runtime_error if input ends in the middle.
bool read_exact(void * out, std::size_t size) {
    const std::size_t got = std::fread(out, 1, size, stdin);
    if (got == size) return true;
    if (got == 0 && std::feof(stdin)) return false;
    throw std::runtime_error("input ended in the middle of a frame");
}

// The next frame's JSON, or nothing at the end of input.
// Throws std::runtime_error on a cut frame, json::parse_error on bad JSON.
std::optional<json> read_frame() {
    std::uint32_t size = 0;
    if (!read_exact(&size, sizeof size)) return std::nullopt;
    std::string payload(size, '\0');
    if (size > 0 && !read_exact(payload.data(), size)) {
        throw std::runtime_error("input ended in the middle of a frame");
    }
    return json::parse(payload);
}

// Writes whole frames to stdout, one at a time, from any thread.
class Writer {
public:
    // Write one frame. Bytes that are not valid UTF-8 (a token holding half a
    // character) are replaced rather than failing the response.
    void write(const json & message) {
        const std::string payload =
            message.dump(-1, ' ', false, json::error_handler_t::replace);
        const auto size = static_cast<std::uint32_t>(payload.size());
        const std::lock_guard<std::mutex> lock(mutex_);
        std::fwrite(&size, sizeof size, 1, stdout);
        std::fwrite(payload.data(), 1, payload.size(), stdout);
        std::fflush(stdout);
    }

private:
    std::mutex mutex_;
};

// One `run` request waiting for a worker.
struct Job {
    json id;
    json params;
    std::vector<float> samples;
};

// Jobs from the reader to the workers; closing it lets the workers finish and stop.
class Queue {
public:
    // Add a job for the next free worker.
    void push(Job job) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            jobs_.push_back(std::move(job));
        }
        ready_.notify_one();
    }

    // The next job, or nothing once the queue is closed and empty.
    std::optional<Job> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return closed_ || !jobs_.empty(); });
        if (jobs_.empty()) return std::nullopt;
        Job job = std::move(jobs_.front());
        jobs_.pop_front();
        return job;
    }

    // No more jobs will come.
    void close() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Job> jobs_;
    bool closed_ = false;
};

// A worker: run jobs until the queue closes; a failed run is answered, not fatal.
void work(const WhisperModel & model, Queue & queue, Writer & writer) {
    while (std::optional<Job> job = queue.pop()) {
        json answer;
        try {
            answer = model.run(job->samples.data(), job->samples.size(), job->params);
            answer["ok"] = true;
        } catch (const std::exception & error) {
            answer = {{"ok", false}, {"error", error.what()}};
        }
        answer["id"] = job->id;
        writer.write(answer);
    }
}

// The `hello` response: protocol, audio format, workers, languages and the build.
json hello(const WhisperModel & model, const Options & options) {
    json languages = json::array();
    for (int id = 0; id <= whisper_lang_max_id(); ++id) languages.push_back(whisper_lang_str(id));
    json answer = model.info();
    answer.update({
        {"ok", true},
        {"protocol", kProtocol},
        {"sample_rate", WHISPER_SAMPLE_RATE},
        {"workers", options.workers},
        {"languages", languages},
        {"forces_language", true},
    });
    return answer;
}

// Read a `run` request's samples and queue it. A request that cannot be read
// completely leaves the stream out of step, so that throws (fatal) instead.
void enqueue_run(const json & request, Queue & queue, Writer & writer) {
    const json id = request.value("id", json(nullptr));
    const std::int64_t n_samples = request.value("n_samples", std::int64_t{-1});
    if (n_samples < 0) throw std::runtime_error("run without n_samples: the stream is lost");
    std::vector<float> samples(static_cast<std::size_t>(n_samples));
    if (n_samples > 0 && !read_exact(samples.data(), samples.size() * sizeof(float))) {
        throw std::runtime_error("input ended before the samples");
    }
    const json params = request.value("params", json::object());
    if (!params.is_object()) {
        writer.write({{"ok", false}, {"id", id}, {"error", "params must be a JSON object"}});
        return;
    }
    queue.push(Job{id, params, std::move(samples)});
}

// Answer requests until `shutdown` or the end of input; returns the exit code.
int serve(const WhisperModel & model, const Options & options) {
    Writer writer;
    Queue queue;
    std::vector<std::thread> workers;
    for (int i = 0; i < options.workers; ++i) {
        workers.emplace_back(work, std::cref(model), std::ref(queue), std::ref(writer));
    }
    const auto stop = [&] {
        queue.close();
        for (std::thread & worker : workers) worker.join();
    };
    try {
        while (std::optional<json> request = read_frame()) {
            const std::string op = request->value("op", "");
            if (op == "run") {
                enqueue_run(*request, queue, writer);
            } else if (op == "hello") {
                writer.write(hello(model, options));
            } else if (op == "shutdown") {
                stop();  // queued runs are answered first
                writer.write({{"ok", true}});
                return 0;
            } else {
                writer.write({{"ok", false}, {"error", "unknown op '" + op + "'"}});
            }
        }
    } catch (const std::exception & error) {
        std::cerr << "ws-sidecar: " << error.what() << '\n';
        stop();
        return 2;
    }
    stop();  // end of input: paribus went away
    return 0;
}

}  // namespace
}  // namespace paribus

int main(int argc, char ** argv) {
#if defined(_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);  // no \r\n translation of the frames
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    try {
        const paribus::Options options = paribus::parse_options(argc, argv);
        const paribus::WhisperModel model(options.model, options.ctx_params);
        return paribus::serve(model, options);
    } catch (const std::exception & error) {
        std::cerr << "ws-sidecar: " << error.what() << '\n';
        return 1;
    }
}
