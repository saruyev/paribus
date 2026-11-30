// paribus whisper shim core: whisper.cpp parameters by name, model load and one run.
//
// Part 1: parameters. The sidecar protocol names every whisper.cpp setting by its C
// field name ("no_context", "beam_search.beam_size"), so each field is listed once in a
// table that can both set it from JSON and read it back for the `params` echo.

#include "ws.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "ggml-backend.h"
#include "whisper.h"

namespace paribus {
namespace {

// Where one field lives in a params struct P, by type: a function returning a
// reference to it, so nested fields (beam_search.beam_size) work the same as flat ones.
template <class P>
using FieldRef = std::variant<bool & (*)(P &), int & (*)(P &), float & (*)(P &),
                              const char *& (*)(P &)>;

// One settable field: its C name and where it lives.
template <class P>
struct Field {
    const char * name;
    FieldRef<P> ref;
};

// A table row for field `x` of type `T` of the struct `P` in scope: {"x", &p.x}.
#define WS_FIELD(T, x) Field<P>{#x, +[](P & p) -> T & { return p.x; }}

// Every scalar field of whisper_full_params. Left out: `strategy` (chosen before the
// defaults, see full_params), prompt tokens, callbacks and grammar rules.
const std::vector<Field<whisper_full_params>> & full_fields() {
    using P = whisper_full_params;
    static const std::vector<Field<P>> fields = {
        WS_FIELD(int, n_threads),
        WS_FIELD(int, n_max_text_ctx),
        WS_FIELD(int, offset_ms),
        WS_FIELD(int, duration_ms),
        WS_FIELD(bool, translate),
        WS_FIELD(bool, no_context),
        WS_FIELD(bool, no_timestamps),
        WS_FIELD(bool, single_segment),
        WS_FIELD(bool, print_special),
        WS_FIELD(bool, print_progress),
        WS_FIELD(bool, print_realtime),
        WS_FIELD(bool, print_timestamps),
        WS_FIELD(bool, token_timestamps),
        WS_FIELD(float, thold_pt),
        WS_FIELD(float, thold_ptsum),
        WS_FIELD(int, max_len),
        WS_FIELD(bool, split_on_word),
        WS_FIELD(int, max_tokens),
        WS_FIELD(bool, debug_mode),
        WS_FIELD(int, audio_ctx),
        WS_FIELD(bool, tdrz_enable),
        WS_FIELD(const char *, suppress_regex),
        WS_FIELD(const char *, initial_prompt),
        WS_FIELD(bool, carry_initial_prompt),
        WS_FIELD(const char *, language),
        WS_FIELD(bool, detect_language),
        WS_FIELD(bool, suppress_blank),
        WS_FIELD(bool, suppress_nst),
        WS_FIELD(float, temperature),
        WS_FIELD(float, max_initial_ts),
        WS_FIELD(float, length_penalty),
        WS_FIELD(float, temperature_inc),
        WS_FIELD(float, entropy_thold),
        WS_FIELD(float, logprob_thold),
        WS_FIELD(float, no_speech_thold),
        WS_FIELD(int, greedy.best_of),
        WS_FIELD(int, beam_search.beam_size),
        WS_FIELD(float, beam_search.patience),
        WS_FIELD(bool, vad),
        WS_FIELD(const char *, vad_model_path),
        WS_FIELD(float, vad_params.threshold),
        WS_FIELD(int, vad_params.min_speech_duration_ms),
        WS_FIELD(int, vad_params.min_silence_duration_ms),
        WS_FIELD(float, vad_params.max_speech_duration_s),
        WS_FIELD(int, vad_params.speech_pad_ms),
        WS_FIELD(float, vad_params.samples_overlap),
    };
    return fields;
}

// The scalar fields of whisper_context_params, set once when the model loads.
const std::vector<Field<whisper_context_params>> & context_fields() {
    using P = whisper_context_params;
    static const std::vector<Field<P>> fields = {
        WS_FIELD(bool, use_gpu),
        WS_FIELD(bool, flash_attn),
        WS_FIELD(int, gpu_device),
        WS_FIELD(bool, dtw_token_timestamps),
        WS_FIELD(int, dtw_n_top),
    };
    return fields;
}

#undef WS_FIELD

// Set one field from a JSON value of the matching type; `strings` keeps the text of
// string fields alive, since whisper.cpp only keeps the pointer.
// Throws std::invalid_argument if the value has the wrong type.
template <class P>
void set_field(P & params, const Field<P> & field, const json & value,
               std::list<std::string> & strings) {
    const auto wrong = [&](const char * wanted) {
        return std::invalid_argument(std::string("parameter '") + field.name + "' wants " +
                                     wanted + ", got " + value.dump());
    };
    std::visit(
        [&](auto ref) {
            using T = std::remove_reference_t<decltype(ref(params))>;
            if constexpr (std::is_same_v<T, bool>) {
                if (!value.is_boolean()) throw wrong("a boolean");
                ref(params) = value.get<bool>();
            } else if constexpr (std::is_same_v<T, int>) {
                if (!value.is_number_integer()) throw wrong("an integer");
                ref(params) = value.get<int>();
            } else if constexpr (std::is_same_v<T, float>) {
                if (!value.is_number()) throw wrong("a number");
                ref(params) = value.get<float>();
            } else {
                if (value.is_null()) {
                    ref(params) = nullptr;
                } else if (value.is_string()) {
                    ref(params) = strings.emplace_back(value.get<std::string>()).c_str();
                } else {
                    throw wrong("a string or null");
                }
            }
        },
        field.ref);
}

// Set every key of `values` (a JSON object) on `params`, skipping the keys in `skip`.
// Throws std::invalid_argument on a key no field has, or a value of the wrong type.
template <class P>
void apply(P & params, const json & values, const std::vector<Field<P>> & fields,
           std::list<std::string> & strings, const std::vector<std::string> & skip = {}) {
    if (!values.is_object()) throw std::invalid_argument("parameters must be a JSON object");
    for (const auto & [key, value] : values.items()) {
        if (std::find(skip.begin(), skip.end(), key) != skip.end()) continue;
        const auto found = std::find_if(fields.begin(), fields.end(),
                                        [&](const Field<P> & f) { return key == f.name; });
        if (found == fields.end()) throw std::invalid_argument("unknown parameter '" + key + "'");
        set_field(params, *found, value, strings);
    }
}

// Every field of `params` as JSON: what was actually applied, defaults included.
template <class P>
json dump(P params, const std::vector<Field<P>> & fields) {
    json out = json::object();
    for (const Field<P> & field : fields) {
        std::visit(
            [&](auto ref) {
                const auto & v = ref(params);
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(v)>, const char *>) {
                    out[field.name] = v == nullptr ? json(nullptr) : json(v);
                } else {
                    out[field.name] = v;
                }
            },
            field.ref);
    }
    return out;
}

// whisper_full_params for one run: the defaults of the requested `strategy`
// ("greedy" unless given, or "beam"), then every other key of `values`. The one default
// changed is `language`: whisper.cpp's is "en", but in the protocol a missing language
// means the engine detects it, so it is "auto" unless `values` names one.
// Throws std::invalid_argument on a bad strategy, key or value.
whisper_full_params full_params(const json & values, std::list<std::string> & strings) {
    whisper_sampling_strategy strategy = WHISPER_SAMPLING_GREEDY;
    if (values.contains("strategy")) {
        const json & name = values.at("strategy");
        if (name == "beam") {
            strategy = WHISPER_SAMPLING_BEAM_SEARCH;
        } else if (name != "greedy") {
            throw std::invalid_argument("strategy must be \"greedy\" or \"beam\", got " +
                                        name.dump());
        }
    }
    whisper_full_params params = whisper_full_default_params(strategy);
    params.language = "auto";
    apply(params, values, full_fields(), strings, {"strategy"});
    return params;
}

// Part 2: the model, one run, and what the build is.

// Every segment of a finished run, with its tokens, as the protocol's `segments`.
// Token text is raw bytes: one token may hold half of a UTF-8 character, so whoever
// serializes this JSON must replace invalid bytes (the sidecar does).
json segments(whisper_context * ctx, whisper_state * state) {
    const whisper_token eot = whisper_token_eot(ctx);
    json out = json::array();
    const int n_segments = whisper_full_n_segments_from_state(state);
    for (int i = 0; i < n_segments; ++i) {
        json tokens = json::array();
        const int n_tokens = whisper_full_n_tokens_from_state(state, i);
        for (int j = 0; j < n_tokens; ++j) {
            const whisper_token_data data = whisper_full_get_token_data_from_state(state, i, j);
            tokens.push_back({
                {"text", whisper_full_get_token_text_from_state(ctx, state, i, j)},
                {"p", data.p},
                {"plog", data.plog},
                {"special", data.id >= eot},  // <|endoftext|>, timestamps, language tags
            });
        }
        out.push_back({
            // whisper.cpp counts time in 10 ms steps
            {"t0", static_cast<double>(whisper_full_get_segment_t0_from_state(state, i)) / 100.0},
            {"t1", static_cast<double>(whisper_full_get_segment_t1_from_state(state, i)) / 100.0},
            {"text", whisper_full_get_segment_text_from_state(state, i)},
            {"no_speech_prob", whisper_full_get_segment_no_speech_prob_from_state(state, i)},
            {"tokens", tokens},
        });
    }
    return out;
}

// Milliseconds from `start` to now, on the steady clock.
double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

// The ggml devices this build can run on ("CPU", "CUDA0", "Metal", ...).
json backends() {
    json out = json::array();
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        out.push_back(ggml_backend_dev_name(ggml_backend_dev_get(i)));
    }
    return out;
}

// CMake passes these from your checkout; a build without them says so.
#ifndef WS_WHISPER_COMMIT
#define WS_WHISPER_COMMIT "unknown"
#endif
#ifndef WS_BUILD_FLAGS
#define WS_BUILD_FLAGS ""
#endif

// The comma-separated build flags CMake passes ("GGML_CUDA=ON,GGML_NATIVE=ON").
json build_flags() {
    json out = json::array();
    std::string flags = WS_BUILD_FLAGS;
    for (std::size_t start = 0; start < flags.size();) {
        const std::size_t end = std::min(flags.find(',', start), flags.size());
        if (end > start) out.push_back(flags.substr(start, end - start));
        start = end + 1;
    }
    return out;
}

}  // namespace

WhisperModel::WhisperModel(const std::string & path, const json & ctx_params)
    : ctx_(nullptr), path_(path) {
    whisper_context_params params = whisper_context_default_params();
    std::list<std::string> strings;  // no string fields here, but apply() wants one
    if (!ctx_params.is_null()) apply(params, ctx_params, context_fields(), strings);
    ctx_ = whisper_init_from_file_with_params_no_state(path.c_str(), params);
    if (ctx_ == nullptr) throw std::runtime_error("whisper.cpp could not load " + path);
    ctx_params_ = dump(params, context_fields());
}

WhisperModel::~WhisperModel() {
    if (ctx_ != nullptr) whisper_free(ctx_);
}

json WhisperModel::run(const float * samples, std::size_t n_samples, const json & values) const {
    if (n_samples > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("too many samples for whisper.cpp: " + std::to_string(n_samples));
    }
    std::list<std::string> strings;  // keeps string parameters alive until the run ends
    const whisper_full_params params = full_params(values, strings);

    // A fresh state per run: a reused one carries the last clip's text into the next as a
    // prompt when no_context is false. Allocating it (backend, KV caches) is timed apart.
    const auto state_start = std::chrono::steady_clock::now();
    const std::unique_ptr<whisper_state, decltype(&whisper_free_state)> state(
        whisper_init_state(ctx_), &whisper_free_state);
    const double state_ms = ms_since(state_start);
    if (!state) throw std::runtime_error("whisper.cpp could not allocate a state");

    const auto start = std::chrono::steady_clock::now();
    const int status = whisper_full_with_state(ctx_, state.get(), params, samples,
                                               static_cast<int>(n_samples));
    const double engine_ms = ms_since(start);
    if (status != 0) {
        throw std::runtime_error("whisper_full_with_state failed: " + std::to_string(status));
    }

    json applied = dump(params, full_fields());
    applied["strategy"] = params.strategy == WHISPER_SAMPLING_BEAM_SEARCH ? "beam" : "greedy";
    const int language = whisper_full_lang_id_from_state(state.get());
    return {
        {"engine_ms", engine_ms},
        {"state_ms", state_ms},
        {"language", language >= 0 ? json(whisper_lang_str(language)) : json(nullptr)},
        {"params", applied},
        {"segments", segments(ctx_, state.get())},
    };
}

json WhisperModel::info() const {
    return {
        {"engine",
         {
             {"name", "whisper.cpp"},
             {"version", whisper_version()},
             {"commit", WS_WHISPER_COMMIT},
             {"build_flags", build_flags()},
             {"system_info", whisper_print_system_info()},
             {"backends", backends()},
         }},
        {"binding", nullptr},
        {"model", {{"path", path_}}},
        {"ctx_params", ctx_params_},
    };
}

}  // namespace paribus
