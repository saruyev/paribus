// A stand-in for libwhisper, so the sidecar's protocol can be tested with no model,
// no GPU and no whisper.cpp build: only whisper.h from a checkout is needed.
//
// It answers like a tiny model would: one segment over the whole input, in Chinese, with
// a special token and a token holding half a UTF-8 character (as real zh/ja tokens can).
// Fails on purpose where a test needs it: loading the model path "bad".

#include <cstring>

#include "ggml-backend.h"
#include "whisper.h"

struct whisper_context {
    int unused;
};

// What a run leaves behind: how many samples it saw.
struct whisper_state {
    int n_samples;
};

namespace {
whisper_context the_context;
}

extern "C" {

whisper_full_params whisper_full_default_params(enum whisper_sampling_strategy strategy) {
    whisper_full_params params;
    std::memset(&params, 0, sizeof params);
    params.strategy = strategy;
    params.no_context = true;
    params.language = "en";  // whisper.cpp's own default
    params.greedy.best_of = 5;
    params.beam_search.beam_size = strategy == WHISPER_SAMPLING_BEAM_SEARCH ? 5 : -1;
    return params;
}

whisper_context_params whisper_context_default_params() {
    whisper_context_params params;
    std::memset(&params, 0, sizeof params);
    params.use_gpu = true;
    return params;
}

whisper_context * whisper_init_from_file_with_params_no_state(const char * path,
                                                              whisper_context_params) {
    return std::strcmp(path, "bad") == 0 ? nullptr : &the_context;
}

void whisper_free(whisper_context *) {}

whisper_state * whisper_init_state(whisper_context *) { return new whisper_state{0}; }

void whisper_free_state(whisper_state * state) { delete state; }

int whisper_full_with_state(whisper_context *, whisper_state * state, whisper_full_params,
                            const float *, int n_samples) {
    state->n_samples = n_samples;
    return 0;
}

int whisper_full_lang_id_from_state(whisper_state *) { return 1; }

const char * whisper_lang_str(int id) {
    static const char * names[] = {"en", "zh", "de"};
    return names[id];
}

int whisper_lang_max_id() { return 2; }

whisper_token whisper_token_eot(whisper_context *) { return 50257; }

int whisper_full_n_segments_from_state(whisper_state * state) {
    return state->n_samples > 0 ? 1 : 0;
}

int whisper_full_n_tokens_from_state(whisper_state *, int) { return 2; }

whisper_token_data whisper_full_get_token_data_from_state(whisper_state *, int, int token) {
    whisper_token_data data{};
    data.id = token == 0 ? 50300 : 10;  // the first one is special (above eot)
    data.p = 0.9f;
    data.plog = -0.1f;
    return data;
}

const char * whisper_full_get_token_text_from_state(whisper_context *, whisper_state *, int,
                                                    int token) {
    return token == 0 ? "[_TT_]" : "\xe4\xbd";  // the second: half of a character
}

int64_t whisper_full_get_segment_t0_from_state(whisper_state *, int) { return 0; }

int64_t whisper_full_get_segment_t1_from_state(whisper_state * state, int) {
    return state->n_samples / 160;  // 10 ms steps at 16 kHz
}

const char * whisper_full_get_segment_text_from_state(whisper_state *, int) { return " 你好"; }

float whisper_full_get_segment_no_speech_prob_from_state(whisper_state *, int) { return 0.02f; }

const char * whisper_version() { return "0.0.0-stub"; }

const char * whisper_print_system_info() { return "STUB = 1"; }

size_t ggml_backend_dev_count() { return 1; }

ggml_backend_dev_t ggml_backend_dev_get(size_t) { return nullptr; }

const char * ggml_backend_dev_name(ggml_backend_dev_t) { return "CPU"; }

}  // extern "C"
