// paribus whisper shim: a resident whisper.cpp model, the core behind ws-sidecar.
//
// Built against YOUR whisper.cpp checkout with YOUR flags (-DGGML_CUDA=1, Metal, BLAS),
// so the bench measures the whisper.cpp you deploy. JSON comes from nlohmann/json, which
// that checkout already ships as examples/json.hpp: no dependency of our own.
//
// The model is loaded once; every run gets its own whisper_state, so runs on one model
// may go in parallel (one per worker thread of the sidecar).
#pragma once

#include <cstddef>
#include <string>

#include "json.hpp"

struct whisper_context;

namespace paribus {

using json = nlohmann::json;

// A ggml Whisper model in memory, without state (whisper_init_..._no_state).
class WhisperModel {
public:
    // Load the model once. `ctx_params` set fields of whisper_context_default_params()
    // by their C names (use_gpu, flash_attn, gpu_device, ...).
    // Throws std::invalid_argument on an unknown key or a bad value,
    // std::runtime_error if whisper.cpp cannot load the file.
    WhisperModel(const std::string & path, const json & ctx_params);
    ~WhisperModel();  // whisper_free

    WhisperModel(const WhisperModel &) = delete;
    WhisperModel & operator=(const WhisperModel &) = delete;

    // Transcribe one channel of mono 16 kHz PCM with a fresh whisper_state.
    // `params` set fields of whisper_full_default_params(strategy) by their C names;
    // `strategy` is "greedy" (default) or "beam". Each run starts from the defaults.
    // Returns the `run` response of the sidecar protocol, without `id` and `ok`:
    // engine_ms, state_ms (allocating the state, timed apart), language, params (all
    // applied), segments with tokens.
    // Throws std::invalid_argument on an unknown key or a bad value,
    // std::runtime_error if whisper_full_with_state fails.
    json run(const float * samples, std::size_t n_samples, const json & params) const;

    // The `engine`, `binding`, `model` and `ctx_params` parts of the `hello` response.
    json info() const;

private:
    whisper_context * ctx_;
    std::string path_;
    json ctx_params_;  // as applied, defaults included
};

}  // namespace paribus
