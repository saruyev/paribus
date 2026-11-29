# whisper.cpp sidecar

`ws-sidecar` holds one whisper.cpp model in memory and answers paribus over
stdin/stdout ([sidecar protocol](../../docs/sidecar-protocol.md)). You build it from
**your** whisper.cpp checkout with **your** flags, so the bench measures the
whisper.cpp you deploy: same commit, same backend, same build options. No binaries are
shipped.

- The model loads once. Every request gets a fresh `whisper_state`, so one clip's text
  never becomes the next clip's prompt; allocating it is reported apart (`state_ms`).
- `--workers N` runs N requests in parallel on the one model.
- Every `whisper_full_params` field is settable by its C name and echoed back with the
  defaults it ran with.
- `hello` reports `whisper_version()`, the checkout's commit (`-dirty` with local
  changes), the GGML/WHISPER switches that are on, `whisper_print_system_info()` and
  the ggml devices.

Needs whisper.cpp v1.9.6 or newer, CMake 3.20+ and a C++20 compiler. An older checkout
fails to compile instead of running with settings it does not have.

## Build

Get whisper.cpp at the commit you run in production, then build with the flags you use
there.

**macOS (Metal is on by default):**

```sh
git clone https://github.com/ggml-org/whisper.cpp ~/src/whisper.cpp
make whisper-sidecar WHISPER_CPP_DIR=~/src/whisper.cpp
```

**Linux with an NVIDIA GPU** (CUDA toolkit installed):

```sh
make whisper-sidecar WHISPER_CPP_DIR=~/src/whisper.cpp CMAKE_ARGS="-DGGML_CUDA=ON"
```

**Windows with an NVIDIA GPU** (Visual Studio 2022 with C++, CUDA toolkit, CMake), from
a Developer PowerShell:

```powershell
cmake -S native\whisper_shim -B build\whisper-sidecar -DWHISPER_CPP_DIR=C:\src\whisper.cpp `
      -DGGML_CUDA=ON
cmake --build build\whisper-sidecar --config Release
```

Native Windows and WSL2 on the same GPU are different runtimes (driver path,
scheduler); build and report them separately.

The binary is `build/whisper-sidecar/ws-sidecar` (`...\Release\ws-sidecar.exe` on
Windows).

## Models

ggml files from <https://huggingface.co/ggerganov/whisper.cpp>: quantization is the file
you choose (`ggml-large-v3-turbo.bin`, `-q8_0`, `-q5_0`).

## Run by hand

```sh
build/whisper-sidecar/ws-sidecar --model ~/models/ggml-large-v3-turbo-q5_0.bin \
    --workers 2 --ctx-params '{"use_gpu": true, "flash_attn": true}'
```

It waits for frames on stdin; paribus normally starts it for you from `command` in the
grid.

## Tests

`tests/integration/test_whisper_sidecar.py` builds the sidecar against a stub libwhisper
(`tests/stub_whisper.cpp`) and checks the protocol: no model, GPU or whisper.cpp build
needed, only a checkout for the headers:

```sh
WHISPER_CPP_DIR=~/src/whisper.cpp uv run pytest tests/integration/test_whisper_sidecar.py
```
