.PHONY: setup lint format typecheck test test-integration testsets bench-vad bench-tagger bench-tagger-classes bench-lid bench-asr features measure portrait signals recovery whisper-sidecar sidecar-check demo report clean

setup:
	uv sync --frozen --all-extras --no-extra cu132 --all-groups && uv run pre-commit install

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff format . && uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest tests/unit

# Integration tests that need no models, network, GPU or native build; CI runs these.
test-integration:
	uv run pytest tests/integration -m "not heavy"

# The whisper.cpp sidecar, built from your checkout with your flags, e.g.
# `make whisper-sidecar WHISPER_CPP_DIR=~/src/whisper.cpp CMAKE_ARGS="-DGGML_CUDA=ON"`.
WHISPER_CPP_DIR ?=
CMAKE_ARGS ?=
SIDECAR_BUILD ?= build/whisper-sidecar

whisper-sidecar:
	cmake -S native/whisper_shim -B $(SIDECAR_BUILD) -DWHISPER_CPP_DIR=$(WHISPER_CPP_DIR) \
		-DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
	cmake --build $(SIDECAR_BUILD) --config Release

# Does a sidecar speak the protocol? e.g.
# `make sidecar-check SIDECAR="build/whisper-sidecar/ws-sidecar --model ggml-tiny.bin"`.
SIDECAR ?=

sidecar-check:
	uv run python -m bench.sidecar_check -- $(SIDECAR)

# Built test sets and benchmark results live outside the repo; override on the command line,
# e.g. `make testsets FORCE=1` to rebuild, or `make bench-vad GRID=my-grid.yaml`.
DATA ?= $(HOME)/.cache/paribus
RECIPES ?= testsets/recipes/t0-components.yaml testsets/recipes/t0-long.yaml testsets/recipes/t0-stereo.yaml testsets/recipes/t0-lid.yaml testsets/recipes/t3-population.yaml
SETS ?= t0-components t0-long t0-stereo
GRID ?= bench/grids/vad-t0.yaml
TAGGER_GRID ?= bench/grids/tagger-t0.yaml
LID_SETS ?= t0-lid
LID_GRID ?= bench/grids/lid-t0.yaml
ASR_SETS ?= t0-lid t0-components t0-long
ASR_GRID ?= bench/grids/asr-t0.yaml
FEATURES_SET ?= t3-population
FEATURES ?= config/features/default.yaml
FEATURES_ASR ?= bench/grids/features-asr-cpu.yaml
SIGNALS ?= config/signals/default.yaml
FORCE ?=

testsets:
	for recipe in $(RECIPES); do \
		uv run python -m testsets.build $$recipe --out $(DATA)/testsets $(if $(FORCE),--force) || exit 1; \
	done

bench-vad:
	uv run python -m bench.vad $(foreach set,$(SETS),--manifest $(DATA)/testsets/$(set)/manifest.jsonl) \
		--grid $(GRID) --out $(DATA)/bench/$(basename $(notdir $(GRID)))

bench-tagger:
	uv run python -m bench.tagger $(foreach set,$(SETS),--manifest $(DATA)/testsets/$(set)/manifest.jsonl) \
		--grid $(TAGGER_GRID) --out $(DATA)/bench/$(basename $(notdir $(TAGGER_GRID)))

bench-tagger-classes:
	uv run python -m bench.tagger_classes $(foreach set,$(SETS),--manifest $(DATA)/testsets/$(set)/manifest.jsonl) \
		--grid $(TAGGER_GRID) --out $(DATA)/bench/$(basename $(notdir $(TAGGER_GRID)))-classes

bench-lid:
	uv run python -m bench.lid $(foreach set,$(LID_SETS),--manifest $(DATA)/testsets/$(set)/manifest.jsonl) \
		--grid $(LID_GRID) --out $(DATA)/bench/$(basename $(notdir $(LID_GRID)))

bench-asr:
	uv run python -m bench.asr $(foreach set,$(ASR_SETS),--manifest $(DATA)/testsets/$(set)/manifest.jsonl) \
		--grid $(ASR_GRID) --out $(DATA)/bench/$(basename $(notdir $(ASR_GRID)))

# Feature packs over one built set, transcripts from FEATURES_ASR (stored in the cache);
# run it twice to see what a re-run costs.
features:
	uv run python -m bench.features --manifest $(DATA)/testsets/$(FEATURES_SET)/manifest.jsonl \
		--features $(FEATURES) --pipeline $(FEATURES_ASR) --out $(DATA)/bench/features-$(FEATURES_SET)

# Speed and throughput of one pipeline on one built set (the GPU machine; needs `--extra cu132`
# for a CUDA run). MEASURE_WORKERS turns on the load levels.
MEASURE_SET ?= t0-long
MEASURE_PIPELINE ?= bench/grids/measure-whisper-turbo-cuda.yaml
MEASURE_WORKERS ?=
measure:
	uv run python -m bench.measure --manifest $(DATA)/testsets/$(MEASURE_SET)/manifest.jsonl \
		--pipeline $(MEASURE_PIPELINE) --stratum condition $(if $(MEASURE_WORKERS),--workers $(MEASURE_WORKERS)) \
		--out $(DATA)/bench/measure-$(MEASURE_SET)

# Which input features say something and which repeat each other, from a features run.
PORTRAIT_LABEL ?=
PORTRAIT_STRATUM ?= condition
portrait:
	uv run python -m bench.portrait --manifest $(DATA)/testsets/$(FEATURES_SET)/manifest.jsonl \
		--features $(FEATURES) --features-jsonl $(DATA)/bench/features-$(FEATURES_SET)/features.jsonl \
		--stratum $(PORTRAIT_STRATUM) $(if $(PORTRAIT_LABEL),--label $(PORTRAIT_LABEL)) \
		--out $(DATA)/bench/portrait-$(FEATURES_SET)

# Rung-1 signals against gold on the same set and pipeline; features come from the cache.
signals:
	uv run python -m bench.signals --manifest $(DATA)/testsets/$(FEATURES_SET)/manifest.jsonl \
		--features $(FEATURES) --signals $(SIGNALS) --pipeline $(FEATURES_ASR) \
		--out $(DATA)/bench/signals-$(FEATURES_SET)-$(basename $(notdir $(FEATURES_ASR)))

# No-agent slice search scored against the injected conditions; features and transcripts
# come from the cache.
recovery:
	uv run python -m bench.recovery --manifest $(DATA)/testsets/$(FEATURES_SET)/manifest.jsonl \
		--features $(FEATURES) --signals $(SIGNALS) --pipeline $(FEATURES_ASR) \
		--out $(DATA)/bench/recovery-$(FEATURES_SET)-$(basename $(notdir $(FEATURES_ASR)))

demo:
	uv run paribus demo

report:
	uv run --extra report paribus report

clean:
	rm -rf .mypy_cache .pytest_cache .ruff_cache htmlcov .coverage
