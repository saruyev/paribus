# CLAUDE.md

paribus is an agent that helps pick a budget-fitting combination of models, runtimes and
parameters for an ASR pipeline (accuracy against latency and cost), and finds the faulty part
when a symptom (hallucinations, cost, slow slices) shows up, proving each change with a
controlled experiment.
The design and its decisions live in [docs/architecture.md](docs/architecture.md): read the
section you touch before changing code. Rules below either point there or are not in it.

## How we work

- **Plan before code.** Before any non-trivial change, propose the design (modules, functions,
  signatures, approach) and wait for an explicit "ok". Announcing "I'm writing X" is not approval.
- **Small, reviewable steps.** One concern per step, no 200-line functions; explain what each
  piece does and why. Slower is fine.
- **Runs need a literal go.** Builds, benchmarks and anything run on the owner's machine start
  only after the word "запускай". Approving a plan or a grid is not a go.
- **No auto mode** in Claude Code sessions, Remote Control included.
- Stay in the task's scope. Anything else found on the way becomes a new task, not a detour.
- Code, docstrings, docs and commit messages in English.

## Code style

- **Docstrings on every module, package, class, method and function**, tests and private
  helpers included (Google style), so the code answers its own questions. Ruff `D` (pydocstyle,
  google convention; only `vendor/` is exempt) checks the form on public code; it skips `_private`
  and nested functions, so those are on you, and the meaning is checked in review.
- **At most 5 arguments** per function (ruff `PLR0913`; only `vendor/` is exempt). Parameters
  that travel together go into a small dataclass; reuse existing types (`Clip`, `AudioData`, ...)
  instead of repeating their fields.
- **Extend through registries and plugins** (architecture §5.2). A user never edits a paribus
  module to customize it; built-ins register the same way.
- mypy strict, ruff (line length 100). Run `make lint typecheck test` before saying it is done.

## Domain rules (details in architecture.md)

- **Audio contract** (§5.1): nobody changes audio silently; only a pre-processing module the
  user switched on does. A module resamples the copy it got to its own rate, never downmixes,
  answers per channel; analysis modules beside the chain read the original.
- **Runtime is a dimension** (§10.1): grid = model × runtime × settings, every knob a typed
  field plus `options` passthrough. No Mac-only runtimes, no wrapper that adds latency or
  changes a runtime's build or defaults.
- **Failures and language are results** (§10.2): a model that fails or writes garbage in
  `auto` is recorded and measured, never skipped or excused.
- **Evidence** (§1, "What counts as evidence"): real data decides; synthetic sets measure
  sensitivity only; sample, verify and report per stratum.
- **Dependencies** (§15): one extra per component and per ASR runtime, torch build chosen by
  mutually exclusive extras, conflicting engines (NeMo) in a sidecar with their own lock.
- **Public only**: public models, libraries and datasets, each with its license recorded.
  No code, data, thresholds or algorithms from any proprietary source.

## Tests

- Layout mirrors the source: `tests/unit/<package>/test_<file>.py` for `src/<package>/<file>.py`
  (and `testsets/`, `bench/`, `sidecars/`); `tests/integration/` for anything wider.
- CI runs every integration test except those marked `heavy` (models, network, a GPU or a
  native build); mark a test `heavy` when it needs one of those.
- `filterwarnings = error`: a new warning fails the suite. Fix it or ignore it narrowly in
  `pyproject.toml` with a comment saying why.
- Unit tests never touch the network or the Anthropic API.

## Commands

- `make setup` once, then `make lint`, `make typecheck`, `make test`, `make format`.
- uv only: `uv sync`, `uv add`, `uv run`. Never `pip install`.
- Benchmarks and test sets: see `Makefile` and [bench/README.md](bench/README.md); data lives
  in `~/.cache/paribus`, never in the repo.

## Git

- Branches `<type>/<what-we-do>` (`feat/asr-benchmark`, `chore/claude-code-setup`), never
  auto-generated names. Never push to `main`; every change lands through a PR.
- Commit messages `<type>(<scope>): <what>`, as in `git log`.
- On the owner's Mac commit with `uv run git commit`: the pre-commit hooks live in the venv.

## Environment

- Cloud sessions cannot reach Hugging Face or download.pytorch.org: model downloads,
  `uv lock` and heavy builds run on the owner's Mac through Remote Control.
- The Anthropic API key exists only in the Mac's keychain. Never read it, print it, copy it
  into the cloud, a file, a log or a cassette.
- `.claude/hooks/` guards Bash commands, runs ruff on every edited Python file and syncs the
  environment at session start.
