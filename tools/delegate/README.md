# delegate

Hand an approved plan to an external coding CLI (Junie, then Codex, agy, Copilot) and review the
result. A Claude thread writes the spec, you say "запускай", the runner does the rest.

```
cp tools/delegate/spec_template.md ~/.cache/paribus/specs/<task>.md   # fill it in
uv run python -m tools.delegate run ~/.cache/paribus/specs/<task>.md [--only junie,codex]
```

Output in `~/.cache/paribus/delegate/<task_id>/`: `worktree/` (a detached git worktree, your
tree is never touched), `<backend>.log`, `changes.patch`, `report.md`, and `setup.log` / `acceptance.log` when the spec has
them. Apply with
`git apply changes.patch` after reading it; nothing is ever committed for you. Remove the run with
`git worktree remove --force <worktree>` before reusing a task id.

- **Chain.** Backends are tried in order. `quota`, `auth`, `timeout` and `failed` pass the task on:
  the next CLI gets the same spec plus a note to continue from the partial work in the worktree.
  The first `ok` ends the run. A green agent with a red `make` is not a failure here: review it.
- **Setup and acceptance.** The agent never sees the front matter, so the runner appends the
  `acceptance` commands to the prompt, and after a backend finished runs them itself (no shell,
  environment cut to `PATH`, `HOME` and the like, no keys): the results are in `report.md` and
  `acceptance.log`. Nothing is shown there when no backend finished: "not run" is not "passed". An
  optional `setup` list runs in the worktree before the first backend (for example
  `uv sync --frozen --all-extras --all-groups`, since a fresh worktree has no optional extras);
  a failing setup stops the run, and it may only change gitignored files.
- **Guards.** After every attempt: HEAD must not move, no branch, and every changed file must be in
  the spec's `allowed_paths`. A violation stops the chain and marks the report RED.
- **Local models.** `local.py` registers `ollama-<m>` (Claude Code via `ollama launch claude`) and
  `opencode-<m>` (opencode) for `qwen3-coder`, `gpt-oss` and `qwen3`. Free, so never in the
  default chain: use `--only opencode-qwen3-coder`. The Ollama server needs a 64k context
  (`OLLAMA_CONTEXT_LENGTH=65536`; `brew services restart` regenerates the plist and drops the
  setting). opencode finds Ollama itself, runs with `--auto` and has no deny rules: the guards
  are the safety net. On the Mac, Claude Code + qwen3-coder printed tool calls as text and
  wrote nothing; opencode + qwen3-coder wrote a file. `--rev <commit>` starts the worktree from
  an older commit to replay a finished task.
- **Quota wording** lives in `limits.toml`; the vendors document none, so add the real text there
  after the first failures.
- **Risk.** Inside one attempt the agent acts without step-by-step confirmation. Safety is the
  separate worktree, the CLI's own sandbox flags where they exist (Junie has none), the guards and
  your review of the diff. It is not isolation: an agent can still read your home directory.
  Only the CLI's own credentials are passed in its environment, never the Anthropic key.
