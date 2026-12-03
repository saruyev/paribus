---
task_id: replace-with-a-short-slug      # lowercase letters, digits and dashes; names the log folder
allowed_paths:                          # the only paths the agent may create or change
  - src/paribus/example.py
  - tests/unit/paribus/test_example.py
acceptance:                             # optional; default is the line below
  - make lint typecheck test
# setup:                                # optional; run in the worktree before the agent starts,
#   - uv sync --frozen --all-extras --all-groups   # e.g. the extras acceptance needs; only
                                        # gitignored files may change (the guards check)
---

<!-- Delete this comment. The body below is the prompt: the front matter is NOT shown to the agent. Section titles
must be exactly Goal, Files, Signatures, Behavior, Tests, Constraints and Acceptance (the loader
rejects "Behavior of x"). The runner appends the acceptance commands to the prompt, runs them
itself after the agent stops and reports the real results, so write narrow commands that can pass
in a worktree without optional extras, or add a `setup` that installs them. -->

# Goal

One paragraph: what changes and why. Link the architecture section it implements.

# Files

- `src/paribus/example.py` (create): what lives here.
- `tests/unit/paribus/test_example.py` (create): what it covers.

# Signatures

Exact signatures, each with its final Google-style docstring, so the agent only fills bodies.

```python
def example(value: int) -> int:
    """Double the value.

    Args:
        value: Number to double.

    Returns:
        The doubled number.
    """
```

# Behavior

Rules, edge cases and error handling, as a list. Say what must NOT happen.

# Tests

Which cases the tests cover. Unit tests never touch the network or the Anthropic API.

# Constraints

- Google docstrings on every module, class, function and test, private helpers included.
- At most 5 arguments per function; group parameters into small dataclasses.
- mypy strict, ruff, line length 100. Code, docstrings and comments in English.
- Do not run git commit, git push, git checkout, git reset or change branches.
- Touch only the files in `allowed_paths`. Anything else you notice is reported, not fixed.
- Do not read or print secrets, keys or environment variables.

# Acceptance

The commands listed in the front matter's `acceptance` pass; the runner appends them to this prompt
and runs them itself. If they cannot be made to pass, stop and say why.
