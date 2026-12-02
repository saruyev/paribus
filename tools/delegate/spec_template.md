---
task_id: replace-with-a-short-slug      # lowercase letters, digits and dashes; names the log folder
allowed_paths:                          # the only paths the agent may create or change
  - src/paribus/example.py
  - tests/unit/paribus/test_example.py
acceptance:                             # optional; default is the line below
  - make lint typecheck test
---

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

The commands in `acceptance` pass. If they cannot be made to pass, stop and say why.
