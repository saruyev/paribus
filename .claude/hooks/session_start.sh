#!/usr/bin/env bash
# SessionStart hook: brings the venv in line with uv.lock before Claude starts working.
#
# --frozen    install exactly the lock, never re-resolve it;
# --all-groups dev tools (ruff, mypy, pytest, pre-commit);
# --inexact   keep what is installed beyond that, so the extras a machine chose
#             (torch builds, ASR runtimes) are not removed.
#
# A failure never blocks the session: cloud containers cannot reach the PyTorch index or
# Hugging Face, so the sync can fail there. stdout goes into Claude's context, so the
# hook says so in a few lines and moves on.

cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0

if ! output=$(uv sync --frozen --all-groups --inexact 2>&1); then
    echo "uv sync failed; the venv may be stale. Last lines:"
    echo "$output" | tail -n 5
fi
exit 0
