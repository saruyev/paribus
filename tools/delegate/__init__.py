"""Hand an approved implementation plan to an external coding CLI and collect the result.

A Claude thread writes a spec (see `spec_template.md`), the runner offers it to a chain of CLIs
(Junie, Codex, agy, Copilot) in one shared git worktree and stops at the first that finishes.
Nothing is committed: the output is an uncommitted diff plus logs, reviewed by a human.
"""
