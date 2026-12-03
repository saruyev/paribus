"""Load and validate a delegation spec: a Markdown file with a YAML front matter.

The front matter is the machine-readable part (task id, allowed paths, setup and acceptance
commands); the body is the prompt handed to the coding CLI. The runner appends the acceptance
commands to the prompt itself, because the agent never sees the front matter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

DEFAULT_ACCEPTANCE = ("make lint typecheck test",)
REQUIRED_SECTIONS = (
    "Goal",
    "Files",
    "Signatures",
    "Behavior",
    "Tests",
    "Constraints",
    "Acceptance",
)
_TASK_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


class SpecError(ValueError):
    """A spec file is malformed; the message says what to fix."""


@dataclass(frozen=True)
class Spec:
    """A validated delegation spec.

    Attributes:
        task_id: Slug naming the task and its log folder.
        allowed_paths: Repository-relative files or directories the agent may change.
        acceptance: Commands the runner runs after a backend finished, and the agent is told to
            make pass.
        body: Markdown prompt given to the coding CLI.
        path: File the spec was loaded from.
        setup: Commands run in the worktree before the first backend, such as an environment
            sync; empty by default so a run does not download anything it does not need.
    """

    task_id: str
    allowed_paths: tuple[str, ...]
    acceptance: tuple[str, ...]
    body: str
    path: Path
    setup: tuple[str, ...] = ()


def load_spec(path: Path) -> Spec:
    """Read a spec file and check its front matter and sections.

    Args:
        path: Markdown spec file.

    Returns:
        The validated spec.

    Raises:
        SpecError: If the front matter is missing or invalid, a path escapes the repository,
            or a required section is absent.
    """
    match = _FRONT_MATTER.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise SpecError(f"{path}: expected a YAML front matter between '---' lines")
    meta = yaml.safe_load(match.group(1))
    if not isinstance(meta, dict):
        raise SpecError(f"{path}: front matter must be a mapping")
    body = match.group(2).strip()
    _check_sections(path, body)
    return Spec(
        task_id=_task_id(path, meta.get("task_id")),
        allowed_paths=_allowed_paths(path, meta.get("allowed_paths")),
        acceptance=_string_list(path, "acceptance", meta.get("acceptance", DEFAULT_ACCEPTANCE)),
        body=body,
        path=path,
        setup=_optional_commands(path, "setup", meta.get("setup")),
    )


def _task_id(path: Path, value: object) -> str:
    """Return `value` if it is a valid slug, else raise `SpecError`."""
    if not isinstance(value, str) or _TASK_ID.fullmatch(value) is None:
        raise SpecError(f"{path}: task_id must be a lowercase slug like 'my-task', got {value!r}")
    return value


def _string_list(path: Path, key: str, value: object) -> tuple[str, ...]:
    """Return a non-empty list of strings from the front matter as a tuple."""
    if (
        not isinstance(value, list | tuple)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise SpecError(f"{path}: {key} must be a non-empty list of strings")
    return tuple(value)


def _optional_commands(path: Path, key: str, value: object) -> tuple[str, ...]:
    """Return a front-matter command list, empty when the key is absent."""
    return () if value is None else _string_list(path, key, value)


def _allowed_paths(path: Path, value: object) -> tuple[str, ...]:
    """Validate `allowed_paths`: relative, inside the repository, no globs."""
    paths = _string_list(path, "allowed_paths", value)
    for item in paths:
        parsed = PurePosixPath(item)
        if parsed.is_absolute() or ".." in parsed.parts or any(c in item for c in "*?["):
            raise SpecError(f"{path}: allowed path {item!r} must be a plain repo-relative path")
    return paths


def _check_sections(path: Path, body: str) -> None:
    """Require every top-level section of the template to be present in `body`."""
    present = set(re.findall(r"^# (.+?)\s*$", body, flags=re.MULTILINE))
    missing = [name for name in REQUIRED_SECTIONS if name not in present]
    if missing:
        raise SpecError(f"{path}: missing sections: {', '.join(missing)}")
