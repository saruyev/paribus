"""Tests for `tools.delegate.spec`: front matter, path rules and required sections."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.delegate.spec import REQUIRED_SECTIONS, SpecError, load_spec

TEMPLATE = Path(__file__).parents[4] / "tools" / "delegate" / "spec_template.md"


def _write(tmp_path: Path, front: str, sections: tuple[str, ...] = REQUIRED_SECTIONS) -> Path:
    """Write a spec with the given front matter body and `# <name>` sections."""
    body = "\n".join(f"# {name}\n\ntext\n" for name in sections)
    path = tmp_path / "spec.md"
    path.write_text(f"---\n{front}\n---\n\n{body}", encoding="utf-8")
    return path


def test_template_is_a_valid_spec() -> None:
    """The shipped template loads, so it cannot drift from the validator."""
    spec = load_spec(TEMPLATE)
    assert spec.task_id == "replace-with-a-short-slug"
    assert spec.acceptance == ("make lint typecheck test",)


def test_defaults_and_fields(tmp_path: Path) -> None:
    """Acceptance defaults when omitted; allowed paths keep their order."""
    spec = load_spec(_write(tmp_path, "task_id: t-1\nallowed_paths: [a.py, b/]"))
    assert spec.allowed_paths == ("a.py", "b/")
    assert spec.acceptance == ("make lint typecheck test",)
    assert spec.body.startswith("# Goal")


def test_setup_is_optional_and_validated(tmp_path: Path) -> None:
    """`setup` is empty when omitted, a tuple of commands when given, and never an empty list."""
    base = "task_id: t-1\nallowed_paths: [a.py]"
    assert load_spec(_write(tmp_path, base)).setup == ()
    given = load_spec(_write(tmp_path, f"{base}\nsetup: [uv sync, uv run true]"))
    assert given.setup == ("uv sync", "uv run true")
    with pytest.raises(SpecError, match="setup"):
        load_spec(_write(tmp_path, f"{base}\nsetup: []"))


@pytest.mark.parametrize(
    "front",
    [
        "task_id: Bad_Id\nallowed_paths: [a.py]",
        "allowed_paths: [a.py]",
        "task_id: ok\nallowed_paths: []",
        "task_id: ok\nallowed_paths: [/etc/passwd]",
        "task_id: ok\nallowed_paths: [../x.py]",
        "task_id: ok\nallowed_paths: ['src/*.py']",
        "task_id: ok\nallowed_paths: [a.py]\nacceptance: make",
    ],
)
def test_bad_front_matter(tmp_path: Path, front: str) -> None:
    """Each malformed front matter is rejected with a SpecError."""
    with pytest.raises(SpecError):
        load_spec(_write(tmp_path, front))


def test_missing_section(tmp_path: Path) -> None:
    """A spec without a required section names the missing one."""
    path = _write(tmp_path, "task_id: ok\nallowed_paths: [a.py]", REQUIRED_SECTIONS[:-1])
    with pytest.raises(SpecError, match="Acceptance"):
        load_spec(path)


def test_no_front_matter(tmp_path: Path) -> None:
    """A file that does not start with '---' is rejected."""
    path = tmp_path / "spec.md"
    path.write_text("# Goal\n", encoding="utf-8")
    with pytest.raises(SpecError, match="front matter"):
        load_spec(path)
