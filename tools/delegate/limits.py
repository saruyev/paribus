"""Failure wording that tells "out of quota" and "not signed in" apart from other failures.

The CLIs document no quota errors, so the patterns live in `limits.toml` and grow with real
failures instead of being hard-coded.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LIMITS_PATH = Path(__file__).with_name("limits.toml")


@dataclass(frozen=True)
class Limits:
    """Compiled failure patterns, global and per backend.

    Attributes:
        quota: Patterns meaning the account ran out of quota or hit a rate limit.
        auth: Patterns meaning the CLI is not signed in or the key is bad.
        quota_by_backend: Extra quota patterns keyed by backend name.
        auth_by_backend: Extra auth patterns keyed by backend name.
    """

    quota: tuple[re.Pattern[str], ...]
    auth: tuple[re.Pattern[str], ...]
    quota_by_backend: dict[str, tuple[re.Pattern[str], ...]]
    auth_by_backend: dict[str, tuple[re.Pattern[str], ...]]

    def is_quota(self, backend: str, text: str) -> bool:
        """Return True if `text` matches a quota pattern for this backend."""
        patterns = self.quota + self.quota_by_backend.get(backend, ())
        return any(p.search(text) for p in patterns)

    def is_auth(self, backend: str, text: str) -> bool:
        """Return True if `text` matches an auth pattern for this backend."""
        patterns = self.auth + self.auth_by_backend.get(backend, ())
        return any(p.search(text) for p in patterns)


def _compile(values: object) -> tuple[re.Pattern[str], ...]:
    """Compile a list of regex strings case-insensitively; anything else is an error."""
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError("limits patterns must be a list of strings")
    return tuple(re.compile(v, re.IGNORECASE) for v in values)


def load_limits(path: Path = DEFAULT_LIMITS_PATH) -> Limits:
    """Read the pattern file.

    Args:
        path: TOML file with `quota`, `auth` and optional `[backend.<name>]` tables.

    Returns:
        The compiled patterns.

    Raises:
        ValueError: If a pattern list is not a list of strings.
    """
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    per_backend = data.get("backend", {})
    return Limits(
        quota=_compile(data.get("quota", [])),
        auth=_compile(data.get("auth", [])),
        quota_by_backend={n: _compile(t.get("quota", [])) for n, t in per_backend.items()},
        auth_by_backend={n: _compile(t.get("auth", [])) for n, t in per_backend.items()},
    )
