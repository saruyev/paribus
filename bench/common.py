"""What every component benchmark does the same way: records, labels, run info.

The VAD and tagger benchmarks differ in what they run and how they score it; reading a
test set, keeping labels unique and recording what was run are the same, and live
here. Plugins are imported with `paribus.engine.plugins`, as paribus itself does.
"""

import csv
import platform
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from paribus.engine.data import build_source
from paribus.engine.types import SampleRecord


def read_records(manifest: Path) -> Iterator[SampleRecord]:
    """Yield every record of a built test set, as paribus reads any manifest."""
    source = build_source({"type": "manifest", "path": manifest, "license": "see sources.json"})
    yield from source.records()


def repeated(labels: Sequence[str]) -> list[str]:
    """Return the labels that occur more than once, sorted: their rows would merge."""
    return sorted({label for label in labels if labels.count(label) > 1})


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write rows as CSV; a value missing for lack of data is an empty cell."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["set"])
        writer.writeheader()
        writer.writerows(rows)


def cell(value: float | None) -> str:
    """Format one number of a console table, `-` where there is no basis for one."""
    return "-" if value is None else f"{value:.4f}"


def run_info(packages: Iterable[str]) -> dict[str, Any]:
    """Return the code version, package versions and machine, for a `run.json`."""
    return {
        "git_sha": _git_sha(),
        "packages": {name: _version(name) for name in packages},
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}".strip(),
    }


def _git_sha() -> str | None:
    """Return the commit the code runs from, or None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _version(package: str) -> str | None:
    """Return an installed package's version, or None if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
