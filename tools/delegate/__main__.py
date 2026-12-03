"""Command line: `python -m tools.delegate run <spec.md> [--only a,b] [--timeout N] [--rev C]`."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from tools.delegate import builtin, local  # noqa: F401  (register the backends)
from tools.delegate.backends import chain
from tools.delegate.report import render
from tools.delegate.runner import DEFAULT_ROOT, RunConfig, run_chain
from tools.delegate.spec import SpecError, load_spec


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="python -m tools.delegate")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a spec through the CLI chain")
    run.add_argument("spec", type=Path)
    run.add_argument("--only", help="comma-separated backends, in order (default: all four)")
    run.add_argument("--timeout", type=int, default=1800, help="seconds per attempt")
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="where runs are stored")
    run.add_argument("--rev", default="HEAD", help="commit the worktree starts from")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments without the program name; `sys.argv[1:]` when None.

    Returns:
        Process exit code: 0 if a backend finished cleanly, 1 otherwise, 2 for a bad spec.
    """
    args = _parser().parse_args(argv)
    try:
        spec = load_spec(args.spec)
    except SpecError as exc:
        print(exc, file=sys.stderr)
        return 2
    names = tuple(args.only.split(",")) if args.only else None
    top = subprocess.run(
        ("git", "rev-parse", "--show-toplevel"), capture_output=True, text=True, check=True
    )
    config = RunConfig(root=args.root, timeout_s=args.timeout, rev=args.rev)
    report = run_chain(spec, Path(top.stdout.strip()), chain(names), config)
    print(render(report))
    return 0 if report.finished_by else 1


if __name__ == "__main__":
    raise SystemExit(main())
