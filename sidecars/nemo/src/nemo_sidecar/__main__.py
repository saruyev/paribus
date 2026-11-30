"""`python -m nemo_sidecar --model REPO_OR_FILE [--revision R] [--device D] [--languages L,L]`.

e.g. `python -m nemo_sidecar --model nvidia/parakeet-tdt-0.6b-v3 --languages en,es,de`.
"""

import argparse
from collections.abc import Sequence

from nemo_sidecar.engine import Source, load_engine
from paribus_sidecar import run_sidecar


def parse_args(argv: Sequence[str] | None = None) -> Source:
    """The command line as the model to load and where to run it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="a Hugging Face repo or a .nemo file")
    parser.add_argument("--revision", default="main", help="the repo's commit, tag or branch")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:1, mps")
    parser.add_argument("--languages", default="", help="ISO 639-1 codes, comma-separated")
    args = parser.parse_args(argv)
    languages = tuple(code.strip() for code in args.languages.split(",") if code.strip())
    return Source(args.model, args.revision, args.device, languages)


def main() -> None:
    """Serve the model given on the command line."""
    source = parse_args()
    run_sidecar(lambda: load_engine(source))


if __name__ == "__main__":
    main()
