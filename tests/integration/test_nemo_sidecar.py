"""The NeMo sidecar's engine in a real process, on a fake Canary, through the check.

NeMo itself is not installed here (it has its own environment): this proves that what
the engine answers is the protocol, with paribus's own checker on the other end.
"""

import sys
from pathlib import Path

import pytest

from bench.sidecar_check import main as check_main

_SIDECARS = Path(__file__).parents[2] / "sidecars"

_SIDECAR = r"""
import contextlib, copy
from types import SimpleNamespace
from paribus_sidecar import run_sidecar
from nemo_sidecar.engine import Library, NemoEngine, Source

class Canary:
    decoding = {"strategy": "beam", "beam": {"beam_size": 1}}
    cfg = SimpleNamespace(sample_rate=16000, decoding=decoding)
    def change_decoding_strategy(self, config):
        print("NeMo logs its new decoding config to stdout")
    def transcribe(self, audio, **kwargs):
        return [SimpleNamespace(text=f"heard {kwargs.get('source_lang')}", timestamp={})]

library = Library({"nemo": "3.0.0", "torch": "2.15", "cuda": "None"}, Canary,
                  copy.deepcopy, copy.deepcopy, contextlib.nullcontext)
run_sidecar(lambda: NemoEngine(Canary(), Source("nvidia/canary", languages=("en", "de")), library))
"""


def test_the_nemo_engine_passes_the_sidecar_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hello, a run told English, a refused unknown setting, shutdown: all PASS."""
    script = tmp_path / "canary_sidecar.py"
    script.write_text(_SIDECAR, encoding="utf-8")
    sources = [_SIDECARS / "sdk" / "src", _SIDECARS / "nemo" / "src"]
    monkeypatch.setenv("PYTHONPATH", ":".join(str(path) for path in sources))
    assert check_main(["--timeout", "30", "--", sys.executable, str(script)]) == 0
