"""The ASR model as a pipeline node.

The `asr` node runs the model on every part of the flow, one request per part, and times
and records each request so it can be priced. A model that fails on a part does not stop
the run: the failure is the flow's `error` and the request is still recorded, because its
time was paid (architecture section 10.2). The language the model is told is the flow's,
so a language-ID node in front of it decides.

```yaml
nodes:
  - {type: asr, asr: {type: faster-whisper, model: large-v3-turbo}}
```
"""

import time
from dataclasses import replace
from typing import Any

from pydantic import field_validator

from paribus.components.asr import Asr, build_asr
from paribus.components.asr.cost import Usage
from paribus.engine.nodes import Flow, Node, NodeConfig, register_node
from paribus.engine.types import Transcript


class AsrNodeConfig(NodeConfig):
    """An `asr` node as written in YAML.

    Attributes:
        asr: The model's settings, as `build_asr` takes them; its `type` is required.
    """

    asr: dict[str, Any]

    @field_validator("asr")
    @classmethod
    def _has_type(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Require the model's `type`, so its signals can be looked up before it loads."""
        if "type" not in value:
            raise ValueError("asr needs a 'type'")
        return value


class AsrNode:
    """Runs an ASR model on every part of the flow.

    Attributes:
        name: The node's name in timings.
        asr: The model; loaded when the node is built, freed by `close`.
    """

    def __init__(self, config: AsrNodeConfig) -> None:
        """Load the model the config describes."""
        self.name = config.label
        self.asr: Asr = build_asr(config.asr)

    def run(self, flow: Flow) -> Flow:
        """Transcribe each part, every channel; a model failure becomes `flow.error`."""
        results: list[tuple[Transcript, ...]] = []
        usages: list[Usage] = []
        for part in flow.parts:
            started = time.perf_counter()
            try:
                transcripts = tuple(self.asr.transcribe(part.audio, flow.language))
                error = None
            except Exception as failure:
                transcripts, error = (), f"{type(failure).__name__}: {failure}"
            wall_s = time.perf_counter() - started
            usages.append(
                Usage(
                    audio_s=part.audio.duration,
                    channels=part.audio.samples.shape[0],
                    wall_s=wall_s,
                )
            )
            if error is not None:
                return replace(flow, transcripts=(), usages=tuple(usages), error=error)
            results.append(transcripts)
        return replace(flow, transcripts=tuple(results), usages=tuple(usages))

    def describe(self) -> dict[str, Any]:
        """Return the node's type, the model's applied settings and its runtime."""
        return {"type": "asr", "settings": self.asr.settings(), "runtime": self.asr.runtime()}

    def close(self) -> None:
        """Free the model."""
        self.asr.close()


def _build(config: AsrNodeConfig) -> Node:
    """Build the node; the registry's factory."""
    return AsrNode(config)


register_node("asr", AsrNodeConfig, _build)
