"""The ASR pipeline under test: a model, what its signals mean, and what it costs.

An `Asr` answers "what was said". An experiment also needs to know what the answer cost
and took, which of the model's signals mean what, and that a model which fell over gave
an answer too (architecture section 10.2). A `Pipeline` puts the three together, built
from one YAML mapping:

```yaml
name: turbo-fw
asr: {type: faster-whisper, model: large-v3-turbo, languages: [en, es]}
cost: {type: compute, price_per_hour: 0.35}
signals: []  # extra or overriding declarations, see `signals.py`
```

That is the short form of a pipeline with one node. Several steps are written as `nodes:`
(architecture section 10.6); exactly one node is the `asr` node, and `asr:` is the same as
`nodes: [{type: asr, asr: ...}]`:

```yaml
name: turbo-fw
nodes:
  - {type: asr, asr: {type: faster-whisper, model: large-v3-turbo}}
cost: {type: compute, price_per_hour: 0.35}
```

`Pipeline.transcribe` takes one record and returns a `Transcription`: one transcript per
channel, the wall time (and each node's share of it) and the engine's own time, the price,
and the error when the model failed. A model failure is a result, kept and counted; a
record that does not decode or a language the model cannot be told is the caller's
error and is raised.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The built-in nodes register themselves on import, the way a user's plugin does.
from paribus.components.asr import (
    Asr,
    check_language,
    chunk_node,  # noqa: F401
    merge_node,  # noqa: F401
)
from paribus.components.asr.cost import CostModel, Usage, build_cost
from paribus.components.asr.node import AsrNode, AsrNodeConfig
from paribus.components.asr.signals import SignalKey, SignalSpec, declared_signals
from paribus.components.lid import node as lid_node  # noqa: F401
from paribus.components.vad import node as vad_node  # noqa: F401
from paribus.engine.audio import load_audio
from paribus.engine.nodes import Flow, Node, Part, prepare_node
from paribus.engine.types import SampleRecord, Transcript

# The transcript signal in which a runtime reports its own engine time (sidecar protocol).
_ENGINE_MS = "engine_ms"


class PipelineConfig(BaseModel):
    """A pipeline as written in YAML.

    Attributes:
        name: The pipeline's name in reports and stored results.
        asr: The ASR model's settings, as `build_asr` takes them; `type` is required.
            The short form, for a pipeline of one node; give this or `nodes`.
        nodes: The pipeline's nodes in order, each as `build_node` takes it, exactly one
            of them an `asr` node. Give this or `asr`.
        cost: The cost model's settings, as `build_cost` takes them; None leaves
            transcriptions unpriced.
        signals: Signal declarations added to the ASR type's own, or replacing them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    asr: dict[str, Any] | None = None
    nodes: list[dict[str, Any]] | None = None
    cost: dict[str, Any] | None = None
    signals: list[SignalSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_way_to_say_nodes(self) -> "PipelineConfig":
        """Require `asr` or `nodes` but not both, one `asr` node, and unique node names."""
        if (self.asr is None) == (self.nodes is None):
            raise ValueError("give either 'asr' or 'nodes', not both and not neither")
        entries = self.node_entries
        asr_nodes = [entry for entry in entries if entry.get("type") == "asr"]
        if len(asr_nodes) != 1:
            raise ValueError(f"a pipeline needs exactly one 'asr' node, got {len(asr_nodes)}")
        AsrNodeConfig.model_validate(asr_nodes[0])
        names = [entry.get("name") or entry.get("type") for entry in entries]
        if len(set(names)) != len(names):
            raise ValueError(f"node names must be unique, got {names}")
        return self

    @property
    def node_entries(self) -> list[dict[str, Any]]:
        """Return the nodes as YAML entries, the short form expanded to one `asr` node."""
        if self.nodes is not None:
            return self.nodes
        return [{"type": "asr", "asr": self.asr}]

    @property
    def asr_settings(self) -> dict[str, Any]:
        """Return the ASR model's settings, wherever the config wrote them."""
        for entry in self.node_entries:
            if entry.get("type") == "asr":
                return dict(entry["asr"])
        raise AssertionError("validated: one asr node")  # pragma: no cover


@dataclass(frozen=True)
class Transcription:
    """What a pipeline gave for one record, run now, read from the cache or found ready.

    Attributes:
        transcripts: One transcript per channel; empty when the model failed.
        wall_ms: The round trip of the whole pipeline, as paribus timed it; None when
            paribus did not run it (the pipeline's existing output).
        engine_ms: The engine's own time, summed over channels, when every channel's
            transcript reports one; None otherwise.
        cost: The price of the request in the cost model's currency; None without a
            cost model or without usage. A failed request is priced too: its time and
            its call were paid.
        usage: What the request used, so it can be priced again by another cost model;
            None when paribus did not run it.
        error: `ErrorType: message` when the model failed, else None.
        per_channel: False when `transcripts` holds one transcript for all channels
            mixed, as an existing output that does not say which channel spoke gives.
        cached: True when the transcripts and times come from an earlier run.
        node_ms: Wall time of each node of the pipeline, by node name; empty when the
            run was not made now.
        audio_s: Length of the record's decoded audio, in seconds, whatever the nodes
            then sent to the model; None when paribus did not decode it now.
        notes: What the nodes did that the result should be read with (the model ran
            in `auto` because it does not know the language the LID found).
    """

    transcripts: tuple[Transcript, ...]
    wall_ms: float | None
    engine_ms: float | None
    cost: float | None
    usage: Usage | None = None
    error: str | None = None
    per_channel: bool = True
    cached: bool = False
    node_ms: Mapping[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    audio_s: float | None = None

    @property
    def failed(self) -> bool:
        """Return True if the model failed on the record."""
        return self.error is not None


@dataclass(frozen=True)
class Pipeline:
    """Nodes run on records, with the signal declarations and the cost model of the ASR.

    Built by `build_pipeline`; the models are loaded once and freed by `close`.

    Attributes:
        config: The settings it was built from; part of the key of stored results.
        nodes: The nodes in the order they run; one of them is the `asr` node.
        cost: The cost model, or None for unpriced runs.
        signals: Every declared signal by `(level, name)`: the ASR type's and the YAML's.
    """

    config: PipelineConfig
    nodes: tuple[Node, ...]
    cost: CostModel | None
    signals: Mapping[SignalKey, SignalSpec]

    @property
    def name(self) -> str:
        """Return the pipeline's name in reports."""
        return self.config.name

    @property
    def asr(self) -> Asr:
        """Return the model of the `asr` node."""
        for node in self.nodes:
            if isinstance(node, AsrNode):
                return node.asr
        raise AssertionError("built with one asr node")  # pragma: no cover

    def price(self, usage: Usage) -> float | None:
        """Return what `usage` costs under this pipeline's cost model; None without one."""
        return None if self.cost is None else self.cost.cost(usage)

    def check_language(self, language: str | None) -> None:
        """Refuse a language the model cannot be told, before anything runs.

        Raises:
            ValueError: If the model cannot be told `language` or does not know it.
        """
        check_language(self.asr, language)

    def transcribe(self, record: SampleRecord, language: str | None = None) -> Transcription:
        """Run the nodes on `record`'s audio, every channel, and time and price the run.

        The audio goes in as decoded, at its own rate, as one part; what nodes do to it
        is theirs to say (architecture section 5.1).

        Args:
            record: The record to transcribe.
            language: The language to tell the model; None leaves it to the model.

        Raises:
            ValueError: If the model cannot be told `language`, the audio does not
                decode, or the nodes leave more than one part of transcripts (a pipeline
                that cuts the audio needs a node that merges it back).
        """
        check_language(self.asr, language)
        audio = load_audio(record)
        flow = Flow(
            record=record,
            parts=(Part(audio),),
            channels=audio.samples.shape[0],
            language=language,
        )
        for node in self.nodes:
            started = time.perf_counter()
            flow = node.run(flow)
            elapsed_ms = (time.perf_counter() - started) * 1000
            flow = replace(flow, timings_ms={**flow.timings_ms, node.name: elapsed_ms})
            if flow.error is not None:
                break
        if flow.error is None and len(flow.transcripts) != 1:
            raise ValueError(
                f"the nodes left {len(flow.transcripts)} parts of transcripts, "
                "a pipeline must end with one"
            )
        transcripts = () if flow.error is not None else flow.transcripts[0]
        costs = [self.price(usage) for usage in flow.usages]
        return Transcription(
            transcripts=transcripts,
            wall_ms=sum(flow.timings_ms.values()),
            engine_ms=_engine_ms(transcripts),
            cost=None if self.cost is None else sum(c for c in costs if c is not None),
            usage=flow.usages[0] if flow.usages else None,
            error=flow.error,
            node_ms=dict(flow.timings_ms),
            notes=flow.notes,
            audio_s=audio.duration,
        )

    def runtime(self) -> dict[str, str]:
        """Return what the model runs on, as the model reports it."""
        return self.asr.runtime()

    def settings(self) -> dict[str, Any]:
        """Return every setting the model applied, its runtime's defaults included."""
        return self.asr.settings()

    def describe(self) -> list[dict[str, Any]]:
        """Return every node's type, applied settings and runtime, in order."""
        return [node.describe() | {"name": node.name} for node in self.nodes]

    def close(self) -> None:
        """Free every node's model; the pipeline cannot transcribe afterwards."""
        for node in self.nodes:
            node.close()


def build_pipeline(raw: Mapping[str, Any]) -> Pipeline:
    """Build a pipeline from its YAML settings; the models are loaded last.

    The nodes' settings, the cost model and the signal declarations are all checked first,
    so a typo there fails before a model spends minutes loading.

    Raises:
        ValueError: If a `type` is missing or not registered, or a signal is declared
            twice.
        ValidationError: If any settings do not match their config.
    """
    config = PipelineConfig.model_validate(raw)
    cost = None if config.cost is None else build_cost(config.cost)
    signals = declared_signals(config.asr_settings["type"], config.signals)
    prepared = [prepare_node(entry) for entry in config.node_entries]
    return Pipeline(
        config=config,
        nodes=tuple(entry.build() for entry in prepared),
        cost=cost,
        signals=signals,
    )


def _engine_ms(transcripts: Sequence[Transcript]) -> float | None:
    """Sum the engine time over channels; None unless every channel reports one."""
    if not transcripts or any(_ENGINE_MS not in t.signals for t in transcripts):
        return None
    return sum(t.signals[_ENGINE_MS] for t in transcripts)
