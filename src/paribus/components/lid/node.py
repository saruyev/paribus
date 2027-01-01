"""The `lid` node: decide the language the model is told.

`forced-lid` runs a language-ID model on the audio and tells the ASR model its answer;
`oracle` tells it the language the record is known to be in, the most any LID could give.
Leaving the language to the model (`auto`) is a pipeline without this node.

The LID scores every channel of every part it gets, on its own copy of the audio
(architecture section 5.1). The scores, not the audio, are combined: channels count
equally and parts by their length, so a short part does not outvote a long one. A closed
list of languages (`allowed`) is the caller's knowledge, as for the LID benchmark. Below
`min_probability` the LID abstains, and the language stays with the model.

```yaml
nodes:
  - {type: lid, mode: forced-lid, lid: {type: ecapa}, allowed: [en, es], min_probability: 0.6}
  - {type: asr, asr: {type: faster-whisper, model: large-v3-turbo}}
```
"""

from dataclasses import replace
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator

from paribus.components.lid import LangScores, LanguageId, build_lid, restrict
from paribus.engine.nodes import Flow, Node, NodeConfig, register_node
from paribus.engine.types import normalize_language


class LidNodeConfig(NodeConfig):
    """A `lid` node as written in YAML.

    Attributes:
        mode: `forced-lid` tells the model the LID's answer; `oracle` tells it the
            record's own `language`.
        lid: The LID's settings, as `build_lid` takes them; required by `forced-lid`.
        allowed: The languages the traffic can be in; None is every language the LID
            knows.
        min_probability: Below this probability of its best language the LID abstains.
    """

    mode: Literal["forced-lid", "oracle"] = "forced-lid"
    lid: dict[str, Any] | None = None
    allowed: list[str] | None = None
    min_probability: float = Field(default=0.5, gt=0, lt=1)

    @field_validator("allowed")
    @classmethod
    def _codes(cls, value: list[str] | None) -> list[str] | None:
        """Normalize every code, so `EN` and `en` are one language."""
        return None if value is None else [normalize_language(code) for code in value]

    @model_validator(mode="after")
    def _forced_needs_a_model(self) -> Self:
        """Require a LID for `forced-lid`, and none for `oracle`, which would not use it."""
        if self.mode == "forced-lid" and (self.lid is None or "type" not in self.lid):
            raise ValueError("forced-lid needs a 'lid' with a 'type'")
        if self.mode == "oracle" and self.lid is not None:
            raise ValueError("oracle reads the record's language and takes no 'lid'")
        return self


class LidNode:
    """Sets the language the model will be told.

    Attributes:
        name: The node's name in timings.
        lid: The LID model; None in `oracle` mode.
    """

    def __init__(self, config: LidNodeConfig) -> None:
        """Load the LID the config describes, if the mode needs one."""
        self.name = config.label
        self.config = config
        self.lid: LanguageId | None = None if config.lid is None else build_lid(config.lid)

    def run(self, flow: Flow) -> Flow:
        """Return the flow with `language` set, or None where the LID abstains."""
        if self.lid is None:
            return replace(flow, language=flow.record.language)
        return replace(flow, language=self._decide(flow, self.lid))

    def describe(self) -> dict[str, Any]:
        """Return the node's type and its settings."""
        return {
            "type": "lid",
            "settings": {
                "mode": self.config.mode,
                "lid": self.config.lid,
                "allowed": self.config.allowed,
                "min_probability": self.config.min_probability,
            },
        }

    def close(self) -> None:
        """Hold nothing the LID needs freed."""

    def _decide(self, flow: Flow, lid: LanguageId) -> str | None:
        """Return the best language of the whole flow, or None if the LID is not sure."""
        total: LangScores = {}
        for part in flow.parts:
            channels = lid.scores(part.audio)
            for scores in channels:
                for code, probability in scores.items():
                    weight = part.audio.duration / len(channels)
                    total[code] = total.get(code, 0.0) + probability * weight
        norm = sum(total.values())
        if norm <= 0:
            return None
        scores = {code: value / norm for code, value in total.items()}
        if self.config.allowed is not None:
            scores = restrict(scores, self.config.allowed)
        best = max(scores, key=lambda code: scores[code])
        return best if scores[best] >= self.config.min_probability else None


def _build(config: LidNodeConfig) -> Node:
    """Build the node; the registry's factory."""
    return LidNode(config)


register_node("lid", LidNodeConfig, _build)
