"""Tests for paribus.engine.nodes: registering, validating and building pipeline nodes."""

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from pydantic import ValidationError

from paribus.engine.nodes import (
    NODES,
    Flow,
    NodeConfig,
    build_node,
    prepare_node,
    register_node,
)


class _TagConfig(NodeConfig):
    """Settings of the fake node.

    Attributes:
        tag: What the node appends to the flow's language.
    """

    tag: str = "x"


class _TagNode:
    """A node that appends its tag to the flow's language, so the order of nodes shows."""

    def __init__(self, config: _TagConfig) -> None:
        """Keep the tag and take the config's label as the name."""
        self.name = config.label
        self.tag = config.tag
        self.closed = False

    def run(self, flow: Flow) -> Flow:
        """Return the flow with the tag appended to its language."""
        return replace(flow, language=(flow.language or "") + self.tag)

    def describe(self) -> dict[str, Any]:
        """Return the node's type and tag."""
        return {"type": "tag", "tag": self.tag}

    def close(self) -> None:
        """Remember that the node was closed."""
        self.closed = True


@pytest.fixture(autouse=True)
def fake_type() -> Iterator[None]:
    """Register the fake node type for one test only."""
    with NODES.restored():
        register_node("tag", _TagConfig, _TagNode)
        yield


def test_build_node_validates_and_names_the_node() -> None:
    """The factory gets a validated config; the name falls back to the type."""
    node = build_node({"type": "tag", "tag": "a"})
    named = build_node({"type": "tag", "name": "second"})

    assert (node.name, named.name) == ("tag", "second")
    assert node.describe() == {"type": "tag", "tag": "a"}


def test_a_typo_fails_before_the_factory_runs() -> None:
    """`prepare_node` checks the settings without building, so no model loads for a typo."""
    with pytest.raises(ValidationError, match="taag"):
        prepare_node({"type": "tag", "taag": "a"})
    with pytest.raises(ValueError, match="unknown node type 'nope'"):
        prepare_node({"type": "nope"})


def test_a_type_registers_once() -> None:
    """A plugin cannot silently replace a node type."""
    with pytest.raises(ValueError, match="already registered"):
        register_node("tag", _TagConfig, _TagNode)
