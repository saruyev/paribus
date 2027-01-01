"""Pipeline nodes: the registry that turns a `nodes:` entry of YAML into a node.

Like cost models and VADs, a node type is a `type` key, a config class that validates
the whole entry before any model loads, and a factory. Built-in nodes register the same
way a user's plugin does (architecture section 5.2), so nobody edits a paribus module to
add one. The protocol and the data a node works on are in `flow.py`.
"""

from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from paribus.engine.nodes.flow import Flow, Node, Part
from paribus.engine.registry import Prepared, Registry

__all__ = [
    "NODES",
    "Flow",
    "Node",
    "NodeConfig",
    "Part",
    "build_node",
    "prepare_node",
    "register_node",
]


class NodeConfig(BaseModel):
    """Settings every node has.

    Attributes:
        type: The registered node type.
        name: Tells two nodes apart in timings and reports; defaults to `type`. Unique
            within a pipeline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    name: str | None = None

    @property
    def label(self) -> str:
        """Return the name shown in reports: `name` if set, else `type`."""
        return self.name or self.type


# Node types by the `type` key of their config.
NODES: Registry[NodeConfig, Node] = Registry("node")


def register_node[C: NodeConfig](
    node_type: str, config_cls: type[C], factory: Callable[[C], Node]
) -> None:
    """Make `node_type` buildable by `build_node`; a type can be registered only once.

    Raises:
        ValueError: If `node_type` is already registered.
    """
    NODES.register(node_type, config_cls, factory)


def prepare_node(raw: Mapping[str, Any]) -> Prepared[NodeConfig, Node]:
    """Validate a node's YAML settings without building it, so a typo fails before a load.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return NODES.prepare(raw)


def build_node(raw: Mapping[str, Any]) -> Node:
    """Build a node from its YAML settings, validated by the config of its `type`.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return NODES.build(raw)
