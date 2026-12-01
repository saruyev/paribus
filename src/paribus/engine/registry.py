"""A registry of component types: the `type` key of a YAML config -> how to build one.

VADs, taggers and language-ID models are all built the same way: a grid or config file
names a `type`, the registered config class validates the whole mapping (so a typo fails
before any model loads), and the registered factory builds the component from it. Your
own types are registered by a plugin, so nobody edits our modules to add one.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class Prepared[C: BaseModel, T]:
    """A validated config and the factory that builds its component, not built yet.

    Lets a caller know a component's settings (to fingerprint its cached answers) and
    build the model only when an answer is actually missing.

    Attributes:
        config: The settings, validated by the type's config class, defaults filled in.
        factory: The registered factory of the type.
    """

    config: C
    factory: Callable[[C], T]

    def build(self) -> T:
        """Build the component from `config`; loads the model, so call it only when needed."""
        return self.factory(self.config)


class Registry[C: BaseModel, T]:
    """Component types of one kind, by name.

    Attributes:
        kind: What the components are, for error messages: `VAD`, `tagger`, `LID`.
    """

    def __init__(self, kind: str) -> None:
        """Start empty; types are added with `register`."""
        self.kind = kind
        self._types: dict[str, tuple[type[C], Callable[[Any], T]]] = {}

    def register[K: BaseModel](
        self, name: str, config_cls: type[K], factory: Callable[[K], T]
    ) -> None:
        """Make `name` buildable by `build`.

        A type can be registered only once, so a plugin cannot silently replace another
        one.

        Raises:
            ValueError: If `name` is already registered.
        """
        if name in self._types:
            raise ValueError(f"{self.kind} type {name!r} is already registered")
        self._types[name] = (config_cls, factory)  # type: ignore[assignment]

    def prepare(self, raw: Mapping[str, Any]) -> Prepared[C, T]:
        """Validate settings as written in YAML, picking the type by `type`, without building.

        Raises:
            ValueError: If `type` is missing or not registered.
            ValidationError: If the settings do not match the type's config class.
        """
        name = raw.get("type")
        known = ", ".join(sorted(self._types)) or "none registered"
        if name is None:
            raise ValueError(f"{self.kind} config needs a 'type', one of: {known}")
        if name not in self._types:
            raise ValueError(f"unknown {self.kind} type {name!r}, known: {known}")
        config_cls, factory = self._types[name]
        return Prepared(config_cls.model_validate(raw), factory)

    def build(self, raw: Mapping[str, Any]) -> T:
        """Build a component from its settings as written in YAML, picking it by `type`.

        Raises:
            ValueError: If `type` is missing or not registered.
            ValidationError: If the settings do not match the type's config class.
        """
        return self.prepare(raw).build()

    @contextmanager
    def restored(self) -> Iterator[None]:
        """Undo every registration made inside the block; for tests that register fakes."""
        saved = dict(self._types)
        try:
            yield
        finally:
            self._types.clear()
            self._types.update(saved)
