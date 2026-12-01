"""Plugins: the user's own modules, imported so the components they register exist.

Every component kind is extended through a registry (`register_asr`, `register_vad`,
`register_cost`, ...; architecture section 5.2). A plugin is an ordinary Python module
that calls them on import: the user's own ASR pipeline, a VAD, a cost model. A config
names its plugins by module name, and they are imported before anything is built from
it, looking next to the config file too, so a plugin needs no packaging.
"""

import importlib
import sys
from collections.abc import Iterable
from pathlib import Path

# A dotted Python module name, as a config's `plugins` lists them.
PLUGIN_MODULE = r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$"


def import_plugins(names: Iterable[str], folder: Path) -> None:
    """Import each module, looking in `folder` too, so the components they register exist.

    `folder` is on `sys.path` only while the plugins import, so it does not shadow
    other modules afterwards.

    Raises:
        ImportError: If a module is not found; an import failing inside it is raised as it is.
    """
    sys.path.insert(0, str(folder))
    try:
        for name in names:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as error:
                missing = error.name or ""
                if name != missing and not name.startswith(missing + "."):
                    raise
                raise ImportError(
                    f"plugin {name!r} not found on sys.path or in {folder}"
                ) from error
    finally:
        sys.path.remove(str(folder))
