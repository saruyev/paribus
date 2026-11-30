"""Application settings, layered: code defaults, YAML files, then environment variables.

Each layer overrides the one before it:

1. defaults in `AppSettings`;
2. `<config_dir>/base.yaml`;
3. `<config_dir>/<env>.yaml`, where `env` comes from `$PARIBUS_ENV` (dev, ci, live);
4. `PARIBUS_*` environment variables (`PARIBUS_CACHE_DIR`, ...).

`config_dir` is `$PARIBUS_CONFIG_DIR`, or `config/` under the working directory. A layer
file that does not exist is skipped, so an installed paribus runs on defaults alone.
Secrets are not settings: profiles name them with a `SecretRef` and
`settings.secret_providers` resolves them when they are used.
"""

import os
from pathlib import Path
from typing import Any, Literal, cast, get_args

import yaml
from pydantic import field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

type Env = Literal["dev", "ci", "live"]

_DEFAULT_CONFIG_DIR = Path("config")


class AppSettings(BaseSettings):
    """Settings every part of paribus can read.

    Build it with `load_settings`. Keyword arguments to the constructor are the YAML
    layer, so `PARIBUS_*` variables override them (see `settings_customise_sources`).

    Attributes:
        env: Which environment's YAML file was layered in; chosen by `$PARIBUS_ENV`.
        cache_dir: Where downloads, test sets and cached results live, `~` expanded.
    """

    model_config = SettingsConfigDict(env_prefix="PARIBUS_", extra="forbid", frozen=True)

    env: Env = "dev"
    cache_dir: Path = Path("~/.cache/paribus")

    @field_validator("cache_dir")
    @classmethod
    def _expand_home(cls, value: Path) -> Path:
        """Expand `~`, so a path from YAML or the environment means the same everywhere."""
        return value.expanduser()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Put environment variables above the YAML layer, and drop `.env` and secret files.

        The first source wins. Keyword arguments (the YAML layer from `load_settings`)
        come after the environment, so `PARIBUS_*` overrides YAML. There is no `.env`
        autoload: a forgotten `.env` would silently change a run.
        """
        return env_settings, init_settings


def load_settings(config_dir: Path | None = None) -> AppSettings:
    """Build the settings from the YAML layers and the environment.

    Args:
        config_dir: Folder with `base.yaml` and `<env>.yaml`; by default
            `$PARIBUS_CONFIG_DIR`, else `config/` under the working directory.

    Raises:
        ValueError: If `$PARIBUS_ENV` is not a known environment, a YAML file is not a
            mapping, or a YAML file sets `env`.
        ValidationError: If a YAML key is unknown or a value has the wrong type.
    """
    env = _env_from_environment()
    folder = config_dir or Path(os.environ.get("PARIBUS_CONFIG_DIR", _DEFAULT_CONFIG_DIR))
    layers = _read_layer(folder / "base.yaml") | _read_layer(folder / f"{env}.yaml")
    return AppSettings(**layers)


def _env_from_environment() -> Env:
    """Return `$PARIBUS_ENV`, `dev` when unset.

    It is read before the settings exist because it picks which YAML file to load.

    Raises:
        ValueError: If it is not one of dev, ci, live.
    """
    value = os.environ.get("PARIBUS_ENV", "dev")
    known: tuple[str, ...] = get_args(Env.__value__)
    if value not in known:
        raise ValueError(f"PARIBUS_ENV must be one of {', '.join(known)}, got {value!r}")
    return cast(Env, value)


def _read_layer(path: Path) -> dict[str, Any]:
    """Return one YAML layer's top-level keys; an absent or empty file is an empty layer.

    Layers are merged key by key at the top level only; no setting is nested yet.

    Raises:
        ValueError: If the file is not a mapping, or it sets `env` (chosen by
            `$PARIBUS_ENV` alone, since it picks the file).
    """
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping of settings, got {type(data).__name__}")
    if "env" in data:
        raise ValueError(f"{path} sets 'env'; the environment is chosen by $PARIBUS_ENV")
    return data
