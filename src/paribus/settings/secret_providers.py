"""Secrets by name: where a key comes from, without ever writing its value down.

A model profile names a secret (`SecretRef`), never its value. `resolve_secret` asks
the registered providers in order and returns the first answer as a `SecretStr`, so the
value does not show up in a repr, a log line or an error message. Built in, in this
order: the environment variable, a file named by `<NAME>_FILE`, the OS keychain (the
`keychain` extra). Another store (a cloud secret manager, Vault) is a plugin that calls
`register_secret_provider`; nobody edits this module to add one.
"""

import os
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class SecretRef(BaseModel):
    """What a profile writes to name a secret.

    Attributes:
        name: The secret's name, also the environment variable that holds it,
            e.g. `ANTHROPIC_API_KEY`.
        keychain_service: The keychain entry's service; its account is `name`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    keychain_service: str = Field(default="paribus", min_length=1)


class SecretProvider(Protocol):
    """One place a secret can live."""

    def get(self, ref: SecretRef) -> SecretStr | None:
        """Return the secret, or None if this provider does not have it.

        Raises:
            ValueError: If the provider has the secret but it is empty.
        """
        ...


class SecretNotFoundError(LookupError):
    """No provider had the secret. The message says where it looked, never a value."""


def _non_empty(value: str, where: str) -> SecretStr:
    """Wrap `value`, refusing an empty one.

    An empty key is a mistake (an unset export, a blank file), and passing it on would
    fail later with a confusing authentication error.

    Raises:
        ValueError: If `value` is empty or whitespace.
    """
    if not value.strip():
        raise ValueError(f"{where} is set but empty")
    return SecretStr(value)


class EnvProvider:
    """Reads the environment variable named like the secret."""

    def get(self, ref: SecretRef) -> SecretStr | None:
        """Return `$NAME`, or None if it is not set."""
        value = os.environ.get(ref.name)
        return None if value is None else _non_empty(value, f"${ref.name}")


class FileProvider:
    """Reads the file whose path is in `$<NAME>_FILE` (Docker and Kubernetes secrets)."""

    def get(self, ref: SecretRef) -> SecretStr | None:
        """Return the file's text without its final newline, or None if the variable is unset.

        Raises:
            OSError: If the variable names a file that cannot be read.
        """
        variable = f"{ref.name}_FILE"
        path = os.environ.get(variable)
        if path is None:
            return None
        text = Path(path).expanduser().read_text(encoding="utf-8")
        return _non_empty(text.removesuffix("\n"), f"the file in ${variable}")


class KeychainProvider:
    """Reads the OS keychain through `keyring`, if the `keychain` extra is installed."""

    def get(self, ref: SecretRef) -> SecretStr | None:
        """Return the entry (service `keychain_service`, account `name`), or None.

        None also when `keyring` is not installed or the machine has no keychain backend:
        a missing optional store is not an error, the chain just moves on.
        """
        try:
            import keyring  # optional extra, imported only when asked
            from keyring.errors import NoKeyringError
        except ImportError:
            return None
        try:
            value = keyring.get_password(ref.keychain_service, ref.name)
        except NoKeyringError:
            return None
        where = f"keychain entry {ref.keychain_service}/{ref.name}"
        return None if value is None else _non_empty(value, where)


_PROVIDERS: dict[str, SecretProvider] = {
    "env": EnvProvider(),
    "file": FileProvider(),
    "keychain": KeychainProvider(),
}


def register_secret_provider(name: str, provider: SecretProvider) -> None:
    """Add a provider at the end of the chain, after the built-in ones.

    Raises:
        ValueError: If `name` is already registered, so a plugin cannot silently
            replace another provider.
    """
    if name in _PROVIDERS:
        raise ValueError(f"secret provider {name!r} is already registered")
    _PROVIDERS[name] = provider


def resolve_secret(ref: SecretRef) -> SecretStr:
    """Return the secret from the first provider that has it.

    Raises:
        SecretNotFoundError: If no provider has it; the message lists where it looked.
        ValueError: If a provider has it but it is empty.
    """
    for provider in _PROVIDERS.values():
        value = provider.get(ref)
        if value is not None:
            return value
    looked = ", ".join(_PROVIDERS)
    raise SecretNotFoundError(
        f"secret {ref.name!r} not found (looked in: {looked}); set ${ref.name}, "
        f"${ref.name}_FILE, or keychain service {ref.keychain_service!r}"
    )
