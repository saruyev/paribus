"""Tests for paribus.settings.secret_providers: the chain order, and no value in messages."""

from collections.abc import Iterator
from pathlib import Path

import keyring
import pytest
from keyring.backend import KeyringBackend
from pydantic import SecretStr

from paribus.settings import secret_providers
from paribus.settings.secret_providers import (
    SecretNotFoundError,
    SecretRef,
    register_secret_provider,
    resolve_secret,
)

REF = SecretRef(name="PARIBUS_TEST_KEY")
VALUE = "sk-test-0123456789"


class _MemoryKeyring(KeyringBackend):
    """A keyring held in a dict, so tests never touch the real OS keychain."""

    priority = 1

    def __init__(self) -> None:
        """Start with no entries."""
        super().__init__()  # type: ignore[no-untyped-call]  # keyring ships it untyped
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        """Return the stored entry or None."""
        return self.entries.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        """Store an entry."""
        self.entries[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        """Remove an entry."""
        del self.entries[(service, username)]


@pytest.fixture(autouse=True)
def memory_keyring(monkeypatch: pytest.MonkeyPatch) -> Iterator[_MemoryKeyring]:
    """Swap in an empty in-memory keyring and clear the variables these tests use."""
    monkeypatch.delenv(REF.name, raising=False)
    monkeypatch.delenv(f"{REF.name}_FILE", raising=False)
    previous = keyring.get_keyring()
    backend = _MemoryKeyring()
    keyring.set_keyring(backend)
    yield backend
    keyring.set_keyring(previous)


def test_env_wins_over_file_and_keychain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, memory_keyring: _MemoryKeyring
) -> None:
    """With all three set, the environment variable is used."""
    secret_file = tmp_path / "key"
    secret_file.write_text("from-file\n")
    monkeypatch.setenv(f"{REF.name}_FILE", str(secret_file))
    memory_keyring.set_password("paribus", REF.name, "from-keychain")
    monkeypatch.setenv(REF.name, VALUE)

    assert resolve_secret(REF).get_secret_value() == VALUE


def test_file_wins_over_keychain_and_loses_its_final_newline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, memory_keyring: _MemoryKeyring
) -> None:
    """`<NAME>_FILE` is read as is, minus the newline editors add."""
    secret_file = tmp_path / "key"
    secret_file.write_text(f"{VALUE}\n")
    monkeypatch.setenv(f"{REF.name}_FILE", str(secret_file))
    memory_keyring.set_password("paribus", REF.name, "from-keychain")

    assert resolve_secret(REF).get_secret_value() == VALUE


def test_keychain_uses_the_refs_service(memory_keyring: _MemoryKeyring) -> None:
    """The keychain entry is looked up under `keychain_service`, account = name."""
    memory_keyring.set_password("my-service", REF.name, VALUE)
    ref = SecretRef(name=REF.name, keychain_service="my-service")

    assert resolve_secret(ref).get_secret_value() == VALUE
    with pytest.raises(SecretNotFoundError):
        resolve_secret(REF)  # default service "paribus" has no entry


def test_not_found_says_where_it_looked() -> None:
    """The error names the providers and the variables to set."""
    with pytest.raises(SecretNotFoundError, match="looked in: env, file, keychain") as caught:
        resolve_secret(REF)
    assert f"${REF.name}_FILE" in str(caught.value)


@pytest.mark.parametrize("empty", ["", "  \n"])
def test_an_empty_secret_is_an_error(monkeypatch: pytest.MonkeyPatch, empty: str) -> None:
    """An empty value fails at once instead of reaching a provider as a blank key."""
    monkeypatch.setenv(REF.name, empty)
    with pytest.raises(ValueError, match=r"\$PARIBUS_TEST_KEY is set but empty"):
        resolve_secret(REF)


def test_the_value_stays_out_of_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    """A resolved secret prints masked."""
    monkeypatch.setenv(REF.name, VALUE)
    secret = resolve_secret(REF)

    assert VALUE not in repr(secret)
    assert VALUE not in str(secret)


def test_a_plugin_provider_comes_after_the_built_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    """A registered provider answers only when the built-ins do not; names are unique."""

    class _Vault:
        """A fake secret store that has every secret."""

        def get(self, ref: SecretRef) -> SecretStr | None:
            """Return a fixed value."""
            return SecretStr("from-vault")

    monkeypatch.setattr(secret_providers, "_PROVIDERS", dict(secret_providers._PROVIDERS))
    register_secret_provider("vault", _Vault())

    assert resolve_secret(REF).get_secret_value() == "from-vault"
    monkeypatch.setenv(REF.name, VALUE)
    assert resolve_secret(REF).get_secret_value() == VALUE
    with pytest.raises(ValueError, match="'vault' is already registered"):
        register_secret_provider("vault", _Vault())
