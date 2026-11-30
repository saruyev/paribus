# paribus
Find the input slices behind your ASR pipeline's hallucinations and costs, and prove every fix with a controlled experiment.

> Work in progress: this README covers what is built so far. The design is in
> [docs/architecture.md](docs/architecture.md).

## Configuration

Settings come in layers, each overriding the one before:

1. defaults in code;
2. `config/base.yaml`;
3. `config/<env>.yaml`, where `<env>` is `$PARIBUS_ENV`: `dev` (default), `ci` or `live`;
4. `PARIBUS_*` environment variables.

The config folder is `config/` in the working directory, or `$PARIBUS_CONFIG_DIR`. A missing
file is skipped, so paribus runs on defaults alone. An unknown key is an error, and `.env`
files are never read.

```yaml
# config/base.yaml
cache_dir: ~/.cache/paribus
```

```bash
# Use the live layer, and put the cache on a bigger disk.
export PARIBUS_ENV=live
export PARIBUS_CACHE_DIR=/data/paribus-cache

# Keep your config outside the repository.
export PARIBUS_CONFIG_DIR=~/.config/paribus
```

In code:

```python
from paribus.settings.app import load_settings

settings = load_settings()
print(settings.env, settings.cache_dir)
```

## Secrets

Config files and model profiles name a secret; they never hold its value. paribus looks for
a secret in this order and takes the first it finds:

1. the environment variable with the secret's name, e.g. `$ANTHROPIC_API_KEY`;
2. the file named by `$<NAME>_FILE`, e.g. a Docker or Kubernetes secret;
3. the OS keychain (install the `keychain` extra): service `paribus` unless the profile sets
   another one, account = the secret's name.

```bash
# Environment variable
export ANTHROPIC_API_KEY=sk-...

# File (one final newline is stripped)
export ANTHROPIC_API_KEY_FILE=/run/secrets/anthropic_api_key

# Keychain (macOS Keychain, Windows Credential Locker, Secret Service on Linux)
uv sync --extra keychain
uv run keyring set paribus ANTHROPIC_API_KEY
```

An empty value is an error, and the error for a missing secret lists where paribus looked,
never a value. In code, the value stays masked until you ask for it:

```python
from paribus.settings.secret_providers import SecretRef, resolve_secret

key = resolve_secret(SecretRef(name="ANTHROPIC_API_KEY"))
print(key)  # **********
client_key = key.get_secret_value()  # only where the value is actually used
```

Another secret store plugs in from your own module and is asked after the built-in ones:

```python
from pydantic import SecretStr

from paribus.settings.secret_providers import SecretRef, register_secret_provider


class VaultProvider:
    """Reads secrets from a Vault server."""

    def get(self, ref: SecretRef) -> SecretStr | None:
        """Return the secret, or None if Vault does not have it."""
        value = read_from_vault(ref.name)  # your code
        return None if value is None else SecretStr(value)


register_secret_provider("vault", VaultProvider())
```
