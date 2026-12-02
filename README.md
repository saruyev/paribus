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

## Feature cache

A component's answer for one audio file (VAD spans, tags, language scores) is kept in
`<cache_dir>/features.sqlite`, so a re-run does not decode the audio or run the model
again. An answer is reused only for the same audio bytes, the same track and channel
selection and the same component fingerprint: its kind, every setting except the report
`name`, and the versions of the code behind it. A changed threshold, model revision or library upgrade
recomputes; a renamed or copied file does not.

```python
from pydantic import TypeAdapter

from paribus.engine.audio import load_audio
from paribus.components.vad import SileroConfig, build_vad
from paribus.engine.types import SampleRecord
from paribus.settings.app import load_settings
from paribus.store.feature_cache import (
    CacheKey,
    FeatureCache,
    Fingerprint,
    cached,
    package_versions,
)

SPANS = TypeAdapter(list[list[tuple[float, float]]])
config = SileroConfig(threshold=0.7)
vad = build_vad(config.model_dump())
versions = {"feature": "1", **package_versions("silero-vad", "onnxruntime")}
fingerprint = Fingerprint.of("vad", config, versions)

record = SampleRecord(id="call-17", audio="calls/call-17.wav")
with FeatureCache.open(load_settings()) as cache:
    key = CacheKey.for_record(record, fingerprint)
    spans = cached(cache, key, SPANS, lambda: vad.speech(load_audio(record)))
```

The cache is only a cache: deleting the file costs recomputation and nothing else. To see
what is in it, open it with `sqlite3`; the `fingerprints` table shows the settings and
versions behind every digest.

## Samples and held-out splits

Real traffic is not one population: customers, regions, codecs and how much speech a clip
has all change the numbers, and a random sample hides the strata where an estimate is
badly wrong. paribus therefore draws per stratum, and always by whole groups: all records
cut from one recording (one `group_id`) land on the same side, so nothing a fix is tested
on was seen while looking for the slice. Nothing inside a record is cut.

A stratum is a record's label on a few axes. `meta` takes a category from the record's
metadata; `bins` cuts a number, from metadata or from computed features, at fixed edges.
A record without a value gets the label `(missing)`, a stratum of its own.

```python
from pathlib import Path

from paribus.engine.data import ManifestConfig, ManifestSource
from paribus.engine.sampling import SamplePlan, SplitPlan, sample, split

source = ManifestSource(ManifestConfig(path=Path("traffic.jsonl"), license="private"))
records = list(source.records())
features = {"rec-17": {"speech_ratio": 0.04}}  # computed features by record id, if any

strata = [
    {"type": "meta", "key": "customer"},
    {"type": "bins", "key": "speech_ratio", "edges": [0.1, 0.5]},
]
halves = split(records, SplitPlan(strata=strata, holdout=0.5, seed=7), features)
for stratum in halves.strata:
    print(stratum.labels, stratum.groups, stratum.holdout_groups, "SMALL" if stratum.small else "")

explore_ids = set(halves.explore)
explore = [record for record in records if record.id in explore_ids]
to_label = sample(explore, SamplePlan(strata=strata, per_stratum=20, seed=7), features)
```

- `split` cuts each stratum's groups by the `holdout` share, keeping at least one group on
  each side; a stratum with a single group stays in `explore`.
- `sample` takes `per_stratum` groups from every stratum (a smaller stratum whole), so a
  rare stratum is not drowned by a big one; each stratum reports a `weight` (groups it has
  per group drawn) to weight an estimate back to the traffic.
- Strata with fewer groups than `min_groups` (default 30) are flagged `small`: report them,
  but do not act on them alone.
- The draw depends only on the seed and the group ids: the same seed draws the same groups
  in any input order, and new data moves only a few old groups across a split.
- Results are pydantic models, plan included, so `halves.model_dump_json()` stores a split
  that can be drawn again.
- Different recordings can leak too: one customer's calls, one speaker, the same input
  sent twice. `keep_together: [customer]` joins every group that shares a value of a
  listed `meta` key, through chains of such links, into one unit drawn whole; reports
  count it as one group. `group_id` stays one recording: it drives merging and scoring.
  For a built test set use `keep_together: [source_id, speaker]`: `source_id` keeps a
  duplicate with its original (and, in a paired set, one phrase's conditions together),
  `speaker` a speaker's phrases (see `speaker_by` in [testsets](testsets/README.md)).

Your own axis type is a plugin, like every other component:

```python
from collections.abc import Mapping
from typing import Literal

from paribus.engine.strata import StratifierConfig, register_stratifier
from paribus.engine.types import MetaValue, SampleRecord


class HourConfig(StratifierConfig):
    type: Literal["hour-of-day"] = "hour-of-day"


class HourOfDay:
    name = "hour"

    def __init__(self, config: HourConfig) -> None:
        self.config = config

    def label(self, record: SampleRecord, features: Mapping[str, MetaValue]) -> str:
        started = record.meta.get("started_at")  # e.g. "2026-11-30T21:15:04Z"
        return "(missing)" if started is None else "night" if str(started)[11:13] < "07" else "day"


register_stratifier("hour-of-day", HourConfig, HourOfDay)
```

## ASR pipeline

The system under test is a pipeline: a model, what its signals mean and what a request
costs, built from one mapping (architecture section 10):

```python
from paribus.components.asr.pipeline import build_pipeline
from paribus.components.asr.stored import StoredPipeline
from paribus.store.feature_cache import FeatureCache

pipeline = build_pipeline(
    {
        "name": "turbo",
        "asr": {"type": "faster-whisper", "model": "large-v3-turbo", "languages": ["en"]},
        "cost": {"type": "compute", "price_per_hour": 0.35},
    }
)
with FeatureCache.open(settings) as cache:
    run = StoredPipeline(pipeline, cache).transcription(record)
```

- `run` holds one transcript per channel, the wall and engine time, the price and the
  error if the model failed; a failure is a result, not an exception.
- `StoredPipeline` transcribes a record once: the next read comes from the feature cache,
  marked `cached`, priced again by the current cost model.
- Offline mode: `ExistingOutputs()` gives the same `Transcription` from the outputs your
  pipeline already wrote (`record.output`), with no model run.
- Cost models: `per-audio` (unit, rounding, minimum and fee per request, per channel)
  and `compute` (wall time at an hourly price); your own with `register_cost`.
- Your own pipeline, preprocessing included, is a plugin: see
  [examples/user_pipeline](examples/user_pipeline/README.md). Plugins are imported with
  `paribus.engine.plugins.import_plugins`.
