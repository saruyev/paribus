"""Measure a pipeline as it is: speed one request at a time, and throughput under load.

Usage: `python -m bench.measure --pipeline P.yaml --manifest M [--manifest M2 ...]
[--plugin MODULE ...] [--stratum META_KEY --per-stratum N] [--warmup 1] [--repeats 1]
[--language-from model|record] [--workers 1 2 4 8] [--load-repeats 3] [--gain-floor 0.05]
--out DIR`

Runs the pipeline in `P.yaml` (a `build_pipeline` mapping: `asr:` or `nodes:`, a cost
model) on the records of the manifests, directly and not through stored runs, so the
times are those of this run on this machine.

1. **Speed** (`engine/measure.py`): one request at a time, after `--warmup` runs that are
   not counted. Writes `speed.json`, and with `--stratum` (a `meta` key) `speed-by-stratum.csv`,
   the same numbers for each value of it: real rates, latency, the share of time per node.
2. **Throughput** (`engine/throughput.py`), only with `--workers`: the same records sent by
   1, 2, 4... clients at once, each with its own copy of the pipeline. Writes
   `throughput.json`. The audio finished per second at the best level is the `throughput_x`
   that the GPU sizing of `engine/load/sizing.py` takes.

`--per-stratum N` with `--stratum` takes N records per value of it, in the order of a hash
of the record id (the same records every run), instead of every record. Writes `run.json`
(code version, packages, machine, CUDA) and `report.md`. The speed is the speed of the
machine it runs on; what it says about a deployment is the runtime and the GPU in `run.json`.
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from bench.common import cell, read_records, run_info
from paribus.components.asr.pipeline import build_pipeline
from paribus.engine.measure import MeasureConfig, Measurement, Speed, measure
from paribus.engine.plugins import import_plugins
from paribus.engine.throughput import LoadConfig, Throughput, measure_throughput, service_model
from paribus.engine.types import SampleRecord

_PACKAGES = ("paribus", "torch", "transformers", "faster-whisper", "silero-vad", "speechbrain")


def stratum_of(record: SampleRecord, key: str) -> str:
    """Return the record's value of the `meta` key, as text; `none` if it has none."""
    value = record.meta.get(key)
    return "none" if value is None else str(value)


def pick_records(
    records: Sequence[SampleRecord], stratum: str | None, per_stratum: int | None
) -> list[SampleRecord]:
    """Return every record, or `per_stratum` of each value of the `stratum` key.

    Within a stratum the records come in the order of a hash of their id, so the same
    records are picked on every run and on every machine.
    """
    if stratum is None or per_stratum is None:
        return list(records)
    groups: dict[str, list[SampleRecord]] = defaultdict(list)
    for record in records:
        groups[stratum_of(record, stratum)].append(record)
    picked = []
    for group in groups.values():
        group.sort(key=lambda r: hashlib.sha256(r.id.encode()).hexdigest())
        picked.extend(group[:per_stratum])
    return picked


def speed_by_stratum(
    result: Measurement, records: Sequence[SampleRecord], stratum: str
) -> dict[str, Speed]:
    """Return the speed over the records of each value of the `stratum` key."""
    ids: dict[str, set[str]] = defaultdict(set)
    for record in records:
        ids[stratum_of(record, stratum)].add(record.id)
    return {value: result.speed(members) for value, members in sorted(ids.items())}


def speed_row(name: str, speed: Speed) -> dict[str, Any]:
    """Return one line of a speed table: what the numbers mean is in `engine/measure.py`."""
    return {
        "stratum": name,
        "runs": speed.records,
        "failed": speed.failed,
        "wall_rtf": speed.wall_rtf,
        "rtf": speed.rtf,
        "latency_ms_p50": speed.latency_ms_p50,
        "latency_ms_p95": speed.latency_ms_p95,
        "node_share": json.dumps({k: round(v, 3) for k, v in speed.node_share.items()}),
    }


def render(result: Measurement, rows: Sequence[Mapping[str, Any]], load: Throughput | None) -> str:
    """Return `report.md`: what ran, its speed per stratum and the throughput levels."""
    lines = [
        f"# {result.pipeline}",
        "",
        f"Runtime: {dict(result.runtime)}. Warm-up {result.config.warmup}, "
        f"repeats {result.config.repeats}. One request at a time.",
        "",
        "| stratum | runs | failed | wall_rtf | rtf | p50 ms | p95 ms | node share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['stratum']} | {row['runs']} | {row['failed']} | {cell(row['wall_rtf'])} | "
            f"{cell(row['rtf'])} | {cell(row['latency_ms_p50'])} | "
            f"{cell(row['latency_ms_p95'])} | {row['node_share']} |"
        )
    if load is not None:
        lines += ["", *_render_load(load)]
    return "\n".join(lines) + "\n"


def _render_load(load: Throughput) -> list[str]:
    """Return the throughput section of the report, with what the number is and is not."""
    lines = [
        "## Throughput under load",
        "",
        "Each client has its own copy of the pipeline: this is N copies of the model on the "
        "GPU, not the batching of one server. Audio finished per second of wall time.",
        "",
        "| clients | requests | failed | audio s | wall s | throughput_x |",
        "|---|---|---|---|---|---|",
    ]
    for level in load.levels:
        lines.append(
            f"| {level.workers} | {level.requests} | {level.failed} | {level.audio_s:.1f} | "
            f"{level.wall_s:.1f} | {level.throughput_x:.2f} |"
        )
    best = load.best
    saturated = (
        f"saturated at {load.saturated_at} clients"
        if load.saturated_at is not None
        else "still growing at the last level: the best level is a lower bound"
    )
    lines += [
        "",
        f"Best: {best.throughput_x:.2f} audio seconds per second at {best.workers} "
        f"clients; {saturated}.",
    ]
    if load.stopped:
        lines.append(f"Stopped early: {load.stopped}.")
    return lines


def _cuda() -> dict[str, Any]:
    """Return the CUDA version and the GPU torch sees, or nothing if torch is not there."""
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {"cuda": None}
    return {"cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}


def _parser() -> argparse.ArgumentParser:
    """Return the command line's parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--pipeline", type=Path, required=True, help="pipeline YAML")
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--plugin", action="append", default=[], help="module that registers types")
    parser.add_argument("--stratum", help="meta key whose values are reported apart")
    parser.add_argument("--per-stratum", type=int, help="records taken per value of --stratum")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--language-from", choices=["model", "record"], default="model")
    parser.add_argument("--workers", type=int, nargs="+", help="clients at once; enables load")
    parser.add_argument("--load-repeats", type=int, default=3)
    parser.add_argument("--gain-floor", type=float, default=0.05)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> None:
    """Command line: measure one pipeline on one or more test sets."""
    args = _parser().parse_args()
    import_plugins(args.plugin, Path.cwd())
    records = pick_records(
        [r for manifest in args.manifest for r in read_records(manifest)],
        args.stratum,
        args.per_stratum,
    )
    raw = yaml.safe_load(args.pipeline.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline(raw)
    try:
        config = MeasureConfig(
            warmup=args.warmup, repeats=args.repeats, language_from=args.language_from
        )
        result = measure(pipeline, records, config)
    finally:
        pipeline.close()  # frees the GPU before the copies of the load levels are built
    rows = [speed_row("all", result.speed())]
    if args.stratum:
        rows += [
            speed_row(f"{args.stratum}={value}", speed)
            for value, speed in speed_by_stratum(result, records, args.stratum).items()
        ]
        with (args.out / "speed-by-stratum.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "speed.json").write_text(
        json.dumps(asdict(result), indent=2, default=str), encoding="utf-8"
    )
    load = None
    if args.workers:
        load = measure_throughput(
            lambda: build_pipeline(raw),
            records,
            LoadConfig(workers=args.workers, repeats=args.load_repeats, gain_floor=args.gain_floor),
        )
        (args.out / "throughput.json").write_text(
            json.dumps(
                {"throughput": asdict(load), "service_model": service_model(load).model_dump()},
                indent=2,
            ),
            encoding="utf-8",
        )
    info = run_info(_PACKAGES) | _cuda() | {"records": len(records), "pipeline": str(args.pipeline)}
    (args.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (args.out / "report.md").write_text(render(result, rows, load), encoding="utf-8")
    print(f"{len(records)} records; wrote {args.out}")


if __name__ == "__main__":
    main()
