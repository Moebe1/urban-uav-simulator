"""Atomic, portable artifacts for completed campaigns."""

from __future__ import annotations

import csv
import importlib.metadata
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .evaluation.monte_carlo import CampaignResult
from .seeding import SEED_SCHEME_VERSION


def write_campaign(result: CampaignResult, output_dir: Path) -> Path:
    """Write campaign files by atomically replacing each completed sibling file."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    aggregate = {
        "dependencies": _dependency_versions(),
        "seed_scheme_version": SEED_SCHEME_VERSION,
        "preset": result.request.config.preset,
        "root_seed": result.request.root_seed,
        "ablations": result.request.ablations,
        "runs_per_sensor_set": result.request.runs,
        "total_runs": len(result.runs),
        "workers": result.workers,
        "elapsed_s": result.elapsed_s,
        "aggregates": result.aggregates,
        "paired_deltas": result.paired_deltas,
    }
    _write_json(output / "aggregate.json", aggregate)
    _write_csv(output / "runs.csv", result)
    _write_yaml(output / "config.yaml", result.request.config)
    _write_json(output / "replay.json", result.replay.replay)
    return output


def _write_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n")


def _write_yaml(path: Path, value: Any) -> None:
    _atomic_text(path, yaml.safe_dump(_jsonable(value), sort_keys=True))


def _write_csv(path: Path, result: CampaignResult) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(result.runs[0].__dataclass_fields__))
            writer.writeheader()
            writer.writerows(_jsonable(item) for item in result.runs)
            handle.flush()
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_text(path: Path, value: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _dependency_versions() -> dict[str, str | None]:
    return {name: _package_version(name) for name in ("uavsim", "numpy", "PyYAML", "typer")}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if hasattr(value, "value"):
        return _jsonable(value.value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


__all__ = ["write_campaign"]
