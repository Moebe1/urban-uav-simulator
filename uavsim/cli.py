"""Command-line entry points for single runs, campaigns, and benchmarks."""

from __future__ import annotations

import os
import resource
from pathlib import Path
from time import perf_counter

import typer

from .artifacts import write_campaign
from .config import SimulatorConfig, load_config
from .evaluation.monte_carlo import ALL, CampaignRequest, run_campaign
from .simulation import run_simulation

app = typer.Typer(no_args_is_help=True)
_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@app.command()
def run(
    config: str = typer.Option("prototype", "--config"),
    seed: int = typer.Option(42, "--seed"),
    run_id: int = typer.Option(0, "--run-id"),
    ablation: str = typer.Option("full", "--ablation"),
) -> None:
    """Run one simulation and retain its bounded replay in memory."""

    resolved_config = _load_config(config)
    if ablation not in ALL:
        raise typer.BadParameter(f"must be one of: {', '.join(ALL)}", param_hint="--ablation")
    result = run_simulation(resolved_config, seed, run_id, ablation, keep_replay=True)
    typer.echo(f"run {run_id} ({ablation}) with root seed {seed}")
    typer.echo(result.metrics)


@app.command()
def campaign(
    config: str = typer.Option("prototype", "--config"),
    runs: int = typer.Option(1, "--runs", min=1, max=10_000),
    workers: str = typer.Option("auto", "--workers"),
    seed: int = typer.Option(42, "--seed"),
    ablation: list[str] = typer.Option(["all"], "--ablation"),
    output: Path = typer.Option(Path("campaign"), "--output"),
    yes: bool = typer.Option(False, "--yes"),
) -> None:
    """Run paired sensor-set simulations and atomically write their artifacts."""

    resolved_ablations = _ablations(ablation)
    total = runs * len(resolved_ablations)
    if total > 10_000 and not yes:
        raise typer.BadParameter("--yes is required when total runs exceed 10,000", param_hint="--yes")
    resolved_workers = _workers(workers)
    request = CampaignRequest(_load_config(config), seed, runs, resolved_workers, resolved_ablations)
    typer.echo(f"{runs} runs per sensor set, {total} total runs, root seed {seed}")
    result = run_campaign(request)
    destination = write_campaign(result, output)
    typer.echo(f"wrote campaign artifacts to {destination}")


@app.command()
def benchmark(
    config: str = typer.Option("prototype", "--config"),
    size: list[int] = typer.Option([100, 1_000, 10_000], "--size", min=1, max=10_000),
    workers: str = typer.Option("auto", "--workers"),
    seed: int = typer.Option(42, "--seed"),
    yes: bool = typer.Option(False, "--yes"),
) -> None:
    """Report campaign wall time and peak resident memory for selected run counts."""

    if sum(size) > 10_000 and not yes:
        raise typer.BadParameter("--yes is required when total runs exceed 10,000", param_hint="--yes")
    resolved_config = _load_config(config)
    resolved_workers = _workers(workers)
    for runs in size:
        started = perf_counter()
        run_campaign(CampaignRequest(resolved_config, seed, runs, resolved_workers, ("full",)))
        elapsed_s = perf_counter() - started
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        typer.echo(f"{runs} simulations: {elapsed_s:.3f}s wall time, {peak_rss} peak resident memory")


def _load_config(value: str) -> SimulatorConfig:
    path = Path(value)
    if path.exists():
        return load_config(path)
    if value in {"prototype", "mid_tier", "deployment"}:
        return load_config(_CONFIG_DIR / f"{value}.yaml")
    raise typer.BadParameter("must be a preset name or YAML config path", param_hint="--config")


def _ablations(values: list[str]) -> tuple[str, ...]:
    if values == ["all"]:
        return ALL
    if "all" in values or not values or len(set(values)) != len(values) or any(value not in ALL for value in values):
        raise typer.BadParameter(
            f"must be 'all' or unique values from: {', '.join(ALL)}", param_hint="--ablation"
        )
    return tuple(values)


def _workers(value: str) -> int:
    if value == "auto":
        return os.cpu_count() or 1
    try:
        workers = int(value)
    except ValueError as exc:
        raise typer.BadParameter("must be a positive integer or 'auto'", param_hint="--workers") from exc
    if workers <= 0:
        raise typer.BadParameter("must be a positive integer or 'auto'", param_hint="--workers")
    return workers


def main() -> None:
    app()


if __name__ == "__main__":
    main()
