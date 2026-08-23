"""Deterministic, bounded Monte Carlo execution and server-side metrics."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Callable

import numpy as np

from ..config import SimulatorConfig
from ..simulation import RunResult, run_simulation
from .metrics import RunMetrics

ALL = ("full", "no_camera", "no_acoustic", "no_lidar", "no_rf")


class CampaignCancelled(Exception):
    """Raised when the parent-side cancellation callback requests a stop."""


class CampaignFailed(Exception):
    """Raised when a worker cannot produce the requested metric."""

    def __init__(self, run_id: int, ablation: str, category: str) -> None:
        self.run_id = run_id
        self.ablation = ablation
        self.category = category
        super().__init__(f"campaign run {run_id} ({ablation}) failed: {category}")


@dataclass(frozen=True, slots=True)
class CampaignRequest:
    config: SimulatorConfig
    root_seed: int
    runs: int
    workers: int
    ablations: tuple[str, ...]
    replay_run_id: int = 0
    replay_ablation: str = "full"

    def __post_init__(self) -> None:
        if not isinstance(self.config, SimulatorConfig):
            raise ValueError("config must be a SimulatorConfig")
        if isinstance(self.root_seed, bool) or not isinstance(self.root_seed, int) or self.root_seed < 0:
            raise ValueError("root_seed must be a non-negative integer")
        if isinstance(self.runs, bool) or not isinstance(self.runs, int) or not 1 <= self.runs <= 10_000:
            raise ValueError("runs must be an integer from 1 through 10,000")
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers <= 0:
            raise ValueError("workers must be a positive integer")
        ablations = tuple(self.ablations)
        if not ablations or len(set(ablations)) != len(ablations) or any(item not in ALL for item in ablations):
            raise ValueError("ablations must be nonempty, unique canonical ablation names")
        if (
            isinstance(self.replay_run_id, bool)
            or not isinstance(self.replay_run_id, int)
            or not 0 <= self.replay_run_id < self.runs
        ):
            raise ValueError("replay_run_id must select a requested run")
        if self.replay_ablation not in ablations:
            raise ValueError("replay_ablation must select a requested ablation")
        object.__setattr__(self, "ablations", ablations)


@dataclass(frozen=True, slots=True)
class MetricSummary:
    sample_count: int
    failure_count: int
    mean: float | None
    std: float | None
    p05: float | None
    p50: float | None
    p95: float | None


@dataclass(frozen=True, slots=True)
class Distribution:
    bin_edges: tuple[float, ...]
    counts: tuple[int, ...]
    failure_count: int


@dataclass(frozen=True, slots=True)
class AblationAggregate:
    detection: MetricSummary
    detection_distribution: Distribution
    rmse: MetricSummary
    rmse_distribution: Distribution
    availability: MetricSummary
    availability_distribution: Distribution
    accepted_false_alarms: MetricSummary
    accepted_false_alarms_distribution: Distribution
    false_track_probability: float


@dataclass(frozen=True, slots=True)
class PairedDelta:
    ablation: str
    detection_time: MetricSummary
    position_rmse: MetricSummary
    track_availability: MetricSummary
    accepted_false_alarms: MetricSummary
    detection_failure_rate_delta: float
    rmse_failure_rate_delta: float
    false_track_probability_delta: float


@dataclass(frozen=True, slots=True)
class CampaignResult:
    request: CampaignRequest
    runs: tuple[RunMetrics, ...]
    aggregates: dict[str, AblationAggregate]
    paired_deltas: dict[str, PairedDelta]
    replay: RunResult
    elapsed_s: float
    workers: int

    def without_runtime(self) -> CampaignResult:
        """Return deterministic campaign content without execution-environment metadata."""

        return replace(self, request=replace(self.request, workers=1), elapsed_s=0.0, workers=1)


def aggregate_runs(runs: tuple[RunMetrics, ...]) -> dict[str, AblationAggregate]:
    """Compute summaries and bounded distributions from metric-only worker results."""

    grouped: dict[str, list[RunMetrics]] = {}
    for run in runs:
        grouped.setdefault(run.ablation, []).append(run)
    return {
        ablation: _aggregate_one(tuple(metrics))
        for ablation, metrics in sorted(grouped.items())
    }


def run_campaign(
    request: CampaignRequest,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> CampaignResult:
    """Run every requested sensor set, retaining only a separately verified replay."""

    started = perf_counter()
    jobs = [(run_id, ablation) for ablation in request.ablations for run_id in range(request.runs)]
    metrics = _run_metrics(request, jobs, progress, cancelled)
    ordered_metrics = tuple(sorted(metrics, key=lambda item: (item.ablation, item.run_id)))
    replay_result = run_simulation(
        request.config,
        request.root_seed,
        request.replay_run_id,
        request.replay_ablation,
        keep_replay=True,
    )
    expected = next(
        item
        for item in ordered_metrics
        if item.run_id == request.replay_run_id and item.ablation == request.replay_ablation
    )
    if replay_result.metrics != expected:
        raise CampaignFailed(request.replay_run_id, request.replay_ablation, "ReplayMismatch")
    return CampaignResult(
        request=request,
        runs=ordered_metrics,
        aggregates=aggregate_runs(ordered_metrics),
        paired_deltas=_paired_deltas(ordered_metrics),
        replay=replay_result,
        elapsed_s=perf_counter() - started,
        workers=request.workers,
    )


def _run_metrics(
    request: CampaignRequest,
    jobs: list[tuple[int, str]],
    progress: Callable[[int, int], None] | None,
    cancelled: Callable[[], bool] | None,
) -> list[RunMetrics]:
    if request.workers == 1:
        results: list[RunMetrics] = []
        for completed, (run_id, ablation) in enumerate(jobs, start=1):
            if cancelled is not None and cancelled():
                raise CampaignCancelled()
            try:
                results.append(_run_metric(request.config, request.root_seed, run_id, ablation))
            except Exception as exc:
                raise CampaignFailed(run_id, ablation, type(exc).__name__) from exc
            if progress is not None:
                progress(completed, len(jobs))
        return results

    completed = 0
    submitted = 0
    results: list[RunMetrics] = []
    futures: dict[Future[RunMetrics], tuple[int, str]] = {}
    executor = ProcessPoolExecutor(max_workers=request.workers)
    try:
        while submitted < len(jobs) or futures:
            if cancelled is not None and cancelled():
                _cancel(futures)
                raise CampaignCancelled()
            while submitted < len(jobs) and len(futures) < 2 * request.workers:
                run_id, ablation = jobs[submitted]
                future = executor.submit(_run_metric, request.config, request.root_seed, run_id, ablation)
                futures[future] = (run_id, ablation)
                submitted += 1
            if not futures:
                continue
            done, _ = wait(futures, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                run_id, ablation = futures.pop(future)
                try:
                    results.append(future.result())
                except Exception as exc:
                    _cancel(futures)
                    raise CampaignFailed(run_id, ablation, type(exc).__name__) from exc
                completed += 1
                if progress is not None:
                    progress(completed, len(jobs))
    except Exception:
        _cancel(futures)
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
        return results


def _run_metric(config: SimulatorConfig, root_seed: int, run_id: int, ablation: str) -> RunMetrics:
    """Picklable worker entry point that deliberately returns metric data only."""

    return run_simulation(config, root_seed, run_id, ablation).metrics


def _cancel(futures: dict[Future[RunMetrics], tuple[int, str]]) -> None:
    for future in futures:
        future.cancel()


def _aggregate_one(runs: tuple[RunMetrics, ...]) -> AblationAggregate:
    detection_values = tuple(run.detection_time_s for run in runs)
    rmse_values = tuple(run.position_rmse_m for run in runs)
    availability_values = tuple(run.track_availability for run in runs)
    false_alarm_values = tuple(run.accepted_false_alarms_per_min for run in runs)
    return AblationAggregate(
        detection=_summary(detection_values),
        detection_distribution=_distribution(detection_values),
        rmse=_summary(rmse_values),
        rmse_distribution=_distribution(rmse_values),
        availability=_summary(availability_values),
        availability_distribution=_distribution(availability_values),
        accepted_false_alarms=_summary(false_alarm_values),
        accepted_false_alarms_distribution=_distribution(false_alarm_values),
        false_track_probability=sum(run.false_track for run in runs) / len(runs),
    )


def _summary(values: tuple[float | None, ...]) -> MetricSummary:
    finite = _finite(values)
    failure_count = len(values) - len(finite)
    if not finite:
        return MetricSummary(0, failure_count, None, None, None, None, None)
    array = np.asarray(finite, dtype=np.float64)
    return MetricSummary(
        sample_count=len(finite),
        failure_count=failure_count,
        mean=float(np.mean(array)),
        std=float(np.std(array)),
        p05=float(np.percentile(array, 5)),
        p50=float(np.percentile(array, 50)),
        p95=float(np.percentile(array, 95)),
    )


def _distribution(values: tuple[float | None, ...]) -> Distribution:
    finite = _finite(values)
    failure_count = len(values) - len(finite)
    if not finite:
        return Distribution((), (), failure_count)
    minimum, maximum = min(finite), max(finite)
    bins = min(30, max(1, int(np.ceil(np.sqrt(len(finite))))))
    if minimum == maximum:
        edges = np.array([minimum - 0.5, maximum + 0.5], dtype=np.float64)
    else:
        edges = np.linspace(minimum, maximum, bins + 1)
    counts, edges = np.histogram(np.asarray(finite, dtype=np.float64), bins=edges)
    return Distribution(tuple(float(item) for item in edges), tuple(int(item) for item in counts), failure_count)


def _paired_deltas(runs: tuple[RunMetrics, ...]) -> dict[str, PairedDelta]:
    by_ablation = {ablation: {run.run_id: run for run in runs if run.ablation == ablation} for ablation in ALL}
    full = by_ablation["full"]
    if not full:
        return {}
    result: dict[str, PairedDelta] = {}
    for ablation in ALL:
        if ablation == "full" or not by_ablation[ablation]:
            continue
        pairs = [
            (full[run_id], by_ablation[ablation][run_id])
            for run_id in sorted(set(full) & set(by_ablation[ablation]))
        ]
        result[ablation] = PairedDelta(
            ablation=ablation,
            detection_time=_paired_summary(pairs, "detection_time_s"),
            position_rmse=_paired_summary(pairs, "position_rmse_m"),
            track_availability=_paired_summary(pairs, "track_availability"),
            accepted_false_alarms=_paired_summary(pairs, "accepted_false_alarms_per_min"),
            detection_failure_rate_delta=_failure_rate(pairs, "detection_time_s"),
            rmse_failure_rate_delta=_failure_rate(pairs, "position_rmse_m"),
            false_track_probability_delta=(
                sum(ablated.false_track for _, ablated in pairs) - sum(baseline.false_track for baseline, _ in pairs)
            )
            / len(pairs),
        )
    return result


def _paired_summary(pairs: list[tuple[RunMetrics, RunMetrics]], field: str) -> MetricSummary:
    values: list[float | None] = []
    for baseline, ablated in pairs:
        baseline_value = getattr(baseline, field)
        ablated_value = getattr(ablated, field)
        values.append(
            None
            if _is_failure(baseline_value) or _is_failure(ablated_value)
            else float(ablated_value) - float(baseline_value)
        )
    return _summary(tuple(values))


def _failure_rate(pairs: list[tuple[RunMetrics, RunMetrics]], field: str) -> float:
    return (
        sum(_is_failure(getattr(ablated, field)) for _, ablated in pairs)
        - sum(_is_failure(getattr(baseline, field)) for baseline, _ in pairs)
    ) / len(pairs)


def _finite(values: tuple[float | None, ...]) -> tuple[float, ...]:
    return tuple(float(value) for value in values if not _is_failure(value))


def _is_failure(value: float | None) -> bool:
    return value is None or not np.isfinite(value)


__all__ = [
    "ALL",
    "AblationAggregate",
    "CampaignCancelled",
    "CampaignFailed",
    "CampaignRequest",
    "CampaignResult",
    "Distribution",
    "MetricSummary",
    "PairedDelta",
    "aggregate_runs",
    "run_campaign",
]
