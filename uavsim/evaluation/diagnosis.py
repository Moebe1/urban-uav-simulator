"""Evaluator-only divergence diagnosis for one replayed run.

Everything here reports observable facts (coasting, rejections, accepted
clutter, LiDAR occlusion, initialization error) joined from data the
evaluator already holds. It never infers intent and never feeds fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from ..contracts import TrackEstimate, TruthSample
from ..geometry import line_of_sight
from .metrics import EvaluatedAssociation

MAX_EPISODES = 20


@dataclass(frozen=True, slots=True)
class InitializationFacts:
    time_s: float
    method: str
    initial_error_m: float | None


@dataclass(frozen=True, slots=True)
class DivergenceEpisode:
    start_s: float
    end_s: float
    peak_error_m: float
    coast_fraction: float
    out_of_gate_rejections: int
    accepted_clutter: int
    lidar_occluded_fraction: float | None


@dataclass(frozen=True, slots=True)
class RunDiagnosis:
    initialization: InitializationFacts | None
    episodes: tuple[DivergenceEpisode, ...]


def diagnose_run(
    truth: Sequence[TruthSample],
    estimates: Sequence[TrackEstimate],
    associations: Sequence[EvaluatedAssociation],
    *,
    buildings: Iterable[object],
    lidar_position: tuple[float, float, float] | None,
    threshold_m: float,
) -> RunDiagnosis:
    """Report initialization facts and error-above-threshold episodes."""

    truth_by_time = {sample.timestamp: sample for sample in truth}
    buildings = tuple(buildings)

    initialization: InitializationFacts | None = None
    if estimates:
        first = estimates[0]
        truth_sample = truth_by_time.get(first.timestamp)
        initialization = InitializationFacts(
            time_s=first.timestamp,
            method="lidar" if first.update_sensor_id is not None else "bearings",
            initial_error_m=None if truth_sample is None else _error_m(truth_sample, first),
        )

    episodes: list[DivergenceEpisode] = []
    current: list[tuple[TruthSample, TrackEstimate, float]] = []
    for estimate in estimates:
        truth_sample = truth_by_time.get(estimate.timestamp)
        if truth_sample is None:
            continue
        error = _error_m(truth_sample, estimate)
        if error > threshold_m:
            current.append((truth_sample, estimate, error))
        elif current:
            episodes.append(_episode(current, associations, buildings, lidar_position))
            current = []
    if current:
        episodes.append(_episode(current, associations, buildings, lidar_position))

    return RunDiagnosis(initialization=initialization, episodes=tuple(episodes[:MAX_EPISODES]))


def _episode(
    samples: Sequence[tuple[TruthSample, TrackEstimate, float]],
    associations: Sequence[EvaluatedAssociation],
    buildings: tuple[object, ...],
    lidar_position: tuple[float, float, float] | None,
) -> DivergenceEpisode:
    start = samples[0][1].timestamp
    end = samples[-1][1].timestamp
    coasting = sum(1 for _, estimate, _ in samples if not estimate.association_accepted)
    in_window = [item for item in associations if start <= item.timestamp <= end]
    occluded_fraction: float | None = None
    if lidar_position is not None:
        origin = np.asarray(lidar_position, dtype=np.float64)
        blocked = sum(
            0 if line_of_sight(origin, truth_sample.state[:3], buildings) else 1
            for truth_sample, _, _ in samples
        )
        occluded_fraction = blocked / len(samples)
    return DivergenceEpisode(
        start_s=start,
        end_s=end,
        peak_error_m=max(error for _, _, error in samples),
        coast_fraction=coasting / len(samples),
        out_of_gate_rejections=sum(1 for item in in_window if item.reason == "out_of_gate"),
        accepted_clutter=sum(1 for item in in_window if item.accepted and item.is_clutter),
        lidar_occluded_fraction=occluded_fraction,
    )


def _error_m(truth_sample: TruthSample, estimate: TrackEstimate) -> float:
    return float(np.linalg.norm(truth_sample.state[:3] - estimate.state[:3]))


__all__ = ["DivergenceEpisode", "InitializationFacts", "RunDiagnosis", "diagnose_run"]
