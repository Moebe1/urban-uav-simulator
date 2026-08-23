"""Per-run tracking metrics computed outside the fusion boundary."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import Modality, TrackEstimate, TruthSample


@dataclass(frozen=True, slots=True)
class EvaluatedAssociation:
    """A fusion outcome paired with evaluator-only clutter metadata."""

    input_index: int
    timestamp: float
    sensor_id: str
    modality: Modality
    accepted: bool
    innovation_distance: float | None
    reason: str
    is_clutter: bool


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Metrics for one simulation run and ablation."""

    run_id: int
    ablation: str
    detection_time_s: float | None
    position_rmse_m: float | None
    track_availability: float
    accepted_false_alarms_per_min: float
    false_track: bool


def evaluate_run(
    truth: tuple[TruthSample, ...],
    estimates: tuple[TrackEstimate, ...],
    associations: tuple[EvaluatedAssociation, ...],
    time_step_s: float,
    valid_detection_error_m: float,
    duration_s: float,
    run_id: int,
    ablation: str,
) -> RunMetrics:
    """Calculate run metrics from fixed-grid truth and tracker outputs."""

    if not np.isfinite(time_step_s) or time_step_s <= 0.0:
        raise ValueError("time_step_s must be finite and greater than zero")
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and greater than zero")

    truth_by_index = {_sample_index(sample.timestamp, time_step_s): sample for sample in truth}
    estimates_by_index = {
        _sample_index(estimate.timestamp, time_step_s): estimate for estimate in estimates
    }
    confirmed_errors: dict[int, float] = {}
    for sample_index, estimate in estimates_by_index.items():
        sample = truth_by_index.get(sample_index)
        if sample is None or not estimate.confirmed:
            continue
        confirmed_errors[sample_index] = float(np.linalg.norm(estimate.state[:3] - sample.state[:3]))

    valid_indices = sorted(
        index for index, error in confirmed_errors.items() if error <= valid_detection_error_m
    )
    detection_index = valid_indices[0] if valid_indices else None
    detection_time_s = truth_by_index[detection_index].timestamp if detection_index is not None else None

    position_rmse_m = (
        float(np.sqrt(np.mean(np.square(tuple(confirmed_errors.values()))))) if confirmed_errors else None
    )
    if detection_index is None:
        track_availability = 0.0
    else:
        availability_indices = [index for index in truth_by_index if index >= detection_index]
        confirmed_count = sum(index in confirmed_errors for index in availability_indices)
        track_availability = confirmed_count / len(availability_indices)

    accepted_false_alarms = sum(item.accepted and item.is_clutter for item in associations)
    accepted_false_alarms_per_min = accepted_false_alarms / (duration_s / 60.0)
    false_track = bool(confirmed_errors) and detection_index is None
    return RunMetrics(
        run_id=run_id,
        ablation=ablation,
        detection_time_s=detection_time_s,
        position_rmse_m=position_rmse_m,
        track_availability=track_availability,
        accepted_false_alarms_per_min=accepted_false_alarms_per_min,
        false_track=false_track,
    )


def _sample_index(timestamp: float, time_step_s: float) -> int:
    return round(timestamp / time_step_s)


__all__ = ["EvaluatedAssociation", "RunMetrics", "evaluate_run"]
