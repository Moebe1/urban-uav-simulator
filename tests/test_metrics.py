from __future__ import annotations

import numpy as np
import pytest

from uavsim.contracts import Modality, TrackEstimate, TruthSample
from uavsim.evaluation.metrics import EvaluatedAssociation, evaluate_run


def test_detection_time_requires_confirmation_and_twenty_metre_error() -> None:
    metrics = evaluate_run(
        _truth(),
        (
            _estimate(3.4, confirmed=False, position=(0.0, 0.0, 0.0)),
            _estimate(3.4, confirmed=True, position=(20.1, 0.0, 0.0)),
            _estimate(3.5, confirmed=True, position=(20.0, 0.0, 0.0)),
        ),
        (),
        0.1,
        20.0,
        60.0,
        0,
        "full",
    )

    assert metrics.detection_time_s == 3.5


def test_false_alarm_rate_counts_only_accepted_clutter() -> None:
    metrics = evaluate_run(
        _truth(duration_s=120.0),
        (),
        _associations(accepted_clutter=3, rejected_clutter=9),
        0.1,
        20.0,
        120.0,
        0,
        "full",
    )

    assert metrics.accepted_false_alarms_per_min == 1.5


def test_confirmed_track_that_never_approaches_truth_is_false_track() -> None:
    metrics = evaluate_run(
        _truth(),
        tuple(_estimate(timestamp, confirmed=True, position=(100.0, 0.0, 0.0)) for timestamp in (0.0, 0.1)),
        (),
        0.1,
        20.0,
        60.0,
        0,
        "full",
    )

    assert metrics.false_track is True
    assert metrics.detection_time_s is None


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
def test_evaluate_run_rejects_invalid_time_step(value: float) -> None:
    with pytest.raises(ValueError, match="time_step_s must be finite and greater than zero"):
        _evaluate_with(time_step_s=value)


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
def test_evaluate_run_rejects_invalid_duration(value: float) -> None:
    with pytest.raises(ValueError, match="duration_s must be finite and greater than zero"):
        _evaluate_with(duration_s=value)


def _truth(duration_s: float = 60.0) -> tuple[TruthSample, ...]:
    return tuple(
        TruthSample(timestamp=round(index * 0.1, 1), state=np.zeros(6))
        for index in range(round(duration_s / 0.1) + 1)
    )


def _estimate(timestamp: float, confirmed: bool, position: tuple[float, float, float]) -> TrackEstimate:
    return TrackEstimate(
        timestamp=timestamp,
        state=np.array((*position, 0.0, 0.0, 0.0)),
        covariance=np.eye(6),
        confirmed=confirmed,
    )


def _associations(accepted_clutter: int, rejected_clutter: int) -> tuple[EvaluatedAssociation, ...]:
    accepted = tuple(
        EvaluatedAssociation(index, 0.0, "sensor", Modality.LIDAR, True, 0.0, "updated", True)
        for index in range(accepted_clutter)
    )
    rejected = tuple(
        EvaluatedAssociation(index, 0.0, "sensor", Modality.LIDAR, False, None, "out_of_gate", True)
        for index in range(rejected_clutter)
    )
    return accepted + rejected


def _evaluate_with(time_step_s: float = 0.1, duration_s: float = 60.0) -> None:
    evaluate_run(_truth(), (), (), time_step_s, 20.0, duration_s, 0, "full")
