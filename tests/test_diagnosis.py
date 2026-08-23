"""Evaluator-side divergence diagnosis for replayed runs."""

from __future__ import annotations

import numpy as np

from uavsim.contracts import Modality, TrackEstimate, TruthSample
from uavsim.evaluation.diagnosis import diagnose_run
from uavsim.evaluation.metrics import EvaluatedAssociation
from uavsim.geometry import Building


def _truth(timestamp: float, position: tuple[float, float, float]) -> TruthSample:
    return TruthSample(timestamp=timestamp, uav_id="uav-1", state=np.array([*position, 0.0, 0.0, 0.0]))


def _estimate(timestamp: float, position: tuple[float, float, float], *, accepted: bool) -> TrackEstimate:
    return TrackEstimate(
        timestamp=timestamp,
        state=np.array([*position, 0.0, 0.0, 0.0]),
        covariance=np.eye(6),
        confirmed=True,
        update_sensor_id="central-mast" if accepted else None,
        innovation_distance=1.0 if accepted else None,
        association_accepted=accepted,
    )


def _association(timestamp: float, *, accepted: bool, reason: str, is_clutter: bool = False) -> EvaluatedAssociation:
    return EvaluatedAssociation(
        input_index=0,
        timestamp=timestamp,
        sensor_id="south-west",
        modality=Modality.CAMERA,
        accepted=accepted,
        innovation_distance=None if not accepted else 1.0,
        reason=reason,
        is_clutter=is_clutter,
    )


LIDAR_POSITION = (100.0, 100.0, 48.0)


def test_accurate_run_reports_no_divergence_episodes() -> None:
    truth = [_truth(t, (50.0 + t, 50.0, 30.0)) for t in (0.0, 1.0, 2.0)]
    estimates = [_estimate(t, (50.0 + t, 51.0, 30.0), accepted=True) for t in (0.0, 1.0, 2.0)]

    diagnosis = diagnose_run(truth, estimates, [], buildings=(), lidar_position=LIDAR_POSITION, threshold_m=20.0)

    assert diagnosis.episodes == ()


def test_divergence_episode_reports_span_peak_and_coasting() -> None:
    truth = [_truth(float(t), (50.0, 50.0, 30.0)) for t in range(6)]
    estimates = [
        _estimate(0.0, (50.0, 52.0, 30.0), accepted=True),
        _estimate(1.0, (50.0, 90.0, 30.0), accepted=False),
        _estimate(2.0, (50.0, 120.0, 30.0), accepted=False),
        _estimate(3.0, (50.0, 150.0, 30.0), accepted=False),
        _estimate(4.0, (50.0, 100.0, 30.0), accepted=True),
        _estimate(5.0, (50.0, 52.0, 30.0), accepted=True),
    ]
    associations = [
        _association(2.0, accepted=False, reason="out_of_gate"),
        _association(3.0, accepted=True, reason="accepted", is_clutter=True),
    ]

    diagnosis = diagnose_run(
        truth, estimates, associations, buildings=(), lidar_position=LIDAR_POSITION, threshold_m=20.0
    )

    assert len(diagnosis.episodes) == 1
    episode = diagnosis.episodes[0]
    assert episode.start_s == 1.0
    assert episode.end_s == 4.0
    assert episode.peak_error_m == 100.0
    assert 0.7 < episode.coast_fraction <= 0.8
    assert episode.out_of_gate_rejections == 1
    assert episode.accepted_clutter == 1


def test_episode_reports_lidar_occlusion_fraction() -> None:
    # A building wall between the mast and the drone for the whole episode.
    wall = Building(x_min=70.0, x_max=80.0, y_min=0.0, y_max=200.0, height=120.0)
    truth = [_truth(float(t), (50.0, 100.0, 30.0)) for t in range(3)]
    estimates = [_estimate(float(t), (50.0, 160.0, 30.0), accepted=False) for t in range(3)]

    diagnosis = diagnose_run(
        truth, estimates, [], buildings=(wall,), lidar_position=LIDAR_POSITION, threshold_m=20.0
    )

    assert len(diagnosis.episodes) == 1
    assert diagnosis.episodes[0].lidar_occluded_fraction == 1.0


def test_initialization_facts_report_method_and_error() -> None:
    truth = [_truth(0.0, (50.0, 50.0, 30.0)), _truth(1.0, (51.0, 50.0, 30.0))]
    estimates = [_estimate(1.0, (51.0, 80.0, 30.0), accepted=True)]

    diagnosis = diagnose_run(truth, estimates, [], buildings=(), lidar_position=LIDAR_POSITION, threshold_m=20.0)

    assert diagnosis.initialization is not None
    assert diagnosis.initialization.time_s == 1.0
    assert diagnosis.initialization.method == "lidar"
    assert diagnosis.initialization.initial_error_m == 30.0


def test_no_estimates_yields_empty_diagnosis() -> None:
    truth = [_truth(0.0, (50.0, 50.0, 30.0))]

    diagnosis = diagnose_run(truth, [], [], buildings=(), lidar_position=LIDAR_POSITION, threshold_m=20.0)

    assert diagnosis.initialization is None
    assert diagnosis.episodes == ()
