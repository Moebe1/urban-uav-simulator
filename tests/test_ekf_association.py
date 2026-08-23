from __future__ import annotations

import numpy as np

from uavsim.config import FusionConfig
from uavsim.contracts import FusionObservation, Modality, SensorNode


def _config() -> FusionConfig:
    return FusionConfig(
        acceleration_std_mps2=2.0,
        bearing_gate=9.21,
        position_gate=11.34,
        confirmation_updates=3,
        confirmation_interval_s=2.0,
        coast_s=3.0,
    )


def _nodes() -> tuple[SensorNode, ...]:
    return (
        SensorNode(sensor_id="a", position=np.array([0.0, 0.0, 0.0])),
        SensorNode(sensor_id="b", position=np.array([0.0, 200.0, 0.0])),
    )


def _lidar(position: list[float]) -> FusionObservation:
    return FusionObservation(
        timestamp=0.0,
        sensor_id="a",
        modality=Modality.LIDAR,
        measurement=np.array(position),
        covariance=np.eye(3) * 0.1,
        confidence=0.9,
    )


def _bearing(sensor_id: str, azimuth: float, elevation: float = 0.34, confidence: float = 0.9) -> FusionObservation:
    return FusionObservation(
        timestamp=1.0,
        sensor_id=sensor_id,
        modality=Modality.CAMERA,
        measurement=np.array([azimuth, elevation]),
        covariance=np.eye(2) * 0.001,
        confidence=confidence,
    )


def _initialized_tracker():
    from uavsim.fusion.ekf import Tracker

    tracker = Tracker(_config(), _nodes(), world_size_m=(200.0, 200.0, 120.0))
    tracker.process(0.0, [_lidar([50.0, 50.0, 25.0])])
    return tracker


def test_tracker_accepts_nearest_in_gate_observation_only() -> None:
    """Catches selection of a gated candidate with a worse innovation score."""

    tracker = _initialized_tracker()

    estimate = tracker.process(1.0, [_bearing("b", 1.8, confidence=1.0), _bearing("a", np.pi / 4.0)])

    assert estimate is not None
    assert estimate.update_sensor_id == "a"
    assert estimate.association_accepted is True


def test_tracker_rejects_out_of_gate_lidar() -> None:
    """Catches a position measurement outside its configured chi-square gate updating a track."""

    tracker = _initialized_tracker()
    rejected = FusionObservation(
        timestamp=1.0,
        sensor_id="a",
        modality=Modality.LIDAR,
        measurement=np.array([190.0, 190.0, 100.0]),
        covariance=np.eye(3) * 0.1,
        confidence=1.0,
    )

    estimate = tracker.process(1.0, [rejected])

    assert estimate is not None
    assert estimate.update_sensor_id is None
    assert estimate.association_accepted is False


def test_tracker_breaks_equal_scores_by_sensor_id_and_updates_once_per_modality() -> None:
    """Catches input-order-dependent association or applying two camera observations at one timestamp."""

    from uavsim.fusion.ekf import Tracker

    nodes = (
        SensorNode(sensor_id="a", position=np.array([0.0, 0.0, 0.0])),
        SensorNode(sensor_id="b", position=np.array([0.0, 0.0, 0.0])),
    )
    tracker = Tracker(_config(), nodes, world_size_m=(200.0, 200.0, 120.0))
    tracker.process(0.0, [_lidar([50.0, 50.0, 25.0])])

    estimate = tracker.process(1.0, [_bearing("b", np.pi / 4.0), _bearing("a", np.pi / 4.0)])

    assert estimate is not None
    assert estimate.update_sensor_id == "a"


def test_tracker_uses_confidence_adjusted_innovation_score() -> None:
    """Catches ranking by raw innovation rather than the required confidence-adjusted score."""

    from uavsim.fusion.ekf import Tracker

    nodes = (
        SensorNode(sensor_id="a", position=np.array([0.0, 0.0, 0.0])),
        SensorNode(sensor_id="b", position=np.array([0.0, 0.0, 0.0])),
    )
    tracker = Tracker(_config(), nodes, world_size_m=(200.0, 200.0, 120.0))
    tracker.process(0.0, [_lidar([50.0, 50.0, 25.0])])
    elevation = np.arctan2(25.0, np.hypot(50.0, 50.0))

    estimate = tracker.process(
        1.0,
        [
            _bearing("a", np.pi / 4.0 + 0.02, elevation=elevation, confidence=0.05),
            _bearing("b", np.pi / 4.0 + 0.04, elevation=elevation, confidence=1.0),
        ],
    )

    assert estimate is not None
    assert estimate.update_sensor_id == "b"


def test_tracker_wraps_azimuth_innovation_across_pi_boundary() -> None:
    """Catches treating two nearly equal bearings on opposite sides of pi as far apart."""

    from uavsim.fusion.ekf import Tracker

    nodes = (SensorNode(sensor_id="a", position=np.array([100.0, 100.0, 0.0])),)
    tracker = Tracker(_config(), nodes, world_size_m=(200.0, 200.0, 120.0))
    tracker.process(0.0, [_lidar([50.0, 100.5, 25.0])])
    elevation = np.arctan2(25.0, np.hypot(-50.0, 0.5))
    observation = FusionObservation(
        timestamp=1.0,
        sensor_id="a",
        modality=Modality.CAMERA,
        measurement=np.array([-np.pi + np.arctan(0.01), elevation]),
        covariance=np.eye(2) * 0.001,
        confidence=0.9,
    )

    estimate = tracker.process(1.0, [observation])

    assert estimate is not None
    assert estimate.update_sensor_id == "a"
    assert estimate.association_accepted


def test_tracker_retains_an_outcome_for_every_multi_modality_input() -> None:
    """Catches the estimate's final update overwriting accepted camera or rejected-input audit data."""

    tracker = _initialized_tracker()
    rejected_camera = _bearing("b", 1.8, confidence=1.0)
    accepted_camera = _bearing("a", np.pi / 4.0)
    accepted_lidar = FusionObservation(
        timestamp=1.0,
        sensor_id="a",
        modality=Modality.LIDAR,
        measurement=np.array([50.0, 50.0, 25.0]),
        covariance=np.eye(3) * 0.1,
        confidence=0.9,
    )

    tracker.process(1.0, [rejected_camera, accepted_camera, accepted_lidar])

    outcomes = tracker.last_associations
    assert [outcome.input_index for outcome in outcomes] == [0, 1, 2]
    assert [outcome.accepted for outcome in outcomes] == [False, True, True]
    assert [outcome.reason for outcome in outcomes] == ["out_of_gate", "accepted", "accepted"]
    assert all(outcome.innovation_distance is not None for outcome in outcomes)
