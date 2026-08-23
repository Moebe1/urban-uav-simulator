from __future__ import annotations

import numpy as np

from uavsim.config import FusionConfig
from uavsim.contracts import FusionObservation, Modality, SensorNode

WORLD_SIZE = (200.0, 200.0, 120.0)
NODES = (
    SensorNode(sensor_id="west", position=np.array([0.0, 50.0, 0.0])),
    SensorNode(sensor_id="south", position=np.array([50.0, 0.0, 0.0])),
    SensorNode(sensor_id="lidar", position=np.array([0.0, 0.0, 0.0])),
)


def _config() -> FusionConfig:
    return FusionConfig(
        acceleration_std_mps2=2.0,
        bearing_gate=9.21,
        position_gate=11.34,
        confirmation_updates=3,
        confirmation_interval_s=2.0,
        coast_s=3.0,
    )


def _lidar(timestamp: float, position: list[float]) -> FusionObservation:
    return FusionObservation(
        timestamp=timestamp,
        sensor_id="lidar",
        modality=Modality.LIDAR,
        measurement=np.array(position),
        covariance=np.eye(3) * 0.1,
        confidence=0.9,
    )


def _triangulating_bearings(timestamp: float = 0.0) -> list[FusionObservation]:
    elevation = np.arctan2(25.0, 50.0)
    covariance = np.eye(2) * 0.001
    return [
        FusionObservation(timestamp, "west", Modality.CAMERA, np.array([0.0, elevation]), covariance, 0.9),
        FusionObservation(timestamp, "south", Modality.CAMERA, np.array([np.pi / 2.0, elevation]), covariance, 0.9),
    ]


def test_lidar_initializes_position_with_zero_velocity() -> None:
    """Catches LiDAR initialization that changes its measured position or invents velocity."""

    from uavsim.fusion.ekf import Tracker

    tracker = Tracker(_config(), NODES, world_size_m=WORLD_SIZE)
    estimate = tracker.process(0.0, [_lidar(0.0, [50.0, 60.0, 30.0])])

    assert estimate is not None
    np.testing.assert_allclose(estimate.state, [50.0, 60.0, 30.0, 0.0, 0.0, 0.0])
    assert not estimate.confirmed


def test_two_separated_bearings_initialize_without_lidar() -> None:
    """Catches a bearing-only tracker that cannot form a 3D initial position."""

    from uavsim.fusion.ekf import Tracker

    tracker = Tracker(_config(), NODES, world_size_m=WORLD_SIZE)
    estimate = tracker.process(0.0, _triangulating_bearings())

    assert estimate is not None
    np.testing.assert_allclose(estimate.state[:3], [50.0, 50.0, 25.0], atol=0.5)


def test_bearing_initialization_excludes_nonmatching_timestamps_and_records_outcomes() -> None:
    """Catches stale or future bearings contributing to the synchronized initialization solve."""

    from uavsim.fusion.ekf import Tracker

    tracker = Tracker(_config(), NODES, world_size_m=WORLD_SIZE)
    west, south = _triangulating_bearings(timestamp=1.0)
    stale = FusionObservation(0.0, "west", Modality.CAMERA, west.measurement, west.covariance, 1.0)
    future = FusionObservation(2.0, "south", Modality.CAMERA, south.measurement, south.covariance, 1.0)

    estimate = tracker.process(1.0, [stale, west, south, future])

    assert estimate is not None
    np.testing.assert_allclose(estimate.state[:3], [50.0, 50.0, 25.0], atol=0.5)
    assert [outcome.accepted for outcome in tracker.last_associations] == [False, True, True, False]
    assert [outcome.reason for outcome in tracker.last_associations] == ["stale", "initialized", "initialized", "stale"]


def test_bearing_initialization_selects_one_highest_confidence_observation_per_sensor() -> None:
    """Catches duplicate bearing clutter overweighting the least-squares initialization point."""

    from uavsim.fusion.ekf import Tracker

    tracker = Tracker(_config(), NODES, world_size_m=WORLD_SIZE)
    west, south = _triangulating_bearings()
    duplicate_clutter = FusionObservation(
        0.0,
        "west",
        Modality.CAMERA,
        np.array([np.pi / 2.0, 0.0]),
        west.covariance,
        0.1,
    )

    estimate = tracker.process(0.0, [duplicate_clutter, west, south])

    assert estimate is not None
    np.testing.assert_allclose(estimate.state[:3], [50.0, 50.0, 25.0], atol=0.5)
    assert [outcome.accepted for outcome in tracker.last_associations] == [False, True, True]
    assert [outcome.reason for outcome in tracker.last_associations] == ["not_selected", "initialized", "initialized"]


def test_triangulation_rejects_solution_outside_supplied_world_bounds() -> None:
    """Catches accepting a mathematically valid ray intersection below the configured world."""

    from uavsim.fusion.initialization import triangulate_bearings

    below_ground = [
        FusionObservation(0.0, "west", Modality.CAMERA, np.array([0.0, -np.pi / 4.0]), np.eye(2), 0.9),
        FusionObservation(0.0, "south", Modality.CAMERA, np.array([np.pi / 2.0, -np.pi / 4.0]), np.eye(2), 0.9),
    ]

    assert triangulate_bearings(below_ground, NODES, WORLD_SIZE) is None


def test_triangulation_rejects_rays_below_five_degree_separation() -> None:
    """Catches accepting a poorly conditioned position estimate below the minimum ray angle."""

    from uavsim.fusion.initialization import triangulate_bearings

    nearly_parallel = [
        FusionObservation(0.0, "west", Modality.CAMERA, np.array([0.0, 0.0]), np.eye(2), 0.9),
        FusionObservation(0.0, "south", Modality.CAMERA, np.array([np.deg2rad(1.0), 0.0]), np.eye(2), 0.9),
    ]

    assert triangulate_bearings(nearly_parallel, NODES, WORLD_SIZE) is None


def test_triangulation_accepts_rays_well_above_five_degree_separation() -> None:
    """Catches rejecting a stable, well-separated 3D bearing intersection."""

    from uavsim.fusion.initialization import triangulate_bearings

    position = triangulate_bearings(_triangulating_bearings(), NODES, WORLD_SIZE)

    assert position is not None
    np.testing.assert_allclose(position, [50.0, 50.0, 25.0], atol=0.5)


def test_track_confirms_then_coasts_and_expires() -> None:
    """Catches missed confirmation, missing coast output, or a track retained beyond coast_s."""

    from uavsim.fusion.ekf import Tracker

    config = _config()
    tracker = Tracker(config, NODES, world_size_m=WORLD_SIZE)
    tracker.process(0.0, [_lidar(0.0, [50.0, 50.0, 25.0])])
    tracker.process(0.5, [_lidar(0.5, [50.0, 50.0, 25.0])])
    confirmed = tracker.process(1.0, [_lidar(1.0, [50.0, 50.0, 25.0])])

    assert confirmed is not None
    assert confirmed.confirmed
    coasting = tracker.process(1.0 + config.coast_s - 0.01, [])
    assert coasting is not None
    assert not coasting.association_accepted
    assert tracker.process(1.0 + config.coast_s + 0.01, []) is None
    assert tracker.current is None
