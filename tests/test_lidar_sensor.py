from __future__ import annotations

import numpy as np

from uavsim.config import LidarConfig
from uavsim.contracts import Modality, TruthSample
from uavsim.geometry import Building, World
from uavsim.sensors.lidar import LidarSensor


def test_lidar_position_noise_is_seed_reproducible_and_range_scaled() -> None:
    """Catches a LiDAR model with unstable noise or a range-invariant covariance."""

    lidar = LidarSensor(sensor_id="lidar-1", position=np.zeros(3), config=_lidar_config())
    clear_world = World(size_m=(200.0, 200.0, 120.0))
    nearby_truth = _truth_at(20.0)
    farther_truth = _truth_at(80.0)

    first = lidar.observe(nearby_truth, clear_world, np.random.default_rng(9))
    second = lidar.observe(nearby_truth, clear_world, np.random.default_rng(9))
    farther = lidar.observe(farther_truth, clear_world, np.random.default_rng(9))

    np.testing.assert_array_equal(first[0].measurement, second[0].measurement)
    assert first[0].modality is Modality.LIDAR
    assert first[0].covariance[0, 0] < farther[0].covariance[0, 0]
    np.testing.assert_allclose(first[0].covariance, np.eye(3) * (0.5 + 0.01 * 20.0) ** 2)


def test_lidar_does_not_emit_target_detection_through_building() -> None:
    """Catches LiDAR target returns being emitted without line-of-sight."""

    lidar = LidarSensor(sensor_id="lidar-1", position=np.array([0.0, 10.0, 10.0]), config=_lidar_config())
    truth = TruthSample(timestamp=1.0, state=np.array([100.0, 10.0, 10.0, 0.0, 0.0, 0.0]))
    blocked_world = World(
        size_m=(200.0, 200.0, 120.0),
        buildings=(Building(40.0, 60.0, 0.0, 20.0, 30.0),),
    )

    assert lidar.observe(truth, blocked_world, np.random.default_rng(3)) == ()


def test_lidar_does_not_emit_out_of_range_target_detection() -> None:
    """Catches LiDAR target returns that ignore the configured range limit."""

    lidar = LidarSensor(sensor_id="lidar-1", position=np.zeros(3), config=_lidar_config())
    world = World(size_m=(200.0, 200.0, 120.0))

    assert lidar.observe(_truth_at(101.0), world, np.random.default_rng(3)) == ()


def _truth_at(x: float) -> TruthSample:
    return TruthSample(timestamp=1.0, state=np.array([x, 0.0, 0.0, 0.0, 0.0, 0.0]))


def _lidar_config() -> LidarConfig:
    return LidarConfig(
        range_m=100.0,
        rate_hz=5.0,
        detection_probability=1.0,
        noise_std_base_m=0.5,
        noise_std_per_m=0.01,
        clutter_rate_hz=0.0,
    )
