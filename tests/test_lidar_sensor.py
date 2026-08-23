from __future__ import annotations

import numpy as np
import pytest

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


def test_lidar_clutter_preserves_requested_count_and_only_emits_observable_points() -> None:
    """Catches dropped clutter slots and returns inside or behind a building."""

    lidar = LidarSensor(sensor_id="lidar-1", position=np.array([10.0, 10.0, 10.0]), config=_clutter_config())
    world = World(
        size_m=(30.0, 30.0, 30.0),
        buildings=(Building(17.0, 20.0, 9.0, 11.0, 20.0),),
    )
    clutter_rng = _ScriptedRng(
        requested_count=2,
        directions=((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
        radii=(25.0, 8.0, 5.0, 6.0),
        max_range_m=25.0,
    )

    observations = lidar.observe(_truth_at(100.0), world, np.random.default_rng(3), clutter_rng)

    assert len(observations) == 2
    assert all(observation.is_clutter for observation in observations)
    assert all(world.contains_point(observation.measurement) for observation in observations)
    assert all(not world.contains_building_point(observation.measurement) for observation in observations)
    assert all(world.line_of_sight(lidar.position, observation.measurement) for observation in observations)


def test_lidar_clutter_raises_when_no_observable_point_is_available() -> None:
    """Catches unbounded retries or silent thinning when clutter cannot be placed."""

    lidar = LidarSensor(sensor_id="lidar-1", position=np.zeros(3), config=_clutter_config())

    with pytest.raises(ValueError, match="unable to sample observable LiDAR clutter point"):
        lidar.observe(_truth_at(100.0), _NeverObservableWorld(), np.random.default_rng(3), _NeverObservableRng())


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


def _clutter_config() -> LidarConfig:
    return LidarConfig(
        range_m=25.0,
        rate_hz=5.0,
        detection_probability=1.0,
        noise_std_base_m=0.5,
        noise_std_per_m=0.01,
        clutter_rate_hz=10.0,
    )


class _ScriptedRng:
    def __init__(
        self,
        *,
        requested_count: int,
        directions: tuple[tuple[float, float, float], ...],
        radii: tuple[float, ...],
        max_range_m: float,
    ) -> None:
        self._requested_count = requested_count
        self._directions = iter(directions)
        self._radius_uniforms = iter((radius / max_range_m) ** 3 for radius in radii)

    def poisson(self, _: float) -> int:
        return self._requested_count

    def normal(self, *, size: int) -> np.ndarray:
        assert size == 3
        return np.array(next(self._directions))

    def random(self) -> float:
        return next(self._radius_uniforms)


class _NeverObservableWorld:
    def contains_point(self, _: np.ndarray) -> bool:
        return False


class _NeverObservableRng:
    def poisson(self, _: float) -> int:
        return 1

    def normal(self, *, size: int) -> np.ndarray:
        assert size == 3
        return np.array([1.0, 0.0, 0.0])

    def random(self) -> float:
        return 0.5
