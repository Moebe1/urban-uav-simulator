"""Idealized line-of-sight LiDAR position sensor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import LidarConfig
from ..contracts import Modality, Observation, TruthSample
from ..geometry import World

_MAX_CLUTTER_ATTEMPTS_PER_RETURN = 128


@dataclass(frozen=True, slots=True)
class LidarSensor:
    """One fixed LiDAR emitting noisy 3D ENU positions."""

    sensor_id: str
    position: NDArray[np.float64]
    config: LidarConfig

    def __post_init__(self) -> None:
        position = np.array(self.position, dtype=np.float64, copy=True)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position must be a finite three-dimensional coordinate")
        position.setflags(write=False)
        object.__setattr__(self, "position", position)

    def observe(
        self,
        truth: TruthSample,
        world: World,
        rng: np.random.Generator,
        clutter_rng: np.random.Generator | None = None,
    ) -> tuple[Observation, ...]:
        """Emit an optional target return and this tick's volume clutter returns."""

        clutter_rng = rng if clutter_rng is None else clutter_rng
        target = truth.state[:3]
        distance = float(np.linalg.norm(target - self.position))
        observations: list[Observation] = []
        if (
            0.0 < distance <= self.config.range_m
            and world.line_of_sight(self.position, target)
            and rng.random() < self.config.detection_probability
        ):
            covariance = self._covariance(distance)
            observations.append(
                Observation(
                    timestamp=truth.timestamp,
                    sensor_id=self.sensor_id,
                    modality=Modality.LIDAR,
                    measurement=target + rng.multivariate_normal(np.zeros(3), covariance),
                    covariance=covariance,
                    confidence=max(0.0, 1.0 - distance / self.config.range_m),
                    is_clutter=False,
                )
            )
        observations.extend(self._clutter(truth.timestamp, world, clutter_rng))
        return tuple(observations)

    def _covariance(self, distance: float) -> NDArray[np.float64]:
        standard_deviation = self.config.noise_std_base_m + self.config.noise_std_per_m * distance
        return np.eye(3, dtype=np.float64) * standard_deviation**2

    def _clutter(self, timestamp: float, world: World, rng: np.random.Generator) -> tuple[Observation, ...]:
        count = int(rng.poisson(self.config.clutter_rate_hz / self.config.rate_hz))
        observations: list[Observation] = []
        for _ in range(count):
            for _attempt in range(_MAX_CLUTTER_ATTEMPTS_PER_RETURN):
                direction = rng.normal(size=3)
                norm = float(np.linalg.norm(direction))
                if norm == 0.0:
                    continue
                distance = self.config.range_m * float(rng.random() ** (1.0 / 3.0))
                measurement = self.position + direction / norm * distance
                if (
                    not world.contains_point(measurement)
                    or world.contains_building_point(measurement)
                    or not world.line_of_sight(self.position, measurement)
                ):
                    continue
                observations.append(
                    Observation(
                        timestamp=timestamp,
                        sensor_id=self.sensor_id,
                        modality=Modality.LIDAR,
                        measurement=measurement,
                        covariance=self._covariance(distance),
                        confidence=0.05,
                        is_clutter=True,
                    )
                )
                break
            else:
                raise ValueError("unable to sample observable LiDAR clutter point")
        return tuple(observations)


__all__ = ["LidarSensor"]
