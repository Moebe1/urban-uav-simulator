"""Idealized camera and acoustic azimuth/elevation sensors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import BearingConfig
from ..contracts import Modality, Observation, TruthSample
from ..geometry import World


def wrap_angle(angle: float) -> float:
    """Normalize an angle to the interval ``[-pi, pi)``."""

    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def bearing_from(origin: NDArray[np.float64], target: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return absolute ENU azimuth and elevation from ``origin`` to ``target``."""

    delta = np.asarray(target, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    if delta.shape != (3,):
        raise ValueError("origin and target must be three-dimensional coordinates")
    horizontal_range = float(np.hypot(delta[0], delta[1]))
    if horizontal_range == 0.0 and delta[2] == 0.0:
        raise ValueError("bearing is undefined for coincident coordinates")
    return np.array(
        [np.arctan2(delta[1], delta[0]), np.arctan2(delta[2], horizontal_range)],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class BearingSensor:
    """One camera or acoustic bearing sensor at a fixed ENU position."""

    sensor_id: str
    position: NDArray[np.float64]
    config: BearingConfig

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
        """Emit an optional target observation and this tick's clutter observations."""

        clutter_rng = rng if clutter_rng is None else clutter_rng
        target = truth.state[:3]
        distance = float(np.linalg.norm(target - self.position))
        observations: list[Observation] = []
        if self._target_is_observable(target, world, distance) and rng.random() < self._detection_probability(distance):
            bearing = bearing_from(self.position, target)
            covariance = self._covariance(distance)
            noise = rng.multivariate_normal(np.zeros(2), covariance)
            measurement = np.array([wrap_angle(bearing[0] + noise[0]), bearing[1] + noise[1]], dtype=np.float64)
            observations.append(
                Observation(
                    timestamp=truth.timestamp,
                    sensor_id=self.sensor_id,
                    modality=self.config.modality,
                    measurement=measurement,
                    covariance=covariance,
                    confidence=self._confidence(distance, bearing, noise, world),
                    is_clutter=False,
                )
            )
        observations.extend(self._clutter(truth.timestamp, world, clutter_rng))
        return tuple(observations)

    def _target_is_observable(self, target: NDArray[np.float64], world: World, distance: float) -> bool:
        if distance > self.config.range_m or distance == 0.0:
            return False
        bearing = bearing_from(self.position, target)
        if not self._in_fov(bearing, world):
            return False
        if self.config.modality in (Modality.ACOUSTIC, Modality.RF):
            return True
        return world.line_of_sight(self.position, target)

    def _detection_probability(self, distance: float) -> float:
        # Camera misses are range-independent inside range/FoV; RF hears a transmitting
        # link essentially uniformly across this small block. Only acoustic degrades with range.
        if self.config.modality is not Modality.ACOUSTIC:
            return self.config.detection_probability
        probability = self.config.detection_probability / (
            self.config.ambient_noise_multiplier * (1.0 + distance / self.config.range_m)
        )
        return float(np.clip(probability, 0.0, 1.0))

    def _covariance(self, distance: float) -> NDArray[np.float64]:
        scale = 1.0
        if self.config.modality is Modality.ACOUSTIC:
            scale = self.config.ambient_noise_multiplier * (1.0 + distance / self.config.range_m)
        return np.diag(
            [
                (self.config.azimuth_std_rad * scale) ** 2,
                (self.config.elevation_std_rad * scale) ** 2,
            ]
        )

    def _boresight_azimuth(self, world: World) -> float:
        centre = np.array([world.size_m[0] / 2.0, world.size_m[1] / 2.0, self.position[2]], dtype=np.float64)
        return float(bearing_from(self.position, centre)[0])

    def _relative_azimuth(self, azimuth: float, world: World) -> float:
        if self.config.modality is Modality.CAMERA:
            return wrap_angle(azimuth - self._boresight_azimuth(world))
        return wrap_angle(azimuth)

    def _in_fov(self, bearing: NDArray[np.float64], world: World) -> bool:
        return (
            abs(self._relative_azimuth(float(bearing[0]), world)) <= self.config.fov_horizontal_rad / 2.0
            and abs(float(bearing[1])) <= self.config.fov_vertical_rad / 2.0
        )

    def _confidence(
        self, distance: float, bearing: NDArray[np.float64], noise: NDArray[np.float64], world: World
    ) -> float:
        range_confidence = max(0.0, 1.0 - distance / self.config.range_m)
        horizontal_margin = 1.0 - abs(self._relative_azimuth(float(bearing[0]), world)) / (
            self.config.fov_horizontal_rad / 2.0
        )
        vertical_margin = 1.0 - abs(float(bearing[1])) / (self.config.fov_vertical_rad / 2.0)
        normalized_noise = np.sqrt(np.sum((noise / np.sqrt(np.diag(self._covariance(distance)))) ** 2))
        confidence = range_confidence * min(horizontal_margin, vertical_margin) * np.exp(-normalized_noise)
        return float(np.clip(confidence, 0.0, 1.0))

    def _clutter(self, timestamp: float, world: World, rng: np.random.Generator) -> tuple[Observation, ...]:
        count = int(rng.poisson(self.config.clutter_rate_hz / self.config.rate_hz))
        observations: list[Observation] = []
        azimuth_centre = self._boresight_azimuth(world) if self.config.modality is Modality.CAMERA else 0.0
        for _ in range(count):
            measurement = np.array(
                [
                    wrap_angle(
                        azimuth_centre
                        + rng.uniform(-self.config.fov_horizontal_rad / 2.0, self.config.fov_horizontal_rad / 2.0)
                    ),
                    rng.uniform(-self.config.fov_vertical_rad / 2.0, self.config.fov_vertical_rad / 2.0),
                ],
                dtype=np.float64,
            )
            observations.append(
                Observation(
                    timestamp=timestamp,
                    sensor_id=self.sensor_id,
                    modality=self.config.modality,
                    measurement=measurement,
                    covariance=self._covariance(self.config.range_m),
                    confidence=0.05,
                    is_clutter=True,
                )
            )
        return tuple(observations)


__all__ = ["BearingSensor", "bearing_from", "wrap_angle"]
