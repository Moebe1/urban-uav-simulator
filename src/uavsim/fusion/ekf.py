"""Six-state constant-velocity extended Kalman filter primitives."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..config import FusionConfig
from ..contracts import FusionObservation, Modality, SensorNode, TrackEstimate
from .initialization import triangulate_bearings


def predict(
    state: NDArray[np.float64], covariance: NDArray[np.float64], dt: float, acceleration_std: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predict a position/velocity state under white acceleration noise."""

    transition = np.eye(6, dtype=np.float64)
    transition[:3, 3:] = np.eye(3) * dt
    process = np.zeros((6, 6), dtype=np.float64)
    if acceleration_std:
        block = np.array([[dt**4 / 4.0, dt**3 / 2.0], [dt**3 / 2.0, dt**2]], dtype=np.float64)
        for axis in range(3):
            indices = (axis, axis + 3)
            process[np.ix_(indices, indices)] = block * acceleration_std**2
    return transition @ state, transition @ covariance @ transition.T + process


def bearing_measurement(state: NDArray[np.float64], sensor_position: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the azimuth/elevation measurement predicted by a state."""

    delta = np.asarray(state, dtype=np.float64)[:3] - np.asarray(sensor_position, dtype=np.float64)
    horizontal = float(np.hypot(delta[0], delta[1]))
    if horizontal == 0.0 and delta[2] == 0.0:
        raise ValueError("bearing is undefined for coincident state and sensor position")
    return np.array([np.arctan2(delta[1], delta[0]), np.arctan2(delta[2], horizontal)], dtype=np.float64)


def bearing_jacobian(state: NDArray[np.float64], sensor_position: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the analytic bearing measurement Jacobian for a six-state vector."""

    delta = np.asarray(state, dtype=np.float64)[:3] - np.asarray(sensor_position, dtype=np.float64)
    x, y, z = delta
    horizontal_squared = x**2 + y**2
    horizontal = float(np.sqrt(horizontal_squared))
    range_squared = horizontal_squared + z**2
    if horizontal_squared == 0.0 or range_squared == 0.0:
        raise ValueError("bearing Jacobian is undefined on the sensor vertical axis")
    jacobian = np.zeros((2, 6), dtype=np.float64)
    jacobian[0, :3] = [-y / horizontal_squared, x / horizontal_squared, 0.0]
    jacobian[1, :3] = [
        -z * x / (horizontal * range_squared),
        -z * y / (horizontal * range_squared),
        horizontal / range_squared,
    ]
    return jacobian


def _wrap_azimuth(value: float) -> float:
    return float((value + np.pi) % (2.0 * np.pi) - np.pi)


def _joseph_update(
    state: NDArray[np.float64],
    covariance: NDArray[np.float64],
    measurement: NDArray[np.float64],
    expected: NDArray[np.float64],
    jacobian: NDArray[np.float64],
    measurement_covariance: NDArray[np.float64],
    *,
    bearing: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    innovation = measurement - expected
    if bearing:
        innovation[0] = _wrap_azimuth(float(innovation[0]))
    innovation_covariance = jacobian @ covariance @ jacobian.T + measurement_covariance
    inverse_innovation_covariance = np.linalg.inv(innovation_covariance)
    distance = float(innovation @ inverse_innovation_covariance @ innovation)
    gain = covariance @ jacobian.T @ inverse_innovation_covariance
    identity = np.eye(6, dtype=np.float64)
    updated_covariance = (identity - gain @ jacobian) @ covariance @ (identity - gain @ jacobian).T
    updated_covariance += gain @ measurement_covariance @ gain.T
    return state + gain @ innovation, updated_covariance, distance


class Tracker:
    """Associate fusion observations and maintain one six-state track."""

    def __init__(
        self, config: FusionConfig, nodes: tuple[SensorNode, ...], world_size_m: tuple[float, float, float]
    ) -> None:
        self.config = config
        self._node_sequence = nodes
        self.nodes = {node.sensor_id: node for node in nodes}
        self.world_size_m = np.asarray(world_size_m, dtype=np.float64)
        if self.world_size_m.shape != (3,) or np.any(self.world_size_m <= 0.0):
            raise ValueError("world_size_m must contain three positive dimensions")
        self.current: TrackEstimate | None = None
        self._last_accepted_timestamp: float | None = None
        self._accepted_timestamps: list[float] = []

    def process(self, timestamp: float, observations: Sequence[FusionObservation]) -> TrackEstimate | None:
        """Predict to ``timestamp`` and apply the best candidate for each modality."""

        if self.current is None:
            return self._initialize(timestamp, observations)

        dt = timestamp - self.current.timestamp
        if dt < 0.0:
            raise ValueError("timestamps must be non-decreasing")
        if (
            self._last_accepted_timestamp is not None
            and timestamp - self._last_accepted_timestamp > self.config.coast_s
        ):
            self.current = None
            return None

        state, covariance = predict(
            self.current.state, self.current.covariance, dt, self.config.process_acceleration_std_mps2
        )
        accepted_sensor_id: str | None = None
        accepted_distance: float | None = None
        for modality in sorted(Modality, key=lambda value: value.value):
            candidate = self._associate(state, covariance, modality, timestamp, observations)
            if candidate is None:
                continue
            observation, expected, jacobian, is_bearing = candidate
            state, covariance, accepted_distance = _joseph_update(
                state,
                covariance,
                observation.measurement.copy(),
                expected,
                jacobian,
                observation.covariance,
                bearing=is_bearing,
            )
            accepted_sensor_id = observation.sensor_id
            self._last_accepted_timestamp = timestamp
            self._record_accepted_update(timestamp)

        self.current = TrackEstimate(
            timestamp=timestamp,
            state=state,
            covariance=covariance,
            confirmed=self.current.confirmed or self._is_confirmed(),
            update_sensor_id=accepted_sensor_id,
            innovation_distance=accepted_distance,
            association_accepted=accepted_sensor_id is not None,
        )
        return self.current

    def _initialize(self, timestamp: float, observations: Sequence[FusionObservation]) -> TrackEstimate | None:
        candidates = sorted(
            (
                item
                for item in observations
                if item.timestamp == timestamp and item.modality is Modality.LIDAR and item.sensor_id in self.nodes
            ),
            key=lambda item: (-item.confidence, item.sensor_id),
        )
        if candidates:
            observation = candidates[0]
            position = observation.measurement
            position_covariance = observation.covariance
            sensor_id: str | None = observation.sensor_id
        else:
            position = triangulate_bearings(observations, self._node_sequence, tuple(self.world_size_m))
            if position is None:
                return None
            position_covariance = np.eye(3, dtype=np.float64) * 25.0
            sensor_id = None
        covariance = np.eye(6, dtype=np.float64) * 100.0
        covariance[:3, :3] = position_covariance
        self._last_accepted_timestamp = timestamp
        self._record_accepted_update(timestamp)
        self.current = TrackEstimate(
            timestamp=timestamp,
            state=np.concatenate((position, np.zeros(3))),
            covariance=covariance,
            confirmed=self._is_confirmed(),
            update_sensor_id=sensor_id,
            innovation_distance=0.0,
            association_accepted=True,
        )
        return self.current

    def _record_accepted_update(self, timestamp: float) -> None:
        self._accepted_timestamps.append(timestamp)
        earliest = timestamp - self.config.confirmation_interval_s
        self._accepted_timestamps = [item for item in self._accepted_timestamps if item >= earliest]

    def _is_confirmed(self) -> bool:
        return len(self._accepted_timestamps) >= self.config.confirmation_updates

    def _associate(
        self,
        state: NDArray[np.float64],
        covariance: NDArray[np.float64],
        modality: Modality,
        timestamp: float,
        observations: Sequence[FusionObservation],
    ) -> tuple[FusionObservation, NDArray[np.float64], NDArray[np.float64], bool] | None:
        ranked: list[tuple[float, str, FusionObservation, NDArray[np.float64], NDArray[np.float64], bool]] = []
        for observation in observations:
            if (
                observation.timestamp != timestamp
                or observation.modality is not modality
                or observation.sensor_id not in self.nodes
            ):
                continue
            if modality is Modality.LIDAR:
                expected = state[:3]
                jacobian = np.zeros((3, 6), dtype=np.float64)
                jacobian[:, :3] = np.eye(3)
                is_bearing = False
                gate = self.config.position_gate
            else:
                expected = bearing_measurement(state, self.nodes[observation.sensor_id].position)
                jacobian = bearing_jacobian(state, self.nodes[observation.sensor_id].position)
                is_bearing = True
                gate = self.config.bearing_gate
            innovation = observation.measurement - expected
            if is_bearing:
                innovation[0] = _wrap_azimuth(float(innovation[0]))
            innovation_covariance = jacobian @ covariance @ jacobian.T + observation.covariance
            distance = float(innovation @ np.linalg.solve(innovation_covariance, innovation))
            if distance <= gate:
                ranked.append(
                    (
                        distance / max(observation.confidence, 0.05),
                        observation.sensor_id,
                        observation,
                        expected,
                        jacobian,
                        is_bearing,
                    )
                )
        if not ranked:
            return None
        _, _, observation, expected, jacobian, is_bearing = min(ranked, key=lambda item: (item[0], item[1]))
        return observation, expected, jacobian, is_bearing


__all__ = ["Tracker", "bearing_jacobian", "bearing_measurement", "predict"]
