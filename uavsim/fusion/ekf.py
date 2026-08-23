"""Six-state constant-velocity extended Kalman filter primitives."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..config import FusionConfig
from ..contracts import AssociationOutcome, FusionObservation, Modality, SensorNode, TrackEstimate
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
    predicted_covariance = transition @ covariance @ transition.T + process
    return transition @ state, (predicted_covariance + predicted_covariance.T) / 2.0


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
    updated_covariance = (updated_covariance + updated_covariance.T) / 2.0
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
        self.last_associations: tuple[AssociationOutcome, ...] = ()
        self._last_accepted_timestamp: float | None = None
        self._accepted_timestamps: list[float] = []

    def process(self, timestamp: float, observations: Sequence[FusionObservation]) -> TrackEstimate | None:
        """Predict to ``timestamp`` and apply the best candidate for each modality."""

        outcomes = self._initial_outcomes(timestamp, observations)
        if self.current is None:
            return self._initialize(timestamp, observations, outcomes)

        dt = timestamp - self.current.timestamp
        if dt < 0.0:
            raise ValueError("timestamps must be non-decreasing")
        if (
            self._last_accepted_timestamp is not None
            and timestamp - self._last_accepted_timestamp > self.config.coast_s
        ):
            self.current = None
            self._publish_outcomes(
                observations,
                outcomes,
                default_reason="track_expired",
            )
            return None

        state, covariance = predict(
            self.current.state, self.current.covariance, dt, self.config.process_acceleration_std_mps2
        )
        accepted_sensor_id: str | None = None
        accepted_distance: float | None = None
        confirmed_before = self.current.confirmed
        for modality in sorted(Modality, key=lambda value: value.value):
            if confirmed_before and modality in self.config.cue_only_modalities:
                # Cue-only modalities may acquire and confirm a track, but their
                # coarse measurements never correct a confirmed state.
                for input_index, observation in enumerate(observations):
                    if outcomes[input_index] is None and observation.modality is modality:
                        outcomes[input_index] = self._outcome(
                            input_index,
                            observation,
                            accepted=False,
                            innovation_distance=None,
                            reason="cue_only",
                        )
                continue
            candidate = self._associate(state, covariance, modality, timestamp, observations, outcomes)
            if candidate is None:
                continue
            input_index, observation, expected, jacobian, is_bearing = candidate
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
            outcomes[input_index] = self._outcome(
                input_index,
                observation,
                accepted=True,
                innovation_distance=accepted_distance,
                reason="accepted",
            )

        self.current = TrackEstimate(
            timestamp=timestamp,
            state=state,
            covariance=covariance,
            confirmed=self.current.confirmed or self._is_confirmed(),
            update_sensor_id=accepted_sensor_id,
            innovation_distance=accepted_distance,
            association_accepted=accepted_sensor_id is not None,
        )
        self._publish_outcomes(observations, outcomes, default_reason="not_selected")
        return self.current

    def _initialize(
        self,
        timestamp: float,
        observations: Sequence[FusionObservation],
        outcomes: list[AssociationOutcome | None],
    ) -> TrackEstimate | None:
        candidates = sorted(
            (
                (input_index, item)
                for input_index, item in enumerate(observations)
                if outcomes[input_index] is None and item.modality is Modality.LIDAR
            ),
            key=lambda item: (-item[1].confidence, item[1].sensor_id, item[0]),
        )
        if candidates:
            input_index, observation = candidates[0]
            position = observation.measurement
            position_covariance = observation.covariance
            sensor_id: str | None = observation.sensor_id
            outcomes[input_index] = self._outcome(
                input_index,
                observation,
                accepted=True,
                innovation_distance=0.0,
                reason="initialized",
            )
            for other_index, other in candidates[1:]:
                outcomes[other_index] = self._outcome(
                    other_index,
                    other,
                    accepted=False,
                    innovation_distance=None,
                    reason="not_selected",
                )
        else:
            bearing_indices = self._bearing_initialization_indices(observations, outcomes)
            position = triangulate_bearings(
                [observations[input_index] for input_index in bearing_indices],
                self._node_sequence,
                tuple(self.world_size_m),
            )
            if position is None:
                for input_index in bearing_indices:
                    outcomes[input_index] = self._outcome(
                        input_index,
                        observations[input_index],
                        accepted=False,
                        innovation_distance=None,
                        reason="initialization_failed",
                    )
                self._publish_outcomes(observations, outcomes, default_reason="not_selected")
                return None
            position_covariance = np.eye(3, dtype=np.float64) * 25.0
            sensor_id = None
            for input_index in bearing_indices:
                outcomes[input_index] = self._outcome(
                    input_index,
                    observations[input_index],
                    accepted=True,
                    innovation_distance=0.0,
                    reason="initialized",
                )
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
        self._publish_outcomes(observations, outcomes, default_reason="not_selected")
        return self.current

    def _bearing_initialization_indices(
        self, observations: Sequence[FusionObservation], outcomes: list[AssociationOutcome | None]
    ) -> list[int]:
        grouped: dict[tuple[str, Modality], list[int]] = {}
        for input_index, observation in enumerate(observations):
            is_bearing = observation.modality in (Modality.CAMERA, Modality.ACOUSTIC, Modality.RF)
            if outcomes[input_index] is not None or not is_bearing:
                continue
            grouped.setdefault((observation.sensor_id, observation.modality), []).append(input_index)
        selected_by_group: list[int] = []
        for input_indices in grouped.values():
            selected = min(input_indices, key=lambda index: (-observations[index].confidence, index))
            selected_by_group.append(selected)
            for input_index in input_indices:
                if input_index != selected:
                    outcomes[input_index] = self._outcome(
                        input_index,
                        observations[input_index],
                        accepted=False,
                        innovation_distance=None,
                        reason="not_selected",
                    )
        selected_by_sensor: dict[str, int] = {}
        for input_index in selected_by_group:
            observation = observations[input_index]
            existing = selected_by_sensor.get(observation.sensor_id)
            if existing is None or (-observation.confidence, input_index) < (
                -observations[existing].confidence,
                existing,
            ):
                if existing is not None:
                    outcomes[existing] = self._outcome(
                        existing,
                        observations[existing],
                        accepted=False,
                        innovation_distance=None,
                        reason="not_selected",
                    )
                selected_by_sensor[observation.sensor_id] = input_index
            else:
                outcomes[input_index] = self._outcome(
                    input_index,
                    observation,
                    accepted=False,
                    innovation_distance=None,
                    reason="not_selected",
                )
        return list(selected_by_sensor.values())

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
        outcomes: list[AssociationOutcome | None],
    ) -> tuple[int, FusionObservation, NDArray[np.float64], NDArray[np.float64], bool] | None:
        ranked: list[
            tuple[float, str, int, FusionObservation, NDArray[np.float64], NDArray[np.float64], bool, float]
        ] = []
        for input_index, observation in enumerate(observations):
            if (
                outcomes[input_index] is not None
                or observation.timestamp != timestamp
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
                        input_index,
                        observation,
                        expected,
                        jacobian,
                        is_bearing,
                        distance,
                    )
                )
            else:
                outcomes[input_index] = self._outcome(
                    input_index,
                    observation,
                    accepted=False,
                    innovation_distance=distance,
                    reason="out_of_gate",
                )
        if not ranked:
            return None
        selected = min(ranked, key=lambda item: (item[0], item[1]))
        for _, _, input_index, observation, _, _, _, distance in ranked:
            if input_index != selected[2]:
                outcomes[input_index] = self._outcome(
                    input_index,
                    observation,
                    accepted=False,
                    innovation_distance=distance,
                    reason="not_selected",
                )
        _, _, input_index, observation, expected, jacobian, is_bearing, _ = selected
        return input_index, observation, expected, jacobian, is_bearing

    def _initial_outcomes(
        self, timestamp: float, observations: Sequence[FusionObservation]
    ) -> list[AssociationOutcome | None]:
        outcomes: list[AssociationOutcome | None] = [None] * len(observations)
        for input_index, observation in enumerate(observations):
            if observation.timestamp != timestamp:
                outcomes[input_index] = self._outcome(
                    input_index,
                    observation,
                    accepted=False,
                    innovation_distance=None,
                    reason="stale",
                )
            elif observation.sensor_id not in self.nodes:
                outcomes[input_index] = self._outcome(
                    input_index,
                    observation,
                    accepted=False,
                    innovation_distance=None,
                    reason="unknown_sensor",
                )
        return outcomes

    @staticmethod
    def _outcome(
        input_index: int,
        observation: FusionObservation,
        *,
        accepted: bool,
        innovation_distance: float | None,
        reason: str,
    ) -> AssociationOutcome:
        return AssociationOutcome(
            input_index=input_index,
            timestamp=observation.timestamp,
            sensor_id=observation.sensor_id,
            modality=observation.modality,
            accepted=accepted,
            innovation_distance=innovation_distance,
            reason=reason,
        )

    def _publish_outcomes(
        self,
        observations: Sequence[FusionObservation],
        outcomes: list[AssociationOutcome | None],
        *,
        default_reason: str,
    ) -> None:
        self.last_associations = tuple(
            outcome
            if outcome is not None
            else self._outcome(
                input_index,
                observation,
                accepted=False,
                innovation_distance=None,
                reason=default_reason,
            )
            for input_index, (observation, outcome) in enumerate(zip(observations, outcomes, strict=True))
        )


__all__ = ["Tracker", "bearing_jacobian", "bearing_measurement", "predict"]
