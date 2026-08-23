"""Immutable data contracts shared by the simulator subsystems.

Ground-truth and evaluation-only fields intentionally live in separate types
from the observation object consumed by fusion.  This keeps the clutter label
out of the tracker boundary while allowing the evaluator to retain it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray


class Modality(StrEnum):
    """Sensor modality represented by an observation."""

    CAMERA = "camera"
    ACOUSTIC = "acoustic"
    RF = "rf"
    LIDAR = "lidar"


_MODALITY_DIMENSIONS: dict[Modality, int] = {
    Modality.CAMERA: 2,
    Modality.ACOUSTIC: 2,
    Modality.RF: 2,
    Modality.LIDAR: 3,
}


def _finite_scalar(value: float, field_name: str, *, minimum: float | None = None) -> float:
    """Validate and normalize a scalar numeric value."""

    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    return result


def _readonly_array(value: Any, shape: tuple[int, ...], field_name: str) -> NDArray[np.float64]:
    """Copy an array, validate it, and freeze the stored copy."""

    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != shape:
        raise ValueError(f"{field_name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field_name} must contain only finite values")
    array.setflags(write=False)
    return array


def _covariance(value: Any, dimension: int, field_name: str = "covariance") -> NDArray[np.float64]:
    """Validate covariance dimensions, symmetry, and positive definiteness."""

    array = _readonly_array(value, (dimension, dimension), field_name)
    if not np.allclose(array, array.T, rtol=0.0, atol=1e-12):
        raise ValueError(f"{field_name} must be symmetric")
    try:
        np.linalg.cholesky(array)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{field_name} must be positive definite") from exc
    return array


def _modality(value: Modality | str) -> Modality:
    try:
        return value if isinstance(value, Modality) else Modality(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown modality: {value!r}") from exc


def _sensor_id(value: str, field_name: str = "sensor_id") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class TruthSample:
    """One private ground-truth state sample in ENU coordinates."""

    timestamp: float
    state: NDArray[np.float64]
    uav_id: str = "uav-1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite_scalar(self.timestamp, "timestamp", minimum=0.0))
        object.__setattr__(self, "state", _readonly_array(self.state, (6,), "state"))
        object.__setattr__(self, "uav_id", _sensor_id(self.uav_id, "uav_id"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TruthSample):
            return NotImplemented
        return (
            self.timestamp == other.timestamp
            and self.uav_id == other.uav_id
            and np.array_equal(self.state, other.state)
        )


@dataclass(frozen=True, slots=True, eq=False)
class FusionObservation:
    """Observation envelope safe to pass across the fusion boundary."""

    timestamp: float
    sensor_id: str
    modality: Modality
    measurement: NDArray[np.float64]
    covariance: NDArray[np.float64]
    confidence: float

    def __post_init__(self) -> None:
        modality = _modality(self.modality)
        dimension = _MODALITY_DIMENSIONS[modality]
        object.__setattr__(self, "timestamp", _finite_scalar(self.timestamp, "timestamp", minimum=0.0))
        object.__setattr__(self, "sensor_id", _sensor_id(self.sensor_id))
        object.__setattr__(self, "modality", modality)
        object.__setattr__(self, "measurement", _readonly_array(self.measurement, (dimension,), "measurement"))
        object.__setattr__(self, "covariance", _covariance(self.covariance, dimension))
        object.__setattr__(
            self,
            "confidence",
            _finite_scalar(self.confidence, "confidence", minimum=0.0),
        )
        if self.confidence > 1.0:
            raise ValueError("confidence must be in [0, 1]")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FusionObservation):
            return NotImplemented
        return (
            self.timestamp == other.timestamp
            and self.sensor_id == other.sensor_id
            and self.modality is other.modality
            and self.confidence == other.confidence
            and np.array_equal(self.measurement, other.measurement)
            and np.array_equal(self.covariance, other.covariance)
        )


@dataclass(frozen=True, slots=True)
class AssociationOutcome:
    """Fusion-safe audit result for one input observation."""

    input_index: int
    timestamp: float
    sensor_id: str
    modality: Modality
    accepted: bool
    innovation_distance: float | None
    reason: str

    def __post_init__(self) -> None:
        if isinstance(self.input_index, bool) or not isinstance(self.input_index, int) or self.input_index < 0:
            raise ValueError("input_index must be a non-negative integer")
        object.__setattr__(self, "timestamp", _finite_scalar(self.timestamp, "timestamp", minimum=0.0))
        object.__setattr__(self, "sensor_id", _sensor_id(self.sensor_id))
        object.__setattr__(self, "modality", _modality(self.modality))
        if not isinstance(self.accepted, (bool, np.bool_)):
            raise ValueError("accepted must be a boolean")
        object.__setattr__(self, "accepted", bool(self.accepted))
        if self.innovation_distance is not None:
            object.__setattr__(
                self,
                "innovation_distance",
                _finite_scalar(self.innovation_distance, "innovation_distance", minimum=0.0),
            )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    """Evaluator observation envelope, including clutter metadata."""

    timestamp: float
    sensor_id: str
    modality: Modality
    measurement: NDArray[np.float64]
    covariance: NDArray[np.float64]
    confidence: float
    is_clutter: bool

    def __post_init__(self) -> None:
        modality = _modality(self.modality)
        dimension = _MODALITY_DIMENSIONS[modality]
        object.__setattr__(self, "timestamp", _finite_scalar(self.timestamp, "timestamp", minimum=0.0))
        object.__setattr__(self, "sensor_id", _sensor_id(self.sensor_id))
        object.__setattr__(self, "modality", modality)
        object.__setattr__(self, "measurement", _readonly_array(self.measurement, (dimension,), "measurement"))
        object.__setattr__(self, "covariance", _covariance(self.covariance, dimension))
        object.__setattr__(
            self,
            "confidence",
            _finite_scalar(self.confidence, "confidence", minimum=0.0),
        )
        if self.confidence > 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not isinstance(self.is_clutter, (bool, np.bool_)):
            raise ValueError("is_clutter must be a boolean")
        object.__setattr__(self, "is_clutter", bool(self.is_clutter))

    def for_fusion(self) -> FusionObservation:
        """Return a copy that omits evaluator-only metadata."""

        return FusionObservation(
            timestamp=self.timestamp,
            sensor_id=self.sensor_id,
            modality=self.modality,
            measurement=self.measurement,
            covariance=self.covariance,
            confidence=self.confidence,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Observation):
            return NotImplemented
        return (
            self.timestamp == other.timestamp
            and self.sensor_id == other.sensor_id
            and self.modality is other.modality
            and self.confidence == other.confidence
            and self.is_clutter == other.is_clutter
            and np.array_equal(self.measurement, other.measurement)
            and np.array_equal(self.covariance, other.covariance)
        )


@dataclass(frozen=True, slots=True, eq=False)
class TrackEstimate:
    """Tracker output aligned to one observation timestamp."""

    timestamp: float
    state: NDArray[np.float64]
    covariance: NDArray[np.float64]
    confirmed: bool
    update_sensor_id: str | None = None
    innovation_distance: float | None = None
    association_accepted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite_scalar(self.timestamp, "timestamp", minimum=0.0))
        object.__setattr__(self, "state", _readonly_array(self.state, (6,), "state"))
        object.__setattr__(self, "covariance", _covariance(self.covariance, 6))
        if not isinstance(self.confirmed, (bool, np.bool_)):
            raise ValueError("confirmed must be a boolean")
        object.__setattr__(self, "confirmed", bool(self.confirmed))
        if self.update_sensor_id is not None:
            object.__setattr__(self, "update_sensor_id", _sensor_id(self.update_sensor_id, "update_sensor_id"))
        if self.innovation_distance is not None:
            object.__setattr__(
                self,
                "innovation_distance",
                _finite_scalar(self.innovation_distance, "innovation_distance", minimum=0.0),
            )
        if not isinstance(self.association_accepted, (bool, np.bool_)):
            raise ValueError("association_accepted must be a boolean")
        object.__setattr__(self, "association_accepted", bool(self.association_accepted))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrackEstimate):
            return NotImplemented
        return (
            self.timestamp == other.timestamp
            and self.confirmed == other.confirmed
            and self.update_sensor_id == other.update_sensor_id
            and self.innovation_distance == other.innovation_distance
            and self.association_accepted == other.association_accepted
            and np.array_equal(self.state, other.state)
            and np.array_equal(self.covariance, other.covariance)
        )


@dataclass(frozen=True, slots=True, eq=False)
class SensorNode:
    """Fixed sensor-node placement with optional modality configurations."""

    sensor_id: str
    position: NDArray[np.float64]
    camera: Any = None
    acoustic: Any = None
    lidar: Any = None
    rf: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sensor_id", _sensor_id(self.sensor_id))
        object.__setattr__(self, "position", _readonly_array(self.position, (3,), "position"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SensorNode):
            return NotImplemented
        return (
            self.sensor_id == other.sensor_id
            and self.camera == other.camera
            and self.acoustic == other.acoustic
            and self.lidar == other.lidar
            and self.rf == other.rf
            and np.array_equal(self.position, other.position)
        )
