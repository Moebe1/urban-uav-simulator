from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from uavsim.contracts import (
    AssociationOutcome,
    FusionObservation,
    Modality,
    Observation,
    SensorNode,
    TrackEstimate,
    TruthSample,
)


def test_association_outcome_is_immutable_and_fusion_safe() -> None:
    """Catches an audit outcome that leaks evaluator metadata or can be changed after association."""

    outcome = AssociationOutcome(
        input_index=2,
        timestamp=1.0,
        sensor_id="camera-1",
        modality=Modality.CAMERA,
        accepted=False,
        innovation_distance=12.5,
        reason="out_of_gate",
    )

    assert outcome.input_index == 2
    assert not hasattr(outcome, "is_clutter")
    assert not hasattr(outcome, "truth")
    with pytest.raises(FrozenInstanceError):
        outcome.accepted = True  # type: ignore[misc]


def test_observation_strips_evaluation_metadata_before_fusion() -> None:
    observation = Observation(
        timestamp=1.0,
        sensor_id="north-west-camera",
        modality=Modality.CAMERA,
        measurement=np.array([0.2, 0.1]),
        covariance=np.diag([0.01, 0.02]),
        confidence=0.8,
        is_clutter=True,
    )

    fusion_observation = observation.for_fusion()

    assert isinstance(fusion_observation, FusionObservation)
    assert not hasattr(fusion_observation, "is_clutter")
    assert fusion_observation.sensor_id == observation.sensor_id


def test_observation_rejects_non_positive_definite_covariance() -> None:
    with pytest.raises(ValueError, match="positive definite"):
        Observation(
            timestamp=0.0,
            sensor_id="lidar-1",
            modality=Modality.LIDAR,
            measurement=np.zeros(3),
            covariance=np.diag([1.0, 0.0, 1.0]),
            confidence=1.0,
            is_clutter=False,
        )


def test_contract_arrays_are_copied_and_read_only() -> None:
    measurement = np.array([1.0, 2.0])
    covariance = np.eye(2)
    observation = Observation(
        timestamp=0.0,
        sensor_id="camera-1",
        modality=Modality.CAMERA,
        measurement=measurement,
        covariance=covariance,
        confidence=1.0,
        is_clutter=False,
    )

    measurement[0] = 99.0
    covariance[0, 0] = 99.0
    assert observation.measurement[0] == 1.0
    assert observation.covariance[0, 0] == 1.0
    with pytest.raises(ValueError):
        observation.measurement[0] = 0.0


def test_observation_enforces_modality_dimensions_and_confidence() -> None:
    with pytest.raises(ValueError, match="measurement"):
        Observation(
            timestamp=0.0,
            sensor_id="camera-1",
            modality=Modality.CAMERA,
            measurement=np.zeros(3),
            covariance=np.eye(3),
            confidence=0.5,
            is_clutter=False,
        )

    with pytest.raises(ValueError, match="confidence"):
        Observation(
            timestamp=0.0,
            sensor_id="camera-1",
            modality=Modality.CAMERA,
            measurement=np.zeros(2),
            covariance=np.eye(2),
            confidence=1.1,
            is_clutter=False,
        )


def test_truth_and_estimate_contracts_are_immutable() -> None:
    truth = TruthSample(timestamp=0.0, state=np.zeros(6), uav_id="uav-1")
    estimate = TrackEstimate(
        timestamp=0.0,
        state=np.zeros(6),
        covariance=np.eye(6),
        confirmed=False,
        update_sensor_id=None,
        innovation_distance=None,
        association_accepted=False,
    )

    assert truth.state.flags.writeable is False
    assert estimate.covariance.flags.writeable is False
    with pytest.raises(FrozenInstanceError):
        truth.timestamp = 1.0  # type: ignore[misc]


def test_sensor_node_requires_position_and_has_optional_modalities() -> None:
    node = SensorNode(sensor_id="north-west", position=np.array([10.0, 10.0, 8.0]))

    assert node.position.shape == (3,)
    assert node.camera is None
    assert node.acoustic is None
    assert node.lidar is None


def test_array_bearing_contracts_compare_by_value() -> None:
    truth = TruthSample(timestamp=1.0, state=np.arange(6, dtype=float), uav_id="uav-1")
    same_truth = TruthSample(timestamp=1.0, state=np.arange(6, dtype=float), uav_id="uav-1")
    different_truth = TruthSample(timestamp=1.0, state=np.arange(6, dtype=float) + 1.0, uav_id="uav-1")
    assert truth == same_truth
    assert truth != different_truth

    observation = Observation(
        timestamp=1.0,
        sensor_id="camera-1",
        modality=Modality.CAMERA,
        measurement=np.array([0.2, 0.1]),
        covariance=np.eye(2),
        confidence=0.8,
        is_clutter=False,
    )
    same_observation = Observation(
        timestamp=1.0,
        sensor_id="camera-1",
        modality=Modality.CAMERA,
        measurement=np.array([0.2, 0.1]),
        covariance=np.eye(2),
        confidence=0.8,
        is_clutter=False,
    )
    different_observation = Observation(
        timestamp=1.0,
        sensor_id="camera-1",
        modality=Modality.CAMERA,
        measurement=np.array([0.3, 0.1]),
        covariance=np.eye(2),
        confidence=0.8,
        is_clutter=False,
    )
    assert observation == same_observation
    assert observation != different_observation

    fusion = observation.for_fusion()
    same_fusion = same_observation.for_fusion()
    different_fusion = different_observation.for_fusion()
    assert fusion == same_fusion
    assert fusion != different_fusion

    estimate = TrackEstimate(
        timestamp=1.0,
        state=np.arange(6, dtype=float),
        covariance=np.eye(6),
        confirmed=True,
        update_sensor_id="camera-1",
        innovation_distance=1.2,
        association_accepted=True,
    )
    same_estimate = TrackEstimate(
        timestamp=1.0,
        state=np.arange(6, dtype=float),
        covariance=np.eye(6),
        confirmed=True,
        update_sensor_id="camera-1",
        innovation_distance=1.2,
        association_accepted=True,
    )
    different_estimate = TrackEstimate(
        timestamp=1.0,
        state=np.arange(6, dtype=float) + 1.0,
        covariance=np.eye(6),
        confirmed=True,
        update_sensor_id="camera-1",
        innovation_distance=1.2,
        association_accepted=True,
    )
    assert estimate == same_estimate
    assert estimate != different_estimate

    node = SensorNode(sensor_id="node-1", position=np.array([10.0, 10.0, 8.0]))
    same_node = SensorNode(sensor_id="node-1", position=np.array([10.0, 10.0, 8.0]))
    different_node = SensorNode(sensor_id="node-1", position=np.array([11.0, 10.0, 8.0]))
    assert node == same_node
    assert node != different_node
