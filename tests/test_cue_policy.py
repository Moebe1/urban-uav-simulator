"""Cue-only fusion policy: coarse modalities acquire tracks but never refine them."""

from __future__ import annotations

import numpy as np

from uavsim.config import FusionConfig
from uavsim.contracts import FusionObservation, Modality, SensorNode
from uavsim.fusion.ekf import Tracker


def _config(cue_only: tuple[Modality, ...] = (Modality.RF,)) -> FusionConfig:
    return FusionConfig(
        acceleration_std_mps2=2.0,
        bearing_gate=9.21,
        position_gate=11.34,
        confirmation_updates=2,
        confirmation_interval_s=2.0,
        coast_s=3.0,
        cue_only_modalities=cue_only,
    )


def _nodes() -> tuple[SensorNode, ...]:
    return (
        SensorNode(sensor_id="a", position=np.array([0.0, 0.0, 0.0])),
        SensorNode(sensor_id="b", position=np.array([0.0, 200.0, 0.0])),
    )


def _lidar(timestamp: float, position: list[float]) -> FusionObservation:
    return FusionObservation(
        timestamp=timestamp,
        sensor_id="a",
        modality=Modality.LIDAR,
        measurement=np.array(position),
        covariance=np.eye(3) * 0.1,
        confidence=0.9,
    )


def _rf(timestamp: float, azimuth: float = 0.7853981633974483, elevation: float = 0.34) -> FusionObservation:
    return FusionObservation(
        timestamp=timestamp,
        sensor_id="a",
        modality=Modality.RF,
        measurement=np.array([azimuth, elevation]),
        covariance=np.eye(2) * 0.05,
        confidence=0.8,
    )


def _confirmed_tracker(config: FusionConfig) -> Tracker:
    tracker = Tracker(config, _nodes(), world_size_m=(200.0, 200.0, 120.0))
    tracker.process(0.0, [_lidar(0.0, [50.0, 50.0, 25.0])])
    tracker.process(0.5, [_lidar(0.5, [50.0, 50.0, 25.0])])
    assert tracker.current is not None and tracker.current.confirmed
    return tracker


def test_cue_only_modality_still_updates_an_unconfirmed_track() -> None:
    tracker = Tracker(_config(), _nodes(), world_size_m=(200.0, 200.0, 120.0))
    tracker.process(0.0, [_lidar(0.0, [50.0, 50.0, 25.0])])
    assert tracker.current is not None and not tracker.current.confirmed

    tracker.process(0.5, [_rf(0.5)])

    assert any(outcome.accepted for outcome in tracker.last_associations)


def test_cue_only_modality_cannot_update_a_confirmed_track() -> None:
    tracker = _confirmed_tracker(_config())
    state_before = np.array(tracker.current.state)

    estimate = tracker.process(1.0, [_rf(1.0, azimuth=1.2)])

    outcome = tracker.last_associations[0]
    assert outcome.accepted is False
    assert outcome.reason == "cue_only"
    # Prediction advances the state but the RF measurement must not correct it.
    assert estimate is not None
    np.testing.assert_allclose(estimate.state[:3], state_before[:3], atol=1e-9)


def test_non_cue_modalities_still_update_a_confirmed_track() -> None:
    tracker = _confirmed_tracker(_config())

    tracker.process(1.0, [_lidar(1.0, [50.5, 50.0, 25.0])])

    assert any(outcome.accepted for outcome in tracker.last_associations)


def test_default_config_has_no_cue_only_modalities() -> None:
    config = FusionConfig(
        acceleration_std_mps2=2.0,
        bearing_gate=9.21,
        position_gate=11.34,
        confirmation_updates=3,
        confirmation_interval_s=2.0,
        coast_s=3.0,
    )
    assert config.cue_only_modalities == ()


def test_presets_mark_rf_as_cue_only() -> None:
    from pathlib import Path

    from uavsim.config import load_config

    for name in ("prototype", "mid_tier", "deployment"):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml")
        assert config.fusion.cue_only_modalities == (Modality.RF,)
