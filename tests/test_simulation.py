from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from uavsim.config import SimulatorConfig, load_config
from uavsim.contracts import FusionObservation, Modality
from uavsim.fusion.ekf import Tracker
from uavsim.simulation import run_simulation

CONFIG_DIR = Path(__file__).parents[1] / "configs"


@pytest.fixture()
def prototype_config() -> SimulatorConfig:
    return load_config(CONFIG_DIR / "prototype.yaml")


@pytest.fixture()
def noise_free_config(prototype_config: SimulatorConfig) -> SimulatorConfig:
    node = next(item for item in prototype_config.sensor_nodes if item.lidar is not None)
    return replace(
        prototype_config,
        world=replace(prototype_config.world, buildings=()),
        sensor_nodes=(
            replace(
                node,
                camera=None,
                acoustic=None,
                rf=None,
                lidar=replace(
                    node.lidar,
                    range_m=500.0,
                    rate_hz=10.0,
                    detection_probability=1.0,
                    noise_std_base_m=1e-6,
                    noise_std_per_m=0.0,
                    clutter_rate_hz=0.0,
                ),
            ),
        ),
    )


def test_noise_free_simulation_tracks_with_small_error(noise_free_config: SimulatorConfig) -> None:
    result = run_simulation(noise_free_config, root_seed=5, run_id=0, ablation="full")

    assert result.metrics.detection_time_s is not None
    assert result.metrics.position_rmse_m is not None
    assert result.metrics.position_rmse_m < 0.1


def test_fusion_path_never_receives_truth_or_clutter_label(
    prototype_config: SimulatorConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[FusionObservation, ...]] = []
    original_process = Tracker.process

    def recording_process(
        self: Tracker, timestamp: float, observations: tuple[FusionObservation, ...]
    ) -> object:
        seen.append(observations)
        return original_process(self, timestamp, observations)

    monkeypatch.setattr(Tracker, "process", recording_process)
    run_simulation(prototype_config, root_seed=5, run_id=0, ablation="full")

    assert all(isinstance(item, FusionObservation) for batch in seen for item in batch)


def test_simulation_ticks_tracker_for_every_truth_timestamp(
    prototype_config: SimulatorConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    timestamps: list[float] = []
    original_process = Tracker.process

    def recording_process(
        self: Tracker, timestamp: float, observations: tuple[FusionObservation, ...]
    ) -> object:
        timestamps.append(timestamp)
        return original_process(self, timestamp, observations)

    monkeypatch.setattr(Tracker, "process", recording_process)
    run_simulation(prototype_config, root_seed=5, run_id=0, ablation="full")

    assert timestamps == list(np.linspace(0.0, 60.0, 601))


@pytest.mark.parametrize(
    ("ablation", "expected_modality"),
    [
        ("no_camera", Modality.CAMERA),
        ("no_acoustic", Modality.ACOUSTIC),
        ("no_lidar", Modality.LIDAR),
    ],
)
def test_named_ablation_disables_the_matching_modality(
    prototype_config: SimulatorConfig,
    monkeypatch: pytest.MonkeyPatch,
    ablation: str,
    expected_modality: Modality,
) -> None:
    disabled: list[Modality] = []
    original_without = SimulatorConfig.without

    def recording_without(self: SimulatorConfig, modality: Modality) -> SimulatorConfig:
        disabled.append(modality)
        return original_without(self, modality)

    monkeypatch.setattr(SimulatorConfig, "without", recording_without)
    run_simulation(prototype_config, root_seed=5, run_id=0, ablation=ablation)

    assert disabled == [expected_modality]


def test_simulation_rejects_campaign_only_ablation_name(prototype_config: SimulatorConfig) -> None:
    with pytest.raises(ValueError, match="ablation"):
        run_simulation(prototype_config, root_seed=5, run_id=0, ablation="all")


def test_ablation_does_not_change_truth_trajectory(prototype_config: SimulatorConfig) -> None:
    """Catches deriving a trajectory stream from a campaign selection label."""

    full = run_simulation(prototype_config, root_seed=5, run_id=0, ablation="full", keep_replay=True)
    no_lidar = run_simulation(prototype_config, root_seed=5, run_id=0, ablation="no_lidar", keep_replay=True)

    assert full.replay is not None
    assert no_lidar.replay is not None
    assert full.replay.truth == no_lidar.replay.truth
