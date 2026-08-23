"""Passive RF control-link sensor behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsim.config import load_config
from uavsim.contracts import Modality, TruthSample
from uavsim.sensors.suite import SensorSuite

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "prototype.yaml"


@pytest.fixture()
def config():
    return load_config(CONFIG)


def _truth(timestamp: float = 0.0) -> TruthSample:
    return TruthSample(
        timestamp=timestamp,
        uav_id="uav-1",
        state=np.array([100.0, 100.0, 40.0, 1.0, 0.0, 0.0]),
    )


def test_prototype_preset_carries_rf_on_every_corner_node(config) -> None:
    corners = [node for node in config.sensor_nodes if node.sensor_id != "central-mast"]
    assert corners and all(node.rf is not None for node in corners)
    assert config.scenario.rf_silent_probability == 0.3


def test_rf_detection_ignores_building_occlusion(config) -> None:
    """A target hidden from cameras behind a building is still heard by RF."""

    # Position behind the tall central building relative to the south-west node.
    hidden = TruthSample(
        timestamp=0.0,
        uav_id="uav-1",
        state=np.array([100.0, 100.0, 30.0, 0.0, 0.0, 0.0]),
    )
    suite = SensorSuite.from_config(config, root_seed=11, run_id=0)
    seen_modalities = set()
    for tick in range(200):
        timestamp = round(tick * config.time_step_s, 10)
        sample = TruthSample(timestamp=timestamp, uav_id="uav-1", state=hidden.state)
        for observation in suite.observe(sample):
            if not observation.is_clutter:
                seen_modalities.add(observation.modality)
    assert Modality.RF in seen_modalities


def test_rf_silent_run_emits_no_rf_target_observations(config) -> None:
    """Autonomous drones without emissions must be invisible to the RF sensor."""

    silent_run = _find_run(config, emitting=False)
    suite = SensorSuite.from_config(config, root_seed=99, run_id=silent_run)
    for tick in range(600):
        timestamp = round(tick * config.time_step_s, 10)
        sample = TruthSample(timestamp=timestamp, uav_id="uav-1", state=_truth().state)
        for observation in suite.observe(sample):
            if observation.modality is Modality.RF:
                assert observation.is_clutter, "silent run produced an RF target observation"


def test_rf_emitting_flag_is_deterministic_and_ablation_independent(config) -> None:
    first = SensorSuite.from_config(config, root_seed=99, run_id=3).rf_target_emitting
    second = SensorSuite.from_config(config, root_seed=99, run_id=3).rf_target_emitting
    ablated = SensorSuite.from_config(config.without("camera"), root_seed=99, run_id=3).rf_target_emitting
    assert first == second == ablated


def _find_run(config, *, emitting: bool) -> int:
    for run_id in range(64):
        if SensorSuite.from_config(config, root_seed=99, run_id=run_id).rf_target_emitting is emitting:
            return run_id
    raise AssertionError(f"no run with emitting={emitting} in the first 64 run ids")
