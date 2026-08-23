from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from uavsim.config import SimulatorConfig, load_config
from uavsim.contracts import Modality, TruthSample
from uavsim.sensors.suite import SensorSuite

CONFIG_DIR = Path(__file__).parents[1] / "configs"


def test_sensor_suite_emits_a_five_hertz_camera_at_its_exact_period() -> None:
    """Catches scheduling a 5 Hz sensor on every 0.1-second truth sample."""

    suite = SensorSuite.from_config(_single_clear_camera_config(), root_seed=77)
    truth = [_truth_at(timestamp) for timestamp in np.arange(0.0, 0.5, 0.1)]

    observations = [observation for sample in truth for observation in suite.observe(sample)]

    assert [observation.timestamp for observation in observations] == [0.0, 0.2, 0.4]
    assert [observation.sensor_id for observation in observations] == ["south-west"] * 3


def test_sensor_streams_do_not_change_when_unrelated_sensor_is_disabled() -> None:
    """Catches a shared random stream whose draws depend on acoustic ablation."""

    prototype_config = load_config(CONFIG_DIR / "prototype.yaml")
    truth = [_truth_at(timestamp) for timestamp in np.arange(0.0, 1.1, 0.1)]
    full = SensorSuite.from_config(prototype_config, root_seed=77, run_id=4)
    without_acoustic = SensorSuite.from_config(prototype_config.without("acoustic"), root_seed=77, run_id=4)

    full_camera = [
        observation
        for sample in truth
        for observation in full.observe(sample)
        if observation.modality is Modality.CAMERA
    ]
    ablated_camera = [
        observation
        for sample in truth
        for observation in without_acoustic.observe(sample)
        if observation.modality is Modality.CAMERA
    ]

    assert full_camera
    assert_observations_equal(full_camera, ablated_camera)


def test_sensor_stream_derivation_includes_the_preset() -> None:
    """Catches identical retained streams for distinct configured sensor-performance presets."""

    prototype = SensorSuite.from_config(load_config(CONFIG_DIR / "prototype.yaml"), root_seed=77, run_id=4)
    deployment = SensorSuite.from_config(load_config(CONFIG_DIR / "deployment.yaml"), root_seed=77, run_id=4)

    assert prototype.sensors[0].target_rng.integers(0, 2**32) != deployment.sensors[0].target_rng.integers(0, 2**32)


def test_sensor_suite_orders_same_timestamp_observations_by_sensor_id() -> None:
    """Catches output retaining configuration order instead of deterministic sensor-ID order."""

    observations = SensorSuite.from_config(_two_clear_camera_config(), root_seed=77).observe(_truth_at(0.0))

    assert [observation.sensor_id for observation in observations] == ["south-east", "south-west"]


def _single_clear_camera_config() -> SimulatorConfig:
    config = load_config(CONFIG_DIR / "prototype.yaml")
    node = config.sensor_nodes[0]
    assert node.camera is not None
    camera = replace(
        node.camera,
        detection_probability=1.0,
        fov_horizontal_rad=2.0 * np.pi,
        fov_vertical_rad=np.pi,
        clutter_rate_hz=0.0,
    )
    return replace(
        config,
        world=replace(config.world, buildings=()),
        sensor_nodes=(replace(node, camera=camera, acoustic=None, lidar=None, rf=None),),
    )


def _two_clear_camera_config() -> SimulatorConfig:
    config = load_config(CONFIG_DIR / "prototype.yaml")
    nodes = []
    for node in config.sensor_nodes[:2]:
        assert node.camera is not None
        nodes.append(
            replace(
                node,
                camera=replace(
                    node.camera,
                    range_m=500.0,
                    detection_probability=1.0,
                    fov_horizontal_rad=2.0 * np.pi,
                    fov_vertical_rad=np.pi,
                    clutter_rate_hz=0.0,
                ),
                acoustic=None,
                lidar=None,
                rf=None,
            )
        )
    return replace(config, world=replace(config.world, buildings=()), sensor_nodes=tuple(nodes))


def _truth_at(timestamp: float) -> TruthSample:
    return TruthSample(timestamp=float(timestamp), state=np.array([80.0, 80.0, 75.0, 0.0, 0.0, 0.0]))


def assert_observations_equal(left: list, right: list) -> None:
    assert len(left) == len(right)
    for first, second in zip(left, right, strict=True):
        assert first.timestamp == second.timestamp
        assert first.sensor_id == second.sensor_id
        assert first.modality is second.modality
        assert first.confidence == second.confidence
        assert first.is_clutter is second.is_clutter
        np.testing.assert_array_equal(first.measurement, second.measurement)
        np.testing.assert_array_equal(first.covariance, second.covariance)
