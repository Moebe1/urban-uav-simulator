from __future__ import annotations

from dataclasses import replace

import numpy as np

from uavsim.config import BearingConfig
from uavsim.contracts import Modality, TruthSample
from uavsim.geometry import Building, World
from uavsim.sensors.bearing import BearingSensor, bearing_from, wrap_angle


def test_bearing_uses_azimuth_and_elevation() -> None:
    """Catches swapping elevation for vertical offset rather than elevation angle."""

    result = bearing_from(np.zeros(3), np.array([1.0, 1.0, np.sqrt(2.0)]))

    np.testing.assert_allclose(result, [np.pi / 4, np.pi / 4])


def test_wrap_angle_normalizes_to_closed_open_pi_interval() -> None:
    """Catches bearing noise leaving the angular representation unnormalized."""

    assert wrap_angle(3 * np.pi) == -np.pi
    assert wrap_angle(-3 * np.pi / 2) == np.pi / 2


def test_camera_does_not_emit_target_detection_through_building() -> None:
    """Catches a camera that ignores optical line-of-sight occlusion."""

    sensor = BearingSensor(
        sensor_id="camera-1",
        position=np.array([0.0, 10.0, 10.0]),
        config=_bearing_config(Modality.CAMERA),
    )
    truth = TruthSample(timestamp=1.0, state=np.array([100.0, 10.0, 10.0, 0.0, 0.0, 0.0]))
    world = World(
        size_m=(200.0, 200.0, 120.0),
        buildings=(Building(40.0, 60.0, 0.0, 20.0, 30.0),),
    )

    assert sensor.observe(truth, world, np.random.default_rng(1)) == ()


def test_camera_field_of_view_is_relative_to_world_centre_boresight() -> None:
    """Catches camera FOV being centered on global east instead of its inward boresight."""

    sensor = BearingSensor(
        sensor_id="camera-1",
        position=np.array([10.0, 10.0, 8.0]),
        config=replace(_bearing_config(Modality.CAMERA), fov_horizontal_rad=0.2),
    )
    world = World(size_m=(200.0, 200.0, 120.0))
    inward_truth = TruthSample(timestamp=1.0, state=np.array([100.0, 100.0, 8.0, 0.0, 0.0, 0.0]))
    east_truth = TruthSample(timestamp=1.0, state=np.array([100.0, 10.0, 8.0, 0.0, 0.0, 0.0]))

    assert len(sensor.observe(inward_truth, world, np.random.default_rng(1))) == 1
    assert sensor.observe(east_truth, world, np.random.default_rng(1)) == ()


def test_acoustic_emits_target_detection_through_building() -> None:
    """Catches an acoustic array that incorrectly uses optical line-of-sight."""

    sensor = BearingSensor(
        sensor_id="acoustic-1",
        position=np.array([0.0, 10.0, 10.0]),
        config=_bearing_config(Modality.ACOUSTIC),
    )
    truth = TruthSample(timestamp=1.0, state=np.array([100.0, 10.0, 10.0, 0.0, 0.0, 0.0]))
    world = World(
        size_m=(200.0, 200.0, 120.0),
        buildings=(Building(40.0, 60.0, 0.0, 20.0, 30.0),),
    )

    observations = sensor.observe(truth, world, np.random.default_rng(1))

    assert len(observations) == 1
    assert observations[0].modality is Modality.ACOUSTIC
    assert observations[0].is_clutter is False


def test_acoustic_suppresses_target_outside_its_vertical_field_of_view() -> None:
    """Catches acoustic target observations that ignore configured vertical FoV."""

    sensor = BearingSensor(
        sensor_id="acoustic-1",
        position=np.array([0.0, 10.0, 10.0]),
        config=replace(_bearing_config(Modality.ACOUSTIC), fov_vertical_rad=0.2),
    )
    world = World(size_m=(200.0, 200.0, 120.0))
    above_fov_truth = TruthSample(timestamp=1.0, state=np.array([100.0, 10.0, 60.0, 0.0, 0.0, 0.0]))

    assert sensor.observe(above_fov_truth, world, np.random.default_rng(1)) == ()


def test_acoustic_uncertainty_increases_with_range_and_ambient_noise() -> None:
    """Catches acoustic range or ambient noise being ignored for uncertainty."""

    low_noise = BearingSensor(
        sensor_id="acoustic-low",
        position=np.zeros(3),
        config=_bearing_config(Modality.ACOUSTIC, ambient_noise_multiplier=1.0),
    )
    high_noise = BearingSensor(
        sensor_id="acoustic-high",
        position=np.zeros(3),
        config=_bearing_config(Modality.ACOUSTIC, ambient_noise_multiplier=3.0),
    )
    nearby_truth = TruthSample(timestamp=1.0, state=np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    farther_truth = TruthSample(timestamp=1.0, state=np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    world = World(size_m=(200.0, 200.0, 120.0))

    low = low_noise.observe(nearby_truth, world, np.random.default_rng(2))[0]
    far = low_noise.observe(farther_truth, world, np.random.default_rng(2))[0]
    high = high_noise.observe(nearby_truth, world, np.random.default_rng(2))[0]

    assert low.covariance[0, 0] < far.covariance[0, 0]
    np.testing.assert_allclose(high.covariance, low.covariance * 9.0)


def _bearing_config(modality: Modality, ambient_noise_multiplier: float = 1.0) -> BearingConfig:
    return BearingConfig(
        modality=modality,
        range_m=150.0,
        rate_hz=5.0,
        detection_probability=1.0,
        azimuth_std_rad=0.1,
        elevation_std_rad=0.2,
        fov_horizontal_rad=2 * np.pi,
        fov_vertical_rad=np.pi,
        clutter_rate_hz=0.0,
        ambient_noise_multiplier=ambient_noise_multiplier,
    )
