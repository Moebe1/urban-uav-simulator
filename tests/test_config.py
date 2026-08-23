from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from uavsim.config import load_config

CONFIG_DIR = Path(__file__).parents[1] / "configs"


def test_load_config_exposes_five_nodes_and_one_central_lidar() -> None:
    config = load_config(CONFIG_DIR / "prototype.yaml")

    assert len(config.sensor_nodes) == 5
    assert sum(node.lidar is not None for node in config.sensor_nodes) == 1
    lidar_node = next(node for node in config.sensor_nodes if node.lidar is not None)
    assert lidar_node.sensor_id == "central-mast"
    assert lidar_node.position[2] == max(node.position[2] for node in config.sensor_nodes)
    assert config.world.size_m == (200.0, 200.0, 120.0)
    assert config.scenario.duration_s == 60.0
    assert config.scenario.time_step_s == 0.1


def test_world_config_exposes_building_containment_and_scenario_shortcuts() -> None:
    config = load_config(CONFIG_DIR / "prototype.yaml")

    assert config.world.contains_building_point([40.0, 40.0, 5.0])
    assert not config.world.contains_building_point([40.0, 40.0, 30.0])
    assert config.duration_s == config.scenario.duration_s
    assert config.time_step_s == config.scenario.time_step_s


def test_load_config_preserves_locked_sensor_envelopes() -> None:
    prototype = load_config(CONFIG_DIR / "prototype.yaml")
    mid_tier = load_config(CONFIG_DIR / "mid_tier.yaml")
    deployment = load_config(CONFIG_DIR / "deployment.yaml")

    prototype_camera = prototype.sensor_nodes[0].camera
    mid_camera = mid_tier.sensor_nodes[0].camera
    deployment_camera = deployment.sensor_nodes[0].camera
    assert prototype_camera is not None
    assert mid_camera is not None
    assert deployment_camera is not None
    assert (prototype_camera.range_m, prototype_camera.rate_hz) == (130.0, 5.0)
    assert (mid_camera.range_m, mid_camera.rate_hz) == (180.0, 5.0)
    assert (deployment_camera.range_m, deployment_camera.rate_hz) == (240.0, 10.0)
    assert prototype_camera.azimuth_std_rad > mid_camera.azimuth_std_rad > deployment_camera.azimuth_std_rad
    assert prototype_camera.clutter_rate_hz > mid_camera.clutter_rate_hz > deployment_camera.clutter_rate_hz


def test_load_config_rejects_unknown_top_level_fields(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("world: {}\nunexpected: true\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown field.*unexpected"):
        load_config(invalid)


def test_load_config_rejects_invalid_numeric_ranges(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.yaml"
    document = yaml.safe_load((CONFIG_DIR / "prototype.yaml").read_text(encoding="utf-8"))
    document["scenario"]["time_step_s"] = 0
    invalid.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValueError, match="time_step_s"):
        load_config(invalid)


def test_load_config_accepts_zero_speed_floor_and_rejects_negative_floor(tmp_path: Path) -> None:
    valid_document = yaml.safe_load((CONFIG_DIR / "prototype.yaml").read_text(encoding="utf-8"))
    valid_document["scenario"]["min_speed_mps"] = 0.0
    valid = tmp_path / "zero-speed-floor.yaml"
    valid.write_text(yaml.safe_dump(valid_document), encoding="utf-8")

    assert load_config(valid).scenario.min_speed_mps == 0.0

    invalid_document = yaml.safe_load((CONFIG_DIR / "prototype.yaml").read_text(encoding="utf-8"))
    invalid_document["scenario"]["min_speed_mps"] = -0.1
    invalid = tmp_path / "negative-speed-floor.yaml"
    invalid.write_text(yaml.safe_dump(invalid_document), encoding="utf-8")

    with pytest.raises(ValueError, match="min_speed_mps must be non-negative"):
        load_config(invalid)


@pytest.mark.parametrize("multiplier", [0.0, -0.1])
def test_load_config_rejects_non_positive_acoustic_ambient_noise_multiplier(tmp_path: Path, multiplier: float) -> None:
    """Catches a zero ambient multiplier producing invalid acoustic covariance."""

    document = yaml.safe_load((CONFIG_DIR / "prototype.yaml").read_text(encoding="utf-8"))
    document["sensor_nodes"][0]["acoustic"]["ambient_noise_multiplier"] = multiplier
    invalid = tmp_path / "invalid-ambient-noise.yaml"
    invalid.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValueError, match="ambient_noise_multiplier must be positive"):
        load_config(invalid)


@pytest.mark.parametrize("preset", ["prototype", "mid_tier", "deployment"])
def test_presets_use_the_locked_zero_to_fifteen_speed_envelope(preset: str) -> None:
    config = load_config(CONFIG_DIR / f"{preset}.yaml")

    assert config.scenario.min_speed_mps == 0.0
    assert config.scenario.max_speed_mps == 15.0


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("duration_s", 59.0, "duration_s must be exactly 60.0 seconds"),
        ("time_step_s", 0.2, "time_step_s must be exactly 0.1 seconds"),
    ],
)
def test_load_config_rejects_non_milestone_duration_or_step(
    tmp_path: Path, field_name: str, value: float, message: str
) -> None:
    invalid = tmp_path / f"invalid-{field_name}.yaml"
    document = yaml.safe_load((CONFIG_DIR / "prototype.yaml").read_text(encoding="utf-8"))
    document["scenario"][field_name] = value
    invalid.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(invalid)
