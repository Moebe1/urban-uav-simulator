"""Validated, immutable simulator configuration and YAML loading."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .contracts import Modality, SensorNode


def _finite(value: Any, field_name: str, *, minimum: float | None = None) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not np.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    return result


def _probability(value: Any, field_name: str) -> float:
    result = _finite(value, field_name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must be in [0, 1]")
    return result


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive integer") from exc
    if result <= 0 or float(value) != result:
        raise ValueError(f"{field_name} must be a positive integer")
    return result


def _tuple3(value: Any, field_name: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{field_name} must contain three numbers")
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{field_name} must contain three numbers") from exc
    if len(values) != 3:
        raise ValueError(f"{field_name} must contain three numbers")
    return tuple(_finite(item, f"{field_name}[{index}]") for index, item in enumerate(values))  # type: ignore[return-value]


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    return value


def _required(mapping: Mapping[str, Any], field_name: str) -> Any:
    if field_name not in mapping:
        raise ValueError(f"missing required field: {field_name}")
    return mapping[field_name]


def _reject_unknown(mapping: Mapping[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        joined = ", ".join(unknown)
        raise ValueError(f"unknown field(s) in {context}: {joined}")


def _degrees(value: Any, field_name: str) -> float:
    degrees = _finite(value, field_name, minimum=0.0)
    radians = float(np.deg2rad(degrees))
    if not np.isfinite(radians):
        raise ValueError(f"{field_name} must be finite")
    return radians


@dataclass(frozen=True, slots=True)
class BuildingConfig:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height_m: float

    def __post_init__(self) -> None:
        for field_name in ("x_min", "x_max", "y_min", "y_max", "height_m"):
            object.__setattr__(self, field_name, _finite(getattr(self, field_name), field_name, minimum=0.0))
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min")
        if self.y_max <= self.y_min:
            raise ValueError("y_max must be greater than y_min")
        if self.height_m <= 0.0:
            raise ValueError("height_m must be positive")

@dataclass(frozen=True, slots=True)
class WorldConfig:
    size_m: tuple[float, float, float]
    buildings: tuple[BuildingConfig, ...]

    def __post_init__(self) -> None:
        size = _tuple3(self.size_m, "world.size_m")
        if any(axis <= 0.0 for axis in size):
            raise ValueError("world.size_m values must be positive")
        object.__setattr__(self, "size_m", size)
        buildings = tuple(self.buildings)
        for building in buildings:
            if not isinstance(building, BuildingConfig):
                raise ValueError("world.buildings must contain BuildingConfig values")
            if building.x_max > size[0] or building.y_max > size[1] or building.height_m > size[2]:
                raise ValueError("building must fit within world bounds")
        object.__setattr__(self, "buildings", buildings)

    def contains_building_point(self, point: Any) -> bool:
        """Return whether an ENU point lies inside a configured building."""

        coordinates = np.asarray(point, dtype=np.float64)
        if coordinates.shape != (3,) or not np.all(np.isfinite(coordinates)):
            raise ValueError("point must be a finite three-dimensional coordinate")
        x, y, z = coordinates
        return any(
            building.x_min <= x <= building.x_max
            and building.y_min <= y <= building.y_max
            and 0.0 <= z <= building.height_m
            for building in self.buildings
        )

@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    duration_s: float
    time_step_s: float
    min_speed_mps: float
    max_speed_mps: float
    min_altitude_m: float
    max_altitude_m: float
    valid_detection_error_m: float
    rf_silent_probability: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "rf_silent_probability", _probability(self.rf_silent_probability, "rf_silent_probability")
        )
        for field_name in (
            "duration_s",
            "time_step_s",
            "max_speed_mps",
            "min_altitude_m",
            "max_altitude_m",
            "valid_detection_error_m",
        ):
            object.__setattr__(self, field_name, _finite(getattr(self, field_name), field_name, minimum=0.0))
        object.__setattr__(self, "min_speed_mps", _finite(self.min_speed_mps, "min_speed_mps"))
        if self.duration_s <= 0.0:
            raise ValueError("duration_s must be positive")
        if self.time_step_s <= 0.0:
            raise ValueError("time_step_s must be positive")
        if self.min_speed_mps < 0.0:
            raise ValueError("min_speed_mps must be non-negative")
        if self.duration_s != 60.0:
            raise ValueError("duration_s must be exactly 60.0 seconds")
        if self.time_step_s != 0.1:
            raise ValueError("time_step_s must be exactly 0.1 seconds")
        if self.max_speed_mps < self.min_speed_mps:
            raise ValueError("max_speed_mps must be at least min_speed_mps")
        if self.max_altitude_m < self.min_altitude_m:
            raise ValueError("max_altitude_m must be at least min_altitude_m")
        if self.valid_detection_error_m <= 0.0:
            raise ValueError("valid_detection_error_m must be positive")


@dataclass(frozen=True, slots=True)
class BearingConfig:
    """Camera or acoustic bearing sensor performance envelope."""

    modality: Modality
    range_m: float
    rate_hz: float
    detection_probability: float
    azimuth_std_rad: float
    elevation_std_rad: float
    fov_horizontal_rad: float
    fov_vertical_rad: float
    clutter_rate_hz: float
    ambient_noise_multiplier: float

    def __post_init__(self) -> None:
        try:
            modality = self.modality if isinstance(self.modality, Modality) else Modality(self.modality)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported bearing modality: {self.modality!r}") from exc
        if modality not in (Modality.CAMERA, Modality.ACOUSTIC, Modality.RF):
            raise ValueError("bearing modality must be camera, acoustic, or rf")
        object.__setattr__(self, "modality", modality)
        for field_name in ("range_m", "rate_hz", "azimuth_std_rad", "elevation_std_rad", "clutter_rate_hz"):
            object.__setattr__(self, field_name, _finite(getattr(self, field_name), field_name, minimum=0.0))
        object.__setattr__(
            self, "detection_probability", _probability(self.detection_probability, "detection_probability")
        )
        object.__setattr__(
            self, "fov_horizontal_rad", _finite(self.fov_horizontal_rad, "fov_horizontal_rad", minimum=0.0)
        )
        object.__setattr__(self, "fov_vertical_rad", _finite(self.fov_vertical_rad, "fov_vertical_rad", minimum=0.0))
        object.__setattr__(
            self,
            "ambient_noise_multiplier",
            _finite(self.ambient_noise_multiplier, "ambient_noise_multiplier"),
        )
        if self.range_m <= 0.0 or self.rate_hz <= 0.0:
            raise ValueError("range_m and rate_hz must be positive")
        if self.azimuth_std_rad <= 0.0 or self.elevation_std_rad <= 0.0:
            raise ValueError("bearing standard deviations must be positive")
        if self.fov_horizontal_rad <= 0.0 or self.fov_vertical_rad <= 0.0:
            raise ValueError("bearing fields of view must be positive")
        if self.ambient_noise_multiplier <= 0.0:
            raise ValueError("ambient_noise_multiplier must be positive")

    @property
    def max_range_m(self) -> float:
        return self.range_m

    @property
    def horizontal_fov_rad(self) -> float:
        return self.fov_horizontal_rad

    @property
    def vertical_fov_rad(self) -> float:
        return self.fov_vertical_rad


@dataclass(frozen=True, slots=True)
class LidarConfig:
    range_m: float
    rate_hz: float
    detection_probability: float
    noise_std_base_m: float
    noise_std_per_m: float
    clutter_rate_hz: float

    def __post_init__(self) -> None:
        for field_name in ("range_m", "rate_hz", "noise_std_base_m", "noise_std_per_m", "clutter_rate_hz"):
            object.__setattr__(self, field_name, _finite(getattr(self, field_name), field_name, minimum=0.0))
        object.__setattr__(
            self, "detection_probability", _probability(self.detection_probability, "detection_probability")
        )
        if self.range_m <= 0.0 or self.rate_hz <= 0.0:
            raise ValueError("range_m and rate_hz must be positive")
        if self.noise_std_base_m <= 0.0:
            raise ValueError("noise_std_base_m must be positive")

    @property
    def max_range_m(self) -> float:
        return self.range_m

    @property
    def noise_std_at_range(self) -> Any:
        return lambda distance_m: self.noise_std_base_m + self.noise_std_per_m * float(distance_m)


# Named aliases keep call sites expressive while both modalities share the
# same immutable performance-envelope fields.
CameraConfig = BearingConfig
AcousticConfig = BearingConfig


@dataclass(frozen=True, slots=True)
class FusionConfig:
    acceleration_std_mps2: float
    bearing_gate: float
    position_gate: float
    confirmation_updates: int
    confirmation_interval_s: float
    coast_s: float
    cue_only_modalities: tuple[Modality, ...] = ()

    def __post_init__(self) -> None:
        cue_only = tuple(
            item if isinstance(item, Modality) else Modality(item) for item in self.cue_only_modalities
        )
        if len(set(cue_only)) != len(cue_only):
            raise ValueError("cue_only_modalities must be unique")
        if Modality.LIDAR in cue_only:
            raise ValueError("cue_only_modalities must not include lidar")
        object.__setattr__(self, "cue_only_modalities", cue_only)
        object.__setattr__(
            self, "acceleration_std_mps2", _finite(self.acceleration_std_mps2, "acceleration_std_mps2", minimum=0.0)
        )
        object.__setattr__(self, "bearing_gate", _finite(self.bearing_gate, "bearing_gate", minimum=0.0))
        object.__setattr__(self, "position_gate", _finite(self.position_gate, "position_gate", minimum=0.0))
        object.__setattr__(
            self, "confirmation_updates", _positive_int(self.confirmation_updates, "confirmation_updates")
        )
        object.__setattr__(
            self,
            "confirmation_interval_s",
            _finite(self.confirmation_interval_s, "confirmation_interval_s", minimum=0.0),
        )
        object.__setattr__(self, "coast_s", _finite(self.coast_s, "coast_s", minimum=0.0))
        if self.acceleration_std_mps2 <= 0.0 or self.bearing_gate <= 0.0 or self.position_gate <= 0.0:
            raise ValueError("fusion noise and gates must be positive")
        if self.confirmation_interval_s <= 0.0 or self.coast_s <= 0.0:
            raise ValueError("confirmation interval and coast interval must be positive")

    @property
    def process_acceleration_std_mps2(self) -> float:
        return self.acceleration_std_mps2


@dataclass(frozen=True, slots=True)
class MonteCarloConfig:
    default_runs: int
    quick_runs: int
    default_workers: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "default_runs", _positive_int(self.default_runs, "default_runs"))
        object.__setattr__(self, "quick_runs", _positive_int(self.quick_runs, "quick_runs"))
        object.__setattr__(self, "default_workers", _positive_int(self.default_workers, "default_workers"))


@dataclass(frozen=True, slots=True)
class SimulatorConfig:
    preset: str
    world: WorldConfig
    scenario: ScenarioConfig
    sensor_nodes: tuple[SensorNode, ...]
    fusion: FusionConfig
    monte_carlo: MonteCarloConfig

    def __post_init__(self) -> None:
        if not isinstance(self.preset, str) or not self.preset.strip():
            raise ValueError("preset must be a non-empty string")
        nodes = tuple(self.sensor_nodes)
        if not nodes:
            raise ValueError("sensor_nodes must not be empty")
        ids = [node.sensor_id for node in nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("sensor_nodes sensor_id values must be unique")
        for node in nodes:
            if np.any(node.position < 0.0) or np.any(node.position > np.asarray(self.world.size_m)):
                raise ValueError(f"sensor node {node.sensor_id} must be inside world bounds")
            for modality_name in ("camera", "acoustic", "lidar", "rf"):
                modality = getattr(node, modality_name)
                if modality is not None and getattr(modality, "range_m", 0.0) <= 0.0:
                    raise ValueError(f"sensor node {node.sensor_id} has invalid {modality_name} range")
        if self.scenario.min_altitude_m <= 0.0:
            raise ValueError("scenario.min_altitude_m must be positive")
        if self.scenario.max_altitude_m > self.world.size_m[2]:
            raise ValueError("scenario.max_altitude_m must fit within world bounds")
        object.__setattr__(self, "sensor_nodes", nodes)

    def without(self, modality: Modality | str) -> SimulatorConfig:
        """Return an immutable copy with one modality disabled on every node."""

        modality_value = modality if isinstance(modality, Modality) else Modality(modality)
        field_name = modality_value.value
        nodes = tuple(replace(node, **{field_name: None}) for node in self.sensor_nodes)
        return replace(self, sensor_nodes=nodes)

    @property
    def duration_s(self) -> float:
        return self.scenario.duration_s

    @property
    def time_step_s(self) -> float:
        return self.scenario.time_step_s



def _parse_building(raw: Any, index: int) -> BuildingConfig:
    mapping = _mapping(raw, f"world.buildings[{index}]")
    _reject_unknown(mapping, {"x_min", "x_max", "y_min", "y_max", "height_m", "height"}, f"world.buildings[{index}]")
    return BuildingConfig(
        x_min=_finite(_required(mapping, "x_min"), f"world.buildings[{index}].x_min", minimum=0.0),
        x_max=_finite(_required(mapping, "x_max"), f"world.buildings[{index}].x_max", minimum=0.0),
        y_min=_finite(_required(mapping, "y_min"), f"world.buildings[{index}].y_min", minimum=0.0),
        y_max=_finite(_required(mapping, "y_max"), f"world.buildings[{index}].y_max", minimum=0.0),
        height_m=_finite(
            mapping.get("height_m", mapping.get("height")), f"world.buildings[{index}].height_m", minimum=0.0
        ),
    )


def _parse_bearing(raw: Any, modality: Modality, context: str) -> BearingConfig:
    mapping = _mapping(raw, context)
    _reject_unknown(
        mapping,
        {
            "range_m",
            "rate_hz",
            "detection_probability",
            "azimuth_std_deg",
            "elevation_std_deg",
            "fov_horizontal_deg",
            "fov_vertical_deg",
            "clutter_rate_hz",
            "ambient_noise_multiplier",
        },
        context,
    )
    return BearingConfig(
        modality=modality,
        range_m=_required(mapping, "range_m"),
        rate_hz=_required(mapping, "rate_hz"),
        detection_probability=_required(mapping, "detection_probability"),
        azimuth_std_rad=_degrees(_required(mapping, "azimuth_std_deg"), f"{context}.azimuth_std_deg"),
        elevation_std_rad=_degrees(_required(mapping, "elevation_std_deg"), f"{context}.elevation_std_deg"),
        fov_horizontal_rad=_degrees(_required(mapping, "fov_horizontal_deg"), f"{context}.fov_horizontal_deg"),
        fov_vertical_rad=_degrees(_required(mapping, "fov_vertical_deg"), f"{context}.fov_vertical_deg"),
        clutter_rate_hz=_required(mapping, "clutter_rate_hz"),
        ambient_noise_multiplier=mapping.get("ambient_noise_multiplier", 1.0),
    )


def _parse_lidar(raw: Any, context: str) -> LidarConfig:
    mapping = _mapping(raw, context)
    _reject_unknown(
        mapping,
        {"range_m", "rate_hz", "detection_probability", "noise_std_base_m", "noise_std_per_m", "clutter_rate_hz"},
        context,
    )
    return LidarConfig(
        range_m=_required(mapping, "range_m"),
        rate_hz=_required(mapping, "rate_hz"),
        detection_probability=_required(mapping, "detection_probability"),
        noise_std_base_m=_required(mapping, "noise_std_base_m"),
        noise_std_per_m=_required(mapping, "noise_std_per_m"),
        clutter_rate_hz=_required(mapping, "clutter_rate_hz"),
    )


def _parse_node(raw: Any, index: int) -> SensorNode:
    context = f"sensor_nodes[{index}]"
    mapping = _mapping(raw, context)
    _reject_unknown(mapping, {"sensor_id", "position", "camera", "acoustic", "lidar", "rf"}, context)
    node_id = _required(mapping, "sensor_id")
    camera_raw = mapping.get("camera")
    acoustic_raw = mapping.get("acoustic")
    lidar_raw = mapping.get("lidar")
    rf_raw = mapping.get("rf")
    return SensorNode(
        sensor_id=node_id,
        position=np.asarray(_tuple3(_required(mapping, "position"), f"{context}.position"), dtype=np.float64),
        camera=None if camera_raw is None else _parse_bearing(camera_raw, Modality.CAMERA, f"{context}.camera"),
        acoustic=None
        if acoustic_raw is None
        else _parse_bearing(acoustic_raw, Modality.ACOUSTIC, f"{context}.acoustic"),
        lidar=None if lidar_raw is None else _parse_lidar(lidar_raw, f"{context}.lidar"),
        rf=None if rf_raw is None else _parse_bearing(rf_raw, Modality.RF, f"{context}.rf"),
    )


def load_config(path: Path) -> SimulatorConfig:
    """Load and validate one simulator preset from YAML."""

    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"unable to read config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {path}: {exc}") from exc
    document = _mapping(raw, "config")
    _reject_unknown(document, {"preset", "world", "scenario", "sensor_nodes", "fusion", "monte_carlo"}, "config")

    world_raw = _mapping(_required(document, "world"), "world")
    _reject_unknown(world_raw, {"size_m", "buildings"}, "world")
    building_values = _required(world_raw, "buildings")
    if not isinstance(building_values, (list, tuple)):
        raise ValueError("world.buildings must be a list")
    world = WorldConfig(
        size_m=_tuple3(_required(world_raw, "size_m"), "world.size_m"),
        buildings=tuple(_parse_building(value, index) for index, value in enumerate(building_values)),
    )

    scenario_raw = _mapping(_required(document, "scenario"), "scenario")
    _reject_unknown(
        scenario_raw,
        {
            "duration_s",
            "time_step_s",
            "min_speed_mps",
            "max_speed_mps",
            "min_altitude_m",
            "max_altitude_m",
            "valid_detection_error_m",
            "rf_silent_probability",
        },
        "scenario",
    )
    scenario = ScenarioConfig(
        duration_s=_required(scenario_raw, "duration_s"),
        time_step_s=_required(scenario_raw, "time_step_s"),
        min_speed_mps=_required(scenario_raw, "min_speed_mps"),
        max_speed_mps=_required(scenario_raw, "max_speed_mps"),
        min_altitude_m=_required(scenario_raw, "min_altitude_m"),
        max_altitude_m=_required(scenario_raw, "max_altitude_m"),
        valid_detection_error_m=_required(scenario_raw, "valid_detection_error_m"),
        rf_silent_probability=scenario_raw.get("rf_silent_probability", 0.0),
    )

    nodes_raw = _required(document, "sensor_nodes")
    if not isinstance(nodes_raw, (list, tuple)):
        raise ValueError("sensor_nodes must be a list")
    nodes = tuple(_parse_node(value, index) for index, value in enumerate(nodes_raw))

    fusion_raw = _mapping(_required(document, "fusion"), "fusion")
    _reject_unknown(
        fusion_raw,
        {
            "acceleration_std_mps2",
            "bearing_gate",
            "position_gate",
            "confirmation_updates",
            "confirmation_interval_s",
            "coast_s",
            "cue_only_modalities",
        },
        "fusion",
    )
    fusion = FusionConfig(
        acceleration_std_mps2=_required(fusion_raw, "acceleration_std_mps2"),
        bearing_gate=_required(fusion_raw, "bearing_gate"),
        position_gate=_required(fusion_raw, "position_gate"),
        confirmation_updates=_required(fusion_raw, "confirmation_updates"),
        confirmation_interval_s=_required(fusion_raw, "confirmation_interval_s"),
        coast_s=_required(fusion_raw, "coast_s"),
        cue_only_modalities=tuple(fusion_raw.get("cue_only_modalities", ())),
    )

    monte_carlo_raw = _mapping(_required(document, "monte_carlo"), "monte_carlo")
    _reject_unknown(monte_carlo_raw, {"default_runs", "quick_runs", "default_workers"}, "monte_carlo")
    monte_carlo = MonteCarloConfig(
        default_runs=_required(monte_carlo_raw, "default_runs"),
        quick_runs=_required(monte_carlo_raw, "quick_runs"),
        default_workers=_required(monte_carlo_raw, "default_workers"),
    )

    return SimulatorConfig(
        preset=str(_required(document, "preset")),
        world=world,
        scenario=scenario,
        sensor_nodes=nodes,
        fusion=fusion,
        monte_carlo=monte_carlo,
    )
