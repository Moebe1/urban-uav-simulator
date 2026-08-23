"""Small, deterministic geometry primitives for the urban truth world."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


def _coordinate(value: Any, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not np.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _point(value: Any, field_name: str) -> np.ndarray:
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{field_name} must be a finite three-dimensional coordinate")
    return point


@dataclass(frozen=True, slots=True, init=False)
class Building:
    """An opaque, axis-aligned building extending upward from ground level."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height: float

    def __init__(
        self,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        height: float | None = None,
        *,
        height_m: float | None = None,
    ) -> None:
        if height is None:
            height = height_m
        elif height_m is not None and float(height) != float(height_m):
            raise ValueError("height and height_m must agree")
        if height is None:
            raise TypeError("missing required building height")

        values = {
            "x_min": _coordinate(x_min, "x_min"),
            "x_max": _coordinate(x_max, "x_max"),
            "y_min": _coordinate(y_min, "y_min"),
            "y_max": _coordinate(y_max, "y_max"),
            "height": _coordinate(height, "height"),
        }
        if values["x_min"] < 0.0 or values["y_min"] < 0.0:
            raise ValueError("building footprint minima must be non-negative")
        if values["x_max"] <= values["x_min"]:
            raise ValueError("x_max must be greater than x_min")
        if values["y_max"] <= values["y_min"]:
            raise ValueError("y_max must be greater than y_min")
        if values["height"] <= 0.0:
            raise ValueError("height must be positive")
        for field_name, value in values.items():
            object.__setattr__(self, field_name, value)

    @property
    def height_m(self) -> float:
        """Metric spelling used by :class:`~uavsim.config.BuildingConfig`."""

        return self.height


def _as_building(value: Any) -> Building:
    if isinstance(value, Building):
        return value
    try:
        return Building(
            x_min=value.x_min,
            x_max=value.x_max,
            y_min=value.y_min,
            y_max=value.y_max,
            height=getattr(value, "height", None),
            height_m=getattr(value, "height_m", None),
        )
    except AttributeError as exc:
        raise TypeError("buildings must contain Building-compatible values") from exc


@dataclass(frozen=True, slots=True, init=False)
class World:
    """A bounded ENU world containing opaque rectangular buildings."""

    size_m: tuple[float, float, float]
    buildings: tuple[Building, ...]

    def __init__(
        self,
        size_m: Iterable[float] | None = None,
        buildings: Iterable[Any] = (),
        *,
        size: Iterable[float] | None = None,
    ) -> None:
        if size_m is None:
            size_m = size
        if size_m is None:
            raise TypeError("missing required world size_m")
        size_values_input = tuple(size_m)
        if size is not None and size_values_input != tuple(size):
            raise ValueError("size_m and size must agree")
        size_values = tuple(
            _coordinate(value, f"size_m[{index}]") for index, value in enumerate(size_values_input)
        )
        if len(size_values) != 3:
            raise ValueError("size_m must contain three numbers")
        if any(value <= 0.0 for value in size_values):
            raise ValueError("size_m values must be positive")

        building_values = tuple(_as_building(value) for value in buildings)
        for building in building_values:
            if (
                building.x_max > size_values[0]
                or building.y_max > size_values[1]
                or building.height > size_values[2]
            ):
                raise ValueError("building must fit within world bounds")
        object.__setattr__(self, "size_m", size_values)
        object.__setattr__(self, "buildings", building_values)

    @classmethod
    def from_config(cls, config: Any) -> World:
        """Build geometry from a validated :class:`SimulatorConfig`."""

        world_config = getattr(config, "world", config)
        return cls(size_m=world_config.size_m, buildings=world_config.buildings)

    @property
    def size(self) -> tuple[float, float, float]:
        return self.size_m

    def contains_point(self, point: Any) -> bool:
        coordinates = _point(point, "point")
        return bool(np.all(coordinates >= 0.0) and np.all(coordinates <= np.asarray(self.size_m)))

    def contains_building_point(self, point: Any) -> bool:
        coordinates = _point(point, "point")
        x, y, z = coordinates
        return any(
            building.x_min <= x <= building.x_max
            and building.y_min <= y <= building.y_max
            and 0.0 <= z <= building.height
            for building in self.buildings
        )

    def line_of_sight(self, origin: Any, target: Any, *, tolerance_m: float = 0.0) -> bool:
        return line_of_sight(origin, target, self.buildings, tolerance_m=tolerance_m)


def _segment_intersects_box(origin: np.ndarray, target: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> bool:
    """Return whether a closed segment intersects a closed axis-aligned box."""

    direction = target - origin
    t_enter = 0.0
    t_exit = 1.0
    for axis in range(3):
        if direction[axis] == 0.0:
            if origin[axis] < minimum[axis] or origin[axis] > maximum[axis]:
                return False
            continue
        t0 = (minimum[axis] - origin[axis]) / direction[axis]
        t1 = (maximum[axis] - origin[axis]) / direction[axis]
        if t0 > t1:
            t0, t1 = t1, t0
        t_enter = max(t_enter, t0)
        t_exit = min(t_exit, t1)
        if t_enter > t_exit:
            return False
    return True


def line_of_sight(origin: Any, target: Any, buildings: Iterable[Any], *, tolerance_m: float = 0.0) -> bool:
    """Return ``False`` when a segment touches an opaque building volume."""

    origin_point = _point(origin, "origin")
    target_point = _point(target, "target")
    tolerance = _coordinate(tolerance_m, "tolerance_m")
    if tolerance < 0.0:
        raise ValueError("tolerance_m must be non-negative")
    if isinstance(buildings, World):
        buildings = buildings.buildings
    for value in buildings:
        building = _as_building(value)
        minimum = np.array([building.x_min - tolerance, building.y_min - tolerance, 0.0], dtype=np.float64)
        maximum = np.array(
            [building.x_max + tolerance, building.y_max + tolerance, building.height + tolerance],
            dtype=np.float64,
        )
        if _segment_intersects_box(origin_point, target_point, minimum, maximum):
            return False
    return True


__all__ = ["Building", "World", "line_of_sight"]
