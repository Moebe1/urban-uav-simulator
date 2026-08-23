"""Bearing-only track initialization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..contracts import FusionObservation, Modality, SensorNode

MIN_RAY_SEPARATION_RAD = float(np.deg2rad(5.0))


def triangulate_bearings(
    observations: Sequence[FusionObservation], nodes: Sequence[SensorNode], world_size_m: tuple[float, float, float]
) -> NDArray[np.float64] | None:
    """Return the least-squares point closest to separated bearing rays, if in bounds."""

    positions = {node.sensor_id: node.position for node in nodes}
    rays: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    for observation in observations:
        is_bearing = observation.modality in (Modality.CAMERA, Modality.ACOUSTIC, Modality.RF)
        if not is_bearing or observation.sensor_id not in positions:
            continue
        azimuth, elevation = observation.measurement
        direction = np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ],
            dtype=np.float64,
        )
        rays.append((positions[observation.sensor_id], direction))
    if len(rays) < 2:
        return None
    maximum_separation = max(
        np.arccos(np.clip(np.dot(first[1], second[1]), -1.0, 1.0))
        for index, first in enumerate(rays)
        for second in rays[index + 1 :]
    )
    if maximum_separation < MIN_RAY_SEPARATION_RAD:
        return None

    system = np.zeros((3, 3), dtype=np.float64)
    target = np.zeros(3, dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    for origin, direction in rays:
        projector = identity - np.outer(direction, direction)
        system += projector
        target += projector @ origin
    position, _, rank, _ = np.linalg.lstsq(system, target, rcond=None)
    bounds = np.asarray(world_size_m, dtype=np.float64)
    if rank < 3 or bounds.shape != (3,) or np.any(bounds <= 0.0) or np.any(position < 0.0) or np.any(position > bounds):
        return None
    return position


__all__ = ["MIN_RAY_SEPARATION_RAD", "triangulate_bearings"]
