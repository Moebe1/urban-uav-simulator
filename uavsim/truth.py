"""Truth-world construction helpers and public geometry exports."""

from __future__ import annotations

from typing import Any

from .geometry import Building, World, line_of_sight
from .trajectories import generate_trajectory


def world_from_config(config: Any) -> World:
    """Construct a geometry world from a validated simulator configuration."""

    return World.from_config(config)


build_world = world_from_config


__all__ = ["Building", "World", "build_world", "generate_trajectory", "line_of_sight", "world_from_config"]
