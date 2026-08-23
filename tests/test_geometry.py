from __future__ import annotations

import numpy as np

from uavsim.geometry import Building, World, line_of_sight


def test_building_blocks_line_segment_that_crosses_its_volume() -> None:
    building = Building(x_min=40, x_max=60, y_min=40, y_max=60, height=30)

    assert not line_of_sight(np.array([0, 50, 5]), np.array([100, 50, 20]), (building,))


def test_building_does_not_block_segment_above_roof() -> None:
    building = Building(x_min=40, x_max=60, y_min=40, y_max=60, height=30)

    assert line_of_sight(np.array([0, 50, 40]), np.array([100, 50, 40]), (building,))


def test_line_of_sight_treats_touching_an_opaque_building_as_occlusion() -> None:
    building = Building(x_min=40, x_max=60, y_min=40, y_max=60, height=30)

    assert not line_of_sight(np.array([0, 40, 10]), np.array([40, 40, 10]), (building,))


def test_world_contains_configured_building_volume() -> None:
    building = Building(x_min=40, x_max=60, y_min=40, y_max=60, height=30)
    world = World(size_m=(200, 200, 120), buildings=(building,))

    assert world.contains_building_point(np.array([50, 50, 30]))
    assert not world.contains_building_point(np.array([50, 50, 30.1]))
