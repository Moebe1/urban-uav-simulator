from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uavsim.config import SimulatorConfig, load_config
from uavsim.geometry import World
from uavsim.trajectories import generate_trajectory
from uavsim.truth import world_from_config

CONFIG_DIR = Path(__file__).parents[1] / "configs"


@pytest.fixture()
def prototype_config() -> SimulatorConfig:
    return load_config(CONFIG_DIR / "prototype.yaml")


def test_world_from_config_preserves_bounds_and_buildings(prototype_config: SimulatorConfig) -> None:
    world = world_from_config(prototype_config)

    assert isinstance(world, World)
    assert world.size_m == prototype_config.world.size_m
    assert len(world.buildings) == len(prototype_config.world.buildings)


def test_trajectory_is_reproducible_bounded_and_collision_free(prototype_config: SimulatorConfig) -> None:
    first = generate_trajectory(prototype_config, run_seed=1234)
    second = generate_trajectory(prototype_config, run_seed=1234)

    assert first == second
    assert first[0].timestamp == 0.0
    assert first[-1].timestamp == prototype_config.scenario.duration_s
    assert len(first) == 601
    for sample in first:
        assert 0 <= sample.state[0] <= 200
        assert 0 <= sample.state[1] <= 200
        assert 0 < sample.state[2] <= 120
        assert not prototype_config.world.contains_building_point(sample.state[:3])


def test_trajectory_velocity_matches_sampled_position_derivative(prototype_config: SimulatorConfig) -> None:
    trajectory = generate_trajectory(prototype_config, run_seed=1234)
    positions = np.stack([sample.state[:3] for sample in trajectory])
    velocities = np.stack([sample.state[3:] for sample in trajectory])
    dt = prototype_config.scenario.time_step_s

    np.testing.assert_allclose(velocities[1:-1], (positions[2:] - positions[:-2]) / (2.0 * dt), atol=0.1)
