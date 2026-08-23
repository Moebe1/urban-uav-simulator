from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import uavsim.trajectories as trajectories_module
from uavsim.config import SimulatorConfig, load_config
from uavsim.geometry import Building, World, line_of_sight
from uavsim.trajectories import (
    _bezier,
    _conservative_speed_bound_mps,
    _curve_is_collision_free,
    _curve_velocities,
    generate_trajectory,
)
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


@pytest.mark.parametrize("run_seed", [0, 17, 42, 1234])
def test_generated_trajectory_speeds_respect_the_configured_upper_bound(
    prototype_config: SimulatorConfig, run_seed: int
) -> None:
    trajectory = generate_trajectory(prototype_config, run_seed=run_seed)
    speeds = np.array([np.linalg.norm(sample.state[3:]) for sample in trajectory])

    assert np.all(speeds <= prototype_config.scenario.max_speed_mps + 1e-9)
    assert np.all(speeds >= 0.0)


def test_trajectory_rejects_candidates_above_a_zero_speed_ceiling(prototype_config: SimulatorConfig) -> None:
    restricted = replace(
        prototype_config,
        scenario=replace(prototype_config.scenario, min_speed_mps=0.0, max_speed_mps=0.0),
    )

    with pytest.raises(RuntimeError, match="trajectory"):
        generate_trajectory(restricted, run_seed=1234)


def test_adaptive_curve_collision_check_catches_a_narrow_building() -> None:
    controls = np.array([[0.0, 100.0], [0.0, 200.0], [200.0, 200.0], [200.0, 100.0]])
    building = World(
        size_m=(200.0, 200.0, 120.0),
        buildings=(
            Building(x_min=0.0292, x_max=1.0292, y_min=108.23, y_max=109.23, height=30.0),
        ),
    )
    coarse_parameter = np.linspace(0.0, 1.0, 8)
    coarse_positions = np.column_stack((_bezier(controls, coarse_parameter), np.full(8, 20.0)))

    assert all(
        line_of_sight(first, second, building.buildings)
        for first, second in zip(coarse_positions[:-1], coarse_positions[1:])
    )
    assert not _curve_is_collision_free(controls, (20.0, 0.0, 0.0), building)
    assert _curve_is_collision_free(controls, (40.0, 0.0, 0.0), building)


def test_conservative_speed_bound_catches_control_hull_peak_between_samples() -> None:
    controls = np.array([[20.0, 10.0], [24.6666667, 10.0], [18.0, 10.0], [22.6666667, 10.0]])
    altitude_parameters = (20.0, 0.0, 0.0)
    sampled_parameter = np.linspace(0.0, 1.0, 601)
    sampled_speed = np.linalg.norm(_curve_velocities(controls, altitude_parameters, sampled_parameter, 1.0), axis=1)

    assert np.max(sampled_speed) <= 15.0
    assert _conservative_speed_bound_mps(controls, altitude_parameters, 1.0) > 15.0


def test_adaptive_collision_check_rejects_unproven_leaf_at_depth_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    controls = np.array([[0.0, 20.0], [0.0, 180.0], [180.0, 180.0], [180.0, 20.0]])
    world = World(size_m=(200.0, 200.0, 120.0), buildings=())
    monkeypatch.setattr(trajectories_module, "_MAX_SUBDIVISION_DEPTH", 0)

    assert not _curve_is_collision_free(controls, (20.0, 0.0, 0.0), world)


def test_adaptive_collision_check_expands_xy_and_roof_by_tolerance() -> None:
    building = World(
        size_m=(200.0, 200.0, 120.0),
        buildings=(Building(x_min=40.0, x_max=60.0, y_min=40.0, y_max=60.0, height=30.0),),
    )
    near_side = np.array([[0.0, 60.005], [40.0, 60.005], [60.0, 60.005], [100.0, 60.005]])
    near_roof = np.array([[0.0, 50.0], [40.0, 50.0], [60.0, 50.0], [100.0, 50.0]])

    assert line_of_sight(np.array([0.0, 60.005, 20.0]), np.array([100.0, 60.005, 20.0]), building.buildings)
    assert not _curve_is_collision_free(near_side, (20.0, 0.0, 0.0), building)
    assert line_of_sight(np.array([0.0, 50.0, 30.005]), np.array([100.0, 50.0, 30.005]), building.buildings)
    assert not _curve_is_collision_free(near_roof, (30.005, 0.0, 0.0), building)
