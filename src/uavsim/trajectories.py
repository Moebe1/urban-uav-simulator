"""Seeded, bounded UAV truth trajectory generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .contracts import TruthSample
from .geometry import World, line_of_sight
from .seeding import rng_for

if TYPE_CHECKING:
    from .config import SimulatorConfig


MAX_ATTEMPTS = 256
MAX_TRAJECTORY_ATTEMPTS = MAX_ATTEMPTS
_VALIDATION_SAMPLES = 1201


def _bezier(control_points: NDArray[np.float64], parameter: NDArray[np.float64]) -> NDArray[np.float64]:
    one_minus = 1.0 - parameter
    return (
        one_minus[:, None] ** 3 * control_points[0]
        + 3.0 * one_minus[:, None] ** 2 * parameter[:, None] * control_points[1]
        + 3.0 * one_minus[:, None] * parameter[:, None] ** 2 * control_points[2]
        + parameter[:, None] ** 3 * control_points[3]
    )


def _bezier_derivative(control_points: NDArray[np.float64], parameter: NDArray[np.float64]) -> NDArray[np.float64]:
    one_minus = 1.0 - parameter
    return 3.0 * (
        one_minus[:, None] ** 2 * (control_points[1] - control_points[0])
        + 2.0 * one_minus[:, None] * parameter[:, None] * (control_points[2] - control_points[1])
        + parameter[:, None] ** 2 * (control_points[3] - control_points[2])
    )


def _entry_and_exit(rng: np.random.Generator, size_m: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    width, depth, _ = size_m
    edge = int(rng.integers(0, 4))
    if edge == 0:
        return np.array([0.0, rng.uniform(0.0, depth)]), np.array([width, rng.uniform(0.0, depth)])
    if edge == 1:
        return np.array([width, rng.uniform(0.0, depth)]), np.array([0.0, rng.uniform(0.0, depth)])
    if edge == 2:
        return np.array([rng.uniform(0.0, width), 0.0]), np.array([rng.uniform(0.0, width), depth])
    return np.array([rng.uniform(0.0, width), depth]), np.array([rng.uniform(0.0, width), 0.0])


def _altitude_parameters(
    rng: np.random.Generator, minimum: float, maximum: float
) -> tuple[float, float, float]:
    span = maximum - minimum
    if span == 0.0:
        return minimum, 0.0, float(rng.uniform(0.0, 2.0 * np.pi))
    amplitude = float(rng.uniform(0.0, 0.4 * span))
    center = float(rng.uniform(minimum + amplitude, maximum - amplitude))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    return center, amplitude, phase


def _sample_candidate(
    rng: np.random.Generator,
    world: World,
    config: SimulatorConfig,
    parameter: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[float, float, float]]:
    start, finish = _entry_and_exit(rng, world.size_m)
    width, depth, _ = world.size_m
    controls = np.array(
        [
            start,
            [rng.uniform(0.0, width), rng.uniform(0.0, depth)],
            [rng.uniform(0.0, width), rng.uniform(0.0, depth)],
            finish,
        ],
        dtype=np.float64,
    )
    horizontal = _bezier(controls, parameter)
    center, amplitude, phase = _altitude_parameters(
        rng,
        config.scenario.min_altitude_m,
        config.scenario.max_altitude_m,
    )
    angle = 2.0 * np.pi * parameter + phase
    altitude = center + amplitude * np.sin(angle)
    position = np.column_stack((horizontal, altitude))
    return position, controls, (center, amplitude, phase)


def _is_collision_free(position: NDArray[np.float64], world: World) -> bool:
    if np.any(position < 0.0) or np.any(position > np.asarray(world.size_m)):
        return False
    if any(world.contains_building_point(point) for point in position):
        return False
    return all(line_of_sight(first, second, world.buildings) for first, second in zip(position[:-1], position[1:]))


def generate_trajectory(config: SimulatorConfig, run_seed: int) -> tuple[TruthSample, ...]:
    """Generate one deterministic collision-free six-state trajectory."""

    world = World.from_config(config)
    duration = float(config.scenario.duration_s)
    time_step = float(config.scenario.time_step_s)
    sample_count = int(round(duration / time_step)) + 1
    timestamps = np.linspace(0.0, duration, sample_count, dtype=np.float64)
    parameter = timestamps / duration
    validation_parameter = np.linspace(0.0, 1.0, _VALIDATION_SAMPLES, dtype=np.float64)
    rng = rng_for(run_seed, "trajectory")

    for _ in range(MAX_ATTEMPTS):
        candidate, controls, altitude_parameters = _sample_candidate(rng, world, config, validation_parameter)
        if not _is_collision_free(candidate, world):
            continue
        break
    else:
        raise RuntimeError(f"unable to generate collision-free trajectory after {MAX_ATTEMPTS} attempts")

    # Recompute the accepted candidate at the locked truth timestamps and use
    # the analytic derivatives of the cubic/sinusoidal parameterization.
    horizontal = _bezier(controls, parameter)
    horizontal_velocity = _bezier_derivative(controls, parameter) / duration
    center, amplitude, phase = altitude_parameters
    angle = 2.0 * np.pi * parameter + phase
    altitude = center + amplitude * np.sin(angle)
    vertical_velocity = amplitude * (2.0 * np.pi / duration) * np.cos(angle)

    positions = np.column_stack((horizontal, altitude))
    velocities = np.column_stack((horizontal_velocity, vertical_velocity))
    return tuple(
        TruthSample(timestamp=float(timestamp), state=np.concatenate((position, velocity)))
        for timestamp, position, velocity in zip(timestamps, positions, velocities)
    )
