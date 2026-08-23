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
_SPEED_CHECK_SAMPLES = 1201
_SPEED_TOLERANCE_MPS = 1e-9
_CURVE_TOLERANCE_M = 0.01
_MAX_SUBDIVISION_DEPTH = 24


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


def _curve_positions(
    control_points: NDArray[np.float64],
    altitude_parameters: tuple[float, float, float],
    parameter: NDArray[np.float64],
) -> NDArray[np.float64]:
    center, amplitude, phase = altitude_parameters
    horizontal = _bezier(control_points, parameter)
    altitude = center + amplitude * np.sin(2.0 * np.pi * parameter + phase)
    return np.column_stack((horizontal, altitude))


def _curve_velocities(
    control_points: NDArray[np.float64],
    altitude_parameters: tuple[float, float, float],
    parameter: NDArray[np.float64],
    duration: float,
) -> NDArray[np.float64]:
    _, amplitude, phase = altitude_parameters
    horizontal = _bezier_derivative(control_points, parameter) / duration
    vertical = amplitude * (2.0 * np.pi / duration) * np.cos(2.0 * np.pi * parameter + phase)
    return np.column_stack((horizontal, vertical))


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
) -> tuple[NDArray[np.float64], tuple[float, float, float]]:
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
    center, amplitude, phase = _altitude_parameters(
        rng,
        config.scenario.min_altitude_m,
        config.scenario.max_altitude_m,
    )
    altitude_parameters = (center, amplitude, phase)
    return controls, altitude_parameters


def _curve_is_collision_free(
    control_points: NDArray[np.float64],
    altitude_parameters: tuple[float, float, float],
    world: World,
    *,
    tolerance_m: float = _CURVE_TOLERANCE_M,
) -> bool:
    """Check every adaptive cubic leaf segment for world/building collisions."""

    def point(parameter: float) -> NDArray[np.float64]:
        return _curve_positions(control_points, altitude_parameters, np.array([parameter]))[0]

    first = point(0.0)
    last = point(1.0)
    stack: list[tuple[float, float, NDArray[np.float64], NDArray[np.float64], int]] = [(0.0, 1.0, first, last, 0)]
    world_size = np.asarray(world.size_m)
    while stack:
        start_parameter, end_parameter, start, end, depth = stack.pop()
        midpoint_parameter = (start_parameter + end_parameter) / 2.0
        quarter_parameter = (start_parameter + midpoint_parameter) / 2.0
        three_quarter_parameter = (midpoint_parameter + end_parameter) / 2.0
        midpoint = point(midpoint_parameter)
        quarter = point(quarter_parameter)
        three_quarter = point(three_quarter_parameter)
        if (
            np.any(start < 0.0)
            or np.any(start > world_size)
            or np.any(end < 0.0)
            or np.any(end > world_size)
            or np.any(midpoint < 0.0)
            or np.any(midpoint > world_size)
        ):
            return False

        span = end - start
        midpoint_chord = (start + end) / 2.0
        quarter_chord = start + span * 0.25
        three_quarter_chord = start + span * 0.75
        deviation = max(
            float(np.linalg.norm(midpoint - midpoint_chord)),
            float(np.linalg.norm(quarter - quarter_chord)),
            float(np.linalg.norm(three_quarter - three_quarter_chord)),
        )
        if deviation > tolerance_m and depth < _MAX_SUBDIVISION_DEPTH:
            stack.append((midpoint_parameter, end_parameter, midpoint, end, depth + 1))
            stack.append((start_parameter, midpoint_parameter, start, midpoint, depth + 1))
            continue
        if not line_of_sight(start, end, world.buildings):
            return False
    return True


def generate_trajectory(config: SimulatorConfig, run_seed: int) -> tuple[TruthSample, ...]:
    """Generate one deterministic collision-free six-state trajectory."""

    world = World.from_config(config)
    duration = float(config.scenario.duration_s)
    time_step = float(config.scenario.time_step_s)
    sample_count = int(round(duration / time_step)) + 1
    timestamps = np.linspace(0.0, duration, sample_count, dtype=np.float64)
    parameter = timestamps / duration
    speed_parameter = np.linspace(0.0, 1.0, _SPEED_CHECK_SAMPLES, dtype=np.float64)
    rng = rng_for(run_seed, "trajectory")

    for _ in range(MAX_ATTEMPTS):
        controls, altitude_parameters = _sample_candidate(rng, world, config)
        if not _curve_is_collision_free(controls, altitude_parameters, world):
            continue
        speed = np.linalg.norm(_curve_velocities(controls, altitude_parameters, speed_parameter, duration), axis=1)
        if np.any(speed > config.scenario.max_speed_mps + _SPEED_TOLERANCE_MPS):
            continue
        break
    else:
        raise RuntimeError(f"unable to generate trajectory satisfying bounds after {MAX_ATTEMPTS} attempts")

    # Recompute the accepted candidate at the locked truth timestamps and use
    # the analytic derivatives of the cubic/sinusoidal parameterization.
    positions = _curve_positions(controls, altitude_parameters, parameter)
    velocities = _curve_velocities(controls, altitude_parameters, parameter, duration)
    return tuple(
        TruthSample(timestamp=float(timestamp), state=np.concatenate((position, velocity)))
        for timestamp, position, velocity in zip(timestamps, positions, velocities)
    )
