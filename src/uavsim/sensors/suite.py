"""Deterministic scheduling and random-stream isolation for sensor models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

from ..config import SimulatorConfig
from ..contracts import Modality, Observation, TruthSample
from ..geometry import World
from ..seeding import rng_for
from .bearing import BearingSensor
from .lidar import LidarSensor

_Sensor: TypeAlias = BearingSensor | LidarSensor


@dataclass(slots=True)
class _ScheduledSensor:
    sensor: _Sensor
    rate_hz: float
    target_rng: np.random.Generator
    clutter_rng: np.random.Generator


@dataclass(slots=True)
class SensorSuite:
    """Configured sensor instances with independent target and clutter streams."""

    world: World
    time_step_s: float
    sensors: tuple[_ScheduledSensor, ...]

    @classmethod
    def from_config(cls, config: SimulatorConfig, root_seed: int, run_id: int = 0) -> SensorSuite:
        """Construct per-run streams that are stable across modality ablations."""

        scheduled: list[_ScheduledSensor] = []
        for node in config.sensor_nodes:
            for modality, sensor_config in (
                (Modality.CAMERA, node.camera),
                (Modality.ACOUSTIC, node.acoustic),
                (Modality.LIDAR, node.lidar),
            ):
                if sensor_config is None:
                    continue
                sensor: _Sensor
                if modality is Modality.LIDAR:
                    sensor = LidarSensor(node.sensor_id, node.position, sensor_config)
                else:
                    sensor = BearingSensor(node.sensor_id, node.position, sensor_config)
                scheduled.append(
                    _ScheduledSensor(
                        sensor=sensor,
                        rate_hz=sensor_config.rate_hz,
                        target_rng=rng_for(
                            root_seed, config.preset, run_id, node.sensor_id, f"{modality.value}:target"
                        ),
                        clutter_rng=rng_for(
                            root_seed, config.preset, run_id, node.sensor_id, f"{modality.value}:clutter"
                        ),
                    )
                )
        return cls(world=World.from_config(config), time_step_s=config.time_step_s, sensors=tuple(scheduled))

    def observe(self, truth: TruthSample) -> tuple[Observation, ...]:
        """Emit observations due at this truth timestamp, sorted deterministically."""

        tick = round(truth.timestamp / self.time_step_s)
        if not np.isclose(tick * self.time_step_s, truth.timestamp, rtol=0.0, atol=1e-9):
            raise ValueError("truth timestamp must align with the configured time step")
        observations: list[Observation] = []
        for scheduled in self.sensors:
            period_ticks = round(1.0 / (scheduled.rate_hz * self.time_step_s))
            if period_ticks <= 0 or not np.isclose(
                period_ticks * scheduled.rate_hz * self.time_step_s, 1.0, rtol=0.0, atol=1e-9
            ):
                raise ValueError("sensor rate must align with the configured time step")
            if tick % period_ticks == 0:
                observations.extend(
                    scheduled.sensor.observe(truth, self.world, scheduled.target_rng, scheduled.clutter_rng)
                )
        return tuple(sorted(observations, key=_observation_sort_key))


def _observation_sort_key(item: Observation) -> tuple[float, str, str, bool]:
    return (item.timestamp, item.sensor_id, item.modality.value, item.is_clutter)


__all__ = ["SensorSuite"]
