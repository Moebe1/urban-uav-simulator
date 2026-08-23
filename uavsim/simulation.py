"""Deterministic orchestration for one truth, sensing, fusion, and evaluation run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from .config import SimulatorConfig
from .contracts import Observation, TrackEstimate, TruthSample
from .evaluation.metrics import EvaluatedAssociation, RunMetrics, evaluate_run
from .fusion.ekf import Tracker
from .seeding import derive_seed
from .sensors.suite import SensorSuite
from .trajectories import generate_trajectory

_REPLAY_LIMIT = 2_000
_Item = TypeVar("_Item")


@dataclass(frozen=True, slots=True)
class ReplayData:
    """Bounded, ordered data retained for an explicitly requested replay."""

    truth: tuple[TruthSample, ...]
    observations: tuple[Observation, ...]
    estimates: tuple[TrackEstimate, ...]
    associations: tuple[EvaluatedAssociation, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "truth", _bounded(self.truth))
        object.__setattr__(self, "observations", _bounded(self.observations))
        object.__setattr__(self, "estimates", _bounded(self.estimates))
        object.__setattr__(self, "associations", _bounded(self.associations))


@dataclass(frozen=True, slots=True)
class RunResult:
    """One run's compact metrics and optional replay payload."""

    metrics: RunMetrics
    replay: ReplayData | None


def run_simulation(
    config: SimulatorConfig,
    root_seed: int,
    run_id: int,
    ablation: str,
    keep_replay: bool = False,
) -> RunResult:
    """Execute one deterministic run using an evaluator-only observation boundary."""

    run_config = _config_for_ablation(config, ablation)
    truth = generate_trajectory(config, derive_seed(root_seed, config.preset, run_id, "trajectory"))
    suite = SensorSuite.from_config(run_config, root_seed=root_seed, run_id=run_id)
    tracker = Tracker(run_config.fusion, run_config.sensor_nodes, run_config.world.size_m)
    estimates: list[TrackEstimate] = []
    associations: list[EvaluatedAssociation] = []
    replay_observations: list[Observation] | None = [] if keep_replay else None

    for sample in truth:
        evaluator_observations = suite.observe(sample)
        fusion_observations = tuple(item.for_fusion() for item in evaluator_observations)
        estimate = tracker.process(sample.timestamp, fusion_observations)
        if estimate is not None:
            estimates.append(estimate)
        associations.extend(_evaluated_associations(tracker.last_associations, evaluator_observations))
        if replay_observations is not None:
            replay_observations.extend(evaluator_observations)

    metrics = evaluate_run(
        truth=truth,
        estimates=tuple(estimates),
        associations=tuple(associations),
        time_step_s=config.time_step_s,
        valid_detection_error_m=config.scenario.valid_detection_error_m,
        duration_s=config.duration_s,
        run_id=run_id,
        ablation=ablation,
    )
    replay = (
        ReplayData(truth, tuple(replay_observations), tuple(estimates), tuple(associations))
        if replay_observations is not None
        else None
    )
    return RunResult(metrics=metrics, replay=replay)


def _config_for_ablation(config: SimulatorConfig, ablation: str) -> SimulatorConfig:
    if ablation == "full":
        return config
    if ablation == "no_camera":
        return config.without("camera")
    if ablation == "no_acoustic":
        return config.without("acoustic")
    if ablation == "no_lidar":
        return config.without("lidar")
    if ablation == "no_rf":
        return config.without("rf")
    raise ValueError(f"unknown per-run ablation: {ablation!r}")


def _evaluated_associations(
    outcomes: tuple, observations: tuple[Observation, ...]
) -> tuple[EvaluatedAssociation, ...]:
    return tuple(
        EvaluatedAssociation(
            input_index=outcome.input_index,
            timestamp=outcome.timestamp,
            sensor_id=outcome.sensor_id,
            modality=outcome.modality,
            accepted=outcome.accepted,
            innovation_distance=outcome.innovation_distance,
            reason=outcome.reason,
            is_clutter=observations[outcome.input_index].is_clutter,
        )
        for outcome in outcomes
    )


def _bounded(items: tuple[_Item, ...]) -> tuple[_Item, ...]:
    if len(items) <= _REPLAY_LIMIT:
        return items
    return tuple(items[index * (len(items) - 1) // (_REPLAY_LIMIT - 1)] for index in range(_REPLAY_LIMIT))


__all__ = ["ReplayData", "RunResult", "run_simulation"]
