"""In-process campaign jobs with a small, locked state machine."""

from __future__ import annotations

import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock
from typing import Callable, Mapping
from uuid import uuid4

import numpy as np

from uavsim.artifacts import write_campaign
from uavsim.config import SimulatorConfig, load_config
from uavsim.evaluation.diagnosis import diagnose_run
from uavsim.evaluation.monte_carlo import ALL, CampaignCancelled, CampaignRequest, CampaignResult, run_campaign
from uavsim.geometry import World

from .models import (
    AblationAggregateDTO,
    AssociationDTO,
    BuildingDTO,
    ConfigSummaryDTO,
    CoverageDTO,
    DistributionDTO,
    ErrorDTO,
    EstimateDTO,
    JobDTO,
    MetricSummaryDTO,
    ObservationDTO,
    PairedDeltaDTO,
    ReplayDiagnosisDTO,
    ReplayDTO,
    ReplayEpisodeDTO,
    ReplayInitializationDTO,
    ReplayRunMetricsDTO,
    ReplaySensorNodeDTO,
    ResultsDTO,
    RunRequest,
    SensorNodeSummaryDTO,
    TruthSampleDTO,
)

# In a PyInstaller bundle the data files live under sys._MEIPASS, not the source tree.
_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
PRESET_PATHS = {
    "prototype": _ROOT / "configs" / "prototype.yaml",
    "mid_tier": _ROOT / "configs" / "mid_tier.yaml",
    "deployment": _ROOT / "configs" / "deployment.yaml",
}
PRESET_DESCRIPTIONS = {
    "prototype": "Inexpensive COTS sensor hypothesis.",
    "mid_tier": "Improved sensor hypothesis.",
    "deployment": "High-quality deployment hypothesis requiring field validation.",
}


class JobServiceError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.error = ErrorDTO(code=code, message=message)
        super().__init__(message)


class JobNotFound(JobServiceError):
    def __init__(self, job_id: str) -> None:
        super().__init__("job_not_found", f"job {job_id} was not found")


class JobTerminal(JobServiceError):
    def __init__(self, job_id: str) -> None:
        super().__init__("job_terminal", f"job {job_id} is already terminal")


class ResultsNotReady(JobServiceError):
    def __init__(self, job_id: str) -> None:
        super().__init__("results_not_ready", f"results for job {job_id} are not ready")


Runner = Callable[[CampaignRequest, Callable[[int, int], None], Callable[[], bool]], CampaignResult]


@dataclass(slots=True)
class _Job:
    job_id: str
    request: RunRequest
    campaign_request: CampaignRequest
    status: str = "queued"
    completed_runs: int = 0
    error: ErrorDTO | None = None
    result: CampaignResult | None = None
    cancelled: Event | None = None


class JobManager:
    """Own local jobs, the fixed preset registry, and their output directories."""

    def __init__(
        self,
        output_root: Path,
        *,
        runner: Runner = run_campaign,
        registry: Mapping[str, SimulatorConfig] | None = None,
    ) -> None:
        self._output_root = Path(output_root)
        self._runner = runner
        self._registry = dict(registry) if registry is not None else _load_fixed_registry()
        self._jobs: dict[str, _Job] = {}
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uavsim-job")
        self._shutdown = False

    def configs(self) -> list[ConfigSummaryDTO]:
        return [
            _config_summary(name, config)
            for name, config in sorted(self._registry.items())
            if name in PRESET_PATHS
        ]

    def start(self, request: RunRequest) -> JobDTO:
        with self._lock:
            if self._shutdown:
                raise RuntimeError("job manager is shut down")
            config = self._registry.get(request.preset)
            if config is None:
                raise ValueError(f"unknown preset: {request.preset}")
            ablations = ALL if request.ablations == ["all"] else tuple(request.ablations)
            campaign_request = CampaignRequest(
                config=config,
                root_seed=request.seed,
                runs=request.runs,
                workers=request.workers,
                ablations=ablations,
                replay_run_id=request.replay_run_id,
                replay_ablation=request.replay_ablation,
            )
            job = _Job(
                job_id=uuid4().hex,
                request=request,
                campaign_request=campaign_request,
                cancelled=Event(),
            )
            self._jobs[job.job_id] = job
            queued = self._job_dto(job)
            self._executor.submit(self._execute, job.job_id)
            return queued

    def get(self, job_id: str) -> JobDTO:
        with self._lock:
            return self._job_dto(self._job(job_id))

    def results(self, job_id: str) -> ResultsDTO:
        with self._lock:
            job = self._job(job_id)
            if job.status != "completed" or job.result is None:
                raise ResultsNotReady(job_id)
            return _results_dto(job.job_id, job.result)

    def replay(self, job_id: str) -> ReplayDTO:
        with self._lock:
            job = self._job(job_id)
            if job.status != "completed" or job.result is None:
                raise ResultsNotReady(job_id)
            return _replay_dto(job.job_id, job.request.preset, job.result)

    def cancel(self, job_id: str) -> JobDTO:
        with self._lock:
            job = self._job(job_id)
            if job.status in ("completed", "failed"):
                raise JobTerminal(job_id)
            if job.status == "cancelled":
                return self._job_dto(job)
            assert job.cancelled is not None
            job.cancelled.set()
            job.status = "cancelled"
            return self._job_dto(job)

    def shutdown(self) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            for job in self._jobs.values():
                if job.status in ("queued", "running"):
                    assert job.cancelled is not None
                    job.cancelled.set()
                    job.status = "cancelled"
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            assert job.cancelled is not None
            if job.cancelled.is_set():
                job.status = "cancelled"
                return
            job.status = "running"

        def progress(completed: int, total: int) -> None:
            with self._lock:
                if job.status in ("queued", "running"):
                    job.completed_runs = max(job.completed_runs, min(completed, total))

        try:
            result = self._runner(job.campaign_request, progress, job.cancelled.is_set)
            if job.cancelled.is_set():
                return
            write_campaign(result, self._output_root / job.job_id)
        except CampaignCancelled:
            with self._lock:
                job.status = "cancelled"
            return
        except Exception as exc:
            with self._lock:
                if job.status != "cancelled":
                    job.status = "failed"
                    job.error = ErrorDTO(code="job_failed", message=str(exc))
            return

        with self._lock:
            if job.status == "cancelled" or job.cancelled.is_set():
                return
            job.result = result
            job.completed_runs = len(result.runs)
            job.status = "completed"

    def _job(self, job_id: str) -> _Job:
        try:
            return self._jobs[job_id]
        except KeyError as exc:
            raise JobNotFound(job_id) from exc

    @staticmethod
    def _job_dto(job: _Job) -> JobDTO:
        return JobDTO(
            job_id=job.job_id,
            status=job.status,
            preset=job.request.preset,
            seed=job.request.seed,
            ablations=list(job.campaign_request.ablations),
            runs_per_set=job.request.runs,
            total_runs=job.request.runs * len(job.campaign_request.ablations),
            completed_runs=job.completed_runs,
            error=job.error,
            results_available=job.status == "completed" and job.result is not None,
            replay_available=job.status == "completed" and job.result is not None,
        )


def _load_fixed_registry() -> dict[str, SimulatorConfig]:
    return {name: load_config(path) for name, path in PRESET_PATHS.items()}


def _config_summary(name: str, config: SimulatorConfig) -> ConfigSummaryDTO:
    return ConfigSummaryDTO(
        name=name,
        description=PRESET_DESCRIPTIONS[name],
        world_size_m=_floats(config.world.size_m),
        duration_s=config.duration_s,
        sensor_nodes=[_summary_node(node) for node in config.sensor_nodes],
        default_runs=config.monte_carlo.quick_runs,
    )


def _summary_node(node: object) -> SensorNodeSummaryDTO:
    modalities = [name for name in ("camera", "acoustic", "lidar", "rf") if getattr(node, name) is not None]
    return SensorNodeSummaryDTO(
        sensor_id=getattr(node, "sensor_id"), position=_floats(getattr(node, "position")), modalities=modalities
    )


def _results_dto(job_id: str, result: CampaignResult) -> ResultsDTO:
    return ResultsDTO(
        job_id=job_id,
        preset=result.request.config.preset,
        seed=result.request.root_seed,
        runs_per_set=result.request.runs,
        total_runs=len(result.runs),
        aggregates={name: _aggregate_dto(value) for name, value in result.aggregates.items()},
        paired_deltas={name: _paired_delta_dto(value) for name, value in result.paired_deltas.items()},
    )


def _aggregate_dto(value: object) -> AblationAggregateDTO:
    return AblationAggregateDTO(
        detection=_metric_summary_dto(getattr(value, "detection")),
        detection_distribution=_distribution_dto(getattr(value, "detection_distribution")),
        rmse=_metric_summary_dto(getattr(value, "rmse")),
        rmse_distribution=_distribution_dto(getattr(value, "rmse_distribution")),
        availability=_metric_summary_dto(getattr(value, "availability")),
        availability_distribution=_distribution_dto(getattr(value, "availability_distribution")),
        accepted_false_alarms=_metric_summary_dto(getattr(value, "accepted_false_alarms")),
        accepted_false_alarms_distribution=_distribution_dto(getattr(value, "accepted_false_alarms_distribution")),
        false_track_probability=float(getattr(value, "false_track_probability")),
    )


def _paired_delta_dto(value: object) -> PairedDeltaDTO:
    return PairedDeltaDTO(
        ablation=getattr(value, "ablation"),
        detection_time=_metric_summary_dto(getattr(value, "detection_time")),
        position_rmse=_metric_summary_dto(getattr(value, "position_rmse")),
        track_availability=_metric_summary_dto(getattr(value, "track_availability")),
        accepted_false_alarms=_metric_summary_dto(getattr(value, "accepted_false_alarms")),
        detection_failure_rate_delta=float(getattr(value, "detection_failure_rate_delta")),
        rmse_failure_rate_delta=float(getattr(value, "rmse_failure_rate_delta")),
        false_track_probability_delta=float(getattr(value, "false_track_probability_delta")),
    )


def _metric_summary_dto(value: object) -> MetricSummaryDTO:
    return MetricSummaryDTO(
        sample_count=getattr(value, "sample_count"),
        failure_count=getattr(value, "failure_count"),
        mean=_finite_or_none(getattr(value, "mean")),
        std=_finite_or_none(getattr(value, "std")),
        p05=_finite_or_none(getattr(value, "p05")),
        p50=_finite_or_none(getattr(value, "p50")),
        p95=_finite_or_none(getattr(value, "p95")),
    )


def _distribution_dto(value: object) -> DistributionDTO:
    return DistributionDTO(
        bin_edges=[float(item) for item in getattr(value, "bin_edges")],
        counts=list(getattr(value, "counts")),
        failure_count=getattr(value, "failure_count"),
    )


def _replay_dto(job_id: str, preset: str, result: CampaignResult) -> ReplayDTO:
    replay = result.replay.replay
    if replay is None:
        raise ResultsNotReady(job_id)
    config = result.request.config
    if result.request.replay_ablation != "full":
        config = config.without(result.request.replay_ablation.removeprefix("no_"))
    return ReplayDTO(
        job_id=job_id,
        preset=preset,
        run_id=result.request.replay_run_id,
        ablation=result.request.replay_ablation,
        duration_s=config.duration_s,
        world_size_m=_floats(config.world.size_m),
        buildings=[BuildingDTO(**_building(item)) for item in config.world.buildings],
        sensor_nodes=[_replay_node(node, config.world.size_m) for node in config.sensor_nodes],
        truth=[
            TruthSampleDTO(timestamp=item.timestamp, uav_id=item.uav_id, state=_floats(item.state))
            for item in replay.truth
        ],
        observations=[
            ObservationDTO(
                timestamp=item.timestamp,
                sensor_id=item.sensor_id,
                modality=item.modality.value,
                measurement=_floats(item.measurement),
                covariance=_matrix(item.covariance),
                confidence=item.confidence,
                is_clutter=item.is_clutter,
            )
            for item in replay.observations
        ],
        estimates=[
            EstimateDTO(
                timestamp=item.timestamp,
                state=_floats(item.state),
                covariance=_matrix(item.covariance),
                confirmed=item.confirmed,
                update_sensor_id=item.update_sensor_id,
                innovation_distance=_finite_or_none(item.innovation_distance),
                association_accepted=item.association_accepted,
            )
            for item in replay.estimates
        ],
        associations=[
            AssociationDTO(
                input_index=item.input_index,
                timestamp=item.timestamp,
                sensor_id=item.sensor_id,
                modality=item.modality.value,
                accepted=item.accepted,
                innovation_distance=_finite_or_none(item.innovation_distance),
                reason=item.reason,
                is_clutter=item.is_clutter,
            )
            for item in replay.associations
        ],
        diagnosis=_diagnosis_dto(replay, config),
        run_metrics=ReplayRunMetricsDTO(
            detection_time_s=_finite_or_none(result.replay.metrics.detection_time_s),
            position_rmse_m=_finite_or_none(result.replay.metrics.position_rmse_m),
            track_availability=result.replay.metrics.track_availability,
            accepted_false_alarms_per_min=result.replay.metrics.accepted_false_alarms_per_min,
            false_track=result.replay.metrics.false_track,
        ),
    )


def _diagnosis_dto(replay: object, config: object) -> ReplayDiagnosisDTO:
    lidar_node = next((node for node in config.sensor_nodes if node.lidar is not None), None)
    diagnosis = diagnose_run(
        replay.truth,
        replay.estimates,
        replay.associations,
        buildings=World.from_config(config).buildings,
        lidar_position=None if lidar_node is None else tuple(float(value) for value in lidar_node.position),
        threshold_m=config.scenario.valid_detection_error_m,
    )
    initialization = None
    if diagnosis.initialization is not None:
        initialization = ReplayInitializationDTO(
            time_s=diagnosis.initialization.time_s,
            method=diagnosis.initialization.method,
            initial_error_m=_finite_or_none(diagnosis.initialization.initial_error_m),
        )
    return ReplayDiagnosisDTO(
        initialization=initialization,
        episodes=[
            ReplayEpisodeDTO(
                start_s=episode.start_s,
                end_s=episode.end_s,
                peak_error_m=episode.peak_error_m,
                coast_fraction=episode.coast_fraction,
                out_of_gate_rejections=episode.out_of_gate_rejections,
                accepted_clutter=episode.accepted_clutter,
                lidar_occluded_fraction=episode.lidar_occluded_fraction,
            )
            for episode in diagnosis.episodes
        ],
    )


def _replay_node(node: object, world_size_m: tuple[float, float, float]) -> ReplaySensorNodeDTO:
    coverage = []
    for modality in ("camera", "acoustic", "lidar", "rf"):
        sensor = getattr(node, modality)
        if sensor is None:
            continue
        coverage.append(
            CoverageDTO(
                modality=modality,
                range_m=sensor.range_m,
                horizontal_fov_rad=getattr(sensor, "horizontal_fov_rad", None),
                vertical_fov_rad=getattr(sensor, "vertical_fov_rad", None),
                camera_boresight_azimuth_rad=_camera_boresight(node, world_size_m) if modality == "camera" else None,
            )
        )
    return ReplaySensorNodeDTO(
        sensor_id=getattr(node, "sensor_id"),
        position=_floats(getattr(node, "position")),
        modalities=[item.modality for item in coverage],
        coverage=coverage,
    )


def _camera_boresight(node: object, world_size_m: tuple[float, float, float]) -> float:
    position = np.asarray(getattr(node, "position"), dtype=np.float64)
    return float(math.atan2(world_size_m[1] / 2.0 - position[1], world_size_m[0] / 2.0 - position[0]))


def _building(value: object) -> dict[str, float]:
    return {
        "x_min": float(getattr(value, "x_min")),
        "x_max": float(getattr(value, "x_max")),
        "y_min": float(getattr(value, "y_min")),
        "y_max": float(getattr(value, "y_max")),
        "height_m": float(getattr(value, "height_m")),
    }


def _floats(values: object) -> list[float]:
    return [float(value) for value in values]


def _matrix(values: object) -> list[list[float]]:
    return [[float(cell) for cell in row] for row in values]


def _finite_or_none(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(float(value)) else float(value)


__all__ = [
    "JobManager",
    "JobNotFound",
    "JobServiceError",
    "JobTerminal",
    "PRESET_PATHS",
    "ResultsNotReady",
]
