"""Pydantic request and response contracts for the local job service."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_RUNS = 10_000
MAX_REPLAY_RECORDS = 2_000
ALL_ABLATIONS = ("full", "no_camera", "no_acoustic", "no_lidar", "no_rf")
PresetName = Literal["prototype", "mid_tier", "deployment"]
AblationName = Literal["full", "no_camera", "no_acoustic", "no_lidar", "no_rf"]
AblationSelection = Literal["all", "full", "no_camera", "no_acoustic", "no_lidar", "no_rf"]
JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunRequest(_StrictModel):
    preset: PresetName
    runs: int = Field(ge=1, le=MAX_RUNS)
    seed: int = Field(ge=0, le=2**64 - 1)
    ablations: list[AblationSelection] = Field(min_length=1, max_length=4)
    workers: int = Field(default=1, ge=1)
    replay_run_id: int = Field(default=0, ge=0)
    replay_ablation: AblationName = "full"

    @field_validator("workers")
    @classmethod
    def workers_must_fit_host(cls, value: int) -> int:
        if value > (os.cpu_count() or 1):
            raise ValueError("workers must not exceed CPU count")
        return value

    @model_validator(mode="after")
    def selected_replay_must_be_requested(self) -> RunRequest:
        if self.replay_run_id >= self.runs:
            raise ValueError("replay_run_id must select a requested run")
        if len(set(self.ablations)) != len(self.ablations):
            raise ValueError("ablations must be unique")
        if "all" in self.ablations and len(self.ablations) != 1:
            raise ValueError("all must be the only ablation selector")
        selected = ALL_ABLATIONS if self.ablations == ["all"] else self.ablations
        if self.replay_ablation not in selected:
            raise ValueError("replay_ablation must select a requested ablation")
        return self


class ErrorDTO(_StrictModel):
    code: str
    message: str


class SensorNodeSummaryDTO(_StrictModel):
    sensor_id: str
    position: list[float] = Field(min_length=3, max_length=3)
    modalities: list[Literal["camera", "acoustic", "lidar", "rf"]]


class ConfigSummaryDTO(_StrictModel):
    name: PresetName
    description: str
    world_size_m: list[float] = Field(min_length=3, max_length=3)
    duration_s: float
    sensor_nodes: list[SensorNodeSummaryDTO]
    default_runs: int


class JobDTO(_StrictModel):
    job_id: str
    status: JobStatus
    preset: PresetName
    seed: int
    ablations: list[AblationName]
    runs_per_set: int
    total_runs: int
    completed_runs: int
    error: ErrorDTO | None
    results_available: bool
    replay_available: bool


class MetricSummaryDTO(_StrictModel):
    sample_count: int
    failure_count: int
    mean: float | None
    std: float | None
    p05: float | None
    p50: float | None
    p95: float | None


class DistributionDTO(_StrictModel):
    bin_edges: list[float] = Field(max_length=31)
    counts: list[int] = Field(max_length=30)
    failure_count: int


class AblationAggregateDTO(_StrictModel):
    detection: MetricSummaryDTO
    detection_distribution: DistributionDTO
    rmse: MetricSummaryDTO
    rmse_distribution: DistributionDTO
    availability: MetricSummaryDTO
    availability_distribution: DistributionDTO
    accepted_false_alarms: MetricSummaryDTO
    accepted_false_alarms_distribution: DistributionDTO
    false_track_probability: float


class PairedDeltaDTO(_StrictModel):
    ablation: AblationName
    detection_time: MetricSummaryDTO
    position_rmse: MetricSummaryDTO
    track_availability: MetricSummaryDTO
    accepted_false_alarms: MetricSummaryDTO
    detection_failure_rate_delta: float
    rmse_failure_rate_delta: float
    false_track_probability_delta: float


class ResultsDTO(_StrictModel):
    job_id: str
    preset: PresetName
    seed: int
    runs_per_set: int
    total_runs: int
    aggregates: dict[AblationName, AblationAggregateDTO]
    paired_deltas: dict[AblationName, PairedDeltaDTO]


class BuildingDTO(_StrictModel):
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height_m: float


class CoverageDTO(_StrictModel):
    modality: Literal["camera", "acoustic", "lidar", "rf"]
    range_m: float
    horizontal_fov_rad: float | None
    vertical_fov_rad: float | None
    camera_boresight_azimuth_rad: float | None


class ReplaySensorNodeDTO(_StrictModel):
    sensor_id: str
    position: list[float] = Field(min_length=3, max_length=3)
    modalities: list[Literal["camera", "acoustic", "lidar", "rf"]]
    coverage: list[CoverageDTO] = Field(max_length=MAX_REPLAY_RECORDS)


class TruthSampleDTO(_StrictModel):
    timestamp: float
    uav_id: str
    state: list[float] = Field(min_length=6, max_length=6)


class ObservationDTO(_StrictModel):
    timestamp: float
    sensor_id: str
    modality: Literal["camera", "acoustic", "lidar", "rf"]
    measurement: list[float]
    covariance: list[list[float]]
    confidence: float
    is_clutter: bool


class EstimateDTO(_StrictModel):
    timestamp: float
    state: list[float] = Field(min_length=6, max_length=6)
    covariance: list[list[float]]
    confirmed: bool
    update_sensor_id: str | None
    innovation_distance: float | None
    association_accepted: bool


class AssociationDTO(_StrictModel):
    input_index: int
    timestamp: float
    sensor_id: str
    modality: Literal["camera", "acoustic", "lidar", "rf"]
    accepted: bool
    innovation_distance: float | None
    reason: str
    is_clutter: bool


class ReplayInitializationDTO(_StrictModel):
    time_s: float
    method: Literal["lidar", "bearings"]
    initial_error_m: float | None


class ReplayEpisodeDTO(_StrictModel):
    start_s: float
    end_s: float
    peak_error_m: float
    coast_fraction: float
    out_of_gate_rejections: int
    accepted_clutter: int
    lidar_occluded_fraction: float | None


class ReplayDiagnosisDTO(_StrictModel):
    initialization: ReplayInitializationDTO | None
    episodes: list[ReplayEpisodeDTO] = Field(max_length=20)


class ReplayRunMetricsDTO(_StrictModel):
    detection_time_s: float | None
    position_rmse_m: float | None
    track_availability: float
    accepted_false_alarms_per_min: float
    false_track: bool


class ReplayDTO(_StrictModel):
    job_id: str
    preset: PresetName
    run_id: int
    ablation: AblationName
    duration_s: float
    world_size_m: list[float] = Field(min_length=3, max_length=3)
    buildings: list[BuildingDTO] = Field(max_length=MAX_REPLAY_RECORDS)
    sensor_nodes: list[ReplaySensorNodeDTO] = Field(max_length=MAX_REPLAY_RECORDS)
    truth: list[TruthSampleDTO] = Field(max_length=MAX_REPLAY_RECORDS)
    observations: list[ObservationDTO] = Field(max_length=MAX_REPLAY_RECORDS)
    estimates: list[EstimateDTO] = Field(max_length=MAX_REPLAY_RECORDS)
    associations: list[AssociationDTO] = Field(max_length=MAX_REPLAY_RECORDS)
    run_metrics: ReplayRunMetricsDTO
    diagnosis: ReplayDiagnosisDTO


__all__ = [
    "ALL_ABLATIONS",
    "AblationAggregateDTO",
    "AblationName",
    "AssociationDTO",
    "BuildingDTO",
    "ConfigSummaryDTO",
    "CoverageDTO",
    "DistributionDTO",
    "ErrorDTO",
    "EstimateDTO",
    "JobDTO",
    "MAX_REPLAY_RECORDS",
    "MetricSummaryDTO",
    "ObservationDTO",
    "PairedDeltaDTO",
    "ReplayDTO",
    "ReplayDiagnosisDTO",
    "ReplayEpisodeDTO",
    "ReplayInitializationDTO",
    "ReplayRunMetricsDTO",
    "ReplaySensorNodeDTO",
    "ResultsDTO",
    "RunRequest",
    "SensorNodeSummaryDTO",
    "TruthSampleDTO",
]
