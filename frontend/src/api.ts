export type PresetName = 'prototype' | 'mid_tier' | 'deployment'
export type AblationName = 'full' | 'no_camera' | 'no_acoustic' | 'no_lidar' | 'no_rf'
export type JobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
export type Modality = 'camera' | 'acoustic' | 'lidar' | 'rf'

export interface ErrorDto {
  code: string
  message: string
}

export interface SensorNodeSummary {
  sensor_id: string
  position: [number, number, number]
  modalities: Modality[]
}

export interface ConfigSummary {
  name: PresetName
  description: string
  world_size_m: [number, number, number]
  duration_s: number
  sensor_nodes: SensorNodeSummary[]
  default_runs: number
}

export interface RunRequest {
  preset: PresetName
  runs: number
  seed: number
  ablations: ['all'] | AblationName[]
  workers: number
  replay_run_id: number
  replay_ablation: AblationName
}

export interface Job {
  job_id: string
  status: JobStatus
  preset: PresetName
  seed: number
  ablations: AblationName[]
  runs_per_set: number
  total_runs: number
  completed_runs: number
  error: ErrorDto | null
  results_available: boolean
  replay_available: boolean
}

export interface MetricSummary {
  sample_count: number
  failure_count: number
  mean: number | null
  std: number | null
  p05: number | null
  p50: number | null
  p95: number | null
}

export interface Distribution {
  bin_edges: number[]
  counts: number[]
  failure_count: number
}

export interface AblationAggregate {
  detection: MetricSummary
  detection_distribution: Distribution
  rmse: MetricSummary
  rmse_distribution: Distribution
  availability: MetricSummary
  availability_distribution: Distribution
  accepted_false_alarms: MetricSummary
  accepted_false_alarms_distribution: Distribution
  false_track_probability: number
}

export interface PairedDelta {
  ablation: AblationName
  detection_time: MetricSummary
  position_rmse: MetricSummary
  track_availability: MetricSummary
  accepted_false_alarms: MetricSummary
  detection_failure_rate_delta: number
  rmse_failure_rate_delta: number
  false_track_probability_delta: number
}

export interface Results {
  job_id: string
  preset: PresetName
  seed: number
  runs_per_set: number
  total_runs: number
  aggregates: Partial<Record<AblationName, AblationAggregate>>
  paired_deltas: Partial<Record<AblationName, PairedDelta>>
}

export interface Coverage {
  modality: Modality
  range_m: number
  horizontal_fov_rad: number | null
  vertical_fov_rad: number | null
  camera_boresight_azimuth_rad: number | null
}

export const PRESET_LABELS: Record<PresetName, string> = {
  prototype: 'Prototype — low-cost sensors',
  mid_tier: 'Mid-tier — better optics and arrays',
  deployment: 'High-end — ambitious hardware',
}

export interface Replay {
  job_id: string
  preset: PresetName
  run_id: number
  ablation: AblationName
  duration_s: number
  world_size_m: [number, number, number]
  buildings: Array<{ x_min: number; x_max: number; y_min: number; y_max: number; height_m: number }>
  sensor_nodes: Array<SensorNodeSummary & { coverage: Coverage[] }>
  truth: Array<{ timestamp: number; uav_id: string; state: [number, number, number, number, number, number] }>
  observations: Array<{ timestamp: number; sensor_id: string; modality: Modality; measurement: number[]; covariance: number[][]; confidence: number; is_clutter: boolean }>
  estimates: Array<{ timestamp: number; state: [number, number, number, number, number, number]; covariance: number[][]; confirmed: boolean; update_sensor_id: string | null; innovation_distance: number | null; association_accepted: boolean }>
  associations: Array<{ input_index: number; timestamp: number; sensor_id: string; modality: Modality; accepted: boolean; innovation_distance: number | null; reason: string; is_clutter: boolean }>
  run_metrics: {
    detection_time_s: number | null
    position_rmse_m: number | null
    track_availability: number
    accepted_false_alarms_per_min: number
    false_track: boolean
  }
  diagnosis: {
    initialization: { time_s: number; method: 'lidar' | 'bearings'; initial_error_m: number | null } | null
    episodes: Array<{
      start_s: number
      end_s: number
      peak_error_m: number
      coast_fraction: number
      out_of_gate_rejections: number
      accepted_clutter: number
      lidar_occluded_fraction: number | null
    }>
  }
}

export class ApiError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

export interface SimulatorApi {
  configs(signal?: AbortSignal): Promise<ConfigSummary[]>
  startRun(request: RunRequest, signal?: AbortSignal): Promise<Job>
  getRun(jobId: string, signal?: AbortSignal): Promise<Job>
  cancelRun(jobId: string, signal?: AbortSignal): Promise<Job>
  results(jobId: string, signal?: AbortSignal): Promise<Results>
  replay(jobId: string, signal?: AbortSignal): Promise<Replay>
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init)
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    throw new ApiError(response.status, errorMessage(body, response.statusText))
  }
  return body as T
}

function errorMessage(body: unknown, fallback: string): string {
  if (isRecord(body) && typeof body.message === 'string') return body.message
  if (isRecord(body) && Array.isArray(body.detail)) {
    return body.detail.map((detail) => isRecord(detail) && typeof detail.msg === 'string' ? detail.msg : 'invalid request').join('; ')
  }
  if (isRecord(body) && typeof body.detail === 'string') return body.detail
  return fallback || 'The simulator did not return an error message.'
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

export const api: SimulatorApi = {
  configs: (signal) => request<ConfigSummary[]>('/configs', { signal }),
  startRun: (payload, signal) => request<Job>('/runs', { signal, method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }),
  getRun: (jobId, signal) => request<Job>(`/runs/${jobId}`, { signal }),
  cancelRun: (jobId, signal) => request<Job>(`/runs/${jobId}`, { signal, method: 'DELETE' }),
  results: (jobId, signal) => request<Results>(`/runs/${jobId}/results`, { signal }),
  replay: (jobId, signal) => request<Replay>(`/runs/${jobId}/replay`, { signal }),
}
