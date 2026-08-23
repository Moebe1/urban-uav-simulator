import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import type { Replay } from '../api'
import { ReplaySummary } from './ReplaySummary'
import { sampleReplay } from './replay'

const replay: Replay = {
  job_id: 'job-42', run_id: 3, ablation: 'no_camera', duration_s: 10, world_size_m: [200, 200, 60],
  buildings: [{ x_min: 40, x_max: 60, y_min: 40, y_max: 70, height_m: 30 }],
  sensor_nodes: [],
  preset: 'prototype', diagnosis: { initialization: { time_s: 0.5, method: 'lidar', initial_error_m: 3.2 }, episodes: [] }, run_metrics: { detection_time_s: 12.7, position_rmse_m: 42.7, track_availability: 0.75, accepted_false_alarms_per_min: 0.2, false_track: false },
  truth: [
    { timestamp: 0, uav_id: 'uav-1', state: [0, 0, 20, 0, 0, 0] },
    { timestamp: 1, uav_id: 'uav-1', state: [10, 20, 20, 0, 0, 0] },
  ],
  observations: [
    { timestamp: 0, sensor_id: 'north', modality: 'acoustic', measurement: [0, 0], covariance: [[1, 0], [0, 1]], confidence: 0.9, is_clutter: false },
  ],
  estimates: [
    { timestamp: 0, state: [0, 0, 20, 0, 0, 0], covariance: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], confirmed: false, update_sensor_id: null, innovation_distance: null, association_accepted: false },
    { timestamp: 1, state: [9, 18, 20, 0, 0, 0], covariance: [[3, 0, 0], [0, 3, 0], [0, 0, 3]], confirmed: true, update_sensor_id: 'north', innovation_distance: 2, association_accepted: true },
  ],
  associations: [
    { input_index: 0, timestamp: 0, sensor_id: 'north', modality: 'acoustic', accepted: true, innovation_distance: 1.2, reason: 'accepted', is_clutter: false },
  ],
}

describe('ReplaySummary', () => {
  it('describes the world, sample counts, current state, and a bounded top-down plan', () => {
    render(<ReplaySummary replay={replay} frame={sampleReplay(replay, 1)} />)

    const summary = screen.getByRole('region', { name: /two-dimensional replay summary/i })
    expect(within(summary).getByText(/200 × 200 × 60 m/)).toBeVisible()
    expect(within(summary).getByText(/1\.0 s of 10\.0 s/)).toBeVisible()
    expect(within(summary).getByText(/2 truth · 2 estimates · 1 observations/)).toBeVisible()
    expect(within(summary).getByText('E 10.0 · N 20.0 · alt 20.0 m')).toBeVisible()
    expect(within(summary).getByText('E 9.0 · N 18.0 · alt 20.0 m')).toBeVisible()
    expect(within(summary).getByText(/confirmed — updating/i)).toBeVisible()
    expect(within(summary).getByText(/accepted and used to update/i)).toBeVisible()
    expect(within(summary).getByRole('img', { name: /top-down replay plan/i })).toBeVisible()
  })
})
