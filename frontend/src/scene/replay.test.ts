import { describe, expect, it } from 'vitest'
import type { Replay } from '../api'
import { sampleReplay } from './replay'

const replay: Replay = {
  job_id: 'job-42', run_id: 0, ablation: 'full', duration_s: 10, world_size_m: [20, 20, 40], buildings: [], sensor_nodes: [],
  preset: 'prototype', diagnosis: { initialization: { time_s: 0.5, method: 'lidar', initial_error_m: 3.2 }, episodes: [] }, run_metrics: { detection_time_s: 12.7, position_rmse_m: 42.7, track_availability: 0.75, accepted_false_alarms_per_min: 0.2, false_track: false },
  truth: [
    { timestamp: 0, uav_id: 'uav-1', state: [0, 0, 20, 0, 0, 0] },
    { timestamp: 1, uav_id: 'uav-1', state: [10, 0, 20, 0, 0, 0] },
  ],
  observations: [
    { timestamp: 0, sensor_id: 'north', modality: 'camera', measurement: [0, 0], covariance: [[1, 0], [0, 1]], confidence: 0.9, is_clutter: false },
    { timestamp: 1, sensor_id: 'north', modality: 'camera', measurement: [1, 0], covariance: [[1, 0], [0, 1]], confidence: 0.8, is_clutter: false },
  ],
  estimates: [
    { timestamp: 0, state: [0, 0, 20, 0, 0, 0], covariance: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], confirmed: false, update_sensor_id: null, innovation_distance: null, association_accepted: false },
    { timestamp: 1, state: [9, 0, 20, 0, 0, 0], covariance: [[3, 0, 0], [0, 3, 0], [0, 0, 3]], confirmed: true, update_sensor_id: 'north', innovation_distance: 2, association_accepted: true },
  ],
  associations: [
    { input_index: 0, timestamp: 0, sensor_id: 'north', modality: 'camera', accepted: false, innovation_distance: null, reason: 'gate', is_clutter: false },
    { input_index: 1, timestamp: 1, sensor_id: 'north', modality: 'camera', accepted: true, innovation_distance: 2, reason: 'accepted', is_clutter: false },
  ],
}

describe('sampleReplay', () => {
  it('interpolates positions and covariance while preserving the preceding association state', () => {
    const frame = sampleReplay(replay, 0.5)

    expect(frame.truthPosition).toEqual([5, 0, 20])
    expect(frame.estimatePosition).toEqual([4.5, 0, 20])
    expect(frame.estimateCovariance).toEqual([[2, 0, 0], [0, 2, 0], [0, 0, 2]])
    expect(frame.association).toEqual(replay.associations[0])
    expect(frame.observation).toEqual(replay.observations[0])
    expect(frame.confirmed).toBe(false)
  })

  it('clamps outside the replay duration instead of extrapolating', () => {
    expect(sampleReplay(replay, 50).truthPosition).toEqual([10, 0, 20])
    expect(sampleReplay(replay, -2).estimatePosition).toEqual([0, 0, 20])
  })

  it('reports no estimate before the tracker produces its first one', () => {
    const late: Replay = { ...replay, estimates: replay.estimates.map((estimate) => ({ ...estimate, timestamp: estimate.timestamp + 3 })) }
    const frame = sampleReplay(late, 1)

    expect(frame.estimatePosition).toBeNull()
    expect(frame.estimateCovariance).toBeNull()
    expect(frame.confirmed).toBeNull()
    expect(frame.truthPosition).toEqual([10, 0, 20])
  })
})
