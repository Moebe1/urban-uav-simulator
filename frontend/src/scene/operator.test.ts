import { describe, expect, it } from 'vitest'
import type { Replay } from '../api'
import { describeReason, formatEnu, positionErrorM, trackStateAt, trackStateLabel } from './operator'

const baseReplay: Replay = {
  job_id: 'job-42', run_id: 0, ablation: 'full', duration_s: 10, world_size_m: [200, 200, 60], buildings: [], sensor_nodes: [],
  preset: 'prototype', diagnosis: { initialization: { time_s: 0.5, method: 'lidar', initial_error_m: 3.2 }, episodes: [] }, run_metrics: { detection_time_s: 12.7, position_rmse_m: 42.7, track_availability: 0.75, accepted_false_alarms_per_min: 0.2, false_track: false },
  truth: [
    { timestamp: 0, uav_id: 'uav-1', state: [0, 0, 20, 0, 0, 0] },
    { timestamp: 10, uav_id: 'uav-1', state: [10, 20, 20, 0, 0, 0] },
  ],
  observations: [],
  estimates: [],
  associations: [],
}

const estimate = (timestamp: number, confirmed: boolean, accepted: boolean): Replay['estimates'][number] => ({
  timestamp,
  state: [1, 2, 3, 0, 0, 0],
  covariance: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  confirmed,
  update_sensor_id: accepted ? 'north' : null,
  innovation_distance: accepted ? 1 : null,
  association_accepted: accepted,
})

describe('describeReason', () => {
  it('translates initialization_failed into accurate bearing language', () => {
    const text = describeReason('initialization_failed', 'camera')
    expect(text.toLowerCase()).toContain('bearing')
    expect(text.toLowerCase()).toContain('not initialize')
    expect(text).not.toContain('_')
  })

  it('never leaks raw underscore codes for any tracker reason', () => {
    const reasons = ['accepted', 'initialized', 'initialization_failed', 'not_selected', 'out_of_gate', 'stale', 'unknown_sensor', 'track_expired', 'cue_only']
    for (const reason of reasons) {
      const text = describeReason(reason, 'acoustic')
      expect(text.length).toBeGreaterThan(10)
      expect(text).not.toContain('_')
    }
  })
})

describe('trackStateAt', () => {
  it('reports no track before the first estimate', () => {
    expect(trackStateAt(baseReplay, 1)).toBe('none')
  })

  it('reports initializing for an unconfirmed estimate', () => {
    const replay = { ...baseReplay, estimates: [estimate(1, false, true)] }
    expect(trackStateAt(replay, 1)).toBe('initializing')
  })

  it('reports tracking for a confirmed estimate with an accepted update', () => {
    const replay = { ...baseReplay, estimates: [estimate(1, true, true)] }
    expect(trackStateAt(replay, 1)).toBe('tracking')
  })

  it('reports coasting for a confirmed estimate without an accepted update', () => {
    const replay = { ...baseReplay, estimates: [estimate(1, true, true), estimate(1.1, true, false)] }
    expect(trackStateAt(replay, 1.1)).toBe('coasting')
  })

  it('reports ended after the tracker stops emitting and records track_expired', () => {
    const replay: Replay = {
      ...baseReplay,
      estimates: [estimate(1, true, true), estimate(1.1, true, false)],
      associations: [{ input_index: 0, timestamp: 5, sensor_id: 'north', modality: 'camera', accepted: false, innovation_distance: null, reason: 'track_expired', is_clutter: false }],
    }
    expect(trackStateAt(replay, 6)).toBe('ended')
  })

  it('labels every state in plain language without underscores', () => {
    for (const state of ['none', 'initializing', 'tracking', 'coasting', 'ended'] as const) {
      expect(trackStateLabel(state)).not.toContain('_')
      expect(trackStateLabel(state).length).toBeGreaterThan(3)
    }
  })
})

describe('positionErrorM', () => {
  it('returns the 3D distance when both positions exist', () => {
    expect(positionErrorM([0, 0, 0], [3, 4, 0])).toBe(5)
  })

  it('returns null when either position is missing', () => {
    expect(positionErrorM(null, [3, 4, 0])).toBeNull()
    expect(positionErrorM([0, 0, 0], null)).toBeNull()
  })
})

describe('formatEnu', () => {
  it('labels east, north, and altitude explicitly', () => {
    expect(formatEnu([101.04, 112.81, 55.56])).toBe('E 101.0 · N 112.8 · alt 55.6 m')
  })
})

describe('trailPositions', () => {
  it('includes only samples at or before the requested time plus the interpolated tip', async () => {
    const { trailPositions } = await import('./operator')
    const samples = [
      { timestamp: 0, state: [0, 0, 20, 0, 0, 0] as const },
      { timestamp: 1, state: [10, 0, 20, 0, 0, 0] as const },
      { timestamp: 2, state: [20, 0, 20, 0, 0, 0] as const },
    ]
    const positions = trailPositions(samples as never, 1.5)
    expect(positions).toEqual([[0, 0, 20], [10, 0, 20], [15, 0, 20]])
  })

  it('returns an empty trail before the first sample', async () => {
    const { trailPositions } = await import('./operator')
    expect(trailPositions([{ timestamp: 3, state: [1, 2, 3, 0, 0, 0] }] as never, 1)).toEqual([])
  })
})
