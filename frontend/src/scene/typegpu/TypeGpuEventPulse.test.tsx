import { render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { Replay } from '../../api'
import { sampleReplay } from '../replay'
import { TypeGpuEventPulse } from './TypeGpuEventPulse'

const replay: Replay = {
  job_id: 'job-42', run_id: 0, ablation: 'full', duration_s: 10, world_size_m: [200, 200, 60], buildings: [], sensor_nodes: [],
  preset: 'prototype', diagnosis: { initialization: { time_s: 0.5, method: 'lidar', initial_error_m: 3.2 }, episodes: [] }, run_metrics: { detection_time_s: 12.7, position_rmse_m: 42.7, track_availability: 0.75, accepted_false_alarms_per_min: 0.2, false_track: false },
  truth: [{ timestamp: 0, uav_id: 'uav-1', state: [0, 0, 20, 0, 0, 0] }],
  observations: [{ timestamp: 1, sensor_id: 'north', modality: 'camera', measurement: [0, 0], covariance: [[1, 0], [0, 1]], confidence: 0.9, is_clutter: false }],
  estimates: [],
  associations: [{ input_index: 0, timestamp: 1, sensor_id: 'north', modality: 'camera', accepted: true, innovation_distance: 1, reason: 'accepted', is_clutter: false }],
}

describe('TypeGpuEventPulse', () => {
  it('renders the active diagnostic and drives the overlay from the current event', async () => {
    const overlay = { render: vi.fn(), destroy: vi.fn() }
    const load = vi.fn().mockResolvedValue({ status: 'active', overlay })
    const { unmount } = render(<TypeGpuEventPulse frame={sampleReplay(replay, 1.2)} load={load} />)

    await waitFor(() => expect(screen.getByText(/event pulse: active/i)).toBeInTheDocument())
    await waitFor(() => expect(overlay.render).toHaveBeenCalled())
    const state = overlay.render.mock.calls.at(-1)?.[0]
    expect(state.accepted).toBe(true)
    expect(state.active).toBe(true)

    unmount()
    expect(overlay.destroy).toHaveBeenCalled()
  })

  it('shows a calm unavailable diagnostic without an overlay', async () => {
    const load = vi.fn().mockResolvedValue({ status: 'unavailable', overlay: null })
    render(<TypeGpuEventPulse frame={sampleReplay(replay, 1.2)} load={load} />)

    await waitFor(() => expect(screen.getByText(/event pulse: unavailable/i)).toBeInTheDocument())
    expect(screen.getByText(/event pulse: unavailable/i).textContent).not.toMatch(/error|fail/i)
  })

  it('shows a non-alarming failed diagnostic when setup breaks', async () => {
    const load = vi.fn().mockResolvedValue({ status: 'failed', overlay: null })
    render(<TypeGpuEventPulse frame={sampleReplay(replay, 1.2)} load={load} />)

    await waitFor(() => expect(screen.getByText(/event pulse: off \(setup failed\)/i)).toBeInTheDocument())
  })
})
