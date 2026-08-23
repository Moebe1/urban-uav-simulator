import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import type { Replay } from '../api'
import { OperatorPanel, SceneLegend } from './OperatorPanel'
import { sampleReplay } from './replay'

const replay: Replay = {
  job_id: 'job-42', run_id: 3, ablation: 'full', duration_s: 10, world_size_m: [200, 200, 60],
  buildings: [], sensor_nodes: [],
  truth: [
    { timestamp: 0, uav_id: 'uav-1', state: [0, 0, 20, 0, 0, 0] },
    { timestamp: 1, uav_id: 'uav-1', state: [10, 20, 20, 0, 0, 0] },
  ],
  observations: [
    { timestamp: 1, sensor_id: 'north', modality: 'camera', measurement: [0, 0], covariance: [[1, 0], [0, 1]], confidence: 0.9, is_clutter: false },
  ],
  estimates: [
    { timestamp: 0, state: [0, 0, 20, 0, 0, 0], covariance: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], confirmed: false, update_sensor_id: null, innovation_distance: null, association_accepted: true },
    { timestamp: 1, state: [7, 16, 20, 0, 0, 0], covariance: [[3, 0, 0], [0, 3, 0], [0, 0, 3]], confirmed: true, update_sensor_id: 'north', innovation_distance: 2, association_accepted: true },
  ],
  associations: [
    { input_index: 0, timestamp: 1, sensor_id: 'north', modality: 'camera', accepted: false, innovation_distance: null, reason: 'initialization_failed', is_clutter: false },
  ],
}

describe('OperatorPanel', () => {
  it('shows labelled time, track state, positions, evaluator-only 3D error, and a plain-language event', () => {
    render(<OperatorPanel replay={replay} frame={sampleReplay(replay, 1)} />)

    const panel = screen.getByRole('region', { name: /track status/i })
    expect(within(panel).getByText(/1\.0 s of 10\.0 s/)).toBeVisible()
    expect(within(panel).getByText(/confirmed — updating/i)).toBeVisible()
    expect(within(panel).getByText('E 10.0 · N 20.0 · alt 20.0 m')).toBeVisible()
    expect(within(panel).getByText('E 7.0 · N 16.0 · alt 20.0 m')).toBeVisible()
    expect(within(panel).getByText(/5\.0 m/)).toBeVisible()
    expect(within(panel).getByText(/evaluation only/i)).toBeVisible()
    expect(within(panel).getByText(/bearing.*not initialize/i)).toBeVisible()
    expect(within(panel).getByText(/rejected/i)).toBeVisible()
    expect(within(panel).getByText(/camera/i)).toBeVisible()
  })

  it('keeps raw tracker codes out of primary copy but available as technical detail', () => {
    const { container } = render(<OperatorPanel replay={replay} frame={sampleReplay(replay, 1)} />)

    const details = container.querySelector('details')
    expect(details).not.toBeNull()
    expect(within(details as HTMLElement).getByText(/initialization_failed/)).toBeInTheDocument()
    const primary = container.cloneNode(true) as HTMLElement
    primary.querySelector('details')?.remove()
    expect(primary.textContent).not.toContain('initialization_failed')
    expect(primary.textContent).not.toMatch(/\b\w+_\w+\b/)
  })

  it('reports no track and hides the 3D error before the first estimate', () => {
    const late: Replay = { ...replay, estimates: [], associations: [] }
    render(<OperatorPanel replay={late} frame={sampleReplay(late, 0.5)} />)

    const panel = screen.getByRole('region', { name: /track status/i })
    expect(within(panel).getAllByText(/no track yet/i).length).toBeGreaterThan(0)
    expect(within(panel).queryByText(/3D error/i)).toBeNull()
    expect(within(panel).getByText(/single bearing cannot|no observation yet/i)).toBeVisible()
  })
})

describe('SceneLegend', () => {
  it('lists the truth, estimate, uncertainty, observation, and compass encodings', () => {
    render(<SceneLegend />)

    const legend = screen.getByRole('list', { name: /scene legend/i })
    for (const entry of [/truth/i, /estimate/i, /uncertainty/i, /observation/i, /east/i, /north/i]) {
      expect(within(legend).getAllByText(entry).length).toBeGreaterThan(0)
    }
  })
})
