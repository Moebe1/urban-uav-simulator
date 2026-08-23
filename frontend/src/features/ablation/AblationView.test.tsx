import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import type { MetricSummary, PairedDelta, Results, SimulatorApi } from '../../api'
import { AblationView } from './AblationView'

function summary(p50: number): MetricSummary {
  return { sample_count: 10, failure_count: 0, mean: p50, std: 0.5, p05: p50 - 1, p50, p95: p50 + 1 }
}

function delta(overrides: Partial<PairedDelta> & { ablation: PairedDelta['ablation'] }): PairedDelta {
  return {
    detection_time: summary(1.5),
    position_rmse: summary(2.4),
    track_availability: summary(-0.12),
    accepted_false_alarms: summary(0.3),
    detection_failure_rate_delta: 0.1,
    rmse_failure_rate_delta: 0.05,
    false_track_probability_delta: 0.075,
    ...overrides,
  }
}

const results: Results = {
  job_id: 'job-42',
  preset: 'prototype',
  seed: 42,
  runs_per_set: 10,
  total_runs: 30,
  aggregates: {},
  paired_deltas: {
    no_camera: delta({ ablation: 'no_camera' }),
    no_lidar: delta({ ablation: 'no_lidar', position_rmse: summary(3.75) }),
  },
}

function apiStub(overrides: Partial<SimulatorApi> = {}): SimulatorApi {
  return {
    configs: vi.fn(), startRun: vi.fn(), getRun: vi.fn(), cancelRun: vi.fn(), replay: vi.fn(),
    results: vi.fn().mockResolvedValue(results),
    ...overrides,
  }
}

function renderAt(path: string, api: SimulatorApi) {
  return render(<MemoryRouter initialEntries={[path]}><AblationView api={api} /></MemoryRouter>)
}

describe('AblationView', () => {
  it('describes ablation deltas against the paired full-system baseline', async () => {
    const withCensoredPair = {
      ...results,
      paired_deltas: {
        ...results.paired_deltas,
        no_lidar: delta({
          ablation: 'no_lidar',
          position_rmse: summary(3.75),
          detection_time: { ...summary(1.5), sample_count: 8, failure_count: 2 },
        }),
      },
    }
    renderAt('/ablations?job=job-42', apiStub({ results: vi.fn().mockResolvedValue(withCensoredPair) }))

    const card = await screen.findByRole('region', { name: /without lidar/i })
    expect(within(card).getByText(/median rmse change/i)).toBeVisible()
    expect(within(card).getByText('+3.75')).toBeVisible()
    expect(within(card).getByText(/10 paired seeds/i)).toBeVisible()
    expect(screen.getByText(/positive means the ablated system is higher than full/i)).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: /without acoustic/i })).toBeNull()
  })

  it('shows failure-rate and false-track changes in percentage points', async () => {
    renderAt('/ablations?job=job-42', apiStub())

    const card = await screen.findByRole('region', { name: /without lidar/i })
    expect(within(card).getByText(/detection failure rate change \(pp\)/i)).toBeVisible()
    expect(within(card).getByText('+10.0')).toBeVisible()
    expect(within(card).getByText(/false-track probability change \(pp\)/i)).toBeVisible()
    expect(within(card).getByText('+7.5')).toBeVisible()
  })

  it('explains sensor impact in plain language with per-metric verdicts', async () => {
    const mixed = {
      ...results,
      paired_deltas: {
        ...results.paired_deltas,
        no_camera: delta({ ablation: 'no_camera', track_availability: summary(0.12) }),
      },
    }
    renderAt('/ablations?job=job-42', apiStub({ results: vi.fn().mockResolvedValue(mixed) }))

    expect(await screen.findByRole('heading', { name: /sensor impact/i })).toBeVisible()
    expect(screen.getByText(/switched off/i)).toBeVisible()
    expect(screen.getByText(/same 10 test flights/i)).toBeVisible()

    const card = await screen.findByRole('region', { name: /without camera/i })
    expect(within(card).getByText(/worse on \d of 7 measures/i)).toBeVisible()
    expect(within(card).getAllByText(/^worse$/i).length).toBeGreaterThan(0)
    expect(within(card).getAllByText(/^better$/i).length).toBeGreaterThan(0)
  })

  it('requires a completed campaign when no job is selected', () => {
    const api = apiStub()
    renderAt('/ablations', api)

    expect(screen.getByText(/completed campaign required/i)).toBeVisible()
    expect(api.results).not.toHaveBeenCalled()
  })
})
