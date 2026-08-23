import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import type { AblationAggregate, Distribution, MetricSummary, Results, SimulatorApi } from '../../api'
import { AnalyticsView } from './AnalyticsView'

function summary(overrides: Partial<MetricSummary> = {}): MetricSummary {
  return { sample_count: 10, failure_count: 2, mean: 4.2, std: 1.1, p05: 2.5, p50: 4, p95: 6.5, ...overrides }
}

function distribution(overrides: Partial<Distribution> = {}): Distribution {
  return { bin_edges: [0, 1, 2, 3], counts: [2, 5, 3], failure_count: 2, ...overrides }
}

function aggregate(overrides: Partial<AblationAggregate> = {}): AblationAggregate {
  return {
    detection: summary(),
    detection_distribution: distribution(),
    rmse: summary({ p50: 3.25, failure_count: 1 }),
    rmse_distribution: distribution({ failure_count: 1 }),
    availability: summary({ p50: 0.82, failure_count: 0 }),
    availability_distribution: distribution({ failure_count: 0 }),
    accepted_false_alarms: summary({ p50: 1.5, failure_count: 0 }),
    accepted_false_alarms_distribution: distribution({ failure_count: 0 }),
    false_track_probability: 0.125,
    ...overrides,
  }
}

const results: Results = {
  job_id: 'job-42',
  preset: 'prototype',
  seed: 42,
  runs_per_set: 10,
  total_runs: 30,
  aggregates: {
    full: aggregate(),
    no_camera: aggregate({ detection: summary({ p50: 6.5 }), availability: summary({ p50: 0.7 }), false_track_probability: 0.2 }),
    no_lidar: aggregate({ detection: summary({ p50: 5 }), availability: summary({ p50: 0.6 }), false_track_probability: 0.05 }),
  },
  paired_deltas: {},
}

function apiStub(overrides: Partial<SimulatorApi> = {}): SimulatorApi {
  return {
    configs: vi.fn(), startRun: vi.fn(), getRun: vi.fn(), cancelRun: vi.fn(), replay: vi.fn(),
    results: vi.fn().mockResolvedValue(results),
    ...overrides,
  }
}

function renderAt(path: string, api: SimulatorApi) {
  return render(<MemoryRouter initialEntries={[path]}><AnalyticsView api={api} /></MemoryRouter>)
}

describe('AnalyticsView', () => {
  it('shows censored detection failures separately from the distribution', async () => {
    renderAt('/analytics?job=job-42', apiStub())

    const card = await screen.findByRole('region', { name: /full sensor set/i })
    expect(within(card).getByLabelText(/detection time distribution/i)).toBeVisible()
    expect(within(card).getByText('2 detection failures')).toBeVisible()
    expect(within(card).getByText('1 RMSE failure')).toBeVisible()
  })

  it('labels aggregates with units, direction, and sample counts', async () => {
    renderAt('/analytics?job=job-42', apiStub())

    const table = await screen.findByRole('table', { name: /sensor set comparison/i })
    expect(within(table).getByRole('rowheader', { name: /median detection time \(s\).*lower is better/i })).toBeVisible()
    expect(within(table).getByRole('rowheader', { name: /median track availability \(%\).*higher is better/i })).toBeVisible()
    expect(within(table).getByRole('columnheader', { name: /without lidar/i })).toBeVisible()
    expect(within(table).queryByRole('columnheader', { name: /without acoustic/i })).toBeNull()
    expect(within(table).getByText('82.0')).toBeVisible()
    expect(within(table).getByText('12.5')).toBeVisible()

    const card = screen.getByRole('region', { name: /full sensor set/i })
    expect(within(card).getAllByText('10').length).toBeGreaterThan(0)
  })

  it('offers a plain-language reading guide', async () => {
    renderAt('/analytics?job=job-42', apiStub())

    const guide = await screen.findByText(/how to read this/i)
    expect(guide).toBeVisible()
    expect(screen.getByText(/median/i, { selector: '.reading-guide *' })).toBeInTheDocument()
  })

  it('reports a loading state while results are pending', () => {
    renderAt('/analytics?job=job-42', apiStub({ results: vi.fn().mockReturnValue(new Promise(() => {})) }))

    expect(screen.getByText(/loading campaign results/i)).toBeVisible()
  })

  it('reports an API error', async () => {
    renderAt('/analytics?job=job-42', apiStub({ results: vi.fn().mockRejectedValue(new Error('results are not available yet')) }))

    expect(await screen.findByRole('alert')).toHaveTextContent('results are not available yet')
  })
})
