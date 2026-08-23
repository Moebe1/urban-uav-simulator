import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import type { ConfigSummary, Job, SimulatorApi } from '../../api'
import { MissionOverview } from './MissionOverview'

const prototype: ConfigSummary = {
  name: 'prototype',
  description: 'Inexpensive COTS sensor hypothesis.',
  world_size_m: [200, 200, 120],
  duration_s: 60,
  default_runs: 12,
  sensor_nodes: [
    { sensor_id: 'north-west', position: [10, 10, 8], modalities: ['camera', 'acoustic', 'lidar'] },
    { sensor_id: 'north-east', position: [190, 10, 8], modalities: ['camera', 'acoustic'] },
    { sensor_id: 'south-east', position: [190, 190, 8], modalities: ['camera', 'acoustic'] },
    { sensor_id: 'south-west', position: [10, 190, 8], modalities: ['camera', 'acoustic'] },
  ],
}

const queuedJob: Job = {
  job_id: 'job-42', status: 'queued', preset: 'prototype', seed: 42,
  ablations: ['full', 'no_camera', 'no_acoustic', 'no_lidar'], runs_per_set: 12,
  total_runs: 48, completed_runs: 0, error: null, results_available: false, replay_available: false,
}

function apiStub(overrides: Partial<SimulatorApi> = {}): SimulatorApi {
  return {
    configs: vi.fn().mockResolvedValue([prototype]),
    startRun: vi.fn().mockResolvedValue(queuedJob),
    getRun: vi.fn().mockResolvedValue(queuedJob),
    cancelRun: vi.fn().mockResolvedValue({ ...queuedJob, status: 'cancelled' }),
    results: vi.fn(),
    replay: vi.fn(),
    ...overrides,
  }
}

describe('MissionOverview', () => {
  it('explains the simulator and the investment question in plain language', async () => {
    render(<MissionOverview api={apiStub()} pollIntervalMs={60_000} />)

    const explainer = await screen.findByRole('region', { name: /what is this/i })
    expect(within(explainer).getByText(/synthetic/i)).toBeVisible()
    expect(within(explainer).getByText(/which sensors/i)).toBeVisible()
    expect(within(explainer).getByText(/not .*real-world/i)).toBeVisible()
  })

  it('starts a reproducible run with visible scope', async () => {
    const api = apiStub()
    const onJobSelected = vi.fn()
    const user = userEvent.setup()
    render(<MissionOverview api={api} pollIntervalMs={60_000} onJobSelected={onJobSelected} />)

    await user.selectOptions(await screen.findByLabelText(/sensor tier/i), 'prototype')
    expect(screen.getByRole('option', { name: /prototype — low-cost sensors/i })).toBeInTheDocument()
    await user.clear(screen.getByLabelText(/root seed/i))
    await user.type(screen.getByLabelText(/root seed/i), '42')
    await user.click(screen.getByRole('button', { name: /launch simulation/i }))

    expect(api.startRun).toHaveBeenCalledWith(expect.objectContaining({ preset: 'prototype', seed: 42 }))
    expect(onJobSelected).toHaveBeenCalledWith('job-42')
    expect(screen.getByLabelText(/campaign scope/i)).toHaveTextContent('Runs per sensor set: 12')
  })

  it.each(['failed', 'cancelled'] as const)('stops polling when a job is %s', async (status) => {
    const terminal = { ...queuedJob, status, error: status === 'failed' ? { code: 'job_failed', message: 'sensor input was rejected' } : null } as Job
    const api = apiStub({ getRun: vi.fn().mockResolvedValue(terminal) })
    const user = userEvent.setup()
    render(<MissionOverview api={api} pollIntervalMs={1} />)

    await user.click(await screen.findByRole('button', { name: /launch simulation/i }))
    await waitFor(() => expect(screen.getByText(new RegExp(`^Campaign ${status}$`, 'i'))).toBeVisible())
    const callsAtTerminal = vi.mocked(api.getRun).mock.calls.length
    await new Promise((resolve) => setTimeout(resolve, 15))

    expect(api.getRun).toHaveBeenCalledTimes(callsAtTerminal)
  })

  it('links a completed campaign to replay, analytics, and ablations', async () => {
    const completed = { ...queuedJob, status: 'completed', completed_runs: 48, results_available: true, replay_available: true } as Job
    const api = apiStub({ getRun: vi.fn().mockResolvedValue(completed) })
    const user = userEvent.setup()
    render(<MemoryRouter><MissionOverview api={api} pollIntervalMs={1} /></MemoryRouter>)

    await user.click(await screen.findByRole('button', { name: /launch simulation/i }))

    expect(await screen.findByRole('link', { name: /3d replay/i })).toHaveAttribute('href', '/replay?job=job-42')
    expect(screen.getByRole('link', { name: /analytics/i })).toHaveAttribute('href', '/analytics?job=job-42')
    expect(screen.getByRole('link', { name: /sensor impact/i })).toHaveAttribute('href', '/ablations?job=job-42')
  })

  it('cancels an active campaign', async () => {
    const api = apiStub()
    const user = userEvent.setup()
    render(<MissionOverview api={api} pollIntervalMs={60_000} />)

    await user.click(await screen.findByRole('button', { name: /launch simulation/i }))
    await user.click(screen.getByRole('button', { name: /cancel campaign/i }))

    expect(api.cancelRun).toHaveBeenCalledWith('job-42')
    expect(await screen.findByText(/^Campaign cancelled$/i)).toBeVisible()
  })

  it('explains when an active campaign cannot be cancelled', async () => {
    const api = apiStub({ cancelRun: vi.fn().mockRejectedValue({ status: 409, message: 'job-42 is already terminal' }) })
    const user = userEvent.setup()
    render(<MissionOverview api={api} pollIntervalMs={60_000} />)

    await user.click(await screen.findByRole('button', { name: /launch simulation/i }))
    await user.click(screen.getByRole('button', { name: /cancel campaign/i }))

    expect(await screen.findByRole('alert')).toHaveTextContent('The campaign cannot be changed in its current state: job-42 is already terminal')
  })

  it('gives clear API error guidance', async () => {
    const api = apiStub({
      startRun: vi.fn().mockRejectedValue({ status: 422, message: 'runs must be less than or equal to 10000' }),
    })
    const user = userEvent.setup()
    render(<MissionOverview api={api} />)

    await user.click(await screen.findByRole('button', { name: /launch simulation/i }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Check the campaign inputs: runs must be less than or equal to 10000')
  })

  it.each(['', '   '])('rejects a blank root seed', async (seed) => {
    const api = apiStub()
    const user = userEvent.setup()
    render(<MissionOverview api={api} />)

    await user.clear(await screen.findByLabelText(/root seed/i))
    if (seed) await user.type(screen.getByLabelText(/root seed/i), seed)
    await user.click(screen.getByRole('button', { name: /launch simulation/i }))

    expect(api.startRun).not.toHaveBeenCalled()
    expect(await screen.findByRole('alert')).toHaveTextContent('Enter a whole root seed')
  })
})
