import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, RunRequest, SimulatorApi } from '../api'
import { useCampaign } from './store'

const request: RunRequest = {
  preset: 'prototype', runs: 12, seed: 42, ablations: ['all'], workers: 1, replay_run_id: 0, replay_ablation: 'full',
}

function job(jobId: string, status: Job['status'] = 'queued'): Job {
  return {
    job_id: jobId, status, preset: 'prototype', seed: 42,
    ablations: ['full', 'no_camera', 'no_acoustic', 'no_lidar'], runs_per_set: 12,
    total_runs: 48, completed_runs: 0, error: null, results_available: false, replay_available: false,
  }
}

function apiStub(overrides: Partial<SimulatorApi>): SimulatorApi {
  return {
    configs: vi.fn(), startRun: vi.fn(), getRun: vi.fn(), cancelRun: vi.fn(), results: vi.fn(), replay: vi.fn(), ...overrides,
  }
}

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((nextResolve) => { resolve = nextResolve })
  return { promise, resolve }
}

afterEach(() => vi.useRealTimers())

describe('useCampaign', () => {
  it('restores a selected campaign from the server after a view change or refresh', async () => {
    const restored = job('restored', 'completed')
    const api = apiStub({ getRun: vi.fn().mockResolvedValue(restored) })

    const { result } = renderHook(() => useCampaign(api, 100, 'restored'))

    await waitFor(() => expect(result.current.job).toEqual(restored))
    expect(api.getRun).toHaveBeenCalledWith('restored', expect.any(AbortSignal))
  })

  it('ignores a stale poll response after a new campaign starts', async () => {
    vi.useFakeTimers()
    const stalePoll = deferred<Job>()
    const api = apiStub({
      startRun: vi.fn().mockResolvedValueOnce(job('old')).mockResolvedValueOnce(job('new')),
      getRun: vi.fn().mockReturnValue(stalePoll.promise),
    })
    const { result } = renderHook(() => useCampaign(api, 100))

    await act(async () => { await result.current.start(request) })
    await act(async () => { await vi.advanceTimersByTimeAsync(100) })
    await act(async () => { await result.current.start({ ...request, seed: 43 }) })
    await act(async () => { stalePoll.resolve(job('old', 'completed')); await Promise.resolve() })

    expect(result.current.job?.job_id).toBe('new')
  })

  it('ignores a stale poll response after cancellation', async () => {
    vi.useFakeTimers()
    const stalePoll = deferred<Job>()
    const api = apiStub({
      startRun: vi.fn().mockResolvedValue(job('active')),
      getRun: vi.fn().mockReturnValue(stalePoll.promise),
      cancelRun: vi.fn().mockResolvedValue(job('active', 'cancelled')),
    })
    const { result } = renderHook(() => useCampaign(api, 100))

    await act(async () => { await result.current.start(request) })
    await act(async () => { await vi.advanceTimersByTimeAsync(100) })
    await act(async () => { await result.current.cancel() })
    await act(async () => { stalePoll.resolve(job('active', 'running')); await Promise.resolve() })

    expect(result.current.job?.status).toBe('cancelled')
  })

  it('retries a transient polling failure at the configured cadence', async () => {
    vi.useFakeTimers()
    const api = apiStub({
      startRun: vi.fn().mockResolvedValue(job('retry')),
      getRun: vi.fn().mockRejectedValueOnce(new Error('temporary network interruption')).mockResolvedValueOnce(job('retry', 'completed')),
    })
    const { result } = renderHook(() => useCampaign(api, 100))

    await act(async () => { await result.current.start(request) })
    await act(async () => { await vi.advanceTimersByTimeAsync(100) })
    expect(result.current.error).toBeInstanceOf(Error)
    await act(async () => { await vi.advanceTimersByTimeAsync(100) })

    expect(api.getRun).toHaveBeenCalledTimes(2)
    expect(result.current.job?.status).toBe('completed')
    expect(result.current.error).toBeNull()
  })

  it('resumes the active campaign poll when a replacement start fails', async () => {
    vi.useFakeTimers()
    const replacementError = new Error('replacement unavailable')
    const api = apiStub({
      startRun: vi.fn().mockResolvedValueOnce(job('active')).mockRejectedValueOnce(replacementError),
      getRun: vi.fn().mockResolvedValue(job('active', 'completed')),
    })
    const { result } = renderHook(() => useCampaign(api, 100))

    await act(async () => { await result.current.start(request) })
    await act(async () => { await result.current.start({ ...request, seed: 43 }) })
    await act(async () => { await vi.advanceTimersByTimeAsync(100) })

    expect(result.current.job?.status).toBe('completed')
    expect(result.current.error).toBe(replacementError)
    expect(api.getRun).toHaveBeenCalledTimes(1)
  })

  it('resumes the active campaign poll when cancellation fails', async () => {
    vi.useFakeTimers()
    const cancellationError = new Error('cancellation unavailable')
    const api = apiStub({
      startRun: vi.fn().mockResolvedValue(job('active')),
      cancelRun: vi.fn().mockRejectedValue(cancellationError),
      getRun: vi.fn().mockResolvedValue(job('active', 'completed')),
    })
    const { result } = renderHook(() => useCampaign(api, 100))

    await act(async () => { await result.current.start(request) })
    await act(async () => { await result.current.cancel() })
    await act(async () => { await vi.advanceTimersByTimeAsync(100) })

    expect(result.current.job?.status).toBe('completed')
    expect(result.current.error).toBe(cancellationError)
    expect(api.getRun).toHaveBeenCalledTimes(1)
  })
})
