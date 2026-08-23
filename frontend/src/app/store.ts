import { useEffect, useState } from 'react'
import type { Job, RunRequest, SimulatorApi } from '../api'

const terminalStatuses = new Set<Job['status']>(['completed', 'failed', 'cancelled'])

export function useCampaign(api: SimulatorApi, pollIntervalMs: number) {
  const [job, setJob] = useState<Job | null>(null)
  const [error, setError] = useState<unknown>(null)

  useEffect(() => {
    if (!job || terminalStatuses.has(job.status)) return
    const controller = new AbortController()
    const timeout = window.setTimeout(async () => {
      try {
        setJob(await api.getRun(job.job_id, controller.signal))
      } catch (nextError) {
        if (!controller.signal.aborted) setError(nextError)
      }
    }, pollIntervalMs)
    return () => {
      controller.abort()
      window.clearTimeout(timeout)
    }
  }, [api, job, pollIntervalMs])

  async function start(request: RunRequest) {
    setError(null)
    setJob(await api.startRun(request))
  }

  async function cancel() {
    if (!job) return
    setError(null)
    try {
      setJob(await api.cancelRun(job.job_id))
    } catch (nextError) {
      setError(nextError)
    }
  }

  return { job, error, start, cancel }
}
