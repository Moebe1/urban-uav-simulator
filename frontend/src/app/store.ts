import { useEffect, useRef, useState } from 'react'
import type { Job, RunRequest, SimulatorApi } from '../api'

const terminalStatuses = new Set<Job['status']>(['completed', 'failed', 'cancelled'])

export function useCampaign(api: SimulatorApi, pollIntervalMs: number, selectedJobId: string | null = null) {
  const [job, setJob] = useState<Job | null>(null)
  const [actionError, setActionError] = useState<unknown>(null)
  const [pollError, setPollError] = useState<unknown>(null)
  const generation = useRef(0)
  const pollingController = useRef<AbortController | null>(null)

  function invalidatePolling() {
    generation.current += 1
    pollingController.current?.abort()
    pollingController.current = null
    return generation.current
  }

  function resumePolling(requestGeneration: number) {
    setJob((currentJob) => {
      if (generation.current !== requestGeneration || !currentJob || terminalStatuses.has(currentJob.status)) return currentJob
      return { ...currentJob }
    })
  }

  useEffect(() => {
    if (!selectedJobId || job?.job_id === selectedJobId) return
    const controller = new AbortController()
    const requestGeneration = invalidatePolling()
    setActionError(null)
    setJob(null)
    api.getRun(selectedJobId, controller.signal).then((restoredJob) => {
      if (!controller.signal.aborted && generation.current === requestGeneration) setJob(restoredJob)
    }).catch((nextError) => {
      if (!controller.signal.aborted && generation.current === requestGeneration) setActionError(nextError)
    })
    return () => controller.abort()
  }, [api, job?.job_id, selectedJobId])

  useEffect(() => {
    if (!job || terminalStatuses.has(job.status)) return
    const controller = new AbortController()
    const pollGeneration = generation.current
    pollingController.current = controller
    let timeout: number | undefined
    const isCurrent = () => !controller.signal.aborted && generation.current === pollGeneration
    const schedule = () => {
      timeout = window.setTimeout(() => { void poll() }, pollIntervalMs)
    }
    const poll = async () => {
      try {
        const nextJob = await api.getRun(job.job_id, controller.signal)
        if (!isCurrent()) return
        setPollError(null)
        setJob(nextJob)
        if (!terminalStatuses.has(nextJob.status)) schedule()
      } catch (nextError) {
        if (!isCurrent()) return
        setPollError(nextError)
        schedule()
      }
    }
    schedule()
    return () => {
      controller.abort()
      if (timeout !== undefined) window.clearTimeout(timeout)
      if (pollingController.current === controller) pollingController.current = null
    }
  }, [api, job, pollIntervalMs])

  async function start(request: RunRequest) {
    const requestGeneration = invalidatePolling()
    setActionError(null)
    try {
      const nextJob = await api.startRun(request)
      if (generation.current !== requestGeneration) return undefined
      setJob(nextJob)
      return nextJob
    } catch (nextError) {
      if (generation.current === requestGeneration) {
        setActionError(nextError)
        resumePolling(requestGeneration)
      }
      return undefined
    }
  }

  async function cancel() {
    if (!job) return
    const requestGeneration = invalidatePolling()
    setActionError(null)
    try {
      const nextJob = await api.cancelRun(job.job_id)
      if (generation.current === requestGeneration) setJob(nextJob)
    } catch (nextError) {
      if (generation.current === requestGeneration) {
        setActionError(nextError)
        resumePolling(requestGeneration)
      }
    }
  }

  return { job, error: actionError ?? pollError, start, cancel }
}
