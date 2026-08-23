import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import type { AblationName, Results, SimulatorApi } from '../../api'

export const SENSOR_SET_LABELS: Record<AblationName, string> = {
  full: 'Full sensor set',
  no_camera: 'Without camera',
  no_acoustic: 'Without acoustic',
  no_lidar: 'Without lidar',
  no_rf: 'Without RF',
}

export const SENSOR_SET_ORDER: AblationName[] = ['full', 'no_camera', 'no_acoustic', 'no_lidar', 'no_rf']

/** Loads the results of the campaign named by `?job=`; both analysis views share these states. */
export function useResults(api: SimulatorApi) {
  const [params] = useSearchParams()
  const jobId = params.get('job')
  const [results, setResults] = useState<Results | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!jobId) return
    const controller = new AbortController()
    setResults(null)
    setError(null)
    api.results(jobId, controller.signal).then((nextResults) => {
      if (!controller.signal.aborted) setResults(nextResults)
    }).catch((nextError: unknown) => {
      if (!controller.signal.aborted) setError(nextError instanceof Error ? nextError.message : 'The campaign results could not be loaded.')
    })
    return () => controller.abort()
  }, [api, jobId])

  return { jobId, results, error }
}

export function ResultsNotice({ title, eyebrow, message, alert = false }: { title: string; eyebrow: string; message: string; alert?: boolean }) {
  return <section className="placeholder" aria-labelledby="results-notice-title" aria-live="polite">
    <p className="eyebrow">{eyebrow}</p>
    <h1 id="results-notice-title">{title}</h1>
    {alert ? <p className="error" role="alert">{message}</p> : <p>{message}</p>}
  </section>
}

export function formatValue(value: number | null, digits: number): string {
  return value === null || !Number.isFinite(value) ? '—' : value.toFixed(digits)
}

export function formatSignedValue(value: number | null, digits: number): string {
  if (value === null || !Number.isFinite(value)) return '—'
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)}`
}

/** API fractions become percentages for display only. */
export function toPercent(value: number | null): number | null {
  return value === null || !Number.isFinite(value) ? null : value * 100
}
