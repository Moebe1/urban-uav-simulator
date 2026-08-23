import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api as defaultApi, PRESET_LABELS, type Replay, type SimulatorApi } from '../../api'
import { ReplayScene } from '../../scene/ReplayScene'
import { sampleReplay } from '../../scene/replay'
import { ReplayControls } from './ReplayControls'

export function ReplayView({ api = defaultApi }: { api?: SimulatorApi }) {
  const [params] = useSearchParams()
  const jobId = params.get('job')
  const [replay, setReplay] = useState<Replay | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [time, setTime] = useState(0)

  useEffect(() => {
    if (!jobId) return
    const controller = new AbortController()
    setReplay(null)
    setError(null)
    setTime(0)
    api.replay(jobId, controller.signal).then((nextReplay) => {
      if (!controller.signal.aborted) setReplay(nextReplay)
    }).catch((nextError: unknown) => {
      if (!controller.signal.aborted) setError(nextError instanceof Error ? nextError.message : 'The replay could not be loaded.')
    })
    return () => controller.abort()
  }, [api, jobId])

  if (!jobId) return <section className="placeholder" aria-labelledby="replay-title"><p className="eyebrow">Completed campaign required</p><h1 id="replay-title">3D replay</h1><p>Launch a campaign from the mission overview, then open its replay when it completes.</p></section>
  if (error) return <section className="placeholder" aria-labelledby="replay-title"><p className="eyebrow">Replay unavailable</p><h1 id="replay-title">3D replay</h1><p className="error" role="alert">{error}</p></section>
  if (!replay) return <section className="placeholder" aria-live="polite"><p className="eyebrow">Loading replay</p><h1>3D replay</h1><p>Loading the bounded campaign trace…</p></section>

  const frame = sampleReplay(replay, time)
  return <section className="replay-view" aria-labelledby="replay-title">
    <div className="replay-heading"><div><p className="eyebrow">Post-run analysis</p><h1 id="replay-title">3D replay</h1></div><p className="measure mono">Run {replay.run_id} · {replay.ablation.replace('_', ' ')} · {PRESET_LABELS[replay.preset]}</p></div>
    <p className="replay-note">Truth is shown in amber for evaluation only; the tracker never sees it. Cyan is the tracker estimate. A single camera or acoustic bearing cannot fix 3D position, so the track starts only from a LiDAR position or from two sufficiently separated bearings.</p>
    <ReplayScene replay={replay} frame={frame} />
    <ReplayControls duration={replay.duration_s} time={time} onTimeChange={setTime} />
  </section>
}
