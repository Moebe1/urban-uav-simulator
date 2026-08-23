import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { ApiError, api as defaultApi, type ConfigSummary, type Job, type PresetName, type SimulatorApi } from '../../api'
import { useCampaign } from '../../app/store'

const MAX_SAFE_SEED = Number.MAX_SAFE_INTEGER
const TERMINAL: Job['status'][] = ['completed', 'failed', 'cancelled']

export function MissionOverview({ api = defaultApi, pollIntervalMs = 1_000, selectedJobId = null, onJobSelected }: {
  api?: SimulatorApi
  pollIntervalMs?: number
  selectedJobId?: string | null
  onJobSelected?: (jobId: string) => void
}) {
  const [configs, setConfigs] = useState<ConfigSummary[]>([])
  const [preset, setPreset] = useState<PresetName>('prototype')
  const [runs, setRuns] = useState('')
  const [seed, setSeed] = useState('42')
  const [formError, setFormError] = useState<string | null>(null)
  const { job, error: campaignError, start, cancel } = useCampaign(api, pollIntervalMs, selectedJobId)

  useEffect(() => {
    const controller = new AbortController()
    api.configs(controller.signal).then((nextConfigs) => {
      if (controller.signal.aborted) return
      setConfigs(nextConfigs)
      const selected = nextConfigs.find((config) => config.name === 'prototype') ?? nextConfigs[0]
      if (selected) {
        setPreset(selected.name)
        setRuns(String(selected.default_runs))
      }
    }).catch((nextError) => {
      if (!controller.signal.aborted) setFormError(describeError(nextError))
    })
    return () => controller.abort()
  }, [api])

  const config = useMemo(() => configs.find((item) => item.name === preset) ?? null, [configs, preset])
  const activeError = formError ?? (campaignError ? describeError(campaignError) : null)

  function changePreset(nextPreset: PresetName) {
    setPreset(nextPreset)
    const nextConfig = configs.find((item) => item.name === nextPreset)
    if (nextConfig) setRuns(String(nextConfig.default_runs))
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const parsedRuns = Number(runs)
    const parsedSeed = Number(seed)
    if (!Number.isInteger(parsedRuns) || parsedRuns < 1 || parsedRuns > 10_000) {
      setFormError('Choose whole runs per sensor set between 1 and 10,000.')
      return
    }
    if (seed.trim() === '' || !Number.isSafeInteger(parsedSeed) || parsedSeed < 0 || parsedSeed > MAX_SAFE_SEED) {
      setFormError(`Enter a whole root seed from 0 to ${MAX_SAFE_SEED.toLocaleString()}.`)
      return
    }
    setFormError(null)
    try {
      const nextJob = await start({ preset, runs: parsedRuns, seed: parsedSeed, ablations: ['all'], workers: 1, replay_run_id: 0, replay_ablation: 'full' })
      if (nextJob) onJobSelected?.(nextJob.job_id)
    } catch (nextError) {
      setFormError(describeError(nextError))
    }
  }

  return <section className="overview" aria-labelledby="overview-title">
    <div className="scenario-rail">
      <p className="eyebrow">Campaign input</p>
      <h1 id="overview-title">Urban airspace<br />evaluation</h1>
      <form onSubmit={submit} noValidate>
        <label>
          <span>Sensor tier</span>
          <select value={preset} onChange={(event) => changePreset(event.target.value as PresetName)} disabled={!configs.length}>
            {configs.map((item) => <option value={item.name} key={item.name}>{item.name.replace('_', ' ')}</option>)}
          </select>
        </label>
        <label>
          <span>Runs per sensor set</span>
          <input name="runs" type="number" min="1" max="10000" value={runs} onChange={(event) => setRuns(event.target.value)} required />
        </label>
        <label>
          <span>Root seed</span>
          <input name="seed" className="mono" type="text" inputMode="numeric" value={seed} onChange={(event) => setSeed(event.target.value)} required />
        </label>
        <p className="input-note">Runs use each sensor set. A root seed makes the campaign reproducible.</p>
        <button type="submit" disabled={!config}>Launch simulation</button>
      </form>
    </div>

    <div className="instrument-panel">
      <div className="panel-heading">
        <div><p className="eyebrow">Selected campaign</p><h2>{config?.name.replace('_', ' ') ?? 'Loading preset'}</h2></div>
        {config && <span className="measure mono">{config.world_size_m[0]} × {config.world_size_m[1]} m block</span>}
      </div>
      {config ? <UrbanBlock config={config} /> : <p className="loading">Loading fixed sensor presets…</p>}
      <div className="scope-strip" aria-label="Campaign scope">
        <span>Runs per sensor set: <strong className="mono">{runs || '—'}</strong></span>
        <span>Four sensor sets</span>
        <span>{config ? `${config.duration_s} s scenario` : 'Preset pending'}</span>
      </div>
      <CampaignStatus job={job} onCancel={cancel} />
    </div>

    <aside className="evidence-rail" aria-label="Campaign evidence">
      <p className="eyebrow">Scope evidence</p>
      <dl>
        <div><dt>Sensor nodes</dt><dd className="mono">{config?.sensor_nodes.length ?? '—'}</dd></div>
        <div><dt>Sensor sets</dt><dd>full + 3 ablations</dd></div>
        <div><dt>Default worker count</dt><dd className="mono">1</dd></div>
      </dl>
      {config && <p className="description">{config.description}</p>}
      {activeError && <p className="error" role="alert">{activeError}</p>}
    </aside>
  </section>
}

function UrbanBlock({ config }: { config: ConfigSummary }) {
  const [width, height] = config.world_size_m
  const point = (position: [number, number, number]) => ({ x: 28 + position[0] / width * 244, y: 162 - position[1] / height * 116 })
  return <figure className="urban-block" aria-label={`200 metre urban block diagram with ${config.sensor_nodes.length} sensor nodes`}>
    <svg viewBox="0 0 300 190" role="img" aria-label="Isometric survey frame showing selected sensor nodes">
      <path className="block-outline" d="M28 46 150 12 272 46v116l-122 20-122-20z" />
      <path className="block-grid" d="M89 29v143M211 29v143M28 82l122 21 122-21M28 122l122 21 122-21" />
      <path className="block-trace" d="M44 111c43-45 71 28 112-44 33-58 71-39 100-10" />
      {config.sensor_nodes.map((node) => {
        const { x, y } = point(node.position)
        return <g key={node.sensor_id} className="sensor-node">
          <path className="sensor-arc" d={`M ${x - 25} ${y + 10} A 29 29 0 0 1 ${x + 25} ${y + 10}`} />
          <circle cx={x} cy={y} r="4" />
          <text x={x + 7} y={y - 7}>{node.modalities.join(' / ')}</text>
        </g>
      })}
    </svg>
    <figcaption><span>Datum 0,0</span><span>Nodes mapped from preset summary</span><span>200 m block</span></figcaption>
  </figure>
}

function CampaignStatus({ job, onCancel }: { job: Job | null; onCancel: () => Promise<void> }) {
  if (!job) return <div className="campaign-status empty" aria-live="polite"><strong>Ready for a reproducible campaign.</strong><span>Launch when the scope is correct.</span></div>
  const progress = job.total_runs ? Math.round(job.completed_runs / job.total_runs * 100) : 0
  const terminal = TERMINAL.includes(job.status)
  return <div className={`campaign-status ${job.status}`} aria-live="polite">
    <div className="status-line"><strong>Campaign {job.status}</strong><span className="mono">{job.completed_runs} / {job.total_runs} runs</span></div>
    <div className="progress-track" aria-label={`Campaign progress ${progress}%`}><span style={{ width: `${progress}%` }} /></div>
    {job.status === 'failed' && <p>{job.error?.message ?? 'The campaign failed. Check the run inputs and try again.'}</p>}
    {job.status === 'cancelled' && <p>Campaign cancelled. Adjust the scope before launching again.</p>}
    {job.status === 'completed' && <p className="campaign-links">Campaign complete. Results and replay are available.
      {job.replay_available && <Link to={`/replay?job=${encodeURIComponent(job.job_id)}`}>Open 3D replay</Link>}
      {job.results_available && <Link to={`/analytics?job=${encodeURIComponent(job.job_id)}`}>View analytics</Link>}
      {job.results_available && <Link to={`/ablations?job=${encodeURIComponent(job.job_id)}`}>Compare ablations</Link>}
    </p>}
    {!terminal && <button className="secondary" type="button" onClick={() => void onCancel()}>Cancel campaign</button>}
  </div>
}

function describeError(error: unknown): string {
  const message = error instanceof Error ? error.message : isErrorLike(error) ? error.message : 'The simulator could not process this request.'
  const status = error instanceof ApiError ? error.status : isErrorLike(error) ? error.status : undefined
  if (status === 422) return `Check the campaign inputs: ${message}`
  if (status === 404) return `The campaign was not found: ${message}`
  if (status === 409) return `The campaign cannot be changed in its current state: ${message}`
  return message
}

function isErrorLike(value: unknown): value is { status?: number; message: string } {
  return typeof value === 'object' && value !== null && 'message' in value && typeof value.message === 'string'
}
