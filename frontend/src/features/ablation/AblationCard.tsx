import type { PairedDelta } from '../../api'
import { formatSignedValue, SENSOR_SET_LABELS, toPercent } from '../analytics/results'

type Verdict = 'worse' | 'better' | 'little change' | 'no data'

const DELTA_ROWS: Array<{
  label: string
  direction: 'lower is better' | 'higher is better'
  digits: number
  // Below this magnitude the change is called "little change" rather than a verdict.
  threshold: number
  read: (delta: PairedDelta) => number | null
}> = [
  { label: 'Median detection time change (s)', direction: 'lower is better', digits: 2, threshold: 0.5, read: (delta) => delta.detection_time.p50 },
  { label: 'Median RMSE change (m)', direction: 'lower is better', digits: 2, threshold: 1, read: (delta) => delta.position_rmse.p50 },
  { label: 'Median track availability change (pp)', direction: 'higher is better', digits: 1, threshold: 2, read: (delta) => toPercent(delta.track_availability.p50) },
  { label: 'Median accepted false alarms change (per minute)', direction: 'lower is better', digits: 2, threshold: 0.05, read: (delta) => delta.accepted_false_alarms.p50 },
  { label: 'Detection failure rate change (pp)', direction: 'lower is better', digits: 1, threshold: 1, read: (delta) => toPercent(delta.detection_failure_rate_delta) },
  { label: 'RMSE failure rate change (pp)', direction: 'lower is better', digits: 1, threshold: 1, read: (delta) => toPercent(delta.rmse_failure_rate_delta) },
  { label: 'False-track probability change (pp)', direction: 'lower is better', digits: 1, threshold: 1, read: (delta) => toPercent(delta.false_track_probability_delta) },
]

function verdictFor(value: number | null, direction: 'lower is better' | 'higher is better', threshold: number): Verdict {
  if (value === null || !Number.isFinite(value)) return 'no data'
  if (Math.abs(value) < threshold) return 'little change'
  const increased = value > 0
  return (direction === 'lower is better') === increased ? 'worse' : 'better'
}

export function AblationCard({ delta }: { delta: PairedDelta }) {
  const label = SENSOR_SET_LABELS[delta.ablation]
  const pairedSeedCount = delta.detection_time.sample_count + delta.detection_time.failure_count
  const verdicts = DELTA_ROWS.map((row) => verdictFor(row.read(delta), row.direction, row.threshold))
  const count = (kind: Verdict) => verdicts.filter((verdict) => verdict === kind).length
  return <section className="ablation-card" aria-label={`${label}, compared with the full sensor set`}>
    <div className="ablation-heading">
      <h3>{label}</h3>
      <span className="measure mono">{pairedSeedCount} paired seeds</span>
    </div>
    <p className="ablation-verdict">
      Worse on {count('worse')} of {DELTA_ROWS.length} measures, better on {count('better')}, little change on {count('little change')} — compared with the full sensor set in these paired synthetic runs.
    </p>
    <dl>
      {DELTA_ROWS.map((row, index) => <div key={row.label}>
        <dt>{row.label} <span className="direction">{row.direction}</span></dt>
        <dd><span className="mono">{formatSignedValue(row.read(delta), row.digits)}</span> <span className={`verdict-chip verdict-${verdicts[index].replace(' ', '-')}`}>{verdicts[index]}</span></dd>
      </div>)}
    </dl>
  </section>
}
