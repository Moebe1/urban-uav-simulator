import type { PairedDelta } from '../../api'
import { formatSignedValue, SENSOR_SET_LABELS, toPercent } from '../analytics/results'

const DELTA_ROWS: Array<{ label: string; direction: string; digits: number; read: (delta: PairedDelta) => number | null }> = [
  { label: 'Median detection time change (s)', direction: 'lower is better', digits: 2, read: (delta) => delta.detection_time.p50 },
  { label: 'Median RMSE change (m)', direction: 'lower is better', digits: 2, read: (delta) => delta.position_rmse.p50 },
  { label: 'Median track availability change (pp)', direction: 'higher is better', digits: 1, read: (delta) => toPercent(delta.track_availability.p50) },
  { label: 'Median accepted false alarms change (per minute)', direction: 'lower is better', digits: 2, read: (delta) => delta.accepted_false_alarms.p50 },
  { label: 'Detection failure rate change (pp)', direction: 'lower is better', digits: 1, read: (delta) => toPercent(delta.detection_failure_rate_delta) },
  { label: 'RMSE failure rate change (pp)', direction: 'lower is better', digits: 1, read: (delta) => toPercent(delta.rmse_failure_rate_delta) },
  { label: 'False-track probability change (pp)', direction: 'lower is better', digits: 1, read: (delta) => toPercent(delta.false_track_probability_delta) },
]

export function AblationCard({ delta }: { delta: PairedDelta }) {
  const label = SENSOR_SET_LABELS[delta.ablation]
  const pairedSeedCount = delta.detection_time.sample_count + delta.detection_time.failure_count
  return <section className="ablation-card" aria-label={`${label}, compared with the full sensor set`}>
    <div className="ablation-heading">
      <h3>{label}</h3>
      <span className="measure mono">{pairedSeedCount} paired seeds</span>
    </div>
    <dl>
      {DELTA_ROWS.map((row) => <div key={row.label}>
        <dt>{row.label} <span className="direction">{row.direction}</span></dt>
        <dd className="mono">{formatSignedValue(row.read(delta), row.digits)}</dd>
      </div>)}
    </dl>
  </section>
}
