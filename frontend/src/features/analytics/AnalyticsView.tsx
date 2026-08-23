import { api as defaultApi, type AblationAggregate, type AblationName, type SimulatorApi } from '../../api'
import { MetricDistribution } from './MetricDistribution'
import { formatValue, ResultsNotice, SENSOR_SET_LABELS, SENSOR_SET_ORDER, toPercent, useResults } from './results'

const COMPARISON_ROWS: Array<{ label: string; direction: string; digits: number; read: (aggregate: AblationAggregate) => number | null }> = [
  { label: 'Median detection time (s)', direction: 'lower is better', digits: 2, read: (aggregate) => aggregate.detection.p50 },
  { label: 'Median position RMSE (m)', direction: 'lower is better', digits: 2, read: (aggregate) => aggregate.rmse.p50 },
  { label: 'Median track availability (%)', direction: 'higher is better', digits: 1, read: (aggregate) => toPercent(aggregate.availability.p50) },
  { label: 'Median accepted false alarms (per minute)', direction: 'lower is better', digits: 2, read: (aggregate) => aggregate.accepted_false_alarms.p50 },
  { label: 'False-track probability (%)', direction: 'lower is better', digits: 1, read: (aggregate) => toPercent(aggregate.false_track_probability) },
]

export function AnalyticsView({ api = defaultApi }: { api?: SimulatorApi }) {
  const { jobId, results, error } = useResults(api)

  if (!jobId) return <ResultsNotice title="Analytics" eyebrow="Completed campaign required" message="Launch a campaign from the mission overview, then open its analytics when it completes." />
  if (error) return <ResultsNotice title="Analytics" eyebrow="Results unavailable" message={error} alert />
  if (!results) return <ResultsNotice title="Analytics" eyebrow="Working" message="Loading campaign results…" />

  const present = SENSOR_SET_ORDER.filter((name): name is AblationName => Boolean(results.aggregates[name]))

  return <section className="analysis-view" aria-labelledby="analytics-title">
    <div className="analysis-heading">
      <div><p className="eyebrow">Monte Carlo evidence</p><h1 id="analytics-title">Analytics</h1></div>
      <p className="measure mono">{results.preset.replace('_', ' ')} · seed {results.seed} · {results.runs_per_set} runs per sensor set</p>
    </div>
    <p className="analysis-note">Every summary and histogram bin is computed by the simulator. Values are shown exactly as returned, with an em dash where a value is undefined.</p>

    <div className="table-scroll" tabIndex={0} role="region" aria-label="Sensor set comparison table">
    <table className="comparison-table">
      <caption>Sensor set comparison</caption>
      <thead>
        <tr>
          <th scope="col">Metric</th>
          {present.map((name) => <th scope="col" key={name}>{SENSOR_SET_LABELS[name]}</th>)}
        </tr>
      </thead>
      <tbody>
        {COMPARISON_ROWS.map((row) => <tr key={row.label}>
          <th scope="row">{row.label} <span className="direction">{row.direction}</span></th>
          {present.map((name) => <td className="mono" key={name}>{formatValue(row.read(results.aggregates[name] as AblationAggregate), row.digits)}</td>)}
        </tr>)}
      </tbody>
    </table>
    </div>

    <div className="distribution-grid">
      {present.map((name) => {
        const aggregate = results.aggregates[name] as AblationAggregate
        const setLabel = SENSOR_SET_LABELS[name]
        return <section className="metric-card" aria-label={`${setLabel} distributions`} key={name}>
          <h3>{setLabel}</h3>
          <MetricDistribution setLabel={setLabel} title="Detection time" noun="detection" unit="s" direction="Lower is better" digits={2} summary={aggregate.detection} distribution={aggregate.detection_distribution} />
          <MetricDistribution setLabel={setLabel} title="Position RMSE" noun="RMSE" unit="m" direction="Lower is better" digits={2} summary={aggregate.rmse} distribution={aggregate.rmse_distribution} />
        </section>
      })}
    </div>
  </section>
}
