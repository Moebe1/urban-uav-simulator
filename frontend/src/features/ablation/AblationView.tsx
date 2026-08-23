import { api as defaultApi, type PairedDelta, type SimulatorApi } from '../../api'
import { ResultsNotice, SENSOR_SET_ORDER, useResults } from '../analytics/results'
import { AblationCard } from './AblationCard'

export function AblationView({ api = defaultApi }: { api?: SimulatorApi }) {
  const { jobId, results, error } = useResults(api)

  if (!jobId) return <ResultsNotice title="Ablations" eyebrow="Completed campaign required" message="Launch a campaign from the mission overview, then compare its sensor ablations when it completes." />
  if (error) return <ResultsNotice title="Ablations" eyebrow="Results unavailable" message={error} alert />
  if (!results) return <ResultsNotice title="Ablations" eyebrow="Working" message="Loading campaign results…" />

  const deltas = SENSOR_SET_ORDER.map((name) => results.paired_deltas[name]).filter((delta): delta is PairedDelta => Boolean(delta))

  return <section className="analysis-view" aria-labelledby="ablations-title">
    <div className="analysis-heading">
      <div><p className="eyebrow">Sensor contribution · ablation study</p><h1 id="ablations-title">Sensor impact</h1></div>
      <p className="measure mono">{results.preset.replace('_', ' ')} · seed {results.seed} · {results.runs_per_set} runs per sensor set</p>
    </div>
    <p className="plain-explainer">The simulator ran the same {results.runs_per_set} test flights four times: once with every sensor on, then once each with one sensor switched off. The cards below show how the results changed when each sensor was missing — that is what each sensor is contributing in these synthetic scenarios.</p>
    <details className="reading-guide">
      <summary>Technical detail: how the changes are computed</summary>
      <p>Each change is the ablated sensor set minus the full sensor set on paired seeds: the same run ids and root-seed schedule on both sides. Positive means the ablated system is higher than full. These are descriptive comparisons, not significance tests.</p>
    </details>

    {deltas.length
      ? <div className="ablation-grid">{deltas.map((delta) => <AblationCard delta={delta} key={delta.ablation} />)}</div>
      : <p className="analysis-note">This campaign returned no paired ablation comparisons.</p>}
  </section>
}
