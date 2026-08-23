import type { Distribution, MetricSummary } from '../../api'
import { FailureSummary } from './FailureSummary'
import { formatValue } from './results'

const WIDTH = 220
const HEIGHT = 70

export function MetricDistribution({ setLabel, title, noun, unit, direction, digits, summary, distribution }: {
  setLabel: string
  title: string
  noun: string
  unit: string
  direction: string
  digits: number
  summary: MetricSummary
  distribution: Distribution
}) {
  const first = distribution.bin_edges[0] ?? null
  const last = distribution.bin_edges[distribution.bin_edges.length - 1] ?? null
  const caption = `${title} distribution for ${setLabel}: ${summary.sample_count} finite samples from ${formatValue(first, digits)} to ${formatValue(last, digits)} ${unit}, median ${formatValue(summary.p50, digits)} ${unit}, ${direction.toLowerCase()}`

  return <div className="metric-distribution">
    <div className="metric-heading">
      <h4>{title} ({unit})</h4>
      <span className="direction">{direction}</span>
    </div>
    <Histogram distribution={distribution} label={caption} />
    <p className="axis-strip mono"><span>{formatValue(first, digits)}</span><span>{formatValue(last, digits)} {unit}</span></p>
    <FailureSummary noun={noun} count={distribution.failure_count} />
    <table className="metric-table">
      <caption>{title} summary for {setLabel}</caption>
      <tbody>
        <tr><th scope="row">Median ({unit})</th><td className="mono">{formatValue(summary.p50, digits)}</td></tr>
        <tr><th scope="row">p05 / p95 ({unit})</th><td className="mono">{formatValue(summary.p05, digits)} / {formatValue(summary.p95, digits)}</td></tr>
        <tr><th scope="row">Finite samples</th><td className="mono">{summary.sample_count}</td></tr>
        <tr><th scope="row">Failures</th><td className="mono">{summary.failure_count}</td></tr>
      </tbody>
    </table>
  </div>
}

function Histogram({ distribution, label }: { distribution: Distribution; label: string }) {
  if (!distribution.counts.length) return <p className="empty-histogram">No finite samples to plot.</p>
  const peak = Math.max(...distribution.counts, 1)
  const barWidth = WIDTH / distribution.counts.length
  return <svg className="histogram" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={label} preserveAspectRatio="none">
    {distribution.counts.map((count, index) => {
      const barHeight = count / peak * (HEIGHT - 2)
      return <rect key={index} x={index * barWidth} y={HEIGHT - barHeight} width={Math.max(barWidth - 1, 0.5)} height={barHeight} />
    })}
  </svg>
}
