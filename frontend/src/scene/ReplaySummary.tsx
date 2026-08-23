import type { Replay } from '../api'
import type { ReplayFrame } from './replay'

export function ReplaySummary({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  return <section className="replay-summary" aria-label="Two-dimensional replay summary">
    <p className="eyebrow">Rendering fallback</p>
    <h2>Replay summary</h2>
    <dl>
      <div><dt>World</dt><dd className="mono">{replay.world_size_m.join(' × ')} m</dd></div>
      <div><dt>Time</dt><dd className="mono">{frame.time.toFixed(1)} s / {replay.duration_s.toFixed(1)} s</dd></div>
      <div><dt>Samples</dt><dd className="mono">{replay.truth.length} truth · {replay.estimates.length} estimates · {replay.observations.length} observations</dd></div>
      <div><dt>Truth, evaluation only</dt><dd className="mono">{formatPosition(frame.truthPosition) ?? 'not sampled'} ENU m</dd></div>
      <div><dt>Estimate</dt><dd className="mono">{formatPosition(frame.estimatePosition) ?? 'no track yet'} ENU m</dd></div>
      <div><dt>Last association</dt><dd>{frame.association ? `${frame.association.modality}: ${frame.association.reason}` : 'No observation yet'}</dd></div>
    </dl>
    <TopDownPlan replay={replay} frame={frame} />
    <p>The 3D canvas is unavailable. Timeline controls and analytical views remain available.</p>
  </section>
}

function TopDownPlan({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const [worldX, worldY] = replay.world_size_m
  // North is up: ENU y grows northward while SVG y grows downward.
  const plot = (position: [number, number, number]) => ({ cx: position[0], cy: worldY - position[1] })
  const marker = Math.max(worldX, worldY) / 60
  return <svg className="replay-plan" viewBox={`0 0 ${worldX} ${worldY}`} role="img" aria-label={`Top-down replay plan of a ${worldX} by ${worldY} metre world`}>
    <rect x={0} y={0} width={worldX} height={worldY} fill="#151b1e" stroke="#53605e" strokeWidth={marker / 4} />
    {replay.buildings.map((building, index) => <rect
      key={index} fill="#3a4746"
      x={building.x_min} y={worldY - building.y_max}
      width={building.x_max - building.x_min} height={building.y_max - building.y_min}
    />)}
    {frame.truthPosition && <circle {...plot(frame.truthPosition)} r={marker} fill="#e7a84b" />}
    {frame.estimatePosition && <circle {...plot(frame.estimatePosition)} r={marker} fill="none" stroke="#2fa9a0" strokeWidth={marker / 2} />}
  </svg>
}

function formatPosition(position: [number, number, number] | null): string | null {
  return position ? position.map((value) => value.toFixed(1)).join(', ') : null
}
