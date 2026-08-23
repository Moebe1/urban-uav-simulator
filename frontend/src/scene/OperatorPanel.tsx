import type { Replay } from '../api'
import { describeReason, formatEnu, positionErrorM, trackStateAt, trackStateLabel } from './operator'
import type { ReplayFrame } from './replay'

export function OperatorPanel({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const state = trackStateAt(replay, frame.time)
  const error = positionErrorM(frame.truthPosition, frame.estimatePosition)
  const association = frame.association
  return <section className="operator-panel" aria-label="Track status">
    <dl>
      <div><dt>Time</dt><dd className="mono">{frame.time.toFixed(1)} s of {replay.duration_s.toFixed(1)} s</dd></div>
      <div><dt>Track state</dt><dd>{trackStateLabel(state)}</dd></div>
      <div><dt>Truth (evaluation only)</dt><dd className="mono">{frame.truthPosition ? formatEnu(frame.truthPosition) : 'Not sampled'}</dd></div>
      <div><dt>Tracker estimate</dt><dd className="mono">{frame.estimatePosition ? formatEnu(frame.estimatePosition) : 'No track yet'}</dd></div>
      {error !== null && <div><dt>3D error (evaluator view)</dt><dd className="mono">{error.toFixed(1)} m</dd></div>}
      <div><dt>Run outcome (evaluator)</dt><dd>{describeRunOutcome(replay.run_metrics)}</dd></div>
      <div><dt>Last sensor event</dt><dd>{association
        ? <><span className="mono">{capitalize(association.modality)} on {association.sensor_id} at {association.timestamp.toFixed(1)} s — {association.accepted ? 'Accepted' : 'Rejected'}.</span><br />{describeReason(association.reason, association.modality)}</>
        : 'No observation yet.'}</dd></div>
    </dl>
    {association && <details className="operator-detail">
      <summary>Technical detail</summary>
      <p className="mono">reason={association.reason} · innovation={association.innovation_distance?.toFixed(2) ?? 'none'} · input_index={association.input_index}</p>
    </details>}
  </section>
}

export function SceneLegend() {
  return <ul className="scene-legend" aria-label="Scene legend">
    <li><span className="legend-swatch legend-truth" aria-hidden="true" /> Truth path (amber, evaluation only)</li>
    <li><span className="legend-swatch legend-estimate" aria-hidden="true" /> Tracker estimate path (cyan)</li>
    <li><span className="legend-swatch legend-error" aria-hidden="true" /> Truth-to-estimate error link (rose)</li>
    <li><span className="legend-swatch legend-uncertainty" aria-hidden="true" /> Uncertainty ellipsoid (estimate covariance)</li>
    <li><span className="legend-swatch legend-observation" aria-hidden="true" /> Current bearing observation ray (sand)</li>
    <li><span className="legend-swatch legend-east" aria-hidden="true" /> Compass east arrow</li>
    <li><span className="legend-swatch legend-north" aria-hidden="true" /> Compass north arrow</li>
  </ul>
}

function describeRunOutcome(metrics: Replay['run_metrics']): string {
  if (metrics.detection_time_s === null) {
    return metrics.false_track
      ? 'Never came within 20 m of the real drone — the tracker confirmed a track that was never near it (a false track)'
      : 'Never came within 20 m of the real drone'
  }
  const rmse = metrics.position_rmse_m === null ? 'typical error unavailable' : `typical error ${metrics.position_rmse_m.toFixed(1)} m`
  return `First pinned within 20 m of the real drone at ${metrics.detection_time_s.toFixed(1)} s · ${rmse} · tracked ${(metrics.track_availability * 100).toFixed(0)}% of the time after that`
}

function capitalize(value: string): string {
  return value.charAt(0).toUpperCase() + value.slice(1)
}
