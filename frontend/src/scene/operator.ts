import type { Modality, Replay } from '../api'

export type TrackState = 'none' | 'initializing' | 'tracking' | 'coasting' | 'ended'

const REASONS: Record<string, string> = {
  accepted: 'Observation accepted and used to update the track.',
  initialized: 'Observation started a new track.',
  not_selected: 'Rejected: another observation at this instant was preferred.',
  out_of_gate: 'Rejected: inconsistent with the predicted track position.',
  stale: 'Rejected: the observation arrived out of time order.',
  unknown_sensor: 'Rejected: the sensor is not registered with the tracker.',
  track_expired: 'The track ended: no observation was accepted within the coast window.',
  cue_only: 'Used for cueing only: this sensor is too coarse to refine an already-confirmed track.',
}

export function describeReason(reason: string, modality: Modality): string {
  if (reason === 'initialization_failed') {
    return modality === 'lidar'
      ? 'The observation could not initialize a track.'
      : 'The bearing could not initialize a 3D track: a single bearing cannot fix position, so at least two separated bearings are needed.'
  }
  return REASONS[reason] ?? 'The tracker did not use this observation.'
}

const STATE_LABELS: Record<TrackState, string> = {
  none: 'No track yet',
  initializing: 'Initializing — not yet confirmed',
  tracking: 'Confirmed — updating from observations',
  coasting: 'Confirmed — coasting on prediction only',
  ended: 'Track ended — coast window expired',
}

export function trackStateLabel(state: TrackState): string {
  return STATE_LABELS[state]
}

export function trackStateAt(replay: Replay, time: number): TrackState {
  const estimates = replay.estimates
  let index = -1
  for (let next = 0; next < estimates.length && estimates[next].timestamp <= time; next += 1) index = next
  if (index === -1) return 'none'
  const current = estimates[index]
  const spacing = index > 0 ? Math.max(0.1, estimates[index].timestamp - estimates[index - 1].timestamp) : 0.1
  const stale = time - current.timestamp > Math.max(3 * spacing, 0.5)
  if (stale && replay.associations.some((item) => item.reason === 'track_expired' && item.timestamp <= time)) return 'ended'
  if (!current.confirmed) return 'initializing'
  return current.association_accepted ? 'tracking' : 'coasting'
}

export function positionErrorM(truth: [number, number, number] | null, estimate: [number, number, number] | null): number | null {
  if (!truth || !estimate) return null
  return Math.hypot(truth[0] - estimate[0], truth[1] - estimate[1], truth[2] - estimate[2])
}

/** World-frame trail up to `time`: past samples plus the interpolated current point. */
export function trailPositions(
  samples: ReadonlyArray<{ timestamp: number; state: ReadonlyArray<number> }>,
  time: number,
): Array<[number, number, number]> {
  const positions: Array<[number, number, number]> = []
  let index = -1
  for (let next = 0; next < samples.length && samples[next].timestamp <= time; next += 1) {
    positions.push([samples[next].state[0], samples[next].state[1], samples[next].state[2]])
    index = next
  }
  if (index === -1) return positions
  const before = samples[index]
  const after = samples[index + 1]
  if (after && after.timestamp > before.timestamp && time > before.timestamp) {
    const ratio = (time - before.timestamp) / (after.timestamp - before.timestamp)
    positions.push([0, 1, 2].map((axis) => before.state[axis] + (after.state[axis] - before.state[axis]) * ratio) as [number, number, number])
  }
  return positions
}

export function formatEnu(position: [number, number, number]): string {
  return `E ${position[0].toFixed(1)} · N ${position[1].toFixed(1)} · alt ${position[2].toFixed(1)} m`
}
