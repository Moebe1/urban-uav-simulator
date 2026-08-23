import type { Replay } from '../api'

export type ScenePosition = [number, number, number]

export interface ReplayFrame {
  time: number
  truthPosition: ScenePosition | null
  estimatePosition: ScenePosition | null
  estimateCovariance: number[][] | null
  confirmed: boolean | null
  observation: Replay['observations'][number] | null
  association: Replay['associations'][number] | null
}

type TimedState = { timestamp: number; state: [number, number, number, number, number, number] }

export function sampleReplay(replay: Replay, requestedTime: number): ReplayFrame {
  const time = clamp(requestedTime, 0, replay.duration_s)
  const truth = interpolateState(replay.truth, time)
  const estimate = interpolateState(replay.estimates, time)
  const observationIndex = lastIndexAtOrBefore(replay.observations, time)
  const observation = observationIndex === -1 ? null : replay.observations[observationIndex]

  // Replay output retains observation and association arrays in matching positional order.
  // input_index is per-tick and may be non-contiguous after independent bounding.
  const candidate = observationIndex === -1 ? null : replay.associations[observationIndex] ?? null
  const association = candidate && observation && sameEvent(candidate, observation)
    ? candidate
    : lastAssociationAtOrBefore(replay.associations, time)

  return {
    time,
    truthPosition: (truth?.state.slice(0, 3) as ScenePosition | undefined) ?? null,
    estimatePosition: (estimate?.state.slice(0, 3) as ScenePosition | undefined) ?? null,
    estimateCovariance: interpolateMatrix(replay.estimates, time),
    confirmed: estimate?.confirmed ?? null,
    observation,
    association,
  }
}

export function toScenePosition(position: ScenePosition, worldSize: Replay['world_size_m']): ScenePosition {
  return [position[0] - worldSize[0] / 2, position[2], -(position[1] - worldSize[1] / 2)]
}

export function toSceneVector(vector: ScenePosition): ScenePosition {
  return [vector[0], vector[2], -vector[1]]
}

export function transformCovariance(covariance: number[][]): number[][] {
  const transform = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
  return multiplyMatrices(multiplyMatrices(transform, covariance), transpose(transform))
}

function interpolateState<T extends TimedState>(samples: T[], time: number): T | null {
  const index = lastIndexAtOrBefore(samples, time)
  // Before the first sample there is no state yet; never present a future sample as current.
  if (index === -1) return null
  const before = samples[index]
  const after = samples[index + 1]
  if (!after || after.timestamp === before.timestamp) return before
  const ratio = (time - before.timestamp) / (after.timestamp - before.timestamp)
  return { ...before, state: before.state.map((value, coordinate) => value + (after.state[coordinate] - value) * ratio) as T['state'] }
}

function interpolateMatrix(samples: Replay['estimates'], time: number): number[][] | null {
  const index = lastIndexAtOrBefore(samples, time)
  if (index === -1) return null
  const before = samples[index]
  const after = samples[index + 1]
  if (!after || after.timestamp === before.timestamp) return before.covariance
  const ratio = (time - before.timestamp) / (after.timestamp - before.timestamp)
  return before.covariance.map((row, rowIndex) => row.map((value, columnIndex) => value + (after.covariance[rowIndex][columnIndex] - value) * ratio))
}

function lastIndexAtOrBefore<T extends { timestamp: number }>(samples: T[], time: number): number {
  let index = -1
  for (let next = 0; next < samples.length && samples[next].timestamp <= time; next += 1) index = next
  return index
}

function lastAssociationAtOrBefore(associations: Replay['associations'], time: number): Replay['associations'][number] | null {
  const index = lastIndexAtOrBefore(associations, time)
  return index === -1 ? null : associations[index]
}

function sameEvent(association: Replay['associations'][number], observation: Replay['observations'][number]): boolean {
  return association.timestamp === observation.timestamp && association.sensor_id === observation.sensor_id && association.modality === observation.modality
}

function multiplyMatrices(left: number[][], right: number[][]): number[][] {
  return left.map((row) => right[0].map((_, column) => row.reduce((sum, value, index) => sum + value * right[index][column], 0)))
}

function transpose(matrix: number[][]): number[][] {
  return matrix[0].map((_, column) => matrix.map((row) => row[column]))
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value))
}
