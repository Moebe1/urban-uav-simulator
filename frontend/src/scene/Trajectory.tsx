import { useMemo } from 'react'
import type { Replay } from '../api'
import { trailPositions } from './operator'
import { toScenePosition } from './replay'

const COLORS = { truth: '#e7a84b', estimate: '#2fa9a0' } as const

/**
 * Faint full path for orientation plus a solid trail up to the current time,
 * so the scene shows where the target has been rather than the whole future.
 */
export function Trajectory({ replay, kind, time }: { replay: Replay; kind: 'truth' | 'estimate'; time: number }) {
  const samples = kind === 'truth' ? replay.truth : replay.estimates
  const fullPath = useMemo(() => new Float32Array(samples.flatMap((sample) => toScenePosition(sample.state.slice(0, 3) as [number, number, number], replay.world_size_m))), [replay, samples])
  const trail = useMemo(() => new Float32Array(
    trailPositions(samples, time).flatMap((position) => toScenePosition(position, replay.world_size_m)),
  ), [replay, samples, time])
  return <group>
    <line>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[fullPath, 3]} /></bufferGeometry>
      <lineBasicMaterial color={COLORS[kind]} transparent opacity={0.14} />
    </line>
    {trail.length >= 6 && <line>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[trail, 3]} /></bufferGeometry>
      <lineBasicMaterial color={COLORS[kind]} transparent opacity={kind === 'truth' ? 0.85 : 1} />
    </line>}
  </group>
}
