import { useMemo } from 'react'
import type { Replay } from '../api'
import { toScenePosition } from './replay'

export function Trajectory({ replay, kind }: { replay: Replay; kind: 'truth' | 'estimate' }) {
  const samples = kind === 'truth' ? replay.truth : replay.estimates
  const points = useMemo(() => new Float32Array(samples.flatMap((sample) => toScenePosition(sample.state.slice(0, 3) as [number, number, number], replay.world_size_m))), [replay, samples])
  return <line>
    <bufferGeometry><bufferAttribute attach="attributes-position" args={[points, 3]} /></bufferGeometry>
    <lineBasicMaterial color={kind === 'truth' ? '#e7a84b' : '#2fa9a0'} linewidth={kind === 'truth' ? 1 : 2} transparent opacity={kind === 'truth' ? 0.75 : 1} />
  </line>
}
