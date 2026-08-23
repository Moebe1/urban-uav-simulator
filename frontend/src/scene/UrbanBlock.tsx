import { useMemo } from 'react'
import type { Replay } from '../api'
import { toScenePosition } from './replay'

export function UrbanBlock({ replay }: { replay: Replay }) {
  const buildings = useMemo(() => replay.buildings.map((building) => {
    const center = toScenePosition([(building.x_min + building.x_max) / 2, (building.y_min + building.y_max) / 2, building.height_m / 2], replay.world_size_m)
    return { center, size: [building.x_max - building.x_min, building.height_m, building.y_max - building.y_min] as [number, number, number] }
  }), [replay])

  return <group>
    <mesh position={[0, -0.05, 0]} rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
      <planeGeometry args={[replay.world_size_m[0], replay.world_size_m[1]]} />
      <meshStandardMaterial color="#b8956a" roughness={1} metalness={0} />
    </mesh>
    <gridHelper args={[Math.max(replay.world_size_m[0], replay.world_size_m[1]), 20, '#53605e', '#263238']} />
    {buildings.map(({ center, size }, index) => <mesh key={index} position={center} castShadow receiveShadow>
      <boxGeometry args={size} />
      <meshStandardMaterial color="#3a4746" roughness={0.9} metalness={0.05} />
    </mesh>)}
  </group>
}
