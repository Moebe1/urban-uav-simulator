import * as THREE from 'three'
import type { Replay } from '../api'
import { toScenePosition, toSceneVector } from './replay'

export function SensorNodes({ replay }: { replay: Replay }) {
  return <group>{replay.sensor_nodes.map((node) => <SensorNode key={node.sensor_id} node={node} replay={replay} />)}</group>
}

function SensorNode({ node, replay }: { node: Replay['sensor_nodes'][number]; replay: Replay }) {
  const position = toScenePosition(node.position, replay.world_size_m)
  return <group position={position}>
    <mesh position={[0, 2, 0]}><cylinderGeometry args={[0.8, 1.2, 4, 12]} /><meshStandardMaterial color="#d8b98a" /></mesh>
    <mesh position={[0, 4.3, 0]}><sphereGeometry args={[1.1, 16, 12]} /><meshStandardMaterial color="#2fa9a0" emissive="#2fa9a0" emissiveIntensity={0.25} /></mesh>
    {node.coverage.map((coverage) => <Coverage key={coverage.modality} coverage={coverage} />)}
  </group>
}

function Coverage({ coverage }: { coverage: Replay['sensor_nodes'][number]['coverage'][number] }) {
  if (coverage.horizontal_fov_rad === null || coverage.vertical_fov_rad === null) {
    return <mesh rotation={[-Math.PI / 2, 0, 0]}><ringGeometry args={[coverage.range_m - 0.25, coverage.range_m, 48]} /><meshBasicMaterial color="#2fa9a0" transparent opacity={0.24} side={THREE.DoubleSide} /></mesh>
  }
  const azimuth = coverage.camera_boresight_azimuth_rad ?? 0
  const elevation = 0
  const direction = new THREE.Vector3(...toSceneVector([
    Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation),
  ])).normalize()
  const quaternion = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction)
  const radius = Math.tan(coverage.horizontal_fov_rad / 2) * coverage.range_m
  return <mesh position={direction.multiplyScalar(coverage.range_m / 2)} quaternion={quaternion}>
    <coneGeometry args={[radius, coverage.range_m, 28, 1, true]} />
    <meshBasicMaterial color="#2fa9a0" transparent opacity={0.1} side={THREE.DoubleSide} depthWrite={false} />
  </mesh>
}
