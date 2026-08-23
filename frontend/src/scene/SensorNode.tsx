import * as THREE from 'three'
import type { Replay } from '../api'
import { toScenePosition, toSceneVector } from './replay'

export function SensorNodes({ replay, showCoverage = true }: { replay: Replay; showCoverage?: boolean }) {
  return <group>{replay.sensor_nodes.map((node) => <SensorNode key={node.sensor_id} node={node} replay={replay} showCoverage={showCoverage} />)}</group>
}

function SensorNode({ node, replay, showCoverage }: { node: Replay['sensor_nodes'][number]; replay: Replay; showCoverage: boolean }) {
  const position = toScenePosition(node.position, replay.world_size_m)
  return <group position={position}>
    <mesh position={[0, 2, 0]}><cylinderGeometry args={[0.8, 1.2, 4, 12]} /><meshStandardMaterial color="#d8b98a" /></mesh>
    <mesh position={[0, 4.3, 0]}><sphereGeometry args={[1.1, 16, 12]} /><meshStandardMaterial color="#2fa9a0" emissive="#2fa9a0" emissiveIntensity={0.25} /></mesh>
    {showCoverage && node.coverage.map((coverage) => <Coverage key={coverage.modality} coverage={coverage} />)}
  </group>
}

function Coverage({ coverage }: { coverage: Replay['sensor_nodes'][number]['coverage'][number] }) {
  const { horizontal_fov_rad: horizontal, vertical_fov_rad: vertical, range_m: range } = coverage
  if (usesCoverageRing(horizontal)) {
    return <mesh rotation={[-Math.PI / 2, 0, 0]}><ringGeometry args={[range - 0.25, range, 48]} /><meshBasicMaterial color="#2fa9a0" transparent opacity={0.24} side={THREE.DoubleSide} /></mesh>
  }
  const azimuth = coverage.camera_boresight_azimuth_rad ?? 0
  const elevation = 0
  const direction = new THREE.Vector3(...toSceneVector([
    Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation),
  ])).normalize()
  // coneGeometry has its apex at local +y, so the apex sits at the sensor when local +y maps to -direction.
  // Local x is the horizontal spread axis and local z the vertical one, so the far footprint can be elliptical.
  const up = new THREE.Vector3(0, 1, 0)
  const axisY = direction.clone().negate()
  const axisX = new THREE.Vector3().crossVectors(up, direction).normalize()
  const axisZ = new THREE.Vector3().crossVectors(axisX, axisY)
  const quaternion = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(axisX, axisY, axisZ))
  const halfWidth = Math.tan((horizontal ?? vertical!) / 2) * range
  const halfHeight = Math.tan((vertical ?? horizontal!) / 2) * range
  return <mesh position={direction.multiplyScalar(range / 2)} quaternion={quaternion} scale={[1, 1, halfHeight / halfWidth]}>
    <coneGeometry args={[halfWidth, range, 28, 1, true]} />
    <meshBasicMaterial color="#2fa9a0" transparent opacity={0.1} side={THREE.DoubleSide} depthWrite={false} />
  </mesh>
}

export function usesCoverageRing(horizontalFovRad: number | null): boolean {
  return horizontalFovRad === null || horizontalFovRad >= 2 * Math.PI - 1e-6
}
