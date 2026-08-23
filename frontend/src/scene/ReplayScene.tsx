import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Component, type ErrorInfo, type ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import type { Replay } from '../api'
import { createThreeRenderer, initializeRenderer, type RendererMode, selectInitialMode, webgl2Available } from './renderer'
import { type ReplayFrame, toScenePosition, toSceneVector } from './replay'
import { ReplaySummary } from './ReplaySummary'
import { SensorNodes } from './SensorNode'
import { Trajectory } from './Trajectory'
import { UncertaintyEllipsoid } from './UncertaintyEllipsoid'
import { UrbanBlock } from './UrbanBlock'

export function ReplayScene({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const [mode, setMode] = useState<RendererMode>(selectInitialMode)
  const [selection, setSelection] = useState<string | null>(null)
  const advance = useCallback((failedMode: RendererMode) => {
    setMode((current) => {
      if (current !== failedMode) return current
      return failedMode === 'webgpu' && webgl2Available() ? 'webgl2' : 'summary'
    })
  }, [])

  if (mode === 'summary') return <ReplaySummary replay={replay} frame={frame} />
  const label = mode === 'webgpu' ? 'WebGPU' : 'WebGL 2'
  return <section className="replay-scene" aria-label={`Three-dimensional replay using ${label}`}>
    <RendererBoundary resetKey={mode} onFailure={() => advance(mode)}>
      <SceneCanvas key={mode} mode={mode} replay={replay} frame={frame} onRendererFailure={() => advance(mode)} onSelect={setSelection} />
    </RendererBoundary>
    <div className="scene-scan" style={{ left: `${(frame.time / Math.max(replay.duration_s, 1e-6)) * 100}%` }} aria-hidden="true" />
    <div className="scene-status mono">Renderer: {label}</div>
    {selection && <p className="selection-tooltip" role="status">Selected: {selection}</p>}
    <SceneCaption replay={replay} frame={frame} />
  </section>
}

function SceneCaption({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const truth = frame.truthPosition?.map((value) => value.toFixed(1)).join(', ') ?? 'not sampled'
  const estimate = frame.estimatePosition?.map((value) => value.toFixed(1)).join(', ') ?? 'no track yet'
  const association = frame.association ? `${frame.association.modality}: ${frame.association.reason}` : 'no observation yet'
  return <p className="scene-caption mono">
    {frame.time.toFixed(1)} s / {replay.duration_s.toFixed(1)} s · truth {truth} ENU m · estimate {estimate} ENU m · last association {association}
  </p>
}

function SceneCanvas({ mode, replay, frame, onRendererFailure, onSelect }: {
  mode: Exclude<RendererMode, 'summary'>
  replay: Replay
  frame: ReplayFrame
  onRendererFailure: () => void
  onSelect: (selection: string) => void
}) {
  const canvas = useRef<HTMLCanvasElement | null>(null)
  return <Canvas
    camera={{ fov: 46, near: 0.1, far: 1200, position: [165, 145, 165] }}
    dpr={[1, 1.5]}
    shadows
    gl={async (defaults) => {
      canvas.current = defaults.canvas as HTMLCanvasElement
      const result = await initializeRenderer(mode, {
        create: (options) => createThreeRenderer(canvas.current!, options),
        webgl2Available,
      })
      if (result.renderer) return result.renderer as never
      onRendererFailure()
      throw new Error('Replay renderer initialization failed')
    }}
  >
    <color attach="background" args={['#151b1e']} />
    <ambientLight intensity={0.65} />
    <directionalLight position={[80, 170, 100]} intensity={1.6} castShadow />
    <OrbitCamera />
    <UrbanBlock replay={replay} />
    <SensorNodes replay={replay} />
    <Trajectory replay={replay} kind="truth" />
    <Trajectory replay={replay} kind="estimate" />
    <CurrentMarkers replay={replay} frame={frame} onSelect={onSelect} />
    <ObservationRay replay={replay} frame={frame} />
    <UncertaintyEllipsoid covariance={frame.estimateCovariance} position={frame.estimatePosition ? toScenePosition(frame.estimatePosition, replay.world_size_m) : null} />
    <Compass worldSize={replay.world_size_m} />
  </Canvas>
}

function CurrentMarkers({ replay, frame, onSelect }: { replay: Replay; frame: ReplayFrame; onSelect: (selection: string) => void }) {
  const truth = frame.truthPosition ? toScenePosition(frame.truthPosition, replay.world_size_m) : null
  const estimate = frame.estimatePosition ? toScenePosition(frame.estimatePosition, replay.world_size_m) : null
  return <group>
    {truth && <mesh position={truth} onPointerOver={() => onSelect('Truth trajectory - evaluation only')}><sphereGeometry args={[1.8, 18, 14]} /><meshStandardMaterial color="#e7a84b" emissive="#e7a84b" emissiveIntensity={0.35} /></mesh>}
    {estimate && <mesh position={estimate} onPointerOver={() => onSelect(`EKF estimate${frame.confirmed ? ', confirmed' : ''}`)}><octahedronGeometry args={[2.2, 0]} /><meshStandardMaterial color="#2fa9a0" emissive="#2fa9a0" emissiveIntensity={0.45} /></mesh>}
  </group>
}

function ObservationRay({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const observation = frame.observation
  if (!observation || observation.modality === 'lidar') return null
  const node = replay.sensor_nodes.find((item) => item.sensor_id === observation.sensor_id)
  if (!node || observation.measurement.length < 2) return null
  const start = toScenePosition(node.position, replay.world_size_m)
  const [azimuth, elevation] = observation.measurement
  const direction = new THREE.Vector3(...toSceneVector([
    Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation),
  ])).normalize()
  const range = node.coverage.find((coverage) => coverage.modality === observation.modality)?.range_m ?? 30
  const end = new THREE.Vector3(...start).addScaledVector(direction, range)
  return <line><bufferGeometry><bufferAttribute attach="attributes-position" args={[new Float32Array([...start, ...end.toArray()]), 3]} /></bufferGeometry><lineBasicMaterial color="#d8b98a" transparent opacity={0.7} /></line>
}

function Compass({ worldSize }: { worldSize: Replay['world_size_m'] }) {
  const offset: [number, number, number] = [-worldSize[0] / 2 + 12, 0.1, -worldSize[1] / 2 + 12]
  return <group position={offset}>
    <arrowHelper args={[new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 8, 0xe7a84b]} />
    <arrowHelper args={[new THREE.Vector3(0, 0, -1), new THREE.Vector3(), 8, 0x2fa9a0]} />
  </group>
}

function OrbitCamera() {
  const { camera, gl } = useThree()
  const state = useRef({ theta: Math.PI / 4, phi: Math.PI / 3.3, radius: 250, dragging: false, x: 0, y: 0 })
  useEffect(() => {
    const element = gl.domElement
    const pointerDown = (event: PointerEvent) => { state.current = { ...state.current, dragging: true, x: event.clientX, y: event.clientY }; element.setPointerCapture(event.pointerId) }
    const pointerMove = (event: PointerEvent) => {
      if (!state.current.dragging) return
      state.current.theta -= (event.clientX - state.current.x) * 0.01
      state.current.phi = Math.min(Math.PI / 2 - 0.1, Math.max(0.2, state.current.phi + (event.clientY - state.current.y) * 0.01))
      state.current.x = event.clientX
      state.current.y = event.clientY
    }
    const pointerUp = () => { state.current.dragging = false }
    const wheel = (event: WheelEvent) => { event.preventDefault(); state.current.radius = Math.min(550, Math.max(70, state.current.radius + event.deltaY * 0.2)) }
    element.addEventListener('pointerdown', pointerDown)
    element.addEventListener('pointermove', pointerMove)
    element.addEventListener('pointerup', pointerUp)
    element.addEventListener('wheel', wheel, { passive: false })
    return () => { element.removeEventListener('pointerdown', pointerDown); element.removeEventListener('pointermove', pointerMove); element.removeEventListener('pointerup', pointerUp); element.removeEventListener('wheel', wheel) }
  }, [gl])
  useFrame(() => {
    const { theta, phi, radius } = state.current
    camera.position.set(radius * Math.sin(phi) * Math.cos(theta), radius * Math.cos(phi), radius * Math.sin(phi) * Math.sin(theta))
    camera.lookAt(0, 20, 0)
  })
  return null
}

class RendererBoundary extends Component<{ children: ReactNode; resetKey: string; onFailure: () => void }, { failed: boolean; resetKey: string }> {
  state = { failed: false, resetKey: this.props.resetKey }

  static getDerivedStateFromError() { return { failed: true } }

  static getDerivedStateFromProps(props: { resetKey: string }, state: { failed: boolean; resetKey: string }) {
    return props.resetKey === state.resetKey ? null : { failed: false, resetKey: props.resetKey }
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) { this.props.onFailure() }

  render() { return this.state.failed ? <div className="scene-failure">Changing renderer…</div> : this.props.children }
}
