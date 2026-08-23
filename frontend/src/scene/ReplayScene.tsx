import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Component, type ErrorInfo, type ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import type { Replay } from '../api'
import { createThreeRenderer, initializeRenderer, type RendererMode, webgl2Available } from './renderer'
import { type ReplayFrame, toScenePosition, toSceneVector } from './replay'
import { SensorNodes } from './SensorNode'
import { Trajectory } from './Trajectory'
import { UncertaintyEllipsoid } from './UncertaintyEllipsoid'
import { UrbanBlock } from './UrbanBlock'

export function ReplayScene({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const [mode, setMode] = useState<RendererMode>('webgpu')
  const [selection, setSelection] = useState<string | null>(null)
  const advance = useCallback((failedMode: RendererMode, canvas: HTMLCanvasElement | null) => {
    setMode((current) => {
      if (current !== failedMode) return current
      return failedMode === 'webgpu' && canvas && webgl2Available(canvas) ? 'webgl2' : 'summary'
    })
  }, [])

  if (mode === 'summary') return <ReplaySummary replay={replay} frame={frame} />
  return <div className="replay-scene" aria-label={`Three-dimensional replay using ${mode === 'webgpu' ? 'WebGPU' : 'WebGL 2'}`}>
    <RendererBoundary resetKey={mode} onFailure={(canvas) => advance(mode, canvas)}>
      <SceneCanvas key={mode} mode={mode} replay={replay} frame={frame} onRendererFailure={(canvas) => advance(mode, canvas)} onSelect={setSelection} />
    </RendererBoundary>
    <div className="scene-status mono">Renderer: {mode === 'webgpu' ? 'WebGPU' : 'WebGL 2'}</div>
    {selection && <p className="selection-tooltip" role="status">Selected: {selection}</p>}
  </div>
}

export function ReplaySummary({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const truth = frame.truthPosition?.map((value) => value.toFixed(1)).join(', ') ?? 'not sampled'
  const estimate = frame.estimatePosition?.map((value) => value.toFixed(1)).join(', ') ?? 'not available'
  return <section className="replay-summary" aria-label="Two-dimensional replay summary">
    <p className="eyebrow">Rendering fallback</p>
    <h2>Replay summary</h2>
    <dl>
      <div><dt>Time</dt><dd className="mono">{frame.time.toFixed(1)} s / {replay.duration_s.toFixed(1)} s</dd></div>
      <div><dt>Truth, evaluation only</dt><dd className="mono">{truth} ENU m</dd></div>
      <div><dt>Estimate</dt><dd className="mono">{estimate} ENU m</dd></div>
      <div><dt>Last association</dt><dd>{frame.association ? `${frame.association.modality}: ${frame.association.reason}` : 'No observation yet'}</dd></div>
    </dl>
    <p>The 3D canvas is unavailable. Timeline controls and analytical views remain available.</p>
  </section>
}

function SceneCanvas({ mode, replay, frame, onRendererFailure, onSelect }: {
  mode: Exclude<RendererMode, 'summary'>
  replay: Replay
  frame: ReplayFrame
  onRendererFailure: (canvas: HTMLCanvasElement | null) => void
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
        webgl2Available: () => webgl2Available(canvas.current!),
      })
      if (result.renderer) return result.renderer as never
      onRendererFailure(canvas.current)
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

class RendererBoundary extends Component<{ children: ReactNode; resetKey: string; onFailure: (canvas: HTMLCanvasElement | null) => void }, { failed: boolean; resetKey: string }> {
  state = { failed: false, resetKey: this.props.resetKey }

  static getDerivedStateFromError() { return { failed: true } }

  static getDerivedStateFromProps(props: { resetKey: string }, state: { failed: boolean; resetKey: string }) {
    return props.resetKey === state.resetKey ? null : { failed: false, resetKey: props.resetKey }
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) { this.props.onFailure(null) }

  render() { return this.state.failed ? <div className="scene-failure">Changing renderer…</div> : this.props.children }
}
