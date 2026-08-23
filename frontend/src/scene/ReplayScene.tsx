import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Component, type ErrorInfo, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import type { Replay } from '../api'
import { CameraModeControls } from './CameraModeControls'
import { OperatorPanel, SceneLegend } from './OperatorPanel'
import { createThreeRenderer, initializeRenderer, type RendererMode, selectInitialMode, webgl2Available } from './renderer'
import { type ReplayFrame, type ScenePosition, toScenePosition, toSceneVector } from './replay'
import { TypeGpuEventPulse } from './typegpu/TypeGpuEventPulse'
import { ReplaySummary } from './ReplaySummary'
import { SensorNodes } from './SensorNode'
import { Trajectory } from './Trajectory'
import { UncertaintyEllipsoid } from './UncertaintyEllipsoid'
import { UrbanBlock } from './UrbanBlock'

export function ReplayScene({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  const [mode, setMode] = useState<RendererMode>(selectInitialMode)
  const [selection, setSelection] = useState<string | null>(null)
  const [follow, setFollow] = useState(false)
  const [showCoverage, setShowCoverage] = useState(false)
  const [resetSignal, setResetSignal] = useState(0)
  const advance = useCallback((failedMode: RendererMode) => {
    setMode((current) => {
      if (current !== failedMode) return current
      return failedMode === 'webgpu' && webgl2Available() ? 'webgl2' : 'summary'
    })
  }, [])

  if (mode === 'summary') return <ReplaySummary replay={replay} frame={frame} />
  const label = mode === 'webgpu' ? 'WebGPU' : 'WebGL 2'
  const target = frame.estimatePosition ?? frame.truthPosition
  const followTarget = follow && target ? toScenePosition(target, replay.world_size_m) : null
  return <section className="replay-scene" aria-label={`Three-dimensional replay using ${label}`}>
    <RendererBoundary resetKey={mode} onFailure={() => advance(mode)}>
      <SceneCanvas key={mode} mode={mode} replay={replay} frame={frame} onRendererFailure={() => advance(mode)} onSelect={setSelection} followTarget={followTarget} resetSignal={resetSignal} showCoverage={showCoverage} />
    </RendererBoundary>
    <div className="scene-scan" style={{ left: `${(frame.time / Math.max(replay.duration_s, 1e-6)) * 100}%` }} aria-hidden="true" />
    <div className="scene-status mono">Renderer: {label}</div>
    <CameraModeControls follow={follow} onToggleFollow={() => setFollow((current) => !current)} onReset={() => { setFollow(false); setResetSignal((current) => current + 1) }} showCoverage={showCoverage} onToggleCoverage={() => setShowCoverage((current) => !current)} />
    {selection && <p className="selection-tooltip" role="status">Selected: {selection}</p>}
    {mode === 'webgpu' && <TypeGpuEventPulse frame={frame} />}
    <SceneLegend />
    <OperatorPanel replay={replay} frame={frame} />
  </section>
}

function SceneCanvas({ mode, replay, frame, onRendererFailure, onSelect, followTarget, resetSignal, showCoverage }: {
  mode: Exclude<RendererMode, 'summary'>
  replay: Replay
  frame: ReplayFrame
  onRendererFailure: () => void
  onSelect: (selection: string) => void
  followTarget: ScenePosition | null
  resetSignal: number
  showCoverage: boolean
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
    <OrbitCamera followTarget={followTarget} resetSignal={resetSignal} />
    <UrbanBlock replay={replay} />
    <SensorNodes replay={replay} showCoverage={showCoverage} />
    <Trajectory replay={replay} kind="truth" time={frame.time} />
    <Trajectory replay={replay} kind="estimate" time={frame.time} />
    <CurrentMarkers replay={replay} frame={frame} onSelect={onSelect} />
    <ErrorLink replay={replay} frame={frame} />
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
    {truth && <MarkerLabel text="UAV (truth)" color="#e7a84b" position={[truth[0], truth[1] + 7, truth[2]]} />}
    {estimate && <mesh position={estimate} onPointerOver={() => onSelect(`EKF estimate${frame.confirmed ? ', confirmed' : ''}`)}><octahedronGeometry args={[2.2, 0]} /><meshStandardMaterial color="#2fa9a0" emissive="#2fa9a0" emissiveIntensity={0.45} /></mesh>}
    {estimate && <MarkerLabel text="Track estimate" color="#2fa9a0" position={[estimate[0], estimate[1] - 7, estimate[2]]} />}
  </group>
}

// The rose link makes the current truth-to-estimate divergence visible in the scene itself.
function ErrorLink({ replay, frame }: { replay: Replay; frame: ReplayFrame }) {
  if (!frame.truthPosition || !frame.estimatePosition) return null
  const truth = toScenePosition(frame.truthPosition, replay.world_size_m)
  const estimate = toScenePosition(frame.estimatePosition, replay.world_size_m)
  return <line>
    <bufferGeometry><bufferAttribute attach="attributes-position" args={[new Float32Array([...truth, ...estimate]), 3]} /></bufferGeometry>
    <lineBasicMaterial color="#e0685c" transparent opacity={0.9} />
  </line>
}

function MarkerLabel({ text, color, position }: { text: string; color: string; position: [number, number, number] }) {
  const texture = useMemo(() => {
    const canvas = document.createElement('canvas')
    canvas.width = 256
    canvas.height = 48
    const context = canvas.getContext('2d')
    if (context) {
      context.font = '600 26px "Archivo", sans-serif'
      context.fillStyle = color
      context.textAlign = 'center'
      context.textBaseline = 'middle'
      context.fillText(text, 128, 24)
    }
    return new THREE.CanvasTexture(canvas)
  }, [color, text])
  return <sprite position={position} scale={[30, 5.6, 1]}>
    <spriteMaterial map={texture} transparent depthTest={false} />
  </sprite>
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

const DEFAULT_ORBIT = { theta: Math.PI / 4, phi: Math.PI / 3.3, radius: 250 }

function OrbitCamera({ followTarget, resetSignal }: { followTarget: ScenePosition | null; resetSignal: number }) {
  const { camera, gl } = useThree()
  const state = useRef({ ...DEFAULT_ORBIT, dragging: false, x: 0, y: 0 })
  const follow = useRef(followTarget)
  follow.current = followTarget
  useEffect(() => {
    state.current = { ...state.current, ...DEFAULT_ORBIT }
  }, [resetSignal])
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
    const center = follow.current ?? [0, 20, 0]
    const distance = follow.current ? Math.min(radius, 120) : radius
    camera.position.set(
      center[0] + distance * Math.sin(phi) * Math.cos(theta),
      center[1] + distance * Math.cos(phi),
      center[2] + distance * Math.sin(phi) * Math.sin(theta),
    )
    camera.lookAt(center[0], center[1], center[2])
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
