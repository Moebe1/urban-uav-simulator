import { useEffect, useRef, useState } from 'react'
import type { ReplayFrame } from '../replay'
import { type EnhancementResult, type EnhancementStatus, loadPulseOverlay, type PulseOverlayHandle } from './enhancement'

const PULSE_SECONDS = 1.5

const STATUS_LABELS: Record<EnhancementStatus | 'loading', string> = {
  loading: 'Event pulse: starting…',
  active: 'Event pulse: active (TypeGPU)',
  unavailable: 'Event pulse: unavailable on this renderer',
  failed: 'Event pulse: off (setup failed); replay continues normally',
}

export function TypeGpuEventPulse({ frame, load = loadPulseOverlay }: {
  frame: ReplayFrame
  load?: (canvas: HTMLCanvasElement) => Promise<EnhancementResult>
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const overlayRef = useRef<PulseOverlayHandle | null>(null)
  const [status, setStatus] = useState<EnhancementStatus | 'loading'>('loading')

  useEffect(() => {
    let cancelled = false
    const canvas = canvasRef.current
    if (!canvas) return
    load(canvas).then((result) => {
      if (cancelled) {
        result.overlay?.destroy()
        return
      }
      overlayRef.current = result.overlay
      setStatus(result.status)
    })
    return () => {
      cancelled = true
      overlayRef.current?.destroy()
      overlayRef.current = null
    }
  }, [load])

  const association = frame.association
  useEffect(() => {
    const overlay = overlayRef.current
    if (!overlay || status !== 'active') return
    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
    const elapsed = association ? frame.time - association.timestamp : Number.POSITIVE_INFINITY
    const active = association !== null && elapsed >= 0 && elapsed <= PULSE_SECONDS
    overlay.render({
      progress: reducedMotion ? 0.45 : Math.min(Math.max(elapsed / PULSE_SECONDS, 0), 1),
      accepted: association?.accepted ?? false,
      active,
    })
  }, [association, frame.time, status])

  return <div className="event-pulse">
    <canvas ref={canvasRef} width={96} height={96} aria-hidden="true" style={{ display: status === 'active' ? 'block' : 'none' }} />
    <p className="event-pulse-status mono" role="status">{STATUS_LABELS[status]}</p>
  </div>
}
