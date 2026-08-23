import { useEffect, useState } from 'react'

export interface ReplayControlsProps {
  duration: number
  time?: number
  onTimeChange?: (time: number) => void
}

export function ReplayControls({ duration, time: controlledTime, onTimeChange }: ReplayControlsProps) {
  const [internalTime, setInternalTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const time = controlledTime ?? internalTime
  const setTime = (nextTime: number) => {
    const bounded = Math.min(duration, Math.max(0, nextTime))
    if (controlledTime === undefined) setInternalTime(bounded)
    onTimeChange?.(bounded)
  }

  useEffect(() => {
    if (!playing) return
    const interval = window.setInterval(() => {
      setTime(time + speed / 10)
      if (time + speed / 10 >= duration) setPlaying(false)
    }, 100)
    return () => window.clearInterval(interval)
  }, [duration, playing, speed, time])

  // Playing from the end restarts the replay rather than sitting at a stopped duration.
  const togglePlaying = () => {
    if (!playing && time >= duration) setTime(0)
    setPlaying((current) => !current)
  }

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (!['Space', ' ', 'Spacebar'].includes(event.code) && !['Space', ' ', 'Spacebar'].includes(event.key) || ownsSpace(event.target)) return
      event.preventDefault()
      togglePlaying()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  })

  return <section className="replay-controls" aria-label="Replay controls">
    <div className="replay-control-row">
      <button type="button" onClick={togglePlaying} aria-label={playing ? 'Pause replay' : 'Play replay'}>{playing ? 'Pause' : 'Play'}</button>
      <label>Playback speed
        <select aria-label="Playback speed" value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
          {[0.5, 1, 2, 4].map((value) => <option key={value} value={value}>{value}×</option>)}
        </select>
      </label>
      <output className="mono" aria-live="polite">Current time {time.toFixed(1)} s</output>
    </div>
    <input aria-label="Replay time" aria-valuemin={0} aria-valuemax={duration} aria-valuenow={time} type="range" min="0" max={duration} step="0.1" value={time} onChange={(event) => setTime(Number(event.target.value))} />
  </section>
}

// Elements that already act on Space themselves; the global shortcut must not double up.
function ownsSpace(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  return target.isContentEditable || ['BUTTON', 'INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName) || target.getAttribute('role') === 'slider'
}
