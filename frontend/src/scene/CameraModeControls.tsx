export function CameraModeControls({ follow, onToggleFollow, onReset }: {
  follow: boolean
  onToggleFollow: () => void
  onReset: () => void
}) {
  return <div className="camera-controls" role="group" aria-label="Camera controls">
    <button type="button" aria-pressed={follow} onClick={onToggleFollow}>Follow target</button>
    <button type="button" onClick={onReset}>Reset view</button>
  </div>
}
