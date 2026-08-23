export function CameraModeControls({ follow, onToggleFollow, onReset, showCoverage, onToggleCoverage }: {
  follow: boolean
  onToggleFollow: () => void
  onReset: () => void
  showCoverage: boolean
  onToggleCoverage: () => void
}) {
  return <div className="camera-controls" role="group" aria-label="Scene controls">
    <button type="button" aria-pressed={follow} onClick={onToggleFollow}>Follow target</button>
    <button type="button" onClick={onReset}>Reset view</button>
    <button type="button" aria-pressed={showCoverage} onClick={onToggleCoverage}>Sensor coverage</button>
  </div>
}
