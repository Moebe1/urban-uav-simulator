export interface PulseState {
  progress: number
  accepted: boolean
  active: boolean
}

export interface PulseOverlayHandle {
  render(state: PulseState): void
  destroy(): void
}

export type EnhancementStatus = 'active' | 'unavailable' | 'failed'

export interface EnhancementResult {
  status: EnhancementStatus
  overlay: PulseOverlayHandle | null
}

interface PulseModule {
  createPulseOverlay(canvas: HTMLCanvasElement): Promise<PulseOverlayHandle | null>
}

export type PulseImporter = () => Promise<PulseModule>

const importPulseModule: PulseImporter = () => import('./pulseOverlay')

export async function loadPulseOverlay(
  canvas: HTMLCanvasElement,
  options: { hasWebGpu?: boolean; importer?: PulseImporter } = {},
): Promise<EnhancementResult> {
  const hasWebGpu = options.hasWebGpu ?? 'gpu' in navigator
  if (!hasWebGpu) return { status: 'unavailable', overlay: null }
  try {
    const module = await (options.importer ?? importPulseModule)()
    const overlay = await module.createPulseOverlay(canvas)
    return overlay ? { status: 'active', overlay } : { status: 'unavailable', overlay: null }
  } catch {
    return { status: 'failed', overlay: null }
  }
}
