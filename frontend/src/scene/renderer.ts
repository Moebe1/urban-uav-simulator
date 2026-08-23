export type RendererMode = 'webgpu' | 'webgl2' | 'summary'

export interface RendererOptions { forceWebGL: boolean }
export type RendererFactory<T> = (options: RendererOptions) => Promise<T>

export async function initializeRenderer<T>(mode: RendererMode, dependencies: {
  create: RendererFactory<T>
  webgl2Available: () => boolean
}): Promise<{ mode: RendererMode; renderer: T | null }> {
  if (mode === 'summary') return { mode, renderer: null }
  if (mode === 'webgl2' && !dependencies.webgl2Available()) return { mode: 'summary', renderer: null }
  try {
    return { mode, renderer: await dependencies.create({ forceWebGL: mode === 'webgl2' }) }
  } catch {
    return { mode: mode === 'webgpu' && dependencies.webgl2Available() ? 'webgl2' : 'summary', renderer: null }
  }
}

export function selectInitialMode(dependencies: {
  webgpuAvailable: () => boolean
  webgl2Available: () => boolean
} = { webgpuAvailable, webgl2Available }): RendererMode {
  if (dependencies.webgpuAvailable()) return 'webgpu'
  return dependencies.webgl2Available() ? 'webgl2' : 'summary'
}

export function webgpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator
}

// Probes a throwaway canvas: a canvas that already failed to take a WebGPU context cannot be reused.
export function webgl2Available(): boolean {
  return document.createElement('canvas').getContext('webgl2') !== null
}

export async function createThreeRenderer(canvas: HTMLCanvasElement, options: RendererOptions) {
  const { WebGPURenderer } = await import('three/webgpu')
  const renderer = new WebGPURenderer({ antialias: true, canvas, forceWebGL: options.forceWebGL })
  await renderer.init()
  return renderer
}
