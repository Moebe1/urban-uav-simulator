import { describe, expect, it, vi } from 'vitest'
import { loadPulseOverlay } from './enhancement'

const canvas = {} as HTMLCanvasElement

describe('loadPulseOverlay', () => {
  it('does not import TypeGPU when WebGPU is unavailable', async () => {
    const importer = vi.fn()
    const result = await loadPulseOverlay(canvas, { hasWebGpu: false, importer })

    expect(result.status).toBe('unavailable')
    expect(result.overlay).toBeNull()
    expect(importer).not.toHaveBeenCalled()
  })

  it('reports failed and keeps the scene alive when the module or pipeline setup throws', async () => {
    const importer = vi.fn().mockRejectedValue(new Error('shader compilation failed'))
    const result = await loadPulseOverlay(canvas, { hasWebGpu: true, importer })

    expect(result.status).toBe('failed')
    expect(result.overlay).toBeNull()
  })

  it('reports unavailable when the device cannot be acquired', async () => {
    const importer = vi.fn().mockResolvedValue({ createPulseOverlay: async () => null })
    const result = await loadPulseOverlay(canvas, { hasWebGpu: true, importer })

    expect(result.status).toBe('unavailable')
    expect(result.overlay).toBeNull()
  })

  it('returns an active overlay from a successful setup', async () => {
    const overlay = { render: vi.fn(), destroy: vi.fn() }
    const importer = vi.fn().mockResolvedValue({ createPulseOverlay: async () => overlay })
    const result = await loadPulseOverlay(canvas, { hasWebGpu: true, importer })

    expect(result.status).toBe('active')
    expect(result.overlay).toBe(overlay)
  })
})
