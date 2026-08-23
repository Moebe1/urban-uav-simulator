import { describe, expect, it, vi } from 'vitest'
import { initializeRenderer, selectInitialMode } from './renderer'

describe('selectInitialMode', () => {
  it('starts in WebGPU only when WebGPU is explicitly available', () => {
    expect(selectInitialMode({ webgpuAvailable: () => true, webgl2Available: () => false })).toBe('webgpu')
  })

  it('starts in WebGL2 when WebGPU is absent but a real WebGL2 context exists', () => {
    expect(selectInitialMode({ webgpuAvailable: () => false, webgl2Available: () => true })).toBe('webgl2')
  })

  it('starts in summary when neither backend is available', () => {
    expect(selectInitialMode({ webgpuAvailable: () => false, webgl2Available: () => false })).toBe('summary')
  })

  it('degrades webgpu to webgl2 and then to summary as each renderer fails', async () => {
    const webgl2Available = vi.fn().mockReturnValue(true)
    const create = vi.fn().mockRejectedValue(new Error('device lost'))

    const initial = selectInitialMode({ webgpuAvailable: () => true, webgl2Available })
    expect(initial).toBe('webgpu')

    const afterGpu = await initializeRenderer(initial, { create, webgl2Available })
    expect(afterGpu).toEqual({ mode: 'webgl2', renderer: null })

    const afterWebgl = await initializeRenderer(afterGpu.mode, { create, webgl2Available })
    expect(afterWebgl).toEqual({ mode: 'summary', renderer: null })
  })
})

describe('initializeRenderer', () => {
  it('keeps WebGPU when the GPU renderer initializes', async () => {
    const create = vi.fn().mockResolvedValue({ renderer: 'gpu' })

    await expect(initializeRenderer('webgpu', { create, webgl2Available: () => true })).resolves.toMatchObject({ mode: 'webgpu', renderer: { renderer: 'gpu' } })
    expect(create).toHaveBeenCalledWith({ forceWebGL: false })
  })

  it('requests a WebGL2 remount after a GPU failure', async () => {
    const create = vi.fn().mockRejectedValueOnce(new Error('device lost'))

    await expect(initializeRenderer('webgpu', { create, webgl2Available: () => true })).resolves.toEqual({ mode: 'webgl2', renderer: null })
    expect(create).toHaveBeenCalledWith({ forceWebGL: false })
  })

  it('initializes a remounted WebGL2 canvas with forceWebGL enabled', async () => {
    const create = vi.fn().mockResolvedValue({ renderer: 'webgl2' })

    await expect(initializeRenderer('webgl2', { create, webgl2Available: () => true })).resolves.toMatchObject({ mode: 'webgl2', renderer: { renderer: 'webgl2' } })
    expect(create).toHaveBeenCalledWith({ forceWebGL: true })
  })

  it('uses the analytical summary when WebGL2 is absent or its renderer fails', async () => {
    const unavailable = vi.fn().mockRejectedValue(new Error('WebGPU unavailable'))
    await expect(initializeRenderer('webgpu', { create: unavailable, webgl2Available: () => false })).resolves.toEqual({ mode: 'summary', renderer: null })
    expect(unavailable).toHaveBeenCalledWith({ forceWebGL: false })

    const failing = vi.fn().mockRejectedValue(new Error('canvas initialization failed'))
    await expect(initializeRenderer('webgl2', { create: failing, webgl2Available: () => true })).resolves.toEqual({ mode: 'summary', renderer: null })
  })
})
