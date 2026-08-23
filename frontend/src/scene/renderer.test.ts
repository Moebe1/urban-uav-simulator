import { describe, expect, it, vi } from 'vitest'
import { initializeRenderer } from './renderer'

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
