import { describe, expect, it, vi } from 'vitest'
import { loadTypeGpu } from './capability'

describe('loadTypeGpu', () => {
  it('keeps the optional TypeGPU import behind a lazy capability boundary', async () => {
    const importer = vi.fn().mockResolvedValue({ enhancement: 'available' })

    await expect(loadTypeGpu(importer)).resolves.toEqual({ enhancement: 'available' })
    expect(importer).toHaveBeenCalledTimes(1)
  })
})
