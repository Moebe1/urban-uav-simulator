import { describe, expect, it } from 'vitest'
import { usesCoverageRing } from './SensorNode'

describe('usesCoverageRing', () => {
  it('keeps 360-degree acoustic coverage omnidirectional', () => {
    expect(usesCoverageRing(2 * Math.PI)).toBe(true)
    expect(usesCoverageRing(null)).toBe(true)
    expect(usesCoverageRing(Math.PI / 2)).toBe(false)
  })
})
