import { describe, expect, it } from 'vitest'
import { eigenDecomposition } from './UncertaintyEllipsoid'

// diag(9, 1, 4) rotated 45 degrees about z: principal axis is (1, 1, 0) / sqrt(2).
const rotated = [[5, 4, 0], [4, 5, 0], [0, 0, 4]]

function dot(left: number[], right: number[]): number {
  return left.reduce((sum, value, index) => sum + value * right[index], 0)
}

describe('eigenDecomposition', () => {
  it('recovers the rotated principal direction of a correlated covariance', () => {
    const { values, vectors } = eigenDecomposition(rotated)

    expect(values[0]).toBeCloseTo(9, 6)
    expect(values[1]).toBeCloseTo(4, 6)
    expect(values[2]).toBeCloseTo(1, 6)
    expect(Math.abs(dot(vectors[0], [Math.SQRT1_2, Math.SQRT1_2, 0]))).toBeCloseTo(1, 6)
    expect(Math.abs(dot(vectors[1], [0, 0, 1]))).toBeCloseTo(1, 6)
  })

  it('returns finite nonnegative values and an orthonormal basis', () => {
    const { values, vectors } = eigenDecomposition(rotated)

    for (const value of values) {
      expect(Number.isFinite(value)).toBe(true)
      expect(value).toBeGreaterThanOrEqual(0)
    }
    for (let row = 0; row < 3; row += 1) for (let column = 0; column < 3; column += 1) {
      expect(dot(vectors[row], vectors[column])).toBeCloseTo(row === column ? 1 : 0, 6)
    }
  })
})
