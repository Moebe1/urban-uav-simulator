import { useMemo } from 'react'
import * as THREE from 'three'
import { transformCovariance } from './replay'

export function UncertaintyEllipsoid({ covariance, position }: { covariance: number[][] | null; position: [number, number, number] | null }) {
  const transform = useMemo(() => covariance ? ellipsoidTransform(transformCovariance(covariance.slice(0, 3).map((row) => row.slice(0, 3)))) : null, [covariance])
  if (!transform || !position) return null
  return <mesh position={position} quaternion={transform.quaternion} scale={transform.scale}>
    <sphereGeometry args={[1, 24, 16]} />
    <meshBasicMaterial color="#2fa9a0" transparent opacity={0.16} depthWrite={false} />
  </mesh>
}

function ellipsoidTransform(covariance: number[][]) {
  const { values, vectors } = eigenDecomposition(covariance)
  const rotation = new THREE.Matrix4().makeBasis(
    new THREE.Vector3(...vectors[0]), new THREE.Vector3(...vectors[1]), new THREE.Vector3(...vectors[2]),
  )
  return {
    quaternion: new THREE.Quaternion().setFromRotationMatrix(rotation),
    scale: values.map((value) => Math.sqrt(Math.max(value, 0)) * 2) as [number, number, number],
  }
}

export function eigenDecomposition(input: number[][]) {
  const matrix = input.map((row) => [...row])
  const vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  for (let iteration = 0; iteration < 18; iteration += 1) {
    const [row, column] = largestOffDiagonal(matrix)
    if (Math.abs(matrix[row][column]) < 1e-8) break
    const angle = Math.atan2(2 * matrix[row][column], matrix[column][column] - matrix[row][row]) / 2
    // The covariance takes the two-sided similarity Jᵀ M J; the eigenvector basis only accumulates V J.
    rotate(matrix, row, column, angle)
    rotateColumns(vectors, row, column, angle)
  }
  const order = [0, 1, 2].sort((left, right) => matrix[right][right] - matrix[left][left])
  return { values: order.map((index) => matrix[index][index]), vectors: order.map((index) => vectors.map((row) => row[index])) }
}

function largestOffDiagonal(matrix: number[][]): [number, number] {
  let largest: [number, number] = [0, 1]
  for (let row = 0; row < 3; row += 1) for (let column = row + 1; column < 3; column += 1) {
    if (Math.abs(matrix[row][column]) > Math.abs(matrix[largest[0]][largest[1]])) largest = [row, column]
  }
  return largest
}

function rotateColumns(matrix: number[][], row: number, column: number, angle: number) {
  const cosine = Math.cos(angle)
  const sine = Math.sin(angle)
  for (let index = 0; index < 3; index += 1) {
    const left = matrix[index][row]
    const right = matrix[index][column]
    matrix[index][row] = cosine * left - sine * right
    matrix[index][column] = sine * left + cosine * right
  }
}

function rotate(matrix: number[][], row: number, column: number, angle: number) {
  const cosine = Math.cos(angle)
  const sine = Math.sin(angle)
  rotateColumns(matrix, row, column, angle)
  for (let index = 0; index < 3; index += 1) {
    const top = matrix[row][index]
    const bottom = matrix[column][index]
    matrix[row][index] = cosine * top - sine * bottom
    matrix[column][index] = sine * top + cosine * bottom
  }
}
