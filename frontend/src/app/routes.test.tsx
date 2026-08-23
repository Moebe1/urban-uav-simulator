import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { Navigation } from './routes'

describe('Navigation', () => {
  it('preserves the selected campaign across every result view', () => {
    render(<MemoryRouter><Navigation jobId="job-42" /></MemoryRouter>)

    expect(screen.getByRole('link', { name: 'Overview' })).toHaveAttribute('href', '/?job=job-42')
    expect(screen.getByRole('link', { name: 'Replay' })).toHaveAttribute('href', '/replay?job=job-42')
    expect(screen.getByRole('link', { name: 'Analytics' })).toHaveAttribute('href', '/analytics?job=job-42')
    expect(screen.getByRole('link', { name: 'Sensor impact' })).toHaveAttribute('href', '/ablations?job=job-42')
  })
})
