import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { CameraModeControls } from './CameraModeControls'

describe('CameraModeControls', () => {
  it('exposes keyboard-operable follow and reset controls', async () => {
    const onToggleFollow = vi.fn()
    const onReset = vi.fn()
    const onToggleCoverage = vi.fn()
    render(<CameraModeControls follow={false} onToggleFollow={onToggleFollow} onReset={onReset} showCoverage={false} onToggleCoverage={onToggleCoverage} />)

    const follow = screen.getByRole('button', { name: /follow target/i })
    expect(follow).toHaveAttribute('aria-pressed', 'false')
    follow.focus()
    await userEvent.keyboard('{Enter}')
    expect(onToggleFollow).toHaveBeenCalled()

    await userEvent.click(screen.getByRole('button', { name: /reset view/i }))
    expect(onReset).toHaveBeenCalled()

    const coverage = screen.getByRole('button', { name: /sensor coverage/i })
    expect(coverage).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(coverage)
    expect(onToggleCoverage).toHaveBeenCalled()
  })

  it('marks follow mode as active when enabled', () => {
    render(<CameraModeControls follow onToggleFollow={() => {}} onReset={() => {}} showCoverage onToggleCoverage={() => {}} />)
    expect(screen.getByRole('button', { name: /follow target/i })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: /sensor coverage/i })).toHaveAttribute('aria-pressed', 'true')
  })
})
