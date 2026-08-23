import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { ReplayControls } from './ReplayControls'

describe('ReplayControls', () => {
  it('supports keyboard playback and exposes the current time', async () => {
    const user = userEvent.setup()
    render(<ReplayControls duration={10} />)

    await user.keyboard('{Space}')

    expect(screen.getByRole('button', { name: /pause replay/i })).toBeVisible()
    expect(screen.getByRole('slider', { name: /replay time/i })).toHaveAttribute('aria-valuemax', '10')
    expect(screen.getByText(/current time 0\.0 s/i)).toBeVisible()
  })

  it('does not toggle playback while an input or timeline slider has focus', async () => {
    const user = userEvent.setup()
    render(<ReplayControls duration={10} />)

    await user.click(screen.getByLabelText(/playback speed/i))
    await user.keyboard('{Space}')
    expect(screen.getByRole('button', { name: /play replay/i })).toBeVisible()

    await user.click(screen.getByRole('slider', { name: /replay time/i }))
    await user.keyboard('{Space}')
    expect(screen.getByRole('button', { name: /play replay/i })).toBeVisible()
  })

  it('does not double toggle when the play button itself has focus', async () => {
    const user = userEvent.setup()
    render(<ReplayControls duration={10} />)

    await user.click(screen.getByRole('button', { name: /play replay/i }))
    await user.keyboard('{Space}')

    expect(screen.getByRole('button', { name: /pause replay/i })).toBeVisible()
  })

  it('restarts from zero when play is pressed at the end of the replay', async () => {
    const user = userEvent.setup()
    const onTimeChange = vi.fn()
    render(<ReplayControls duration={10} time={10} onTimeChange={onTimeChange} />)

    await user.click(screen.getByRole('button', { name: /play replay/i }))

    expect(onTimeChange).toHaveBeenCalledWith(0)
    expect(screen.getByRole('button', { name: /pause replay/i })).toBeVisible()
  })
})
