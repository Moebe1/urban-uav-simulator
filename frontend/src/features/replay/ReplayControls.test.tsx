import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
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
})
