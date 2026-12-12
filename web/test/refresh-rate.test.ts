import { describe, expect, it } from 'vitest'

import { halfRefreshTarget } from '../src/refresh-rate'

describe('halfRefreshTarget', () => {
  it('targets 60 fps from a 120 Hz cadence', () => {
    const deltas = Array.from({ length: 20 }, () => 1000 / 120)
    expect(halfRefreshTarget(deltas)).toBeCloseTo(1000 / 60, 6)
  })

  it('targets 30 fps from a 60 Hz cadence', () => {
    const deltas = Array.from({ length: 20 }, () => 1000 / 60)
    expect(halfRefreshTarget(deltas)).toBeCloseTo(1000 / 30, 6)
  })

  it('targets 72 fps from a 144 Hz cadence', () => {
    const deltas = Array.from({ length: 20 }, () => 1000 / 144)
    expect(halfRefreshTarget(deltas)).toBeCloseTo(1000 / 72, 6)
  })

  it('ignores stalls and returns a sane default for no samples', () => {
    expect(halfRefreshTarget([])).toBeCloseTo(1000 / 60, 6)
    expect(
      halfRefreshTarget([1000 / 120, 900, 1000 / 120, 1000 / 120, 1000 / 120]),
    ).toBeCloseTo(1000 / 60, 6)
  })

  it('clamps the result to a sane range', () => {
    expect(halfRefreshTarget([2, 2, 2])).toBe(1000 / 240)
    expect(halfRefreshTarget([90, 90, 90])).toBe(1000 / 20)
  })
})
