import { describe, expect, it } from 'vitest'

import { coverScale } from '../src/layout'

describe('coverScale', () => {
  it('matches the viewer exactly when the source has the same aspect', () => {
    expect(coverScale(3000, 2000, 1200, 800)).toBeCloseTo(0.4, 12)
  })

  it('crops a portrait source vertically into a landscape viewer', () => {
    // 2000 x 3000 at 0.6 is 1200 x 1800: 500 source px are cropped off each end.
    expect(coverScale(2000, 3000, 1200, 800)).toBeCloseTo(0.6, 12)
  })

  it('crops a landscape source horizontally into a portrait viewer', () => {
    // 3000 x 2000 at 0.5 is 1500 x 1000: a 600 x 1000 viewer keeps the centre half.
    expect(coverScale(3000, 2000, 600, 1000)).toBeCloseTo(0.5, 12)
  })

  it('always covers both axes', () => {
    for (const [sw, sh, vw, vh] of [
      [3000, 2000, 411, 706],
      [2000, 3000, 1800, 1130],
      [1920, 1080, 3024, 1964],
    ]) {
      const scale = coverScale(sw, sh, vw, vh)
      expect(sw * scale).toBeGreaterThanOrEqual(vw)
      expect(sh * scale).toBeGreaterThanOrEqual(vh)
    }
  })

  it('never divides by zero', () => {
    expect(coverScale(0, 0, 0, 0)).toBe(1)
    expect(Number.isFinite(coverScale(0, 3000, 1200, 0))).toBe(true)
  })
})
