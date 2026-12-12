import { describe, expect, it } from 'vitest'

import { createNoiseTile, Grain, GRAIN_LIMITS, NOISE_SIZE } from '../src/grain'

describe('grain settings', () => {
  it('starts at the documented defaults', () => {
    expect(new Grain().current).toEqual({ intensity: 0.05, size: 1 })
  })

  it('clamps intensity and size to the slider limits', () => {
    const grain = new Grain()
    expect(grain.set({ intensity: 9, size: 0 })).toEqual({
      intensity: GRAIN_LIMITS.intensity[1],
      size: GRAIN_LIMITS.size[0],
    })
    expect(grain.set({ intensity: -1, size: 99 })).toEqual({
      intensity: GRAIN_LIMITS.intensity[0],
      size: GRAIN_LIMITS.size[1],
    })
  })

  it('returns one square tile of byte noise', () => {
    const tile = createNoiseTile()
    expect(tile).toHaveLength(NOISE_SIZE * NOISE_SIZE)
    expect(Math.min(...tile)).toBeGreaterThanOrEqual(0)
    expect(Math.max(...tile)).toBeLessThanOrEqual(255)
  })
})
