import { describe, expect, it } from 'vitest'

import { containSize } from '../src/layout'

describe('containSize', () => {
  it('fills the box when the source has the same aspect', () => {
    expect(containSize(3000, 2000, 1200, 800)).toEqual({ width: 1200, height: 800 })
  })

  it('pillarboxes a portrait image in a landscape box', () => {
    expect(containSize(2000, 3000, 1200, 800)).toEqual({ width: 533, height: 800 })
  })

  it('letterboxes a landscape image in a portrait box', () => {
    expect(containSize(3000, 2000, 600, 1000)).toEqual({ width: 600, height: 400 })
  })

  it('never returns a zero-sized canvas', () => {
    expect(containSize(0, 0, 0, 0)).toEqual({ width: 2, height: 2 })
  })
})
