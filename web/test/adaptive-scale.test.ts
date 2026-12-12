import { describe, expect, it } from 'vitest'

import { AdaptiveScale } from '../src/adaptive-scale'

const TARGET_120 = 1000 / 120
const TARGET_60 = 1000 / 60

function make() {
  return new AdaptiveScale({
    min: 0.5,
    max: 1,
    targetMs: TARGET_120,
    evaluateMs: 100,
    minSamples: 5,
    settleMs: 0,
  })
}

function run(
  scaler: AdaptiveScale,
  frameFor: (scale: number) => number,
  rounds = 300,
): number {
  let now = 0
  let scale = scaler.scale
  for (let i = 0; i < rounds; i++) {
    const frame = frameFor(scale)
    now += frame
    const next = scaler.push(now, frame, 'playing')
    if (next !== null) scale = next
  }
  return scale
}

describe('AdaptiveScale', () => {
  it('steps down until the frame fits the refresh interval', () => {
    const scaler = make()
    // Simulates the vsync cliff: at or below 0.7 the frame fits 120, above it
    // the app misses every other vsync.
    const scale = run(scaler, (q) => (q > 0.7 ? 16.7 : 8.3))
    expect(scale).toBeLessThanOrEqual(0.7)
    expect(scale).toBeGreaterThanOrEqual(0.5)
  })

  it('stops changing once 120 fps is held', () => {
    const scaler = make()
    const scale = run(scaler, () => 8.3)
    expect(scale).toBe(1)
  })

  it('ignores crossfade and paused frames', () => {
    const scaler = make()
    let now = 0
    for (let i = 0; i < 200; i++) {
      now += 33
      expect(scaler.push(now, 33, 'crossfade')).toBeNull()
      expect(scaler.push(now, 33, 'paused')).toBeNull()
    }
    expect(scaler.scale).toBe(1)
  })

  it('falls back to 60 fps at the ceiling when the floor cannot reach 120', () => {
    const scaler = make()
    const scale = run(scaler, () => 16.7, 800)
    expect(scaler.targetMs).toBe(TARGET_60)
    expect(scale).toBe(1)
  })

  it('respects a lowered ceiling', () => {
    const scaler = make()
    scaler.setCeiling(0.8, 0)
    expect(scaler.scale).toBe(0.8)
    expect(scaler.ceiling).toBe(0.8)
  })

  it('keeps lowering when 25% of frames miss a vsync', () => {
    const scaler = make()
    let now = 0
    let scale = scaler.scale
    let frame = 0
    for (let i = 0; i < 600; i++) {
      // Mostly 120 fps, every fourth frame misses to 60.
      const delta = frame++ % 4 === 3 ? 16.6 : 8.3
      now += delta
      const next = scaler.push(now, delta, 'playing')
      if (next !== null) scale = next
    }
    expect(scale).toBeLessThan(1)
  })

  it('does not upscale on a fast frame', () => {
    const scaler = make()
    scaler.setCeiling(1, 0)
    // Force a few downward steps, then feed frames that are comfortably fast.
    run(scaler, (q) => (q > 0.7 ? 16.7 : 8.3), 120)
    const settled = scaler.scale
    run(scaler, () => 8.3, 400)
    expect(scaler.scale).toBe(settled)
  })
})
