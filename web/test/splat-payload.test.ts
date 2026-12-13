/**
 * Cross-language check: the TypeScript decoder against a payload produced by
 * `webapp/splat_codec.py` and the values Python decodes it to.
 *
 * Regenerate the fixture with `uv run python scripts/export_splat_fixture.py`.
 */

import { describe, expect, it } from 'vitest'
import { decodePayload, decodeQuantised, gunzip } from '../src/splat-payload'
import fixture from './fixtures/splat-payload.json'

interface Fixture {
  count: number
  format: string
  payload_base64: string
  positions: number[][]
  scales: number[][]
  colors: number[][]
  rotations: number[][]
}

const expected = fixture as Fixture

function payloadBytes(): ArrayBuffer {
  const bytes = Uint8Array.from(atob(expected.payload_base64), (c) => c.charCodeAt(0))
  return bytes.buffer
}

describe('quantised splat decoder', () => {
  it('decodes the same positions, scales, colours and rotations as Python', async () => {
    const decoded = await decodePayload(payloadBytes())

    expect(decoded.count).toBe(expected.count)

    for (let i = 0; i < expected.count; i++) {
      for (let axis = 0; axis < 3; axis++) {
        expect(decoded.positions[i * 3 + axis]).toBeCloseTo(expected.positions[i][axis], 3)
        expect(decoded.scales[i * 3 + axis]).toBeCloseTo(expected.scales[i][axis], 6)
        expect(decoded.rotations[i * 4 + 1 + axis]).toBeCloseTo(
          (expected.rotations[i][1 + axis] - 128) / 128,
          2,
        )
      }
      for (let channel = 0; channel < 4; channel++) {
        expect(decoded.colors[i * 4 + channel]).toBe(expected.colors[i][channel])
      }
    }
  })

  it('keeps opacity monotonically decreasing, which the LOD prefix relies on', async () => {
    const decoded = await decodePayload(payloadBytes())
    for (let i = 1; i < decoded.count; i++) {
      expect(decoded.colors[i * 4 + 3]).toBeLessThanOrEqual(decoded.colors[(i - 1) * 4 + 3])
    }
  })

  it('restores trimmed outliers verbatim', async () => {
    // The fixture's first splat sits outside the robust scale range, so it can
    // only be correct if the escape table is applied.
    const decoded = await decodePayload(payloadBytes())
    expect(decoded.scales[0]).toBeCloseTo(expected.scales[0][0], 6)
    expect(decoded.scales[1]).toBeCloseTo(expected.scales[0][1], 6)
    expect(decoded.scales[2]).toBeCloseTo(expected.scales[0][2], 6)
  })

  it('decompresses to a QSPL header', async () => {
    const raw = new Uint8Array(await gunzip(payloadBytes()))
    expect(String.fromCharCode(...raw.slice(0, 3))).toBe('QS1')
    expect(raw[4]).toBe(1) // format version
  })

  it('rejects a payload with the wrong magic', () => {
    expect(() => decodeQuantised(new Uint8Array(72))).toThrow(/not a QSPL payload/)
  })
})
