/// <reference lib="webworker" />

/** Worker half of `splat-decode.ts`: decode one payload and transfer the arrays. */

import { decodePayload } from './splat-payload'

interface DecodeRequest {
  id: number
  buffer: ArrayBuffer
}

self.onmessage = async (event: MessageEvent<DecodeRequest>) => {
  const { id, buffer } = event.data
  try {
    const result = await decodePayload(buffer)
    ;(self as unknown as Worker).postMessage({ id, ...result }, [
      result.positions.buffer,
      result.rotations.buffer,
      result.scales.buffer,
      result.colors.buffer,
    ])
  } catch (error) {
    ;(self as unknown as Worker).postMessage({ id, error: String(error) })
  }
}
