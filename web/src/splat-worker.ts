/// <reference lib="webworker" />

/** Worker half of `splat-decode.ts`: unpack the 32-byte records into typed arrays. */

const ROW = 32

interface DecodeRequest {
  id: number
  buffer: ArrayBuffer
}

self.onmessage = (event: MessageEvent<DecodeRequest>) => {
  const { id, buffer } = event.data
  try {
    const bytes = new Uint8Array(buffer)
    const floats = new Float32Array(buffer)
    const count = Math.floor(bytes.length / ROW)

    const positions = new Float32Array(count * 3)
    const rotations = new Float32Array(count * 4)
    const scales = new Float32Array(count * 3)
    const colors = new Uint8Array(count * 4)

    for (let i = 0; i < count; i++) {
      const f = i * 8
      const b = i * ROW
      const p = i * 3
      const q = i * 4

      positions[p] = floats[f]
      positions[p + 1] = floats[f + 1]
      positions[p + 2] = floats[f + 2]
      scales[p] = floats[f + 3]
      scales[p + 1] = floats[f + 4]
      scales[p + 2] = floats[f + 5]

      colors[q] = bytes[b + 24]
      colors[q + 1] = bytes[b + 25]
      colors[q + 2] = bytes[b + 26]
      colors[q + 3] = bytes[b + 27]

      rotations[q] = (bytes[b + 28] - 128) / 128
      rotations[q + 1] = (bytes[b + 29] - 128) / 128
      rotations[q + 2] = (bytes[b + 30] - 128) / 128
      rotations[q + 3] = (bytes[b + 31] - 128) / 128
    }

    ;(self as unknown as Worker).postMessage(
      {
        id,
        count,
        positions: positions.buffer,
        rotations: rotations.buffer,
        scales: scales.buffer,
        colors: colors.buffer,
      },
      [positions.buffer, rotations.buffer, scales.buffer, colors.buffer],
    )
  } catch (error) {
    ;(self as unknown as Worker).postMessage({ id, error: String(error) })
  }
}
