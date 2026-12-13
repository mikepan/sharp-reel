/**
 * Quantised payload decoder, shared by the worker and the tests.
 *
 * The payload is a gzipped QSPL blob from `webapp/splat_codec.py`: a 72-byte
 * header (per-scene ranges) followed by bit-packed streams for `(u, v, log2 z)`,
 * `log2(scale)` per axis, RGBA8888 colour and an octahedral axis plus angle for
 * the rotation.
 *
 * Position is 16 bits and scale 12 bits, so the streams line up with whole typed
 * arrays and every transcendental in the loop comes from a lookup table; that is
 * what keeps 1.18 M splats under 100 ms.
 */

export interface DecodedSplat {
  count: number
  positions: Float32Array
  rotations: Float32Array
  scales: Float32Array
  colors: Uint8Array
}

const HEADER = 72
const MAGIC = [0x51, 0x53, 0x31, 0x00] // "QS1\0"

interface Header {
  count: number
  posBits: number
  scaleBits: number
  posOutliers: number
  scaleOutliers: number
  posBounds: number[]
  scaleBounds: number[]
}

function readHeader(data: Uint8Array): Header {
  for (let i = 0; i < 4; i++) {
    if (data[i] !== MAGIC[i]) throw new Error('not a QSPL payload')
  }
  if (data[4] !== 1) throw new Error(`unsupported QSPL version ${data[4]}`)
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
  const posBounds: number[] = []
  const scaleBounds: number[] = []
  for (let i = 0; i < 6; i++) posBounds.push(view.getFloat32(24 + i * 4, true))
  for (let i = 0; i < 6; i++) scaleBounds.push(view.getFloat32(48 + i * 4, true))
  return {
    count: view.getUint32(10, true),
    posBits: data[14],
    scaleBits: data[15],
    posOutliers: view.getUint32(20, true),
    scaleOutliers: view.getUint16(18, true),
    posBounds,
    scaleBounds,
  }
}

function dequantTable(lo: number, hi: number, bits: number): Float64Array {
  const top = (1 << bits) - 1
  const table = new Float64Array(top + 1)
  for (let q = 0; q <= top; q++) table[q] = lo + (q * (hi - lo)) / top
  return table
}

function pow2(table: Float64Array): Float64Array {
  return table.map((value) => Math.pow(2, value))
}

/** Octahedral direction for every axis byte pair, plus sin/cos for the angle. */
function octTables() {
  const dirX = new Float64Array(65536)
  const dirY = new Float64Array(65536)
  const dirZ = new Float64Array(65536)
  for (let a = 0; a < 256; a++) {
    for (let b = 0; b < 256; b++) {
      let px = a / 127.5 - 1
      let py = b / 127.5 - 1
      const z = 1 - Math.abs(px) - Math.abs(py)
      if (z < 0) {
        const ox = px
        const oy = py
        px = (1 - Math.abs(oy)) * Math.sign(ox)
        py = (1 - Math.abs(ox)) * Math.sign(oy)
      }
      const len = Math.hypot(px, py, z) || 1
      const index = (a << 8) | b
      dirX[index] = px / len
      dirY[index] = py / len
      dirZ[index] = z / len
    }
  }
  const sinHalf = new Float64Array(256)
  const cosHalf = new Float64Array(256)
  for (let t = 0; t < 256; t++) {
    const theta = (t * Math.PI) / 255
    sinHalf[t] = Math.sin(theta / 2)
    cosHalf[t] = Math.cos(theta / 2)
  }
  return { dirX, dirY, dirZ, sinHalf, cosHalf }
}

export function decodeQuantised(data: Uint8Array): DecodedSplat {
  const header = readHeader(data)
  if (header.posBits !== 16 || header.scaleBits !== 12) {
    throw new Error(`unsupported bit depths ${header.posBits}/${header.scaleBits}`)
  }
  const n = header.count
  const positions = new Float32Array(n * 3)
  const rotations = new Float32Array(n * 4)
  const scales = new Float32Array(n * 3)
  const colors = new Uint8Array(n * 4)

  let offset = HEADER
  const posU = new Uint16Array(data.buffer, data.byteOffset + offset, n)
  offset += n * 2
  const posV = new Uint16Array(data.buffer, data.byteOffset + offset, n)
  offset += n * 2
  const posW = new Uint16Array(data.buffer, data.byteOffset + offset, n)
  offset += n * 2

  const scaleBytes: Uint8Array[] = []
  for (let axis = 0; axis < 3; axis++) {
    const size = (n * 12) / 8
    scaleBytes.push(new Uint8Array(data.buffer, data.byteOffset + offset, size))
    offset += size
  }
  const colorOffset = offset
  offset += n * 4
  const rotOffset = offset

  const posTables = [
    dequantTable(header.posBounds[0], header.posBounds[1], 16),
    dequantTable(header.posBounds[2], header.posBounds[3], 16),
    pow2(dequantTable(header.posBounds[4], header.posBounds[5], 16)),
  ]
  const scaleTables = [
    pow2(dequantTable(header.scaleBounds[0], header.scaleBounds[1], 12)),
    pow2(dequantTable(header.scaleBounds[2], header.scaleBounds[3], 12)),
    pow2(dequantTable(header.scaleBounds[4], header.scaleBounds[5], 12)),
  ]
  const oct = octTables()
  const last = n - 1

  for (let i = 0; i < n; i++) {
    const z = posTables[2][posW[i]]
    positions[i * 3] = posTables[0][posU[i]] * z
    positions[i * 3 + 1] = posTables[1][posV[i]] * z
    positions[i * 3 + 2] = z

    const base = (i >> 1) * 3
    const lowHalf = (i & 1) === 0 || i === last
    for (let axis = 0; axis < 3; axis++) {
      const bytes = scaleBytes[axis]
      scales[i * 3 + axis] = lowHalf
        ? scaleTables[axis][(bytes[base] << 4) | (bytes[base + 1] >> 4)]
        : scaleTables[axis][((bytes[base + 1] & 0x0f) << 8) | bytes[base + 2]]
    }

    colors[i * 4] = data[colorOffset + i * 4]
    colors[i * 4 + 1] = data[colorOffset + i * 4 + 1]
    colors[i * 4 + 2] = data[colorOffset + i * 4 + 2]
    colors[i * 4 + 3] = data[colorOffset + i * 4 + 3]

    const key = (data[rotOffset + i] << 8) | data[rotOffset + n + i]
    const angle = data[rotOffset + 2 * n + i]
    const half = oct.sinHalf[angle]
    rotations[i * 4] = oct.cosHalf[angle]
    rotations[i * 4 + 1] = oct.dirX[key] * half
    rotations[i * 4 + 2] = oct.dirY[key] * half
    rotations[i * 4 + 3] = oct.dirZ[key] * half
  }

  // Splats outside the robust ranges are stored verbatim after the streams; the
  // encoder trims 0.005 % of the tails, so there are only a few hundred of them.
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
  let tail = rotOffset + 3 * n
  for (const entry of [
    { count: header.posOutliers, target: positions },
    { count: header.scaleOutliers, target: scales },
  ]) {
    if (!entry.count) continue
    const values = tail + entry.count * 4
    for (let i = 0; i < entry.count; i++) {
      const index = view.getUint32(tail + i * 4, true)
      if (index >= n) continue
      for (let axis = 0; axis < 3; axis++) {
        entry.target[index * 3 + axis] = view.getFloat32(values + (i * 3 + axis) * 4, true)
      }
    }
    tail = values + entry.count * 12
  }

  return { count: n, positions, rotations, scales, colors }
}

export async function gunzip(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))
  return await new Response(stream).arrayBuffer()
}

/** Decode a stored (gzipped, quantised) payload into the arrays gsplat needs. */
export async function decodePayload(buffer: ArrayBuffer): Promise<DecodedSplat> {
  return decodeQuantised(new Uint8Array(await gunzip(buffer)))
}
