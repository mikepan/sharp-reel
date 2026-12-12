/**
 * Depth-index upload patch for gsplat.js.
 *
 * The renderer calls `bufferData(depthIndex)` on every render even though the
 * sort worker already uploaded that exact array. On ANGLE/Metal the repeat turns
 * into a CPU/GPU sync (measured ~17 ms on the 1.18 M-splat reel). Uploading a new
 * ordering into a rotating buffer, and rebinding instead of re-uploading the same
 * one, removes both the redundant copy and the wait on an in-flight draw.
 *
 * The index data and its order are untouched, so the rendered image stays
 * pixel-identical.
 */

/** Splat counts below this are left to the stock renderer; a reel scene is 1.18 M. */
export const DEPTH_INDEX_MIN_LENGTH = 10_000

/** Rotate between this many index buffers so an upload never waits on the draw. */
const DEPTH_INDEX_BUFFER_COUNT = 3

export interface DepthIndexStats {
  /** New orderings uploaded (one per depth sort). */
  uploads: number
  /** Per-frame re-uploads skipped because the array was already on the GPU. */
  skipped: number
}

interface DepthIndexState {
  buffers: (WebGLBuffer | null)[]
  sizes: number[]
  active: number
  last: Uint32Array<ArrayBuffer> | null
  stats: DepthIndexStats
}

type BufferData = (
  target: GLenum,
  data: BufferSource | null | number,
  usage: GLenum,
  srcOffset?: number,
  length?: number,
) => void

const patchedContexts = new WeakSet<WebGL2RenderingContext>()

/**
 * Install the rotating depth-index upload on one WebGL2 context.
 *
 * Idempotent: a renderer recycle on the same canvas reuses the same buffers.
 */
export function installDepthIndexUpload(gl: WebGL2RenderingContext): void {
  if (patchedContexts.has(gl)) return
  patchedContexts.add(gl)

  const state: DepthIndexState = {
    buffers: Array.from({ length: DEPTH_INDEX_BUFFER_COUNT }, () => null),
    sizes: Array.from({ length: DEPTH_INDEX_BUFFER_COUNT }, () => 0),
    active: -1,
    last: null,
    stats: { uploads: 0, skipped: 0 },
  }

  const original = gl.bufferData.bind(gl) as BufferData
  const patched: BufferData = (target, data, usage, srcOffset, length) => {
    const isDepthIndex =
      target === gl.ARRAY_BUFFER &&
      data instanceof Uint32Array &&
      data.length >= DEPTH_INDEX_MIN_LENGTH &&
      srcOffset === undefined &&
      length === undefined

    if (!isDepthIndex) {
      if (srcOffset === undefined && length === undefined) original(target, data, usage)
      else original(target, data, usage, srcOffset, length)
      return
    }

    const index = data as Uint32Array<ArrayBuffer>
    if (index === state.last) {
      // The worker's onmessage already uploaded this ordering. gsplat binds its
      // own (now unused) buffer just before this call, so point the attribute
      // back at the buffer that owns the data.
      const buffer = state.active >= 0 ? state.buffers[state.active] : null
      if (buffer) gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
      state.stats.skipped++
      return
    }

    const next = (state.active + 1) % DEPTH_INDEX_BUFFER_COUNT
    let buffer = state.buffers[next]
    if (!buffer) {
      buffer = gl.createBuffer()
      if (!buffer) {
        // Out of buffers: fall back to the stock path rather than draw stale data.
        original(target, index, usage)
        return
      }
      state.buffers[next] = buffer
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
    const bytes = index.byteLength
    if (state.sizes[next] < bytes) {
      original(gl.ARRAY_BUFFER, index, gl.DYNAMIC_DRAW)
      state.sizes[next] = bytes
    } else {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, index)
    }

    state.active = next
    state.last = index
    state.stats.uploads++
  }

  ;(gl as unknown as { bufferData: BufferData }).bufferData = patched
  ;(gl as unknown as { __sharpDepthIndex?: DepthIndexState }).__sharpDepthIndex = state
}

/** Read the live depth-upload counters (used by the profiling/e2e probes). */
export function depthIndexStats(gl: WebGL2RenderingContext): DepthIndexStats | null {
  const state = (gl as unknown as { __sharpDepthIndex?: DepthIndexState }).__sharpDepthIndex
  return state ? state.stats : null
}
