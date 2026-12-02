/**
 * `.splat` decoder running off the main thread.
 *
 * gsplat.js' own `SplatData.Deserialize` walks 1.18 M records on whatever thread
 * calls it (~100-200 ms). The reel installs the next scene while the current one is
 * still playing, so that work has to happen in a worker.
 *
 * Layout decoded here (32 bytes per splat):
 *   0..11  position  f32x3
 *   12..23 scale     f32x3
 *   24..27 colour    u8x4 (rgba)
 *   28..31 rotation  u8x4 (w,x,y,z as q*128+128)
 */

export interface DecodedSplat {
  count: number
  positions: ArrayBuffer
  rotations: ArrayBuffer
  scales: ArrayBuffer
  colors: ArrayBuffer
}

interface WorkerReply extends DecodedSplat {
  id: number
  error?: string
}

export class SplatDecoder {
  private worker: Worker | null = null
  private nextId = 1
  private readonly pending = new Map<
    number,
    { resolve: (value: DecodedSplat) => void; reject: (error: Error) => void }
  >()
  private broken = false

  get available(): boolean {
    return !this.broken
  }

  /** Decode a `.splat` payload. The input buffer is transferred and left detached. */
  decode(buffer: ArrayBuffer): Promise<DecodedSplat> {
    if (this.broken) return Promise.reject(new Error('splat decoder unavailable'))
    if (!this.worker) {
      try {
        this.worker = new Worker(new URL('./splat-worker.ts', import.meta.url), { type: 'module' })
        this.worker.onmessage = (event: MessageEvent<WorkerReply>) => this.settle(event.data)
        this.worker.onerror = () => this.failAll(new Error('splat decoder crashed'))
      } catch (error) {
        this.broken = true
        return Promise.reject(error as Error)
      }
    }

    const id = this.nextId++
    return new Promise<DecodedSplat>((resolve, reject) => {
      this.pending.set(id, { resolve, reject })
      this.worker?.postMessage({ id, buffer }, [buffer])
    })
  }

  private settle(reply: WorkerReply): void {
    const entry = this.pending.get(reply.id)
    if (!entry) return
    this.pending.delete(reply.id)
    if (reply.error) {
      entry.reject(new Error(reply.error))
      return
    }
    entry.resolve(reply)
  }

  private failAll(error: Error): void {
    this.broken = true
    for (const entry of this.pending.values()) entry.reject(error)
    this.pending.clear()
  }
}

/** Shared by both stages; decodes are serialised anyway. */
export const splatDecoder = new SplatDecoder()
