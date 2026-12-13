/**
 * `.splat` decoder running off the main thread.
 *
 * The server streams a gzipped quantised payload; the worker decompresses and
 * expands it into the typed arrays gsplat uploads, so the server never decodes
 * anything. gsplat's own `SplatData.Deserialize` would otherwise walk 1.18 M
 * records on the calling thread, and the reel installs the next scene while the
 * current one still plays.
 */

export interface DecodedBuffers {
  count: number
  positions: ArrayBuffer
  rotations: ArrayBuffer
  scales: ArrayBuffer
  colors: ArrayBuffer
}

interface WorkerReply extends DecodedBuffers {
  id: number
  error?: string
}

export class SplatDecoder {
  private worker: Worker | null = null
  private nextId = 1
  private readonly pending = new Map<
    number,
    { resolve: (value: DecodedBuffers) => void; reject: (error: Error) => void }
  >()
  private broken = false

  get available(): boolean {
    return !this.broken
  }

  /** Decode a payload. The input buffer is transferred and left detached. */
  decode(buffer: ArrayBuffer): Promise<DecodedBuffers> {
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
    return new Promise<DecodedBuffers>((resolve, reject) => {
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
