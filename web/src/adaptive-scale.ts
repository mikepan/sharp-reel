/**
 * Adaptive render scale.
 *
 * The reel is fillrate-bound: the number of shaded pixels is the dominant cost,
 * so the only large GPU lever left is the drawing-buffer size. This controller
 * starts at the user's render-scale ceiling and steps down until the frame time
 * fits the display's refresh interval. It only steps down (never up), which
 * avoids the resolution pumping that a two-way controller produces on a
 * vsync-quantised display; the user's slider sets the ceiling, so raising it is
 * an explicit choice.
 *
 * Frame samples are ignored while a crossfade draws two scenes and while a
 * scene loads, because those frames are not representative of steady-state
 * cost. If even the floor cannot hold 120 fps (a 60 Hz display, or a GPU this
 * scene cannot fit), the target falls back to 60 fps and the scale returns to
 * the ceiling: high quality at 60 is better than the floor at 60.
 */

export interface AdaptiveScaleOptions {
  /** Lowest scale the controller may pick. */
  min: number
  /** Highest scale; the user's slider ceiling. */
  max: number
  /** Frame time to hit, in milliseconds (e.g. 1000/120). */
  targetMs: number
  /** How often to evaluate, in milliseconds. Default 700. */
  evaluateMs?: number
  /** Minimum valid frame samples per evaluation. Default 12. */
  minSamples?: number
  /** Quiet period after a resize before sampling again. Default 450. */
  settleMs?: number
}

const clamp = (value: number, min: number, max: number) =>
  value < min ? min : value > max ? max : value

const percentile = (values: number[], q: number): number => {
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]
}

export class AdaptiveScale {
  private readonly min: number
  private max: number
  private target: number
  private readonly initialTarget: number
  private current: number
  private readonly evaluateMs: number
  private readonly minSamples: number
  private readonly settleMs: number
  private samples: number[] = []
  private lastEval = 0
  private settleUntil = 0
  private floorHits = 0

  constructor(options: AdaptiveScaleOptions) {
    this.min = clamp(options.min, 0.25, 1)
    this.max = clamp(options.max, this.min, 2)
    this.target = clamp(options.targetMs, 1000 / 240, 1000 / 24)
    this.initialTarget = this.target
    this.evaluateMs = options.evaluateMs ?? 700
    this.minSamples = options.minSamples ?? 12
    this.settleMs = options.settleMs ?? 450
    this.current = this.max
  }

  get scale(): number {
    return this.current
  }

  get ceiling(): number {
    return this.max
  }

  get targetMs(): number {
    return this.target
  }

  get minScale(): number {
    return this.min
  }

  /** Set the ceiling without forcing the scale back up. */
  setCeiling(value: number, now = performance.now()): number {
    this.max = clamp(value, this.min, 2)
    if (this.current > this.max) {
      this.current = this.max
      this.resetWindow(now)
    }
    return this.current
  }

  setTarget(targetMs: number): void {
    this.target = clamp(targetMs, 1000 / 240, 1000 / 24)
    this.floorHits = 0
  }

  /** Start a fresh search from the ceiling (e.g. adaptive re-enabled). */
  reset(now = performance.now()): number {
    this.current = this.max
    this.target = this.initialTarget
    this.floorHits = 0
    this.resetWindow(now)
    return this.current
  }

  /**
   * Record one frame and return a new scale when one is warranted.
   *
   * `phase` is the reel phase; anything other than a steady shot clears the
   * window so crossfade and load frames cannot bias the decision.
   */
  push(now: number, deltaMs: number, phase: string): number | null {
    if (phase !== 'playing' && phase !== 'fadein') {
      this.samples = []
      return null
    }
    if (now < this.settleUntil) return null
    // Stalls (scene install, tab wake) say nothing about steady-state fillrate.
    if (!Number.isFinite(deltaMs) || deltaMs <= 0 || deltaMs > this.target * 2.5) {
      return null
    }

    this.samples.push(deltaMs)
    if (this.samples.length > 120) this.samples.shift()
    if (now - this.lastEval < this.evaluateMs) return null
    if (this.samples.length < this.minSamples) return null

    const p50 = percentile(this.samples, 0.5)
    const p90 = percentile(this.samples, 0.9)
    this.samples = []
    this.lastEval = now

    // At a 120 fps target, p50 alone accepts a cadence that is mostly 120 but
    // misses every fourth vsync, so p90 catches that. At 60 fps a 25 ms tail is
    // tolerable and p90 would otherwise drive the scale to the floor for no gain.
    const slow =
      p50 > this.target * 1.08 || (this.target < 12 && p90 > this.target * 1.35)
    if (!slow) {
      this.floorHits = 0
      return null
    }

    if (this.current <= this.min + 1e-9) {
      // Only give up on 120 if the typical frame is already ~60, not merely
      // jittery: a floor that mostly holds 120 is still worth keeping.
      if (p50 > this.target * 1.3) this.floorHits++
      else this.floorHits = 0
      // 120 fps is unreachable even at the floor; settle for 60 at the ceiling.
      if (this.floorHits >= 3 && this.target < 12) {
        this.target = 1000 / 60
        this.current = this.max
        this.floorHits = 0
        this.resetWindow(now)
        return this.current
      }
      return null
    }

    const step = p50 > this.target * 1.5 ? 0.1 : 0.05
    const next = Math.max(this.min, Math.round((this.current - step) * 100) / 100)
    if (next < this.current) {
      this.current = next
      this.floorHits = 0
      this.resetWindow(now)
      return this.current
    }
    return null
  }

  private resetWindow(now: number): void {
    this.samples = []
    this.lastEval = 0
    this.settleUntil = now + this.settleMs
  }
}
