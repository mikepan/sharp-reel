/**
 * Film grain: a tiling noise layer over the reel.
 *
 * The noise is baked into four small tiles at startup and the layer swaps between
 * them with a fresh random offset a dozen times a second, so it shimmers like
 * emulsion instead of sitting still as a visible pattern. Blending is done in CSS
 * (`mix-blend-mode: overlay`), which leaves the black letterbox untouched and only
 * modulates the picture.
 *
 * Two knobs, both exposed in the settings panel:
 *   - `intensity` is the layer's opacity; 0 turns the grain off.
 *   - `size` is the on-screen width of one noise cell in CSS pixels, i.e. how
 *     coarse the grain reads.
 */

/** Cells per tile edge. A tile is scaled by `size`, so this is the pattern size. */
const CELLS = 256
const TILES = 4
/** 30 Hz: film cadence, and half the display rate so each update lands on a frame. */
const TICK_MS = 1000 / 30

export const GRAIN_LIMITS = {
  intensity: [0, 0.3],
  size: [1, 6],
} as const

export interface GrainSettings {
  intensity: number
  size: number
}

const clamp = (value: number, min: number, max: number): number =>
  value < min ? min : value > max ? max : value

/**
 * One monochrome tile of white noise, biased toward mid grey.
 *
 * Averaging three uniforms gives a triangular distribution: most cells sit near
 * grey, so `overlay` barely moves a flat area, and only the tail cells bite. Plain
 * uniform noise at the same opacity looks like static rather than grain.
 */
function noiseTile(): string {
  const canvas = document.createElement('canvas')
  canvas.width = CELLS
  canvas.height = CELLS
  const context = canvas.getContext('2d')
  if (!context) return ''

  const image = context.createImageData(CELLS, CELLS)
  const data = image.data
  for (let i = 0; i < data.length; i += 4) {
    const noise = (Math.random() + Math.random() + Math.random()) / 3
    const value = Math.round(255 * clamp(0.5 + (noise - 0.5) * 1.9, 0, 1))
    data[i] = value
    data[i + 1] = value
    data[i + 2] = value
    data[i + 3] = 255
  }
  context.putImageData(image, 0, 0)
  return canvas.toDataURL()
}

export class Grain {
  private readonly el: HTMLElement
  private readonly tiles: string[]
  private settings: GrainSettings = { intensity: 0.05, size: 1 }
  private nextAt = 0
  private tile = 0

  constructor(el: HTMLElement) {
    this.el = el
    this.tiles = Array.from({ length: TILES }, () => noiseTile()).filter(Boolean)
    if (this.tiles.length > 0) {
      this.el.style.backgroundImage = `url(${this.tiles[0]})`
      this.paint()
      requestAnimationFrame(this.animate)
    }
  }

  get current(): GrainSettings {
    return { ...this.settings }
  }

  set(patch: Partial<GrainSettings>): GrainSettings {
    const next = { ...this.settings, ...patch }
    this.settings = {
      intensity: clamp(next.intensity, GRAIN_LIMITS.intensity[0], GRAIN_LIMITS.intensity[1]),
      size: clamp(next.size, GRAIN_LIMITS.size[0], GRAIN_LIMITS.size[1]),
    }
    this.paint()
    return this.current
  }

  private paint(): void {
    const { intensity, size } = this.settings
    this.el.style.opacity = String(intensity)
    this.el.style.backgroundSize = `${CELLS * size}px ${CELLS * size}px`
  }

  private animate = (now: number): void => {
    requestAnimationFrame(this.animate)
    if (now < this.nextAt) return
    // Advance on a fixed cadence. Scheduling from `now` instead would drift: a
    // frame that lands a hair short of the boundary pushes every later update a
    // whole frame out, which halves the effective rate. The max() just resyncs
    // after a stall (background tab, long task) instead of firing a burst.
    this.nextAt = Math.max(this.nextAt + TICK_MS, now + TICK_MS / 2)
    if (this.settings.intensity <= 0 || this.tiles.length === 0) return

    const span = CELLS * this.settings.size
    this.tile = (this.tile + 1) % this.tiles.length
    this.el.style.backgroundImage = `url(${this.tiles[this.tile]})`
    this.el.style.backgroundPosition = `${-Math.random() * span}px ${-Math.random() * span}px`
  }
}
