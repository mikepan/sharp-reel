/**
 * Film grain settings and the shared noise tile.
 *
 * The noise is generated once and uploaded as a texture by `GrainPass`; the
 * shimmer comes from a 30 Hz random offset in the shader, not from a CSS layer.
 * Two knobs, both exposed in the settings panel:
 *   - `intensity` is how strongly the overlay mix is applied; 0 turns it off.
 *   - `size` is the on-screen width of one noise cell in CSS pixels.
 */

/** Cells per tile edge. A tile is scaled by `size`, so this is the pattern size. */
export const NOISE_SIZE = 256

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
let cachedTile: Uint8Array | null = null

export function createNoiseTile(): Uint8Array {
  if (cachedTile) return cachedTile
  const data = new Uint8Array(NOISE_SIZE * NOISE_SIZE)
  for (let i = 0; i < data.length; i++) {
    const noise = (Math.random() + Math.random() + Math.random()) / 3
    data[i] = Math.round(255 * clamp(0.5 + (noise - 0.5) * 1.9, 0, 1))
  }
  cachedTile = data
  return data
}

/** Settings holder; the GL side lives in `GrainPass`. */
export class Grain {
  private settings: GrainSettings = { intensity: 0.05, size: 1 }

  get current(): GrainSettings {
    return { ...this.settings }
  }

  set(patch: Partial<GrainSettings>): GrainSettings {
    const next = { ...this.settings, ...patch }
    this.settings = {
      intensity: clamp(next.intensity, GRAIN_LIMITS.intensity[0], GRAIN_LIMITS.intensity[1]),
      size: clamp(next.size, GRAIN_LIMITS.size[0], GRAIN_LIMITS.size[1]),
    }
    return this.current
  }
}
