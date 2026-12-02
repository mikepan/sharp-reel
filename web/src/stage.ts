/**
 * One rendering surface: a canvas, its own gsplat.js renderer + sort worker, one
 * splat set, and one camera trajectory.
 *
 * The reel runs two of these so a crossfade can show two independently depth-sorted
 * images at once. They cannot share a renderer: gsplat.js packs every splat of a
 * scene into a single draw with a single global depth order, so two scenes in one
 * renderer would occlude each other instead of blending.
 */

import {
  Camera,
  Color32,
  Loader,
  Quaternion,
  Scene,
  Splat,
  SplatData,
  Vector3,
  WebGLRenderer,
} from 'gsplat'

import type { SceneMeta } from './api'
import { buildTrajectory, type ShotSettings, type Trajectory } from './motion'
import { splatDecoder } from './splat-decode'

export class Stage {
  readonly canvas: HTMLCanvasElement
  meta: SceneMeta | null = null
  lastInstallMs = 0

  private readonly scene = new Scene()
  private readonly camera = new Camera()
  private readonly renderer: WebGLRenderer
  private splat: Splat | null = null
  private trajectory: Trajectory | null = null
  private shot: ShotSettings
  private quality = 1
  private cssWidth = 0
  private cssHeight = 0
  private dpr = 1
  private projectionDirty = true
  private sortBaseline: unknown = null

  constructor(canvas: HTMLCanvasElement, shot: ShotSettings) {
    this.canvas = canvas
    this.shot = { ...shot }
    this.renderer = new WebGLRenderer(canvas, [])
    this.renderer.backgroundColor = new Color32(0, 0, 0, 255)
    this.canvas.style.opacity = '0'
    this.canvas.style.visibility = 'hidden'
  }

  get hasContent(): boolean {
    return this.splat !== null
  }

  /** True once the sort worker has produced an ordering for the current splats. */
  get sorted(): boolean {
    const current = this.renderer.renderProgram?.depthIndex ?? null
    return current !== null && current !== this.sortBaseline
  }

  get hasTrajectory(): boolean {
    return this.trajectory !== null
  }

  /**
   * Decode + attach one splat set.
   *
   * The 1.18 M-record decode runs in a worker; the main thread only wraps the typed
   * arrays and hands them to the scene. `Splat`'s constructor would compute bounds by
   * walking every splat (and allocating a Vector3 each time), which the renderer never
   * reads, so an empty Splat gets its data swapped in instead.
   */
  async install(buffer: ArrayBuffer): Promise<void> {
    const started = performance.now()
    this.clear()

    let splat: Splat | null = null
    try {
      const decoded = await splatDecoder.decode(buffer)
      const data = new SplatData(
        decoded.count,
        new Float32Array(decoded.positions),
        new Float32Array(decoded.rotations),
        new Float32Array(decoded.scales),
        new Uint8Array(decoded.colors),
      )
      splat = new Splat()
      ;(splat as unknown as { _data: SplatData })._data = data
      this.scene.addObject(splat)
    } catch (error) {
      if (buffer.byteLength === 0) throw error
      // Decoder unavailable (or failed before transferring): decode inline instead.
      splat = Loader.LoadFromArrayBuffer(buffer, this.scene)
    }

    this.splat = splat
    // The previous ordering is not valid for the new set; wait for a fresh sort.
    this.sortBaseline = this.renderer.renderProgram?.depthIndex ?? null
    this.projectionDirty = true
    this.lastInstallMs = performance.now() - started
  }

  clear(): void {
    if (!this.splat) return
    try {
      this.scene.removeObject(this.splat)
    } catch {
      /* already detached */
    }
    this.splat = null
    this.meta = null
    this.trajectory = null
  }

  configure(meta: SceneMeta, shot: ShotSettings): void {
    this.meta = meta
    this.shot = { ...shot }
    this.rebuild()
  }

  setShot(shot: ShotSettings): void {
    this.shot = { ...shot }
    this.rebuild()
  }

  setQuality(quality: number): void {
    this.quality = quality
    this.projectionDirty = true
    this.resize(this.cssWidth, this.cssHeight, this.dpr)
  }

  private rebuild(): void {
    if (!this.meta) return
    this.trajectory = buildTrajectory(
      {
        focus_m: this.meta.focus_m,
        amp_scale: this.meta.amp_scale,
        f_px: this.meta.f_px,
        width: this.meta.width,
        height: this.meta.height,
      },
      this.shot,
    )
  }

  /** Size the pixel buffer from the shared frame box; intrinsics follow the scene. */
  resize(cssWidth: number, cssHeight: number, dpr: number): void {
    this.cssWidth = cssWidth
    this.cssHeight = cssHeight
    this.dpr = dpr
    if (!this.meta) return

    const pixelWidth = Math.max(2, Math.round(cssWidth * dpr * this.quality))
    const pixelHeight = Math.max(2, Math.round(cssHeight * dpr * this.quality))

    // Intrinsics first: setSize re-uploads the projection built from fx/fy.
    this.camera.data.fx = this.meta.f_px * (pixelHeight / this.meta.height)
    this.camera.data.fy = this.meta.f_px * (pixelHeight / this.meta.height)

    if (
      this.projectionDirty ||
      this.canvas.width !== pixelWidth ||
      this.canvas.height !== pixelHeight
    ) {
      this.renderer.setSize(pixelWidth, pixelHeight)
      this.projectionDirty = false
    }
  }

  render(u: number): void {
    if (!this.trajectory || !this.splat) return
    const pose = this.trajectory.pose(u)
    this.camera.position = new Vector3(pose.eye[0], pose.eye[1], pose.eye[2])
    this.camera.rotation = new Quaternion(
      pose.quaternion[0],
      pose.quaternion[1],
      pose.quaternion[2],
      pose.quaternion[3],
    )
    this.renderer.render(this.scene, this.camera)
  }

  setOpacity(value: number): void {
    this.canvas.style.opacity = String(value < 0 ? 0 : value > 1 ? 1 : value)
  }

  setVisible(visible: boolean): void {
    this.canvas.style.visibility = visible ? 'visible' : 'hidden'
  }

  poseAt(u: number) {
    return this.trajectory?.pose(u) ?? null
  }
}
