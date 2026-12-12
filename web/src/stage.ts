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
import { installDepthIndexUpload } from './depth-upload'
import { patchGsplatPrograms } from './gsplat-patches'
import { containSize } from './layout'
import { buildTrajectory, type ShotSettings, type Sway, type Trajectory } from './motion'
import { splatDecoder } from './splat-decode'

/**
 * The sort worker re-sorts 1.18 M splats in ~21 ms, so posting a view matrix on
 * every 120 Hz frame only queues work it cannot finish. Cap the posts near 70 Hz;
 * the ordering is at most one sort behind, which is what the worker already does.
 */
const SORT_POST_INTERVAL_MS = 1000 / 70

/** If the first sort request is lost, retry occasionally instead of never. */
const SORT_REQUEST_RETRY_MS = 250
/**
 * What the renderer clears to. It is only visible when the camera leaves the splat
 * field's view cone — the whip at the end of a shot, before the crossfade lands — so
 * it is a soft grey instead of black: the brief overrun reads as a light wipe rather
 * than a dark flash. The letterbox around the canvas stays black.
 */
const BACKDROP = new Color32(64, 64, 64, 255)

/**
 * Create the WebGL2 context before gsplat does, so it can carry a power hint.
 *
 * gsplat calls `getContext("webgl2", { antialias: false })` internally and gives
 * no way to pass attributes. A later getContext returns this same context, so
 * the hint only selects the discrete GPU on hybrid Windows laptops; it changes
 * no rendering behaviour.
 */
function preferHighPerformanceGpu(canvas: HTMLCanvasElement): void {
  canvas.getContext('webgl2', { antialias: false, powerPreference: 'high-performance' })
}

export class Stage {
  readonly canvas: HTMLCanvasElement
  meta: SceneMeta | null = null
  lastInstallMs = 0

  private scene = new Scene()
  private readonly camera = new Camera()
  private renderer: WebGLRenderer
  private splat: Splat | null = null
  private trajectory: Trajectory | null = null
  private shot: ShotSettings
  private quality = 1
  private cssWidth = 0
  private cssHeight = 0
  private dpr = 1
  private nearFar: [number, number] = [0, 0]
  private projectionDirty = true
  private installGeneration = 0
  private installs = 0
  private sortBaseline: unknown = null
  private sortWorker: Worker | null = null
  private sortPostedAt = 0
  private sortRequestedAt = 0
  private sortPosted = 0
  private sortDropped = 0

  constructor(canvas: HTMLCanvasElement, shot: ShotSettings) {
    this.canvas = canvas
    this.shot = { ...shot }
    // Must run before the first render compiles the program.
    patchGsplatPrograms()
    preferHighPerformanceGpu(canvas)
    this.renderer = new WebGLRenderer(canvas, [])
    installDepthIndexUpload(this.renderer.gl)
    this.renderer.backgroundColor = BACKDROP
    this.canvas.style.opacity = '0'
    this.canvas.style.visibility = 'hidden'
    this.canvas.style.willChange = 'opacity'
  }

  get hasContent(): boolean {
    return this.splat !== null
  }

  /** True once the sort worker has produced an ordering for the current splats. */
  get sorted(): boolean {
    const current = this.renderer.renderProgram?.depthIndex ?? null
    return current !== null && current !== this.sortBaseline
  }

  /** Force `sorted` back to false so a re-shown stage waits for a fresh ordering. */
  invalidateSort(): void {
    this.sortBaseline = this.renderer.renderProgram?.depthIndex ?? null
    this.sortRequestedAt = 0
  }

  /**
   * Draw the stage once to kick off its depth sort, then wait.
   *
   * The staged canvas is invisible (opacity 0) until the crossfade, so redrawing
   * it every frame while the worker is still sorting is a full extra scene render
   * for no visible pixels. One draw posts the sort data + view matrix; if that
   * request is somehow lost, retry a few times a second.
   */
  requestSort(now: number, sway?: Sway): void {
    if (this.sorted) return
    if (now - this.sortRequestedAt < SORT_REQUEST_RETRY_MS) return
    this.sortRequestedAt = now
    this.render(0, sway)
  }

  get hasTrajectory(): boolean {
    return this.trajectory !== null
  }

  /** Diagnostics: view matrices sent to the sort worker vs dropped by the throttle. */
  get sortPostStats(): { posted: number; dropped: number } {
    return { posted: this.sortPosted, dropped: this.sortDropped }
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
    const generation = ++this.installGeneration
    // A stage that already showed a scene gets a clean GL side before taking another
    // one; reusing the program in place leaves it rendering the new splats at the old
    // splats' size (every gaussian collapses into a dash).
    if (this.installs++ > 0) this.recycleRenderer()
    this.clear()

    let splat: Splat | null = null
    try {
      const decoded = await splatDecoder.decode(buffer)
      // A newer install started while we were decoding; drop this one.
      if (generation !== this.installGeneration) return
      const data = new SplatData(
        decoded.count,
        new Float32Array(decoded.positions),
        new Float32Array(decoded.rotations),
        new Float32Array(decoded.scales),
        new Uint8Array(decoded.colors),
      )
      splat = new Splat()
      ;(splat as unknown as { _data: SplatData })._data = data
      // Defensive: never leave a second splat in the scene, or RenderData renders both.
      this.detachAll()
      this.scene.addObject(splat)
    } catch (error) {
      if (buffer.byteLength === 0) throw error
      // Decoder unavailable (or failed before transferring): decode inline instead.
      this.detachAll()
      splat = Loader.LoadFromArrayBuffer(buffer, this.scene)
    }

    this.splat = splat
    // The previous ordering is not valid for the new set; wait for a fresh sort.
    this.sortBaseline = this.renderer.renderProgram?.depthIndex ?? null
    this.sortRequestedAt = 0
    this.projectionDirty = true
    this.lastInstallMs = performance.now() - started
  }

  /**
   * Throw away the GL side and start a new renderer on the same canvas.
   *
   * gsplat.js keeps per-renderer state (program uniforms, splat texture, sort worker)
   * that does not survive being handed a different splat set: the new splats are drawn
   * at the old set's screen size, so every gaussian collapses into a dash. A fresh
   * renderer on the same canvas renders them correctly.
   */
  private recycleRenderer(): void {
    try {
      this.renderer.dispose()
    } catch {
      /* context already gone */
    }
    this.renderer = new WebGLRenderer(this.canvas, [])
    installDepthIndexUpload(this.renderer.gl)
    this.renderer.backgroundColor = BACKDROP
    this.scene = new Scene()
    this.splat = null
    this.nearFar = [0, 0]
    this.projectionDirty = true
    this.sortBaseline = null
    this.sortWorker = null
    this.sortPostedAt = 0
    this.sortRequestedAt = 0
  }

  /** Drop every splat from the scene, tracked or not. */
  private detachAll(): void {    for (const object of [...this.scene.objects]) {
      if (!(object instanceof Splat)) continue
      try {
        this.scene.removeObject(object)
      } catch {
        /* already detached */
      }
    }
    this.splat = null
  }

  clear(): void {
    this.detachAll()
    this.meta = null
    this.trajectory = null
    this.sortRequestedAt = 0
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

  /** Debug hook: pin the frustum until the scene changes. */
  setFrustum(near: number, far: number): void {
    this.camera.data.near = near
    this.camera.data.far = far
    this.nearFar = [near, far]
    this.renderer.setSize(this.canvas.width, this.canvas.height)
  }

  setQuality(quality: number): void {
    this.quality = quality
    this.projectionDirty = true
    this.resize(this.cssWidth, this.cssHeight, this.dpr)
  }

  private rebuild(): void {
    if (!this.meta) return
    this.trajectory = buildTrajectory(
      { focus_m: this.meta.focus_m, near_depth_m: this.meta.min_depth_m },
      this.shot,
    )
  }

  /**
   * Letterbox this scene into the stage, preserving its own pixel aspect.
   *
   * Each stage owns its canvas, so a crossfade can show a landscape and a portrait
   * scene at the same time without either one being stretched into the other's box.
   */
  fit(containerWidth: number, containerHeight: number, dpr: number): void {
    if (!this.meta) return
    const { width, height } = containSize(
      this.meta.width,
      this.meta.height,
      containerWidth,
      containerHeight,
    )
    this.canvas.style.width = `${width}px`
    this.canvas.style.height = `${height}px`
    this.resize(width, height, dpr)
  }

  /** Size the pixel buffer from this stage's own CSS box; intrinsics follow the scene. */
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

    // gsplat.js defaults to a 100 m far plane and its vertex shader culls anything
    // past it (`pos2d.z > pos2d.w`), which blacks out distant sky and terrain. Size
    // the frustum from the scene's own depth range instead; the splat pass writes no
    // depth buffer, so a large far costs nothing in precision.
    const near = Math.max(0.05, this.meta.min_depth_m * 0.05)
    const far = Math.max(500, (this.meta.max_depth_m + this.meta.focus_m) * 3)
    if (near !== this.nearFar[0] || far !== this.nearFar[1]) {
      this.camera.data.near = near
      this.camera.data.far = far
      this.nearFar = [near, far]
      this.projectionDirty = true
    }

    if (
      this.projectionDirty ||
      this.canvas.width !== pixelWidth ||
      this.canvas.height !== pixelHeight
    ) {
      this.renderer.setSize(pixelWidth, pixelHeight)
      this.projectionDirty = false
    }
  }

  /**
   * Cap the renderer's per-frame `viewProj` posts to the sort worker.
   *
   * gsplat posts the camera matrix on every render; at 120 Hz that asks a worker
   * that needs ~21 ms per 1.18 M-splat sort for twice the work it can do. The
   * worker already coalesces via a dirty flag, so dropping alternate posts only
   * bounds order freshness at the rate the sort can actually keep; the drawn
   * frame, its splats and its order are unchanged.
   */
  private throttleSortWorker(): void {
    const worker = this.renderer.renderProgram?.worker ?? null
    if (!worker || worker === this.sortWorker) return
    this.sortWorker = worker
    this.sortPostedAt = 0

    type PostMessage = (message: unknown, transfer?: Transferable[]) => void
    const post = worker.postMessage.bind(worker) as PostMessage
    const patched: PostMessage = (message, transfer) => {
      if (message && typeof message === 'object' && 'viewProj' in message) {
        const now = performance.now()
        if (now - this.sortPostedAt < SORT_POST_INTERVAL_MS) {
          this.sortDropped++
          return
        }
        this.sortPostedAt = now
        this.sortPosted++
      }
      if (transfer) post(message, transfer)
      else post(message)
    }
    ;(worker as unknown as { postMessage: PostMessage }).postMessage = patched
  }

  render(u: number, sway?: Sway): void {
    if (!this.trajectory || !this.splat) return
    const pose = this.trajectory.pose(u, sway)
    this.camera.position = new Vector3(pose.eye[0], pose.eye[1], pose.eye[2])
    this.camera.rotation = new Quaternion(
      pose.quaternion[0],
      pose.quaternion[1],
      pose.quaternion[2],
      pose.quaternion[3],
    )
    this.throttleSortWorker()
    this.syncFocalUniform()
    this.renderer.render(this.scene, this.camera)
  }

  /**
   * gsplat 1.2.9 sets the shader's `focal` uniform only when the program
   * initialises; a later `setSize` updates the projection matrix and viewport but
   * not `focal`. Resizing the drawing buffer therefore shrank the projection
   * while splats kept the old pixel size — they grew relative to the image. Sync
   * it from the live camera before every render so resolution scaling is a real
   * framebuffer change.
   */
  private syncFocalUniform(): void {
    const program = this.renderer.renderProgram
    if (!program) return
    const gl = this.renderer.gl
    gl.useProgram(program.program)
    const location = gl.getUniformLocation(program.program, 'focal')
    if (location) gl.uniform2f(location, this.camera.data.fx, this.camera.data.fy)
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
