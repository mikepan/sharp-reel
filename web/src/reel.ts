/**
 * Reel engine: keeps two rendering stages alive so the outgoing and incoming scene
 * can be drawn at the same time and crossfaded.
 *
 * Frame lifecycle:
 *
 *   loading -> fade-in -> playing -> crossfade -> playing (roles swapped) ...
 *
 * A crossfade is a real blend of two live renders, not a dip to black: the outgoing
 * shot keeps moving through its whip while the incoming shot starts its intro, and the
 * incoming canvas' opacity ramps 0 -> 1. Each stage has its own gsplat.js renderer, so
 * each has its own depth sort — the two images never occlude one another.
 *
 * If the incoming stage is not sorted in time the reel holds the outgoing frame and,
 * after a grace period, falls back to a black dip so it can never stall visibly.
 */

import { api, fetchSplat, type SceneInfo, type SceneMeta } from './api'
import { DEFAULT_SHOT, SHOT_LIMITS, type ShotSettings } from './motion'
import { Stage } from './stage'

type Phase =
  | 'boot'
  | 'loading'
  | 'fadein'
  | 'playing'
  | 'crossfade'
  | 'paused'
  | 'idle'
  | 'empty'

export interface ReelStats {
  fps: number
  frameMs: number
  u: number
  paused: boolean
  splats: number
  phase: Phase
  crossfading: boolean
}

export interface ReelHooks {
  onScenes?: (scenes: SceneInfo[], queued: number) => void
  onShot?: (meta: SceneMeta | null, index: number, total: number) => void
  onNotice?: (title: string, detail: string, progress: number | null) => void
  onNoticeHide?: () => void
  onStats?: (stats: ReelStats) => void
  onError?: (message: string) => void
}

const clamp = (value: number, min: number, max: number) =>
  value < min ? min : value > max ? max : value

/** How long to wait for a late incoming scene before falling back to a black dip. */
const CROSSFADE_GRACE_MS = 1500

export class Reel {
  private readonly stages: [Stage, Stage]
  private front = 0
  private readonly hooks: ReelHooks

  private scenes: SceneInfo[] = []
  private readyIds: string[] = []
  private index = -1

  private shot: ShotSettings = { ...DEFAULT_SHOT }
  private fadeMs = 300
  private quality = 1
  private loop = true

  private phase: Phase = 'boot'
  private shotStart = 0
  private crossStart = 0
  private pausedAt = 0
  private token = 0
  private forceCross = false

  private incomingId: string | null = null
  private incomingIndex: number | null = null
  private preparing = false
  private prepared = false
  private fallbackDip = false

  private readonly metas = new Map<string, SceneMeta>()
  private readonly buffers = new Map<string, ArrayBuffer>()
  private readonly inflight = new Map<string, Promise<ArrayBuffer>>()

  private lastFrame = 0
  private fps = 0
  private frameMs = 0
  private statsAt = 0
  private readonly scrim: HTMLElement | null
  private readonly frame: HTMLElement

  constructor(frame: HTMLElement, canvases: [HTMLCanvasElement, HTMLCanvasElement], hooks: ReelHooks = {}) {
    this.frame = frame
    this.hooks = hooks
    this.scrim = document.getElementById('scrim')
    this.stages = [new Stage(canvases[0], this.shot), new Stage(canvases[1], this.shot)]
    window.addEventListener('resize', () => this.resize())
  }

  private get current(): Stage {
    return this.stages[this.front]
  }

  private get incoming(): Stage {
    return this.stages[1 - this.front]
  }

  // ------------------------------------------------------------------ setup
  get settings(): ShotSettings {
    return { ...this.shot }
  }

  get stats(): ReelStats {
    return {
      fps: this.fps,
      frameMs: this.frameMs,
      u: this.currentU(),
      paused: this.phase === 'paused',
      splats: this.current.meta?.splats ?? 0,
      phase: this.phase,
      crossfading: this.phase === 'crossfade',
    }
  }

  async loadDefaults(): Promise<void> {
    try {
      const defaults = await api.defaults()
      const { shot, reel } = defaults
      this.shot = {
        axis: reel.axis,
        duration_s: reel.duration_s ?? shot.steps / shot.fps,
        whip_s: shot.whip_frames / shot.fps,
        whip_deg: shot.whip_angle,
        whip_ratio: shot.whip_ratio,
        intro_s: shot.intro_frames / shot.fps,
        max_disparity: shot.max_disparity,
      }
      this.fadeMs = reel.fade_ms
      this.loop = reel.loop
    } catch {
      /* defaults are a nicety; the built-in ones are already correct */
    }
  }

  async start(): Promise<void> {
    await this.refreshScenes()
    if (this.readyIds.length > 0) {
      void this.startInitial(0)
    } else {
      this.phase = 'empty'
      this.hooks.onNotice?.('waiting for splats', 'the server is still building the cache', null)
    }
    requestAnimationFrame(this.tick)
  }

  async refreshScenes(): Promise<void> {
    try {
      const { scenes, queued } = await api.scenes()
      this.scenes = scenes
      const previous = this.readyIds[this.index]
      this.readyIds = scenes.filter((scene) => scene.ready).map((scene) => scene.id)
      this.hooks.onScenes?.(scenes, queued)

      if (this.phase === 'empty' && this.readyIds.length > 0) {
        void this.startInitial(0)
      } else if (previous) {
        const moved = this.readyIds.indexOf(previous)
        if (moved >= 0) this.index = moved
      }
    } catch (error) {
      this.hooks.onError?.(`cannot reach the server: ${(error as Error).message}`)
    }
  }

  // ------------------------------------------------------------------ shots
  applyShot(patch: Partial<ShotSettings>): void {
    const next = { ...this.shot, ...patch }
    next.duration_s = clamp(next.duration_s, SHOT_LIMITS.duration_s[0], SHOT_LIMITS.duration_s[1])
    next.whip_s = clamp(next.whip_s, SHOT_LIMITS.whip_s[0], SHOT_LIMITS.whip_s[1])
    next.whip_deg = clamp(next.whip_deg, SHOT_LIMITS.whip_deg[0], SHOT_LIMITS.whip_deg[1])
    next.whip_ratio = clamp(next.whip_ratio, SHOT_LIMITS.whip_ratio[0], SHOT_LIMITS.whip_ratio[1])
    next.intro_s = clamp(next.intro_s, SHOT_LIMITS.intro_s[0], SHOT_LIMITS.intro_s[1])
    next.max_disparity = clamp(
      next.max_disparity,
      SHOT_LIMITS.max_disparity[0],
      SHOT_LIMITS.max_disparity[1],
    )
    this.shot = next
    for (const stage of this.stages) stage.setShot(next)
  }

  setFade(ms: number): void {
    this.fadeMs = clamp(ms, 0, 1500)
  }

  setLoop(loop: boolean): void {
    this.loop = loop
  }

  setQuality(quality: number): void {
    this.quality = clamp(quality, 0.4, 1.5)
    for (const stage of this.stages) stage.setQuality(this.quality)
    this.resize()
  }

  togglePause(): void {
    if (this.phase === 'playing') {
      this.pausedAt = performance.now() - this.shotStart
      this.phase = 'paused'
    } else if (this.phase === 'paused') {
      this.shotStart = performance.now() - this.pausedAt
      this.phase = 'playing'
    } else if (this.phase === 'idle') {
      void this.startInitial(this.index >= 0 ? this.index : 0)
    }
  }

  seek(u: number): void {
    if (!this.current.hasTrajectory) return
    if (this.phase === 'crossfade') this.commitCrossfade()
    this.pausedAt = clamp(u, 0, 1) * this.shot.duration_s * 1000
    this.phase = 'paused'
    this.setScrim(0)
    this.hooks.onNoticeHide?.()
  }

  next(): void {
    if (this.peekNext() === null) return
    this.forceCross = true
    this.ensurePrepared()
  }

  // --------------------------------------------------------------- playback
  private async startInitial(index: number): Promise<void> {
    const id = this.readyIds[index]
    if (!id) return
    const token = ++this.token
    this.phase = 'loading'
    this.hooks.onNotice?.('loading gaussians', this.scenes.find((s) => s.id === id)?.name ?? '', 0)

    try {
      const meta = await this.metaFor(id)
      const buffer = await this.bufferFor(id, (fraction) => {
        if (token === this.token) {
          const name = this.scenes.find((s) => s.id === id)?.name ?? ''
          this.hooks.onNotice?.('loading gaussians', `${name} · ${Math.round(fraction * 100)}%`, fraction)
        }
      })
      if (token !== this.token) return

      const stage = this.current
      await stage.install(buffer)
      // The decode transfers the payload to the worker, so it is detached now.
      this.buffers.delete(id)
      stage.configure(meta, this.shot)
      this.index = index
      this.resize()
      stage.setVisible(true)
      stage.setOpacity(1)
      this.hooks.onShot?.(meta, index, this.readyIds.length)
      this.hooks.onNoticeHide?.()
      this.phase = 'fadein'
      this.setScrim(1)
      this.shotStart = performance.now()
      this.forceCross = false
    } catch (error) {
      if (token !== this.token) return
      this.hooks.onError?.(`could not load ${id}: ${(error as Error).message}`)
      this.phase = 'idle'
    }
  }

  private peekNext(): number | null {
    if (this.readyIds.length === 0) return null
    const next = this.index + 1
    if (next < this.readyIds.length) return next
    return this.loop ? 0 : null
  }

  /** Load the next scene into the idle stage, ready for a crossfade. */
  private ensurePrepared(): void {
    if (this.preparing || this.prepared) return
    const nextIndex = this.peekNext()
    if (nextIndex === null) return
    const id = this.readyIds[nextIndex]
    if (!id) return
    this.preparing = true
    this.incomingId = id
    this.incomingIndex = nextIndex

    void (async () => {
      try {
        const meta = await this.metaFor(id)
        const buffer = await this.bufferFor(id)
        // Guard against a jump/change while we were fetching.
        if (this.incomingId !== id) return
        const stage = this.incoming
        await stage.install(buffer)
        this.buffers.delete(id)
        stage.configure(meta, this.shot)
        stage.setOpacity(0)
        stage.setVisible(true)
        // The incoming layer must sit above the outgoing one for the fade to show.
        stage.canvas.style.zIndex = '2'
        this.current.canvas.style.zIndex = '1'
        this.resize()
        this.prepared = true
      } catch (error) {
        this.incomingId = null
        this.hooks.onError?.(`could not prepare ${id}: ${(error as Error).message}`)
      } finally {
        this.preparing = false
      }
    })()
  }

  private startCrossfade(now: number): void {
    this.phase = 'crossfade'
    this.crossStart = now
    this.forceCross = false
    this.incoming.setOpacity(0)
    this.incoming.setVisible(true)
    this.setScrim(0)
  }

  private commitCrossfade(): void {
    const outgoing = this.current
    outgoing.setVisible(false)
    outgoing.setOpacity(0)
    outgoing.clear()

    this.front = 1 - this.front
    this.current.setOpacity(1)
    this.shotStart = this.crossStart
    this.prepared = false
    this.incomingId = null
    this.fallbackDip = false
    this.phase = 'playing'
    if (this.incomingIndex !== null) this.index = this.incomingIndex
    this.hooks.onShot?.(this.current.meta, this.index, this.readyIds.length)
  }

  // -------------------------------------------------------------- data cache
  private async metaFor(id: string): Promise<SceneMeta> {
    const cached = this.metas.get(id)
    if (cached) return cached
    const meta = await api.meta(id)
    this.metas.set(id, meta)
    return meta
  }

  private async bufferFor(
    id: string,
    onProgress?: (fraction: number) => void,
  ): Promise<ArrayBuffer> {
    const cached = this.buffers.get(id)
    if (cached) {
      onProgress?.(1)
      return cached
    }
    let pending = this.inflight.get(id)
    if (!pending) {
      pending = fetchSplat(id, onProgress ? (fraction) => onProgress(fraction) : undefined)
      this.inflight.set(id, pending)
      pending.finally(() => this.inflight.delete(id))
    }
    const buffer = await pending
    this.rememberBuffer(id, buffer)
    return buffer
  }

  private rememberBuffer(id: string, buffer: ArrayBuffer): void {
    this.buffers.set(id, buffer)
    const keep = new Set([id, this.readyIds[this.index], this.incomingId ?? ''])
    while (this.buffers.size > 3) {
      const oldest = this.buffers.keys().next().value as string | undefined
      if (!oldest || keep.has(oldest)) break
      this.buffers.delete(oldest)
    }
  }

  // ------------------------------------------------------------------ render
  private tick = (now: number): void => {
    requestAnimationFrame(this.tick)
    const delta = this.lastFrame ? now - this.lastFrame : 16.7
    this.lastFrame = now
    this.frameMs = this.frameMs ? this.frameMs * 0.9 + delta * 0.1 : delta
    if (now - this.statsAt > 250) {
      this.statsAt = now
      this.fps = this.frameMs > 0 ? 1000 / this.frameMs : 0
      this.hooks.onStats?.(this.stats)
    }

    this.advance(now)
    this.draw(now)
  }

  private advance(now: number): void {
    const duration = this.shot.duration_s * 1000
    const fade = Math.min(this.fadeMs, duration)
    const crossAt = this.shotStart + duration - fade

    if (this.phase === 'fadein') {
      const t = (now - this.shotStart) / Math.max(1, this.fadeMs)
      this.setScrim(1 - t)
      if (t >= 1) {
        this.phase = 'playing'
        this.setScrim(0)
      }
      return
    }

    if (this.phase !== 'playing') return

    // Start preparing the next scene early enough for the sort to land.
    const prepareAt = Math.max(0.1, (duration - fade - 800) / Math.max(1, duration))
    const u = (now - this.shotStart) / Math.max(1, duration)
    if (u >= prepareAt || this.forceCross) this.ensurePrepared()

    const ready = this.prepared && this.incoming.sorted && this.incoming.hasTrajectory
    if ((now >= crossAt || this.forceCross) && ready) {
      this.startCrossfade(now)
      return
    }

    if (now >= duration && !ready) {
      // Late after the shot ended: hold, then dip to black so nothing hangs.
      if (now - (this.shotStart + duration) > CROSSFADE_GRACE_MS && !this.fallbackDip) {
        this.fallbackDip = true
        this.setScrim(1)
      }
    }
  }

  private draw(now: number): void {
    const duration = Math.max(1, this.shot.duration_s * 1000)
    const fade = Math.max(1, Math.min(this.fadeMs, duration))
    const crossfading = this.phase === 'crossfade'

    // The incoming stage must draw at least once for its own sort to land; it stays
    // invisible (opacity 0) at u=0 until the fade begins, so that costs a frame or two.
    if (this.incoming.hasContent && this.incoming.hasTrajectory) {
      if (crossfading) {
        const t = clamp((now - this.crossStart) / fade, 0, 1)
        this.incoming.render(clamp((now - this.crossStart) / duration, 0, 1))
        this.incoming.setOpacity(t)
      } else if (!this.incoming.sorted) {
        this.incoming.render(0)
      }
    }

    if (this.current.hasContent) {
      this.current.render(this.currentU(now))
    }

    if (crossfading && now - this.crossStart >= fade) this.commitCrossfade()
  }

  private currentU(now = performance.now()): number {
    const duration = Math.max(1, this.shot.duration_s * 1000)
    if (this.phase === 'paused') return clamp(this.pausedAt / duration, 0, 1)
    if (this.phase === 'playing' || this.phase === 'crossfade') {
      return clamp((now - this.shotStart) / duration, 0, 1)
    }
    if (this.phase === 'idle') return 1
    return 0
  }

  private setScrim(value: number): void {
    if (this.scrim) this.scrim.style.opacity = String(clamp(value, 0, 1))
  }

  private resize(): void {
    const meta = this.current.meta
    if (!meta) return
    const stageWidth = this.frame.parentElement?.clientWidth || window.innerWidth
    const stageHeight = this.frame.parentElement?.clientHeight || window.innerHeight
    const aspect = meta.width / meta.height

    let cssWidth = stageWidth
    let cssHeight = cssWidth / aspect
    if (cssHeight > stageHeight) {
      cssHeight = stageHeight
      cssWidth = cssHeight * aspect
    }
    cssWidth = Math.max(2, Math.round(cssWidth))
    cssHeight = Math.max(2, Math.round(cssHeight))

    this.frame.style.width = `${cssWidth}px`
    this.frame.style.height = `${cssHeight}px`

    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    for (const stage of this.stages) stage.resize(cssWidth, cssHeight, dpr)
  }

  /** Snapshot of everything that determines the current image (used by tests). */
  debugState(): Record<string, unknown> {
    const u = this.currentU()
    const pose = this.current.poseAt(u)
    return {
      u,
      phase: this.phase,
      eye: pose?.eye ?? null,
      view: pose?.view ?? null,
      quaternion: pose?.quaternion ?? null,
      fx: this.current.canvas.width > 0 && this.current.meta
        ? this.current.meta.f_px * (this.current.canvas.height / this.current.meta.height)
        : null,
      canvas: [this.current.canvas.width, this.current.canvas.height],
      frame: [this.frame.clientWidth, this.frame.clientHeight],
      frames: pose ? this.current.meta?.splats ?? null : null,
      shot: this.shot,
      meta: this.current.meta
        ? {
            width: this.current.meta.width,
            height: this.current.meta.height,
            f_px: this.current.meta.f_px,
            focus_m: this.current.meta.focus_m,
            amp_scale: this.current.meta.amp_scale,
            name: this.current.meta.name,
          }
        : null,
      scrim: this.scrim?.style.opacity ?? 'n/a',
      stages: this.stages.map((stage, i) => ({
        index: i,
        front: i === this.front,
        name: stage.meta?.name ?? null,
        opacity: stage.canvas.style.opacity,
        visibility: stage.canvas.style.visibility,
        zIndex: stage.canvas.style.zIndex,
      })),
      crossfade: {
        prepared: this.prepared,
        incomingOpacity: this.incoming.canvas.style.opacity,
        incomingVisible: this.incoming.canvas.style.visibility,
        installMs: Math.round(this.incoming.lastInstallMs),
      },
    }
  }
}
