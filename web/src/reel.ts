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

import { AdaptiveScale } from './adaptive-scale'
import type { GrainSettings } from './grain'
import { halfRefreshTarget } from './refresh-rate'
import { api, fetchSplat, type SceneInfo, type SceneMeta } from './api'
import { coverScale } from './layout'
import {
  crossfadeSeconds,
  DEFAULT_SHOT,
  SHOT_LIMITS,
  type ShotSettings,
  type Sway,
} from './motion'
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
  /** 95th-percentile frame time over the last ~120 frames. */
  frameP95: number
  /** Drawing-buffer scale actually in use (1 = native). */
  scale: number
  adaptive: boolean
  /** Frame rate the adaptive scaler is chasing: half the display refresh. */
  targetFps: number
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
  private readonly stages: [Stage, Stage, Stage]
  private front = 0
  /** The stage still holding the scene we came from, so "back" is instant. */
  private prevStage: number | null = null
  private prevId: string | null = null
  /** The stage the next scene is being (or has been) staged in. */
  private stagedStage: number | null = null
  private readonly hooks: ReelHooks

  private scenes: SceneInfo[] = []
  private readyIds: string[] = []
  private index = -1

  private shot: ShotSettings = { ...DEFAULT_SHOT }
  private fadeMs = crossfadeSeconds(DEFAULT_SHOT) * 1000
  private quality = 1
  private grain: GrainSettings = { intensity: 0.05, size: 1 }
  private adaptiveEnabled = true
  /**
   * Half the measured display refresh. Provisional 60 fps until the first rAF
   * cadence sample arrives, then 60 on a 120 Hz panel / 30 on a 60 Hz panel.
   */
  private halfTargetMs = 1000 / 60
  private readonly scaler = new AdaptiveScale({
    min: 0.5,
    max: 1,
    targetMs: 1000 / 60,
  })
  private renderNext = false
  private lastRafAt = 0
  private refreshProbed = false
  private readonly rafDeltas: number[] = []
  private loop = true

  private phase: Phase = 'boot'
  /** Set when something other than the shot clock changes the picture. */
  private needsDraw = true
  private shotStart = 0
  private crossStart = 0
  private pausedAt = 0
  private token = 0
  private forceCross = false

  private incomingId: string | null = null
  private incomingIndex: number | null = null
  /** Where the next transition should go; null means "wherever the replay order leads". */
  private targetIndex: number | null = null
  private shuffling = false
  private preparing = false
  private prepared = false
  private fallbackDip = false

  private readonly metas = new Map<string, SceneMeta>()
  private readonly buffers = new Map<string, ArrayBuffer>()
  private readonly inflight = new Map<string, Promise<ArrayBuffer>>()

  private lastFrame = 0
  private fps = 0
  private frameMs = 0
  private frameP95 = 0
  private readonly frameDeltas: number[] = []
  private statsAt = 0
  private readonly scrim: HTMLElement | null
  private readonly frame: HTMLElement

  /** Pointer-driven sway: an impulse that decays back to centre when the mouse stops. */
  private readonly sway: Sway = { x: 0, y: 0 }
  private readonly swayTarget: Sway = { x: 0, y: 0 }
  private lastPointer: { x: number; y: number } | null = null
  /** Opt-in: without it the pointer leaves the frame completely still. */
  private swayEnabled = false

  constructor(
    frame: HTMLElement,
    canvases: [HTMLCanvasElement, HTMLCanvasElement, HTMLCanvasElement],
    hooks: ReelHooks = {},
  ) {
    this.frame = frame
    this.hooks = hooks
    this.scrim = document.getElementById('scrim')
    this.stages = [
      new Stage(canvases[0], this.shot),
      new Stage(canvases[1], this.shot),
      new Stage(canvases[2], this.shot),
    ]
    window.addEventListener('resize', () => this.resize())
    window.addEventListener('pointermove', this.onPointerMove, { passive: true })
  }

  /** Turn pointer motion into a normalised impulse; stillness is handled by the decay. */
  private onPointerMove = (event: PointerEvent): void => {
    if (!this.swayEnabled) return
    if (this.lastPointer === null) {
      this.lastPointer = { x: event.clientX, y: event.clientY }
      return
    }
    const dx = (event.clientX - this.lastPointer.x) / Math.max(1, window.innerWidth)
    const dy = (event.clientY - this.lastPointer.y) / Math.max(1, window.innerHeight)
    this.lastPointer = { x: event.clientX, y: event.clientY }
    const gain = 2.5
    this.swayTarget.x = clamp(this.swayTarget.x + dx * gain, -1, 1)
    this.swayTarget.y = clamp(this.swayTarget.y + dy * gain, -1, 1)
  }

  /** Decay the impulse, then ease the applied offset toward it. */
  private updateSway(dt: number): void {
    const decay = Math.exp(-dt / 0.3)
    this.swayTarget.x *= decay
    this.swayTarget.y *= decay
    const follow = 1 - Math.exp(-dt / 0.07)
    this.sway.x += (this.swayTarget.x - this.sway.x) * follow
    this.sway.y += (this.swayTarget.y - this.sway.y) * follow
  }

  private get current(): Stage {
    return this.stages[this.front]
  }

  /** A stage that is neither showing nor holding the scene we came from. */
  private get freeStage(): number {
    for (let i = 0; i < this.stages.length; i++) {
      if (i !== this.front && i !== this.prevStage) return i
    }
    return (this.front + 1) % this.stages.length
  }

  /** The stage the next scene is staged in, if any. */
  private get staged(): Stage | null {
    return this.stagedStage === null ? null : this.stages[this.stagedStage]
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
      frameP95: this.frameP95,
      scale: this.quality,
      adaptive: this.adaptiveEnabled,
      targetFps: this.targetFps,
    }
  }

  async loadDefaults(): Promise<void> {
    try {
      const defaults = await api.defaults()
      const { shot, reel } = defaults
      this.shot = {
        axis: reel.axis,
        duration_s: reel.duration_s ?? shot.steps / shot.fps,
        drift_deg: reel.drift_deg ?? DEFAULT_SHOT.drift_deg,
        whip_s: shot.whip_frames / shot.fps,
        whip_deg: reel.whip_deg ?? shot.whip_angle,
        whip_ratio: shot.whip_ratio,
        // One knob drives both: the intro is the mirror of the whip.
        intro_s: shot.whip_frames / shot.fps,
      }
      this.fadeMs = crossfadeSeconds(this.shot) * 1000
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
    next.drift_deg = clamp(next.drift_deg, SHOT_LIMITS.drift_deg[0], SHOT_LIMITS.drift_deg[1])
    // The UI exposes a single whip length; its mirrored intro always matches it.
    if (patch.whip_s !== undefined) next.intro_s = next.whip_s
    this.shot = next
    this.fadeMs = crossfadeSeconds(next) * 1000
    for (const stage of this.stages) stage.setShot(next)
    this.needsDraw = true
  }

  /** Override the derived crossfade length (used by the e2e probes). */
  setFade(ms: number): void {
    this.fadeMs = clamp(ms, 0, 1500)
  }

  setLoop(loop: boolean): void {
    this.loop = loop
  }

  get renderScale(): number {
    return this.quality
  }

  get adaptive(): boolean {
    return this.adaptiveEnabled
  }

  get targetFps(): number {
    return Math.round(1000 / this.scaler.targetMs)
  }

  /** Set the exact drawing-buffer scale. Used by the manual slider (auto off). */
  setQuality(quality: number): void {
    this.applyQuality(clamp(quality, 0.5, 1))
  }

  /** Apply film-grain settings to every stage; repaint a paused frame once. */
  setGrain(settings: GrainSettings): void {
    this.grain = { ...settings }
    for (const stage of this.stages) stage.setGrain(this.grain)
    this.needsDraw = true
  }

  /** Toggle the automatic scaler. Enabling starts a fresh search from 100%. */
  setAdaptive(enabled: boolean): boolean {
    if (enabled === this.adaptiveEnabled) return enabled
    this.adaptiveEnabled = enabled
    if (enabled) {
      this.quality = this.scaler.reset()
      this.scaler.setTarget(this.halfTargetMs)
      this.applyQuality(this.quality)
    }
    return enabled
  }

  private applyQuality(quality: number): void {
    const clamped = clamp(quality, 0.5, 1)
    if (clamped === this.quality) return
    this.quality = clamped
    for (const stage of this.stages) stage.setQuality(clamped)
    this.resize()
  }

  togglePause(): void {
    this.needsDraw = true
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
    this.needsDraw = true
    this.setScrim(0)
    this.hooks.onNoticeHide?.()
  }

  next(): void {
    this.requestTransition(this.pickNext())
  }

  previous(): void {
    this.requestTransition(this.pickPrevious())
  }

  get shuffle(): boolean {
    return this.shuffling
  }

  /** Toggle shuffle; turning it on hops to a random scene straight away. */
  setShuffle(value: boolean): boolean {
    this.shuffling = value
    if (value && this.readyIds.length > 1) {
      this.requestTransition(this.pickNext())
    }
    return this.shuffling
  }

  get pointerSway(): boolean {
    return this.swayEnabled
  }

  /** Turn the pointer parallax on or off; off eases any live offset back to centre. */
  setPointerSway(enabled: boolean): boolean {
    this.swayEnabled = enabled
    // Forget the reference point so the first move after enabling is not a jump.
    this.lastPointer = null
    if (!enabled) {
      this.swayTarget.x = 0
      this.swayTarget.y = 0
    }
    this.needsDraw = true
    return this.swayEnabled
  }

  /** Start a transition to `target` now, skipping the rest of the current shot. */
  private requestTransition(target: number | null): void {
    if (target === null || target === this.index) return
    if (this.phase === 'crossfade' || this.phase === 'loading') return
    // Skipping while paused should play the new shot, not sit on it.
    if (this.phase === 'paused') this.togglePause()

    this.targetIndex = target
    this.forceCross = true
    if (this.prepared && this.incomingIndex !== target) this.discardPrepared()
    this.ensurePrepared()
  }

  /** Drop a staged scene that is no longer the requested target. */
  private discardPrepared(): void {
    if (this.stagedStage !== null) {
      const stage = this.stages[this.stagedStage]
      // Never drop the resident previous scene; just stop showing it.
      if (this.stagedStage !== this.prevStage) stage.clear()
      stage.setOpacity(0)
      stage.setVisible(false)
    }
    this.prepared = false
    this.stagedStage = null
    this.incomingId = null
    this.incomingIndex = null
  }

  private pickNext(): number | null {
    const count = this.readyIds.length
    if (count === 0) return null
    if (this.shuffling && count > 1) {
      let candidate = this.index
      for (let attempt = 0; attempt < 8 && candidate === this.index; attempt++) {
        candidate = Math.floor(Math.random() * count)
      }
      return candidate
    }
    const next = this.index + 1
    if (next < count) return next
    return this.loop ? 0 : null
  }

  private pickPrevious(): number | null {
    const count = this.readyIds.length
    if (count === 0) return null
    const previous = this.index - 1
    if (previous >= 0) return previous
    return this.loop ? count - 1 : null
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
      // A jump replaces the reel position: whichever stage was staged or fading
      // must go, otherwise it keeps compositing over the new scene.
      for (let i = 0; i < this.stages.length; i++) {
        if (i === this.front) continue
        this.stages[i].setOpacity(0)
        this.stages[i].setVisible(false)
      }
      this.prepared = false
      this.stagedStage = null
      this.incomingId = null
      this.incomingIndex = null
      this.prevStage = null
      this.prevId = null
      this.targetIndex = null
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

  /** Load the requested scene (or the natural next one) into the idle stage. */
  private ensurePrepared(): void {
    if (this.preparing || this.prepared) return
    const nextIndex = this.targetIndex ?? this.pickNext()
    if (nextIndex === null) return
    const id = this.readyIds[nextIndex]
    if (!id) return

    // Going back to the scene still resident in the previous stage costs nothing.
    if (this.reusePrevious(nextIndex)) return

    this.preparing = true
    this.incomingId = id
    this.incomingIndex = nextIndex
    const stageIndex = this.freeStage
    const stage = this.stages[stageIndex]

    let retry = false
    void (async () => {
      try {
        const meta = await this.metaFor(id)
        const buffer = await this.bufferFor(id)
        // Superseded while fetching (the user skipped somewhere else)?
        const superseded = this.targetIndex !== null && this.targetIndex !== nextIndex
        if (this.incomingId !== id || superseded || this.stagedStage !== null) {
          retry = superseded
          return
        }
        await stage.install(buffer)
        this.buffers.delete(id)
        stage.configure(meta, this.shot)
        this.stagedStage = stageIndex
        this.promote(stage)
        this.resize()
        this.prepared = true
      } catch (error) {
        this.incomingId = null
        this.targetIndex = null
        this.hooks.onError?.(`could not prepare ${id}: ${(error as Error).message}`)
      } finally {
        this.preparing = false
        if (retry && this.targetIndex !== null) this.ensurePrepared()
      }
    })()
  }

  /** Re-show the previous scene from its still-loaded stage, no decode needed. */
  private reusePrevious(target: number): boolean {
    if (this.prevStage === null || this.readyIds[target] !== this.prevId) return false
    const stage = this.stages[this.prevStage]
    if (!stage.hasContent) return false

    stage.setShot(this.shot)
    stage.invalidateSort() // re-order for the pose it is about to show
    this.stagedStage = this.prevStage
    this.incomingId = this.readyIds[target] ?? null
    this.incomingIndex = target
    this.promote(stage)
    this.prepared = true
    return true
  }

  /** Make a staged stage ready to fade in above the current one. */
  private promote(stage: Stage): void {
    stage.setOpacity(0)
    stage.setVisible(true)
    stage.canvas.style.zIndex = '2'
    this.current.canvas.style.zIndex = '1'
    this.resize()
  }

  private startCrossfade(now: number): void {
    this.phase = 'crossfade'
    this.crossStart = now
    this.forceCross = false
    this.staged?.setOpacity(0)
    this.staged?.setVisible(true)
    this.setScrim(0)
  }

  private commitCrossfade(): void {
    const outgoing = this.front
    const incoming = this.stagedStage ?? this.freeStage

    // Free the stage that held the scene *before* the outgoing one, unless we are
    // fading into it (that happens when going back).
    if (this.prevStage !== null && this.prevStage !== incoming) {
      this.stages[this.prevStage].clear()
      this.stages[this.prevStage].setVisible(false)
      this.stages[this.prevStage].setOpacity(0)
    }

    // Keep the outgoing scene resident so "back" can reuse it instantly.
    this.stages[outgoing].setVisible(false)
    this.stages[outgoing].setOpacity(0)

    this.prevStage = outgoing
    this.prevId = this.index >= 0 ? this.readyIds[this.index] ?? null : null
    this.front = incoming
    this.current.setOpacity(1)
    this.current.canvas.style.zIndex = '1'
    this.shotStart = this.crossStart
    if (this.incomingIndex !== null) this.index = this.incomingIndex
    this.stagedStage = null
    this.prepared = false
    this.incomingId = null
    this.incomingIndex = null
    this.targetIndex = null
    this.fallbackDip = false
    this.phase = 'playing'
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

    // Estimate the display interval from the rAF cadence, then render every
    // other callback. No scheduler: the adaptive target is simply half refresh.
    const rafDelta = this.lastRafAt ? now - this.lastRafAt : 0
    this.lastRafAt = now
    if (!this.refreshProbed && rafDelta > 0 && rafDelta < 100) {
      this.rafDeltas.push(rafDelta)
      if (this.rafDeltas.length >= 20) {
        this.halfTargetMs = halfRefreshTarget(this.rafDeltas)
        this.scaler.setTarget(this.halfTargetMs)
        this.refreshProbed = true
      }
    }

    // Render every other callback: half the display refresh.
    this.renderNext = !this.renderNext
    if (!this.renderNext) return

    // A paused or idle reel is a still image: redrawing it every frame only
    // re-clears the canvas, re-posts the same view matrix and re-draws 1.18 M
    // gaussians the compositor already has. Draw when the shot is moving, when
    // pointer sway has not settled, or when something explicitly invalidated
    // the picture (seek, resize, quality change).
    const animating =
      this.phase === 'playing' || this.phase === 'fadein' || this.phase === 'crossfade'
    const swaying =
      this.swayEnabled &&
      (Math.abs(this.sway.x) > 1e-4 ||
        Math.abs(this.sway.y) > 1e-4 ||
        Math.abs(this.swayTarget.x) > 1e-4 ||
        Math.abs(this.swayTarget.y) > 1e-4)
    const drawFrame = animating || this.needsDraw || swaying

    const delta = drawFrame && this.lastFrame ? now - this.lastFrame : 16.7
    this.lastFrame = now
    if (drawFrame) {
      this.frameDeltas.push(delta)
      if (this.frameDeltas.length > 120) this.frameDeltas.shift()
      if (this.adaptiveEnabled) {
        const scale = this.scaler.push(now, delta, this.phase)
        if (scale !== null) this.applyQuality(scale)
      }
    }
    this.updateSway(Math.min(0.1, delta / 1000))
    if (now - this.statsAt > 250) {
      this.statsAt = now
      const sorted = [...this.frameDeltas].sort((a, b) => a - b)
      const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]
      this.frameMs = sorted.length > 0 ? at(0.5) : delta
      this.frameP95 = sorted.length > 0 ? at(0.95) : delta
      this.fps = this.frameMs > 0 ? 1000 / this.frameMs : 0
      this.hooks.onStats?.(this.stats)
    }

    if (!drawFrame) return
    this.advance(now)
    this.draw(now)
    this.needsDraw = false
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

    // Stage the next scene early so a skip is a fade, not a load.
    const prepareAt = Math.max(0.1, (duration - fade - 800) / Math.max(1, duration))
    const u = (now - this.shotStart) / Math.max(1, duration)
    if (u >= prepareAt || this.forceCross) this.ensurePrepared()

    const ready = this.prepared && (this.staged?.sorted ?? false) && (this.staged?.hasTrajectory ?? false)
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

    // The staged stage must publish its splat data and a view matrix before its
    // sort can land; it stays invisible (opacity 0) at u=0 until the fade begins.
    // That publish skips the clear/draw, so waiting for the ordering costs no
    // visible-scene render.
    const staged = this.staged
    let blend = 0
    if (staged && staged.hasContent && staged.hasTrajectory) {
      if (crossfading) {
        blend = clamp((now - this.crossStart) / fade, 0, 1)
        // At blend 0 the incoming canvas is fully transparent, so its first frame
        // would be a full scene render that cannot contribute a pixel. At blend 1
        // the outgoing canvas is fully covered. Skip those two edge frames; every
        // frame in between still draws both scenes.
        if (blend > 0) {
          staged.render(clamp((now - this.crossStart) / duration, 0, 1), this.sway)
        }
        staged.setOpacity(blend)
      } else if (!staged.sorted) {
        staged.requestSort(now, this.sway)
      }
    }

    if (this.current.hasContent && (!crossfading || blend < 1)) {
      this.current.render(this.currentU(now), this.sway)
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
    // The viewer is the window. Every stage's canvas fills it and each scene covers
    // that surface from its own metadata, so incoming and outgoing shots can have
    // different aspect ratios without either being stretched or letterboxed during
    // the crossfade — and each renders exactly the pixels the window can show.
    const stageWidth = this.frame.clientWidth || window.innerWidth
    const stageHeight = this.frame.clientHeight || window.innerHeight
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    for (const stage of this.stages) stage.fit(stageWidth, stageHeight, dpr)
    // Resizing a canvas throws away its contents, even while paused.
    this.needsDraw = true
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
        ? this.current.meta.f_px *
          coverScale(
            this.current.meta.width,
            this.current.meta.height,
            this.current.canvas.width,
            this.current.canvas.height,
          )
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
      fadeMs: Math.round(this.fadeMs),
      scale: this.quality,
      frameP95: this.frameP95,
      adaptive: this.adaptiveEnabled,
      adaptiveTargetMs: Math.round(this.scaler.targetMs * 100) / 100,
      shuffle: this.shuffling,
      pointerSway: this.swayEnabled,
      sway: { x: Number(this.sway.x.toFixed(4)), y: Number(this.sway.y.toFixed(4)) },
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
        incomingOpacity: this.staged?.canvas.style.opacity ?? '0',
        incomingVisible: this.staged?.canvas.style.visibility ?? 'hidden',
        installMs: Math.round(this.staged?.lastInstallMs ?? 0),
        previousResident: this.prevStage !== null && this.stages[this.prevStage].hasContent,
      },
    }
  }
}
