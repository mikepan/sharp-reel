import './styles.css'

import { subscribeEvents, type SceneInfo } from './api'
import { Grain } from './grain'
import { DEFAULT_SHOT, type ShotSettings } from './motion'
import { Reel, type ReelStats } from './reel'

const $ = <T extends HTMLElement>(id: string): T => {
  const element = document.getElementById(id)
  if (!element) throw new Error(`missing #${id}`)
  return element as T
}

const frame = $('view-frame')
const canvasA = $<HTMLCanvasElement>('view-a')
const canvasB = $<HTMLCanvasElement>('view-b')
const canvasC = $<HTMLCanvasElement>('view-c')
const stateBox = $('state')
const stateTitle = $('state-title')
const stateDetail = $('state-detail')
const barFill = $('bar-fill')
const hudName = $('hud-name')
const hudCounter = $('hud-counter')
const hudStats = $('hud-stats')
const hudDot = $('hud-dot')
const btnBack = $<HTMLButtonElement>('btn-back')
const btnNext = $<HTMLButtonElement>('btn-next')
const btnShuffle = $<HTMLButtonElement>('btn-shuffle')
const btnSettings = $<HTMLButtonElement>('btn-settings')
const btnClose = $<HTMLButtonElement>('btn-close')
const panel = $('panel')
const panelFoot = $('panel-foot')
const errorBox = $('error')

const duration = $<HTMLInputElement>('duration')
const whip = $<HTMLInputElement>('whip')
const whipAngle = $<HTMLInputElement>('whip-angle')
const whipRatio = $<HTMLInputElement>('whip-ratio')
const drift = $<HTMLInputElement>('drift')
const quality = $<HTMLInputElement>('quality')
const grainIntensity = $<HTMLInputElement>('grain')
const grainSize = $<HTMLInputElement>('grain-size')
const loop = $<HTMLInputElement>('loop')
const hideUi = $<HTMLInputElement>('hide-ui')
const pointerSway = $<HTMLInputElement>('pointer-sway')
const adaptive = $<HTMLInputElement>('adaptive')

const outDuration = $<HTMLOutputElement>('out-duration')
const outWhip = $<HTMLOutputElement>('out-whip')
const outWhipAngle = $<HTMLOutputElement>('out-whip-angle')
const outWhipRatio = $<HTMLOutputElement>('out-whip-ratio')
const outDrift = $<HTMLOutputElement>('out-drift')
const outQuality = $<HTMLOutputElement>('out-quality')
const outEffective = $<HTMLOutputElement>('out-effective')
const outGrain = $<HTMLOutputElement>('out-grain')
const outGrainSize = $<HTMLOutputElement>('out-grain-size')

const grain = new Grain()

const reel = new Reel(frame, [canvasA, canvasB, canvasC], {
  onScenes: (scenes, queued) => updateSceneSummary(scenes, queued),
  onShot: (meta, index, total) => {
    if (meta) hudName.textContent = meta.name
    hudCounter.textContent = `${index + 1} / ${total}`
  },
  onNotice: (title, detail, progress) => {
    stateBox.hidden = false
    stateTitle.textContent = title
    stateDetail.textContent = detail
    barFill.style.width = progress === null ? '100%' : `${Math.round(progress * 100)}%`
    barFill.style.opacity = progress === null ? '0.35' : '1'
  },
  onNoticeHide: () => {
    stateBox.hidden = true
  },
  onStats: (stats) => renderStats(stats),
  onError: (message) => showError(message),
})

document.title = 'SHARP · live reel'
;(window as unknown as { __reel: Reel }).__reel = reel

function renderStats(stats: ReelStats): void {
  hudStats.textContent = `${stats.fps.toFixed(0)} fps · p95 ${stats.frameP95.toFixed(
    1,
  )} ms · ${(stats.splats / 1e6).toFixed(2)} M splats · ${Math.round(stats.scale * 100)}%`
  if (stats.adaptive) {
    quality.value = String(stats.scale)
    outQuality.textContent = `${Math.round(stats.scale * 100)}%`
    outEffective.textContent = `auto · ${stats.targetFps} fps target`
  }
  hudDot.classList.toggle('paused', stats.paused)
}

let errorTimer = 0
function showError(message: string): void {
  errorBox.hidden = false
  errorBox.textContent = message
  window.clearTimeout(errorTimer)
  errorTimer = window.setTimeout(() => {
    errorBox.hidden = true
  }, 9000)
}

function updateSceneSummary(scenes: SceneInfo[], queued: number): void {
  const ready = scenes.filter((scene) => scene.ready).length
  const building = scenes.length - ready
  panelFoot.textContent =
    `${ready} of ${scenes.length} scenes cached` +
    (building > 0 ? ` · ${building} building${queued ? ` (${queued} queued)` : ''}` : '') +
    `\n${scenes.reduce((sum, scene) => sum + scene.splats, 0) / 1e6 > 0
      ? `${(scenes.reduce((sum, scene) => sum + scene.splats, 0) / 1e6).toFixed(1)} M gaussians served from cache`
      : 'cache is empty'}`
  if (building > 0 && ready === 0) {
    stateBox.hidden = false
    stateTitle.textContent = 'building splats'
    stateDetail.textContent = `${building} scene${building === 1 ? '' : 's'} still processing`
  }
}

// ------------------------------------------------------------------ controls
/** Readouts come from the applied shot, not the slider positions: the defaults are
 *  7/30 s, which no input step can represent exactly, and clamping should be visible. */
function syncOutputs(): void {
  const shot = reel.settings
  outDuration.textContent = `${shot.duration_s.toFixed(1)} s`
  outWhip.textContent = `${shot.whip_s.toFixed(2)} s`
  outWhipAngle.textContent = `${Math.round(shot.whip_deg)}°`
  outWhipRatio.textContent = `${Math.round(shot.whip_ratio)}×`
  outDrift.textContent = `${shot.drift_deg.toFixed(1)}°`
  outQuality.textContent = `${Math.round(reel.renderScale * 100)}%`
  outEffective.textContent = reel.adaptive ? `auto · ${reel.targetFps} fps target` : 'manual'
}

function syncGrain(): void {
  const { intensity, size } = grain.current
  outGrain.textContent = `${Math.round(intensity * 100)}%`
  outGrainSize.textContent = `${size.toFixed(1)} px`
  reel.setGrain(grain.current)
}

/** Show a shot in the panel and apply it verbatim (no slider quantisation). */
function setControls(shot: ShotSettings): void {
  duration.value = String(shot.duration_s)
  whip.value = String(shot.whip_s)
  whipAngle.value = String(shot.whip_deg)
  whipRatio.value = String(shot.whip_ratio)
  drift.value = String(shot.drift_deg)
  highlightAxis(shot.axis)
  reel.applyShot(shot)
  syncOutputs()
}

function highlightAxis(axis: 'horizontal' | 'vertical'): void {
  panel.querySelectorAll<HTMLButtonElement>('#seg-axis button').forEach((button) => {
    button.classList.toggle('active', button.dataset.axis === axis)
  })
}

/** Axis changes are explicit clicks, so they pass the exact current axis value. */
function setAxis(axis: 'horizontal' | 'vertical'): void {
  highlightAxis(axis)
  reel.applyShot({ axis })
}

// Each slider patches only its own field, so untouched values keep full precision
// (the defaults are 7/30 s, which no display step can represent exactly).
const sliders: Array<[HTMLInputElement, keyof ShotSettings]> = [
  [duration, 'duration_s'],
  [whip, 'whip_s'],
  [whipAngle, 'whip_deg'],
  [whipRatio, 'whip_ratio'],
  [drift, 'drift_deg'],
]

for (const [input, field] of sliders) {
  input.addEventListener('input', () => {
    reel.applyShot({ [field]: Number(input.value) } as Partial<ShotSettings>)
    syncOutputs()
  })
}

quality.addEventListener('input', () => {
  reel.setQuality(Number(quality.value))
  syncOutputs()
})

adaptive.addEventListener('change', () => {
  const on = adaptive.checked
  reel.setAdaptive(on)
  quality.disabled = on
  quality.value = String(reel.renderScale)
  syncOutputs()
})

grainIntensity.addEventListener('input', () => {
  grain.set({ intensity: Number(grainIntensity.value) })
  syncGrain()
})

grainSize.addEventListener('input', () => {
  grain.set({ size: Number(grainSize.value) })
  syncGrain()
})

loop.addEventListener('change', () => {
  reel.setLoop(loop.checked)
})

hideUi.addEventListener('change', () => {
  document.body.classList.toggle('hide-ui', hideUi.checked)
})

pointerSway.addEventListener('change', () => {
  reel.setPointerSway(pointerSway.checked)
})

panel.querySelectorAll<HTMLButtonElement>('#seg-axis button').forEach((button) => {
  button.addEventListener('click', () => setAxis(button.dataset.axis === 'vertical' ? 'vertical' : 'horizontal'))
})

/** Presets are whole shots minus the axis: the track keeps whichever orientation is set. */
const PRESETS: Record<string, ShotSettings> = {
  slow: {
    axis: 'horizontal',
    duration_s: 8,
    whip_s: 2,
    whip_deg: 5,
    whip_ratio: 1,
    intro_s: 2,
    drift_deg: 0,
  },
  fast: {
    axis: 'horizontal',
    duration_s: 3,
    whip_s: 0.1,
    whip_deg: 20,
    whip_ratio: 30,
    intro_s: 0.1,
    drift_deg: 0,
  },
}

/** The shot the viewer actually started with, so `default` means "startup settings". */
let bootShot: ShotSettings = { ...DEFAULT_SHOT }

panel.querySelectorAll<HTMLButtonElement>('[data-preset]').forEach((button) => {
  button.addEventListener('click', () => {
    const name = button.dataset.preset ?? ''
    const preset = name === 'default' ? bootShot : PRESETS[name]
    if (preset) setControls({ ...preset, axis: reel.settings.axis })
  })
})

btnBack.addEventListener('click', () => reel.previous())
btnNext.addEventListener('click', () => reel.next())
btnShuffle.addEventListener('click', () => {
  const on = reel.setShuffle(!reel.shuffle)
  btnShuffle.classList.toggle('active', on)
  btnShuffle.setAttribute('aria-pressed', String(on))
})
btnSettings.addEventListener('click', () => {
  panel.hidden = !panel.hidden
})
btnClose.addEventListener('click', () => {
  panel.hidden = true
})

// ------------------------------------------------------------------ keyboard
window.addEventListener('keydown', (event) => {
  if (event.target instanceof HTMLInputElement) return
  if (event.code === 'Space') {
    event.preventDefault()
    reel.togglePause()
  } else if (event.key === 'n' || event.key === 'N' || event.key === 'ArrowRight') {
    event.preventDefault()
    reel.next()
  } else if (event.key === 'p' || event.key === 'P' || event.key === 'ArrowLeft') {
    event.preventDefault()
    reel.previous()
  } else if (event.key === 's' || event.key === 'S') {
    panel.hidden = !panel.hidden
  } else if (event.key === 'h' || event.key === 'H') {
    hideUi.checked = !hideUi.checked
    document.body.classList.toggle('hide-ui', hideUi.checked)
  }
})

// ---------------------------------------------------------------- idle hiding
let idleTimer = 0
function wake(): void {
  document.body.classList.remove('idle')
  window.clearTimeout(idleTimer)
  idleTimer = window.setTimeout(() => {
    if (!panel.hidden) return
    if (reel.stats.paused) return
    document.body.classList.add('idle')
  }, 2600)
}
;['pointermove', 'pointerdown', 'keydown', 'wheel'].forEach((name) =>
  window.addEventListener(name, wake, { passive: true }),
)
wake()

// ------------------------------------------------------------------- bootstrap
async function boot(): Promise<void> {
  setControls(DEFAULT_SHOT)
  await reel.loadDefaults()
  setControls(reel.settings)
  bootShot = { ...reel.settings }
  pointerSway.checked = reel.pointerSway
  adaptive.checked = reel.adaptive
  quality.disabled = reel.adaptive
  syncGrain()
  reel.setQuality(1)
  syncOutputs()

  subscribeEvents(
    (event) => {
      if (event.type === 'scenes') {
        window.setTimeout(() => void reel.refreshScenes(), 400)
      } else if (event.type === 'build' && event.state === 'ready') {
        window.setTimeout(() => void reel.refreshScenes(), 400)
      }
    },
    () => {
      /* EventSource retries on its own */
    },
  )

  // Poll as a safety net (e.g. if SSE is blocked by a proxy).
  window.setInterval(() => void reel.refreshScenes(), 15000)

  await reel.start()
}

void boot().catch((error) => {
  stateBox.hidden = true
  showError((error as Error).message)
})
