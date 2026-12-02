import './styles.css'

import { subscribeEvents, type SceneInfo } from './api'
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
const stateBox = $('state')
const stateTitle = $('state-title')
const stateDetail = $('state-detail')
const barFill = $('bar-fill')
const hudName = $('hud-name')
const hudCounter = $('hud-counter')
const hudStats = $('hud-stats')
const hudDot = $('hud-dot')
const btnPlay = $<HTMLButtonElement>('btn-play')
const btnNext = $<HTMLButtonElement>('btn-next')
const btnSettings = $<HTMLButtonElement>('btn-settings')
const btnClose = $<HTMLButtonElement>('btn-close')
const panel = $('panel')
const timeline = $('timeline')
const timelineFill = $('timeline-fill')
const timelineKnob = $('timeline-knob')
const clock = $('clock')
const panelFoot = $('panel-foot')
const errorBox = $('error')

const duration = $<HTMLInputElement>('duration')
const whip = $<HTMLInputElement>('whip')
const whipAngle = $<HTMLInputElement>('whip-angle')
const whipRatio = $<HTMLInputElement>('whip-ratio')
const intro = $<HTMLInputElement>('intro')
const disparity = $<HTMLInputElement>('disparity')
const fade = $<HTMLInputElement>('fade')
const quality = $<HTMLInputElement>('quality')
const loop = $<HTMLInputElement>('loop')
const hideUi = $<HTMLInputElement>('hide-ui')

const outDuration = $<HTMLOutputElement>('out-duration')
const outWhip = $<HTMLOutputElement>('out-whip')
const outWhipAngle = $<HTMLOutputElement>('out-whip-angle')
const outWhipRatio = $<HTMLOutputElement>('out-whip-ratio')
const outIntro = $<HTMLOutputElement>('out-intro')
const outDisparity = $<HTMLOutputElement>('out-disparity')
const outFade = $<HTMLOutputElement>('out-fade')
const outQuality = $<HTMLOutputElement>('out-quality')

const STORAGE_KEY = 'sharp-reel:v1'

interface SavedState {
  shot: ShotSettings
  fadeMs: number
  quality: number
  loop: boolean
  hideUi: boolean
}

const saved = ((): SavedState | null => {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    return raw ? (JSON.parse(raw) as SavedState) : null
  } catch {
    return null
  }
})()

const reel = new Reel(frame, [canvasA, canvasB], {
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
  const total = reel.settings.duration_s
  const percent = Math.round(stats.u * 1000) / 10
  timelineFill.style.width = `${percent}%`
  timelineKnob.style.left = `${percent}%`
  clock.textContent = `${(stats.u * total).toFixed(2)} / ${total.toFixed(2)} s`
  hudStats.textContent = `${stats.fps.toFixed(0)} fps · ${stats.frameMs.toFixed(1)} ms · ${(
    stats.splats / 1e6
  ).toFixed(2)} M splats`
  hudDot.classList.toggle('paused', stats.paused)
  btnPlay.textContent = stats.paused || stats.phase === 'idle' ? '▶' : '❚❚'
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
function syncOutputs(): void {
  outDuration.textContent = `${Number(duration.value).toFixed(1)} s`
  outWhip.textContent = `${Number(whip.value).toFixed(2)} s`
  outWhipAngle.textContent = `${Math.round(Number(whipAngle.value))}°`
  outWhipRatio.textContent = `${Math.round(Number(whipRatio.value))}×`
  outIntro.textContent = Number(intro.value) < 0.01 ? 'off' : `${Number(intro.value).toFixed(2)} s`
  outDisparity.textContent = Number(disparity.value).toFixed(3)
  outFade.textContent = `${Math.round(Number(fade.value))} ms`
  outQuality.textContent = `${Math.round(Number(quality.value) * 100)}%`
}

/** Show a shot in the panel and apply it verbatim (no slider quantisation). */
function setControls(shot: ShotSettings): void {
  duration.value = String(shot.duration_s)
  whip.value = String(shot.whip_s)
  whipAngle.value = String(shot.whip_deg)
  whipRatio.value = String(shot.whip_ratio)
  intro.value = String(shot.intro_s)
  disparity.value = String(shot.max_disparity)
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
  persist()
}

let persistTimer = 0
function persist(): void {
  window.clearTimeout(persistTimer)
  persistTimer = window.setTimeout(() => {
    const state: SavedState = {
      shot: reel.settings,
      fadeMs: Number(fade.value),
      quality: Number(quality.value),
      loop: loop.checked,
      hideUi: hideUi.checked,
    }
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
    } catch {
      /* private mode */
    }
  }, 250)
}

// Each slider patches only its own field, so untouched values keep full precision
// (the defaults are 7/30 s, which no display step can represent exactly).
const sliders: Array<[HTMLInputElement, keyof ShotSettings]> = [
  [duration, 'duration_s'],
  [whip, 'whip_s'],
  [whipAngle, 'whip_deg'],
  [whipRatio, 'whip_ratio'],
  [intro, 'intro_s'],
  [disparity, 'max_disparity'],
]

for (const [input, field] of sliders) {
  input.addEventListener('input', () => {
    reel.applyShot({ [field]: Number(input.value) } as Partial<ShotSettings>)
    syncOutputs()
    persist()
  })
}

fade.addEventListener('input', () => {
  reel.setFade(Number(fade.value))
  syncOutputs()
  persist()
})

quality.addEventListener('input', () => {
  reel.setQuality(Number(quality.value))
  syncOutputs()
  persist()
})

loop.addEventListener('change', () => {
  reel.setLoop(loop.checked)
  persist()
})

hideUi.addEventListener('change', () => {
  document.body.classList.toggle('hide-ui', hideUi.checked)
  persist()
})

panel.querySelectorAll<HTMLButtonElement>('#seg-axis button').forEach((button) => {
  button.addEventListener('click', () => setAxis(button.dataset.axis === 'vertical' ? 'vertical' : 'horizontal'))
})

panel.querySelectorAll<HTMLButtonElement>('[data-preset]').forEach((button) => {
  button.addEventListener('click', () => {
    const preset = button.dataset.preset
    if (preset === 'video') {
      setControls({ ...DEFAULT_SHOT, axis: reel.settings.axis })
    } else if (preset === 'slow') {
      setControls({
        axis: reel.settings.axis,
        duration_s: 6,
        whip_s: 1.2,
        whip_deg: 14,
        whip_ratio: 6,
        intro_s: 0.6,
        max_disparity: 0.05,
      })
    } else if (preset === 'snap') {
      setControls({
        axis: reel.settings.axis,
        duration_s: 2,
        whip_s: 0.35,
        whip_deg: 34,
        whip_ratio: 26,
        intro_s: 0,
        max_disparity: 0.11,
      })
    }
  })
})

btnPlay.addEventListener('click', () => reel.togglePause())
btnNext.addEventListener('click', () => reel.next())
btnSettings.addEventListener('click', () => {
  panel.hidden = !panel.hidden
})
btnClose.addEventListener('click', () => {
  panel.hidden = true
})

// ------------------------------------------------------------------ timeline
let scrubbing = false
function seekFromEvent(event: PointerEvent): void {
  const rect = timeline.getBoundingClientRect()
  const u = (event.clientX - rect.left) / Math.max(1, rect.width)
  reel.seek(Math.min(1, Math.max(0, u)))
}

timeline.addEventListener('pointerdown', (event) => {
  scrubbing = true
  timeline.setPointerCapture(event.pointerId)
  seekFromEvent(event)
})
timeline.addEventListener('pointermove', (event) => {
  if (scrubbing) seekFromEvent(event)
})
timeline.addEventListener('pointerup', () => {
  scrubbing = false
})
timeline.addEventListener('pointercancel', () => {
  scrubbing = false
})

// ------------------------------------------------------------------ keyboard
window.addEventListener('keydown', (event) => {
  if (event.target instanceof HTMLInputElement) return
  if (event.code === 'Space') {
    event.preventDefault()
    reel.togglePause()
  } else if (event.key === 'n' || event.key === 'N') {
    reel.next()
  } else if (event.key === 's' || event.key === 'S') {
    panel.hidden = !panel.hidden
  } else if (event.key === 'h' || event.key === 'H') {
    hideUi.checked = !hideUi.checked
    document.body.classList.toggle('hide-ui', hideUi.checked)
    persist()
  } else if (event.key === 'ArrowRight') {
    reel.seek(Math.min(1, (reel.stats.u ?? 0) + 0.05))
  } else if (event.key === 'ArrowLeft') {
    reel.seek(Math.max(0, (reel.stats.u ?? 0) - 0.05))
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
  syncOutputs()
  if (saved) {
    setControls(saved.shot)
    fade.value = String(saved.fadeMs)
    quality.value = String(saved.quality)
    loop.checked = saved.loop
    hideUi.checked = saved.hideUi
    document.body.classList.toggle('hide-ui', saved.hideUi)
    reel.setFade(saved.fadeMs)
    reel.setQuality(saved.quality)
    reel.setLoop(saved.loop)
    syncOutputs()
  } else {
    setControls(DEFAULT_SHOT)
    await reel.loadDefaults()
    setControls(reel.settings)
    fade.value = '250'
    reel.setFade(250)
    reel.setQuality(1)
    syncOutputs()
  }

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
