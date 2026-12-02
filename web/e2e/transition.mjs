/**
 * Crossfade probe.
 *
 * 1. traces phase + incoming opacity per animation frame (accurate timing),
 * 2. then replays the transition with a long fade and screenshots it mid-blend.
 *
 *   node e2e/transition.mjs
 */

import { mkdir } from 'node:fs/promises'

import { chromium } from 'playwright'

const URL = process.env.REEL_URL ?? 'http://127.0.0.1:8765/'
const OUT = 'out/web/transition'
await mkdir(OUT, { recursive: true })

const browser = await chromium.launch({
  headless: true,
  args: ['--no-sandbox', '--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=d3d11'],
})
const page = await browser.newPage({ viewport: { width: 960, height: 642 } })
const errors = []
page.on('pageerror', (error) => errors.push(error.message))

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 })
await page.waitForFunction(() => window.__reel && window.__reel.stats.splats > 0, null, {
  timeout: 180000,
  polling: 400,
})
await page.waitForTimeout(1200)
await page.evaluate(() => document.body.classList.add('hide-ui'))

// --- 1. accurate per-frame trace of one forced transition ---------------------
const trace = await page.evaluate(async () => {
  const reel = window.__reel
  reel.setFade(400)
  const samples = []
  const start = performance.now()
  reel.next()
  await new Promise((resolve) => {
    const loop = () => {
      const state = reel.debugState()
      samples.push({
        t: Math.round(performance.now() - start),
        phase: state.phase,
        alpha: Number(state.crossfade.incomingOpacity),
        visible: state.crossfade.incomingVisible,
        name: state.meta?.name,
        u: Number(Number(state.u).toFixed(3)),
        fps: Math.round(reel.stats.fps),
      })
      if (performance.now() - start > 1400) resolve()
      else requestAnimationFrame(loop)
    }
    requestAnimationFrame(loop)
  })
  return samples
})

const fadeFrames = trace.filter((s) => s.phase === 'crossfade')
const fadeMs = fadeFrames.length ? fadeFrames[fadeFrames.length - 1].t - fadeFrames[0].t : 0
const names = [...new Set(trace.map((s) => s.name))]
const peakAlpha = Math.max(...trace.map((s) => s.alpha))
const fpsDuringFade = fadeFrames.length
  ? Math.round(fadeFrames.reduce((a, s) => a + s.fps, 0) / fadeFrames.length)
  : 0

console.log('phases seen        :', [...new Set(trace.map((s) => s.phase))].join(' -> '))
console.log('scenes             :', names.join(' -> '))
console.log('crossfade frames   :', fadeFrames.length, `over ~${fadeMs} ms (target 400)`)
console.log('peak incoming alpha:', peakAlpha.toFixed(2))
console.log('fps during fade    :', fpsDuringFade)
console.log('alpha ramp         :', fadeFrames.slice(0, 8).map((s) => s.alpha.toFixed(2)).join(' '))

// --- 2. screenshot a mid-blend frame with a slow fade ------------------------
await page.evaluate(() => window.__reel.setFade(1500))
await page.waitForTimeout(400)
await page.evaluate(() => window.__reel.next())
await page.waitForFunction(
  () => {
    const s = window.__reel.debugState()
    const alpha = Number(s.crossfade.incomingOpacity)
    return s.phase === 'crossfade' && alpha > 0.42 && alpha < 0.58
  },
  null,
  { timeout: 20000, polling: 'raf' },
)
await page.screenshot({ path: `${OUT}/mid-crossfade.png` })
const mid = await page.evaluate(() => {
  const s = window.__reel.debugState()
  return { alpha: Number(s.crossfade.incomingOpacity), phase: s.phase, name: s.meta?.name }
})
console.log('mid-crossfade shot :', JSON.stringify(mid))

await page.evaluate(() => window.__reel.setFade(400))
console.log('errors:', errors.length ? JSON.stringify(errors) : 'none')
await browser.close()
