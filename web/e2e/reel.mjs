/**
 * Reel behaviour + performance probe.
 *
 * Plays the reel for N seconds and reports per-phase frame times (raw rAF deltas),
 * scene sequencing and JS heap growth.
 *
 *   node e2e/reel.mjs [seconds] [width] [height]
 */

import { mkdir } from 'node:fs/promises'

import { chromium } from 'playwright'

const URL = process.env.REEL_URL ?? 'http://127.0.0.1:8765/'
const SECONDS = Number(process.argv[2] ?? 16)
const WIDTH = Number(process.argv[3] ?? 960)
const HEIGHT = Number(process.argv[4] ?? 642)
const OUT = 'out/web'

await mkdir(OUT, { recursive: true })

const browser = await chromium.launch({
  headless: true,
  args: ['--no-sandbox', '--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=d3d11'],
})
const context = await browser.newContext({
  viewport: { width: WIDTH, height: HEIGHT },
  deviceScaleFactor: 1,
})
const page = await context.newPage()
const errors = []
page.on('pageerror', (error) => errors.push(error.message))
page.on('console', (message) => {
  if (message.type() === 'error') errors.push(message.text())
})

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 })
await page.waitForFunction(() => window.__reel && window.__reel.stats.splats > 0, null, {
  timeout: 180000,
  polling: 400,
})

const samples = await page.evaluate(async (durationMs) => {
  const reel = window.__reel
  const out = []
  const start = performance.now()
  await new Promise((resolve) => {
    const loop = () => {
      const state = reel.debugState()
      out.push({
        t: performance.now() - start,
        phase: state.phase,
        counter: document.getElementById('hud-counter')?.textContent ?? '',
        name: document.getElementById('hud-name')?.textContent ?? '',
        heapMB: performance.memory ? performance.memory.usedJSHeapSize / 1e6 : null,
        alpha: Number(state.crossfade.incomingOpacity),
      })
      if (performance.now() - start > durationMs) resolve()
      else requestAnimationFrame(loop)
    }
    requestAnimationFrame(loop)
  })
  return out
}, SECONDS * 1000)

// One sample per animation frame, so the timestamp delta is that frame's duration.
const frames = []
for (let i = 1; i < samples.length; i++) {
  frames.push({ phase: samples[i].phase, dt: samples[i].t - samples[i - 1].t })
}

const quantile = (values, q) => {
  if (!values.length) return 0
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))]
}

const steady = frames.filter((s) => s.phase === 'playing')
const fading = frames.filter((s) => s.phase === 'crossfade')
const heaps = samples.map((s) => s.heapMB).filter((v) => v !== null)
const sequence = []
for (const sample of samples) {
  const last = sequence[sequence.length - 1]
  if (!last || last.counter !== sample.counter) sequence.push({ counter: sample.counter, t: sample.t })
}

const line = (label, set) => {
  const times = set.map((s) => s.dt)
  console.log(
    `${label.padEnd(12)} frames ${String(set.length).padStart(5)}  p50 ${quantile(times, 0.5).toFixed(1)} ms  p95 ${quantile(times, 0.95).toFixed(1)} ms  max ${Math.max(...times).toFixed(1)} ms`,
  )
}

console.log(`viewport ${WIDTH}x${HEIGHT} for ${SECONDS}s`)
line('steady', steady)
line('crossfade', fading)
console.log('scenes played :', sequence.map((s) => s.counter).join('  ->  '))
console.log('heap MB       :', heaps.length ? `${heaps[0].toFixed(0)} -> ${heaps[heaps.length - 1].toFixed(0)} (peak ${Math.max(...heaps).toFixed(0)})` : 'n/a')
console.log('max alpha seen:', Math.max(0, ...samples.map((s) => s.alpha)).toFixed(2))
console.log('errors        :', errors.length ? JSON.stringify(errors.slice(0, 5)) : 'none')

await page.screenshot({ path: `${OUT}/reel_final.png` })
await browser.close()
