/**
 * Headless capture for parity checks.
 *
 * Loads the reel, pauses it on the first scene, then freezes at given (axis, u)
 * pairs and screenshots the canvas. The PNGs are compared against
 * `scripts/make_reference_frames.py` output.
 *
 *   node e2e/capture.mjs [outDir]
 */

import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'

import { chromium } from 'playwright'

const URL = process.env.REEL_URL ?? 'http://127.0.0.1:8765/'
const OUT = process.argv[2] ?? 'out/web'
const EXPECTED = process.env.REEL_SCENE ?? '20221029-DSC04075'
const WIDTH = 1200
const HEIGHT = 802

await mkdir(OUT, { recursive: true })

const browser = await chromium.launch({
  headless: true,
  args: [
    '--no-sandbox',
    '--enable-gpu',
    '--ignore-gpu-blocklist',
    '--enable-unsafe-swiftshader',
    '--use-angle=d3d11',
  ],
})

const context = await browser.newContext({
  viewport: { width: WIDTH, height: HEIGHT },
  deviceScaleFactor: 1,
})
const page = await context.newPage()

const logs = []
page.on('console', (message) => logs.push(`[${message.type()}] ${message.text()}`))
page.on('pageerror', (error) => logs.push(`[pageerror] ${error.message}`))
page.on('requestfailed', (request) =>
  logs.push(`[requestfailed] ${request.url()} ${request.failure()?.errorText}`),
)

const started = Date.now()
await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 })

await page.waitForFunction(() => window.__reel && window.__reel.stats.splats > 0, null, {
  timeout: 180000,
  polling: 400,
})
// Pause on the first shot. Serve a single-image input folder for a parity run so
// this scene is the one the reference was rendered from.
await page.waitForFunction(() => window.__reel.debugState().phase === 'playing', null, {
  timeout: 30000,
  polling: 100,
})
await page.evaluate(() => window.__reel.togglePause())

const gl = await page.evaluate(() => {
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('webgl2')
  if (!context) return { webgl2: false }
  const debug = context.getExtension('WEBGL_debug_renderer_info')
  return {
    webgl2: true,
    vendor: debug ? context.getParameter(debug.UNMASKED_VENDOR_WEBGL) : 'unknown',
    renderer: debug ? context.getParameter(debug.UNMASKED_RENDERER_WEBGL) : 'unknown',
    maxTexture: context.getParameter(context.MAX_TEXTURE_SIZE),
  }
})

console.log('webgl:', JSON.stringify(gl))
console.log(`ready in ${((Date.now() - started) / 1000).toFixed(1)} s`)

const results = []
// Hide the HUD/transport so screenshots contain only the render.
await page.evaluate(() => document.body.classList.add('hide-ui'))

for (const axis of ['horizontal', 'vertical']) {
  for (const u of [0, 0.5, 1]) {
    await page.evaluate(
      ({ axis, u }) => {
        const reel = window.__reel
        reel.applyShot({ axis })
        reel.seek(u)
      },
      { axis, u },
    )
    await page.waitForTimeout(700)

    const state = await page.evaluate(() => window.__reel.debugState())
    const name = state.meta?.name
    if (name !== EXPECTED) {
      throw new Error(`scene drifted: expected ${EXPECTED}, captured ${name}`)
    }

    const box = await page.evaluate(() => {
      const state = window.__reel.debugState()
      const index = state.stages.findIndex((stage) => stage.front)
      const canvas = document.querySelectorAll('#view-frame canvas')[index]
      const rect = canvas.getBoundingClientRect()
      return { x: rect.x, y: rect.y, width: rect.width, height: rect.height }
    })
    const file = `${EXPECTED}_${axis}_u${u.toFixed(2).replace('.', 'p')}.png`
    await page.screenshot({
      path: join(OUT, file),
      clip: { x: box.x, y: box.y, width: box.width, height: box.height },
    })
    results.push({ file, box, state: { u: state.u, phase: state.phase, fx: state.fx } })
    console.log(`captured ${file} ${JSON.stringify({ u: state.u, phase: state.phase, fx: state.fx })}`)
  }
}

console.log('console:', logs.length ? JSON.stringify(logs.slice(0, 20), null, 1) : 'clean')
await browser.close()
