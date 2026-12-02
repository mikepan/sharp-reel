/**
 * UI screenshots: idle (cinematic), controls visible, and the settings panel.
 *
 *   node e2e/ui.mjs
 */

import { mkdir } from 'node:fs/promises'

import { chromium } from 'playwright'

const URL = process.env.REEL_URL ?? 'http://127.0.0.1:8765/'
const OUT = 'out/web/ui'

await mkdir(OUT, { recursive: true })

const browser = await chromium.launch({
  headless: true,
  args: ['--no-sandbox', '--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=d3d11'],
})
const context = await browser.newContext({
  viewport: { width: 1440, height: 900 },
  deviceScaleFactor: 1,
})
const page = await context.newPage()
const errors = []
page.on('pageerror', (error) => errors.push(error.message))

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 })
await page.waitForFunction(() => window.__reel && window.__reel.stats.splats > 0, null, {
  timeout: 180000,
  polling: 400,
})
await page.waitForTimeout(2500)

await page.screenshot({ path: `${OUT}/01-cinematic.png` })

// Wake the chrome and show the transport bar.
await page.mouse.move(720, 450)
await page.waitForTimeout(600)
await page.screenshot({ path: `${OUT}/02-controls.png` })

// Open the settings panel.
await page.click('#btn-settings')
await page.waitForTimeout(500)
await page.screenshot({ path: `${OUT}/03-settings.png` })

// Pause on a specific moment of a vertical move.
await page.evaluate(() => {
  window.__reel.applyShot({ axis: 'vertical', duration_s: 4 })
  window.__reel.seek(0.62)
})
await page.waitForTimeout(800)
await page.screenshot({ path: `${OUT}/04-vertical-paused.png` })

console.log('errors:', errors.length ? JSON.stringify(errors) : 'none')
console.log('wrote screenshots to', OUT)
await browser.close()
