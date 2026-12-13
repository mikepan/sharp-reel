/**
 * Build-time patch: move gsplat's initial splat pack into its sort worker.
 *
 * gsplat 1.2.9 packs every splat on the main thread when `RenderData` is created —
 * ~55-70 ms of wasm plus ~20 ms of copies for 1.18 M splats. Measured as an 83-101 ms
 * main-thread stall once per scene, it is the only frame-time spike the reel has.
 *
 * The same work already exists on the worker path: `d()` hands the splat's arrays to
 * the sort worker, which packs and sorts, and the reply copies the result into the
 * renderer's arrays. `RenderData`'s constructor ends with::
 *
 *     for (const a of this._splatIndices.keys()) I(a); o();
 *
 * where `I` is the main-thread pack, `d` is the worker post and `o()` sets up colour
 * transforms. Rewriting that one statement routes the first pack through the worker.
 *
 * `d()` returns early unless the splat data is marked changed, so the patch sets the
 * flag first (a freshly built `SplatData` starts with `changed = false`, which the
 * main-thread `I()` never looked at).
 *
 * The patch is guarded by the gsplat version and an exact-match assertion: a gsplat
 * upgrade fails the build instead of silently reverting to the main-thread pack.
 */

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { Plugin } from 'vite'

/** gsplat versions this patch has been verified against. */
export const PATCHED_GSPLAT_VERSIONS = ['1.2.9']

const GSPLAT_ENTRY = /gsplat[\\/]dist[\\/]index\.es\.js$/

/** `for (const <id> of this._splatIndices.keys()) <pack>(<id>); <colors>();` */
const INITIAL_PACK =
  /for \(const (\w+) of this\._splatIndices\.keys\(\)\)\s+(\w+)\(\1\);\s+(\w+)\(\);/

/** `d` must be the worker-posting pack helper; both names are minified. */
const WORKER_PACK_HELPER = /[,;]\s*d\s*=\s*\(\w*\)\s*=>\s*\{/

/**
 * Rewrite gsplat's initial pack to use the worker.
 *
 * Pure string transform so it can be unit-tested; returns `patched: false` when the
 * expected statement is not found.
 */
export function patchGsplatInitialPack(code: string): { code: string; patched: boolean } {
  const match = INITIAL_PACK.exec(code)
  if (!match) return { code, patched: false }
  if (!WORKER_PACK_HELPER.test(code)) return { code, patched: false }

  const [statement, identifier, , colorTransforms] = match
  const replacement =
    `for (const ${identifier} of this._splatIndices.keys()) ` +
    `${identifier}.data.changed = !0, d(${identifier}); ${colorTransforms}();`
  return { code: code.replace(statement, replacement), patched: true }
}

/** Vite plugin that applies the patch to gsplat's bundle. */
export function gsplatThreadedPack(): Plugin {
  let patched = false
  return {
    name: 'gsplat-threaded-pack',
    enforce: 'pre',
    configResolved(config) {
      const manifestPath = join(config.root, 'node_modules', 'gsplat', 'package.json')
      const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'))
      const version = manifest.version as string
      if (!PATCHED_GSPLAT_VERSIONS.includes(version)) {
        throw new Error(
          `gsplat-threaded-pack: gsplat ${version} is not in ${PATCHED_GSPLAT_VERSIONS.join(', ')}; ` +
            're-verify the initial-pack patch before upgrading.',
        )
      }
    },
    transform(code, id) {
      if (!GSPLAT_ENTRY.test(id)) return null
      const result = patchGsplatInitialPack(code)
      if (!result.patched) {
        throw new Error(
          `gsplat-threaded-pack: could not find RenderData's initial pack in ${id}; ` +
            'gsplat changed shape, re-verify the patch.',
        )
      }
      patched = true
      return { code: result.code, map: null }
    },
    buildEnd() {
      if (!patched) {
        throw new Error('gsplat-threaded-pack: gsplat was never transformed; the patch is inactive.')
      }
    },
  }
}
