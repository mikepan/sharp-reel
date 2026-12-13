import { describe, expect, it } from 'vitest'
import { PATCHED_GSPLAT_VERSIONS, patchGsplatInitialPack } from '../vite-plugin-gsplat-thread'

/** The tail of gsplat 1.2.9's RenderData constructor, as it appears in the bundle. */
const CONSTRUCTOR_TAIL = `this.dispose = () => {
      this._worker.terminate();
    };
    for (const a of this._splatIndices.keys())
      I(a);
    o();
  }`

const WORKER_HELPER = `}, d = (a) => {
      if (!a.data.changed || a.data.detached) return;
      this._worker.postMessage({ splat: a });
    };`

describe('gsplat initial-pack patch', () => {
  it('routes the first pack through the worker', () => {
    const result = patchGsplatInitialPack(CONSTRUCTOR_TAIL + WORKER_HELPER)

    expect(result.patched).toBe(true)
    // The main-thread pack is gone...
    expect(result.code).not.toContain('I(a)')
    // ...replaced by the worker post, with the changed flag `d()` requires.
    expect(result.code).toContain('a.data.changed = !0, d(a)')
    // The colour-transform setup still runs once.
    expect(result.code).toMatch(/;\s*o\(\);\s*\}/)
  })

  it('ignores source that does not contain the pack', () => {
    const result = patchGsplatInitialPack('const x = 1;')
    expect(result.patched).toBe(false)
    expect(result.code).toBe('const x = 1;')
  })

  it('refuses to patch when the worker helper cannot be found', () => {
    const result = patchGsplatInitialPack(CONSTRUCTOR_TAIL)
    expect(result.patched).toBe(false)
  })

  it('only claims the pinned gsplat version', () => {
    expect(PATCHED_GSPLAT_VERSIONS).toContain('1.2.9')
  })
})
