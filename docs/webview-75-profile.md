# Web viewer profile: fullscreen at 75% render scale

- **Date:** 2026-12-12
- **Host:** MacBook Pro, Apple M1 Pro (14-core GPU), macOS 27.2.1
- **Display:** 3024 × 1964 physical, 1800 × 1169 logical, `devicePixelRatio = 2`
- **Browser:** Chrome for Testing 156.0.8078.4, headed app-mode fullscreen,
  ANGLE Metal (`Apple M1 Pro`), `antialias: false`, `powerPreference: high-performance`
- **Viewport:** 1800 × 1130 CSS px (the app window's title/menu area is outside the page)
- **Render scale:** fixed **75%**, adaptive scaling disabled
- **Drawing buffer:** 2543 × 1695 ≈ **4.31 MP**
- **Scene:** 1,179,648 gaussians, 3000 × 2000 source image

## Summary

The renderer is **GPU fill-rate bound**, not JavaScript bound. A rendered frame
spends ~0.1–0.2 ms on the main thread and ~15–20 ms in the GPU/compositor path.
At 75% fullscreen this M1 Pro holds roughly 55 fps (p50 16.7 ms, p95 25 ms), so
the 60 fps target has little headroom. Micro-optimizing the JavaScript loop alone
will not buy much FPS; the useful loop changes are the ones that stop issuing
work that cannot affect a pixel.

Five pieces of redundant work were removed or reduced:

1. **Paused / idle redraws.** The loop used to clear, re-post the view matrix and
   redraw 1.18 M gaussians every other `requestAnimationFrame` even while paused.
   It now draws only when the shot is moving, pointer sway has not settled, or
   something explicitly invalidated the frame. A 3 s paused window issues **0**
   draws; a seek or a quality change while paused redraws exactly once.
2. **Invisible sort primes.** Preparing the next scene used to call the normal
   render path on an opacity-0 canvas, paying a full clear + draw. The new render
   gate suppresses only `clear` and `drawArraysInstanced` while priming, leaving
   the splat-data upload and view-matrix post intact. Same-session timing:
   **~0.4–1.5 ms** per prime vs **~19.5–45.7 ms** for a normal scene render.
   This happens once per transition and on the 250 ms sort-retry path.
3. **Per-frame focal uniform updates.** `focal` was looked up and uploaded on every
   render, although `fx`/`fy` only change when the drawing-buffer height changes.
   It is now uploaded on resize/program change only, removing three GL calls per
   rendered frame.
4. **Fully transparent/covered crossfade edge frames.** The incoming canvas is not
   drawn at blend 0 (opacity 0) and the outgoing canvas is not drawn at blend 1
   (fully covered). Every frame in between still draws both scenes.
5. **Film-grain compositing.** The grain was a second full-screen CSS layer with
   `mix-blend-mode: overlay`, so the compositor blended it over the canvas every
   frame. It is now an in-canvas post pass: the scene renders to a texture, then a
   single full-screen shader applies the same overlay mix. Direct A/B: **~3 ms
   lower p95 and roughly half as many >30 ms frames**, with average FPS essentially
   unchanged because the loop is GPU-bound.

## Measurements

### Raw render cost vs render scale

Measured by rendering the live stage in a tight loop and syncing the same WebGL
context with `readPixels` (the sync adds some overhead; use the ratios):

| Render scale | Drawing buffer | ms / render | Equivalent fps |
| --- | --- | ---: | ---: |
| 50% | 1692 × 1130 | 12.5 | ~80 |
| **75%** | **2538–2543 × 1695** | **19.6** | **~51** |
| 100% | 3384–3390 × 2260 | 28.7 | ~35 |

A 3 s compositor trace of presented frames gave roughly 70 / 67 / 54 frames/s at
50 / 75 / 100%, which agrees with the fill-rate scaling. The 75% buffer is about
4.3 MP; the GPU needs ~16–20 ms per scene render, so 60 fps is marginal.

### Steady state at 75% (10 s window)

| Metric | Value |
| --- | ---: |
| Rendered frames | 548 (54.8 fps) |
| Frame gap p50 / p95 | 16.7 ms / 25.0 ms |
| Main-thread tick JS p50 / p95 | 0.1 ms / 0.2 ms |
| `Stage.render` JS p50 / p95 | 0.1 ms / 0.2 ms |
| Depth-sort uploads | 543 (≈54/s, 4.7 MB each ≈ 255 MB/s) |
| Depth-index uploads skipped | 559 (≈one per drawn frame) |
| `viewProj` posts to sort worker | 542 (19 dropped by the 70 Hz throttle) |
| Long tasks | 58–74 ms, one per scene install |

The main thread is not the bottleneck. The sort worker produces ~54 orderings/s
and the renderer draws with them; the page runs at the GPU cadence.

### Redundancy checks

| Check | Before / expected | After |
| --- | --- | --- |
| Draws during 3 s paused | one full scene per rendered tick (~60/s) | **0** |
| Draws for a seek while paused | next tick redraws | **1** |
| Prime a hidden stage | full clear + 1.18 M-instance draw | **~0.4–1.5 ms**, no clear/draw |
| Grain updates while paused | 30 Hz shimmer over a still frame | **frozen** (no redraws) |
| Crossfade edge draws | both scenes at t=0 and t=1 | **1 scene at each edge** |
| Film grain | full-screen CSS layer, compositor blend every frame | **in-canvas pass**, ~3 ms lower p95 |

### In-canvas film grain

The grain used to live in a full-screen `<div>` above the canvases with
`mix-blend-mode: overlay`. Every presented frame therefore did an extra
full-screen compositor blend. It now renders inside each stage:

1. the splat pass draws into an offscreen `RGBA8` texture (one per stage);
2. a three-vertex full-screen pass samples that texture and the shared 256×256
   noise tile, applies the `overlay` formula, and writes the default framebuffer.

Texture units 5 and 6 are used because gsplat keeps its splat textures on units
0–4 and does not rebind them between frames. A direct A/B on the same page,
alternating 5 × 8 s intervals, used a stand-in CSS layer with the old blend mode,
opacity, tile size and 30 Hz transform (the DOM code itself has been removed):

| Grain path | Average p95 | Frames > 30 ms | Average fps |
| --- | ---: | ---: | ---: |
| CSS layer | 27.5 ms | 76 | 51.6 |
| **In-canvas pass** | **24.5 ms** | **34** | **51.9** |

The in-canvas pass itself is cheap: with/without it (3 × 7 s intervals) p95 moved
by only ~0–1 ms. The improvement comes from removing the compositor layer, not
from the extra shader. It costs one `RGBA8` texture per stage — about 17 MB at
2543 × 1695, up to ~52 MB if all three stages are resident.

## What changed

- [`web/src/reel.ts`](../web/src/reel.ts) — dirty/invalidation flag, skip
  `advance`/`draw` for still frames, freeze the shot clock only when needed,
  skip invisible crossfade edge frames.
- [`web/src/stage.ts`](../web/src/stage.ts) — `RenderGate` around `clear` and
  `drawArraysInstanced` for sort priming; focal uniform cached and synced only
  when the program or intrinsics change.
- [`web/src/grain-pass.ts`](../web/src/grain-pass.ts) — offscreen scene target,
  noise texture, and the full-screen overlay shader.
- [`web/src/grain.ts`](../web/src/grain.ts), [`web/src/main.ts`](../web/src/main.ts),
  [`web/index.html`](../web/index.html) and [`web/src/styles.css`](../web/src/styles.css)
  — grain becomes settings + GL; the DOM layer and its 30 Hz transform writes are gone.
- `web/dist/` rebuilt; `tsc --noEmit` and all 48 Vitest tests pass.

Verification: 20 s fullscreen soak at 75% produced 6 crossfades, cycled through
all three stage slots, showed all three grain passes ready, blended correctly in
screenshots, and logged zero WebGL warnings or runtime errors.

## Remaining opportunities

These are larger levers, in rough order of expected payoff:

1. **Splat LOD at lower render scale.** The server's `?limit=N` is a prefix of
   an opacity-sorted payload. At 75%, dropping the least opaque ~25% of splats
   would cut vertex and fragment work roughly in proportion. It is a quality
   trade-off, so it should be an explicit option, not automatic.
2. **Install hitch.** Each scene still causes a 58–81 ms long task while gsplat
   repacks 1.18 M splats and uploads the ~36 MB texture. Worker-side packing or an
   OffscreenCanvas upload is the next big change if the hitch matters.
3. **Sort rate / bandwidth.** At 60 fps the renderer posts a view matrix every
   frame, and every sort uploads a 4.7 MB depth-index array (~255 MB/s). An
   adaptive sort cadence (lower during the slow drift, full rate during the whip)
   could reduce worker and bandwidth pressure, but ordering lag must be tested
   visually.
4. **Crossfade double render.** Two live stages for ~117 ms per shot are inherent
   to a real blend. Freezing the outgoing stage would halve that cost but remove
   its motion during the fade.

Absolute FPS numbers are noisy on this shared machine (DSH and other apps were
running). The structural results — draw counts, same-session prime timings and
the fill-rate scaling — are the reliable part of this profile.
