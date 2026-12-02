# Live web reel

The repo's default workflow rasterises every camera move to MP4 with CUDA gsplat and
h264. This replaces it with a browser player: each photograph is turned into gaussians
**once**, cached as a compact `.splat` payload, and the camera move is evaluated per
frame on the GPU in the browser — no server-side rasterisation, no encoding, no 90-frame
batch. Orientation and timing are adjustable while it plays.

```
input/*.jpg ──► cache/<key>/{splat.bin, meta.json, thumb.jpg, source.jpg}
out/input_run/*.ply ──┘            (ingested when present, no model run)

            FastAPI (127.0.0.1:8765) ── SPA + JSON + 36 MB `.splat` per scene
                        │
        gsplat.js (WebGL2), one camera move per scene, faded together
```

## Quick start

```powershell
# one-time: build the frontend
cd web
npm install
npm run build
cd ..

# serve + open the reel
uv run --extra web python -m webapp.server --open
```

The first start ingests the existing `out/input_run/*.ply` files, so it needs no GPU:
14 scenes are ready in ~8 s. After that a warm start reaches the first frame in **under
a second**. `cache/` is gitignored and content-addressed; deleting it is always safe.

Already in the venv without `uv sync`? Then `.venv\Scripts\python.exe -m webapp.server --open`
works too.

### Adding images

Drop files into `input/`. The watcher notices within ~1 s, predicts, converts and adds
the scene to the reel without a restart:

| path | measured |
| --- | --- |
| existing `.ply` ingested | ~0.6 s |
| model run, model already loaded | ~1.6 s |
| model run, first ever (loads checkpoint + gsplat) | ~12.5 s |
| cache hit | ~0.01 s |

## What the reel does

Each scene plays the same arc the renderer used (`scripts/orbit_path.py`): a mirrored
whip intro, a slow drift, then a faster whip, always looking at the scene's focus point
on a constant-radius circle. The tail of one move crossfades into the next.

Measured on the RTX 4090 through ANGLE/D3D11 at 1347x900: **60 fps** steady (p50 16.7 ms,
p95 18 ms) with 1,179,648 gaussians per scene. During a crossfade two scenes are drawn at
once: p50 stays 16.8 ms with p95 22 ms, so the blend holds ~60 fps with occasional frames
just under it. JS heap is flat at ~157 MB across scenes.

## Controls

The transport sits at the bottom and holds four buttons: **back**, **next**, **shuffle** and
**settings**. Skipping jumps straight to that scene — it fades in over the current one and
restarts the shot, it does not scrub within a shot. The scene you just left stays loaded in
a spare stage, so going back is a straight crossfade rather than a reload (one step of
history; skipping further back loads normally). Shuffle plays scenes in random order and
hops to one immediately when enabled. Everything applies live and resets to the server
defaults on reload (no client-side state is kept).

| Control | Meaning |
| --- | --- |
| **Track orientation** | horizontal / vertical move (the two tracks the pipeline used to render) |
| **Shot duration** | 1–12 s per scene |
| **Whip + intro** | 0–2 s of accelerated tail; the mirrored lead-in always matches it |
| **Whip sweep** | 0–20° of extra arc (default 10°) |
| **Whip speed-up** | how much faster the tail moves than the drift (1–40×) |
| **Drift angle** | 0–20° the camera orbits before the whip (default 6°) |
| **Render scale** | 50–100 % of the device-pixel canvas (lower = faster) |
| Presets | `video default` reproduces the rendered clips' motion (3 s, 7-frame whip/intro, 10°, 20×, 0.075) |

The crossfade has no control: it is always **half the whip length**, since that is the
fastest part of the move and a short dissolve keeps the cut tight. At the default whip
(0.23 s) the dissolve is ~117 ms.

Pointer movement adds a subtle **parallax sway** on top of the track: the eye slides up to
0.9° along the camera's right/up axes (about 15 px of near-field shift at 1200 px wide)
and eases back to centre roughly 0.3 s after the pointer stops. It is not a camera
control — the look-at point never moves, so the subject stays put and only the background
drifts. The offset is applied inside `Trajectory.pose(u, sway)` and defaults to zero, so
it cannot affect the motion-parity tests.

Keyboard: `←`/`→` previous/next scene, `space` play/pause, `s` settings, `h` hide UI.
The chrome fades out after 2.6 s of stillness and on pause.

## CLI

```
python -m webapp.server [--host 127.0.0.1 | --lan] [--port 8765] [--input input] [--cache cache]
                        [--legacy-ply out/input_run] [--no-legacy] [--device auto|cuda|cpu]
                        [-c checkpoint.pt] [--no-warm] [--no-watch] [--open] [-v]
```

* `--lan` binds every interface (`0.0.0.0`) and logs the reachable URLs; the default is
  loopback only, so nothing is exposed unless asked for.
* `--no-legacy` ignores existing PLYs and always runs the model.
* `--no-warm` starts with an empty queue (the watcher still fills it).
* `--no-watch` disables the input folder watcher.

### Access from another device

```powershell
uv run --extra web python -m webapp.server --lan --open
# 22:00:09 INFO webapp: serving http://127.0.0.1:8765 ...
# 22:00:10 INFO webapp: network: http://192.168.1.196:8765
```

Open the `network:` URL on a phone or another machine on the same network. The SPA, its
assets, the `.splat` payloads and the SSE build feed all use relative URLs, so the same
page works unchanged from any address.

The listener is the interpreter itself, so the firewall has to allow that program inbound
rather than the port. On this machine a rule for the uv-managed `python.exe` already exists
on the Private and Public profiles, which is why no prompt appears. If another machine
cannot connect, add a rule from an **elevated** PowerShell:

```powershell
New-NetFirewallRule -DisplayName "ml-sharp reel" -Direction Inbound -Action Allow `
  -Program "C:\Users\mikec\AppData\Roaming\uv\python\cpython-3.13.3-windows-x86_64-none\python.exe" `
  -Protocol TCP -LocalPort 8765 -Profile Private
```

Using `--lan` exposes the photos in `input/` and lets anyone on the network trigger a
rebuild; keep it to trusted networks. `uvicorn` also prints `Uvicorn running on
http://0.0.0.0:8765`, which is the bind address, not a URL to open.

## API

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/api/health` | device, scene counts, queue depth, whether `web/dist` exists |
| GET | `/api/defaults` | shot defaults read from `scripts/camera_config.py` |
| GET | `/api/scenes` | one entry per input image with build status |
| GET | `/api/scenes/{key}` | full metadata (intrinsics + motion constants) |
| GET | `/api/scenes/{key}/splat?limit=N` | the payload; immutable, ETagged, `limit` truncates to the N most opaque splats |
| GET | `/api/scenes/{key}/thumb.jpg`, `/source.jpg` | reel imagery |
| GET | `/api/events` | SSE build feed |
| POST | `/api/rescan`, `/api/scenes/{key}/build` | force a scan / rebuild |

## How it works

### Cache

* Key = `v1-<sha256(image)[:16]>`, so renames and reordering never invalidate, while edits
  and re-encodes do.
* `splat.bin` is the 32-byte-per-splat format gsplat.js loads natively:
  position `f32x3`, scale `f32x3` (linear metres), colour `u8x4` (sRGB + alpha),
  rotation `u8x4` (`w,x,y,z` as `q*128+128`).
* Splats are written **sorted by opacity descending**, so `?limit=N` is a prefix slice —
  that is the whole level-of-detail mechanism, no extra files.
* `meta.json` is written last and acts as the commit marker; a directory without it (or
  with a size-mismatched payload) is treated as absent and rebuilt.
* Only one build runs at a time (single worker + one semaphore); repeated requests for the
  same scene are deduplicated by key.

### Camera parity

The browser evaluates the same maths as `scripts/orbit_path.py` and
`sharp.utils.camera.create_camera_matrix`. Two details make it exact rather than
approximate:

* gsplat.js exposes `CameraData.fx/fy`, so intrinsics come straight from the PLY metadata
  (`f_px * renderHeight / sourceHeight`, principal point at the canvas centre).
* Its view matrix is `[R^T | -R^T t]` for a camera looking down **+Z with Y down**, which
  is exactly SHARP's OpenCV convention. Passing `position = eye` and the quaternion of
  `R = [right | down | front]` reproduces the Python extrinsics.

The one deliberate difference is half a pixel: the renderer used `(w-1)/2` for the
principal point, gsplat.js assumes `w/2`.

### Frustum (the black-sky bug)

gsplat.js defaults to a **100 m far plane**, and its vertex shader culls on the full clip
volume — `pos2d.z > pos2d.w` is the far test. Outdoor reconstructions put sky and distant
terrain far beyond that: 61 of the 127 cached scenes here reach past 100 m, the deepest at
1.4 km, so everything past the near field was culled and the sky rendered black.

`Stage.resize()` now sizes the frustum from the scene's own metadata:

```ts
near = max(0.05, min_depth_m * 0.05)
far  = max(500, (max_depth_m + focus_m) * 3)
```

The splat pass writes no depth buffer (the shader hard-codes `gl_Position.z = 0`), so a much
larger `far` costs nothing in precision. On the 1400 m scene the top third went from 100 %
near-black to 0.1 %, and the whole valley renders.

### Travel budget (the dark-speckle bug)

The drift and sweep are angles, but a single image only has evidence for a narrow baseline.
On a close-up, 16° of sweep at 1 m focus moves the camera 0.23 m; on a landscape with a
180 m focus the *same* 16° moves it **40 m**, and disocclusion pulls in floater splats —
dark speckles over the sky and water. CUDA renders the same artifacts at that pose, so it is
the camera move, not the renderer.

`buildTrajectory` therefore scales the drift **and** whip down together when the widest
excursion would exceed a fraction of the scene's nearest content:

```ts
budget   = near_depth_m * 0.4                       // MAX_TRAVEL_PER_NEAR
requested = (focus / cos(drift/2)) * sin(drift/2 + whip)
scale     = requested > budget ? budget / requested : 1
```

Close-ups are untouched (16° at 1 m = 0.23 m against a 0.25 m budget). The landscape above
drops to 2.2°, which is what its reconstruction can actually support: the frame went from
32.4 dB / speckled to **41.0 dB / clean** against the CUDA reference. Requesting extreme
angles on a close-up saturates too — 20° + 20° becomes 19.5°.

### Stage reuse and the "dash" bug

A stage that has already shown one scene cannot be handed another: gsplat.js keeps
per-renderer state (compiled program uniforms, the splat texture, the sort worker) that does
not survive the swap. The new splats arrive but are drawn at the *old* set's screen size, so
every gaussian collapses into a few pixels and the frame looks like it is made of dashes —
worst on frames with large, soft gaussians (a lake sky, a hazy castle). Sampling the live
reel showed 42-53 on those scenes while the same scene in a fresh stage rendered at 6-10.

Isolating it meant rendering a single scene on its own, then two, then three: the same
splats, camera and pose produced 6-10 in a freshly built stage and 42-53 after that stage had
carried another scene. Data, packed texture, camera, uniforms, GL state and DOM compositing
all matched between a broken frame and a clean one — the difference was the renderer
instance itself. A new `WebGLRenderer` on the *same canvas*, with the same splats, rendered
correctly.

`Stage.install()` therefore recycles the GL side whenever a stage is re-armed
(`recycleRenderer()`: dispose, new renderer, new scene, reset frustum). That costs one
renderer per scene per stage; the reel holds 16.8 ms p50 / 18.2 ms p95 with the recycle in
the mix and a single ~125 ms hitch on the first swap.

### Crossfade

The blend is a real mix of two live renders, not a fade through black. The last half-whip
of a shot overlaps the first moments of the next one: the outgoing scene is still in its
whip while the incoming scene starts its intro, and the incoming canvas' opacity ramps
0 -> 1. The length is derived, not configured (`crossfadeSeconds` = `whip_s / 2`).

Why two renderers instead of two splat sets in one scene: gsplat.js packs **every** splat
of a scene into a single draw with a single depth sort (`RenderData`), and exposes no
per-object alpha. Placing both images in one scene would give them one shared depth order,
so they would occlude each other rather than blend. So each scene gets its own `Stage`
(its own canvas, `WebGLRenderer`, sort worker and splat texture), and the browser
compositor does the actual blending — which is also why no offscreen framebuffer is
needed: the two canvases *are* the two buffers.

The geometry behind that is in `web/src/stage.ts` (one surface) and `web/src/reel.ts`
(the two-stage sequencer). Things that had to be handled:

* **Late sort.** Every scene has the same 1,179,648 splats, so the previous depth-index
  array is a *valid but wrong* permutation for a new scene. The incoming stage is prepared
  early, drawn invisibly at u=0 until its worker returns a fresh ordering, and only then
  allowed to fade in.
* **Install cost.** Handing 1.18 M splats to gsplat.js used to block the main thread for
  ~300 ms mid-shot. The `.splat` decode now runs in a worker (`web/src/splat-worker.ts`),
  and the `Splat` bounds pass — which the renderer never reads — is skipped by swapping in
  a `SplatData` built directly from the worker's arrays. What remains is one ~120 ms hitch
  per scene while gsplat.js repacks the splats into its GPU texture (~36 MB upload).
* **Stacking.** The incoming canvas is raised above the outgoing one, so the fade-in reveals
  it instead of hiding it behind. Roles swap on commit.
* **Differing aspect ratios.** The stage no longer has one frame sized to the current image.
  It fills the viewport and every stage letterboxes its own scene from its own
  `width`/`height` metadata. A portrait shot
  can therefore crossfade over a landscape one (or a 3:2 over a 16:9) without either render
  being stretched, and the incoming scene keeps its correct shape as soon as it is promoted.
  The capture probes clip the active canvas rather than the frame for the same reason.

### Verification

Three layers, all runnable:

```powershell
uv run --extra dev python -m pytest tests -q            # cache, splat layout, motion constants
cd web; npx vitest run                                  # orbit path vs Python golden fixtures
```

* `web/test/fixtures/motion.json` is produced by
  `uv run python scripts/export_motion_fixture.py` from the real Python motion code; vitest
  asserts eyes, extrinsics and projected pixels match (<=1e-5 m, <=1e-3 px), and that a
  gsplat.js `Camera` fed our pose produces the same view matrix.
* `scripts/make_reference_frames.py` renders the same poses with the CUDA renderer;
  `web/e2e/capture.mjs` screenshots the browser at the same `(axis, u)`; and
  `scripts/compare_web_frames.py` reports PSNR/SSIM plus side-by-side strips:

  ```
  horizontal u0.00  39.91 dB  0.972     vertical u1.00  37.42 dB  0.972
  horizontal u0.50  40.45 dB  0.973     vertical u0.00  37.82 dB  0.972
  horizontal u1.00  38.80 dB  0.972     vertical u0.50  40.39 dB  0.972
  mean 39.13 dB
  ```

  Run the capture against a server whose input folder holds just that one image, so the
  target is the first scene the reel loads:

  ```powershell
  # out/one/input/20221029-DSC04075.jpg
  python -m webapp.server --port 8769 --input out/one/input --no-watch
  $env:REEL_URL = "http://127.0.0.1:8769/"; node web/e2e/capture.mjs out/web
  ```

  Jumping to a scene *after* others have played renders slightly differently in gsplat.js
  (~9 dB), so captures taken that way are not comparable with the reference. The reel itself
  never does this — skipping uses the crossfade path.

  The residue is blend-space (the CUDA path blends linearRGB then encodes; the browser
  blends display-encoded sRGB) and depth-sort order in heavy parallax, not geometry.
* `web/e2e/reel.mjs` walks the reel for N seconds and reports scenes played, fade phases,
  frame-time percentiles and heap.

## Development

```powershell
# terminal 1
uv run --extra web python -m webapp.server --port 8765
# terminal 2 (hot reload, proxies /api to 8765)
cd web && npm run dev
```

Rebuild `web/dist` (`npm run build`) after frontend changes when serving through FastAPI.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `503` page saying the frontend is not built | `cd web && npm install && npm run build` |
| `ModuleNotFoundError: fastapi` | `uv run --extra web ...`, or `uv sync --extra web` |
| Reel shows "waiting for splats" | the first builds are running; watch `/api/health` or the panel footer |
| Blocky/aliased render | raise **render scale**; lower it for slower GPUs |
| Something looks stale after a conversion change | bump `CACHE_VERSION` in `webapp/cache.py` (keys change, old entries are ignored) |

## Relationship to the existing pipeline

`sharp predict`, `sharp render`, `scripts/pipeline.py`, the playlists and the rendering of
`out/tracks/*.mp4` are untouched and still work. The web reel only reads `input/` and
`out/input_run/`; it never writes into `out/`.
