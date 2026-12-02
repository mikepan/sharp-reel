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

The transport sits at the bottom; the gear opens the reel settings. Everything applies
live and is remembered in `localStorage`.

| Control | Meaning |
| --- | --- |
| **Track orientation** | horizontal / vertical move (the two tracks the pipeline used to render) |
| **Shot duration** | 1–12 s per scene |
| **Whip length** | 0–2 s of accelerated tail |
| **Whip sweep** | 0–60° of extra arc |
| **Whip speed-up** | how much faster the tail moves than the drift (1–40×) |
| **Mirrored intro** | 0–1.5 s lead-in mirroring the whip (0 = off) |
| **Parallax** | drift amplitude as a fraction of scene depth (0.01–0.2) |
| **Crossfade length** | 0–1500 ms of dissolve between scenes (0 = hard cut) |
| **Render scale** | 50–100 % of the device-pixel canvas (lower = faster) |
| Presets | `video default` reproduces the rendered clips (3 s, 7-frame whip/intro, 22°, 20×, 0.075) |

Keyboard: `space` play/pause, `n` next scene, `s` settings, `h` hide UI, `←`/`→` seek.
The chrome fades out after 2.6 s of stillness and on pause.

## CLI

```
python -m webapp.server [--host 127.0.0.1] [--port 8765] [--input input] [--cache cache]
                        [--legacy-ply out/input_run] [--no-legacy] [--device auto|cuda|cpu]
                        [-c checkpoint.pt] [--no-warm] [--no-watch] [--open] [-v]
```

* `--no-legacy` ignores existing PLYs and always runs the model.
* `--no-warm` starts with an empty queue (the watcher still fills it).
* `--no-watch` disables the input folder watcher.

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

### Crossfade

The blend is a real mix of two live renders, not a fade through black. The last
`crossfade length` of a shot overlaps the first moments of the next one: the outgoing
scene is still in its whip while the incoming scene starts its intro, and the incoming
canvas' opacity ramps 0 -> 1.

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
  horizontal u0.00  37.35 dB  0.968     vertical u1.00  31.82 dB  0.959
  horizontal u0.50  38.75 dB  0.963     vertical u0.00  36.74 dB  0.970
  horizontal u1.00  34.74 dB  0.964     vertical u0.50  38.89 dB  0.963
  mean 36.38 dB
  ```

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
