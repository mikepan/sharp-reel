# Live web viewer for SHARP splats — implementation plan

Status: **delivered as the reel-only scope** (browser-side, no manual camera control —
orientation, timing and fades are reel settings; no orbit/scrub of the camera itself).
The user-facing guide is [web-reel.md](web-reel.md); this file records the design work.

## 1. Goal

Stop producing video files. Generate each image's 3D Gaussians once, cache them, and serve
the splats to a browser that performs the camera move **in real time at viewport
resolution**. Track orientation and all timing parameters become interactive controls.
No per-frame rasterisation on the server, no h264 encoding, no per-image mp4s.

## 2. What the repo does today (measured, not assumed)

| Fact | Value |
| --- | --- |
| Input | 14 JPEGs in `input/`, 3000x2004 each (31 MB total) |
| Gaussians per image | **1,179,648** (internal 1536x1536 pass) |
| PLY on disk | **63 MB** per image, 882 MB for `out/input_run` |
| Render | `render_ply.py` rasterises **3000x2004** (even-padded to 3008x2016 in the mp4) via gsplat on CUDA |
| Frames | 90 per clip @ 30 fps = 3 s, two clips (horizontal + vertical) |
| Encoding | imageio-ffmpeg, h264 CRF 18, 1.9 MB per clip; 64 MB of clips + 42 MB playlists |
| Motion | `scripts/orbit_path.py`: one arc around a fixed look-at, mirrored whip intro + linear drift + smoothstep whip, constant radius |
| Camera | `src/sharp/utils/camera.py`: focus = 10th-percentile depth (floored at 1 m), amplitude = `max_disparity * image_diagonal * min_depth`, up = `(0,-1,0)` |
| Machine | RTX 4090 24 GB, torch 2.15.0+cu132, uv 0.11.23, node 22 / npm 10.9.8 (no pnpm) |

Cost being removed: 90 frames x 6 Mpx x 2 tracks of rasterisation per image, plus ~128 MB
of video per source batch, plus a GPU-only, non-interactive workflow.

## 3. Key technical finding (why this is low-risk)

`gsplat.js` (npm `gsplat@1.2.9`) turns out to match SHARP's camera model **exactly**:

* `CameraData` exposes **`fx` / `fy`** directly (not just FOV), so intrinsics come straight
  from the PLY metadata: `fx = fy = f_px * (renderH / H)`, principal point at the canvas centre.
* Its projection matrix is built for a camera looking down **+Z with Y down** and maps to
  `ndc.x = 2*fx*x/(w*z)`, `ndc.y = -2*fy*y/(h*z)` — i.e. the OpenCV convention SHARP uses.
* Its view matrix is `[R^T | -R^T t]` where `R` is the rotation supplied via
  `camera.rotation`. So passing `position = eye` and the quaternion of
  `R = [right | down | front]` reproduces `camera.create_camera_matrix(..., inverse=True)`
  bit-for-bit (to float precision).

It also loads the compact `.splat` format natively (`Loader.LoadAsync`), whose 32-byte
layout maps 1:1 onto our PLY fields:

```
0..11   position xyz        f32    (PLY x,y,z)
12..23  scale xyz           f32    (exp(PLY scale_0..2)) -- already linear in Gaussians3D.singular_values
24..27  colour rgba         u8     (0.5 + SH_C0 * f_dc, then *255; alpha = opacity * 255)
28..31  rotation w,x,y,z    u8     (normalised quaternion * 128 + 128; PLY rot_0..3 order)
```

Our PLY is already exported with **sRGB** `f_dc` precisely so public viewers work, so no
colour conversion is needed on the web path.

## 4. Architecture

```
input/*.jpg ──┐
              ├─► cache builder (once per image, ~1 s GPU) ─► cache/<key>/splat.bin
out/input_run ├       (ingests existing .ply when present)     cache/<key>/meta.json
    *.ply ────┘                                                cache/<key>/thumb.jpg
                                   │
                     FastAPI (uvicorn, 127.0.0.1:8765)
                     static SPA + JSON + binary, ETag/immutable
                                   │
             browser: gsplat.js WebGL2, camera driven per frame by motion.ts
```

### 4.1 Cache (the "never recompute" requirement)

* Key = `sha256(image bytes)[:16]` + format version, e.g. `v1-3f9c...`. Renames/reorders do
  not invalidate; edits and re-encodes do.
* Per entry: `splat.bin` (37.7 MB), `meta.json` (~2 KB), `thumb.jpg` (~30 KB), optional
  `source.jpg` (max 1600 px, for the UI).
* Build order: write `splat.bin.tmp` -> fsync -> `os.replace` -> write `meta.json.tmp` ->
  `os.replace` (meta is the commit marker; a dir without meta is treated as absent and rebuilt).
* Splats are emitted **sorted by opacity descending**, so `?limit=N` is a free prefix slice
  (used for the quality budget and for progressive streaming).
* Legacy import: if `out/input_run/<stem>.ply` exists for an uncached image, load it with
  `sharp.utils.gaussians.load_ply` and convert — no model run, no 63 MB copy into `cache/`.
* 14 scenes = ~528 MB in `cache/` (E: has 499 GB free). `cache/` is gitignored.
* Single-flight per key (asyncio lock), plus one global GPU semaphore (the model is not
  re-entrant across threads).
* `meta.json` carries everything the client needs to be self-sufficient:
  `{key, name, version, width, height, f_px, splats, focus_m, min_depth_m, amp_x, amp_y,
  radius_x, radius_y, drift_deg_x, drift_deg_y, rgb_order, created, source_sha}`.

### 4.2 Server

`webapp/` (repo root), run as `uv run python -m webapp.server --port 8765`.

* FastAPI + uvicorn (`uv add fastapi uvicorn`; safe — only `uv add gsplat` /
  `uv sync --reinstall` wipe the Windows patches documented in WINDOWS.md).
* Endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | `{ok, gpu, cuda, cache_dir, scenes, queued}` |
| GET | `/api/defaults` | shot defaults read from `scripts/camera_config.py` |
| GET | `/api/scenes` | `[{id, name, w, h, splats, ready, thumb, error}]` |
| GET | `/api/scenes/{id}` | `meta.json` (motion constants precomputed server-side) |
| GET | `/api/scenes/{id}/splat?limit=N` | raw `.splat` bytes, `ETag`, `immutable` |
| GET | `/api/scenes/{id}/thumb.jpg` · `/source.jpg` | UI imagery |
| POST | `/api/scenes/{id}/build` | force rebuild |
| POST | `/api/rescan` | re-scan `input/` |
| GET | `/api/events` | SSE: `queued / started / done / error` with progress |
| GET | `/*` | `web/dist` static SPA |

* The predictor (`sharp.cli.predict.predict_image` + `sharp.models.create_predictor`) is loaded
  **lazily in the worker thread**, only on a cache miss, so a fully warm cache needs no GPU
  and boots in <1 s.
* The web path never calls `sharp.utils.gsplat` (rasteriser) or ffmpeg. Importing
  `predict_image` does pull in `gsplat`, which costs ~1-2 s once at first generation; that is
  acceptable and avoids duplicating the prediction code.
* Watcher: poll `input/` every 2 s for added/removed/changed files, queue builds, emit SSE.
  This is what makes "infinite images" work with no restart.
* Serve `web/dist`; if missing, return a clear "run `npm run build`" error instead of 404s.

### 4.3 Browser

Vite + TypeScript + `gsplat@1.2.9`. `web/` package with `npm run build` -> `web/dist`.

* `src/motion.ts` — the ported camera path. Frame-rate independent: build the speed profile
  as a LUT sized from `duration_s`, `whip_s`, `intro_s` and the 30 fps reference, integrate
  to angles, interpolate at time `t`. Identical to `orbit_path.py` at the video defaults,
  smooth at any refresh rate.
* `src/camera.ts` — `R = [right|down|front]` from `create_camera_matrix`, quaternion via
  Shepperd, `camera.data.fx/fy` from meta, near/far 0.1/1000.
* `src/scene.ts` — `Loader.LoadAsync(/api/scenes/{id}/splat, scene)`, budget applied by
  fetching `?limit=`, prefetch of the next scene's bytes, disposal of the previous Splat.
* Controls: **orientation** (horizontal / vertical), **duration** (1–12 s), **whip**
  (s / degrees / speed ratio), **intro** on/off + length, **disparity amplitude**, playback
  (play/pause, scrub, loop, 0.25–2x, optional 30 fps cap), quality (render scale, splat
  budget, background), HUD (fps, ms/frame, splats), scene rail with thumbnails and build
  state, keyboard shortcuts, and full URL state for permalinks.
* Presets: `Video default` (3 s, 7 f whip, 7 f intro, 22 deg, 20x, 0.075 disparity) and a few
  alternatives, so the browser can reproduce today's clips exactly before you start tuning.

### 4.4 Files

```
webapp/__main__.py, server.py, cache.py, generate.py, splat.py, events.py
web/package.json, vite.config.ts, index.html, src/{main,api,motion,camera,scene,ui}.ts, styles.css
web/test/motion.test.ts            golden fixture vs Python
scripts/serve_web.py               thin launcher (uv run python scripts/serve_web.py)
scripts/export_motion_fixture.py   Python -> JSON golden data
scripts/make_reference_frames.py   Python gsplat -> PNG at frozen (track, t)
web/e2e/compare.mjs                Playwright screenshots + PSNR vs reference
docs/web-frontend-plan.md          this file
```

## 5. Verification (I cannot see your screen, so this is automated)

1. **Motion parity** — Python exports 60 samples x {H,V} x 3 presets (angles, eye positions,
   4x4 extrinsics). A vitest asserts the TS port matches to <=1e-6.
2. **Projection parity** — project known 3D points through the JS camera and through
   `K @ [R|t]`; assert <=0.01 px error.
3. **Visual parity** — `make_reference_frames.py` renders t=0/0.5/1 for both tracks at
   1200x801 from the same PLY; Playwright screenshots the page frozen at the same times;
   compare PSNR (target >28 dB) and hand you a side-by-side PNG.
4. **Cache** — second request does not touch the model (assert call count); a truncated
   `splat.bin` self-heals; rebuild is byte-identical.
5. **Perf** — the page reports avg/p95 frame ms; headless numbers are indicative only, so I
   will also ship a `?debug=1` HUD for you to read on your own GPU, and tune the default
   budget from the visual-parity run.

## 6. Phases

| # | Work | Est. | Exit criterion |
| --- | --- | --- | --- |
| 0 | Spike: one PLY -> `.splat` -> page -> camera parity -> screenshot compare | 1 h | one scene animates, screenshot matches reference |
| 1 | Cache + server + SSE + watcher + tests | 3 h | 14 scenes served, warm boot <1 s, cache hit proven |
| 2 | UI: rail, canvas, full control panel, presets, URL state | 4 h | all params live without reload |
| 3 | Parity/perf suite, tuning, docs | 2 h | tests green, default budget chosen |
| 4 | Optional: quantised payload (~20 B/splat), client-side reel with fades | 2-3 h | - |

## 7. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| **Sort cost at 1.18 M splats** (per-frame worker radix sort is the frame budget) | opacity-sorted `?limit=` budget (default tuned from measurement, likely 700 k–1.18 M); render scale 0.5–1.0; sort every 2nd frame if needed; worst case 500 k default, visually near-identical |
| Colour-space delta: video blends linearRGB then encodes, browser blends sRGB directly | accepted (~invisible except soft edges); optional custom shader with linear blend + gamma post-pass |
| gsplat.js / ANGLE quirks on Windows (float textures, worker sort) | verified in Phase 0; fallback `@mkkellogg/gaussian-splats-3d` (three.js, matrix injection) or half-float path |
| Model in-process holds ~1-2 GB VRAM | predictor loaded on miss only, unload-on-idle option |
| uv add disturbing the patched gsplat build | only `uv add fastapi uvicorn`; never `--reinstall`; documented in WINDOWS.md |

## 8. Explicitly unchanged

`sharp predict`, `sharp render`, `scripts/pipeline.py`, `camera_config.py`, the plotting
scripts and the existing mp4s stay exactly as they are. The web app is additive; nothing in
the current pipeline is deleted, so both paths can be compared side by side.
