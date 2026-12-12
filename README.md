# Realtime Mono to 3D Photoreel using Gaussian Splats

**sharp-reel** — a web-first fork with a realtime splat viewer, a debug reference renderer, and Windows/CUDA tooling.

> **About this fork.** This repository is a fork of Apple's
> [apple-aiml-research/ml-sharp](https://github.com/apple-aiml-research/ml-sharp).
> The SHARP model, the original inference code and the paper are Apple's work and remain
> under [LICENSE](LICENSE) and [LICENSE_MODEL](LICENSE_MODEL) (the model is released for
> non-commercial research use). This fork adds a realtime browser viewer, a faster inference
> stack, and Windows/CUDA setup notes.Those additions are distributed under the same Apple license.



## Features

| Area | What changed |
| --- | --- |
| **Live web reel** | `webapp/` (FastAPI) + `web/` (Vite/TypeScript/gsplat.js) stream cached `.splat` payloads and play the camera move in the browser in real time — no server rasterisation or video encoding. See [Live web reel](#live-web-reel). |
| **Reference renderer** | `scripts/render_reference.py` renders a single CUDA still at a chosen axis/`u`, so browser output can be compared against the offline rasteriser. |
| **Windows support** | CUDA 13.2 `torch` wheels via `pyproject.toml`, an idempotent `gsplat` patch/build script, and `run-web.bat` to start the reel. |
| **Faster** | Chunked GPU float32 SVD, vectorised quaternion conversion and structured-array `.ply` writing (about 7.7× faster end to end). Can process a 12MP photo into Gsplats in less than 1s on a 4090.    |

## Getting started

We recommend [uv](https://docs.astral.sh/uv/) for the environment (Python 3.13):

```powershell
uv sync
```

`pyproject.toml` points `torch`/`torchvision` at PyTorch's CUDA 13.2 wheel index
(`[[tool.uv.index]]` + `[tool.uv.sources]`), because the PyPI Windows wheels are
CPU-only — installing `torch` normally silently gives you `2.15.0+cpu`. Check it:

```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.15.0+cu132 True
```



## Windows + CUDA setup

The prediction network runs on CPU, CUDA and MPS; the reference renderer needs a
CUDA GPU. On Windows, `gsplat` ships no binaries, so its CUDA kernels are JIT-compiled on
first use. That needs `nvcc`, MSVC and the Windows SDK:

```powershell
winget install --id Nvidia.CUDA -e                       # CUDA toolkit (13.5 at time of writing)
winget install --id Microsoft.WindowsSDK.10.0.26100 -e   # UCRT headers (corecrt.h)
```

plus Visual Studio Build Tools with *Desktop development with C++*
(`Microsoft.VisualStudio.Component.VC.Tools.x86.x64`).

Then patch and build `gsplat` once (about 2.5 minutes, cached afterwards):

```powershell
uv run python scripts/setup_windows_cuda.py
```

The script fixes four upstream Windows problems and is idempotent — re-run it after any
`uv sync --reinstall` or `uv add gsplat`, which wipe the patches:

| # | Problem | Fix |
|---|---------|-----|
| 1 | `cl.exe` rejects GCC flag `-Wno-attributes` (D8021) | drop it on `os.name == "nt"` |
| 2 | CUDA 13 CCCL refuses MSVC's traditional preprocessor | nvcc `-Xcompiler /Zc:preprocessor` |
| 3 | `__INS__` explicit instantiations add `const` to by-value params → `LNK2019` | regenerate macros from `Rasterization.h` |
| 4 | every `import gsplat` re-checks for `cl.exe` | load the cached `.pyd` directly |

On Linux/macOS this section does not apply; use your platform's CUDA toolchain for
`gsplat`, or skip rendering and use the live web reel.

## Using the CLI

Prediction:

```powershell
sharp predict -i /path/to/input/images -o /path/to/output/gaussians
```

The model checkpoint is downloaded automatically on first run and cached at
`~/.cache/torch/hub/checkpoints/`. To use a manually downloaded checkpoint:

```powershell
wget https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
sharp predict -i /path/to/input/images -o /path/to/output/gaussians -c sharp_2572gikvuh.pt
```

The results are 3D Gaussian splats (3DGS) in the output folder. The `.ply` files are
compatible with public 3DGS renderers. We follow the OpenCV coordinate convention
(x right, y down, z forward); the scene centre is roughly at (0, 0, +z), so scale and
rotate when feeding a third-party viewer.

> **Precision:** prediction runs in fp32. An fp16 port is about 1.6× faster and halves the
> weights, but it loses too much detail to be usable (~47 dB PSNR against fp32 on average,
> as low as ~36 dB on foliage/texture-heavy images). Do not use it for outputs you intend
> to ship.

## Live web reel

The web reel turns each photograph into gaussians **once**, caches them as a compact
`.splat` payload, and evaluates the camera move per frame on the GPU in the browser — no
server-side rasterisation and no video encoding. Orientation and timing are adjustable
while it plays. A single offline reference renderer is kept for debugging (see
[Reference rendering](#reference-rendering-debug)).

```
input/*.jpg ──► cache/<key>/{splat.bin, meta.json}
out/input_run/*.ply ──┘            (ingested when present, no model run)

            FastAPI (0.0.0.0:8080) ── SPA + JSON + 36 MB `.splat` per scene
                        │
        gsplat.js (WebGL2), one camera move per scene, faded together
```

### Quick start

On Windows, `run-web.bat` builds the frontend when needed, serves the reel on port 8080
on every interface, prints the local and network URLs, and leaves the browser closed:

```powershell
run-web.bat                # build if needed, serve, print URLs
run-web.bat --local        # 127.0.0.1 only
run-web.bat --rebuild      # force a production frontend rebuild
run-web.bat --dev          # Vite hot reload on http://localhost:5173
run-web.bat --port 9000    # different port
run-web.bat --open         # also open the default browser
```

The manual equivalent:

```powershell
cd web
npm install
npm run build
cd ..
uv run python -m webapp.server
```

The server binds every interface by default, so any device on the network can open the
logged `network:` URL; pass `--local` to restrict it to this machine. Because this exposes
the photos in `input/` and lets anyone on the LAN trigger rebuilds, only use the default on
trusted networks.

The first start ingests existing `out/input_run/*.ply` files, so it needs no GPU. After
that a warm start reaches the first frame in under a second, and new images appear about a
second after they are dropped into `input/`. `cache/` is gitignored and content-addressed;
deleting it is always safe. Already in the venv without `uv sync`? Then
`.venv\Scripts\python.exe -m webapp.server` works too.

### Adding images

Drop files into `input/`. The watcher notices within ~1 s, predicts, converts and adds the
scene to the reel without a restart:

| path | measured |
| --- | --- |
| existing `.ply` ingested | ~0.6 s |
| model run, model already loaded | ~1.6 s |
| model run, first ever (loads checkpoint + gsplat) | ~12.5 s |
| cache hit | ~0.01 s |

### What the reel does

Each scene plays the arc defined in `scripts/orbit_path.py`: a mirrored whip intro, a slow
drift, then a faster whip, always looking at the scene's focus point on a constant-radius
circle. The tail of one move crossfades into the next.

Measured on an RTX 4090 through ANGLE/D3D11 at 1347x900: **60 fps** steady (p50 16.7 ms,
p95 18 ms) with 1,179,648 gaussians per scene. During a crossfade two scenes are drawn at
once: p50 stays 16.8 ms with p95 22 ms, so the blend holds ~60 fps with occasional frames
just under it. JS heap is flat at ~157 MB across scenes.

### CLI

```
python -m webapp.server [--host 0.0.0.0 | --local | --lan] [--port 8080] [--input input] [--cache cache]
                        [--legacy-ply out/input_run] [--no-legacy] [--device auto|cuda|cpu]
                        [-c checkpoint.pt] [--no-warm] [--no-watch] [--open] [-v]
```

* Binds every interface on port 8080 by default and logs the reachable URLs; `--local`
  restricts it to `127.0.0.1`, and `--lan` is kept as an explicit alias for the default.
* `--open` opens the reel in the default browser once serving.
* `--no-legacy` ignores existing PLYs and always runs the model.
* `--no-warm` starts with an empty queue (the watcher still fills it).
* `--no-watch` disables the input folder watcher.

### Access from another device

```powershell
uv run python -m webapp.server
# 22:00:09 INFO webapp: serving http://127.0.0.1:8080 ...
# 22:00:10 INFO webapp: network: http://192.168.1.10:8080
```

Open the `network:` URL on a phone or another machine on the same network. The SPA, its
assets, the `.splat` payloads and the SSE build feed all use relative URLs, so the same page
works unchanged from any address.

The listener is the interpreter itself, so the firewall has to allow that program inbound
rather than the port. If another machine cannot connect, add a rule from an **elevated**
PowerShell, pointing `-Program` at the interpreter that runs the server:

```powershell
$python = uv run python -c "import sys; print(sys.executable)"
New-NetFirewallRule -DisplayName "ml-sharp reel" -Direction Inbound -Action Allow `
  -Program $python -Protocol TCP -LocalPort 8080 -Profile Private
```

`uvicorn` also prints `Uvicorn running on http://0.0.0.0:8080`, which is the bind address,
not a URL to open.

### API

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/api/health` | device, scene counts, queue depth, whether `web/dist` exists |
| GET | `/api/defaults` | shot defaults read from `scripts/camera_config.py` |
| GET | `/api/scenes` | one entry per input image with build status |
| GET | `/api/scenes/{key}` | full metadata (intrinsics + motion constants) |
| GET | `/api/scenes/{key}/splat?limit=N` | the payload; immutable, ETagged, `limit` truncates to the N most opaque splats |
| GET | `/api/events` | SSE build feed |
| POST | `/api/rescan`, `/api/scenes/{key}/build` | force a scan / rebuild |

### How it works

#### Cache

* Key = `v1-<sha256(image)[:16]>`, so renames and reordering never invalidate, while edits
  and re-encodes do.
* `splat.bin` is the 32-byte-per-splat format gsplat.js loads natively: position `f32x3`,
  scale `f32x3` (linear metres), colour `u8x4` (sRGB + alpha), rotation `u8x4`
  (`w,x,y,z` as `q*128+128`).
* Splats are written **sorted by opacity descending**, so `?limit=N` is a prefix slice —
  that is the whole level-of-detail mechanism, no extra files.
* `meta.json` is written last and acts as the commit marker; a directory without it (or
  with a size-mismatched payload) is treated as absent and rebuilt.
* Only one build runs at a time (single worker + one semaphore); repeated requests for the
  same scene are deduplicated by key.

#### Camera parity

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

#### Crossfade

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

The geometry behind that is in `web/src/stage.ts` (one surface) and `web/src/reel.ts` (the
two-stage sequencer). Things that had to be handled:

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
  `width`/`height` metadata. A portrait shot can therefore crossfade over a landscape one
  (or a 3:2 over a 16:9) without either render being stretched, and the incoming scene keeps
  its correct shape as soon as it is promoted.

### Verification

Two layers, both runnable without a GPU:

```powershell
uv run --extra dev python -m pytest tests -q            # cache, splat layout, motion constants
cd web; npx vitest run                                  # orbit path vs Python golden fixtures
```

`web/test/fixtures/motion.json` is produced by
`uv run python scripts/export_motion_fixture.py` from the real Python motion code; vitest
asserts eyes, extrinsics and projected pixels match (<=1e-5 m, <=1e-3 px), and that a
gsplat.js `Camera` fed our pose produces the same view matrix.

### Development

```powershell
# terminal 1
uv run python -m webapp.server --local
# terminal 2 (hot reload, proxies /api to 8080)
cd web && npm run dev
```

Rebuild `web/dist` (`npm run build`) after frontend changes when serving through FastAPI.

### Troubleshooting

| Symptom | Fix |
| --- | --- |
| `503` page saying the frontend is not built | `cd web && npm install && npm run build` |
| `ModuleNotFoundError: fastapi` | run `uv sync` to install the web backend |
| Reel shows "waiting for splats" | the first builds are running; watch `/api/health` or the panel footer |
| Blocky/aliased render | raise **render scale**; lower it for slower GPUs |
| Something looks stale after a conversion change | bump `CACHE_VERSION` in `webapp/cache.py` (keys change, old entries are ignored) |

The web reel only reads `input/` and `out/input_run/`; it never writes into `out/`.
`sharp predict` is untouched and still writes `.ply` files.

## Reference rendering (debug)

`scripts/render_reference.py` renders one still frame with the CUDA gsplat rasteriser at the
same camera pose the web viewer uses at a given `u`. Use it to tell whether a difference
comes from the camera maths or the browser renderer:

```powershell
uv run python scripts/render_reference.py -i out/input_run/scene.ply --axis horizontal --u 0.5
uv run python scripts/render_reference.py -i scene.ply --axis vertical --u 0 -o ref.png
```

Defaults match the reel (`duration 4 s`, `drift 5°`, `whip 10°`, 30 fps reference);
override `--duration`, `--drift-deg`, `--whip-s`, `--whip-deg`, `--whip-ratio`, `--width`
and `--background` as needed. Output defaults to
`out/reference/<scene>_<axis>_u<tag>.png`. Requires CUDA.

## ## Acknowledgements

This repository builds on [Apple's ml-sharp](https://github.com/apple-aiml-research/ml-sharp)
release; the model architecture, original inference code and evaluation are Apple's. The
live web reel, reference renderer and Windows tooling are additions maintained in this fork.

The codebase also builds on multiple open-source contributions; please see
[ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) for details.

## License

Please check out the repository [LICENSE](LICENSE) before using the provided code and
[LICENSE_MODEL](LICENSE_MODEL) for the released models. The model license permits
non-commercial research use only; model weights are downloaded from Apple's CDN and are
never committed to this repository.
