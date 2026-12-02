# Track pipeline

Renders orbital camera moves from a single image with SHARP, then assembles them
into playlists. Everything is driven by one config file, so the renderer, the
plots, the animation and the playlist builder always agree.

```
input/*.png ──predict──> out/input_run/*.ply ──render──> out/tracks/{horizontal,vertical}/*.mp4
                                                              │
                                        ┌─────────────────────┴──────────────────┐
                                        ▼                                        ▼
                             out/playlists/*_tracks.mp4                 out/plots/*.png / *.mp4
```

## Run everything

```powershell
uv sync                                        # environment (see ../WINDOWS.md)
uv run python scripts/setup_windows_cuda.py    # one-time gsplat CUDA build
uv run python scripts/pipeline.py              # predict -> render -> playlist -> plots
```

Outputs are pruned to match `input/` on every run — clips or `.ply` files left over
from a previous image set are deleted first, so they can't leak into a playlist.
`.depth.mp4` companions are dropped when `render_depth` is off.

Useful variants:

```powershell
uv run python scripts/pipeline.py --skip-predict   # reuse existing .ply
uv run python scripts/pipeline.py --skip-render    # rebuild playlists/plots only
uv run python scripts/pipeline.py --plot-only      # diagrams only
uv run python scripts/pipeline.py --whip-angle 30 --whip-frames 5
```

## Files

| file | role |
|---|---|
| `camera_config.py` | **all defaults** — the single place to tune |
| `orbit_path.py` | the camera move maths: arc + speed profile |
| `render_ply.py` | renders a `.ply` (or a folder) to `.mp4` |
| `make_playlist.py` | crossfaded playlist from a folder of clips |
| `plot_camera_path.py` | static path diagram |
| `animate_path.py` | animated path diagram, 1:1 with a clip |
| `pipeline.py` | runs the stages in order |
| `setup_windows_cuda.py` | patches + builds gsplat for Windows/CUDA |

## The move

One circular arc around a fixed look-at target, so the camera–subject distance
never changes. Only the angular **speed** varies:

```
fast intro (mirror of the whip)  →  slow drift  →  fast whip
```

The speed profile is a smoothstep ramp, so there is no velocity step at any
phase boundary. The whip is mirrored at the start (reversed and decelerating) so
the clip reads the same way in and out.

## Tunable variables

All defaults live in `camera_config.py` (`DEFAULTS`); every one is also a CLI
flag on the scripts that use it. Print them with
`uv run python scripts/camera_config.py`.

### Timing

| variable | default | effect |
|---|---|---|
| `steps` | 90 | frames per clip (90 = 3 s) |
| `fps` | 30 | playback rate |
| `whip_frames` | 7 | length of the fast tail; the intro mirror uses the same count |
| `intro_frames` | 7 | mirrored fast lead-in; `0` disables it |

### Motion

| variable | default | effect |
|---|---|---|
| `max_disparity` | 0.075 | drift amplitude as a fraction of scene depth — sets the whole arc's radius |
| `min_focus_depth` | 1.0 | floor for the auto look-at depth (m); only binds for very close scenes |
| `whip_angle` | 22.0 | extra degrees swept by the whip (and its mirror) |
| `whip_ratio` | 20.0 | tail speed relative to the drift; higher = snappier, more strobing |
| `whip_blur` | 0 | temporal smear over the tail, in frames; `0` = crisp |

### Output

| variable | default | effect |
|---|---|---|
| `canvas` | 1920x1080 | playlist canvas; clips are letterboxed, never cropped |
| `render_depth` | False | also write a colourised `.depth.mp4` (costs ~6× the colour render) |
| `xfade_frames` | 7 | crossfade between clips; `0`-ish reads as a hard cut |
| `label` | True | burns the clip name into the playlist |
| `crf` | 18 | x264 quality (lower = better/bigger) |

### Per-run only (not in the config)

| flag | script | effect |
|---|---|---|
| `--trajectory` | render/plot/animate | `track_horizontal` or `track_vertical` |
| `--look-at X,Y,Z` | render/plot | explicit world-space target instead of the auto focus point |
| `--background` | render | `black`, `white`, `random_color`, `random_pixel` |
| `--color-space` | render | `linearRGB` / `sRGB`; defaults to the `.ply` metadata |
| `--eps` | render | splat low-pass filter; larger = softer, fewer needle artifacts |
| `--depth` | render | also write the colourised `.depth.mp4` companion (off by default) |

Writing a `.depth.mp4` costs ~0.2 s per frame (matplotlib `turbo` colormap over the
full-resolution depth buffer, then a second encode) versus ~0.03 s for the colour
stream, so a 90-frame clip is ~7 s colour-only and ~25 s with depth. Turn it on only
when you actually need per-pixel depth.

## Practical limits

The reconstruction only contains what one photo saw — roughly a ±23° wedge for a
46° horizontal FOV. The whip sweeps 22°, so it stays just inside; past that the
camera looks at geometry that was never observed and the frame falls apart.

`--whip-ratio` above ~25 or `--whip-frames` below ~5 start to strobe (each frame
is a large angular jump). If you want more drama, raise `whip_angle` and accept
the artifacts rather than raising the speed.

## Performance

Measured on an RTX 4090, 10 images, warm run (model load excluded):

| stage | before | after | what changed |
|---|---|---|---|
| load image | 55 ms | 20 ms | — |
| preprocess (resize to 1536²) | 18 ms | 6 ms | — |
| **forward pass** | 866 ms | 686 ms | — |
| **unproject** | 4625 ms | **227 ms** | GPU float32 SVD (chunked) + vectorised quaternion conversion |
| **write .ply (63 MB)** | 2918 ms | **162 ms** | structured array instead of 1.2M Python tuples |
| **total** | **8.48 s/img** | **1.10 s/img** | 7.7× |

10 images: **84.8 s → 11.0 s**. Model load is another ~8 s, once per process.

Getting under 10 s for ten images:

| variant | per image | 10 images |
|---|---|---|
| current (fp32, writes .ply) | 1.10 s | 11.0 s |
| `--no-save` (render from memory) | 0.99 s | 9.9 s |
| `--bf16` (bfloat16 forward) | 0.78 s | 7.8 s |
| `--bf16 --no-save` | ~0.67 s | 6.7 s |

`uv run python scripts/profile_predict.py -i input --limit 10 --bf16 --no-save`

Caveats: bf16 changes the numerics (not yet A/B'd against fp32 renders); skipping
`.ply` means the 3D asset is never written, which is fine if you only want video.
Profile on an idle GPU — stray processes or a running ComfyUI can inflate the
forward pass 20× or more.

## Regenerating clean

```powershell
Remove-Item -Recurse -Force out\tracks, out\playlists, out\plots, out\input_run
uv run python scripts/pipeline.py
```
