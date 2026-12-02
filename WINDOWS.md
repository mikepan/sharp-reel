# Windows + CUDA setup notes

The upstream `README.md` assumes Linux/conda. These are the steps that actually
work on Windows 11 with an NVIDIA GPU (RTX 4090, driver 617.14, CUDA 13.2 UMD).

## 1. Environment

```powershell
uv sync
```

`pyproject.toml` points `torch`/`torchvision` at PyTorch's CUDA 13.2 wheel index
(`[[tool.uv.index]]` + `[tool.uv.sources]`), because the wheels on PyPI for
Windows are **CPU-only** — installing `torch` normally silently gives you
`2.15.0+cpu`. After `uv sync`:

```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.15.0+cu132 True
```

## 2. One-time toolchain (admin)

`gsplat` ships no Windows binaries — its CUDA kernels are JIT compiled on first
use, which needs `nvcc`, MSVC and the Windows SDK:

```powershell
winget install --id Nvidia.CUDA -e                          # 13.5
winget install --id Microsoft.WindowsSDK.10.0.26100 -e      # UCRT headers (corecrt.h)
```

plus Visual Studio Build Tools with *Desktop development with C++*
(`Microsoft.VisualStudio.Component.VC.Tools.x86.x64`).

## 3. Patch gsplat and build once

```powershell
uv run python scripts/setup_windows_cuda.py
```

It applies three fixes in `site-packages/gsplat` (all are upstream Windows bugs)
and compiles the extension (~2.5 min, cached afterwards):

| # | Problem | Fix |
|---|---------|-----|
| 1 | `cl.exe` rejects GCC flag `-Wno-attributes` (D8021) | drop it on `os.name == "nt"` |
| 2 | CUDA 13 CCCL refuses MSVC's traditional preprocessor | nvcc `-Xcompiler /Zc:preprocessor` |
| 3 | `__INS__` explicit instantiations add `const` to by-value params → `LNK2019` (Itanium ABI ignores top-level cv, MSVC does not) | regenerate macros from `Rasterization.h` |
| 4 | every `import gsplat` re-checks for `cl.exe` | load the cached `.pyd` directly |

The script is idempotent; re-run it after any `uv sync --reinstall` /
`uv add gsplat` (those wipe the patches).

## 4. Run

```powershell
uv run sharp predict -i input\photo.png -o out\gaussians --render
```

`--device` defaults to `cuda` when available. On a 4090: ~1 s inference,
~0.4 s trajectory render, checkpoint (~1 GB) auto-downloaded on first run.

Rendered `.ply` splats are viewable in any 3DGS viewer; the `--render` flag
additionally writes `teaser.mp4` / `teaser.depth.mp4`.
