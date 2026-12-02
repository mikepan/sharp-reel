"""Render reference frames with the CUDA gsplat renderer for browser parity checks.

The browser draws the same gaussians through gsplat.js. Rendering the same pose
here gives an image to compare against a headless screenshot, which is how the web
renderer is validated without a human watching the screen.

Usage:
    uv run python scripts/make_reference_frames.py
    uv run python scripts/make_reference_frames.py --ply out/input_run/X.ply --width 1200
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from orbit_path import orbit_eyes  # noqa: E402
from sharp.utils import camera, gsplat, io  # noqa: E402
from sharp.utils.gaussians import load_ply  # noqa: E402
from webapp.motion import effective_sweep  # noqa: E402

# Defaults from scripts/camera_config.py / camera_config.Shot
STEPS = 90
WHIP_FRAMES = 7
INTRO_FRAMES = 7
WHIP_ANGLE = 10.0
WHIP_RATIO = 20.0
DRIFT_DEG = 6.0
MIN_FOCUS_DEPTH = 1.0


def render_frames(
    ply: Path,
    output_dir: Path,
    width: int,
    fractions: list[float],
    axes: list[str],
) -> list[dict]:
    gaussians, metadata = load_ply(ply)
    device = torch.device("cuda")
    # The camera model works in CPU space (as in render_ply.py); only the
    # rasteriser needs the gaussians on the GPU.
    gaussians_device = gaussians.to(device)

    src_width, src_height = metadata.resolution_px
    f_px = metadata.focal_length_px
    height = int(round(width * src_height / src_width))
    height += height % 2

    # Same pinhole model the browser uses: scale the focal length with the image and
    # keep the principal point at the image centre (gsplat.js' projection assumes it).
    scale = height / src_height
    intrinsics = torch.tensor(
        [
            [f_px * scale, 0, width / 2.0, 0],
            [0, f_px * scale, height / 2.0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )

    model = camera.create_camera_model(
        gaussians,
        intrinsics,
        resolution_px=(width, height),
        lookat_mode="point",
        min_depth_focus=MIN_FOCUS_DEPTH,
    )
    renderer = gsplat.GSplatRenderer(color_space=metadata.color_space, background_color="black")

    rows: list[dict] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for axis in axes:
        vertical = axis == "vertical"
        focus = max(MIN_FOCUS_DEPTH, model.depth_quantiles.focus)
        # Same parameterisation as the web player: arc angles in, lateral offset out,
        # shrunk when the scene cannot support the travel.
        half_drift, whip_rad = effective_sweep(
            focus, float(model.depth_quantiles.min), DRIFT_DEG, WHIP_ANGLE
        )
        amplitude = focus * math.tan(half_drift)

        eyes, stats = orbit_eyes(
            STEPS,
            amplitude,
            focus,
            math.degrees(whip_rad),
            WHIP_FRAMES,
            ratio=WHIP_RATIO,
            vertical=vertical,
            intro_frames=INTRO_FRAMES,
        )

        for fraction in fractions:
            index = int(round(fraction * (STEPS - 1)))
            info = model.compute(eyes[index])
            with torch.no_grad():
                result = renderer(
                    gaussians_device,
                    extrinsics=info.extrinsics[None].to(device),
                    intrinsics=info.intrinsics[None].to(device),
                    image_width=info.width,
                    image_height=info.height,
                )
            rgb = (
                (result.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
            )

            tag = f"u{fraction:.2f}".replace(".", "p")
            path = output_dir / f"{ply.stem}_{axis}_{tag}.png"
            io.save_image(rgb, path)

            view = info.extrinsics.detach().cpu().numpy().tolist()
            rows.append(
                {
                    "image": str(path),
                    "axis": axis,
                    "u": fraction,
                    "frame": index,
                    "eye": eyes[index].tolist(),
                    "view": view,
                    "focus_m": focus,
                    "amplitude_m": amplitude,
                    "width": width,
                    "height": height,
                    "f_px_scaled": float(f_px * scale),
                    "stats": stats,
                }
            )
            print(f"  {path.name}  ({width}x{height})")

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ply", type=Path, default=ROOT / "out" / "input_run" / "20221029-DSC04075.ply"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "out" / "reference")
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--axes", nargs="+", default=["horizontal", "vertical"])
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "out" / "reference" / "reference.json"
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("reference rendering needs CUDA", file=sys.stderr)
        return 1

    rows = render_frames(args.ply, args.output_dir, args.width, args.fractions, args.axes)
    args.manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {args.manifest} ({len(rows)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
