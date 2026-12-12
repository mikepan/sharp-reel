"""Render one reference frame with the CUDA gsplat rasteriser.

The web viewer evaluates the camera move in the browser. Rendering the same pose
here with gsplat gives a still frame to compare against, which is the quickest
way to tell whether a difference comes from the camera maths or the renderer.

Usage:
    uv run python scripts/render_reference.py -i out/input_run/scene.ply --u 0.5
    uv run python scripts/render_reference.py -i scene.ply --axis vertical --u 0 --width 1200
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from camera_config import DEFAULTS  # noqa: E402
from orbit_path import orbit_eyes  # noqa: E402
from sharp.utils import camera, gsplat, io  # noqa: E402
from sharp.utils.gaussians import load_ply  # noqa: E402
from webapp.motion import effective_sweep  # noqa: E402

# Matches the reel defaults served by webapp.server /api/defaults.
DEFAULT_DURATION_S = 4.0
DEFAULT_DRIFT_DEG = 5.0
DEFAULT_WHIP_DEG = 10.0


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-i", "--ply", type=Path, required=True, help="input .ply file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output PNG (default: out/reference/<scene>_<axis>_u<tag>.png)",
    )
    parser.add_argument("--axis", choices=["horizontal", "vertical"], default="horizontal")
    parser.add_argument("--u", type=float, default=0.5, help="position along the shot, 0..1")
    parser.add_argument("--width", type=int, default=1200, help="output width in pixels")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    parser.add_argument("--drift-deg", type=float, default=DEFAULT_DRIFT_DEG)
    parser.add_argument(
        "--whip-s", type=float, default=DEFAULTS.whip_frames / DEFAULTS.fps
    )
    parser.add_argument("--whip-deg", type=float, default=DEFAULT_WHIP_DEG)
    parser.add_argument("--whip-ratio", type=float, default=DEFAULTS.whip_ratio)
    parser.add_argument("--min-focus-depth", type=float, default=DEFAULTS.min_focus_depth)
    parser.add_argument("--background", choices=["black", "white"], default="black")
    parser.add_argument(
        "--color-space",
        choices=["linearRGB", "sRGB"],
        default=None,
        help="defaults to the .ply metadata",
    )
    parser.add_argument("--eps", type=float, default=0.0, help="splat low-pass filter")
    return parser


def main() -> int:
    """Render one frame and write it to disk."""
    args = build_parser().parse_args()

    if not 0.0 <= args.u <= 1.0:
        print("--u must be between 0 and 1", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("reference rendering requires CUDA", file=sys.stderr)
        return 1

    gaussians, metadata = load_ply(args.ply)
    src_width, src_height = metadata.resolution_px
    f_px = metadata.focal_length_px

    width = max(2, args.width)
    height = max(2, round(width * src_height / src_width))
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
        min_depth_focus=args.min_focus_depth,
    )
    focus = max(args.min_focus_depth, float(model.depth_quantiles.focus))
    half_drift, whip_rad = effective_sweep(
        focus, float(model.depth_quantiles.min), args.drift_deg, args.whip_deg
    )
    amplitude = focus * math.tan(half_drift)

    frames = max(4, round(args.duration * DEFAULTS.fps))
    whip_frames = max(1, round(args.whip_s * DEFAULTS.fps))
    intro_frames = whip_frames if whip_frames < frames - 1 else 0
    vertical = args.axis == "vertical"

    eyes, _ = orbit_eyes(
        frames,
        amplitude,
        focus,
        math.degrees(whip_rad),
        whip_frames,
        ratio=args.whip_ratio,
        vertical=vertical,
        intro_frames=intro_frames,
    )
    index = round(args.u * (frames - 1))
    info = model.compute(eyes[index])

    renderer = gsplat.GSplatRenderer(
        color_space=args.color_space or metadata.color_space,
        background_color=args.background,
        low_pass_filter_eps=args.eps,
    )
    with torch.no_grad():
        result = renderer(
            gaussians.to(torch.device("cuda")),
            extrinsics=info.extrinsics[None].to("cuda"),
            intrinsics=info.intrinsics[None].to("cuda"),
            image_width=info.width,
            image_height=info.height,
        )

    rgb = (
        (result.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0)
        .to(dtype=torch.uint8)
        .cpu()
        .numpy()
    )
    tag = f"u{args.u:.2f}".replace(".", "p")
    output = args.output or ROOT / "out" / "reference" / f"{args.ply.stem}_{args.axis}_{tag}.png"
    io.save_image(rgb, output)

    print(f"wrote {output} ({width}x{height})")
    print(f"  axis={args.axis} u={args.u:.3f} frame={index}/{frames - 1} focus={focus:.3f} m")
    print(f"  eye={[round(float(v), 4) for v in eyes[index]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
