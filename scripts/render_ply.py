"""Render an orbital camera move for one .ply (or a directory of them).

The camera travels one arc around a fixed look-at target: a fast mirrored intro,
a slow drift, then a faster whip, with continuous angular acceleration between
the phases. Every tunable lives in `camera_config.py`.

Usage:
    uv run python scripts/render_ply.py -i out/input_run -o out/tracks/horizontal \
        --trajectory track_horizontal
    uv run python scripts/render_ply.py -i scene.ply -o out/test --whip-angle 30 --whip-frames 5
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import torch

from sharp.utils import camera, gsplat, io
from sharp.utils.gaussians import load_ply

from camera_config import DEFAULTS, Shot
from orbit_path import orbit_eyes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input-path", type=Path, required=True, help=".ply file or a directory of them")
    p.add_argument("-o", "--output-path", type=Path, required=True, help="directory for the .mp4 clips")
    p.add_argument("--trajectory", default="track_horizontal",
                   choices=["track_horizontal", "track_vertical"],
                   help="screen axis the move follows")

    g = p.add_argument_group("timing")
    g.add_argument("--steps", type=int, default=DEFAULTS.steps, help="frames per clip")
    g.add_argument("--fps", type=int, default=DEFAULTS.fps, help="playback rate")
    g.add_argument("--whip-frames", type=int, default=DEFAULTS.whip_frames,
                   help="length of the fast tail (and of the mirrored intro)")
    g.add_argument("--intro-frames", type=int, default=DEFAULTS.intro_frames,
                   help="mirrored fast lead-in; 0 disables")

    m = p.add_argument_group("motion")
    m.add_argument("--max-disparity", type=float, default=DEFAULTS.max_disparity,
                   help="drift amplitude as a fraction of scene depth")
    m.add_argument("--min-focus-depth", type=float, default=DEFAULTS.min_focus_depth,
                   help="floor for the auto look-at depth (metres)")
    m.add_argument("--whip-angle", type=float, default=DEFAULTS.whip_angle,
                   help="extra degrees swept by the whip")
    m.add_argument("--whip-ratio", type=float, default=DEFAULTS.whip_ratio,
                   help="tail speed relative to the drift")
    m.add_argument("--whip-blur", type=int, default=DEFAULTS.whip_blur,
                   help="temporal smear frames on the tail; 0 = off")
    m.add_argument("--look-at", default=None, metavar="X,Y,Z",
                   help="explicit target; defaults to the auto focus point")

    r = p.add_argument_group("renderer")
    r.add_argument("--background", default="black",
                   choices=["black", "white", "random_color", "random_pixel"])
    r.add_argument("--color-space", default=None, choices=["linearRGB", "sRGB"],
                   help="defaults to the .ply metadata")
    r.add_argument("--eps", type=float, default=1e-2,
                   help="splat low-pass filter; larger = softer, fewer needles")
    r.add_argument("--depth", dest="render_depth", action="store_true", default=DEFAULTS.render_depth,
                   help="also write a colourised .depth.mp4 companion (off by default: "
                        "it costs ~6x more than the colour render)")
    return p


def main() -> int:
    args = build_parser().parse_args()
    shot = Shot(
        steps=args.steps, fps=args.fps, whip_frames=args.whip_frames,
        intro_frames=args.intro_frames, max_disparity=args.max_disparity,
        min_focus_depth=args.min_focus_depth, whip_angle=args.whip_angle,
        whip_ratio=args.whip_ratio, whip_blur=args.whip_blur,
    )

    if not torch.cuda.is_available():
        print("rendering requires CUDA", file=sys.stderr)
        return 1

    plys = sorted(args.input_path.glob("*.ply")) if args.input_path.is_dir() else [args.input_path]
    if not plys:
        print(f"no .ply files in {args.input_path}", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    vertical = args.trajectory.endswith("vertical")

    for ply in plys:
        gaussians, metadata = load_ply(ply)
        width, height = metadata.resolution_px
        f_px = metadata.focal_length_px
        intrinsics = torch.tensor(
            [
                [f_px, 0, (width - 1) / 2.0, 0],
                [0, f_px, (height - 1) / 2.0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=torch.float32,
        )
        model = camera.create_camera_model(
            gaussians, intrinsics, resolution_px=metadata.resolution_px,
            lookat_mode="point", min_depth_focus=shot.min_focus_depth,
            lookat_point=tuple(float(v) for v in args.look_at.split(",")) if args.look_at else None,
        )
        params = camera.TrajectoryParams(
            type=args.trajectory, max_disparity=shot.max_disparity,
            num_steps=shot.steps, lookat_mode="point",
        )
        max_off = camera.compute_max_offset(gaussians, params, metadata.resolution_px, f_px)
        amp = float(max_off[1] if vertical else max_off[0])
        focus = max(shot.min_focus_depth, model.depth_quantiles.focus)

        eyes, stats = orbit_eyes(
            shot.steps, amp, focus, shot.whip_angle, shot.whip_frames,
            ratio=shot.whip_ratio, vertical=vertical, intro_frames=shot.intro_frames,
        )
        print(
            f"  {ply.name}: radius {stats['radius']:.2f} m | intro {stats['intro_deg']:.1f} deg | "
            f"drift {stats['drift_deg']:.1f} deg | tail {stats['tail_deg']:.1f} deg"
        )

        renderer = gsplat.GSplatRenderer(
            color_space=args.color_space or metadata.color_space,
            background_color=args.background,
            low_pass_filter_eps=args.eps,
        )
        out_path = args.output_path / f"{ply.stem}.mp4"
        writer = io.VideoWriter(out_path, fps=shot.fps, render_depth=args.render_depth)
        g = gaussians.to(device)
        whip_start = shot.steps - shot.whip_frames
        recent: deque[torch.Tensor] = deque(maxlen=max(2, shot.whip_blur))

        for i, eye in enumerate(eyes):
            info = model.compute(eye)
            result = renderer(
                g,
                extrinsics=info.extrinsics[None].to(device),
                intrinsics=info.intrinsics[None].to(device),
                image_width=info.width,
                image_height=info.height,
            )
            color = (result.color[0].permute(1, 2, 0) * 255.0).to(dtype=torch.uint8)
            if shot.whip_blur > 1 and i >= whip_start:
                recent.append(result.color[0])
                color = (torch.stack(list(recent)).mean(dim=0).permute(1, 2, 0) * 255.0).to(
                    dtype=torch.uint8
                )
            else:
                recent.append(result.color[0])
            writer.add_frame(color, result.depth[0])
        writer.close()
        print(f"    -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
