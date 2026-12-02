"""Animate the camera path as a 3 s / 30 fps video matching a clip.

A marker travels the arc while a readout reports the instantaneous angular speed,
so the mirrored intro, the slow drift and the accelerating whip are visible as
motion rather than inferred from a still.

Usage:
    uv run python scripts/animate_path.py -i out/input_run/scene.ply \
        --trajectory track_horizontal
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import imageio_ffmpeg
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch

from sharp.utils import camera
from sharp.utils.gaussians import load_ply

from camera_config import DEFAULTS, Shot
from orbit_path import orbit_eyes

INTRO_COLOR = "#7048e8"
SLOW_COLOR = "#3b7dd8"
WHIP_COLOR = "#e8590c"
TARGET_COLOR = "#2f9e44"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input-path", type=Path, required=True)
    p.add_argument("-o", "--output", type=Path, default=None)
    p.add_argument("--trajectory", default="track_horizontal",
                   choices=["track_horizontal", "track_vertical"])
    p.add_argument("--steps", type=int, default=DEFAULTS.steps)
    p.add_argument("--fps", type=int, default=DEFAULTS.fps)
    p.add_argument("--whip-frames", type=int, default=DEFAULTS.whip_frames)
    p.add_argument("--intro-frames", type=int, default=DEFAULTS.intro_frames)
    p.add_argument("--whip-angle", type=float, default=DEFAULTS.whip_angle)
    p.add_argument("--whip-ratio", type=float, default=DEFAULTS.whip_ratio)
    p.add_argument("--max-disparity", type=float, default=DEFAULTS.max_disparity)
    p.add_argument("--min-focus-depth", type=float, default=DEFAULTS.min_focus_depth)
    return p


def main() -> int:
    args = build_parser().parse_args()
    shot = Shot(steps=args.steps, fps=args.fps, whip_frames=args.whip_frames,
                intro_frames=args.intro_frames, whip_angle=args.whip_angle,
                whip_ratio=args.whip_ratio, max_disparity=args.max_disparity,
                min_focus_depth=args.min_focus_depth)
    vertical = args.trajectory.endswith("vertical")

    gaussians, metadata = load_ply(args.input_path)
    w, h = metadata.resolution_px
    f_px = metadata.focal_length_px
    intrinsics = torch.tensor(
        [[f_px, 0, (w - 1) / 2, 0], [0, f_px, (h - 1) / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
    )
    model = camera.create_camera_model(
        gaussians, intrinsics, resolution_px=metadata.resolution_px,
        lookat_mode="point", min_depth_focus=shot.min_focus_depth,
    )
    focus = max(shot.min_focus_depth, model.depth_quantiles.focus)
    params = camera.TrajectoryParams(type=args.trajectory, max_disparity=shot.max_disparity,
                                     num_steps=shot.steps, lookat_mode="point")
    max_off = camera.compute_max_offset(gaussians, params, metadata.resolution_px, f_px)
    amp = float(max_off[1] if vertical else max_off[0])

    eyes, stats = orbit_eyes(shot.steps, amp, focus, shot.whip_angle, shot.whip_frames,
                             ratio=shot.whip_ratio, vertical=vertical,
                             intro_frames=shot.intro_frames)
    centers = eyes.numpy()

    if vertical:
        pa, pb, ta, tb = centers[:, 2], -centers[:, 1], focus, 0.0
        xlab, ylab = "z  (m, forward / depth)", "height  (m, up)"
    else:
        pa, pb, ta, tb = centers[:, 0], centers[:, 2], 0.0, focus
        xlab, ylab = "x  (m, right)", "z  (m, forward / depth)"

    whip_start = shot.steps - shot.whip_frames
    colors = [INTRO_COLOR if i < shot.intro_frames
              else (SLOW_COLOR if i < whip_start else WHIP_COLOR)
              for i in range(shot.steps)]

    fig, ax = plt.subplots(figsize=(8.4, 7.6), dpi=130)
    ax.plot(pa, pb, color="#ced4da", lw=2.0, zorder=1)
    ax.scatter([ta], [tb], marker="*", s=300, c=TARGET_COLOR, zorder=3,
               edgecolor="white", linewidth=0.8)
    ax.annotate(f"fixed target (0, 0, {focus:.2f} m)", (ta, tb),
                textcoords="offset points", xytext=(12, -4), fontsize=8.4, color="#2b8a3e")
    ax.add_patch(plt.Circle((ta, tb), stats["radius"], fill=False, ls=":", lw=0.9,
                            color="#adb5bd", zorder=0))
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.2, linestyle=":")
    ax.set_aspect("equal", adjustable="box")
    half = max(1.0, 0.62 * abs(pa[-1] - pa[0]) + 0.5)
    ax.set_xlim(0.5 * (pa.min() + ta) - half, 0.5 * (pa.min() + ta) + half)
    ax.set_ylim(-0.4, focus + 0.7)

    from matplotlib.collections import LineCollection

    trail = LineCollection([], linewidths=3.2, zorder=4)
    ax.add_collection(trail)
    dot, = ax.plot([], [], "o", ms=11, color=WHIP_COLOR, zorder=6)
    ray, = ax.plot([], [], lw=1.0, color="#495057", alpha=0.8, zorder=2)
    label = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=8.6,
                    family="monospace", color="#343a40",
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ced4da", alpha=0.9))
    title = ax.set_title(f"{args.input_path.stem} — {args.trajectory}", fontsize=10)

    def update(i: int):
        trail.set_segments([np.array([[pa[j], pb[j]], [pa[j + 1], pb[j + 1]]]) for j in range(i)])
        if i:
            trail.set_colors(colors[:i])
        dot.set_data([pa[i]], [pb[i]])
        ray.set_data([pa[i], ta], [pb[i], tb])
        phase = ("intro" if i < shot.intro_frames
                 else ("drift" if i < whip_start else "whip"))
        speed = (math.degrees(float(np.linalg.norm(centers[i] - centers[i - 1])) / stats["radius"])
                 * shot.fps) if i else 0.0
        label.set_text(f"frame {i:02d}/{shot.steps - 1}  ·  {phase}\n"
                       f"{speed:.1f} deg/s  ·  radius {stats['radius']:.2f} m")
        return trail, dot, ray, label, title

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    output = args.output or (Path("out") / "plots" /
                             f"{args.input_path.stem}_{args.trajectory}_animated.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=shot.fps, bitrate=4000)
    with writer.saving(fig, str(output), dpi=130):
        for i in range(shot.steps):
            update(i)
            writer.grab_frame()
    plt.close(fig)
    print(f"wrote {output} ({shot.steps} frames @ {shot.fps} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
