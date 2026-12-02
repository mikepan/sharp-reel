"""Plot the orbital camera path — plan view for horizontal, elevation for vertical.

Purple is the mirrored intro, blue the slow drift, orange the whip. Every ray ends
on the same fixed target, and the dotted circle is the constant orbit radius.

Usage:
    uv run python scripts/plot_camera_path.py -i out/input_run/scene.ply \
        --trajectory track_horizontal
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

from sharp.utils import camera
from sharp.utils.gaussians import load_ply

from camera_config import DEFAULTS, Shot
from orbit_path import orbit_eyes

TARGET_COLOR = "#2f9e44"
INTRO_COLOR = "#7048e8"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input-path", type=Path, required=True, help="the .ply to plot")
    p.add_argument("-o", "--output", type=Path, default=None, help="output png")
    p.add_argument("--trajectory", default="track_horizontal",
                   choices=["track_horizontal", "track_vertical"])
    p.add_argument("--max-disparity", type=float, default=DEFAULTS.max_disparity)
    p.add_argument("--steps", type=int, default=DEFAULTS.steps)
    p.add_argument("--whip-frames", type=int, default=DEFAULTS.whip_frames)
    p.add_argument("--intro-frames", type=int, default=DEFAULTS.intro_frames)
    p.add_argument("--whip-angle", type=float, default=DEFAULTS.whip_angle)
    p.add_argument("--whip-ratio", type=float, default=DEFAULTS.whip_ratio)
    p.add_argument("--min-focus-depth", type=float, default=DEFAULTS.min_focus_depth)
    p.add_argument("--look-at", default=None, metavar="X,Y,Z")
    return p


def phase_colors(count: int, whip_start: int, intro_frames: int) -> list:
    """Purple ramp for the intro, blue for the drift, orange for the whip."""
    colors = []
    for i in range(count):
        if i < intro_frames:
            colors.append(cm.Purples(0.45 + 0.45 * i / max(1, intro_frames - 1)))
        elif i < whip_start:
            t = (i - intro_frames) / max(1, whip_start - intro_frames - 1)
            colors.append(cm.Blues(0.40 + 0.55 * t))
        else:
            t = (i - whip_start) / max(1, count - 1 - whip_start)
            colors.append(cm.Oranges(0.40 + 0.58 * t))
    return colors


def colored_line(ax, pts, colors, lw=3.2, zorder=4):
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ax.add_collection(LineCollection(segs, colors=colors[:-1], linewidths=lw,
                                     capstyle="round", zorder=zorder))


def main() -> int:
    args = build_parser().parse_args()
    shot = Shot(steps=args.steps, whip_frames=args.whip_frames, intro_frames=args.intro_frames,
                max_disparity=args.max_disparity, whip_angle=args.whip_angle,
                whip_ratio=args.whip_ratio, min_focus_depth=args.min_focus_depth)

    gaussians, metadata = load_ply(args.input_path)
    w, h = metadata.resolution_px
    f_px = metadata.focal_length_px
    vertical = args.trajectory.endswith("vertical")

    intrinsics = torch.tensor(
        [[f_px, 0, (w - 1) / 2, 0], [0, f_px, (h - 1) / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
    )
    lookat_point = tuple(float(v) for v in args.look_at.split(",")) if args.look_at else None
    model = camera.create_camera_model(
        gaussians, intrinsics, resolution_px=metadata.resolution_px, lookat_mode="point",
        lookat_point=lookat_point, min_depth_focus=shot.min_focus_depth,
    )
    params = camera.TrajectoryParams(type=args.trajectory, max_disparity=shot.max_disparity,
                                     num_steps=shot.steps, lookat_mode="point")
    max_off = camera.compute_max_offset(gaussians, params, metadata.resolution_px, f_px)
    amp = float(max_off[1] if vertical else max_off[0])
    focus = max(shot.min_focus_depth, model.depth_quantiles.focus)
    target = torch.tensor(lookat_point) if lookat_point else torch.tensor([0.0, 0.0, focus])

    eyes, stats = orbit_eyes(shot.steps, amp, focus, shot.whip_angle, shot.whip_frames,
                             ratio=shot.whip_ratio, vertical=vertical,
                             intro_frames=shot.intro_frames)
    centers = eyes.numpy()
    tgt = target.numpy()

    # plan view for horizontal, elevation (depth vs height) for vertical
    if vertical:
        pa, pb = centers[:, 2], -centers[:, 1]
        ta, tb = tgt[2], -tgt[1]
        xlab, ylab = "z  (m, forward / depth)", "height  (m, up)"
    else:
        pa, pb = centers[:, 0], centers[:, 2]
        ta, tb = tgt[0], tgt[2]
        xlab, ylab = "x  (m, right)", "z  (m, forward / depth)"

    whip_start = shot.steps - shot.whip_frames
    colors = phase_colors(shot.steps, whip_start, shot.intro_frames)

    fig, ax = plt.subplots(figsize=(9.5, 8.6), dpi=150)
    for i in range(0, shot.steps, 6):
        ax.plot([pa[i], ta], [pb[i], tb], color=colors[i], lw=0.7, alpha=0.35,
                ls=(0, (4, 3)), zorder=2)
    colored_line(ax, np.stack([pa, pb], axis=1), colors)

    every = max(1, shot.steps // 18)
    ax.scatter(pa[::every], pb[::every], s=26, c=[colors[i] for i in range(0, shot.steps, every)],
               edgecolors="#1f2933", linewidths=0.5, zorder=5)

    radius = math.hypot(pa[whip_start] - ta, pb[whip_start] - tb)
    ax.add_patch(plt.Circle((ta, tb), radius, fill=False, ls=":", lw=1.0, color="#adb5bd", zorder=1))
    ax.scatter([ta], [tb], marker="*", s=340, c=TARGET_COLOR, zorder=6,
               edgecolor="white", linewidth=0.9)
    ax.annotate(f"fixed target (0, 0, {focus:.2f} m)\nsame point for all {shot.steps} frames",
                (ta, tb), textcoords="offset points", xytext=(12, -4), fontsize=8.6,
                color="#2b8a3e", va="top")
    ax.annotate(f"orbit radius {radius:.2f} m", (0.5 * (ta + pa[whip_start]), 0.5 * (tb + pb[whip_start])),
                textcoords="offset points", xytext=(-6, 10), fontsize=8.4, color="#495057", ha="right"),
    ax.scatter([pa[whip_start]], [pb[whip_start]], s=95, facecolors="none", edgecolors=colors[-1],
               linewidths=1.6, zorder=7)
    ax.annotate(f"whip starts (frame {whip_start})", (pa[whip_start], pb[whip_start]),
                textcoords="offset points", xytext=(10, 14), fontsize=8.6, color="#1f2933")
    ax.annotate(f"frame 0\neye starts {'bottom' if vertical else 'left'}", (pa[0], pb[0]),
                textcoords="offset points", xytext=(0, -30), fontsize=8.8, color=INTRO_COLOR, ha="center")

    slow_len = float(np.linalg.norm(np.diff(centers[shot.intro_frames:whip_start], axis=0), axis=1).sum())
    whip_len = float(np.linalg.norm(np.diff(centers[whip_start:], axis=0), axis=1).sum())
    ax.annotate(
        "fast intro (mirrored whip)  ·  slow drift  ·  fast whip\n"
        f"intro {stats['intro_deg']:.1f} deg / {shot.intro_frames} frames  ·  "
        f"drift {slow_len * 100:.0f} cm / {whip_start - shot.intro_frames} frames  ·  "
        f"whip {stats['tail_deg']:.1f} deg / {shot.steps - whip_start} frames\n"
        f"tail ~{shot.whip_ratio:.0f}x the drift speed  ·  constant radius {stats['radius']:.2f} m",
        xy=(0.015, 0.97), xycoords="axes fraction", va="top", fontsize=8.6, color="#343a40",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#ced4da", alpha=0.92),
    )

    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(f"{args.input_path.stem} — {args.trajectory}", fontsize=10.5)
    ax.grid(alpha=0.22, linestyle=":")
    a_lo = min(pa.min(), ta) - 0.35
    a_hi = max(pa.max(), ta) + 0.35
    mid = 0.5 * (a_lo + a_hi)
    half = max(0.9, 0.5 * (a_hi - a_lo))
    ax.set_xlim(mid - half, mid + half)
    ax.set_ylim(-0.35, focus + 1.05)
    ax.set_aspect("equal", adjustable="box")

    output = args.output or Path("out") / "plots" / f"{args.input_path.stem}_{args.trajectory}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
