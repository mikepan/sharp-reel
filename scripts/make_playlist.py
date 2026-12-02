"""Join the rendered clips into a playlist with crossfades.

Clips are scaled onto a common canvas (letterboxed, never cropped), labelled,
and blended into each other with a short `xfade`; the playlist also fades in from
black at the start and out to black at the end.

With N clips of T seconds and a crossfade of D seconds the result is
N*T - (N-1)*D long.

Usage:
    uv run python scripts/make_playlist.py -i out/tracks/horizontal -o out/playlists/h.mp4
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

from camera_config import DEFAULTS

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input-dir", type=Path, required=True, help="directory of clips (sorted by name)")
    p.add_argument("-o", "--output", type=Path, required=True, help="output playlist .mp4")
    p.add_argument("--canvas", default=DEFAULTS.canvas, help="canvas WxH, letterboxed")
    p.add_argument("--fps", type=float, default=DEFAULTS.fps)
    p.add_argument("--clip-seconds", type=float, default=None,
                   help="override clip duration; by default each clip is probed with ffmpeg")
    p.add_argument("--xfade-frames", type=int, default=DEFAULTS.xfade_frames,
                   help="crossfade length in frames")
    p.add_argument("--label", dest="label", action="store_true", default=DEFAULTS.label)
    p.add_argument("--no-label", dest="label", action="store_false")
    p.add_argument("--crf", type=int, default=DEFAULTS.crf)
    return p


def escape_drawtext(text: str) -> str:
    return text.replace("\\", "\\\\").replace(":", r"\:").replace("'", r"\'")


def probe_seconds(path: Path, ffmpeg: str) -> float | None:
    """Read a clip's duration from ffmpeg's banner output."""
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", out.stderr or "")
    if not m:
        return None
    h, mnt, s = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(s)


def main() -> int:
    args = build_parser().parse_args()
    width, height = (int(v) for v in args.canvas.lower().split("x"))
    xfade = args.xfade_frames / args.fps

    clips = sorted(
        p for p in args.input_dir.glob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES and ".depth." not in p.name
    )
    if not clips:
        print(f"no clips found in {args.input_dir}", file=sys.stderr)
        return 1

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    durations = []
    for c in clips:
        d = args.clip_seconds if args.clip_seconds else probe_seconds(c, ffmpeg)
        durations.append(d if d else DEFAULTS.clip_seconds)
    total = sum(durations) - (len(clips) - 1) * xfade
    print(f"{len(clips)} clips, {args.xfade_frames}-frame crossfades -> {total:.1f}s on {width}x{height}")

    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    for c in clips:
        cmd += ["-i", str(c)]

    chain = []
    for i, c in enumerate(clips):
        stage = (
            f"[{i}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,fps={args.fps}"
        )
        if args.label:
            stage += (
                f",drawtext=text='{escape_drawtext(c.stem)}':x=32:y=h-56"
                f":fontsize=26:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=10"
            )
        chain.append(stage + f"[v{i}]")

    last = "v0"
    for k in range(1, len(clips)):
        out = f"x{k}" if k < len(clips) - 1 else "xfaded"
        offset = sum(durations[:k]) - k * xfade
        chain.append(f"[{last}][v{k}]xfade=transition=fade:duration={xfade:.3f}:offset={offset:.3f}[{out}]")
        last = out
    chain.append(f"[{last}]fade=t=in:st=0:d={xfade:.3f},fade=t=out:st={total - xfade:.3f}:d={xfade:.3f}[out]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cmd += [
        "-filter_complex", ";".join(chain),
        "-map", "[out]",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(args.output),
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"ffmpeg failed ({result.returncode})", file=sys.stderr)
        return result.returncode
    print(f"done: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
