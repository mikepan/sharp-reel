"""End-to-end pipeline: images -> Gaussians -> clips -> playlists -> plots.

Runs every stage in order with the defaults from `camera_config.py`:

    1. predict   input/*.png            -> out/input_run/*.ply
    2. render    .ply                   -> out/tracks/{horizontal,vertical}/*.mp4
    3. playlist  clips                  -> out/playlists/{horizontal,vertical}_tracks.mp4
    4. plots     one representative ply -> out/plots/*.png and *_animated.mp4

Usage:
    uv run python scripts/pipeline.py                 # everything
    uv run python scripts/pipeline.py --skip-predict  # reuse existing .ply files
    uv run python scripts/pipeline.py --skip-render   # rebuild playlists/plots only
    uv run python scripts/pipeline.py --plot-only     # just the diagrams
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from camera_config import DEFAULTS, TRACKS

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
INPUT = ROOT / "input"
PLY_DIR = ROOT / "out" / "input_run"
TRACK_DIR = ROOT / "out" / "tracks"
PLAYLIST_DIR = ROOT / "out" / "playlists"
PLOT_DIR = ROOT / "out" / "plots"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-predict", action="store_true", help="reuse .ply files in out/input_run")
    p.add_argument("--skip-render", action="store_true", help="reuse clips in out/tracks")
    p.add_argument("--skip-plots", action="store_true", help="skip the diagrams and animations")
    p.add_argument("--plot-only", action="store_true", help="only regenerate diagrams")
    p.add_argument("--final", action="store_true",
                   help="also stitch both playlists into out/final.mp4")
    p.add_argument("--steps", type=int, default=DEFAULTS.steps)
    p.add_argument("--whip-frames", type=int, default=DEFAULTS.whip_frames)
    p.add_argument("--intro-frames", type=int, default=DEFAULTS.intro_frames)
    p.add_argument("--whip-angle", type=float, default=DEFAULTS.whip_angle)
    p.add_argument("--whip-ratio", type=float, default=DEFAULTS.whip_ratio)
    p.add_argument("--max-disparity", type=float, default=DEFAULTS.max_disparity)
    p.add_argument("--xfade-frames", type=int, default=DEFAULTS.xfade_frames)
    return p


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def input_stems() -> set[str]:
    """Names of the images currently in input/ — the only outputs worth keeping."""
    if not INPUT.exists():
        return set()
    return {p.stem for p in INPUT.iterdir() if p.is_file()}


def prune_stale(directory: Path, keep: set[str]) -> None:
    """Remove outputs from a previous input set so they can't leak into playlists."""
    if not directory.exists() or not keep:
        return
    removed = 0
    for f in sorted(directory.iterdir()):
        if f.is_file() and not any(f.name.startswith(f"{stem}.") for stem in keep):
            print(f"  pruning stale {f.name}")
            f.unlink()
            removed += 1
    if removed:
        print(f"  ({removed} stale file(s) removed from {directory.name})")


def drop_depth_files(directory: Path) -> None:
    """Delete .depth.mp4 companions when depth output is off (they may predate the default)."""
    if not directory.exists():
        return
    for f in sorted(directory.glob("*.depth.mp4")):
        print(f"  dropping depth companion {f.name}")
        f.unlink()


def main() -> int:
    args = build_parser().parse_args()
    py = sys.executable

    motion = [
        "--steps", str(args.steps),
        "--whip-frames", str(args.whip_frames),
        "--intro-frames", str(args.intro_frames),
        "--whip-angle", str(args.whip_angle),
        "--whip-ratio", str(args.whip_ratio),
        "--max-disparity", str(args.max_disparity),
    ]

    expected = input_stems()

    if not args.plot_only and not args.skip_predict:
        # resolve the console script next to the running interpreter, so PATH doesn't matter
        sharp_bin = Path(sys.executable).with_name("sharp.exe" if sys.platform == "win32" else "sharp")
        run([str(sharp_bin), "predict", "-i", str(INPUT), "-o", str(PLY_DIR), "--no-render"])
        prune_stale(PLY_DIR, expected)

    if not args.plot_only and not args.skip_render:
        for track in TRACKS:
            # drop clips left over from a previous (different) input set, otherwise
            # they leak into the playlist
            prune_stale(TRACK_DIR / track, expected)
            if not DEFAULTS.render_depth:
                drop_depth_files(TRACK_DIR / track)
            run([py, str(SCRIPTS / "render_ply.py"), "-i", str(PLY_DIR),
                 "-o", str(TRACK_DIR / track), "--trajectory", f"track_{track}", *motion])

    if not args.plot_only:
        for track in TRACKS:
            run([py, str(SCRIPTS / "make_playlist.py"),
                 "-i", str(TRACK_DIR / track), "-o", str(PLAYLIST_DIR / f"{track}_tracks.mp4"),
                 "--xfade-frames", str(args.xfade_frames)])

    if args.final:
        run([py, str(SCRIPTS / "make_playlist.py"),
             "-i", str(PLAYLIST_DIR), "-o", str(ROOT / "out" / "final.mp4"),
             "--xfade-frames", "15"])

    if args.skip_plots:
        print("\ndone (plots skipped).")
        return 0

    plys = sorted(PLY_DIR.glob("*.ply"))
    if not plys:
        print("no .ply files to plot", file=sys.stderr)
        return 1
    sample = plys[0]
    for track in TRACKS:
        run([py, str(SCRIPTS / "plot_camera_path.py"), "-i", str(sample),
             "--trajectory", f"track_{track}", *motion])
        run([py, str(SCRIPTS / "animate_path.py"), "-i", str(sample),
             "--trajectory", f"track_{track}", *motion])

    print("\ndone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
