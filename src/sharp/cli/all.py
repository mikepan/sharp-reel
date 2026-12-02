"""`uv run all` — run the full pipeline without the debug diagrams.

This is a thin wrapper over `scripts/pipeline.py` so the whole flow has a short
command. Plots and animations are skipped (they exist for eyeballing the camera
path, not for producing output); pass --plots to include them.

Examples:
    uv run all                     # predict -> render -> playlists
    uv run all --skip-predict      # reuse existing .ply files
    uv run all --whip-angle 30     # override any motion tunable
    uv run all --plots             # also regenerate the diagrams
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[3]
    pipeline = root / "scripts" / "pipeline.py"
    if not pipeline.exists():
        print(f"pipeline not found at {pipeline}", file=sys.stderr)
        return 1

    extra = [] if "--plots" in argv else ["--skip-plots"]
    argv = [a for a in argv if a != "--plots"]
    return subprocess.call([sys.executable, str(pipeline), *extra, *argv], cwd=root)


if __name__ == "__main__":
    raise SystemExit(main())
