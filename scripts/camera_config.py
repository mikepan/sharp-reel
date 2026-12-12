"""Single source of truth for the reel's default shot settings.

The web backend and ``scripts/render_reference.py`` read these values, so the
viewer and the reference renderer agree on the camera move.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Shot:
    """One camera move."""

    # --- timing ------------------------------------------------------------
    steps: int = 90              # frames per clip at the reference rate
    fps: int = 30                # reference playback rate
    whip_frames: int = 7         # fast tail; the intro mirrors the same length
    intro_frames: int = 7        # fast lead-in (mirror of the whip); 0 disables

    # --- motion ------------------------------------------------------------
    max_disparity: float = 0.075  # drift amplitude, as a fraction of scene depth
    min_focus_depth: float = 1.0  # floor for the auto look-at depth (metres)
    whip_angle: float = 22.0      # extra degrees swept by the whip
    whip_ratio: float = 20.0      # how much faster the tail moves than the drift


DEFAULTS = Shot()


def describe() -> str:
    """Return a human-readable table of the defaults."""
    rows = [
        f"{f.name:<16} {getattr(DEFAULTS, f.name)!r:<22} {f.type}"
        for f in dataclasses.fields(Shot)
    ]
    return f"{'variable':<16} {'default':<22} type\n" + "\n".join(rows)


if __name__ == "__main__":
    print(describe())
