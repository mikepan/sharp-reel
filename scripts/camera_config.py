"""Single source of truth for every tunable value in the SHARP track pipeline.

Every script imports its defaults from here, so a change in one place propagates
to the renderer, the plots, the animation and the playlist builder. Any field can
still be overridden per-run on the command line.

Run `uv run python scripts/camera_config.py` to print the current defaults.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Shot:
    """One camera move + output settings."""

    # --- timing ------------------------------------------------------------
    steps: int = 90              # frames per clip
    fps: int = 30                # playback rate
    whip_frames: int = 7         # fast tail; intro is mirrored at the same length
    intro_frames: int = 7        # fast lead-in (mirror of the whip); 0 disables

    # --- motion ------------------------------------------------------------
    max_disparity: float = 0.075  # drift amplitude, as a fraction of scene depth
    min_focus_depth: float = 1.0  # floor for the auto look-at depth (metres)
    whip_angle: float = 22.0      # extra degrees swept by the whip
    whip_ratio: float = 20.0      # how much faster the tail moves than the drift
    whip_blur: int = 0            # temporal smear frames on the tail; 0 = off

    # --- output ------------------------------------------------------------
    render_depth: bool = False    # also write a colourised .depth.mp4 companion
    canvas: str = "1920x1080"     # playlist canvas (letterboxed, never cropped)
    xfade_frames: int = 7         # crossfade between clips in the playlist
    label: bool = True            # burn the clip name into the playlist
    crf: int = 18                 # x264 quality, lower = better

    @property
    def clip_seconds(self) -> float:
        return self.steps / self.fps


DEFAULTS = Shot()

TRACKS = ("horizontal", "vertical")


def describe() -> str:
    rows = [f"{f.name:<16} {getattr(DEFAULTS, f.name)!r:<22} {f.type}" for f in dataclasses.fields(Shot)]
    return f"{'variable':<16} {'default':<22} type\n" + "\n".join(rows)


if __name__ == "__main__":
    print(describe())
