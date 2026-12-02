"""Export the camera-path ground truth used by the frontend's parity tests.

The browser re-implements ``scripts/orbit_path.py`` and ``camera.create_camera_matrix``;
this script writes what the Python versions produce so a vitest can prove the port
is exact instead of merely plausible.

Usage:
    uv run python scripts/export_motion_fixture.py
    uv run python scripts/export_motion_fixture.py --out web/test/fixtures/motion.json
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

from orbit_path import orbit_eyes  # noqa: E402  (scripts/ is not a package)
from sharp.utils.camera import create_camera_matrix  # noqa: E402
from webapp.motion import effective_sweep  # noqa: E402

# One real scene's constants (derived by webapp.motion for 20221029-DSC04075).
SCENE = {
    "focus_m": 1.0,
    "near_depth_m": 0.6189958453178406,
    "f_px": 2918.462890625,
    "height": 2004,
}

CASES = [
    # name              axis        duration whip_s  whip_deg ratio intro_s drift_deg
    ("default-h", "horizontal", 3.0, 7 / 30, 10.0, 20.0, 7 / 30, 6.0),
    ("default-v", "vertical", 3.0, 7 / 30, 10.0, 20.0, 7 / 30, 6.0),
    ("fast-h", "horizontal", 2.0, 0.4, 18.0, 12.0, 0.0, 9.0),
    ("slow-v", "vertical", 6.0, 1.0, 8.0, 5.0, 0.5, 3.0),
    ("no-whip-v", "vertical", 4.0, 0.2, 0.0, 1.0, 0.0, 4.0),
]

FPS_REF = 30.0


def build_case(
    name: str,
    axis: str,
    duration: float,
    whip_s: float,
    angle: float,
    ratio: float,
    intro_s: float,
    drift_deg: float,
) -> dict:
    """Reproduce exactly what scripts/render_ply.py computes for a shot."""
    n_steps = max(4, round(duration * FPS_REF))
    whip_frames = max(1, round(whip_s * FPS_REF))
    intro_frames = max(0, round(intro_s * FPS_REF))
    if intro_frames >= n_steps - 1:
        intro_frames = 0

    # The arc angle is the input; shrink it if the scene cannot support the travel.
    half_drift, whip_rad = effective_sweep(
        SCENE["focus_m"], SCENE.get("near_depth_m"), drift_deg, angle
    )
    amp = SCENE["focus_m"] * math.tan(half_drift)
    sweep_deg = math.degrees(whip_rad)  # scaled; the shot keeps the requested angle
    focus = SCENE["focus_m"]
    vertical = axis == "vertical"

    eyes, stats = orbit_eyes(
        n_steps,
        amp,
        focus,
        sweep_deg,
        whip_frames,
        ratio=ratio,
        vertical=vertical,
        intro_frames=intro_frames,
    )

    samples = []
    for index, eye in enumerate(eyes):
        eye = eye.double()
        look_at = torch.tensor([0.0, 0.0, focus], dtype=torch.float64)
        world_up = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64)
        extrinsics = create_camera_matrix(eye, look_at, world_up, inverse=True)
        samples.append(
            {
                "u": index / (n_steps - 1),
                "eye": [float(v) for v in eye],
                "view": [float(v) for v in extrinsics.flatten()],
                "theta_deg": math.degrees(
                    math.atan2(float(eye[0]), focus - float(eye[2]))
                    if not vertical
                    else math.atan2(float(eye[1]), focus - float(eye[2]))
                ),
            }
        )

    return {
        "name": name,
        "axis": axis,
        "shot": {
            "duration_s": duration,
            "drift_deg": drift_deg,
            "whip_s": whip_s,
            "whip_deg": angle,
            "whip_ratio": ratio,
            "intro_s": intro_s,
        },
        "frames": n_steps,
        "stats": stats,
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "web" / "test" / "fixtures" / "motion.json"
    )
    args = parser.parse_args()

    payload = {
        "scene": SCENE,
        "fps_ref": FPS_REF,
        "cases": [build_case(*case) for case in CASES],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"wrote {args.out} ({len(payload['cases'])} cases, "
        f"{sum(len(c['samples']) for c in payload['cases'])} samples)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
