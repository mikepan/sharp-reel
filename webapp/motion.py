"""Scene constants needed to reproduce SHARP's camera move in the browser.

Everything here mirrors ``src/sharp/utils/camera.py`` exactly:

* ``focus_m``  = ``max(min_focus_depth, 10th percentile depth)``
* ``amp_scale``= ``image_diagonal * min_depth``, so ``amplitude = max_disparity * amp_scale``
* the eye orbits ``(0, 0, focus_m)`` on a circle of radius ``hypot(focus, amplitude)``

The browser only needs ``focus_m``, ``min_depth_m`` and ``amp_scale`` plus the
intrinsics; amplitudes for any ``max_disparity`` follow from a single multiply.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch
from sharp.utils import camera as camera_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData

ROOT = Path(__file__).resolve().parent.parent


def _load_shot_defaults() -> dict:
    """Read the shot defaults from ``scripts/camera_config.py`` (single source of truth)."""
    path = ROOT / "scripts" / "camera_config.py"
    spec = importlib.util.spec_from_file_location("_sharp_camera_config", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves the defining module through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    shot = module.DEFAULTS
    return {
        "steps": shot.steps,
        "fps": shot.fps,
        "whip_frames": shot.whip_frames,
        "intro_frames": shot.intro_frames,
        "max_disparity": shot.max_disparity,
        "whip_angle": shot.whip_angle,
        "whip_ratio": shot.whip_ratio,
        "min_focus_depth": shot.min_focus_depth,
        "xfade_frames": shot.xfade_frames,
    }


SHOT_DEFAULTS = _load_shot_defaults()


def scene_motion_constants(
    gaussians: Gaussians3D,
    metadata: SceneMetaData,
    *,
    min_focus_depth: float | None = None,
) -> dict:
    """Derive the per-scene motion constants; all lengths in metres."""
    if min_focus_depth is None:
        min_focus_depth = float(SHOT_DEFAULTS["min_focus_depth"])

    width, height = (int(v) for v in metadata.resolution_px)
    f_px = float(metadata.focal_length_px)

    means = gaussians.mean_vectors
    if means.ndim == 3:
        means = means[0]
    means = means.detach().float().cpu()

    # Same call the renderer makes: quantiles of depth under an identity extrinsics.
    quantiles = camera_utils._compute_depth_quantiles(means, torch.eye(4))

    focus = max(float(min_focus_depth), float(quantiles.focus))
    min_depth = float(quantiles.min)

    diagonal = math.hypot(width / f_px, height / f_px)
    amp_scale = diagonal * min_depth  # amplitude at max_disparity == 1.0

    return {
        "width": width,
        "height": height,
        "f_px": f_px,
        "focus_m": focus,
        "min_depth_m": min_depth,
        "max_depth_m": float(quantiles.max),
        "amp_scale": amp_scale,
        "diagonal": diagonal,
    }


def orbit_geometry(focus_m: float, amplitude_m: float) -> dict:
    """Radius and total drift angle for a given look-at distance and amplitude."""
    radius = math.hypot(focus_m, amplitude_m)
    half_drift = math.atan2(amplitude_m, focus_m)
    return {
        "radius_m": radius,
        "drift_deg": math.degrees(2.0 * half_drift),
    }
