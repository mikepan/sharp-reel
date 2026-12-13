"""Orbital camera path around a fixed look-at target.

The whole move — slow drift *and* whip — is one arc on a circle of radius
`hypot(focus, amplitude)` centred on the target, so the camera-to-subject
distance never changes. Only the angular *speed* varies: constant and slow for
most of the clip, then a smoothstep ramp up to `ratio`× that speed.

Because the ramp is smoothstep, angular acceleration is continuous — there is no
velocity step at the drift/whip boundary, only a gentle push into the fast tail.

Usage:
    from orbit_path import orbit_eyes
    eyes = orbit_eyes(n=90, amp=0.2, focus=3.13, sweep_deg=22, whip_frames=10)
"""

from __future__ import annotations

import math

import numpy as np
import torch


def speed_profile(n: int, ramp_frames: int, ratio: float) -> np.ndarray:
    """Angular speed per frame: 1.0 early, smoothly ramping to `ratio` by the tail."""
    u = np.linspace(0.0, 1.0, n)
    ramp = max(1, ramp_frames)
    t0 = 1.0 - 2.0 * ramp / max(1, n - 1)
    t1 = 1.0 - ramp / max(1, n - 1)
    w = np.clip((u - t0) / max(1e-9, t1 - t0), 0.0, 1.0)
    ease = w * w * (3.0 - 2.0 * w)
    return 1.0 + (ratio - 1.0) * ease


def orbit_eyes(
    n: int,
    amp: float,
    focus: float,
    sweep_deg: float,
    whip_frames: int,
    ratio: float = 10.0,
    vertical: bool = False,
    intro_frames: int = 0,
) -> tuple[torch.Tensor, dict]:
    """Return (n, 3) eye positions on one arc around the target at (0, 0, focus).

    `sweep_deg` is the extra angle beyond the drift and `ratio` is how much
    faster the tail moves than the drift.  Horizontal tracks start left and
    sweep right; vertical tracks start low (y is down) and rise.

    With `intro_frames > 0` the clip opens with a **mirror** of the whip: the
    camera sweeps in from the opposite side of the start at the same accelerated
    rate, decelerating into the drift, so the shape is fast → slow → fast.
    """
    radius = math.hypot(focus, amp)
    half_drift = math.atan2(amp, focus)
    total = 2.0 * half_drift + math.radians(sweep_deg)

    rest = max(2, n - intro_frames)
    profile = speed_profile(rest, whip_frames, ratio)
    steps = np.cumsum(profile)
    # Angular scale that turns a speed in drift units into an angle for this sweep.
    angular_scale = total / float(steps[-1])
    sweep = steps * angular_scale

    if intro_frames > 0:
        # Mirror of the whip *ramp*: enter at the whip speed and decelerate into the
        # drift. Reversing the profile's tail instead would mirror its constant-speed
        # hold, which stops dead at the drift (a `ratio`x jump in angular speed).
        w = np.linspace(0.0, 1.0, intro_frames) if intro_frames > 1 else np.ones(1)
        ease = w * w * (3.0 - 2.0 * w)
        lead_in = 1.0 + (ratio - 1.0) * (1.0 - ease)
        intro = np.cumsum(lead_in) * angular_scale
        sweep = np.concatenate([intro - intro[-1], sweep])  # ends at 0

    theta = half_drift - sweep if vertical else -half_drift + sweep

    eyes = []
    for th in theta:
        if vertical:
            eyes.append(torch.tensor([0.0, radius * math.sin(th), focus - radius * math.cos(th)]))
        else:
            eyes.append(torch.tensor([radius * math.sin(th), 0.0, focus - radius * math.cos(th)]))

    step = np.linalg.norm(np.diff(np.stack([e.numpy() for e in eyes]), axis=0), axis=1)
    tail = step[-whip_frames:] if whip_frames > 0 else step[:1]
    stats = {
        "radius": radius,
        "drift_deg": math.degrees(2 * half_drift),
        "tail_deg": math.degrees(tail.sum() / radius),
        "intro_deg": math.degrees(-float(sweep[0])) if intro_frames > 0 else 0.0,
        "speedup": float(tail.mean() / step[max(intro_frames, 0): max(intro_frames, 0) + 10].mean()),
        "max_step_ratio": float((step[1:] / np.maximum(step[:-1], 1e-12)).max()),
    }
    return torch.stack(eyes), stats


if __name__ == "__main__":
    n, amp, focus, whip_deg, whip_frames = 90, 0.2, 3.13, 22.0, 10
    eyes, stats = orbit_eyes(n, amp, focus, whip_deg, whip_frames)
    target = torch.tensor([0.0, 0.0, focus])
    print(f"radius constant: {(eyes - target).norm(dim=1).std():.2e} m std")
    print(f"drift {stats['drift_deg']:.1f} deg, tail {stats['tail_deg']:.1f} deg, "
          f"tail speedup {stats['speedup']:.1f}x")
    print(f"max step-to-step change {stats['max_step_ratio']:.2f}x (smooth ramp, no jump)")
    print(f"x: {eyes[0,0]:+.3f} -> {eyes[-1,0]:+.3f}")
