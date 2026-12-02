"""Convert SHARP Gaussians into the browser-friendly 32-byte ``.splat`` layout.

The layout is the one consumed by gsplat.js' ``Loader`` (and antimatter15/splat)::

    offset  type          meaning
    0..11   float32 x3    position (world, metric, OpenCV axes)
    12..23  float32 x3    scale (linear, metres) -- the eigenvalues, not log
    24..26  uint8   x3    colour (sRGB, display encoded)
    27      uint8         opacity (alpha)
    28..31  uint8   x4    rotation quaternion, w, x, y, z, encoded as q*128+128

Why this exact form:

* ``sharp`` writes its PLY with ``f_dc`` already converted linearRGB -> sRGB
  (``save_ply``) so public renderers look right. ``load_ply`` converts back to
  linear, so the conversion below restores the same display-encoded value.
* gsplat.js decodes the rotation bytes as (w, x, y, z), the same order as the
  PLY ``rot_0..rot_3`` properties and the same order as ``Gaussians3D.quaternions``
  (real part first, see ``sharp.utils.linalg``).
* gsplat.js applies no exponent to the scale, so the stored values must be linear
  (``singular_values`` is already ``exp(scale_logit)``).

Splats are emitted sorted by opacity, descending, so a byte prefix is a sensible
level of detail: ``payload[: n * 32]`` is the ``n`` most opaque splats.
"""

from __future__ import annotations

import numpy as np
import torch
from sharp.utils.color_space import linearRGB2sRGB
from sharp.utils.gaussians import Gaussians3D

BYTES_PER_SPLAT = 32

# Packed (no alignment padding): 12 + 12 + 4 + 4 == 32 bytes.
SPLAT_DTYPE = np.dtype(
    [
        ("position", "<f4", (3,)),
        ("scale", "<f4", (3,)),
        ("color", "u1", (4,)),
        ("rotation", "u1", (4,)),
    ]
)

assert SPLAT_DTYPE.itemsize == BYTES_PER_SPLAT


def _quaternions_to_bytes(quaternions: torch.Tensor) -> np.ndarray:
    """Normalise (n, 4) wxyz quaternions and encode them into uint8 (q*128+128)."""
    norm = torch.linalg.norm(quaternions, dim=-1, keepdim=True).clamp_min(1e-12)
    unit = quaternions / norm
    encoded = unit * 128.0 + 128.0
    return encoded.clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()


def gaussians_to_splat(gaussians: Gaussians3D) -> np.ndarray:
    """Return an ``(n,)`` structured array in the gsplat.js ``.splat`` layout.

    The caller can ``.tobytes()`` it or write it with ``tofile``.
    """
    means = gaussians.mean_vectors
    if means.ndim == 3:
        means = means[0]
    scales = gaussians.singular_values
    if scales.ndim == 3:
        scales = scales[0]
    opacities = gaussians.opacities
    if opacities.ndim == 2:
        opacities = opacities[0]
    colors = gaussians.colors
    if colors.ndim == 3:
        colors = colors[0]
    quaternions = gaussians.quaternions
    if quaternions.ndim == 3:
        quaternions = quaternions[0]

    if not (len(means) == len(scales) == len(opacities) == len(colors) == len(quaternions)):
        raise ValueError("Mismatched gaussian attribute counts")

    # Display-encode the colours: SHARP predicts linearRGB, the browser blends sRGB.
    srgb = linearRGB2sRGB(colors.detach().float().clamp(0.0, 1.0))
    rgb = (srgb * 255.0).round().clamp(0.0, 255.0).to(torch.uint8)
    alpha = (opacities.detach().float().clamp(0.0, 1.0) * 255.0).round()
    alpha = alpha.clamp(0.0, 255.0).to(torch.uint8)[:, None]

    # Least opaque first would make truncation useless; most opaque first instead.
    order = torch.argsort(-opacities.detach().float(), stable=True).cpu().numpy()

    packed = np.empty(len(means), dtype=SPLAT_DTYPE)
    packed["position"] = means.detach().float().cpu().numpy()[order]
    packed["scale"] = scales.detach().float().cpu().numpy()[order]
    packed["color"] = torch.cat([rgb, alpha], dim=1).cpu().numpy()[order]
    packed["rotation"] = _quaternions_to_bytes(quaternions.detach().float())[order]
    return packed


def splat_to_bytes(gaussians: Gaussians3D) -> bytes:
    """Serialise gaussians to a ``.splat`` payload."""
    return gaussians_to_splat(gaussians).tobytes()


def describe_splat_payload(payload: bytes) -> dict:
    """Sanity-check a payload: counts, bounds, and a few decoded splats."""
    if len(payload) % BYTES_PER_SPLAT:
        raise ValueError(f"payload length {len(payload)} is not a multiple of {BYTES_PER_SPLAT}")
    records = np.frombuffer(payload, dtype=SPLAT_DTYPE)
    return {
        "count": int(len(records)),
        "bytes": len(payload),
        "position_min": records["position"].min(axis=0).tolist(),
        "position_max": records["position"].max(axis=0).tolist(),
        "opacity_mean": float(records["color"][:, 3].mean()) / 255.0,
        "first": {
            "position": records["position"][0].tolist(),
            "scale": records["scale"][0].tolist(),
            "color": records["color"][0].tolist(),
            "rotation": records["rotation"][0].tolist(),
        },
    }
