"""Export a small quantised payload so the browser decoder can be tested exactly.

The browser re-implements ``webapp.splat_codec`` in TypeScript; this script writes
a real payload plus the values Python decodes it to, so ``web/test`` can prove the
port is exact rather than merely plausible.

Usage:
    uv run python scripts/export_splat_fixture.py
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from webapp import splat_codec  # noqa: E402
from webapp.splat import SPLAT_DTYPE  # noqa: E402

COUNT = 96


def make_records(count: int = COUNT) -> np.ndarray:
    """Deterministic scene with a wide depth range and every rotation quadrant."""
    rng = np.random.default_rng(7)
    records = np.zeros(count, dtype=SPLAT_DTYPE)
    depth = rng.uniform(0.4, 40.0, size=(count, 1))
    records["position"] = np.concatenate(
        [rng.normal(scale=0.3, size=(count, 2)) * depth, depth], axis=1
    ).astype(np.float32)
    records["position"][0] = [0.75, -1.25, 2.5]  # exact, easy to eyeball
    records["scale"] = np.exp(rng.normal(loc=np.log(0.01), scale=1.2, size=(count, 3))).astype(
        np.float32
    )
    colours = rng.integers(0, 256, size=(count, 4), dtype=np.uint8)
    colours[:, 3] = np.sort(colours[:, 3].astype(np.int16))[::-1].astype(np.uint8)
    records["color"] = colours
    quaternions = rng.normal(size=(count, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    records["rotation"] = np.clip(np.rint(quaternions * 128.0 + 128.0), 0, 255).astype(np.uint8)
    return records


def main(argv: list[str] | None = None) -> int:
    """Write the payload and the expected decode to ``web/test/fixtures``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "web" / "test" / "fixtures")
    args = parser.parse_args(argv)

    records = make_records()
    blob = splat_codec.encode_gzip(records)
    decoded = splat_codec.decode_gzip(blob)

    args.out.mkdir(parents=True, exist_ok=True)
    expected = {
        "count": int(len(records)),
        "format": splat_codec.CODEC_NAME,
        "payload_base64": base64.b64encode(blob).decode("ascii"),
        "positions": decoded["position"].astype(float).tolist(),
        "scales": decoded["scale"].astype(float).tolist(),
        "colors": decoded["color"].tolist(),
        "rotations": decoded["rotation"].astype(int).tolist(),
    }
    (args.out / "splat-payload.json").write_text(json.dumps(expected), encoding="utf-8")
    print(f"wrote {len(blob):,} bytes ({splat_codec.CODEC_NAME}) and its expected decode")
    return 0


if __name__ == "__main__":
    sys.exit(main())
