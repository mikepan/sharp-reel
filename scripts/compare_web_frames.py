"""Compare headless browser captures against the CUDA reference frames.

Metrics are PSNR and SSIM on the luma channel, plus a side-by-side/difference
composite that makes the remaining discrepancies obvious at a glance.

Usage:
    uv run python scripts/compare_web_frames.py
    uv run python scripts/compare_web_frames.py --reference out/reference --captures out/web
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def load_rgb(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if size and image.size != size:
            image = image.resize(size, Image.LANCZOS)
        return np.asarray(image).astype(np.float32) / 255.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM over the luma channel with a Gaussian window."""
    luma_a = a @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luma_b = b @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    sigma = 1.5
    window = 11

    def blur(image: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(image, sigma=sigma, truncate=window / (2 * sigma))

    mu_a, mu_b = blur(luma_a), blur(luma_b)
    sigma_a = blur(luma_a * luma_a) - mu_a**2
    sigma_b = blur(luma_b * luma_b) - mu_b**2
    sigma_ab = blur(luma_a * luma_b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (sigma_a + sigma_b + c2)
    return float(np.mean(numerator / denominator))


def composite(reference: np.ndarray, capture: np.ndarray, diff_gain: float = 6.0) -> Image.Image:
    difference = np.clip(np.abs(reference - capture) * diff_gain, 0, 1)
    gap = np.ones((reference.shape[0], 6, 3), dtype=np.float32)
    strip = np.concatenate([reference, gap, capture, gap, difference], axis=1)
    return Image.fromarray((strip * 255).round().astype(np.uint8))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("out/reference"))
    parser.add_argument("--captures", type=Path, default=Path("out/web"))
    parser.add_argument("--manifest", type=Path, default=Path("out/reference/reference.json"))
    parser.add_argument("--json-out", type=Path, default=Path("out/web/compare.json"))
    args = parser.parse_args()

    rows = json.loads(args.manifest.read_text("utf-8"))
    results = []
    print(f"{'frame':<44}{'PSNR dB':>9}{'SSIM':>8}{'max diff':>10}")
    print("-" * 72)

    for row in rows:
        reference_path = Path(row["image"])
        capture_path = args.captures / reference_path.name
        if not capture_path.exists():
            print(f"{reference_path.name:<44}{'missing capture':>27}")
            continue

        with Image.open(reference_path) as handle:
            size = handle.size
        reference = load_rgb(reference_path)
        capture = load_rgb(capture_path, size=size)

        score = psnr(reference, capture)
        structural = ssim(reference, capture)
        worst = float(np.abs(reference - capture).max())
        print(f"{reference_path.name:<44}{score:>9.2f}{structural:>8.3f}{worst:>10.3f}")

        composite(reference, capture).save(args.captures / f"compare_{reference_path.name}")
        results.append(
            {
                "frame": reference_path.name,
                "psnr": score,
                "ssim": structural,
                "max_abs_diff": worst,
                "mean_abs_diff": float(np.abs(reference - capture).mean()),
            }
        )

    if results:
        scores = np.array([item["psnr"] for item in results])
        print("-" * 72)
        print(f"mean PSNR {scores.mean():.2f} dB | min {scores.min():.2f} dB")
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {args.json_out} and {len(results)} comparison strips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
