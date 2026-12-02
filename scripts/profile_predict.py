"""Profile the per-image generation path: load -> preprocess -> forward -> unproject -> .ply.

Reports where the time actually goes so optimisation efforts land in the right
place. Runs the real checkpoint, so numbers are representative.

Usage:
    uv run python scripts/profile_predict.py -i input --limit 10
    uv run python scripts/profile_predict.py -i input --limit 10 --fast-ply --bf16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sharp.models import PredictorParams, create_predictor
from sharp.utils import io
from sharp.utils.gaussians import save_ply, unproject_gaussians

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
INTERNAL = 1536


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input-path", type=Path, default=Path("input"))
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-save", action="store_true", help="skip writing the .ply (isolates I/O cost)")
    p.add_argument("--bf16", action="store_true", help="run the network in bfloat16 autocast")
    p.add_argument("--compile", action="store_true", help="torch.compile the predictor")
    return p


def main() -> int:
    args = build_parser().parse_args()
    device = torch.device(args.device)

    paths = sorted(p for p in args.input_path.glob("**/*")
                   if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})[: args.limit]
    if not paths:
        print("no images found")
        return 1

    t0 = time.perf_counter()
    state = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=False)
    model = create_predictor(PredictorParams())
    model.load_state_dict(state)
    model.eval().to(device)
    if args.bf16:
        model = model.to(torch.bfloat16)
    if args.compile:
        model = torch.compile(model, mode="max-autotune")
    load_s = time.perf_counter() - t0
    print(f"model load: {load_s:.1f}s | images: {len(paths)} | bf16={args.bf16} compile={args.compile}")

    rows = []
    out_dir = Path("out") / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for path in paths:
            t = time.perf_counter()
            image, _, f_px = io.load_rgb(path)
            t_load = time.perf_counter() - t

            t = time.perf_counter()
            img = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
            _, height, width = img.shape
            disparity_factor = torch.tensor([f_px / width]).float().to(device)
            resized = F.interpolate(img[None], size=(INTERNAL, INTERNAL), mode="bilinear", align_corners=True)
            if args.bf16:
                resized = resized.to(torch.bfloat16)
                disparity_factor = disparity_factor.to(torch.bfloat16)
            t_pre = time.perf_counter() - t

            t = time.perf_counter()
            ndc = model(resized, disparity_factor)
            torch.cuda.synchronize()
            t_fwd = time.perf_counter() - t

            t = time.perf_counter()
            ndc = type(ndc)(*(g.float() if torch.is_tensor(g) else g for g in ndc))
            intrinsics = torch.tensor(
                [[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                dtype=torch.float32, device=device,
            )
            ir = intrinsics.clone()
            ir[0] *= INTERNAL / width
            ir[1] *= INTERNAL / height
            gaussians = unproject_gaussians(ndc, torch.eye(4, device=device), ir, (INTERNAL, INTERNAL))
            torch.cuda.synchronize()
            t_post = time.perf_counter() - t

            t = time.perf_counter()
            if not args.no_save:
                save_ply(gaussians, f_px, (height, width), out_dir / f"{path.stem}.ply")
            t_save = time.perf_counter() - t

            rows.append((path.name, t_load, t_pre, t_fwd, t_post, t_save))

    names = ["load", "preprocess", "forward", "unproject", "save_ply"]
    totals = np.array([r[1:] for r in rows]).sum(axis=0)
    print("\n     " + "".join(f"{n:>12}" for n in names) + f"{'total':>10}")
    for r in rows:
        print(f"{r[0][-14:]:>6}" + "".join(f"{v * 1000:>10.0f}ms" for v in r[1:]) + f"{sum(r[1:]) * 1000:>8.0f}ms")
    print(f"{'mean':>6}" + "".join(f"{v / len(rows) * 1000:>10.0f}ms" for v in totals)
          + f"{totals.sum() / len(rows) * 1000:>8.0f}ms")
    print(f"\nthroughput: {len(rows) / totals.sum():.2f} images/s "
          f"({totals.sum() / len(rows):.2f}s per image, {totals.sum():.1f}s for {len(rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
