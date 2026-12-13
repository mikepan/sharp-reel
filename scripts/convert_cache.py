"""Convert raw splat cache entries to the quantised, compressed format.

Each ``cache/<key>/splat.bin`` is re-encoded as ``splat.qspl`` (about 49 % of the
raw size, visually identical -- see ``scratch/gsplat_compression/REPORT.md``),
verified by decoding the file that was just written, and only then is the raw
file removed. Entries that already have a verified ``splat.qspl`` only have
their leftover raw payload dropped.

Usage::

    uv run python scripts/convert_cache.py --dry-run      # report only
    uv run python scripts/convert_cache.py                # convert in place
    uv run python scripts/convert_cache.py --cache cache  # another cache root

The conversion is safe to re-run, and a failed verification leaves the raw file
untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from webapp import splat_codec  # noqa: E402
from webapp.splat import BYTES_PER_SPLAT, SPLAT_DTYPE  # noqa: E402

#: A conversion is rejected if the decoded payload drifts past these bounds.
#: Position is judged against the scene's own scale, because a 1 km-wide scene
#: legitimately quantises to centimetres while a tabletop scene does not.
MAX_POSITION_ERROR_M = 0.02
POSITION_ERROR_SPLAT_FRACTION = 0.5
MAX_SCALE_RELATIVE_ERROR = 0.02
MAX_ROTATION_ERROR_DEG = 5.0


def load_records(path: Path) -> np.ndarray:
    """Read a raw 32-bytes-per-splat payload."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % BYTES_PER_SPLAT:
        raise ValueError(f"{path}: size {raw.size} is not a multiple of {BYTES_PER_SPLAT}")
    return np.frombuffer(raw.tobytes(), dtype=SPLAT_DTYPE)


def rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Worst-case rotation difference between two byte-encoded quaternion sets."""
    qa = (a.astype(np.float64) - 128.0) / 128.0
    qb = (b.astype(np.float64) - 128.0) / 128.0
    qa /= np.maximum(np.linalg.norm(qa, axis=1, keepdims=True), 1e-12)
    qb /= np.maximum(np.linalg.norm(qb, axis=1, keepdims=True), 1e-12)
    dot = np.abs((qa * qb).sum(axis=1)).clip(0.0, 1.0)
    return float(np.degrees(2.0 * np.arccos(dot)).max())


def verify(source: np.ndarray, decoded: np.ndarray) -> list[str]:
    """Return the list of problems with a converted payload (empty when fine)."""
    problems: list[str] = []
    if len(decoded) != len(source):
        return [f"splat count {len(decoded)} != {len(source)}"]
    if not np.array_equal(decoded["color"], source["color"]):
        problems.append("colour/ordering changed")
    pos_error = float(
        np.linalg.norm(
            decoded["position"].astype(np.float64) - source["position"].astype(np.float64),
            axis=1,
        ).max()
    )
    median_scale = float(np.median(source["scale"]))
    pos_limit = max(MAX_POSITION_ERROR_M, POSITION_ERROR_SPLAT_FRACTION * median_scale)
    if pos_error > pos_limit:
        problems.append(f"position error {pos_error:.4f} m (limit {pos_limit:.4f})")
    scale_rel = float(
        (
            np.abs(decoded["scale"].astype(np.float64) - source["scale"].astype(np.float64))
            / np.maximum(source["scale"].astype(np.float64), 1e-12)
        ).max()
    )
    if scale_rel > MAX_SCALE_RELATIVE_ERROR:
        problems.append(f"scale error {scale_rel:.2%}")
    rot_error = rotation_error_deg(decoded["rotation"], source["rotation"])
    if rot_error > MAX_ROTATION_ERROR_DEG:
        problems.append(f"rotation error {rot_error:.2f} deg")
    return problems


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a temporary file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def convert_entry(entry: Path, dry_run: bool) -> tuple[int, int] | None:
    """Convert (or finish converting) one entry; returns (raw bytes, stored bytes)."""
    raw_path = entry / "splat.bin"
    quantised = entry / "splat.qspl"
    meta_path = entry / "meta.json"
    if not meta_path.exists():
        return None

    meta = json.loads(meta_path.read_text("utf-8"))
    raw_bytes = raw_path.stat().st_size if raw_path.exists() else 0

    if quantised.exists():
        # Already converted: repair the metadata if a run of the old server
        # rewrote it, and drop the leftover raw payload.
        splats = int(meta.get("splats", 0))
        if splats <= 0 or int(meta.get("splat_bytes", -1)) != splats * BYTES_PER_SPLAT:
            print(f"  ! {entry.name}: meta.json does not match its splat count, skipped")
            return None
        if not dry_run:
            if meta.get("stored_bytes") != quantised.stat().st_size:
                meta["stored_bytes"] = quantised.stat().st_size
            meta["splat_bytes"] = splats * BYTES_PER_SPLAT
            meta["splat_format"] = splat_codec.CODEC_NAME
            write_atomic(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
            if raw_path.exists():
                raw_path.unlink()
        return (raw_bytes, quantised.stat().st_size) if raw_bytes else None

    if not raw_path.exists():
        return None

    source = load_records(raw_path)
    blob = splat_codec.encode_gzip(source)
    if len(blob) >= raw_bytes:
        print(f"  ! {entry.name}: compressed size {len(blob)} >= raw {raw_bytes}, skipped")
        return None

    # Verify what would be written, byte for byte, before touching the cache.
    decoded = splat_codec.decode_gzip(blob)
    problems = verify(source, decoded)
    if problems:
        print(f"  ! {entry.name}: verification failed ({', '.join(problems)}), skipped")
        return None

    if not dry_run:
        write_atomic(quantised, blob)
        # Re-read and decode the file that actually landed on disk.
        on_disk = splat_codec.decode_gzip(quantised.read_bytes())
        if not np.array_equal(on_disk, decoded):
            quantised.unlink(missing_ok=True)
            print(f"  ! {entry.name}: written file did not round-trip, skipped")
            return None

        meta["splat_bytes"] = int(len(source) * BYTES_PER_SPLAT)
        meta["stored_bytes"] = len(blob)
        meta["splat_format"] = splat_codec.CODEC_NAME
        write_atomic(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        raw_path.unlink()
    return raw_bytes, len(blob)


def main(argv: list[str] | None = None) -> int:
    """Run the conversion and print a size report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache", help="cache root")
    parser.add_argument("--dry-run", action="store_true", help="measure without writing")
    parser.add_argument("--limit", type=int, default=0, help="handle at most N entries")
    args = parser.parse_args(argv)

    if not args.cache.is_dir():
        parser.error(f"cache directory not found: {args.cache}")

    entries = sorted(path for path in args.cache.iterdir() if path.is_dir())
    converted = 0
    skipped = 0
    total_raw = 0
    total_stored = 0
    for entry in entries:
        result = convert_entry(entry, args.dry_run)
        if result is None:
            skipped += 1
            continue
        raw_bytes, stored_bytes = result
        converted += 1
        total_raw += raw_bytes
        total_stored += stored_bytes
        print(
            f"  {entry.name:26s} {raw_bytes:>11,} -> {stored_bytes:>10,} "
            f"({100.0 * stored_bytes / raw_bytes:5.1f}%)"
        )
        if args.limit and converted >= args.limit:
            break

    verb = "would process" if args.dry_run else "processed"
    print(f"\n{verb} {converted} entr{'y' if converted == 1 else 'ies'} "
          f"({skipped} skipped/nothing to do)")
    if total_raw:
        saved = total_raw - total_stored
        print(
            f"{total_raw:,} raw bytes -> {total_stored:,} stored "
            f"({100.0 * total_stored / total_raw:.2f}% of raw, saved {saved:,})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
