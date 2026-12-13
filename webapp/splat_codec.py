r"""Compact on-disk encoding for the browser-ready 32-byte splat payload.

``splat_to_bytes`` writes 32 bytes per splat, of which 24 are float32 for
position and scale.  The rasteriser never needs that precision: a position only
has to be accurate to a fraction of a pixel, so the payload re-encodes to roughly
half its size with no visible change.

Layout (little-endian, 72-byte header followed by bit-packed streams)::

    magic "QS1\\0" | version | pos_mode | rot_mode | n_splats
    pos_bits | scale_bits | scale_range | colour | n_scale_outliers | n_pos_outliers
    position range  (u_lo, u_hi, v_lo, v_hi, log2z_lo, log2z_hi)
    log2(scale) range, per axis

Fields, in stream order:

* **position** ``(u, v, log2 z)`` with ``u = x/z`` and ``v = y/z``.  Storing
  screen coordinates instead of metres makes the quantisation error constant in
  *angles* and relative in *depth*, which is what the renderer actually sees;
  a plain bounding-box quantiser is far worse on scenes that span 3 m-300 m.
* **scale** as ``log2(scale)`` per axis, so the error is a constant relative one.
* **colour** passed through unchanged (RGB888 + A8).
* **rotation** octahedral axis (8:8) plus an 8-bit angle: 3 bytes for a 3-DOF
  quantity, marginally less accurate than the stored 4-byte form and invisible on
  a splat.

Both quantised fields use a robust range (the extreme 0.005 % tails are clipped)
and carry the clipped splats verbatim in a small escape table, so an outlier
never gets a wrong-but-plausible value.

The result is compressed with gzip (level 6) and served as-is; the browser's
own decompressor and the ``splat-worker`` turn it into the typed arrays gsplat
needs, so the server never decodes a payload. gzip costs ~0.4 points of size over
zstd but needs no client library (see REPORT.md in ``scratch/gsplat_compression``).
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass

import numpy as np

from .splat import SPLAT_DTYPE

MAGIC = b"QS1\x00"
VERSION = 1
HEADER_SIZE = 72

#: Identifier stored in ``meta.json`` so a reader knows what the file is.
CODEC_NAME = "qspl-gzip6"

#: Trimmed tails: positions/scales outside these quantiles are stored verbatim.
TRIM_QUANTILE = 5e-5
#: Estimate ranges from a subsample; the exact tail is trimmed anyway.
RANGE_SUBSAMPLE = 16
#: gzip level for the stored file (level 9 buys 0.02 points for 5x the CPU).
GZIP_LEVEL = 6

POS_UVLOG = 0
ROT_OCT = 1

SCALE_PER_AXIS = 1
COLOR_RGBA8888 = 0

#: Rotation is stored as an octahedral axis (8 bits per component) plus an 8-bit
#: angle, and colour as RGBA8888: both are fixed, only the float fields are tuned.
AXIS_BITS = 8
ANGLE_BITS = 8


@dataclass(frozen=True)
class Config:
    """Bit depths for the two quantised fields; rotation and colour are fixed."""

    pos_bits: int = 16
    scale_bits: int = 12


#: The only tier written to the cache.
DEFAULT = Config()


# ----------------------------------------------------------------- bit packing
def pack_bits(values: np.ndarray, bits: int) -> bytes:
    """Pack unsigned integers of ``bits`` bits each, MSB first."""
    if bits == 8:
        return values.astype(np.uint8).tobytes()
    if bits == 12:
        return _pack_12(values)
    if bits == 16:
        return values.astype("<u2").tobytes()
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    lanes = (values.astype(np.uint64)[:, None] >> shifts) & 1
    return np.packbits(lanes.astype(np.uint8).ravel()).tobytes()


def unpack_bits(data: bytes, bits: int, n: int) -> np.ndarray:
    """Inverse of :func:`pack_bits`."""
    if bits == 8:
        return np.frombuffer(data, dtype=np.uint8, count=n).astype(np.uint32)
    if bits == 12:
        return _unpack_12(data, n)
    if bits == 16:
        return np.frombuffer(data, dtype="<u2", count=n).astype(np.uint32)
    raw = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=n * bits)
    lanes = raw.reshape(n, bits).astype(np.uint32)
    weights = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint32)
    return (lanes * weights).sum(axis=1, dtype=np.uint32)


def _pack_12(values: np.ndarray) -> bytes:
    """Two 12-bit values per 3 bytes -- about 8x faster than a bit matrix."""
    n = len(values)
    pairs = n // 2
    both = values[: pairs * 2].astype(np.uint32).reshape(-1, 2)
    out = np.empty((pairs, 3), dtype=np.uint8)
    out[:, 0] = (both[:, 0] >> 4) & 0xFF
    out[:, 1] = ((both[:, 0] & 0x0F) << 4) | ((both[:, 1] >> 8) & 0x0F)
    out[:, 2] = both[:, 1] & 0xFF
    payload = out.ravel().tobytes()
    if n % 2:
        tail = int(values[-1])
        payload += bytes(((tail >> 4) & 0xFF, (tail & 0x0F) << 4))
    return payload


def _unpack_12(data: bytes, n: int) -> np.ndarray:
    """Inverse of :func:`_pack_12`."""
    pairs = n // 2
    triplets = np.frombuffer(data, dtype=np.uint8, count=pairs * 3).reshape(pairs, 3)
    out = np.empty((pairs, 2), dtype=np.uint32)
    out[:, 0] = (triplets[:, 0].astype(np.uint32) << 4) | (triplets[:, 1] >> 4)
    out[:, 1] = ((triplets[:, 1] & 0x0F).astype(np.uint32) << 8) | triplets[:, 2]
    values = out.ravel()
    if n % 2:
        hi, lo = data[pairs * 3], data[pairs * 3 + 1]
        values = np.concatenate([values, np.array([(hi << 4) | (lo >> 4)], dtype=np.uint32)])
    return values[:n]


# ---------------------------------------------------------------- quantisation
def _quantise(values: np.ndarray, lo: float, hi: float, bits: int) -> np.ndarray:
    top = (1 << bits) - 1
    span = float(hi) - float(lo)
    if span <= 0:
        return np.zeros(values.shape, dtype=np.uint32)
    return np.clip(
        np.rint((values.astype(np.float64) - lo) * (top / span)), 0, top
    ).astype(np.uint32)


def _dequantise(q: np.ndarray, lo: float, hi: float, bits: int) -> np.ndarray:
    top = (1 << bits) - 1
    return (float(lo) + q.astype(np.float64) * ((float(hi) - float(lo)) / top)).astype(
        np.float32
    )


def _robust_range(values: np.ndarray, quantile: float = TRIM_QUANTILE) -> tuple[float, float]:
    """Per-axis range with the extreme tails clipped rather than encoded."""
    sample = values[::RANGE_SUBSAMPLE] if values.size > 4 * RANGE_SUBSAMPLE else values
    lo = float(np.quantile(sample, quantile))
    hi = float(np.quantile(sample, 1.0 - quantile))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(sample)), float(np.nanmax(sample))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = 0.0, 1.0
    return lo, hi


def _position_values(pos: np.ndarray) -> np.ndarray:
    """World positions -> (u, v, log2 z)."""
    z = np.maximum(pos[:, 2], 1e-6)
    return np.stack([pos[:, 0] / z, pos[:, 1] / z, np.log2(z)], axis=1)


def _positions_from_values(values: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_position_values`."""
    z = np.exp2(values[:, 2])
    return np.stack([values[:, 0] * z, values[:, 1] * z, z], axis=1)


def _outlier_mask(values: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(len(values), dtype=bool)
    for axis in range(3):
        lo, hi = bounds[axis]
        mask |= (values[:, axis] < lo) | (values[:, axis] > hi)
    return mask


# -------------------------------------------------------------------- rotation
def _sgn(values: np.ndarray) -> np.ndarray:
    """sign() with sign(0) = +1, as the octahedral map requires."""
    return np.where(values < 0, -1.0, 1.0)


def oct_encode_dir(direction: np.ndarray) -> np.ndarray:
    """Map 3-vectors to (n, 2) octahedral coordinates in [-1, 1]."""
    norm = np.abs(direction).sum(axis=1, keepdims=True)
    p = direction / np.maximum(norm, 1e-12)
    out = p[:, :2].copy()
    lower = p[:, 2] < 0
    if lower.any():
        ox, oy = p[lower, 0].copy(), p[lower, 1].copy()
        out[lower, 0] = (1.0 - np.abs(oy)) * _sgn(ox)
        out[lower, 1] = (1.0 - np.abs(ox)) * _sgn(oy)
    return out


def oct_decode_dir(p: np.ndarray) -> np.ndarray:
    """Inverse octahedral map, returning unit 3-vectors."""
    px, py = p[:, 0].copy(), p[:, 1].copy()
    z = 1.0 - np.abs(px) - np.abs(py)
    lower = z < 0
    if lower.any():
        ox, oy = px[lower].copy(), py[lower].copy()
        px[lower] = (1.0 - np.abs(oy)) * _sgn(ox)
        py[lower] = (1.0 - np.abs(ox)) * _sgn(oy)
    xyz = np.stack([px, py, z], axis=1)
    return xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-12)


def _encode_rotation(rotation: np.ndarray) -> bytes:
    # Canonical hemisphere (w >= 0); both the axis and the angle are invariant to
    # the common scale of the stored quaternion, so no normalisation is needed.
    q = (rotation.astype(np.float64) - 128.0) / 128.0
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    xyz = q[:, 1:4]
    radius = np.sqrt((xyz * xyz).sum(axis=1))
    theta = 2.0 * np.arctan2(radius, q[:, 0])
    axis = oct_encode_dir(xyz)
    axis_top = (1 << AXIS_BITS) - 1
    angle_top = (1 << ANGLE_BITS) - 1
    axis_q = np.rint((axis + 1.0) * (0.5 * axis_top)).clip(0, axis_top).astype(np.uint32)
    theta_q = np.rint(theta * (angle_top / np.pi)).clip(0, angle_top).astype(np.uint32)
    return (
        pack_bits(axis_q[:, 0], AXIS_BITS)
        + pack_bits(axis_q[:, 1], AXIS_BITS)
        + pack_bits(theta_q, ANGLE_BITS)
    )


def _decode_rotation(data: bytes, offset: int, n: int) -> np.ndarray:
    out = np.empty((n, 4), dtype=np.uint8)
    axis_top = (1 << AXIS_BITS) - 1
    angle_top = (1 << ANGLE_BITS) - 1
    axis = np.empty((n, 2), dtype=np.float64)
    axis[:, 0] = unpack_bits(data[offset : offset + n], AXIS_BITS, n) / (axis_top * 0.5) - 1.0
    axis[:, 1] = unpack_bits(data[offset + n : offset + 2 * n], AXIS_BITS, n) / (
        axis_top * 0.5
    ) - 1.0
    theta = (
        unpack_bits(data[offset + 2 * n : offset + 3 * n], ANGLE_BITS, n) * (np.pi / angle_top)
    )
    direction = oct_decode_dir(axis)
    half = np.sin(theta / 2.0)
    w = np.cos(theta / 2.0)
    out[:, 0] = np.clip(np.rint(w * 128.0 + 128.0), 0, 255).astype(np.uint8)
    for axis_index in range(3):
        out[:, 1 + axis_index] = np.clip(
            np.rint(direction[:, axis_index] * half * 128.0 + 128.0), 0, 255
        ).astype(np.uint8)
    return out


# ---------------------------------------------------------------------- header
def _pack_header(
    config: Config, n: int, pos_bounds: list, scale_bounds: list, pos_out: int, scale_out: int
) -> bytes:
    head = struct.pack("<4sBBII", MAGIC, VERSION, POS_UVLOG, ROT_OCT, n)
    head += struct.pack(
        "<BBBBHI",
        config.pos_bits,
        config.scale_bits,
        SCALE_PER_AXIS,
        COLOR_RGBA8888,
        scale_out,
        pos_out,
    )
    head += struct.pack("<6f", *[v for pair in pos_bounds for v in pair])
    head += struct.pack("<6f", *[v for pair in scale_bounds for v in pair])
    assert len(head) == HEADER_SIZE
    return head


def _read_header(data: bytes) -> tuple[Config, int, list, list, int, int]:
    magic, version, _pos_mode, _rot_mode, n = struct.unpack_from("<4sBBII", data, 0)
    if magic != MAGIC:
        raise ValueError("not a QSPL payload")
    if version != VERSION:
        raise ValueError(f"unsupported QSPL version {version}")
    pos_bits, scale_bits, _scale_range, _colour, scale_out, pos_out = struct.unpack_from(
        "<BBBBHI", data, 14
    )
    config = Config(pos_bits=pos_bits, scale_bits=scale_bits)
    pos_bounds = list(struct.unpack_from("<6f", data, 24))
    scale_bounds = list(struct.unpack_from("<6f", data, 48))
    return config, n, pos_bounds, scale_bounds, pos_out, scale_out


# ----------------------------------------------------------------------- codec
def encode(records: np.ndarray, config: Config = DEFAULT) -> bytes:
    """Encode structured splat records into an uncompressed QSPL payload."""
    n = len(records)
    if n == 0:
        raise ValueError("cannot encode an empty splat payload")
    pos = np.nan_to_num(records["position"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    scale = records["scale"].astype(np.float64)
    scale = np.where(scale > 1e-12, scale, 1e-12)

    pos_values = _position_values(pos)
    log_scale = np.log2(scale)
    pos_bounds = [_robust_range(pos_values[:, axis]) for axis in range(3)]
    scale_bounds = [_robust_range(log_scale[:, axis]) for axis in range(3)]

    pos_outliers = np.flatnonzero(_outlier_mask(pos_values, pos_bounds))
    scale_outliers = np.flatnonzero(_outlier_mask(log_scale, scale_bounds))

    parts = [
        _pack_header(
            config, n, pos_bounds, scale_bounds, len(pos_outliers), len(scale_outliers)
        )
    ]
    for axis in range(3):
        lo, hi = pos_bounds[axis]
        parts.append(pack_bits(_quantise(pos_values[:, axis], lo, hi, config.pos_bits),
                               config.pos_bits))
    for axis in range(3):
        lo, hi = scale_bounds[axis]
        parts.append(pack_bits(_quantise(log_scale[:, axis], lo, hi, config.scale_bits),
                               config.scale_bits))
    parts.append(records["color"].tobytes())
    parts.append(_encode_rotation(records["rotation"]))
    for index, values in ((pos_outliers, pos), (scale_outliers, scale)):
        if len(index):
            parts.append(index.astype("<u4").tobytes())
            parts.append(np.ascontiguousarray(values[index], dtype="<f4").tobytes())
    return b"".join(parts)


def decode(data: bytes) -> np.ndarray:
    """Decode a QSPL payload into structured splat records."""
    config, n, pos_bounds, scale_bounds, pos_out, scale_out = _read_header(data)
    offset = HEADER_SIZE

    def read(bits: int) -> np.ndarray:
        nonlocal offset
        size = (n * bits + 7) // 8
        values = unpack_bits(data[offset : offset + size], bits, n)
        offset += size
        return values

    out = np.empty(n, dtype=SPLAT_DTYPE)
    pos_values = np.empty((n, 3), dtype=np.float32)
    for axis in range(3):
        lo, hi = pos_bounds[2 * axis : 2 * axis + 2]
        pos_values[:, axis] = _dequantise(read(config.pos_bits), lo, hi, config.pos_bits)
    out["position"] = _positions_from_values(pos_values)

    log_scale = np.empty((n, 3), dtype=np.float32)
    for axis in range(3):
        lo, hi = scale_bounds[2 * axis : 2 * axis + 2]
        log_scale[:, axis] = _dequantise(read(config.scale_bits), lo, hi, config.scale_bits)
    out["scale"] = np.exp2(log_scale)

    out["color"] = np.frombuffer(data[offset : offset + 4 * n], dtype=np.uint8).reshape(n, 4)
    offset += 4 * n

    out["rotation"] = _decode_rotation(data, offset, n)
    offset += 3 * n

    for field, total in (("position", pos_out), ("scale", scale_out)):
        if not total:
            continue
        index = np.frombuffer(data[offset : offset + 4 * total], dtype="<u4")
        offset += 4 * total
        values = np.frombuffer(data[offset : offset + 12 * total], dtype="<f4").reshape(total, 3)
        offset += 12 * total
        out[field][index] = values
    return out


# ------------------------------------------------------------------ gzip layer
def compress(payload: bytes) -> bytes:
    """Compress a QSPL payload for storage (reproducible: no timestamp)."""
    return gzip.compress(payload, GZIP_LEVEL, mtime=0)


def decompress(blob: bytes) -> bytes:
    """Inverse of :func:`compress`."""
    return gzip.decompress(blob)


def encode_gzip(records: np.ndarray, config: Config = DEFAULT) -> bytes:
    """Encode and compress in one step (what the cache writes)."""
    return compress(encode(records, config))


def decode_gzip(blob: bytes) -> np.ndarray:
    """Decompress and decode in one step."""
    return decode(decompress(blob))
