"""Unit tests for the quantised splat codec."""

from __future__ import annotations

import numpy as np
import pytest
from webapp import splat_codec
from webapp.splat import BYTES_PER_SPLAT, SPLAT_DTYPE


def make_records(n: int = 500, seed: int = 0) -> np.ndarray:
    """Synthetic but plausible splat records, sorted by opacity like the real ones."""
    rng = np.random.default_rng(seed)
    records = np.zeros(n, dtype=SPLAT_DTYPE)
    depth = rng.uniform(0.5, 12.0, size=(n, 1))
    records["position"] = np.concatenate(
        [
            rng.normal(scale=0.35, size=(n, 2)) * depth,
            depth,
        ],
        axis=1,
    ).astype(np.float32)
    records["scale"] = np.exp(rng.normal(loc=np.log(2e-3), scale=1.0, size=(n, 3))).astype(
        np.float32
    )
    colours = rng.integers(0, 256, size=(n, 4), dtype=np.uint8)
    opacity = np.sort(colours[:, 3].astype(np.int16))[::-1].astype(np.uint8)
    colours[:, 3] = opacity
    records["color"] = colours
    quaternions = rng.normal(size=(n, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    records["rotation"] = np.clip(np.rint(quaternions * 128.0 + 128.0), 0, 255).astype(np.uint8)
    return records


def rotation_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two byte-encoded quaternion sets."""
    qa = (a.astype(np.float64) - 128.0) / 128.0
    qb = (b.astype(np.float64) - 128.0) / 128.0
    qa /= np.maximum(np.linalg.norm(qa, axis=1, keepdims=True), 1e-12)
    qb /= np.maximum(np.linalg.norm(qb, axis=1, keepdims=True), 1e-12)
    dot = np.abs((qa * qb).sum(axis=1)).clip(0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


# ----------------------------------------------------------------- pack helpers
@pytest.mark.parametrize("n", [1, 2, 3, 5, 1024, 1025, 1179647])
def test_twelve_bit_packing_matches_the_generic_layout(n):
    rng = np.random.default_rng(n)
    values = rng.integers(0, 4096, size=n, dtype=np.uint32)
    packed = splat_codec.pack_bits(values, 12)

    shifts = np.arange(11, -1, -1, dtype=np.uint64)
    lanes = (values.astype(np.uint64)[:, None] >> shifts) & 1
    reference = np.packbits(lanes.astype(np.uint8).ravel()).tobytes()

    assert packed == reference
    assert len(packed) == (n * 12 + 7) // 8
    assert np.array_equal(splat_codec.unpack_bits(packed, 12, n), values)


# ------------------------------------------------------------------- round trip
def test_round_trip_keeps_count_colour_and_ordering():
    records = make_records()
    out = splat_codec.decode(splat_codec.encode(records))

    assert len(out) == len(records)
    assert np.array_equal(out["color"], records["color"])


def test_round_trip_errors_are_below_perception():
    records = make_records()
    out = splat_codec.decode(splat_codec.encode(records))

    position_error = np.linalg.norm(
        out["position"].astype(np.float64) - records["position"].astype(np.float64), axis=1
    )
    scale_error = np.abs(
        out["scale"].astype(np.float64) - records["scale"].astype(np.float64)
    ) / records["scale"].astype(np.float64)
    depth = records["position"][:, 2].astype(np.float64)

    # Position error stays a small fraction of a pixel at any sane focal length.
    assert np.percentile(position_error / depth, 99.9) < 1e-3
    assert np.percentile(scale_error, 99.9) < 0.01
    assert np.percentile(rotation_error_deg(out["rotation"], records["rotation"]), 99.9) < 3.0


def test_extreme_tails_are_preserved_verbatim():
    records = make_records(200)
    records["position"][0] = [-900.0, 400.0, 3.0]
    records["position"][1] = [0.0, 0.0, 500.0]
    records["scale"][2] = [1e-6, 500.0, 0.02]

    out = splat_codec.decode(splat_codec.encode(records))

    assert np.allclose(out["position"][0], records["position"][0], rtol=1e-6, atol=1e-6)
    assert np.allclose(out["position"][1], records["position"][1], rtol=1e-6, atol=1e-6)
    assert np.allclose(out["scale"][2], records["scale"][2], rtol=1e-3)



def test_gzip_layer_round_trips():
    records = make_records(64)
    blob = splat_codec.encode_gzip(records)

    decoded = splat_codec.decode_gzip(blob)
    assert np.array_equal(decoded["color"], records["color"])
    assert len(splat_codec.decode_gzip(blob)) == len(records)


def test_empty_payload_is_rejected():
    with pytest.raises(ValueError):
        splat_codec.encode(np.zeros(0, dtype=SPLAT_DTYPE))


def test_decode_rejects_foreign_data():
    with pytest.raises(ValueError):
        splat_codec.decode(b"not a qspl payload")


def test_compressed_size_beats_the_raw_payload():
    records = make_records(5000)
    blob = splat_codec.encode_gzip(records)
    assert len(blob) < len(records) * BYTES_PER_SPLAT
