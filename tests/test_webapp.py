"""Unit tests for the web cache, splat export and motion constants.

These deliberately avoid the 63 MB PLYs and the network by injecting a fake
generator, so they run in a couple of seconds on any machine.
"""

from __future__ import annotations

import gzip
import math

import pytest
import torch
from PIL import Image
from sharp.utils.gaussians import Gaussians3D, SceneMetaData
from webapp import splat_codec
from webapp.cache import CacheManager, ImageSource, sha256_file
from webapp.motion import scene_motion_constants
from webapp.splat import BYTES_PER_SPLAT, SPLAT_DTYPE, describe_splat_payload, splat_to_bytes

torch.manual_seed(0)


def make_gaussians(count: int = 64) -> Gaussians3D:
    """Small synthetic scene with known depth range."""
    means = torch.zeros(1, count, 3)
    means[0, :, 0] = torch.linspace(-0.5, 0.5, count)
    means[0, :, 2] = torch.linspace(0.5, 3.0, count)
    singular = torch.full((1, count, 3), 0.01)
    quats = torch.zeros(1, count, 4)
    quats[..., 0] = 1.0
    colors = torch.rand(1, count, 3)
    opacities = torch.linspace(0.05, 0.95, count).reshape(1, count)
    return Gaussians3D(
        mean_vectors=means,
        singular_values=singular,
        quaternions=quats,
        colors=colors,
        opacities=opacities,
    )


def make_image(path, size=(64, 48), color=(120, 30, 200)) -> None:
    Image.new("RGB", size, color).save(path, "PNG")


# --------------------------------------------------------------------- splats
def test_splat_record_is_32_bytes():
    assert SPLAT_DTYPE.itemsize == BYTES_PER_SPLAT == 32


def test_splat_payload_layout_and_ordering():
    gaussians = make_gaussians(32)
    payload = splat_to_bytes(gaussians)
    assert len(payload) == 32 * BYTES_PER_SPLAT

    info = describe_splat_payload(payload)
    assert info["count"] == 32

    import numpy as np

    records = np.frombuffer(payload, dtype=SPLAT_DTYPE)
    # Most opaque first, so a truncated prefix is a sensible level of detail.
    alphas = records["color"][:, 3].astype(int)
    assert np.all(np.diff(alphas) <= 0)
    # Quaternions decode to unit length within quantisation error.
    quats = (records["rotation"].astype(np.float32) - 128.0) / 128.0
    assert np.allclose(np.linalg.norm(quats, axis=1), 1.0, atol=1e-2)
    # Scales are linear metres, not logits.
    assert records["scale"].max() == pytest.approx(0.01, rel=1e-5)


def test_splat_colours_match_linear_to_srgb_conversion():
    import numpy as np
    from sharp.utils.color_space import linearRGB2sRGB

    gaussians = make_gaussians(4)
    payload = splat_to_bytes(gaussians)
    records = np.frombuffer(payload, dtype=SPLAT_DTYPE)
    order = torch.argsort(-gaussians.opacities[0], stable=True).numpy()
    expected = (linearRGB2sRGB(gaussians.colors[0]).numpy() * 255).round().astype(np.uint8)
    # Colours are reordered by opacity, so compare as a set of rows.
    got = sorted(map(tuple, records["color"][:, :3].tolist()))
    want = sorted(map(tuple, expected[order].tolist()))
    assert got == want


# ---------------------------------------------------------------------- cache
def _make_manager(tmp_path, generator=None) -> CacheManager:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    make_image(input_dir / "shot-a.png")
    return CacheManager(
        tmp_path / "cache",
        input_dir,
        legacy_ply_dir=None,
        generate=generator,
        prefer_legacy=False,
    )


def test_sources_walk_subfolders_and_label_them(tmp_path):
    input_dir = tmp_path / "input"
    (input_dir / "trip" / "day2").mkdir(parents=True)
    (input_dir / "other").mkdir()
    make_image(input_dir / "top.png", color=(250, 250, 10))
    make_image(input_dir / "trip" / "nested.png", color=(200, 10, 30))
    make_image(input_dir / "trip" / "day2" / "deeper.png", color=(30, 10, 200))
    # Same filename as trip/nested.png, different content.
    make_image(input_dir / "other" / "nested.png", color=(10, 200, 30))

    manager = CacheManager(tmp_path / "cache", input_dir, prefer_legacy=False)
    sources = manager.sources()

    labels = [src.display for src in sources]
    assert labels == ["other/nested", "top", "trip/day2/deeper", "trip/nested"]
    assert sources[0].stem == "nested" and sources[0].folder == "other"
    assert sources[1].folder == ""
    assert len({src.key for src in sources}) == 4


def test_cache_build_writes_expected_files(tmp_path):
    calls = []

    def generator(path):
        calls.append(path)
        return make_gaussians(48), SceneMetaData(1000.0, (3000, 2004), "linearRGB")

    manager = _make_manager(tmp_path, generator)
    source = manager.sources()[0]
    meta = manager.build(source)

    assert calls == [source.path]
    stored = manager.splat_path(source.key)
    assert stored.name == "splat.qspl"
    assert stored.stat().st_size < 48 * BYTES_PER_SPLAT
    assert meta["stored_bytes"] == stored.stat().st_size
    assert meta["splat_bytes"] == 48 * BYTES_PER_SPLAT
    assert len(splat_codec.decode_gzip(stored.read_bytes())) == 48
    assert meta["splats"] == 48
    assert meta["width"] == 3000 and meta["height"] == 2004
    assert meta["f_px"] == pytest.approx(1000.0)
    assert meta["origin"] == "model"


def test_cache_hit_does_not_call_the_generator(tmp_path):
    calls = []

    def generator(path):
        calls.append(path)
        return make_gaussians(8), SceneMetaData(500.0, (640, 480), "linearRGB")

    manager = _make_manager(tmp_path, generator)
    source = manager.sources()[0]
    manager.build(source)
    manager.build(source)
    assert len(calls) == 1


def test_cache_force_rebuild_calls_generator_again(tmp_path):
    calls = []

    def generator(path):
        calls.append(path)
        return make_gaussians(8), SceneMetaData(500.0, (640, 480), "linearRGB")

    manager = _make_manager(tmp_path, generator)
    source = manager.sources()[0]
    manager.build(source)
    manager.build(source, force=True)
    assert len(calls) == 2


def test_cache_key_is_content_addressed(tmp_path):
    manager = _make_manager(tmp_path)
    first = manager.sources()[0]

    copy = manager.input_dir / "renamed.png"
    copy.write_bytes(first.path.read_bytes())
    same = [source for source in manager.sources() if source.path == copy][0]
    assert same.key == first.key

    copy.write_bytes(b"\x89PNG\r\n\x1a\n" + b"different bytes")
    changed = [source for source in manager.sources() if source.path == copy][0]
    assert changed.key != first.key


def test_corrupt_entry_is_rebuilt(tmp_path):
    calls = []

    def generator(path):
        calls.append(path)
        return make_gaussians(8), SceneMetaData(500.0, (640, 480), "linearRGB")

    manager = _make_manager(tmp_path, generator)
    source = manager.sources()[0]
    manager.build(source)

    # Truncate the payload: meta.json no longer matches its size.
    manager.splat_path(source.key).write_bytes(b"\x00" * 16)
    assert manager.meta(source.key) is None
    manager.build(source)
    assert len(calls) == 2


def test_splat_endpoint_serves_quantised_payload(tmp_path):
    from fastapi.testclient import TestClient
    from webapp.server import Settings, create_app

    manager = _make_manager(
        tmp_path, lambda path: (make_gaussians(8), SceneMetaData(500.0, (640, 480), "linearRGB"))
    )
    source = manager.sources()[0]
    manager.build(source)

    settings = Settings(
        input_dir=manager.input_dir,
        cache_dir=manager.root,
        legacy_ply_dir=None,
        prefer_legacy=False,
        warm=False,
        device="cpu",
        web_dist=tmp_path / "dist",
    )
    with TestClient(create_app(settings)) as client:
        response = client.get(f"/api/scenes/{source.key}/splat")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        assert response.headers["X-Splat-Count"] == "8"
        # The body is the stored gzip payload, i.e. the browser decodes it.
        assert len(response.content) == manager.splat_path(source.key).stat().st_size
        records = splat_codec.decode_gzip(response.content)
        assert len(records) == 8
        assert gzip.decompress(response.content)[:4] == splat_codec.MAGIC

        # Immutable caching works off the stored file.
        etag = response.headers["etag"]
        cached = client.get(f"/api/scenes/{source.key}/splat", headers={"if-none-match": etag})
        assert cached.status_code == 304


def test_manifest_reports_ready_state(tmp_path):
    def generator(path):
        return make_gaussians(8), SceneMetaData(500.0, (640, 480), "linearRGB")

    manager = _make_manager(tmp_path, generator)
    source = manager.sources()[0]
    assert manager.manifest()[0]["ready"] is False
    manager.build(source)
    entry = manager.manifest()[0]
    assert entry["ready"] is True
    assert entry["splats"] == 8


def test_sha256_file_matches_known_digest(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"hello")
    assert sha256_file(path) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


# --------------------------------------------------------------------- motion
def test_motion_constants_match_camera_utils():
    from sharp.utils import camera as camera_utils

    gaussians = make_gaussians(128)
    metadata = SceneMetaData(1000.0, (3000, 2004), "linearRGB")
    constants = scene_motion_constants(gaussians, metadata, min_focus_depth=1.0)

    quantiles = camera_utils._compute_depth_quantiles(
        gaussians.mean_vectors[0], torch.eye(4)
    )
    expected = quantiles.min * math.hypot(3000 / 1000, 2004 / 1000)

    assert constants["amp_scale"] == pytest.approx(expected, rel=1e-6)
    assert constants["focus_m"] == pytest.approx(1.0)  # floor applies
    assert constants["diagonal"] == pytest.approx(math.hypot(3000 / 1000, 2004 / 1000))


def test_motion_focus_uses_percentile_when_deeper_than_floor():
    gaussians = make_gaussians(256)
    # Push every gaussian to z >= 10 m so the 10th percentile clears the floor.
    gaussians.mean_vectors[0, :, 2] = torch.linspace(10.0, 20.0, 256)
    constants = scene_motion_constants(
        gaussians, SceneMetaData(1000.0, (3000, 2004), "linearRGB"), min_focus_depth=1.0
    )
    assert constants["focus_m"] > 10.0
    assert constants["focus_m"] < 20.0


def test_image_source_key_is_stable_prefix():
    source = ImageSource(
        path=__import__("pathlib").Path("a.png"), sha256="abcdef0123456789" + "0" * 48
    )
    assert source.key == "v1-abcdef0123456789"
