"""Content-addressed cache of browser-ready splats.

Layout::

    cache/<key>/meta.json      commit marker, written last
    cache/<key>/splat.qspl     quantised payload, gzip-compressed

* ``key = "v<CACHE_VERSION>-<sha256(image)[:16]>"`` so renames/reorders never
  invalidate but edits and re-encodes do.
* A directory without ``meta.json`` is treated as absent (interrupted build).
* Existing ``out/input_run/*.ply`` outputs are ingested instead of re-running
  the network, so the first start needs no GPU at all.
* The stored payload is never decoded by the server: it is streamed as-is and
  the browser's worker expands it (see :mod:`webapp.splat_codec` and
  ``web/src/splat-payload.ts``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply

from . import splat_codec
from .motion import SHOT_DEFAULTS, scene_motion_constants
from .splat import BYTES_PER_SPLAT, gaussians_to_splat

LOGGER = logging.getLogger(__name__)

CACHE_VERSION = 1


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hash a file's contents (a few MB per input image)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ImageSource:
    """One input photograph and its cache key.

    Images are found recursively, so ``label`` carries the path inside the input folder
    ("trip/day2/DSC0001") to keep two files with the same name apart; top-level images
    keep their bare stem. ``stem`` stays the bare filename because legacy PLY outputs are
    looked up by it.
    """

    path: Path
    sha256: str
    label: str = ""
    folder: str = ""

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def display(self) -> str:
        return self.label or self.path.stem

    @property
    def key(self) -> str:
        return f"v{CACHE_VERSION}-{self.sha256[:16]}"


@dataclass(frozen=True)
class Prepared:
    """The GPU half of a build, waiting to be converted and written.

    Splitting prediction from conversion is what lets the build worker start the next
    image on the GPU while this one is packed on a CPU thread.
    """

    gaussians: Gaussians3D
    metadata: SceneMetaData
    origin: str
    started: float
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class BuildStatus:
    """Progress of one cache build, surfaced over SSE."""

    state: str = "queued"  # queued | building | ready | error
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    origin: str | None = None
    started: float | None = None
    finished: float | None = None
    timings: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "progress": round(self.progress, 3),
            "message": self.message,
            "error": self.error,
            "origin": self.origin,
            "seconds": round((self.finished - self.started), 2)
            if self.started and self.finished
            else None,
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
        }


class CacheManager:
    """Scan inputs, build missing splats, and serve metadata."""

    def __init__(
        self,
        root: Path,
        input_dir: Path,
        *,
        legacy_ply_dir: Path | None = None,
        generate: Callable[[Path], tuple[Gaussians3D, SceneMetaData]] | None = None,
        prefer_legacy: bool = True,
    ) -> None:
        self.root = Path(root)
        self.input_dir = Path(input_dir)
        self.legacy_ply_dir = Path(legacy_ply_dir) if legacy_ply_dir else None
        self._generate = generate
        self.prefer_legacy = prefer_legacy
        self.root.mkdir(parents=True, exist_ok=True)
        self._sha_cache: dict[tuple[str, int, int], str] = {}
        self._status: dict[str, BuildStatus] = {}
        self._manifest_cache: tuple[float, list[dict]] | None = None

    # ------------------------------------------------------------------ scan
    def sources(self) -> list[ImageSource]:
        """All supported images in the input directory, stably ordered."""
        from sharp.utils.io import get_supported_image_extensions

        extensions = {ext.lower() for ext in get_supported_image_extensions()}
        if not self.input_dir.exists():
            return []
        paths = sorted(
            path
            for path in self.input_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        )
        out: list[ImageSource] = []
        for path in paths:
            try:
                stat = path.stat()
            except OSError:
                continue
            memo_key = (str(path), stat.st_mtime_ns, stat.st_size)
            sha = self._sha_cache.get(memo_key)
            if sha is None:
                sha = sha256_file(path)
                self._sha_cache[memo_key] = sha
            relative = path.relative_to(self.input_dir)
            label = "/".join(relative.with_suffix("").parts)
            folder = "/".join(relative.parent.parts) if relative.parent.parts != (".",) else ""
            out.append(ImageSource(path=path, sha256=sha, label=label, folder=folder))
        return out

    def entry_dir(self, key: str) -> Path:
        return self.root / key

    def splat_path(self, key: str) -> Path:
        """The stored payload file for an entry."""
        return self.entry_dir(key) / "splat.qspl"

    def meta(self, key: str) -> dict | None:
        """Read metadata, or ``None`` when the entry is missing/incomplete."""
        path = self.entry_dir(key) / "meta.json"
        stored = self.splat_path(key)
        if not path.exists() or not stored.exists():
            return None
        try:
            meta = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        try:
            expected = int(meta["splats"]) * BYTES_PER_SPLAT
        except (KeyError, TypeError, ValueError):
            return None
        if int(meta.get("splat_bytes", -1)) != expected:
            return None
        if int(meta.get("stored_bytes", -1)) != stored.stat().st_size:
            return None
        return meta


    def status(self, key: str) -> dict:
        status = self._status.get(key)
        if status is None:
            return BuildStatus(state="ready" if self.meta(key) else "missing").as_dict()
        return status.as_dict()

    def set_status(self, key: str, **kwargs) -> BuildStatus:
        status = self._status.setdefault(key, BuildStatus())
        self._manifest_cache = None
        for name, value in kwargs.items():
            setattr(status, name, value)
        return status

    def manifest(self, *, max_age: float = 1.0) -> list[dict]:
        """List scenes for the API: one entry per input image.

        Each entry reads ``meta.json`` from disk, so the result is memoised briefly:
        with a large library the client polls this on every build event, and the scan
        must never turn into hundreds of reads per second.
        """
        now = time.monotonic()
        cached = self._manifest_cache
        if cached is not None and now - cached[0] < max_age:
            return cached[1]

        scenes = []
        for src in self.sources():
            meta = self.meta(src.key)
            status = self.status(src.key)
            scenes.append(
                {
                    "id": src.key,
                    "name": src.display,
                    "folder": src.folder,
                    "image": src.path.name,
                    "ready": meta is not None,
                    "splats": int(meta["splats"]) if meta else 0,
                    "width": meta["width"] if meta else 0,
                    "height": meta["height"] if meta else 0,
                    "status": status,
                }
            )
        self._manifest_cache = (now, scenes)
        return scenes

    # ----------------------------------------------------------------- build
    def _legacy_ply(self, src: ImageSource) -> Path | None:
        if not self.prefer_legacy or self.legacy_ply_dir is None:
            return None
        candidate = self.legacy_ply_dir / f"{src.stem}.ply"
        return candidate if candidate.exists() else None

    def _obtain(self, src: ImageSource) -> tuple[Gaussians3D, SceneMetaData, str]:
        """Gaussians for an image, from the legacy PLY when possible."""
        legacy = self._legacy_ply(src)
        if legacy is not None:
            gaussians, metadata = load_ply(legacy)
            return gaussians, metadata, f"legacy-ply:{legacy.name}"
        if self._generate is None:
            raise RuntimeError("no legacy PLY and no generator configured")
        gaussians, metadata = self._generate(src.path)
        return gaussians, metadata, "model"

    def build(self, src: ImageSource, *, force: bool = False) -> dict:
        """Build one cache entry, predict and conversion in the same call.

        Kept for tests and one-shot callers; the server drives :meth:`prepare` and
        :meth:`finish` separately so the GPU starts the next image while this one is
        being packed.
        """
        prepared = self.prepare(src, force=force)
        if prepared is None:
            return self.meta(src.key)
        return self.finish(src, prepared)

    def prepare(self, src: ImageSource, *, force: bool = False) -> "Prepared | None":
        """GPU half: reuse a cached entry, otherwise predict its gaussians.

        Returns ``None`` when the entry already exists, so the caller can report it as
        ready without touching the GPU.
        """
        existing = None if force else self.meta(src.key)
        if existing is not None:
            self.set_status(src.key, state="ready", progress=1.0, message="cached")
            return None

        started = time.perf_counter()
        status = self.set_status(
            src.key,
            state="building",
            progress=0.05,
            message="loading",
            started=time.time(),
            error=None,
        )
        self.entry_dir(src.key).mkdir(parents=True, exist_ok=True)

        predict_started = time.perf_counter()
        gaussians, metadata, origin = self._obtain(src)
        predict_seconds = time.perf_counter() - predict_started
        # Park the gaussians in host memory before handing them off: the conversion runs
        # on a CPU thread, and leaving two predictions' worth of tensors resident on the
        # GPU while the next one runs is enough to push a 24 GB card into paging.
        gaussians = gaussians.to("cpu")
        status.origin = origin
        status.progress = 0.55
        status.message = "predicted"
        return Prepared(gaussians, metadata, origin, started, {"predict": predict_seconds})

    def finish(self, src: ImageSource, prepared: Prepared) -> dict:
        """CPU half: convert, measure, and commit the metadata."""
        status = self.set_status(
            src.key, state="building", progress=0.6, message="converting", origin=prepared.origin
        )

        timings = dict(prepared.timings)
        phase = time.perf_counter()
        records = gaussians_to_splat(prepared.gaussians)
        count = len(records)
        if count == 0:
            raise RuntimeError(f"no gaussians produced for {src.path}")
        payload = splat_codec.encode_gzip(records)
        timings["convert"] = time.perf_counter() - phase
        self._write_bytes(self.splat_path(src.key), payload)

        status.progress = 0.8
        status.message = "measuring"
        phase = time.perf_counter()
        constants = scene_motion_constants(prepared.gaussians, prepared.metadata)
        timings["constants"] = time.perf_counter() - phase

        meta = {
            "version": CACHE_VERSION,
            "key": src.key,
            "name": src.display,
            "folder": src.folder,
            "image": src.path.name,
            "sha256": src.sha256,
            "origin": prepared.origin,
            "splats": count,
            "splat_bytes": count * BYTES_PER_SPLAT,
            "stored_bytes": len(payload),
            "splat_format": splat_codec.CODEC_NAME,
            "color_space": "sRGB",
            **constants,
            "shot": SHOT_DEFAULTS,
            "created": time.time(),
        }

        self._write_json(self.entry_dir(src.key) / "meta.json", meta)
        status.progress = 1.0
        status.message = "ready"
        status.state = "ready"
        status.finished = time.time()
        timings["total"] = time.perf_counter() - prepared.started
        timings["finish"] = timings["convert"] + timings["constants"]
        status.timings = timings
        LOGGER.info(
            "built %s (%s, %s splats) in %.2fs",
            src.key,
            prepared.origin,
            f"{count:,}",
            status.timings["total"],
        )
        return meta

    # ----------------------------------------------------------------- utils
    @staticmethod
    def _write_bytes(path: Path, payload: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as handle:
            handle.write(payload)
        os.replace(tmp, path)

    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def prune(self, keep: Iterable[str]) -> list[str]:
        """Delete cache entries not in ``keep`` (explicit opt-in only)."""
        keep_set = set(keep)
        removed = []
        for child in sorted(self.root.iterdir()):
            if child.is_dir() and child.name not in keep_set:
                for file in child.iterdir():
                    file.unlink(missing_ok=True)
                child.rmdir()
                removed.append(child.name)
        return removed
