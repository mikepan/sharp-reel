"""FastAPI server: cache management, splat streaming, and the reel SPA.

Run with::

    uv run python -m webapp.server

By default it listens on every interface at port 8080 and logs the reachable
URLs. ``--local`` restricts it to 127.0.0.1, and ``--open`` opens a browser.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import socket
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .cache import CACHE_VERSION, CacheManager, ImageSource
from .events import Broker
from .generate import Generator
from .motion import SHOT_DEFAULTS
from .splat import BYTES_PER_SPLAT

LOGGER = logging.getLogger("webapp")
ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = ROOT / "web" / "dist"


@dataclass
class Settings:
    """Server configuration."""

    host: str = "0.0.0.0"
    port: int = 8080
    input_dir: Path = ROOT / "input"
    cache_dir: Path = ROOT / "cache"
    legacy_ply_dir: Path | None = ROOT / "out" / "input_run"
    device: str = "auto"
    checkpoint: Path | None = None
    warm: bool = True
    prefer_legacy: bool = True
    watch_interval: float = 0.5
    build_workers: int = 1
    open_browser: bool = False
    web_dist: Path = WEB_DIST


@dataclass
class State:
    """Shared mutable state for the app."""

    settings: Settings
    cache: CacheManager
    broker: Broker = field(default_factory=Broker)
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    queued: set[str] = field(default_factory=set)
    known: set[str] = field(default_factory=set)
    generator: Any = None
    started: float = field(default_factory=time.time)
    builds_done: int = 0

    def sources_by_key(self) -> dict[str, ImageSource]:
        """Map every current cache key to its input image."""
        return {src.key: src for src in self.cache.sources()}


def enqueue(state: State, src: ImageSource, *, force: bool = False) -> bool:
    """Queue one build, deduplicated by cache key."""
    if not force and state.cache.meta(src.key) is not None:
        return False
    if src.key in state.queued:
        return False
    state.queued.add(src.key)
    state.cache.set_status(src.key, state="queued", progress=0.0, message="queued")
    state.queue.put_nowait((src, force))
    state.broker.publish({"type": "build", "id": src.key, "name": src.display, "state": "queued"})
    return True


async def _finish(state: State, src: ImageSource, prepared: object) -> None:
    """Convert and commit one predicted scene, off the GPU thread."""
    try:
        meta = await asyncio.to_thread(state.cache.finish, src, prepared)
        state.builds_done += 1
        state.broker.publish(
            {
                "type": "build",
                "id": src.key,
                "name": src.display,
                "state": "ready",
                "splats": meta["splats"],
                "meta": _meta_summary(meta),
            }
        )
        LOGGER.info("ready %s (%s splats)", src.display, f"{meta['splats']:,}")
    except Exception as error:  # keep the server alive, report the failure
        LOGGER.exception("build failed for %s", src.display)
        state.cache.set_status(src.key, state="error", error=str(error))
        state.broker.publish(
            {
                "type": "build",
                "id": src.key,
                "name": src.display,
                "state": "error",
                "error": str(error),
            }
        )
    finally:
        state.queued.discard(src.key)
        state.queue.task_done()


async def _worker(state: State) -> None:
    """Predict one image at a time and convert the previous one while it runs.

    Prediction is GPU-bound (~0.9 s) and conversion is CPU-bound (~0.2 s). Handing the
    conversion to a task as soon as the gaussians exist lets the GPU start the next
    image immediately, instead of idling through the pack and the write.
    """
    pending: set[asyncio.Task] = set()
    while True:
        src, force = await state.queue.get()
        state.broker.publish(
            {"type": "build", "id": src.key, "name": src.display, "state": "building"}
        )
        state.cache.set_status(src.key, state="building", progress=0.2, message="prediction")
        try:
            prepared = await asyncio.to_thread(state.cache.prepare, src, force=force)
        except Exception as error:  # keep the server alive, report the failure
            LOGGER.exception("build failed for %s", src.display)
            state.cache.set_status(src.key, state="error", error=str(error))
            state.broker.publish(
                {
                    "type": "build",
                    "id": src.key,
                    "name": src.display,
                    "state": "error",
                    "error": str(error),
                }
            )
            state.queued.discard(src.key)
            state.queue.task_done()
            continue

        if prepared is None:  # already cached
            meta = state.cache.meta(src.key) or {}
            state.builds_done += 1
            state.broker.publish(
                {
                    "type": "build",
                    "id": src.key,
                    "name": src.display,
                    "state": "ready",
                    "splats": int(meta.get("splats", 0)),
                    "meta": _meta_summary(meta),
                }
            )
            state.queued.discard(src.key)
            state.queue.task_done()
            continue

        task = asyncio.create_task(_finish(state, src, prepared))
        pending.add(task)
        task.add_done_callback(pending.discard)
        # At most two conversions in flight keeps one image of headroom in RAM.
        while len(pending) >= 2:
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)


async def _watcher(state: State) -> None:
    """Pick up images added to (or removed from) the input folder."""
    while True:
        await asyncio.sleep(state.settings.watch_interval)
        try:
            sources = await asyncio.to_thread(state.cache.sources)
        except Exception:  # a transient stat failure must not kill the watcher
            LOGGER.exception("scan failed")
            continue
        keys = {src.key for src in sources}
        if keys != state.known:
            state.known = keys
            state.broker.publish({"type": "scenes", "count": len(keys)})
            LOGGER.info("input changed: %d scene(s)", len(keys))
        for src in sources:
            enqueue(state, src)


def _quiet_client_disconnects(loop: asyncio.AbstractEventLoop, context: dict) -> None:
    """Drop the proactor transport noise Windows logs when a client hangs up.

    A browser tab closing or a laptop changing network resets the keep-alive socket, and
    the proactor transport then raises ``ConnectionResetError`` inside its own callback.
    asyncio logs that as an unhandled error even though nothing is wrong; every other
    exception still goes to the default handler.
    """
    error = context.get("exception")
    if isinstance(error, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
        return
    loop.default_exception_handler(context)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run the build workers and the input watcher for the app's lifetime."""
    state: State = app.state.dsh
    asyncio.get_running_loop().set_exception_handler(_quiet_client_disconnects)
    workers = max(1, state.settings.build_workers)
    tasks = [asyncio.create_task(_worker(state)) for _ in range(workers)]
    tasks.append(asyncio.create_task(_watcher(state)))
    LOGGER.info("build workers: %d", workers)
    state.started = time.time()
    if state.settings.warm:
        sources = await asyncio.to_thread(state.cache.sources)
        state.known = {src.key for src in sources}
        queued = sum(enqueue(state, src) for src in sources)
        LOGGER.info("warm-up: %d scene(s), %d to build", len(sources), queued)
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task


def _meta_summary(meta: dict) -> dict:
    """Small subset of meta for the scene list/SSE (the full one is fetched separately)."""
    return {
        "id": meta["key"],
        "name": meta["name"],
        "width": meta["width"],
        "height": meta["height"],
        "f_px": meta["f_px"],
        "splats": meta["splats"],
        "splat_bytes": meta["splat_bytes"],
        "focus_m": meta["focus_m"],
        "amp_scale": meta["amp_scale"],
    }


def create_app(settings: Settings) -> FastAPI:
    """Build the application (separate from ``main`` so tests can use a temp dir)."""
    generator = Generator(device=settings.device, checkpoint=settings.checkpoint)

    cache = CacheManager(
        settings.cache_dir,
        settings.input_dir,
        legacy_ply_dir=settings.legacy_ply_dir,
        generate=generator,
        prefer_legacy=settings.prefer_legacy,
    )

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        app.state.dsh = State(settings=settings, cache=cache, generator=generator)
        async with lifespan(app):
            yield

    app = FastAPI(title="SHARP live reel", version=str(CACHE_VERSION), lifespan=_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def state_of(request: Request) -> State:
        return request.app.state.dsh

    # ------------------------------------------------------------- metadata
    @app.get("/api/health")
    def health(request: Request) -> dict:
        state = state_of(request)
        scenes = state.cache.manifest()
        return {
            "ok": True,
            "version": CACHE_VERSION,
            "device": str(state.generator.device) if state.generator else None,
            "cache_dir": str(state.settings.cache_dir),
            "input_dir": str(state.settings.input_dir),
            "scenes": len(scenes),
            "ready": sum(1 for scene in scenes if scene["ready"]),
            "queued": len(state.queued),
            "builds_done": state.builds_done,
            "web_built": (state.settings.web_dist / "index.html").exists(),
            "uptime_s": round(time.time() - state.started, 1),
        }

    @app.get("/api/defaults")
    def defaults() -> dict:
        return {
            "shot": SHOT_DEFAULTS,
            "splat_bytes": BYTES_PER_SPLAT,
            "reel": {
                # The reel keeps its own duration/sweep defaults so tuning the mp4
                # pipeline does not move the web player (and vice versa).
                "duration_s": 4.0,
                "drift_deg": 5.0,
                "whip_deg": 10.0,
                "axis": "horizontal",
                "loop": True,
            },
        }

    @app.get("/api/scenes")
    def scenes(request: Request) -> dict:
        state = state_of(request)
        return {"scenes": state.cache.manifest(), "queued": len(state.queued)}

    @app.get("/api/scenes/{key}")
    def scene_meta(key: str, request: Request) -> dict:
        state = state_of(request)
        meta = state.cache.meta(key)
        if meta is None:
            raise HTTPException(status_code=404, detail="scene not built yet")
        return meta

    @app.get("/api/scenes/{key}/status")
    def scene_status(key: str, request: Request) -> dict:
        return state_of(request).cache.status(key)

    # ---------------------------------------------------------------- assets
    @app.get("/api/scenes/{key}/splat")
    def scene_splat(key: str, request: Request, limit: int | None = None) -> Response:
        state = state_of(request)
        meta = state.cache.meta(key)
        if meta is None:
            raise HTTPException(status_code=404, detail="scene not built yet")
        path = state.cache.splat_path(key)
        size = path.stat().st_size
        etag = f'"{key}-{size}"'
        headers = {
            "ETag": etag,
            "Cache-Control": "public, max-age=31536000, immutable",
            "Content-Type": "application/octet-stream",
        }
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        if limit is not None:
            if limit <= 0:
                raise HTTPException(status_code=400, detail="limit must be positive")
            count = max(1, min(int(limit), size // BYTES_PER_SPLAT))
            with path.open("rb") as handle:
                payload = handle.read(count * BYTES_PER_SPLAT)
            headers["X-Splat-Count"] = str(count)
            return Response(content=payload, headers=headers)
        headers["X-Splat-Count"] = str(size // BYTES_PER_SPLAT)
        return FileResponse(path, headers=headers)

    # ---------------------------------------------------------------- control
    @app.post("/api/rescan")
    async def rescan(request: Request) -> dict:
        state = state_of(request)
        sources = await asyncio.to_thread(state.cache.sources)
        state.known = {src.key for src in sources}
        queued = sum(enqueue(state, src) for src in sources)
        return {"scenes": len(sources), "queued": queued}

    @app.post("/api/scenes/{key}/build")
    async def rebuild(key: str, request: Request) -> dict:
        state = state_of(request)
        sources = await asyncio.to_thread(state.sources_by_key)
        src = sources.get(key)
        if src is None:
            raise HTTPException(status_code=404, detail="unknown scene")
        enqueue(state, src, force=True)
        return {"queued": True, "id": key}

    @app.get("/api/events")
    async def events(request: Request) -> StreamingResponse:
        state = state_of(request)
        queue = state.broker.subscribe()

        async def stream():
            hello = {
                "type": "hello",
                "scenes": len(state.known),
                "queued": len(state.queued),
                "version": CACHE_VERSION,
            }
            yield state.broker.format(hello)
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield state.broker.format(event)
            finally:
                state.broker.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------- SPA
    dist = settings.web_dist
    assets = dist / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> Any:
        index_html = dist / "index.html"
        if index_html.exists():
            return FileResponse(index_html, headers={"Cache-Control": "no-cache"})
        return HTMLResponse(
            "<h1>SHARP live reel</h1>"
            "<p>The frontend has not been built yet.</p>"
            "<pre>cd web\nnpm install\nnpm run build</pre>"
            "<p>The API is already live at <code>/api/health</code>.</p>",
            status_code=503,
        )

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    return app


def lan_addresses() -> list[str]:
    """IPv4 addresses this machine can be reached on from the local network."""
    addresses: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addresses.add(str(info[4][0]))
    except OSError:
        pass
    # The UDP trick reports the interface the default route leaves through.
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))
            addresses.add(str(probe.getsockname()[0]))
        finally:
            probe.close()
    except OSError:
        pass
    return sorted(ip for ip in addresses if not ip.startswith(("127.", "169.254.")))


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="bind address (every interface by default)"
    )
    parser.add_argument(
        "--lan",
        action="store_true",
        help="listen on every interface (the default; kept for compatibility)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="listen on 127.0.0.1 only, so other devices on the network cannot connect",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "input", help="folder of source images"
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "cache", help="splat cache folder")
    parser.add_argument(
        "--legacy-ply",
        type=Path,
        default=ROOT / "out" / "input_run",
        help="existing sharp predict output to ingest instead of re-running the model",
    )
    parser.add_argument("--no-legacy", action="store_true", help="ignore legacy PLYs")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    parser.add_argument("-c", "--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--no-warm", action="store_true", help="do not build missing scenes at startup"
    )
    parser.add_argument("--no-watch", action="store_true", help="disable input folder watching")
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=0.5,
        help="seconds between input folder scans",
    )
    parser.add_argument(
        "--build-workers",
        type=int,
        default=1,
        help="images predicted at the same time; each reservation is ~11 GB of VRAM",
    )
    parser.add_argument("--open", action="store_true", help="open the browser once serving")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--access-log",
        action="store_true",
        help="log every request (useful when a device cannot load the page)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, build the app and serve it with uvicorn."""
    import uvicorn

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    settings = Settings(
        host="127.0.0.1" if args.local else ("0.0.0.0" if args.lan else args.host),
        port=args.port,
        input_dir=args.input,
        cache_dir=args.cache,
        legacy_ply_dir=None if args.no_legacy else args.legacy_ply,
        device=args.device,
        checkpoint=args.checkpoint,
        warm=not args.no_warm,
        prefer_legacy=not args.no_legacy,
        watch_interval=args.watch_interval,
        build_workers=args.build_workers,
        open_browser=args.open,
    )
    app = create_app(settings)
    local_url = f"http://127.0.0.1:{settings.port}"
    LOGGER.info(
        "serving %s (input %s, cache %s)", local_url, settings.input_dir, settings.cache_dir
    )
    if settings.host in ("0.0.0.0", "::"):
        addresses = lan_addresses()
        if addresses:
            for address in addresses:
                LOGGER.info("network: http://%s:%d", address, settings.port)
        else:
            LOGGER.warning("no non-loopback IPv4 address found; only this machine can connect")
        LOGGER.info("bound to every interface; if another device cannot connect, allow this")
        LOGGER.info("program through the firewall on port %d", settings.port)
    if not (settings.web_dist / "index.html").exists():
        LOGGER.warning(
            "frontend not built: run `cd web && npm install && npm run build` (API only for now)"
        )
    if settings.open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(local_url)).start()
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
        access_log=args.access_log,
        # Chromium reuses idle connections; if the server closes one just as the
        # browser sends, the request is retried and can end up as
        # ERR_TOO_MANY_RETRIES. uvicorn's 5 s default is far too trigger-happy.
        timeout_keep_alive=65,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())