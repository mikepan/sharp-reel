"""Lazy SHARP predictor for cache misses.

Only the prediction half of SHARP is used here: no gsplat rasteriser, no video
writer. The checkpoint is loaded on first miss and reused afterwards, so a warm
cache never touches the GPU.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import torch
from sharp.utils.gaussians import Gaussians3D, SceneMetaData

LOGGER = logging.getLogger(__name__)


class Generator:
    """Thread-safe, lazily initialised ``image -> Gaussians3D`` predictor."""

    def __init__(self, *, device: str = "auto", checkpoint: Path | None = None) -> None:
        self._requested_device = device
        self._checkpoint = Path(checkpoint) if checkpoint else None
        self._lock = threading.Lock()
        self._model = None
        self._torch_device: torch.device | None = None

    @property
    def device(self) -> torch.device:
        if self._torch_device is None:
            self._torch_device = self._resolve_device()
        return self._torch_device

    def _resolve_device(self) -> torch.device:
        if self._requested_device != "auto":
            return torch.device(self._requested_device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _ensure_model(self):
        with self._lock:
            if self._model is not None:
                return self._model
            # Imported here so a warm cache boots without touching CUDA/gsplat.
            from sharp.cli.predict import DEFAULT_MODEL_URL
            from sharp.models import PredictorParams, create_predictor

            device = self.device
            if self._checkpoint is not None:
                LOGGER.info("loading checkpoint %s", self._checkpoint)
                state = torch.load(self._checkpoint, map_location="cpu", weights_only=True)
            else:
                LOGGER.info("loading checkpoint from %s", DEFAULT_MODEL_URL)
                state = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=False)

            model = create_predictor(PredictorParams())
            model.load_state_dict(state)
            model.eval().to(device)
            del state
            if device.type == "cuda":
                torch.cuda.empty_cache()
            self._model = model
            LOGGER.info("predictor ready on %s", device)
            return model

    def __call__(self, image_path: Path) -> tuple[Gaussians3D, SceneMetaData]:
        """Predict gaussians for one image, matching ``sharp predict`` output."""
        from sharp.cli.predict import predict_image
        from sharp.utils import io

        model = self._ensure_model()
        image, _, f_px = io.load_rgb(Path(image_path))
        height, width = image.shape[:2]
        device = self.device
        gaussians = predict_image(model, image, f_px, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        metadata = SceneMetaData(float(f_px), (int(width), int(height)), "linearRGB")
        return gaussians, metadata
