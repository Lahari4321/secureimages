"""CNN feature extraction with deterministic orthogonal projection and L2 normalization.

Uses PyTorch ResNet-18 as the primary backbone, with an automatic pure-NumPy
3-layer Convolutional Neural Network fallback if PyTorch native libraries are
unavailable or blocked by host OS Application Control policies.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from encrypted_retrieval.config import RetrievalConfig

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    HAS_TORCH = True
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    models = None  # type: ignore[assignment]
    transforms = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass(frozen=True)
class ExtractionResult:
    """Normalized embedding vector and image dimensions."""

    embedding: np.ndarray
    width: int
    height: int
    backbone: str
    weights_source: str


def _build_orthogonal_projection(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """Create a deterministic column-orthonormal projection matrix (in_dim, out_dim)."""
    if out_dim > in_dim:
        raise ValueError(f"out_dim ({out_dim}) cannot exceed backbone dim ({in_dim}).")
    rng = np.random.default_rng(seed)
    gaussian = rng.standard_normal((in_dim, out_dim))
    q_matrix, _ = np.linalg.qr(gaussian)
    return q_matrix.astype(np.float32)


def _conv2d_numpy(
    x: np.ndarray,
    kernels: np.ndarray,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Vectorized 2D convolution on (C_in, H, W) input with (C_out, C_in, kH, kW) kernels."""
    if padding > 0:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    _, _, kh, kw = kernels.shape
    windows = sliding_window_view(x, (kh, kw), axis=(1, 2))
    windows = windows[:, ::stride, ::stride, :, :]
    return np.einsum("cyxhw,ocij->oyx", windows, kernels, optimize=True)


def _maxpool2d_numpy(x: np.ndarray, size: int = 2) -> np.ndarray:
    c, h, w = x.shape
    h_trim = (h // size) * size
    w_trim = (w // size) * size
    trimmed = x[:, :h_trim, :w_trim]
    return trimmed.reshape(c, h_trim // size, size, w_trim // size, size).max(axis=(2, 4))


class _NumpyCNNBackbone:
    """Deterministic 3-layer convolutional backbone implemented purely in NumPy."""

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.k1 = self._init_kernels(rng, 16, 3, 5)
        self.k2 = self._init_kernels(rng, 32, 16, 3)
        self.k3 = self._init_kernels(rng, 64, 32, 3)

    @staticmethod
    def _init_kernels(
        rng: np.random.Generator,
        c_out: int,
        c_in: int,
        k_size: int,
    ) -> np.ndarray:
        scale = np.sqrt(2.0 / (c_in * k_size * k_size))
        return (rng.standard_normal((c_out, c_in, k_size, k_size)) * scale).astype(np.float32)

    def forward(self, rgb_image: Image.Image) -> np.ndarray:
        resized = rgb_image.resize((112, 112), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = np.transpose((arr - mean) / std, (2, 0, 1))

        h1 = np.maximum(0.0, _conv2d_numpy(x, self.k1, stride=2, padding=2))
        h1 = _maxpool2d_numpy(h1, size=2)
        h2 = np.maximum(0.0, _conv2d_numpy(h1, self.k2, stride=2, padding=1))
        h2 = _maxpool2d_numpy(h2, size=2)
        h3 = np.maximum(0.0, _conv2d_numpy(h2, self.k3, stride=1, padding=1))

        avg_pool = h3.mean(axis=(1, 2))
        max_pool = h3.max(axis=(1, 2))
        return np.concatenate([avg_pool, max_pool], axis=0).astype(np.float32)


class CNNFeatureExtractor:
    """Extracts compact L2-normalized embeddings from images using a CNN backbone."""

    def __init__(self, config: RetrievalConfig | None = None) -> None:
        self.config = config or RetrievalConfig()
        if HAS_TORCH and torch is not None:
            self.device = torch.device("cpu")
            self.model, self.weights_source = self._load_torch_backbone(
                use_pretrained=self.config.use_pretrained_weights,
                seed=self.config.projection_seed,
            )
            self.model.eval()
            self._backbone_name = self.config.cnn_backbone
            self._projection = _build_orthogonal_projection(
                in_dim=512,
                out_dim=self.config.embedding_dim,
                seed=self.config.projection_seed,
            )
            self._transform = transforms.Compose(
                [
                    transforms.Resize((self.config.image_size, self.config.image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
            self._numpy_cnn = None
        else:
            self._numpy_cnn = _NumpyCNNBackbone(seed=self.config.projection_seed)
            self._backbone_name = "numpy-cnn3"
            self.weights_source = "numpy_cnn_deterministic"
            self._projection = _build_orthogonal_projection(
                in_dim=128,
                out_dim=self.config.embedding_dim,
                seed=self.config.projection_seed,
            )

    @staticmethod
    def _load_torch_backbone(use_pretrained: bool, seed: int) -> tuple[object, str]:
        if use_pretrained:
            try:
                weights = models.ResNet18_Weights.DEFAULT
                backbone = models.resnet18(weights=weights)
                backbone.fc = nn.Identity()
                return backbone, "resnet18_imagenet"
            except Exception as exc:  # pragma: no cover - offline fallback
                logger.warning(
                    "Falling back to deterministic ResNet-18 weights because pretrained "
                    "weights could not be loaded: %s",
                    exc,
                )

        torch.manual_seed(seed)
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        return backbone, "resnet18_deterministic"

    def extract_from_pil(self, image: Image.Image) -> ExtractionResult:
        """Extract an L2-normalized embedding from a PIL image."""
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size

        if self._numpy_cnn is None and HAS_TORCH and torch is not None:
            tensor = self._transform(rgb_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                raw_features = self.model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        else:
            assert self._numpy_cnn is not None
            raw_features = self._numpy_cnn.forward(rgb_image)

        projected = raw_features @ self._projection
        norm = float(np.linalg.norm(projected))
        if norm > 1e-12:
            projected = projected / norm
        else:
            projected = np.zeros_like(projected)

        return ExtractionResult(
            embedding=projected.astype(np.float64),
            width=width,
            height=height,
            backbone=self._backbone_name,
            weights_source=self.weights_source,
        )

    def extract_from_bytes(self, image_bytes: bytes) -> ExtractionResult:
        """Decode image bytes and extract an L2-normalized CNN embedding."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            return self.extract_from_pil(img)
