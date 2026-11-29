"""Configuration parameters for CNN feature extraction and CKKS homomorphic encryption."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RetrievalConfig:
    """Central configuration for the encrypted image retrieval pipeline."""

    embedding_dim: int = 64
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: tuple[int, ...] = (60, 40, 40, 60)
    global_scale_power: int = 40
    cnn_backbone: str = "resnet18"
    use_pretrained_weights: bool = True
    projection_seed: int = 42
    image_size: int = 224
    storage_dir: Path = Path("data/vault")

    @property
    def global_scale(self) -> float:
        return float(2**self.global_scale_power)
