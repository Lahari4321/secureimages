"""Tests for CNN feature extraction and normalization."""

import numpy as np

from encrypted_retrieval.cnn_extractor import CNNFeatureExtractor
from encrypted_retrieval.config import RetrievalConfig
from encrypted_retrieval.sample_data import generate_demo_dataset


def test_cnn_embedding_shape_and_unit_norm() -> None:
    cfg = RetrievalConfig(embedding_dim=64, use_pretrained_weights=False)
    extractor = CNNFeatureExtractor(cfg)
    samples = generate_demo_dataset()

    res = extractor.extract_from_bytes(samples[0].png_bytes)
    assert res.embedding.shape == (64,)
    assert np.isclose(np.linalg.norm(res.embedding), 1.0, atol=1e-5)
    assert res.width == 224
    assert res.height == 224


def test_cnn_embeddings_are_deterministic() -> None:
    cfg = RetrievalConfig(embedding_dim=64, use_pretrained_weights=False)
    extractor = CNNFeatureExtractor(cfg)
    sample = generate_demo_dataset()[1]

    r1 = extractor.extract_from_bytes(sample.png_bytes)
    r2 = extractor.extract_from_bytes(sample.png_bytes)
    assert np.allclose(r1.embedding, r2.embedding, atol=1e-7)
