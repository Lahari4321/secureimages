"""Tests for CKKS Homomorphic Encryption context isolation and dot-product accuracy."""

import numpy as np
import pytest

from encrypted_retrieval import numpy_ckks
from encrypted_retrieval.config import RetrievalConfig
from encrypted_retrieval.he_engine import (
    create_he_context_bundle,
    decrypt_scalar_score,
    encrypt_embedding,
    homomorphic_dot_product,
    load_public_context,
)


def test_server_context_has_no_secret_key_and_cannot_decrypt() -> None:
    cfg = RetrievalConfig(embedding_dim=32, use_pretrained_weights=False)
    bundle = create_he_context_bundle(cfg)
    assert bundle.client_context.has_secret_key() is True

    server_ctx = load_public_context(bundle.server_public_context_bytes)
    assert server_ctx.has_secret_key() is False

    vec = np.ones(32, dtype=np.float64) / np.sqrt(32)
    enc_a = encrypt_embedding(bundle.client_context, vec, is_query=False)
    enc_q = encrypt_embedding(bundle.client_context, vec, is_query=True)
    enc_score = homomorphic_dot_product(server_ctx, enc_q, enc_a)

    with pytest.raises(ValueError):
        decrypt_scalar_score(server_ctx, enc_score)


def test_homomorphic_dot_product_matches_plaintext() -> None:
    cfg = RetrievalConfig(embedding_dim=64, use_pretrained_weights=False)
    bundle = create_he_context_bundle(cfg)
    server_ctx = load_public_context(bundle.server_public_context_bytes)

    rng = np.random.default_rng(7)
    a = rng.standard_normal(64)
    b = rng.standard_normal(64)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)

    expected = float(np.dot(a, b))
    enc_a = encrypt_embedding(bundle.client_context, a, is_query=False)
    enc_q = encrypt_embedding(bundle.client_context, b, is_query=True)

    enc_score = homomorphic_dot_product(server_ctx, enc_q, enc_a)
    decrypted_score = decrypt_scalar_score(bundle.client_context, enc_score)

    assert abs(decrypted_score - expected) < 1e-3


def test_numpy_rns_ckks_engine_directly() -> None:
    ctx = numpy_ckks.create_context()
    pub_bytes = ctx.serialize(save_secret_key=False)
    pub_ctx = numpy_ckks.NumpyCKKSContext.deserialize(pub_bytes)
    assert pub_ctx.has_secret_key() is False

    rng = np.random.default_rng(19)
    v1 = rng.standard_normal(64)
    v2 = rng.standard_normal(64)
    v1 /= np.linalg.norm(v1)
    v2 /= np.linalg.norm(v2)

    ct1 = numpy_ckks.encrypt_vector(ctx, v1, reversed_layout=False)
    ct2 = numpy_ckks.encrypt_vector(ctx, v2, reversed_layout=True)
    ct_score = numpy_ckks.homomorphic_inner_product(pub_ctx, ct2, ct1)
    score = numpy_ckks.decrypt_inner_product(ctx, ct_score)

    assert abs(score - float(np.dot(v1, v2))) < 1e-3
    with pytest.raises(ValueError):
        numpy_ckks.decrypt_inner_product(pub_ctx, ct_score)
