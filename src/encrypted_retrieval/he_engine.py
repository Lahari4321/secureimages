"""CKKS Homomorphic Encryption engine (TenSEAL primary, Pure-NumPy RNS-CKKS fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from encrypted_retrieval import numpy_ckks
from encrypted_retrieval.config import RetrievalConfig

try:
    import tenseal as ts  # type: ignore[import-untyped]

    HAS_TENSEAL = True
except (ImportError, OSError):
    ts = None
    HAS_TENSEAL = False

ACTIVE_HE_BACKEND = "tenseal_ckks" if HAS_TENSEAL else "numpy_rns_ckks"


@dataclass
class HEContextBundle:
    """Holds full client context (with secret key) and public server context."""

    client_context: Any
    server_public_context_bytes: bytes
    backend: str


def create_he_context_bundle(config: RetrievalConfig | None = None) -> HEContextBundle:
    """Create a CKKS context and export a secret-key-free public evaluation context."""
    cfg = config or RetrievalConfig()
    if HAS_TENSEAL and ts is not None:
        ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=cfg.poly_modulus_degree,
            coeff_mod_bit_sizes=list(cfg.coeff_mod_bit_sizes),
        )
        ctx.global_scale = cfg.global_scale
        ctx.generate_galois_keys()
        ctx.generate_relin_keys()

        public_bytes = ctx.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=True,
            save_relin_keys=True,
        )
        return HEContextBundle(
            client_context=ctx,
            server_public_context_bytes=public_bytes,
            backend="tenseal_ckks",
        )

    np_ctx = numpy_ckks.create_context()
    public_bytes = np_ctx.serialize(save_secret_key=False)
    return HEContextBundle(
        client_context=np_ctx,
        server_public_context_bytes=public_bytes,
        backend="numpy_rns_ckks",
    )


def load_public_context(public_context_bytes: bytes) -> Any:
    """Deserialize a public-only CKKS context for untrusted server evaluation."""
    if HAS_TENSEAL and ts is not None:
        return ts.context_from(public_context_bytes)
    return numpy_ckks.NumpyCKKSContext.deserialize(public_context_bytes)


def encrypt_embedding(
    client_context: Any,
    embedding: np.ndarray,
    *,
    is_query: bool = False,
) -> bytes:
    """Encrypt a 1D normalized feature vector under CKKS and serialize it."""
    vec = np.asarray(embedding, dtype=np.float64).ravel()
    if HAS_TENSEAL and ts is not None and isinstance(client_context, ts.Context):
        enc_vec = ts.ckks_vector(client_context, vec.tolist())
        return enc_vec.serialize()
    return numpy_ckks.encrypt_vector(client_context, vec, reversed_layout=is_query)


def homomorphic_dot_product(
    public_context: Any,
    enc_query_bytes: bytes,
    enc_target_bytes: bytes,
) -> bytes:
    """Compute Enc(q . t) entirely in the encrypted domain using only public keys."""
    if HAS_TENSEAL and ts is not None and isinstance(public_context, ts.Context):
        enc_query = ts.ckks_vector_from(public_context, enc_query_bytes)
        enc_target = ts.ckks_vector_from(public_context, enc_target_bytes)
        enc_score = enc_query.dot(enc_target)
        return enc_score.serialize()
    return numpy_ckks.homomorphic_inner_product(
        public_context,
        enc_query_bytes,
        enc_target_bytes,
    )


def decrypt_scalar_score(client_context: Any, enc_score_bytes: bytes) -> float:
    """Decrypt a single homomorphic dot-product score using the client's secret key."""
    if HAS_TENSEAL and ts is not None and isinstance(client_context, ts.Context):
        enc_score = ts.ckks_vector_from(client_context, enc_score_bytes)
        decrypted = enc_score.decrypt()
        return float(decrypted[0])
    return numpy_ckks.decrypt_inner_product(client_context, enc_score_bytes)
