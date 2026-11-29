"""Client-side orchestrator managing secret keys, CNN embeddings, and HE retrieval."""

from __future__ import annotations

import base64
import time
import uuid
from dataclasses import dataclass

from encrypted_retrieval.cnn_extractor import CNNFeatureExtractor
from encrypted_retrieval.config import RetrievalConfig
from encrypted_retrieval.he_engine import (
    create_he_context_bundle,
    decrypt_scalar_score,
    encrypt_embedding,
)
from encrypted_retrieval.image_crypto import (
    decrypt_image_bytes,
    encrypt_image_bytes,
    generate_aes_key,
)
from encrypted_retrieval.vault import EncryptedRecord, EncryptedVault, utc_now_iso


@dataclass(frozen=True)
class EnrolledImageSummary:
    """Metadata returned after encrypting and indexing an image into the vault."""

    image_id: str
    display_name: str
    category: str
    width: int
    height: int
    embedding_dim: int
    enc_vector_bytes_len: int
    enc_image_bytes_len: int
    cnn_extract_ms: float
    encrypt_ms: float
    weights_source: str


@dataclass(frozen=True)
class RetrievedMatch:
    """Decrypted match returned to the authorized client after HE search."""

    rank: int
    image_id: str
    display_name: str
    category: str
    similarity_score: float
    width: int
    height: int
    mime_type: str
    image_data_url: str
    enc_vector_bytes_len: int
    enc_image_bytes_len: int


@dataclass(frozen=True)
class QueryTelemetry:
    """Timing and ciphertext size telemetry for a single encrypted retrieval query."""

    cnn_extract_ms: float
    query_encrypt_ms: float
    server_he_compute_ms: float
    client_decrypt_ms: float
    total_ms: float
    query_ciphertext_bytes: int
    candidates_evaluated: int
    weights_source: str


@dataclass(frozen=True)
class EncryptedQueryResult:
    """Full response containing ranked decrypted matches and privacy/performance telemetry."""

    matches: list[RetrievedMatch]
    telemetry: QueryTelemetry


class PrivacyPreservingRetrievalClient:
    """Holds all secret keys locally and interacts with an untrusted EncryptedVault."""

    def __init__(
        self,
        config: RetrievalConfig | None = None,
        extractor: CNNFeatureExtractor | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.extractor = extractor or CNNFeatureExtractor(self.config)
        self.he_bundle = create_he_context_bundle(self.config)
        self._aes_key = generate_aes_key()

    def attach_vault(self, vault: EncryptedVault) -> None:
        """Provision the untrusted vault with public evaluation keys only."""
        vault.configure_public_context(self.he_bundle.server_public_context_bytes)

    def enroll_image(
        self,
        vault: EncryptedVault,
        image_bytes: bytes,
        display_name: str,
        category: str = "custom",
        mime_type: str = "image/png",
    ) -> EnrolledImageSummary:
        """Extract CNN embedding, encrypt vector + image locally, and upload ciphertexts."""
        if not vault.has_public_context:
            self.attach_vault(vault)

        image_id = uuid.uuid4().hex[:12]

        t0 = time.perf_counter()
        extraction = self.extractor.extract_from_bytes(image_bytes)
        cnn_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        enc_vector_bytes = encrypt_embedding(
            self.he_bundle.client_context,
            extraction.embedding,
            is_query=False,
        )
        enc_image_bytes = encrypt_image_bytes(
            self._aes_key,
            image_bytes,
            associated_data=image_id.encode("utf-8"),
        )
        encrypt_ms = (time.perf_counter() - t1) * 1000.0

        record = EncryptedRecord(
            image_id=image_id,
            display_name=display_name,
            category=category,
            enc_vector_bytes=enc_vector_bytes,
            enc_image_bytes=enc_image_bytes,
            width=extraction.width,
            height=extraction.height,
            mime_type=mime_type,
            indexed_at=utc_now_iso(),
        )
        vault.add_record(record)

        return EnrolledImageSummary(
            image_id=image_id,
            display_name=display_name,
            category=category,
            width=extraction.width,
            height=extraction.height,
            embedding_dim=len(extraction.embedding),
            enc_vector_bytes_len=len(enc_vector_bytes),
            enc_image_bytes_len=len(enc_image_bytes),
            cnn_extract_ms=round(cnn_ms, 2),
            encrypt_ms=round(encrypt_ms, 2),
            weights_source=extraction.weights_source,
        )

    def decrypt_stored_image_data_url(self, vault: EncryptedVault, image_id: str) -> str:
        """Fetch an AES-encrypted blob from the vault and decrypt it locally."""
        rec = vault.get_record(image_id)
        plaintext_bytes = decrypt_image_bytes(
            self._aes_key,
            rec.enc_image_bytes,
            associated_data=rec.image_id.encode("utf-8"),
        )
        b64 = base64.b64encode(plaintext_bytes).decode("ascii")
        return f"data:{rec.mime_type};base64,{b64}"

    def query_similar(
        self,
        vault: EncryptedVault,
        query_image_bytes: bytes,
        top_k: int = 5,
    ) -> EncryptedQueryResult:
        """Run end-to-end privacy-preserving retrieval against an EncryptedVault."""
        total_start = time.perf_counter()

        t_cnn = time.perf_counter()
        extraction = self.extractor.extract_from_bytes(query_image_bytes)
        cnn_ms = (time.perf_counter() - t_cnn) * 1000.0

        t_enc = time.perf_counter()
        enc_query_bytes = encrypt_embedding(
            self.he_bundle.client_context,
            extraction.embedding,
            is_query=True,
        )
        encrypt_ms = (time.perf_counter() - t_enc) * 1000.0

        search_resp = vault.search_encrypted(enc_query_bytes)

        t_dec = time.perf_counter()
        scored: list[tuple[str, float]] = []
        for image_id, enc_score_bytes in search_resp.encrypted_scores:
            score = decrypt_scalar_score(self.he_bundle.client_context, enc_score_bytes)
            scored.append((image_id, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        top_scored = scored[: max(1, top_k)]

        matches: list[RetrievedMatch] = []
        for rank, (image_id, score) in enumerate(top_scored, start=1):
            rec = vault.get_record(image_id)
            data_url = self.decrypt_stored_image_data_url(vault, image_id)
            matches.append(
                RetrievedMatch(
                    rank=rank,
                    image_id=rec.image_id,
                    display_name=rec.display_name,
                    category=rec.category,
                    similarity_score=round(float(score), 6),
                    width=rec.width,
                    height=rec.height,
                    mime_type=rec.mime_type,
                    image_data_url=data_url,
                    enc_vector_bytes_len=len(rec.enc_vector_bytes),
                    enc_image_bytes_len=len(rec.enc_image_bytes),
                )
            )
        decrypt_ms = (time.perf_counter() - t_dec) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        telemetry = QueryTelemetry(
            cnn_extract_ms=round(cnn_ms, 2),
            query_encrypt_ms=round(encrypt_ms, 2),
            server_he_compute_ms=round(search_resp.server_he_compute_ms, 2),
            client_decrypt_ms=round(decrypt_ms, 2),
            total_ms=round(total_ms, 2),
            query_ciphertext_bytes=len(enc_query_bytes),
            candidates_evaluated=search_resp.total_candidates,
            weights_source=extraction.weights_source,
        )
        return EncryptedQueryResult(matches=matches, telemetry=telemetry)
