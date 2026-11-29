"""Untrusted server-side encrypted index and AES-encrypted image blob store."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from encrypted_retrieval.he_engine import homomorphic_dot_product, load_public_context


@dataclass
class EncryptedRecord:
    """Server-stored record containing only ciphertexts and non-secret metadata."""

    image_id: str
    display_name: str
    category: str
    enc_vector_bytes: bytes
    enc_image_bytes: bytes
    width: int
    height: int
    mime_type: str
    indexed_at: str


@dataclass(frozen=True)
class EncryptedSearchResponse:
    """Encrypted similarity scores computed entirely without the secret key."""

    encrypted_scores: list[tuple[str, bytes]]
    server_he_compute_ms: float
    total_candidates: int


class EncryptedVault:
    """Simulates an untrusted cloud retrieval server holding only public HE keys."""

    def __init__(self, public_context_bytes: bytes | None = None) -> None:
        self._public_context_bytes: bytes | None = None
        self._public_context: Any | None = None
        self._records: dict[str, EncryptedRecord] = {}
        if public_context_bytes is not None:
            self.configure_public_context(public_context_bytes)

    @property
    def has_public_context(self) -> bool:
        return self._public_context is not None

    @property
    def public_context_size_bytes(self) -> int:
        return len(self._public_context_bytes) if self._public_context_bytes else 0

    def configure_public_context(self, public_context_bytes: bytes) -> None:
        """Load the secret-key-free CKKS public evaluation context."""
        ctx = load_public_context(public_context_bytes)
        if ctx.has_secret_key():
            raise ValueError("Server vault must never hold the CKKS secret key.")
        self._public_context_bytes = public_context_bytes
        self._public_context = ctx

    def add_record(self, record: EncryptedRecord) -> None:
        """Store an encrypted vector and encrypted image blob."""
        if not self.has_public_context:
            raise RuntimeError("Public HE context must be configured before indexing.")
        self._records[record.image_id] = record

    def list_records(self) -> list[EncryptedRecord]:
        return list(self._records.values())

    def get_record(self, image_id: str) -> EncryptedRecord:
        if image_id not in self._records:
            raise KeyError(f"Unknown encrypted image ID: {image_id}")
        return self._records[image_id]

    def delete_record(self, image_id: str) -> bool:
        return self._records.pop(image_id, None) is not None

    def clear(self) -> None:
        self._records.clear()

    def search_encrypted(self, enc_query_bytes: bytes) -> EncryptedSearchResponse:
        """Evaluate CKKS dot products across all indexed encrypted feature vectors."""
        if self._public_context is None:
            raise RuntimeError("Public HE context is not configured on the vault.")

        t0 = time.perf_counter()
        encrypted_scores: list[tuple[str, bytes]] = []
        for image_id, rec in self._records.items():
            enc_score_bytes = homomorphic_dot_product(
                self._public_context,
                enc_query_bytes,
                rec.enc_vector_bytes,
            )
            encrypted_scores.append((image_id, enc_score_bytes))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return EncryptedSearchResponse(
            encrypted_scores=encrypted_scores,
            server_he_compute_ms=elapsed_ms,
            total_candidates=len(encrypted_scores),
        )

    def inspect_record(self, image_id: str) -> dict[str, object]:
        """Return safe ciphertext inspection details showing zero plaintext exposure."""
        rec = self.get_record(image_id)
        return {
            "image_id": rec.image_id,
            "display_name": rec.display_name,
            "category": rec.category,
            "width": rec.width,
            "height": rec.height,
            "mime_type": rec.mime_type,
            "indexed_at": rec.indexed_at,
            "enc_vector_bytes_len": len(rec.enc_vector_bytes),
            "enc_image_bytes_len": len(rec.enc_image_bytes),
            "enc_vector_hex_preview": rec.enc_vector_bytes[:48].hex(),
            "enc_image_hex_preview": rec.enc_image_bytes[:48].hex(),
            "server_holds_secret_key": False,
        }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
