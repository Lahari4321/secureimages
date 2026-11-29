"""AES-256-GCM encryption for image payloads stored on the untrusted server."""

from __future__ import annotations

import os
from dataclasses import dataclass

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

NONCE_SIZE = 12
KEY_SIZE = 32


@dataclass(frozen=True)
class EncryptedBlob:
    """Container holding a nonce-prefixed AES-256-GCM ciphertext."""

    nonce: bytes
    ciphertext: bytes

    def to_bytes(self) -> bytes:
        return self.nonce + self.ciphertext

    @classmethod
    def from_bytes(cls, payload: bytes) -> "EncryptedBlob":
        if len(payload) <= NONCE_SIZE:
            raise ValueError("Encrypted blob payload is too short.")
        return cls(nonce=payload[:NONCE_SIZE], ciphertext=payload[NONCE_SIZE:])


def generate_aes_key() -> bytes:
    """Generate a random 256-bit AES key."""
    return os.urandom(KEY_SIZE)


def encrypt_image_bytes(
    key: bytes,
    plaintext: bytes,
    associated_data: bytes | None = None,
) -> bytes:
    """Encrypt raw image bytes using AES-256-GCM with a fresh 96-bit nonce."""
    if len(key) != KEY_SIZE:
        raise ValueError(f"Expected {KEY_SIZE}-byte AES-256 key, got {len(key)} bytes.")
    nonce = os.urandom(NONCE_SIZE)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, associated_data)
    return EncryptedBlob(nonce=nonce, ciphertext=ciphertext).to_bytes()


def decrypt_image_bytes(
    key: bytes,
    payload: bytes,
    associated_data: bytes | None = None,
) -> bytes:
    """Decrypt and authenticate an AES-256-GCM encrypted image payload."""
    if len(key) != KEY_SIZE:
        raise ValueError(f"Expected {KEY_SIZE}-byte AES-256 key, got {len(key)} bytes.")
    blob = EncryptedBlob.from_bytes(payload)
    return AESGCM(key).decrypt(blob.nonce, blob.ciphertext, associated_data)
