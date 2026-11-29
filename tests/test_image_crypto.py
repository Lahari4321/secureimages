"""Tests for AES-256-GCM image blob encryption."""

import pytest
from cryptography.exceptions import InvalidTag

from encrypted_retrieval.image_crypto import (
    decrypt_image_bytes,
    encrypt_image_bytes,
    generate_aes_key,
)


def test_aes_round_trip() -> None:
    key = generate_aes_key()
    plaintext = b"synthetic-png-payload-123456"
    aad = b"img-001"
    encrypted = encrypt_image_bytes(key, plaintext, associated_data=aad)
    assert encrypted != plaintext
    recovered = decrypt_image_bytes(key, encrypted, associated_data=aad)
    assert recovered == plaintext


def test_aes_rejects_tampering_or_wrong_aad() -> None:
    key = generate_aes_key()
    encrypted = bytearray(encrypt_image_bytes(key, b"secret-image", associated_data=b"id-a"))

    with pytest.raises(InvalidTag):
        decrypt_image_bytes(key, bytes(encrypted), associated_data=b"id-b")

    encrypted[-1] ^= 0xFF
    with pytest.raises(InvalidTag):
        decrypt_image_bytes(key, bytes(encrypted), associated_data=b"id-a")


def test_aes_invalid_key_size() -> None:
    with pytest.raises(ValueError):
        encrypt_image_bytes(b"short-key", b"data")
