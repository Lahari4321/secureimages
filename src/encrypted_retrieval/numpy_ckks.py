"""Pure-NumPy RNS-CKKS Homomorphic Encryption engine for inner-product search.

Used automatically when native SEAL/TenSEAL binaries are unavailable or blocked
by host OS Application Control policies. Implements Ring-LWE encryption over
R_Q = Z_Q[X]/(X^N + 1) using a 4-prime Residue Number System (RNS) with
relinearization keys and strict public/secret key separation.
"""

from __future__ import annotations

import json
import secrets
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

RNS_PRIMES: tuple[int, ...] = (262121, 262127, 262133, 262139)
RING_DIM: int = 1024
SCALE_POWER: int = 20
SCALE: float = float(2**SCALE_POWER)
DECOMP_BASE: int = 8192  # 2^13
DECOMP_DIGITS: int = 6   # 8192^6 = 2^78 > prod(RNS_PRIMES) ~ 2^72
NOISE_STD: float = 3.2


def _poly_mul_mod(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """Exact negacyclic polynomial product in Z_q[X]/(X^N + 1) via length-2N FFT."""
    n = len(a)
    fa = np.fft.rfft(a.astype(np.float64), n=2 * n)
    fb = np.fft.rfft(b.astype(np.float64), n=2 * n)
    prod = np.rint(np.fft.irfft(fa * fb, n=2 * n)).astype(np.int64)
    return (prod[:n] - prod[n:]) % q


def _rns_add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for idx, q in enumerate(RNS_PRIMES):
        out[idx] = (x[idx] + y[idx]) % q
    return out


def _rns_sub(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for idx, q in enumerate(RNS_PRIMES):
        out[idx] = (x[idx] - y[idx]) % q
    return out


def _rns_mul(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for idx, q in enumerate(RNS_PRIMES):
        out[idx] = _poly_mul_mod(x[idx], y[idx], q)
    return out


def _rns_from_signed(poly: np.ndarray) -> np.ndarray:
    out = np.empty((len(RNS_PRIMES), len(poly)), dtype=np.int64)
    for idx, q in enumerate(RNS_PRIMES):
        out[idx] = poly % q
    return out


def _sample_uniform_rns(rng: np.random.Generator, n: int) -> np.ndarray:
    out = np.empty((len(RNS_PRIMES), n), dtype=np.int64)
    for idx, q in enumerate(RNS_PRIMES):
        out[idx] = rng.integers(0, q, size=n, dtype=np.int64)
    return out


def _sample_gaussian(rng: np.random.Generator, n: int, std: float = NOISE_STD) -> np.ndarray:
    return np.rint(rng.normal(0.0, std, size=n)).astype(np.int64)


def _sample_ternary(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n)


def _crt_constants() -> tuple[int, list[int], list[int]]:
    total_q = 1
    for q in RNS_PRIMES:
        total_q *= q
    m_list = [total_q // q for q in RNS_PRIMES]
    inv_list = [pow(m % q, -1, q) for m, q in zip(m_list, RNS_PRIMES)]
    return total_q, m_list, inv_list


_TOTAL_Q, _CRT_M, _CRT_INV = _crt_constants()


def _rns_to_centered_coeffs(rns_poly: np.ndarray) -> list[int]:
    """Reconstruct exact centered coefficients in [-Q/2, Q/2) via CRT."""
    n = rns_poly.shape[1]
    half_q = _TOTAL_Q // 2
    coeffs: list[int] = []
    for j in range(n):
        val = 0
        for idx, q in enumerate(RNS_PRIMES):
            r = int(rns_poly[idx, j])
            val += r * _CRT_M[idx] * _CRT_INV[idx]
        val %= _TOTAL_Q
        if val >= half_q:
            val -= _TOTAL_Q
        coeffs.append(val)
    return coeffs


def _rns_decompose_base(rns_poly: np.ndarray) -> list[np.ndarray]:
    """Decompose an unsigned CRT polynomial mod Q into base-B digits in RNS form."""
    n = rns_poly.shape[1]
    unsigned_vals = [0] * n
    for j in range(n):
        val = 0
        for idx in range(len(RNS_PRIMES)):
            val += int(rns_poly[idx, j]) * _CRT_M[idx] * _CRT_INV[idx]
        unsigned_vals[j] = val % _TOTAL_Q

    digits: list[np.ndarray] = []
    for _ in range(DECOMP_DIGITS):
        digit_arr = np.empty(n, dtype=np.int64)
        for j in range(n):
            digit_arr[j] = unsigned_vals[j] % DECOMP_BASE
            unsigned_vals[j] //= DECOMP_BASE
        digits.append(_rns_from_signed(digit_arr))
    return digits


@dataclass
class NumpyCKKSContext:
    """CKKS-compatible RLWE context holding public/relin keys and optional secret key."""

    ring_dim: int
    pk0: np.ndarray
    pk1: np.ndarray
    rlk: list[tuple[np.ndarray, np.ndarray]]
    sk_rns: np.ndarray | None = None

    def has_secret_key(self) -> bool:
        return self.sk_rns is not None

    def serialize(self, save_secret_key: bool = False, **_kwargs: Any) -> bytes:
        payload: dict[str, Any] = {
            "ring_dim": self.ring_dim,
            "pk0": self.pk0.tolist(),
            "pk1": self.pk1.tolist(),
            "rlk": [[k0.tolist(), k1.tolist()] for k0, k1 in self.rlk],
        }
        if save_secret_key and self.sk_rns is not None:
            payload["sk_rns"] = self.sk_rns.tolist()
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return zlib.compress(raw, level=3)

    @classmethod
    def deserialize(cls, data: bytes) -> "NumpyCKKSContext":
        payload = json.loads(zlib.decompress(data).decode("utf-8"))
        sk = payload.get("sk_rns")
        return cls(
            ring_dim=int(payload["ring_dim"]),
            pk0=np.array(payload["pk0"], dtype=np.int64),
            pk1=np.array(payload["pk1"], dtype=np.int64),
            rlk=[
                (np.array(pair[0], dtype=np.int64), np.array(pair[1], dtype=np.int64))
                for pair in payload["rlk"]
            ],
            sk_rns=np.array(sk, dtype=np.int64) if sk is not None else None,
        )


def create_context(ring_dim: int = RING_DIM) -> NumpyCKKSContext:
    """Generate a fresh RLWE secret key, public key, and relinearization key."""
    rng = np.random.default_rng(secrets.randbits(128))
    sk = _sample_ternary(rng, ring_dim)
    sk_rns = _rns_from_signed(sk)

    a = _sample_uniform_rns(rng, ring_dim)
    e = _rns_from_signed(_sample_gaussian(rng, ring_dim))
    pk0 = _rns_sub(e, _rns_mul(a, sk_rns))
    pk1 = a

    sk2_rns = _rns_mul(sk_rns, sk_rns)
    rlk: list[tuple[np.ndarray, np.ndarray]] = []
    base_pow = 1
    for _ in range(DECOMP_DIGITS):
        factor_rns = np.empty((len(RNS_PRIMES), ring_dim), dtype=np.int64)
        for idx, q in enumerate(RNS_PRIMES):
            factor_rns[idx] = (sk2_rns[idx] * (base_pow % q)) % q
        a_k = _sample_uniform_rns(rng, ring_dim)
        e_k = _rns_from_signed(_sample_gaussian(rng, ring_dim))
        rlk0 = _rns_add(_rns_sub(e_k, _rns_mul(a_k, sk_rns)), factor_rns)
        rlk.append((rlk0, a_k))
        base_pow = (base_pow * DECOMP_BASE) % _TOTAL_Q

    return NumpyCKKSContext(
        ring_dim=ring_dim,
        pk0=pk0,
        pk1=pk1,
        rlk=rlk,
        sk_rns=sk_rns,
    )


def _encode_forward(vec: np.ndarray, ring_dim: int) -> np.ndarray:
    """Encode v as sum_j round(Delta * v_j) X^j."""
    if len(vec) > ring_dim // 2:
        raise ValueError(f"Embedding dimension {len(vec)} exceeds half ring dim {ring_dim // 2}.")
    poly = np.zeros(ring_dim, dtype=np.int64)
    poly[: len(vec)] = np.rint(vec * SCALE).astype(np.int64)
    return _rns_from_signed(poly)


def _encode_reversed(vec: np.ndarray, ring_dim: int) -> np.ndarray:
    """Encode q so that [A(X) * B(X)]_0 = sum_j (Delta * a_j)(Delta * b_j)."""
    if len(vec) > ring_dim // 2:
        raise ValueError(f"Embedding dimension {len(vec)} exceeds half ring dim {ring_dim // 2}.")
    poly = np.zeros(ring_dim, dtype=np.int64)
    scaled = np.rint(vec * SCALE).astype(np.int64)
    poly[0] = scaled[0]
    for j in range(1, len(scaled)):
        poly[ring_dim - j] = -scaled[j]
    return _rns_from_signed(poly)


def _encrypt_rns_plaintext(ctx: NumpyCKKSContext, pt_rns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(secrets.randbits(128))
    u = _rns_from_signed(_sample_ternary(rng, ctx.ring_dim))
    e0 = _rns_from_signed(_sample_gaussian(rng, ctx.ring_dim))
    e1 = _rns_from_signed(_sample_gaussian(rng, ctx.ring_dim))

    c0 = _rns_add(_rns_add(_rns_mul(ctx.pk0, u), e0), pt_rns)
    c1 = _rns_add(_rns_mul(ctx.pk1, u), e1)
    return c0, c1


def _serialize_ct(c0: np.ndarray, c1: np.ndarray, role: str, scale_power: int) -> bytes:
    payload = {
        "role": role,
        "scale_power": scale_power,
        "c0": c0.tolist(),
        "c1": c1.tolist(),
    }
    return zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), level=3)


def _deserialize_ct(data: bytes) -> tuple[np.ndarray, np.ndarray, str, int]:
    payload = json.loads(zlib.decompress(data).decode("utf-8"))
    return (
        np.array(payload["c0"], dtype=np.int64),
        np.array(payload["c1"], dtype=np.int64),
        str(payload["role"]),
        int(payload["scale_power"]),
    )


def encrypt_vector(ctx: NumpyCKKSContext, vec: np.ndarray, reversed_layout: bool = False) -> bytes:
    """Encrypt a real vector using the public key."""
    arr = np.asarray(vec, dtype=np.float64).ravel()
    pt_rns = _encode_reversed(arr, ctx.ring_dim) if reversed_layout else _encode_forward(arr, ctx.ring_dim)
    c0, c1 = _encrypt_rns_plaintext(ctx, pt_rns)
    role = "reversed" if reversed_layout else "forward"
    return _serialize_ct(c0, c1, role=role, scale_power=SCALE_POWER)


def homomorphic_inner_product(
    public_ctx: NumpyCKKSContext,
    enc_query_bytes: bytes,
    enc_target_bytes: bytes,
) -> bytes:
    """Multiply two RLWE ciphertexts and relinearize to degree-1 without secret key."""
    qc0, qc1, q_role, q_sp = _deserialize_ct(enc_query_bytes)
    tc0, tc1, t_role, t_sp = _deserialize_ct(enc_target_bytes)

    if q_role == t_role:
        raise ValueError("One ciphertext must use forward layout and the other reversed layout.")

    d0 = _rns_mul(qc0, tc0)
    d1 = _rns_add(_rns_mul(qc0, tc1), _rns_mul(qc1, tc0))
    d2 = _rns_mul(qc1, tc1)

    digits = _rns_decompose_base(d2)
    relin0 = np.zeros_like(d0)
    relin1 = np.zeros_like(d1)
    for digit_rns, (rlk0, rlk1) in zip(digits, public_ctx.rlk):
        relin0 = _rns_add(relin0, _rns_mul(digit_rns, rlk0))
        relin1 = _rns_add(relin1, _rns_mul(digit_rns, rlk1))

    out_c0 = _rns_add(d0, relin0)
    out_c1 = _rns_add(d1, relin1)
    return _serialize_ct(out_c0, out_c1, role="score", scale_power=q_sp + t_sp)


def decrypt_inner_product(ctx: NumpyCKKSContext, enc_score_bytes: bytes) -> float:
    """Decrypt a relinearized inner-product ciphertext using the secret key."""
    if not ctx.has_secret_key() or ctx.sk_rns is None:
        raise ValueError("Cannot decrypt without the CKKS secret key.")
    c0, c1, _role, scale_power = _deserialize_ct(enc_score_bytes)
    pt_rns = _rns_add(c0, _rns_mul(c1, ctx.sk_rns))
    slot0 = _rns_to_centered_coeffs(pt_rns)[0]
    return float(slot0) / float(2**scale_power)
