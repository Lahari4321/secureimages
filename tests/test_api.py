"""End-to-end API tests for encrypted image indexing, search, and ciphertext inspection."""

import io

from fastapi.testclient import TestClient
from PIL import Image

from encrypted_retrieval.app import create_app
from encrypted_retrieval.config import RetrievalConfig


def _make_client() -> TestClient:
    app = create_app(RetrievalConfig(use_pretrained_weights=False))
    return TestClient(app)


def test_health_and_status() -> None:
    client = _make_client()
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["server_holds_secret_key"] is False

    status = client.get("/api/status")
    assert status.status_code == 200
    body = status.json()
    assert body["embedding_dim"] == 64
    assert body["poly_modulus_degree"] in (1024, 8192)
    assert body["he_backend"] in ("tenseal_ckks", "numpy_rns_ckks")
    assert body["server_holds_secret_key"] is False


def test_demo_load_inspect_and_encrypted_search() -> None:
    client = _make_client()

    load_resp = client.post("/api/demo/load")
    assert load_resp.status_code == 200
    assert load_resp.json()["loaded"] == 12

    vault_resp = client.get("/api/vault")
    assert vault_resp.status_code == 200
    items = vault_resp.json()["items"]
    assert len(items) == 12

    first_id = items[0]["image_id"]
    inspect_resp = client.get(f"/api/vault/{first_id}/inspect")
    assert inspect_resp.status_code == 200
    inspect_data = inspect_resp.json()
    assert inspect_data["server_holds_secret_key"] is False
    assert inspect_data["enc_vector_bytes_len"] > 1000

    search_resp = client.post(
        "/api/search/demo-variant",
        json={"category": "rings", "top_k": 3},
    )
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert len(search_data["matches"]) == 3
    assert search_data["matches"][0]["category"] == "rings"
    assert search_data["telemetry"]["candidates_evaluated"] == 12


def test_custom_upload_enroll_search_and_delete() -> None:
    client = _make_client()

    img = Image.new("RGB", (128, 128), (120, 40, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    enroll = client.post(
        "/api/enroll",
        files={"file": ("purple.png", png_bytes, "image/png")},
        data={"category": "solid"},
    )
    assert enroll.status_code == 200
    image_id = enroll.json()["image_id"]

    search = client.post(
        "/api/search",
        files={"file": ("query.png", png_bytes, "image/png")},
        data={"top_k": "1"},
    )
    assert search.status_code == 200
    top = search.json()["matches"][0]
    assert top["image_id"] == image_id
    assert top["similarity_score"] > 0.99

    deleted = client.delete(f"/api/vault/{image_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
