"""FastAPI web application for privacy-preserving CNN + CKKS image retrieval."""

from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from encrypted_retrieval.client import PrivacyPreservingRetrievalClient
from encrypted_retrieval.config import RetrievalConfig
from encrypted_retrieval.sample_data import generate_demo_dataset, generate_query_variant
from encrypted_retrieval.vault import EncryptedVault

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


class DemoQueryRequest(BaseModel):
    category: str = Field(..., pattern="^(rings|stripes|checkerboard|starburst)$")
    top_k: int = Field(default=4, ge=1, le=20)


class AppState:
    """Holds separated client (secret keys) and server vault (public keys only)."""

    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self.client = PrivacyPreservingRetrievalClient(config=config)
        self.vault = EncryptedVault()
        self.client.attach_vault(self.vault)


def create_app(config: RetrievalConfig | None = None) -> FastAPI:
    cfg = config or RetrievalConfig()
    state = AppState(cfg)

    app = FastAPI(
        title="Encrypted Image Retrieval (CNN + Homomorphic Encryption)",
        version="1.0.0",
        description=(
            "Privacy-preserving content-based image retrieval combining ResNet-18 "
            "embeddings, TenSEAL CKKS homomorphic similarity search, and AES-256-GCM "
            "encrypted blob storage."
        ),
    )
    app.state.retrieval = state

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(str(index_path))

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "vault_items": len(state.vault.list_records()),
            "server_holds_secret_key": False,
        }

    @app.get("/api/status")
    def status() -> dict[str, object]:
        is_tenseal = state.client.he_bundle.backend == "tenseal_ckks"
        return {
            "cnn_backbone": state.client.extractor._backbone_name,
            "weights_source": state.client.extractor.weights_source,
            "embedding_dim": state.config.embedding_dim,
            "he_scheme": f"CKKS ({state.client.he_bundle.backend})",
            "he_backend": state.client.he_bundle.backend,
            "poly_modulus_degree": state.config.poly_modulus_degree if is_tenseal else 1024,
            "coeff_mod_bit_sizes": (
                list(state.config.coeff_mod_bit_sizes) if is_tenseal else [18, 18, 18, 18]
            ),
            "global_scale_power": state.config.global_scale_power if is_tenseal else 20,
            "image_cipher": "AES-256-GCM",
            "public_context_size_bytes": state.vault.public_context_size_bytes,
            "indexed_count": len(state.vault.list_records()),
            "server_holds_secret_key": False,
        }

    @app.get("/api/vault")
    def list_vault() -> dict[str, object]:
        items = [
            {
                "image_id": rec.image_id,
                "display_name": rec.display_name,
                "category": rec.category,
                "width": rec.width,
                "height": rec.height,
                "mime_type": rec.mime_type,
                "enc_vector_bytes_len": len(rec.enc_vector_bytes),
                "enc_image_bytes_len": len(rec.enc_image_bytes),
                "indexed_at": rec.indexed_at,
            }
            for rec in state.vault.list_records()
        ]
        return {"items": items, "count": len(items)}

    @app.get("/api/vault/{image_id}/inspect")
    def inspect_vault_item(image_id: str) -> dict[str, object]:
        try:
            return state.vault.inspect_record(image_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/vault/{image_id}/decrypt")
    def decrypt_vault_item(image_id: str) -> dict[str, object]:
        try:
            rec = state.vault.get_record(image_id)
            data_url = state.client.decrypt_stored_image_data_url(state.vault, image_id)
            return {
                "image_id": rec.image_id,
                "display_name": rec.display_name,
                "category": rec.category,
                "image_data_url": data_url,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/vault/{image_id}")
    def delete_vault_item(image_id: str) -> dict[str, object]:
        deleted = state.vault.delete_record(image_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Image ID not found.")
        return {"deleted": True, "image_id": image_id}

    @app.post("/api/vault/clear")
    def clear_vault() -> dict[str, object]:
        state.vault.clear()
        return {"cleared": True, "count": 0}

    @app.post("/api/demo/load")
    def load_demo_dataset() -> dict[str, object]:
        state.vault.clear()
        enrolled = []
        for sample in generate_demo_dataset():
            summary = state.client.enroll_image(
                vault=state.vault,
                image_bytes=sample.png_bytes,
                display_name=sample.filename,
                category=sample.category,
                mime_type="image/png",
            )
            enrolled.append(asdict(summary))
        return {
            "loaded": len(enrolled),
            "items": enrolled,
        }

    @app.post("/api/enroll")
    async def enroll_image(
        file: UploadFile = File(...),
        category: str = Form("custom"),
    ) -> dict[str, object]:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        mime_type = file.content_type or "image/png"
        try:
            summary = state.client.enroll_image(
                vault=state.vault,
                image_bytes=image_bytes,
                display_name=file.filename or "uploaded_image.png",
                category=category.strip() or "custom",
                mime_type=mime_type,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
        return asdict(summary)

    @app.post("/api/search")
    async def search_image(
        file: UploadFile = File(...),
        top_k: int = Form(4),
    ) -> dict[str, object]:
        if len(state.vault.list_records()) == 0:
            raise HTTPException(
                status_code=400,
                detail="Vault is empty. Upload images or load the demo dataset first.",
            )
        query_bytes = await file.read()
        if not query_bytes:
            raise HTTPException(status_code=400, detail="Query file is empty.")
        try:
            result = state.client.query_similar(
                vault=state.vault,
                query_image_bytes=query_bytes,
                top_k=max(1, min(top_k, 20)),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Search failed: {exc}") from exc

        b64 = base64.b64encode(query_bytes).decode("ascii")
        mime_type = file.content_type or "image/png"
        return {
            "query_preview_url": f"data:{mime_type};base64,{b64}",
            "matches": [asdict(m) for m in result.matches],
            "telemetry": asdict(result.telemetry),
        }

    @app.post("/api/search/demo-variant")
    def search_demo_variant(payload: DemoQueryRequest) -> dict[str, object]:
        if len(state.vault.list_records()) == 0:
            raise HTTPException(
                status_code=400,
                detail="Vault is empty. Click 'Load Demo Dataset' first.",
            )
        sample = generate_query_variant(payload.category)
        result = state.client.query_similar(
            vault=state.vault,
            query_image_bytes=sample.png_bytes,
            top_k=payload.top_k,
        )
        b64 = base64.b64encode(sample.png_bytes).decode("ascii")
        return {
            "query_filename": sample.filename,
            "query_category": sample.category,
            "query_preview_url": f"data:image/png;base64,{b64}",
            "matches": [asdict(m) for m in result.matches],
            "telemetry": asdict(result.telemetry),
        }

    return app


app = create_app()
