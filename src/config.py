"""
config.py — Centralised configuration for DocSeek.
All tunable knobs live here so nothing is hardcoded in the rest of the code.
"""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # ── Endee connection ──────────────────────────────────────────────────────
    endee_base_url: str = field(
        default_factory=lambda: os.getenv("ENDEE_BASE_URL", "http://127.0.0.1:8080/api/v1")
    )
    endee_auth_token: str = field(
        default_factory=lambda: os.getenv("ENDEE_AUTH_TOKEN", "")
    )
    # Use serverless if set, otherwise local
    endee_serverless_token: str = field(
        default_factory=lambda: os.getenv("ENDEE_SERVERLESS_TOKEN", "")
    )

    # ── Endee index settings ──────────────────────────────────────────────────
    index_name: str = "docseek_rag"
    embedding_dim: int = 384          # all-MiniLM-L6-v2 output size
    space_type: str = "cosine"
    precision: str = "int16"          # halves memory vs float32

    # ── Embedding model ───────────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_k: int = 5              # top-k chunks to retrieve
    chunk_size: int = 512
    chunk_overlap: int = 50

    # ── LLM ───────────────────────────────────────────────────────────────────
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini")
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    gemini_model: str = "gemini-2.0-flash"

    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_model: str = "gpt-4o-mini"

    # ── App ───────────────────────────────────────────────────────────────────
    app_title: str = "DocSeek — Intelligent Document Q&A"
    data_dir: str = "data"


# Singleton
cfg = Config()
