"""
ingestion.py — Load PDF / TXT files, chunk them, and upsert into Endee.

Usage (from project root):
    python -m src.ingestion --data_dir ./data
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_endee import EndeeVectorStore, RetrievalMode, EndeeModelSparse

from src.config import cfg

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def _load_file(path: Path) -> List[Document]:
    """Load a single file and return LangChain Documents."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext in {".txt", ".md"}:
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        print(f"  [skip] Unsupported format: {path.name}")
        return []
    docs = loader.load()
    # Attach source filename as metadata so we can filter later
    for doc in docs:
        doc.metadata["source"] = path.name
        doc.metadata.setdefault("topic", "general")
    return docs


def load_directory(data_dir: str) -> List[Document]:
    """Recursively load all supported files from *data_dir*."""
    base = Path(data_dir)
    all_docs: List[Document] = []
    files = [p for p in base.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    if not files:
        print(f"⚠️  No supported files found in '{data_dir}'.")
        print("    Drop .pdf / .txt / .md files into the data/ folder and re-run.")
        sys.exit(0)
    for fp in files:
        print(f"  📄 Loading: {fp.name}")
        docs = _load_file(fp)
        print(f"       → {len(docs)} page(s)")
        all_docs.extend(docs)
    return all_docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split documents into fixed-size chunks with overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    print(f"\n✂️  Split {len(docs)} page(s) → {len(chunks)} chunk(s)  "
          f"(size={cfg.chunk_size}, overlap={cfg.chunk_overlap})")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Endee helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_vector_store(hybrid: bool = True) -> EndeeVectorStore:
    """Instantiate an EndeeVectorStore in hybrid or dense-only mode."""
    print(f"\n🔗  Connecting to Endee at {cfg.endee_base_url or 'serverless'}…")

    # Resolve which token / URL to use
    token = cfg.endee_serverless_token or cfg.endee_auth_token
    base_url = "" if cfg.endee_serverless_token else cfg.endee_base_url

    embeddings = HuggingFaceEmbeddings(model_name=cfg.embedding_model)

    kwargs = dict(
        index_name=cfg.index_name,
        api_token=token,
        base_url=base_url,
        dimension=cfg.embedding_dim,
        embedding=embeddings,
        space_type=cfg.space_type,
        precision=cfg.precision,
    )

    if hybrid:
        kwargs["retrieval_mode"] = RetrievalMode.HYBRID
        kwargs["sparse_embedding"] = EndeeModelSparse()

    return EndeeVectorStore(**kwargs)


def ingest(data_dir: str, hybrid: bool = True) -> EndeeVectorStore:
    """Full pipeline: load → chunk → embed → upsert into Endee."""
    print(f"\n{'='*60}")
    print("  DocSeek — Ingestion Pipeline")
    print(f"{'='*60}\n")

    # 1. Load
    print("📂  Loading documents…")
    docs = load_directory(data_dir)
    print(f"   Loaded {len(docs)} raw page(s) from {data_dir}\n")

    # 2. Chunk
    chunks = chunk_documents(docs)

    # 3. Connect to Endee
    store = _build_vector_store(hybrid=hybrid)

    # 4. Upsert
    print(f"\n⬆️   Upserting {len(chunks)} chunks into Endee index '{cfg.index_name}'…")
    ids = store.add_documents(chunks)
    print(f"✅  Upserted {len(ids)} vectors successfully.\n")
    print("Index is ready. You can now query DocSeek!")
    return store


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DocSeek — Document Ingestion")
    parser.add_argument("--data_dir", default="data", help="Folder with PDFs/TXTs")
    parser.add_argument("--dense_only", action="store_true",
                        help="Use dense-only mode (no BM25 hybrid search)")
    args = parser.parse_args()
    ingest(data_dir=args.data_dir, hybrid=not args.dense_only)
