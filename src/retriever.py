"""
retriever.py — Build an Endee-backed hybrid retriever for use in RAG chains.

The retriever supports:
  - Dense-only (semantic similarity)
  - Hybrid (dense + BM25 keyword matching)  ← default
  - Metadata filtering by source file / topic
"""

from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_endee import EndeeVectorStore, RetrievalMode, EndeeModelSparse

from src.config import cfg


def build_retriever(
    k: int = None,
    hybrid: bool = True,
    filter_source: Optional[str] = None,
    filter_topic: Optional[str] = None,
) -> VectorStoreRetriever:
    """
    Return a LangChain retriever backed by Endee.

    Args:
        k:             Number of chunks to retrieve (default: cfg.retrieval_k).
        hybrid:        If True, use dense + BM25 hybrid mode.
        filter_source: Restrict to a specific PDF filename.
        filter_topic:  Restrict to a specific topic tag.

    Returns:
        A LangChain VectorStoreRetriever ready for use in any chain.
    """
    k = k or cfg.retrieval_k

    token = cfg.endee_serverless_token or cfg.endee_auth_token
    base_url = "" if cfg.endee_serverless_token else cfg.endee_base_url

    embeddings = HuggingFaceEmbeddings(model_name=cfg.embedding_model)

    store_kwargs: dict = dict(
        index_name=cfg.index_name,
        api_token=token,
        base_url=base_url,
        dimension=cfg.embedding_dim,
        embedding=embeddings,
        space_type=cfg.space_type,
        precision=cfg.precision,
    )

    if hybrid:
        store_kwargs["retrieval_mode"] = RetrievalMode.HYBRID
        store_kwargs["sparse_embedding"] = EndeeModelSparse()

    store = EndeeVectorStore(**store_kwargs)

    # Build filter list
    filters: List[dict] = []
    if filter_source:
        filters.append({"source": {"$eq": filter_source}})
    if filter_topic:
        filters.append({"topic": {"$eq": filter_topic}})

    search_kwargs: dict = {"k": k}
    if filters:
        search_kwargs["filter"] = filters

    retriever = store.as_retriever(search_kwargs=search_kwargs)
    return retriever


def retrieve_with_scores(
    query: str,
    k: int = None,
    hybrid: bool = True,
    filter_source: Optional[str] = None,
    filter_topic: Optional[str] = None,
):
    """
    Convenience function: returns (Document, score) tuples for a query.
    Useful for benchmarking and the CLI demo.
    """
    k = k or cfg.retrieval_k

    token = cfg.endee_serverless_token or cfg.endee_auth_token
    base_url = "" if cfg.endee_serverless_token else cfg.endee_base_url

    embeddings = HuggingFaceEmbeddings(model_name=cfg.embedding_model)

    store_kwargs: dict = dict(
        index_name=cfg.index_name,
        api_token=token,
        base_url=base_url,
        dimension=cfg.embedding_dim,
        embedding=embeddings,
        space_type=cfg.space_type,
        precision=cfg.precision,
    )

    if hybrid:
        store_kwargs["retrieval_mode"] = RetrievalMode.HYBRID
        store_kwargs["sparse_embedding"] = EndeeModelSparse()

    store = EndeeVectorStore(**store_kwargs)

    filters: List[dict] = []
    if filter_source:
        filters.append({"source": {"$eq": filter_source}})
    if filter_topic:
        filters.append({"topic": {"$eq": filter_topic}})

    return store.similarity_search_with_score(
        query, k=k, filter=filters if filters else None
    )
