"""
qa_chain.py — LangChain RAG chain with source attribution.

Wraps the Endee retriever in a full QA pipeline:
  Endee hybrid retriever → prompt → LLM → answer + sources
"""

import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from src.config import cfg
from src.retriever import build_retriever

# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are DocSeek, an expert document analyst assistant.
You answer questions strictly based on the retrieved document excerpts provided below.
If the answer cannot be found in the context, say: "I couldn't find relevant information in the uploaded documents."

Guidelines:
- Be concise but thorough.
- Cite the source document name (e.g., "According to report.pdf…") when possible.
- If multiple documents contain relevant information, synthesise them.
- Never fabricate information.

Context from retrieved documents:
{context}
"""

HUMAN_PROMPT = "Question: {question}"


def _format_docs(docs) -> str:
    """Concatenate retrieved chunks with source labels."""
    parts = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "")
        label = f"[{src}" + (f", p.{page}]" if page != "" else "]")
        parts.append(f"{label}\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# LLM factory
# ─────────────────────────────────────────────────────────────────────────────

def _get_llm():
    """Return a LangChain-compatible LLM based on cfg.llm_provider."""
    if cfg.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.gemini_api_key,
            temperature=0.2,
        )
    elif cfg.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            temperature=0.2,
        )
    else:
        raise ValueError(f"Unknown LLM provider: {cfg.llm_provider}. "
                         "Set LLM_PROVIDER=gemini or openai in .env")


# ─────────────────────────────────────────────────────────────────────────────
# Chain builder
# ─────────────────────────────────────────────────────────────────────────────

def build_qa_chain(
    k: int = None,
    hybrid: bool = True,
    filter_source: Optional[str] = None,
    filter_topic: Optional[str] = None,
):
    """
    Build and return a LangChain RAG chain.

    Returns a callable: chain.invoke({"question": "..."})
    which returns {"answer": str, "sources": List[Document]}
    """
    k = k or cfg.retrieval_k

    retriever = build_retriever(
        k=k, hybrid=hybrid,
        filter_source=filter_source,
        filter_topic=filter_topic,
    )
    llm = _get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])

    # Store retrieved docs alongside the answer
    def retrieve_and_store(inputs):
        docs = retriever.invoke(inputs["question"])
        inputs["docs"] = docs
        inputs["context"] = _format_docs(docs)
        return inputs

    chain = (
        RunnableLambda(retrieve_and_store)
        | RunnablePassthrough.assign(
            answer=(
                prompt
                | llm
                | StrOutputParser()
            )
        )
    )

    return chain


def ask(
    question: str,
    k: int = None,
    hybrid: bool = True,
    filter_source: Optional[str] = None,
    filter_topic: Optional[str] = None,
) -> dict:
    """
    Convenience wrapper — ask a single question and get answer + sources.

    Returns:
        {
          "question": str,
          "answer":   str,
          "sources":  List[Document],
        }
    """
    chain = build_qa_chain(k=k, hybrid=hybrid,
                           filter_source=filter_source,
                           filter_topic=filter_topic)
    result = chain.invoke({"question": question})
    return {
        "question": question,
        "answer": result["answer"],
        "sources": result.get("docs", []),
    }
