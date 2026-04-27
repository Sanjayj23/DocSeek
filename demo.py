"""
demo.py — CLI demo for DocSeek.

Commands:
  python demo.py --ingest                        # index docs in data/
  python demo.py --query "What is X?"           # ask a question
  python demo.py --query "X" --filter_source report.pdf
  python demo.py --query "X" --benchmark        # dense vs hybrid comparison
"""

import argparse
import sys
import time

from dotenv import load_dotenv

load_dotenv()


def cmd_ingest(args):
    from src.ingestion import ingest
    ingest(data_dir=args.data_dir, hybrid=not args.dense_only)


def cmd_query(args):
    from src.qa_chain import ask
    from src.retriever import retrieve_with_scores

    hybrid = not args.dense_only
    mode_label = "Hybrid (dense + BM25)" if hybrid else "Dense-only"

    print(f"\n{'='*60}")
    print(f"  DocSeek Q&A  [{mode_label}]")
    print(f"{'='*60}")
    print(f"  Question: {args.query}\n")

    result = ask(
        question=args.query,
        k=args.k,
        hybrid=hybrid,
        filter_source=args.filter_source or None,
        filter_topic=args.filter_topic or None,
    )

    print("Answer:")
    print("-" * 60)
    print(result["answer"])
    print()

    if result["sources"]:
        print("Sources:")
        seen = set()
        for doc in result["sources"]:
            src = doc.metadata.get("source", "?")
            page = doc.metadata.get("page", "")
            key = (src, page)
            if key not in seen:
                seen.add(key)
                pg = f", page {page}" if page != "" else ""
                print(f"  • {src}{pg}")
    print()


def cmd_benchmark(args):
    """Compare dense vs hybrid retrieval scores for a given query."""
    from src.retriever import retrieve_with_scores

    q = args.query
    k = args.k
    print(f"\n{'='*60}")
    print(f"  Retrieval Benchmark")
    print(f"  Query: {q}")
    print(f"{'='*60}\n")

    # Dense-only
    t0 = time.perf_counter()
    dense_results = retrieve_with_scores(q, k=k, hybrid=False)
    t_dense = time.perf_counter() - t0

    # Hybrid
    t0 = time.perf_counter()
    hybrid_results = retrieve_with_scores(q, k=k, hybrid=True)
    t_hybrid = time.perf_counter() - t0

    print(f"{'─'*28}  Dense-only  {'─'*18}")
    print(f"  Latency: {t_dense*1000:.1f} ms")
    for i, (doc, score) in enumerate(dense_results, 1):
        snippet = doc.page_content[:80].replace("\n", " ")
        print(f"  [{i}] score={score:.4f}  {snippet}…")

    print()
    print(f"{'─'*28}  Hybrid (BM25+Dense)  {'─'*10}")
    print(f"  Latency: {t_hybrid*1000:.1f} ms")
    for i, (doc, score) in enumerate(hybrid_results, 1):
        snippet = doc.page_content[:80].replace("\n", " ")
        print(f"  [{i}] score={score:.4f}  {snippet}…")
    print()


# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="DocSeek — Intelligent Document Q&A powered by Endee"
    )
    parser.add_argument("--ingest", action="store_true",
                        help="Load and index documents into Endee")
    parser.add_argument("--data_dir", default="data",
                        help="Folder containing PDFs / TXTs (with --ingest)")
    parser.add_argument("--query", type=str, default="",
                        help="Ask a question about your documents")
    parser.add_argument("--filter_source", type=str, default="",
                        help="Restrict retrieval to this filename (e.g. report.pdf)")
    parser.add_argument("--filter_topic", type=str, default="",
                        help="Restrict retrieval to this topic tag")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--dense_only", action="store_true",
                        help="Use dense-only mode (disable BM25 hybrid search)")
    parser.add_argument("--benchmark", action="store_true",
                        help="Compare dense vs hybrid retrieval (use with --query)")

    args = parser.parse_args()

    if args.ingest:
        cmd_ingest(args)
    elif args.benchmark and args.query:
        cmd_benchmark(args)
    elif args.query:
        cmd_query(args)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
