"""CLI for Hybrid RAG."""

import argparse
import sys
from pathlib import Path

from .config import PDF_PATH, VECTOR_DB_PATH, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, RRF_K
from .ingest import initialize_ingestion_pipeline
from .generation import generate_answer, build_prompt, format_context
from .retrieval import RetrieverManager
from API_set import API_KEYS, invoke_with_fallback
from cache_manager import SQLiteCache, create_fingerprint


def cmd_ingest(args):
    """Handle 'rag ingest' command."""
    pdf_path = PDF_PATH
    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print(f"Error: PDF not found: {pdf_path}")
            return 1

    print("Building knowledge base...")
    vector_retriever, bm25_retriever, chunks = initialize_ingestion_pipeline(pdf_path)

    print(f"\nKnowledge base ready with {len(chunks)} chunks.")
    return 0


def cmd_ask(args):
    """Handle 'rag ask' command."""
    if not args.question:
        print("Error: Please provide a question with -q/--question")
        return 1

    question = args.question
    print(f"\nQuestion: {question}")

    # Initialize retrievers
    vector_retriever, bm25_retriever, chunks = initialize_ingestion_pipeline()
    retriever = RetrieverManager(vector_retriever, bm25_retriever, RRF_K)

    # Vector-only search
    print("\n--- Vector RAG ---")
    vector_docs = retriever.vector_only(question, TOP_K)
    vector_result = generate_answer(question, vector_docs, invoke_with_fallback)
    print(f"Answer: {vector_result['answer']}")

    # Hybrid search
    print("\n--- Hybrid RAG ---")
    hybrid_docs = retriever.hybrid(question, TOP_K)
    hybrid_result = generate_answer(question, hybrid_docs, invoke_with_fallback)
    print(f"Answer: {hybrid_result['answer']}")

    return 0


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="rag",
        description="Hybrid RAG CLI - Ask questions over PDFs with citation-backed answers"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Build knowledge base from PDFs"
    )
    ingest_parser.add_argument(
        "-p", "--pdf",
        help="Path to PDF file (default: docs/penguin.pdf)"
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    # Ask command
    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a question over the knowledge base"
    )
    ask_parser.add_argument(
        "-q", "--question",
        help="Question to ask"
    )
    ask_parser.set_defaults(func=cmd_ask)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())