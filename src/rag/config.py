"""Configuration for Hybrid RAG system."""

from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Paths
PDF_PATH = BASE_DIR / "docs" / "penguin.pdf"
VECTOR_DB_PATH = BASE_DIR / "LocalVector"
DATASET_PATH = BASE_DIR / "evaluation_dataset.jsonl"
RAW_RESULTS_PATH = BASE_DIR / "rag_raw_results.jsonl"
OUTPUT_CSV_PATH = BASE_DIR / "ragas_evaluation_results.csv"

# Cache paths
EVALUATION_CACHE_PATH = BASE_DIR / "evaluation_cache.db"
GENERATION_CACHE_PATH = BASE_DIR / "generation_cache.db"
QA_CACHE_PATH = BASE_DIR / "qa_cache.db"

# RAG configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
TOP_K = 5
RRF_K = 60  # Reciprocal Rank Fusion parameter

# Version tracking
EVALUATION_VERSION = "rag_eval_v1"