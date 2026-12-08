import os
import json
from pathlib import Path
import pandas as pd
import ragas
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from API_set import API_KEYS, invoke_with_fallback, llm_clients
from cache_manager import SQLiteCache, create_fingerprint

# =====================================================
# 2. CONFIGURATION
# =====================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "docs" / "penguin.pdf"

DATASET_PATH = BASE_DIR / "evaluation_dataset.jsonl"

VECTOR_DB_PATH = BASE_DIR / "LocalVector"

# Intermediate raw RAG outputs
RAW_RESULTS_PATH = BASE_DIR / "rag_raw_results.jsonl"

# Final evaluation results
OUTPUT_CSV_PATH = BASE_DIR / "ragas_evaluation_results.csv"

# Evaluation cache
evaluation_cache = SQLiteCache(
    BASE_DIR / "evaluation_cache.db",
    table_name="evaluation_cache"
)

# RAG configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
TOP_K = 5

# Change this if your RAG prompt or configuration changes.
EVALUATION_VERSION = "rag_eval_v1"

#print("Evaluation configuration loaded.")
#print("RAGAS version:", ragas.__version__)


# =====================================================
# 3. LOAD EVALUATION DATASET
# =====================================================

def load_evaluation_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    dataset = []

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            if not record.get("question"):
                raise ValueError(
                    f"Missing question at line {line_number}"
                )

            if not record.get("ground_truth"):
                raise ValueError(
                    f"Missing ground_truth at line {line_number}"
                )

            dataset.append({
                "question": record["question"],
                "ground_truth": record["ground_truth"]
            })

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    print(f"Loaded {len(dataset)} evaluation questions.")

    return dataset


# Load dataset
evaluation_dataset = load_evaluation_dataset()


# =====================================================
# 4. INITIALIZE RAG COMPONENTS
# =====================================================

def initialize_rag_components():

    print("\nInitializing RAG components...")

    # -----------------------------------------------
    # 4.1 Load PDF
    # -----------------------------------------------

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    loader = PyPDFLoader(str(PDF_PATH))
    docs = loader.load()

    print(f"Loaded {len(docs)} PDF pages.")

    # -----------------------------------------------
    # 4.2 Split PDF into chunks
    # -----------------------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    print(f"Created {len(chunks)} chunks.")

    # -----------------------------------------------
    # 4.3 Initialize Gemini embeddings
    # -----------------------------------------------

    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        api_key=API_KEYS[0]
    )

    # -----------------------------------------------
    # 4.4 Initialize ChromaDB
    # -----------------------------------------------

    vectorstore = Chroma(
        persist_directory=str(VECTOR_DB_PATH),
        embedding_function=embedding_model
    )

    if vectorstore._collection.count() == 0:

        print("Creating new vector database...")

        vectorstore.add_documents(chunks)

        print("Embeddings successfully stored!")

    else:

        print("Existing vector database found.")
        print("Skipping embedding generation.")

    print(
        "Total stored chunks:",
        vectorstore._collection.count()
    )

    # -----------------------------------------------
    # 4.5 Create Vector retriever
    # -----------------------------------------------

    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    print("Vector retriever created.")

    # -----------------------------------------------
    # 4.6 Create BM25 retriever
    # -----------------------------------------------

    bm25_retriever = BM25Retriever.from_documents(
        chunks,
        k=TOP_K
    )

    print("BM25 retriever created.")

    return vector_retriever, bm25_retriever


# Initialize once, before evaluating questions
vector_retriever, bm25_retriever = (
    initialize_rag_components()
)

# =====================================================
# 5. RECIPROCAL RANK FUSION (RRF)
# =====================================================

def reciprocal_rank_fusion(
    retriever_results,
    k=60,
    top_n=5
):

    scores = {}
    documents = {}

    for results in retriever_results:

        for rank, doc in enumerate(results, start=1):

            doc_id = (
                doc.page_content,
                tuple(
                    sorted(
                        (key, repr(value))
                        for key, value in doc.metadata.items()
                    )
                )
            )

            documents[doc_id] = doc

            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + 1.0 / (k + rank)
            )

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        documents[doc_id]
        for doc_id in ranked_ids[:top_n]
    ]


# =====================================================
# 6. HYBRID RETRIEVAL
# =====================================================

def hybrid_retrieval(query, top_n=5):

    # Semantic retrieval
    vector_results = vector_retriever.invoke(query)

    # Keyword retrieval
    bm25_results = bm25_retriever.invoke(query)

    # Combine using RRF
    hybrid_results = reciprocal_rank_fusion(
        [vector_results, bm25_results],
        k=60,
        top_n=top_n
    )

    return hybrid_results


# =====================================================
# 7. COMMON ANSWER GENERATION
# =====================================================

def generate_answer(question, retrieved_docs):

    formatted_context = "\n\n".join(
        f"Document {i}:\n{doc.page_content}"
        for i, doc in enumerate(
            retrieved_docs,
            start=1
        )
    )

    prompt = f"""
Answer the question using only the provided context.

If the answer is not available in the context,
say that the information is not available in the PDF.

Context:
{formatted_context}

Question:
{question}

Answer:
"""

    response = invoke_with_fallback(prompt)

    # langchain-google-genai returns a list of content blocks
    # Extract the text from the response
    if isinstance(response.content, list):
        # Find the text block from the list
        for block in response.content:
            if isinstance(block, dict) and block.get("type") == "text":
                return block.get("text", "")
            elif isinstance(block, str):
                return block
        # Fallback: join all text content
        return " ".join(str(block) for block in response.content)
    else:
        return response.content


# =====================================================
# 8. VECTOR RAG FUNCTION
# =====================================================

def vector_rag(question):

    # Retrieve using ChromaDB only
    retrieved_docs = vector_retriever.invoke(question)

    # Generate answer
    answer = generate_answer(
        question,
        retrieved_docs
    )

    return {
        "question": question,
        "answer": answer,
        "contexts": [
            doc.page_content
            for doc in retrieved_docs
        ]
    }


# =====================================================
# 9. HYBRID RAG FUNCTION
# =====================================================

def hybrid_rag(question):

    # Retrieve using BM25 + Vector + RRF
    retrieved_docs = hybrid_retrieval(
        question,
        top_n=TOP_K
    )

    # Generate answer using the same prompt
    answer = generate_answer(
        question,
        retrieved_docs
    )

    return {
        "question": question,
        "answer": answer,
        "contexts": [
            doc.page_content
            for doc in retrieved_docs
        ]
    }

# =====================================================
# 10. GENERATE CACHE KEY
# =====================================================

def generate_evaluation_cache_key(question, system):

    payload = {
        "question": question,
        "system": system,
        "version": EVALUATION_VERSION
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    )

    return create_fingerprint(serialized)


# =====================================================
# 11. RUN RAG WITH CACHE
# =====================================================

def run_rag_with_cache(question, system):

    cache_key = generate_evaluation_cache_key(
        question,
        system
    )

    # Check existing cache
    cached_result = evaluation_cache.get(cache_key)

    if cached_result is not None:

        print(f"Cache HIT: {system}")

        return cached_result

    print(f"Cache MISS: {system} - Generating answer...")

    # Run the selected RAG system
    if system == "vector":

        result = vector_rag(question)

    elif system == "hybrid":

        result = hybrid_rag(question)

    else:

        raise ValueError(
            f"Unknown RAG system: {system}"
        )

    # Save raw result immediately
    evaluation_cache.set(
        cache_key,
        result
    )

    return result


# =====================================================
# 12. EVALUATE BOTH RAG SYSTEMS
# =====================================================

def generate_raw_results(dataset):

    results = []

    total = len(dataset)

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        ground_truth = item["ground_truth"]

        print(f"\nQuestion {index}/{total}")
        print("Question:", question)

        # -------------------------------------------
        # Vector RAG
        # -------------------------------------------

        vector_result = run_rag_with_cache(
            question,
            "vector"
        )

        # -------------------------------------------
        # Hybrid RAG
        # -------------------------------------------

        hybrid_result = run_rag_with_cache(
            question,
            "hybrid"
        )

        # -------------------------------------------
        # Combine results
        # -------------------------------------------

        results.append({

            "question": question,

            "ground_truth": ground_truth,

            "vector_answer": vector_result["answer"],

            "vector_contexts": vector_result["contexts"],

            "hybrid_answer": hybrid_result["answer"],

            "hybrid_contexts": hybrid_result["contexts"]

        })

    return results


# =====================================================
# 13. SAVE RAW RESULTS TO JSONL
# =====================================================

def save_raw_results(results):

    with open(
        RAW_RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nRaw evaluation results saved.")

    print("File:", RAW_RESULTS_PATH)

# =====================================================
# 14. MAIN EXECUTION
# =====================================================

def main():

    print("\nStarting RAG evaluation pipeline...")

    # Generate or reuse cached results
    results = generate_raw_results(
        evaluation_dataset
    )

    # Save all raw results before RAGAS
    save_raw_results(results)

    print("\nRaw generation completed.")

    print(
        "Evaluation cache entries:",
        evaluation_cache.count()
    )


if __name__ == "__main__":
    main()
