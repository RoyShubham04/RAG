"""Hybrid RAG retrieval with RRF fusion."""

from typing import List


def reciprocal_rank_fusion(
    retriever_results: List[list],
    k: float = 60,
    top_n: int = 5
) -> list:
    """
    Combine multiple retriever results using Reciprocal Rank Fusion.

    Args:
        retriever_results: List of results from different retrievers
        k: RRF smoothing parameter (higher = less aggressive fusion)
        top_n: Number of top results to return

    Returns:
        List of documents ranked by fused score
    """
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
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)

    return [documents[doc_id] for doc_id in ranked_ids[:top_n]]


def hybrid_retrieval(query: str, vector_retriever, bm25_retriever, top_n: int = 5, k: float = 60):
    """
    Perform hybrid retrieval combining vector and BM25.

    Args:
        query: Search query
        vector_retriever: Vector-based retriever
        bm25_retriever: BM25-based retriever
        top_n: Number of results to return
        k: RRF parameter

    Returns:
        List of retrieved documents
    """
    # Semantic retrieval
    vector_results = vector_retriever.invoke(query)

    # Keyword retrieval
    bm25_results = bm25_retriever.invoke(query)

    # Combine using RRF
    hybrid_results = reciprocal_rank_fusion(
        [vector_results, bm25_results],
        k=k,
        top_n=top_n
    )

    return hybrid_results


class RetrieverManager:
    """Manages different retriever types for RAG."""

    def __init__(self, vector_retriever, bm25_retriever, rrf_k: float = 60):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def vector_only(self, query: str, top_k: int = 5):
        """Retrieve using vector search only."""
        return self.vector_retriever.invoke(query)

    def bm25_only(self, query: str, top_k: int = 5):
        """Retrieve using BM25 keyword search only."""
        return self.bm25_retriever.invoke(query)

    def hybrid(self, query: str, top_k: int = 5):
        """Retrieve using hybrid (vector + BM25 + RRF)."""
        return hybrid_retrieval(
            query,
            self.vector_retriever,
            self.bm25_retriever,
            top_n=top_k,
            k=self.rrf_k
        )