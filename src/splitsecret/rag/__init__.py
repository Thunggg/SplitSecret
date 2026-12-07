"""RAG retriever and embedding providers (FAISS + Bedrock / SentenceTransformers)."""

from splitsecret.rag.retriever import (
    BaseEmbeddingProvider,
    BedrockEmbeddingProvider,
    DocumentChunk,
    FAISSRetriever,
    HashEmbeddingProvider,
    HybridEmbeddingProvider,
    RetrievalResult,
    SentenceTransformerEmbeddingProvider,
    attribute_subjects,
    chunk_text,
)

__all__ = [
    "BaseEmbeddingProvider",
    "BedrockEmbeddingProvider",
    "DocumentChunk",
    "FAISSRetriever",
    "HashEmbeddingProvider",
    "HybridEmbeddingProvider",
    "RetrievalResult",
    "SentenceTransformerEmbeddingProvider",
    "attribute_subjects",
    "chunk_text",
]
