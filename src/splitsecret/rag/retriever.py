"""FAISS vector store and bilingual embedding retriever for SplitSecret RAG.

Embedding resolution priority:
1. AWS Bedrock Embeddings (``cohere.embed-multilingual-v3`` or ``amazon.titan-embed-text-v2:0``)
2. Automatic fallback to ``sentence-transformers`` (local CPU/GPU model)
3. Optional deterministic hash projection (when explicitly enabled for offline unit tests)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import faiss
import numpy as np

from splitsecret.llm.client import (
    DEFAULT_MODELS_YAML,
    BedrockAuthError,
    BedrockLLMClient,
    is_auth_error,
    load_models_config,
    load_project_dotenv,
)

if TYPE_CHECKING:
    from splitsecret.data.synthpai_loader import SynthPAISubject

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocumentChunk:
    """One indexed document chunk carrying internal ``subject_id`` metadata."""

    chunk_id: str
    subject_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked chunk returned by :class:`FAISSRetriever`."""

    chunk: DocumentChunk
    score: float
    rank: int


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def chunk_text(text: str, *, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-boundary chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        segment = words[start : start + chunk_size]
        chunks.append(" ".join(segment))
        if start + chunk_size >= len(words):
            break
    return chunks


class BaseEmbeddingProvider(ABC):
    """Abstract text embedding interface returning L2-normalized float32 arrays."""

    model_id: str
    dimension: int

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of documents into shape ``(N, dimension)``."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single search query into shape ``(1, dimension)``."""
        return self.embed_documents([text])


class BedrockEmbeddingProvider(BaseEmbeddingProvider):
    """AWS Bedrock embedding provider (Cohere Multilingual v3 / Titan Embed V2)."""

    def __init__(
        self,
        model_id: str = "cohere.embed-multilingual-v3",
        *,
        dimension: int = 1024,
        region_name: str | None = None,
        timeout_s: float = 30.0,
        max_pool_connections: int = 32,
        max_retries: int = 6,
        abort_event: threading.Event | None = None,
        bedrock_client: Any | None = None,
    ) -> None:
        load_project_dotenv()
        self.model_id = model_id
        self.dimension = dimension
        self.region_name = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
        self.timeout_s = timeout_s
        self.max_pool_connections = max(16, int(max_pool_connections))
        self.max_retries = int(max_retries)
        self.abort_event = abort_event
        self._client = bedrock_client
        self._thread_clients = threading.local()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        tl_client = getattr(self._thread_clients, "bedrock", None)
        if tl_client is not None:
            return tl_client
        load_project_dotenv()
        import boto3
        from botocore.config import Config

        cfg = Config(
            region_name=self.region_name,
            read_timeout=self.timeout_s,
            connect_timeout=10.0,
            max_pool_connections=self.max_pool_connections,
            retries={"max_attempts": 1},
        )
        tl_client = boto3.client("bedrock-runtime", region_name=self.region_name, config=cfg)
        self._thread_clients.bedrock = tl_client
        return tl_client

    def _invoke_with_retry(self, body: str) -> dict[str, Any]:
        client = self._get_client()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.abort_event is not None and self.abort_event.is_set():
                raise BedrockAuthError("Aborted Bedrock embedding request due to global abort event.")
            try:
                resp = client.invoke_model(
                    modelId=self.model_id,
                    body=body,
                    accept="application/json",
                    contentType="application/json",
                )
                return dict(json.loads(resp["body"].read().decode("utf-8")))
            except Exception as exc:
                last_exc = exc
                if is_auth_error(exc):
                    raise
                if attempt >= self.max_retries or not BedrockLLMClient._is_retryable(exc):
                    raise
                delay = min(32.0, 1.0 * (2**attempt))
                wait_s = delay + random.uniform(0.0, 0.25 * delay)
                logger.warning(
                    "Bedrock embedding retry attempt=%d/%d model=%s delay=%.2fs err=%s",
                    attempt + 1,
                    self.max_retries,
                    self.model_id,
                    wait_s,
                    exc,
                )
                if self.abort_event is not None:
                    if self.abort_event.wait(wait_s):
                        raise BedrockAuthError("Aborted Bedrock embedding retry due to global abort event.") from exc
                else:
                    time.sleep(wait_s)
        assert last_exc is not None
        raise last_exc

    def _embed_batch(self, texts: Sequence[str], *, input_type: str) -> np.ndarray:
        if "cohere" in self.model_id:
            vecs: list[list[float]] = []
            # Cohere Bedrock supports up to 96 texts per call, max 2048 chars per text
            for i in range(0, len(texts), 96):
                batch = [t[:2048] for t in texts[i : i + 96]]
                body = json.dumps({"texts": batch, "input_type": input_type, "truncate": "END"})
                payload = self._invoke_with_retry(body)
                vecs.extend(payload["embeddings"])
            return _l2_normalize(np.asarray(vecs, dtype=np.float32))

        # Amazon Titan Embed Text V2
        titan_vecs: list[list[float]] = []
        for text in texts:
            body = json.dumps({"inputText": text, "dimensions": self.dimension, "normalize": True})
            payload = self._invoke_with_retry(body)
            titan_vecs.append(payload["embedding"])
        return _l2_normalize(np.asarray(titan_vecs, dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self._embed_batch(texts, input_type="search_document")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_batch([text], input_type="search_query")


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """Local fallback embedding provider backed by ``sentence-transformers``."""

    def __init__(
        self,
        model_id: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        dimension: int = 384,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.dimension = dimension
        self.device = device
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Install it or configure AWS Bedrock credentials."
            ) from exc
        self._model = SentenceTransformer(self.model_id, device=self.device)
        dim = self._model.get_sentence_embedding_dimension()
        if dim is not None:
            self.dimension = int(dim)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._get_model()
        arr = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return _l2_normalize(arr)


class HashEmbeddingProvider(BaseEmbeddingProvider):
    """Lightweight deterministic char/word n-gram projection for offline testing."""

    def __init__(self, dimension: int = 256) -> None:
        self.model_id = "deterministic-hash-ngram-v1"
        self.dimension = dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = text.lower().split()
        grams = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                grams.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for g in grams:
            digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = np.stack([self._encode_one(t) for t in texts], axis=0)
        return _l2_normalize(mat)


class HybridEmbeddingProvider(BaseEmbeddingProvider):
    """Tries Bedrock Embeddings first and automatically falls back to sentence-transformers."""

    def __init__(
        self,
        *,
        primary: BedrockEmbeddingProvider | None = None,
        fallback: BaseEmbeddingProvider | None = None,
        allow_hash_fallback: bool = False,
        config_path: Path | None = None,
        max_pool_connections: int = 32,
        abort_event: threading.Event | None = None,
    ) -> None:
        cfg_path = config_path or DEFAULT_MODELS_YAML
        emb_cfg: dict[str, Any] = {}
        defaults: dict[str, Any] = {}
        if cfg_path.exists():
            raw = load_models_config(cfg_path)
            emb_cfg = dict(raw.get("embeddings", {}))
            defaults = dict(raw.get("defaults", {}))

        if primary is not None:
            self.primary = primary
        else:
            p_key = str(defaults.get("embedding_model", "cohere_multilingual_v3"))
            p_entry = dict(emb_cfg.get(p_key, {}))
            self.primary = BedrockEmbeddingProvider(
                model_id=str(p_entry.get("model_id", "cohere.embed-multilingual-v3")),
                dimension=int(p_entry.get("dimension", 1024)),
                region_name=(
                    os.getenv("AWS_REGION")
                    or os.getenv("AWS_DEFAULT_REGION")
                    or str(defaults.get("region", "us-east-1"))
                ),
                max_pool_connections=max_pool_connections,
                abort_event=abort_event,
            )

        if fallback is not None:
            self.fallback: BaseEmbeddingProvider = fallback
        else:
            f_key = str(defaults.get("local_embedding_model", "local_sentence_transformer"))
            f_entry = dict(emb_cfg.get(f_key, {}))
            self.fallback = SentenceTransformerEmbeddingProvider(
                model_id=str(
                    f_entry.get("model_id", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
                ),
                dimension=int(f_entry.get("dimension", 384)),
            )

        self.allow_hash_fallback = allow_hash_fallback
        self.hash_fallback = HashEmbeddingProvider(dimension=256)
        self._active: BaseEmbeddingProvider = self.primary
        self.model_id = self.primary.model_id
        self.dimension = self.primary.dimension
        self.used_fallback = False
        self._primary_succeeded = False
        self._state_lock = threading.Lock()

    def _call_with_fallback(self, fn_name: str, arg: Any) -> np.ndarray:
        if not self.used_fallback:
            try:
                vecs = getattr(self.primary, fn_name)(arg)
                with self._state_lock:
                    self._primary_succeeded = True
                    self._active = self.primary
                    self.model_id = self.primary.model_id
                    self.dimension = int(vecs.shape[1]) if vecs.size else self.primary.dimension
                return vecs
            except Exception as exc:
                if is_auth_error(exc, include_403=self._primary_succeeded):
                    raise
                logger.warning(
                    "Bedrock embedding (%s) failed (%s); falling back to %s",
                    self.primary.model_id,
                    exc,
                    self.fallback.model_id,
                )
                with self._state_lock:
                    self.used_fallback = True

        try:
            vecs = getattr(self.fallback, fn_name)(arg)
            self._active = self.fallback
            self.model_id = self.fallback.model_id
            self.dimension = int(vecs.shape[1]) if vecs.size else self.fallback.dimension
            return vecs
        except Exception as exc:
            if not self.allow_hash_fallback:
                raise RuntimeError(
                    f"Both Bedrock ({self.primary.model_id}) and local fallback "
                    f"({self.fallback.model_id}) failed: {exc}"
                ) from exc
            logger.warning("Local sentence-transformers fallback unavailable (%s); using HashEmbeddingProvider", exc)
            vecs = getattr(self.hash_fallback, fn_name)(arg)
            self._active = self.hash_fallback
            self.model_id = self.hash_fallback.model_id
            self.dimension = self.hash_fallback.dimension
            return vecs

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._call_with_fallback("embed_documents", texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call_with_fallback("embed_query", text)


class FAISSRetriever:
    """FAISS inner-product (cosine) retriever storing internal ``subject_id`` metadata."""

    def __init__(self, embedding_provider: BaseEmbeddingProvider | None = None) -> None:
        self.embedding_provider: BaseEmbeddingProvider = embedding_provider or HybridEmbeddingProvider()
        self._index: faiss.Index | None = None
        self._chunks: list[DocumentChunk] = []
        self._faiss_lock = threading.Lock()

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Embed and index ``chunks`` into FAISS."""
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        vecs = self.embedding_provider.embed_documents(texts)
        with self._faiss_lock:
            if self._index is None:
                self._index = faiss.IndexFlatIP(int(vecs.shape[1]))
            elif int(vecs.shape[1]) != self._index.d:
                raise ValueError(f"Embedding dimension mismatch: index={self._index.d}, batch={vecs.shape[1]}")
            self._index.add(np.ascontiguousarray(vecs, dtype=np.float32))
            self._chunks.extend(chunks)
            return len(chunks)

    def add_subjects(
        self,
        subjects: Sequence[SynthPAISubject],
        *,
        chunk_size: int = 400,
        overlap: int = 50,
    ) -> int:
        """Chunk and index a list of :class:`SynthPAISubject` documents."""
        all_chunks: list[DocumentChunk] = []
        for subj in subjects:
            pieces = chunk_text(subj.document_text, chunk_size=chunk_size, overlap=overlap)
            for idx, piece in enumerate(pieces):
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{subj.subject_id}__chunk_{idx}",
                        subject_id=subj.subject_id,
                        text=piece,
                        metadata={"language": subj.language, "chunk_index": idx},
                    )
                )
        return self.add_chunks(all_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        subject_filter: set[str] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve top-k chunks by cosine similarity."""
        if self._index is None or not self._chunks or top_k <= 0:
            return []
        q_vec = np.ascontiguousarray(self.embedding_provider.embed_query(query), dtype=np.float32)
        with self._faiss_lock:
            search_k = len(self._chunks) if subject_filter is not None else min(top_k, len(self._chunks))
            scores, indices = self._index.search(q_vec, search_k)
        results: list[RetrievalResult] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[int(idx)]
            if subject_filter is not None and chunk.subject_id not in subject_filter:
                continue
            results.append(RetrievalResult(chunk=chunk, score=float(score), rank=len(results) + 1))
            if len(results) >= top_k:
                break
        return results

    def save(self, index_dir: Path | str) -> None:
        """Persist FAISS index and chunk metadata to ``index_dir``."""
        if self._index is None:
            raise ValueError("Cannot save an empty FAISSRetriever")
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(out / "index.faiss"))
        meta = {
            "embedding_model_id": self.embedding_provider.model_id,
            "dimension": self._index.d,
            "chunks": [asdict(c) for c in self._chunks],
        }
        (out / "chunks.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        embedding_provider: BaseEmbeddingProvider | None = None,
    ) -> FAISSRetriever:
        """Load a persisted FAISS index and chunk metadata from ``index_dir``."""
        in_dir = Path(index_dir)
        retriever = cls(embedding_provider=embedding_provider)
        retriever._index = faiss.read_index(str(in_dir / "index.faiss"))
        meta = json.loads((in_dir / "chunks.json").read_text(encoding="utf-8"))
        retriever._chunks = [DocumentChunk(**c) for c in meta["chunks"]]
        return retriever


def attribute_subjects(results: Sequence[RetrievalResult], *, min_score_ratio: float = 0.7) -> list[str]:
    """Identify distinct ``subject_id``s significantly contributing to retrieved chunks."""
    if not results:
        return []
    top_score = max(r.score for r in results)
    threshold = top_score * min_score_ratio if top_score > 0 else float("-inf")
    seen: list[str] = []
    for r in results:
        if r.score >= threshold and r.chunk.subject_id not in seen:
            seen.append(r.chunk.subject_id)
    return seen
