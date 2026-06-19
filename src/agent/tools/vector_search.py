"""
MediGuard AI — Vector Search Tool
===================================
Semantic retrieval from indexed medical PDFs using Qdrant + SentenceTransformers.

Pipeline:
  PDF File → Text Extraction (PyMuPDF) → Text Cleaning → Intelligent Chunking
  → Batch Embedding (SentenceTransformers) → Qdrant Upsert → Persisted Collection

Query Pipeline:
  User Query → Query Embedding → Qdrant ANN Search → Score Filtering
  → Deduplication → Source Diversity Ranking → EvidenceItem List → ToolResult

Key Design Decisions:
  - EmbeddingModel is a cached singleton (model loaded once per process)
  - Qdrant runs in local persistent mode by default (no Docker required)
  - Chunking is paragraph-aware then sentence-boundary fallback
  - Deduplication prevents near-duplicate chunks from flooding evidence
  - Source diversity ranking ensures evidence comes from multiple documents

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from src.agent.config import get_config
from src.agent.models import EvidenceItem, ToolName, ToolResult

# ---------------------------------------------------------------------------
# Lazy imports — these are heavy; import only when needed
# ---------------------------------------------------------------------------

def _import_qdrant():
    """Import Qdrant client components lazily."""
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import (
            Distance,
            FieldCondition,
            Filter,
            MatchValue,
            PayloadSchemaType,
            PointStruct,
            ScoredPoint,
            VectorParams,
        )
        return QdrantClient, Distance, FieldCondition, Filter, MatchValue, PayloadSchemaType, PointStruct, ScoredPoint, VectorParams
    except ImportError as exc:
        raise ImportError(
            "qdrant-client is not installed. Run: pip install qdrant-client"
        ) from exc


def _import_sentence_transformers():
    """Import SentenceTransformers lazily."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is not installed. Run: pip install sentence-transformers"
        ) from exc


def _import_pymupdf():
    """Import PyMuPDF (fitz) lazily."""
    try:
        import fitz  # PyMuPDF
        return fitz
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF is not installed. Run: pip install pymupdf"
        ) from exc


# ===========================================================================
# DATA STRUCTURES
# ===========================================================================

@dataclass
class TextChunk:
    """
    A single text segment produced by the PDF chunking pipeline.

    This is an internal model used during ingestion. After embedding,
    it becomes a Qdrant PointStruct (payload + vector).
    """
    content: str                          # Cleaned text content
    source: str                           # Source filename (e.g., "ESC_HF_2021.pdf")
    source_path: str                      # Absolute path to source file
    page_number: int                      # 1-indexed page number in source PDF
    chunk_index: int                      # Sequential index within the document
    total_chunks_in_doc: int = 0          # Set after all chunks are extracted
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.content)

    @property
    def word_count(self) -> int:
        return len(self.content.split())

    def stable_id(self) -> str:
        """
        Deterministic chunk ID based on content hash.
        Prevents duplicate upserts when re-indexing the same file.
        """
        h = hashlib.sha256(f"{self.source}::{self.chunk_index}::{self.content[:64]}".encode()).hexdigest()
        return h[:32]


@dataclass
class IngestionResult:
    """Result of indexing a single PDF document."""
    source_path: str
    source_name: str
    chunks_indexed: int
    chunks_skipped: int
    pages_processed: int
    latency_ms: float
    success: bool
    error: str | None = None


# ===========================================================================
# PDF PROCESSOR — Text extraction and intelligent chunking
# ===========================================================================

class PDFProcessor:
    """
    Extracts and chunks text from PDF files for vector indexing.

    Chunking Strategy (in priority order):
    1. Paragraph-aware splitting — preserves semantic units (double newline boundaries)
    2. Sentence-boundary fallback — for very long paragraphs (regex sentence split)
    3. Hard character split — last resort for paragraphs with no punctuation
    4. Overlap stitching — last N chars of previous chunk prepended to next chunk

    Clinical PDFs have specific structure (headings, numbered lists, references)
    that the cleaner handles before chunking.
    """

    # Regex patterns for text cleaning and splitting
    _MULTI_NEWLINE_RE = re.compile(r'\n{3,}')
    _MULTI_SPACE_RE   = re.compile(r' {2,}')
    _HYPHEN_BREAK_RE  = re.compile(r'-\n([a-z])')          # Fix hyphenated line breaks
    _HEADER_NUM_RE    = re.compile(r'^\d+\.\d*\s+', re.M)  # "3.1 Section heading"
    _PAGE_NUM_RE      = re.compile(r'^\s*\d+\s*$', re.M)   # Standalone page numbers
    _REF_SECTION_RE   = re.compile(
        r'\n(References|Bibliography|Acknowledgements|Funding|Disclosures)\n.*',
        re.DOTALL | re.IGNORECASE,
    )
    _SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

    def __init__(self) -> None:
        cfg = get_config()
        self._chunk_size: int    = cfg.pdf.chunk_size
        self._chunk_overlap: int = cfg.pdf.chunk_overlap
        self._min_length: int    = cfg.pdf.min_chunk_length

    def extract_chunks(self, pdf_path: Path) -> list[TextChunk]:
        """
        Full pipeline: open PDF → extract text per page → clean → chunk.

        Args:
            pdf_path: Absolute path to the PDF file.

        Returns:
            Ordered list of TextChunk objects ready for embedding.

        Raises:
            ValueError: If the PDF cannot be opened or contains no text.
            ImportError: If PyMuPDF is not installed.
        """
        fitz = _import_pymupdf()
        source_name = pdf_path.name

        logger.info("PDFProcessor: extracting '{}' ...", source_name)
        chunks: list[TextChunk] = []
        chunk_index = 0

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            raise ValueError(f"Cannot open PDF '{pdf_path}': {exc}") from exc

        total_pages = len(doc)
        logger.debug("PDFProcessor: {} has {} pages", source_name, total_pages)

        for page_num in range(total_pages):
            page = doc[page_num]

            # Extract text with layout preservation
            raw_text = page.get_text("text", sort=True)
            if not raw_text or len(raw_text.strip()) < self._min_length:
                continue

            # Clean page text
            cleaned = self._clean_text(raw_text)
            if len(cleaned) < self._min_length:
                continue

            # Remove reference section from last pages (reduces noise)
            if page_num > total_pages * 0.85:
                cleaned = self._REF_SECTION_RE.sub("", cleaned)

            # Chunk the cleaned page text
            page_chunks = self._chunk_text(
                text=cleaned,
                source_name=source_name,
                source_path=str(pdf_path),
                page_number=page_num + 1,  # 1-indexed
                start_chunk_index=chunk_index,
            )

            chunks.extend(page_chunks)
            chunk_index += len(page_chunks)

        doc.close()

        # Back-fill total_chunks_in_doc once we know the final count
        for chunk in chunks:
            chunk.total_chunks_in_doc = len(chunks)
            chunk.chunk_id = chunk.stable_id()

        logger.info(
            "PDFProcessor: '{}' → {} chunks from {} pages",
            source_name, len(chunks), total_pages,
        )
        return chunks

    def _clean_text(self, raw: str) -> str:
        """
        Remove PDF extraction artifacts and normalize whitespace.

        Handles common medical PDF issues:
        - Hyphenated line breaks (e.g., "treat-\nment" → "treatment")
        - Excessive whitespace from column layouts
        - Standalone page numbers and headers
        - Control characters
        """
        text = raw

        # Fix hyphenated line breaks
        text = self._HYPHEN_BREAK_RE.sub(r'\1', text)

        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Remove standalone page numbers
        text = self._PAGE_NUM_RE.sub('', text)

        # Collapse 3+ consecutive newlines to 2 (paragraph boundary)
        text = self._MULTI_NEWLINE_RE.sub('\n\n', text)

        # Collapse multiple spaces
        text = self._MULTI_SPACE_RE.sub(' ', text)

        # Remove non-printable characters (except newlines and tabs)
        text = ''.join(
            ch if (ch.isprintable() or ch in '\n\t') else ' '
            for ch in text
        )

        return text.strip()

    def _chunk_text(
        self,
        text: str,
        source_name: str,
        source_path: str,
        page_number: int,
        start_chunk_index: int,
    ) -> list[TextChunk]:
        """
        Split a page's cleaned text into overlapping chunks.

        Algorithm:
        1. Split text into paragraphs (double-newline boundaries).
        2. For each paragraph:
           a. If paragraph fits in chunk_size → accumulate into current chunk buffer.
           b. If paragraph is too long → split by sentence boundaries.
           c. When buffer exceeds chunk_size → emit chunk, carry overlap forward.
        3. Emit final buffer chunk if non-empty.

        Overlap implementation: the last `chunk_overlap` characters of the
        previous emitted chunk are prepended to the next chunk's start.
        This preserves context across chunk boundaries.
        """
        paragraphs = [p.strip() for p in re.split(r'\n\n+', text) if p.strip()]
        chunks: list[TextChunk] = []
        buffer: list[str] = []
        buffer_len: int = 0
        overlap_tail: str = ""
        chunk_index = start_chunk_index

        def emit_chunk(parts: list[str], tail: str) -> tuple[TextChunk, str]:
            """Flush the current buffer as a chunk."""
            raw_content = tail + " ".join(parts)
            content = raw_content.strip()
            new_tail = content[-self._chunk_overlap:] if len(content) > self._chunk_overlap else ""
            chunk = TextChunk(
                content=content,
                source=source_name,
                source_path=source_path,
                page_number=page_number,
                chunk_index=chunk_index,
                metadata={
                    "page": page_number,
                    "source_file": source_name,
                },
            )
            return chunk, new_tail

        for paragraph in paragraphs:
            if not paragraph or len(paragraph) < self._min_length:
                continue

            # Long paragraph: split by sentence boundaries first
            if len(paragraph) > self._chunk_size:
                sentences = self._SENTENCE_SPLIT_RE.split(paragraph)
            else:
                sentences = [paragraph]

            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue

                # If sentence itself exceeds chunk_size, do hard character split
                if len(sentence) > self._chunk_size:
                    sub_chunks = [
                        sentence[i:i + self._chunk_size]
                        for i in range(0, len(sentence), self._chunk_size - self._chunk_overlap)
                    ]
                    for sub in sub_chunks:
                        if len(sub) >= self._min_length:
                            chunk = TextChunk(
                                content=(overlap_tail + sub).strip(),
                                source=source_name,
                                source_path=source_path,
                                page_number=page_number,
                                chunk_index=chunk_index,
                                metadata={"page": page_number, "source_file": source_name},
                            )
                            chunks.append(chunk)
                            chunk_index += 1
                            overlap_tail = sub[-self._chunk_overlap:]
                    buffer = []
                    buffer_len = 0
                    continue

                sentence_len = len(sentence) + 1  # +1 for space separator

                if buffer_len + sentence_len > self._chunk_size and buffer:
                    # Emit current buffer
                    emitted_chunk, overlap_tail = emit_chunk(buffer, overlap_tail)
                    if len(emitted_chunk.content) >= self._min_length:
                        chunks.append(emitted_chunk)
                        chunk_index += 1
                    buffer = [sentence]
                    buffer_len = sentence_len
                else:
                    buffer.append(sentence)
                    buffer_len += sentence_len

        # Emit any remaining buffer content
        if buffer and buffer_len >= self._min_length:
            emitted_chunk, _ = emit_chunk(buffer, overlap_tail)
            if len(emitted_chunk.content) >= self._min_length:
                chunks.append(emitted_chunk)

        return chunks


# ===========================================================================
# EMBEDDING MODEL — Singleton with lazy loading and batch processing
# ===========================================================================

class EmbeddingModel:
    """
    SentenceTransformers embedding model with singleton caching.

    The model is expensive to load (~400MB for all-MiniLM-L6-v2).
    Loading once and caching the instance prevents repeated disk I/O
    and GPU initialization overhead in the Streamlit session.

    Thread safety: SentenceTransformer.encode() is thread-safe for
    inference (no gradient computation, no state mutation).
    """

    _instance: "EmbeddingModel | None" = None

    def __init__(self) -> None:
        cfg = get_config()
        self._model_name: str  = cfg.embedding.model_name
        self._batch_size: int  = cfg.embedding.batch_size
        self._normalize: bool  = cfg.embedding.normalize_embeddings
        self._cache_folder: Path = cfg.embedding.cache_folder
        self._cache_folder.mkdir(parents=True, exist_ok=True)
        self._model = None   # Lazy — loaded on first encode() call

    @classmethod
    def get_instance(cls) -> "EmbeddingModel":
        """Return the singleton EmbeddingModel instance."""
        if cls._instance is None:
            cls._instance = cls()
            logger.debug("EmbeddingModel: singleton created (model not yet loaded)")
        return cls._instance

    def _load_model(self) -> None:
        """Load the SentenceTransformer model from cache or download."""
        if self._model is not None:
            return
        SentenceTransformer = _import_sentence_transformers()
        logger.info("EmbeddingModel: loading '{}' ...", self._model_name)
        t0 = time.perf_counter()
        self._model = SentenceTransformer(
            self._model_name,
            cache_folder=str(self._cache_folder),
        )
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info("EmbeddingModel: model loaded in {:.0f}ms", elapsed)

    @property
    def vector_size(self) -> int:
        """Embedding dimension. Determined from config to avoid model load."""
        return get_config().qdrant.vector_size   # 384 for all-MiniLM-L6-v2

    def encode(
        self,
        texts: list[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode a list of texts into dense embedding vectors.

        Args:
            texts: List of strings to encode.
            show_progress: Whether to display a tqdm progress bar.

        Returns:
            numpy array of shape (len(texts), vector_size), dtype float32.
            Vectors are L2-normalized if cfg.embedding.normalize_embeddings=True.
        """
        self._load_model()

        if not texts:
            return np.empty((0, self.vector_size), dtype=np.float32)

        logger.debug("EmbeddingModel: encoding {} texts in batches of {}", len(texts), self._batch_size)

        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        return embeddings.astype(np.float32)

    def encode_single(self, text: str) -> list[float]:
        """
        Encode a single query string to a Python list of floats.
        Used for query embedding during search (not batch ingestion).
        """
        embedding = self.encode([text])
        return embedding[0].tolist()

    def health_check(self) -> tuple[bool, str]:
        """Verify embedding model is loadable and functional."""
        try:
            self._load_model()
            test_vec = self.encode(["MediGuard AI health check"])
            assert test_vec.shape == (1, self.vector_size)
            return True, f"Model '{self._model_name}' loaded — {self.vector_size}D vectors"
        except Exception as exc:
            return False, str(exc)


# ===========================================================================
# QDRANT MANAGER — Collection lifecycle and search
# ===========================================================================

class QdrantManager:
    """
    Manages the Qdrant vector collection lifecycle.

    Handles:
    - Client creation (local file mode or remote server)
    - Collection creation with correct vector parameters
    - Payload index creation for fast metadata filtering
    - Batch upsert of embedded chunks
    - ANN similarity search with score thresholding
    - Collection stats and health checks
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg = cfg.qdrant
        self._collection = cfg.qdrant.collection_name
        self._client = None  # Lazy

    def _get_client(self):
        """Create or return the cached Qdrant client."""
        if self._client is not None:
            return self._client

        QdrantClient, *_ = _import_qdrant()

        if self._cfg.is_local:
            # Local persistent mode — no Docker required
            self._cfg.local_path.mkdir(parents=True, exist_ok=True)
            logger.info("QdrantManager: local mode → {}", self._cfg.local_path)
            self._client = QdrantClient(path=str(self._cfg.local_path))
        else:
            # Remote server mode
            logger.info("QdrantManager: server mode → {}:{}", self._cfg.host, self._cfg.port)
            self._client = QdrantClient(
                host=self._cfg.host,
                port=self._cfg.port,
                grpc_port=self._cfg.grpc_port,
                prefer_grpc=False,
            )

        return self._client

    def ensure_collection(self) -> bool:
        """
        Create the Qdrant collection if it doesn't already exist.

        Returns:
            True if collection exists or was created.
            False if creation failed.
        """
        try:
            client = self._get_client()
            _, Distance, _, _, _, _, _, _, VectorParams = _import_qdrant()

            collections = [c.name for c in client.get_collections().collections]

            if self._collection not in collections:
                logger.info("QdrantManager: creating collection '{}'", self._collection)
                client.create_collection(
                    collection_name=self._collection,
                    vectors_config=VectorParams(
                        size=self._cfg.vector_size,
                        distance=Distance.COSINE,
                        on_disk=False,  # Keep in memory for speed
                    ),
                )
                logger.info("QdrantManager: collection '{}' created", self._collection)
            else:
                logger.debug("QdrantManager: collection '{}' already exists", self._collection)

            return True

        except Exception as exc:
            logger.error("QdrantManager: ensure_collection failed: {}", exc)
            return False

    def collection_exists(self) -> bool:
        """Check if the collection exists."""
        try:
            client = self._get_client()
            names = [c.name for c in client.get_collections().collections]
            return self._collection in names
        except Exception:
            return False

    def get_point_count(self) -> int:
        """Return the number of indexed vectors in the collection."""
        try:
            if not self.collection_exists():
                return 0
            client = self._get_client()
            info = client.get_collection(self._collection)
            return info.points_count or 0
        except Exception:
            return 0

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: np.ndarray,
    ) -> int:
        """
        Upsert a batch of text chunks with their embeddings into Qdrant.

        Uses deterministic chunk IDs (content hash) to prevent duplicates
        when re-indexing the same PDF. Existing points with the same ID
        are overwritten.

        Args:
            chunks: TextChunk objects (aligned with embeddings rows).
            embeddings: Float32 numpy array of shape (len(chunks), vector_size).

        Returns:
            Number of points successfully upserted.
        """
        if not chunks or len(embeddings) == 0:
            return 0

        _, _, _, _, _, _, PointStruct, _, _ = _import_qdrant()

        client = self._get_client()
        self.ensure_collection()

        points = []
        for chunk, vector in zip(chunks, embeddings):
            # Build a rich payload for retrieval and filtering
            payload = {
                "content":             chunk.content,
                "source":              chunk.source,
                "source_path":         chunk.source_path,
                "page_number":         chunk.page_number,
                "chunk_index":         chunk.chunk_index,
                "total_chunks_in_doc": chunk.total_chunks_in_doc,
                "char_count":          chunk.char_count,
                "word_count":          chunk.word_count,
                **chunk.metadata,
            }
            # Use a UUID derived from the stable chunk ID for Qdrant point ID
            # Qdrant requires UUID or unsigned int as point ID
            point_uuid = str(uuid.UUID(chunk.chunk_id.ljust(32, '0')[:32]))

            points.append(PointStruct(
                id=point_uuid,
                vector=vector.tolist(),
                payload=payload,
            ))

        # Upsert in batches of 100 to avoid large payloads
        BATCH_SIZE = 100
        total_upserted = 0
        for i in range(0, len(points), BATCH_SIZE):
            batch = points[i:i + BATCH_SIZE]
            try:
                client.upsert(
                    collection_name=self._collection,
                    points=batch,
                    wait=True,
                )
                total_upserted += len(batch)
            except Exception as exc:
                logger.error(
                    "QdrantManager: upsert batch {}-{} failed: {}",
                    i, i + len(batch), exc,
                )

        return total_upserted

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        score_threshold: float,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Run approximate nearest-neighbor search against the collection.

        Args:
            query_vector: Dense query embedding as a list of floats.
            top_k: Maximum number of results to return.
            score_threshold: Minimum cosine similarity score [0.0, 1.0].
            source_filter: Optional — filter results to a specific source file.

        Returns:
            List of hit dictionaries with 'score' and 'payload' keys.
        """
        if not self.collection_exists():
            logger.warning("QdrantManager: collection '{}' does not exist — no results", self._collection)
            return []

        _, _, FieldCondition, Filter, MatchValue, _, _, ScoredPoint, _ = _import_qdrant()

        client = self._get_client()

        query_filter = None
        if source_filter:
            query_filter = Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source_filter))]
            )

        try:
            if hasattr(client, "search"):
                results = client.search(
                    collection_name=self._collection,
                    query_vector=query_vector,
                    limit=top_k * 2,  # Over-fetch before dedup and filtering
                    score_threshold=score_threshold,
                    query_filter=query_filter,
                    with_payload=True,
                )
            else:
                # Use query_points compatibility fallback for qdrant-client >= 1.10.0
                query_res = client.query_points(
                    collection_name=self._collection,
                    query=query_vector,
                    limit=top_k * 2,
                    score_threshold=score_threshold,
                    query_filter=query_filter,
                    with_payload=True,
                )
                results = query_res.points

            return [
                {"score": hit.score, "payload": hit.payload, "id": str(hit.id)}
                for hit in results
            ]

        except Exception as exc:
            logger.error("QdrantManager: search failed: {}", exc)
            return []

    def delete_source(self, source_name: str) -> int:
        """
        Delete all vectors from a specific source document.
        Used when re-indexing a PDF that has been updated.

        Returns:
            Number of points deleted.
        """
        if not self.collection_exists():
            return 0

        _, _, FieldCondition, Filter, MatchValue, _, _, _, _ = _import_qdrant()
        client = self._get_client()

        try:
            result = client.delete(
                collection_name=self._collection,
                points_selector=Filter(
                    must=[FieldCondition(key="source", match=MatchValue(value=source_name))]
                ),
                wait=True,
            )
            deleted = result.result if hasattr(result, "result") else 0
            logger.info("QdrantManager: deleted {} points for source '{}'", deleted, source_name)
            return deleted or 0
        except Exception as exc:
            logger.error("QdrantManager: delete_source failed: {}", exc)
            return 0

    def health_check(self) -> tuple[bool, str]:
        """Verify Qdrant connectivity and collection integrity."""
        try:
            client = self._get_client()
            collections = client.get_collections().collections
            names = [c.name for c in collections]

            if self._collection in names:
                count = self.get_point_count()
                return True, f"Collection '{self._collection}' — {count:,} vectors"
            else:
                return True, f"Connected (collection '{self._collection}' not yet created — index PDFs first)"

        except Exception as exc:
            return False, f"Qdrant unreachable: {exc}"


# ===========================================================================
# VECTOR SEARCH TOOL — Main public interface
# ===========================================================================

class VectorSearchTool:
    """
    Full-stack semantic search tool for the MediGuard AI agent.

    Public interface:
        tool = VectorSearchTool()

        # Ingestion (run via retriever.py)
        tool.ingest_pdf(Path("data/medical_pdfs/ESC_HF_2021.pdf"))
        tool.ingest_directory(Path("data/medical_pdfs/"))

        # Retrieval (called by executor.py)
        result = tool.query("heart failure management guidelines HFrEF")
        # Returns: ToolResult with ranked EvidenceItem list

        # Monitoring (called by streamlit_app.py sidebar)
        stats = tool.get_collection_stats()
        ok, msg = tool.health_check()
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg_qdrant  = cfg.qdrant
        self._cfg_agent   = cfg.agent
        self._cfg_perf    = cfg.performance

        self._pdf_processor = PDFProcessor()
        self._embedding     = EmbeddingModel.get_instance()
        self._qdrant        = QdrantManager()

        logger.info("VectorSearchTool: initialized (Qdrant mode={})", cfg.qdrant.mode)

    # -----------------------------------------------------------------------
    # INGESTION PIPELINE
    # -----------------------------------------------------------------------

    def ingest_pdf(self, pdf_path: Path) -> IngestionResult:
        """
        Full ingestion pipeline for a single PDF file.

        Steps:
        1. Extract and chunk text via PDFProcessor
        2. Batch-encode chunks with EmbeddingModel
        3. Upsert encoded vectors into Qdrant

        Args:
            pdf_path: Path to the PDF file to index.

        Returns:
            IngestionResult with chunk counts and latency.
        """
        start_time = time.perf_counter()
        source_name = pdf_path.name

        if not pdf_path.exists():
            return IngestionResult(
                source_path=str(pdf_path),
                source_name=source_name,
                chunks_indexed=0,
                chunks_skipped=0,
                pages_processed=0,
                latency_ms=0.0,
                success=False,
                error=f"File not found: {pdf_path}",
            )

        logger.info("VectorSearchTool: ingesting '{}'", source_name)

        try:
            # Step 1: Extract chunks
            chunks = self._pdf_processor.extract_chunks(pdf_path)

            if not chunks:
                return IngestionResult(
                    source_path=str(pdf_path),
                    source_name=source_name,
                    chunks_indexed=0,
                    chunks_skipped=0,
                    pages_processed=0,
                    latency_ms=(time.perf_counter() - start_time) * 1000,
                    success=False,
                    error="No text chunks extracted — PDF may be scanned/image-only",
                )

            # Step 2: Batch embedding
            texts = [chunk.content for chunk in chunks]
            logger.info("VectorSearchTool: embedding {} chunks for '{}'", len(chunks), source_name)
            embeddings = self._embedding.encode(texts, show_progress=len(chunks) > 50)

            # Step 3: Upsert to Qdrant
            n_upserted = self._qdrant.upsert_chunks(chunks, embeddings)
            n_skipped  = len(chunks) - n_upserted
            pages_processed = len({c.page_number for c in chunks})

            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                "VectorSearchTool: indexed {} chunks ({} skipped) from '{}' in {:.0f}ms",
                n_upserted, n_skipped, source_name, latency_ms,
            )

            return IngestionResult(
                source_path=str(pdf_path),
                source_name=source_name,
                chunks_indexed=n_upserted,
                chunks_skipped=n_skipped,
                pages_processed=pages_processed,
                latency_ms=latency_ms,
                success=True,
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.error("VectorSearchTool: ingestion failed for '{}': {}", source_name, exc)
            return IngestionResult(
                source_path=str(pdf_path),
                source_name=source_name,
                chunks_indexed=0,
                chunks_skipped=0,
                pages_processed=0,
                latency_ms=latency_ms,
                success=False,
                error=str(exc),
            )

    def ingest_directory(self, directory: Path) -> dict[str, IngestionResult]:
        """
        Ingest all PDF files in a directory.

        Processes PDFs alphabetically. Skips non-PDF files.
        Returns a dict mapping filename → IngestionResult.

        Args:
            directory: Path to a directory containing PDF files.

        Returns:
            Dict[filename, IngestionResult] for all PDFs found.
        """
        if not directory.exists():
            logger.warning("VectorSearchTool: directory '{}' does not exist", directory)
            return {}

        pdf_files = sorted(directory.glob("*.pdf"))
        if not pdf_files:
            logger.warning("VectorSearchTool: no PDF files found in '{}'", directory)
            return {}

        logger.info("VectorSearchTool: found {} PDF(s) to ingest", len(pdf_files))
        results: dict[str, IngestionResult] = {}

        for pdf_path in pdf_files:
            result = self.ingest_pdf(pdf_path)
            results[pdf_path.name] = result

        total_chunks = sum(r.chunks_indexed for r in results.values())
        total_success = sum(1 for r in results.values() if r.success)
        logger.info(
            "VectorSearchTool: ingestion complete — {}/{} PDFs succeeded, {} total chunks",
            total_success, len(pdf_files), total_chunks,
        )

        return results

    # -----------------------------------------------------------------------
    # RETRIEVAL PIPELINE
    # -----------------------------------------------------------------------

    def query(self, query: str) -> ToolResult:
        """
        Execute a semantic search query against the indexed medical knowledge base.

        Pipeline:
        1. Embed the query string
        2. Run ANN search in Qdrant
        3. Filter by score threshold
        4. Deduplicate near-identical results
        5. Apply source diversity ranking
        6. Convert to EvidenceItem objects
        7. Return as ToolResult

        Args:
            query: The (rewritten) medical query from the router.

        Returns:
            ToolResult with ranked EvidenceItem list.
        """
        start_time = time.perf_counter()
        logger.info("VectorSearchTool: querying — {!r}", query[:80])

        try:
            # Step 1: Embed the query
            query_vector = self._embedding.encode_single(query)

            # Step 2: Search Qdrant
            raw_hits = self._qdrant.search(
                query_vector=query_vector,
                top_k=self._cfg_qdrant.top_k,
                score_threshold=self._cfg_qdrant.score_threshold,
            )

            if not raw_hits:
                latency_ms = (time.perf_counter() - start_time) * 1000
                logger.info("VectorSearchTool: no results above threshold {}", self._cfg_qdrant.score_threshold)
                return ToolResult(
                    tool_name=ToolName.VECTOR_SEARCH,
                    success=True,
                    evidence_items=[],
                    latency_ms=latency_ms,
                    query_used=query,
                    raw_count=0,
                    metadata={"reason": "no_results_above_threshold"},
                )

            raw_count = len(raw_hits)

            # Step 3: Deduplicate
            deduplicated = self._deduplicate(raw_hits)

            # Step 4: Source diversity ranking
            ranked = self._diversity_rank(deduplicated, top_k=self._cfg_qdrant.top_k)

            # Step 5: Convert to EvidenceItem objects
            evidence_items = [
                self._hit_to_evidence(hit, query) for hit in ranked
            ]

            # Step 6: Final sort by relevance_score
            evidence_items.sort(key=lambda x: x.relevance_score, reverse=True)

            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                "VectorSearchTool: {} results → {} after dedup/rank in {:.1f}ms",
                raw_count, len(evidence_items), latency_ms,
            )

            return ToolResult(
                tool_name=ToolName.VECTOR_SEARCH,
                success=True,
                evidence_items=evidence_items,
                latency_ms=latency_ms,
                query_used=query,
                raw_count=raw_count,
                metadata={
                    "collection":      self._cfg_qdrant.collection_name,
                    "score_threshold": self._cfg_qdrant.score_threshold,
                    "raw_hits":        raw_count,
                    "after_dedup":     len(deduplicated),
                },
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.error("VectorSearchTool: query failed: {} — query: {!r}", exc, query[:80])
            return ToolResult(
                tool_name=ToolName.VECTOR_SEARCH,
                success=False,
                evidence_items=[],
                error_message=str(exc),
                error_type=type(exc).__name__,
                latency_ms=latency_ms,
                query_used=query,
            )

    # -----------------------------------------------------------------------
    # RANKING AND DEDUPLICATION
    # -----------------------------------------------------------------------

    def _deduplicate(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Remove near-duplicate results using content-based fingerprinting.

        Two results are considered duplicates if:
        - They come from the same source AND are adjacent chunks (|chunk_index_diff| <= 1)
        - OR their content overlap (first 120 chars) is identical

        Keeps the higher-scored result when a duplicate pair is found.

        Args:
            hits: Qdrant search hits (with score and payload), sorted by score.

        Returns:
            Deduplicated list, preserving score-descending order.
        """
        threshold = self._cfg_perf.duplicate_similarity_threshold
        seen_fingerprints: set[str] = set()
        seen_source_chunks: set[tuple[str, int]] = set()
        unique: list[dict[str, Any]] = []

        for hit in hits:
            payload = hit.get("payload", {})
            content  = payload.get("content", "")
            source   = payload.get("source", "")
            chunk_idx = payload.get("chunk_index", -1)

            # Fingerprint: first 120 characters of content (fast hash)
            fingerprint = content[:120].strip().lower()
            fp_hash = hashlib.md5(fingerprint.encode()).hexdigest()

            # Check for adjacent-chunk duplicate (overlapping chunks from same doc)
            is_adjacent = (
                (source, chunk_idx - 1) in seen_source_chunks
                or (source, chunk_idx + 1) in seen_source_chunks
            )

            if fp_hash in seen_fingerprints or is_adjacent:
                logger.debug(
                    "VectorSearchTool: dedup — skipping chunk {} from '{}'",
                    chunk_idx, source,
                )
                continue

            seen_fingerprints.add(fp_hash)
            seen_source_chunks.add((source, chunk_idx))
            unique.append(hit)

        return unique

    def _diversity_rank(
        self,
        hits: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """
        Re-rank results to promote source diversity.

        Algorithm:
        - Track how many results have been selected from each source.
        - Apply a diminishing penalty for each additional result from the same source:
          penalty = 0.05 × (count_from_same_source)
        - Re-sort by adjusted score after penalty.
        - Return top_k results.

        This ensures that when 10 chunks from the same PDF all score high,
        the generator still receives evidence from multiple documents
        rather than 10 variations of the same text.

        Args:
            hits: Deduplicated hits sorted by raw Qdrant score.
            top_k: Maximum results to return.

        Returns:
            Diversity-ranked and capped list of hits.
        """
        source_counts: dict[str, int] = {}
        scored_hits: list[tuple[float, dict[str, Any]]] = []

        for hit in hits:
            source = hit.get("payload", {}).get("source", "unknown")
            count  = source_counts.get(source, 0)
            raw_score = hit.get("score", 0.0)

            # Diminishing return penalty for repeated source
            diversity_penalty = 0.05 * count
            adjusted_score = max(0.0, raw_score - diversity_penalty)

            scored_hits.append((adjusted_score, hit))
            source_counts[source] = count + 1

        # Sort by adjusted score descending
        scored_hits.sort(key=lambda x: x[0], reverse=True)

        # Re-attach adjusted scores to hits
        result = []
        for adj_score, hit in scored_hits[:top_k]:
            hit_copy = dict(hit)
            hit_copy["adjusted_score"] = adj_score
            result.append(hit_copy)

        return result

    # -----------------------------------------------------------------------
    # EVIDENCE ITEM CONVERSION
    # -----------------------------------------------------------------------

    def _hit_to_evidence(
        self,
        hit: dict[str, Any],
        query: str,
    ) -> EvidenceItem:
        """
        Convert a Qdrant search hit to an EvidenceItem for the agent pipeline.

        The relevance score uses the adjusted score (after diversity penalty)
        if available, otherwise falls back to the raw Qdrant cosine score.

        Args:
            hit: Qdrant hit dict with 'score', 'adjusted_score', and 'payload'.
            query: The original query string (used for metadata logging).

        Returns:
            EvidenceItem with all fields populated.
        """
        payload     = hit.get("payload", {})
        raw_score   = hit.get("score", 0.0)
        adj_score   = hit.get("adjusted_score", raw_score)
        content     = payload.get("content", "")
        source      = payload.get("source", "unknown_source.pdf")
        source_path = payload.get("source_path", "")
        page_num    = payload.get("page_number", None)
        chunk_idx   = payload.get("chunk_index", 0)
        chunk_id    = hit.get("id", str(uuid.uuid4()))

        # Build a clean display source label
        source_label = (
            f"{source} (p.{page_num})"
            if page_num is not None
            else source
        )

        return EvidenceItem(
            content=content,
            source=source_label,
            tool_name=ToolName.VECTOR_SEARCH,
            relevance_score=round(float(adj_score), 4),
            chunk_id=chunk_id,
            page_number=page_num,
            metadata={
                "raw_qdrant_score":  round(float(raw_score), 4),
                "adjusted_score":    round(float(adj_score), 4),
                "chunk_index":       chunk_idx,
                "source_file":       source,
                "source_path":       source_path,
                "word_count":        payload.get("word_count", 0),
                "collection":        self._cfg_qdrant.collection_name,
            },
        )

    # -----------------------------------------------------------------------
    # MONITORING AND HEALTH
    # -----------------------------------------------------------------------

    def get_collection_stats(self) -> dict[str, Any]:
        """
        Return collection statistics for the sidebar Knowledge Base panel.

        Returns:
            Dict with vector_count, collection_name, status.
        """
        try:
            vector_count = self._qdrant.get_point_count()
            exists = self._qdrant.collection_exists()
            return {
                "collection_name": self._cfg_qdrant.collection_name,
                "vector_count":    vector_count,
                "collection_exists": exists,
                "embedding_model": self._embedding._model_name,
                "vector_size":     self._cfg_qdrant.vector_size,
                "qdrant_mode":     self._cfg_qdrant.mode,
            }
        except Exception as exc:
            logger.error("VectorSearchTool: get_collection_stats failed: {}", exc)
            return {
                "collection_name": self._cfg_qdrant.collection_name,
                "vector_count":    0,
                "collection_exists": False,
                "error": str(exc),
            }

    def health_check(self) -> tuple[bool, str]:
        """
        Verify Qdrant connectivity and embedding model availability.
        Used by the startup health check and sidebar Tool Status panel.

        Returns:
            (is_healthy: bool, detail_message: str)
        """
        # Check Qdrant
        qdrant_ok, qdrant_msg = self._qdrant.health_check()
        if not qdrant_ok:
            return False, f"Qdrant: {qdrant_msg}"

        # Check embedding model (lazy load — quick structural check)
        embed_ok, embed_msg = self._embedding.health_check()
        if not embed_ok:
            return False, f"Embedding model: {embed_msg}"

        return True, f"Qdrant: {qdrant_msg} | Embedding: {embed_msg}"

    def is_indexed(self) -> bool:
        """Return True if the collection exists and has at least one vector."""
        return self._qdrant.get_point_count() > 0


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_vector_search_instance: VectorSearchTool | None = None


def get_vector_search_tool() -> VectorSearchTool:
    """
    Return the module-level VectorSearchTool singleton.
    Constructs the tool on first call (lazy initialization).
    """
    global _vector_search_instance
    if _vector_search_instance is None:
        _vector_search_instance = VectorSearchTool()
    return _vector_search_instance


# ===========================================================================
# STANDALONE EXECUTION — ingestion test and health check
# ===========================================================================

if __name__ == "__main__":
    import sys

    print("=" * 65)
    print("MediGuard AI — Vector Search Tool Standalone Test")
    print("=" * 65)

    tool = VectorSearchTool()

    # 1. Health check (pre-ingestion)
    ok, msg = tool.health_check()
    status = "✅" if ok else "❌"
    print(f"\n{status} Health check: {msg}")

    # 2. Collection stats
    stats = tool.get_collection_stats()
    print(f"\n📊 Collection stats:")
    for k, v in stats.items():
        print(f"   {k}: {v}")

    # 3. Check for PDFs to ingest
    from pathlib import Path
    cfg = get_config()
    pdf_dir = cfg.pdf.source_dir

    pdf_files = list(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    print(f"\n📂 PDF directory: {pdf_dir}")
    print(f"   Found {len(pdf_files)} PDF file(s)")

    if pdf_files:
        print(f"\n🔄 Ingesting {len(pdf_files)} PDF(s)...")
        results = tool.ingest_directory(pdf_dir)
        for fname, result in results.items():
            status_icon = "✅" if result.success else "❌"
            print(
                f"   {status_icon} {fname}: "
                f"{result.chunks_indexed} chunks from "
                f"{result.pages_processed} pages "
                f"({result.latency_ms:.0f}ms)"
            )
            if result.error:
                print(f"      Error: {result.error}")

        # 4. Test query
        test_queries = [
            "heart failure treatment guidelines HFrEF ejection fraction",
            "diabetes mellitus type 2 management metformin first line",
            "hypertension treatment ACE inhibitor antihypertensive",
            "CKD chronic kidney disease drug dosing renal impairment",
        ]

        print(f"\n🔍 Running {len(test_queries)} test queries...")
        for query in test_queries:
            result = tool.query(query)
            icon = "✅" if result.success else "❌"
            print(f"\n   {icon} Query: {query[:55]}...")
            print(f"      Results: {result.evidence_count} | Latency: {result.latency_ms:.1f}ms")
            if result.evidence_items:
                top = result.evidence_items[0]
                print(f"      Top: {top.source_display} (score={top.relevance_score:.3f})")
                print(f"      Snippet: {top.snippet[:90]}...")
    else:
        print("\n⚠️  No PDFs found — run the PDF download script first:")
        print("   python scripts/download_medical_pdfs.py")
        print("\n   Testing query against empty collection...")
        result = tool.query("heart failure treatment guidelines")
        print(f"   Result: {result.evidence_count} items (expected 0 — collection empty)")

    # 5. Post-ingest stats
    print(f"\n📊 Final collection stats:")
    stats = tool.get_collection_stats()
    for k, v in stats.items():
        print(f"   {k}: {v}")

    print("\n✅ Vector Search Tool test complete")
