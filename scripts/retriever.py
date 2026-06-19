"""
MediGuard AI — Medical PDF Retriever / Ingestion Pipeline
===========================================================
Transforms downloaded medical PDF documents into a searchable Qdrant
vector knowledge base for use by the VectorSearchTool.

Full pipeline for each PDF:
  PDF File
    → TextExtractor   (PyMuPDF — page-level extraction with metadata)
    → TextCleaner     (remove artefacts, normalize whitespace)
    → DocumentChunker (paragraph-aware, configurable size + overlap)
    → EmbeddingBatch  (SentenceTransformers — delegated to VectorSearchTool)
    → QdrantUpsert    (stored via VectorSearchTool's indexed collection)
    → IndexManifest   (incremental tracking — skip already-indexed files)

Incremental indexing strategy:
  Each PDF's SHA-256 checksum is stored in index_manifest.json.
  On subsequent runs, a file is skipped if its checksum matches.
  Use --reindex to force a full rebuild.

Usage:
  python scripts/retriever.py                      # Ingest all new PDFs
  python scripts/retriever.py --reindex             # Full rebuild
  python scripts/retriever.py --category diabetes   # One category
  python scripts/retriever.py --file JNC7.pdf       # One file
  python scripts/retriever.py --stats               # Show index stats
  python scripts/retriever.py --health-check        # System check

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from loguru import logger

# ---------------------------------------------------------------------------
# Project root setup — allow imports from src/
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PDF_BASE_DIR      = PROJECT_ROOT / "data" / "medical_pdfs"
DOWNLOAD_MANIFEST = PDF_BASE_DIR / "downloads_manifest.json"
INDEX_MANIFEST    = PROJECT_ROOT / "data" / "qdrant" / "index_manifest.json"


# ===========================================================================
# DATA CLASSES
# ===========================================================================

@dataclass
class PageContent:
    """Text content and metadata extracted from a single PDF page."""
    page_number: int
    text:        str
    char_count:  int


@dataclass
class TextChunk:
    """
    A single indexed chunk produced by DocumentChunker.

    Each chunk has:
    - content:     The cleaned text content for embedding
    - source:      Human-readable source label (title + filename)
    - page_number: The PDF page this chunk originates from
    - chunk_index: Sequential index within the document
    - category:    Clinical category (cardiovascular, diabetes, etc.)
    - metadata:    Additional metadata for Qdrant payload
    """
    content:     str
    source:      str
    page_number: int
    chunk_index: int
    category:    str
    filename:    str
    title:       str
    metadata:    dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return len(self.content.strip()) < 20

    @property
    def word_count(self) -> int:
        return len(self.content.split())


@dataclass
class IngestResult:
    """Result of ingesting a single PDF document."""
    filename:      str
    category:      str
    success:       bool
    chunks_created: int
    vectors_indexed: int
    pages_extracted: int
    latency_ms:    float
    skipped:       bool = False
    skip_reason:   str  = ""
    error:         str  = ""

    @property
    def throughput_chunks_per_sec(self) -> float:
        if self.latency_ms <= 0:
            return 0.0
        return self.chunks_created / (self.latency_ms / 1000)


@dataclass
class IngestStats:
    """Aggregate statistics for a full ingestion run."""
    pdfs_processed:   int = 0
    pdfs_succeeded:   int = 0
    pdfs_skipped:     int = 0
    pdfs_failed:      int = 0
    total_chunks:     int = 0
    total_vectors:    int = 0
    total_pages:      int = 0
    elapsed_seconds:  float = 0.0
    per_category:     dict[str, int] = field(default_factory=dict)
    failures:         list[dict[str, str]] = field(default_factory=list)

    def add_result(self, result: IngestResult) -> None:
        self.pdfs_processed += 1
        if result.skipped:
            self.pdfs_skipped += 1
        elif result.success:
            self.pdfs_succeeded += 1
            self.total_chunks   += result.chunks_created
            self.total_vectors  += result.vectors_indexed
            self.total_pages    += result.pages_extracted
            cat = result.category
            self.per_category[cat] = self.per_category.get(cat, 0) + result.chunks_created
        else:
            self.pdfs_failed += 1
            self.failures.append({"filename": result.filename, "error": result.error[:100]})


# ===========================================================================
# TEXT EXTRACTOR
# ===========================================================================

class TextExtractor:
    """
    Extracts text from PDF files using PyMuPDF (fitz).

    Produces per-page PageContent objects that preserve page numbers
    for downstream metadata attribution (citations show page numbers).

    Handles common PDF issues:
    - Multi-column text via block-based extraction
    - Embedded forms / image-only pages (returns empty text gracefully)
    - Encrypted PDFs (skips with warning)
    """

    def extract(self, pdf_path: Path) -> list[PageContent]:
        """
        Extract text from all pages of a PDF.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of PageContent, one per page.

        Raises:
            ImportError: If PyMuPDF is not installed.
            RuntimeError: If the PDF cannot be opened.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise ImportError(
                "PyMuPDF is required: pip install pymupdf"
            ) from exc

        pages: list[PageContent] = []

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            raise RuntimeError(f"Cannot open PDF {pdf_path.name}: {exc}") from exc

        if doc.is_encrypted:
            logger.warning("TextExtractor: {} is encrypted — skipping", pdf_path.name)
            doc.close()
            return []

        for page_num in range(len(doc)):
            try:
                page = doc[page_num]

                # Prefer text dict extraction for column-aware reading
                # Use "blocks" sort to maintain reading order
                text = page.get_text("text", sort=True)

                if not text.strip():
                    # Fallback: try raw text
                    text = page.get_text()

                pages.append(PageContent(
                    page_number=page_num + 1,  # 1-indexed
                    text=text,
                    char_count=len(text),
                ))
            except Exception as exc:
                logger.debug(
                    "TextExtractor: error on page {} of {}: {}",
                    page_num + 1, pdf_path.name, exc,
                )
                pages.append(PageContent(page_number=page_num + 1, text="", char_count=0))

        doc.close()

        total_chars = sum(p.char_count for p in pages)
        non_empty   = sum(1 for p in pages if p.char_count > 50)
        logger.debug(
            "TextExtractor: {} — {} pages ({} non-empty), {} chars total",
            pdf_path.name, len(pages), non_empty, total_chars,
        )
        return pages

    def compute_checksum(self, pdf_path: Path) -> str:
        """Compute SHA-256 checksum of a PDF file for change detection."""
        h = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()


# ===========================================================================
# TEXT CLEANER
# ===========================================================================

class TextCleaner:
    """
    Cleans raw extracted text from PDFs.

    Medical PDFs commonly contain:
    - Hyphenated line breaks (e.g., "treat-\nment" → "treatment")
    - Running page numbers ("Page 47 of 120", "47")
    - Repeated headers/footers (e.g., "NHLBI — JNC 7" on every page)
    - Excessive whitespace from column extraction artifacts
    - Unicode dashes and special characters from PDF encoding

    The cleaner normalizes all of these without losing clinical content.
    """

    # Patterns that indicate page header/footer lines (to be removed)
    _HEADER_FOOTER_PATTERNS: list[re.Pattern] = [
        re.compile(r'^page\s+\d+\s+of\s+\d+\s*$', re.I | re.M),
        re.compile(r'^\s*\d+\s*$', re.M),                             # Standalone page numbers
        re.compile(r'^[-─═]{5,}\s*$', re.M),                          # Separator lines
        re.compile(r'^\s*(?:continued|cont\.?)\s*$', re.I | re.M),    # "continued" footer
        re.compile(r'^\s*\w+\s+guidelines?\s+\d{4}\s*$', re.I | re.M), # "ESC Guidelines 2021"
    ]

    def clean(self, raw_text: str) -> str:
        """
        Clean raw PDF text for downstream chunking.

        Operations (in order):
        1. Normalize Unicode dashes and quotes
        2. Repair hyphenated line breaks
        3. Remove standalone page numbers and separator lines
        4. Normalize whitespace (collapse multiple blanks)
        5. Strip leading/trailing whitespace from each line

        Args:
            raw_text: Raw text extracted from one or more PDF pages.

        Returns:
            Cleaned text ready for chunking.
        """
        text = raw_text

        # 1. Normalize Unicode typography
        text = text.replace('\u2019', "'").replace('\u2018', "'")  # Curly quotes
        text = text.replace('\u201c', '"').replace('\u201d', '"')  # Curly double quotes
        text = text.replace('\u2013', '-').replace('\u2014', '—')  # En/em dash
        text = text.replace('\u00a0', ' ')                         # Non-breaking space
        text = text.replace('\ufb01', 'fi').replace('\ufb02', 'fl') # Ligatures
        text = text.replace('\u00b5', 'μ')                         # Micro sign

        # 2. Repair hyphenated line breaks ("treat-\nment" → "treatment")
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)

        # 3. Remove header/footer patterns
        for pattern in self._HEADER_FOOTER_PATTERNS:
            text = pattern.sub('', text)

        # 4. Clean up line formatting
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            # Keep empty lines as paragraph separators
            lines.append(stripped)
        text = '\n'.join(lines)

        # 5. Collapse 3+ consecutive blank lines to 2 (paragraph preservation)
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 6. Remove form-feed characters and null bytes
        text = text.replace('\x0c', '\n').replace('\x00', '')

        # 7. Collapse multiple spaces within lines
        text = re.sub(r'[ \t]{2,}', ' ', text)

        return text.strip()

    def clean_pages(self, pages: list[PageContent]) -> list[PageContent]:
        """Clean text for all pages in a document."""
        return [
            PageContent(
                page_number=p.page_number,
                text=self.clean(p.text),
                char_count=len(self.clean(p.text)),
            )
            for p in pages
        ]


# ===========================================================================
# DOCUMENT CHUNKER
# ===========================================================================

class DocumentChunker:
    """
    Splits cleaned text into overlapping chunks for embedding.

    Chunking strategy (priority order):
    1. PARAGRAPH-AWARE: Split on double newlines (\\n\\n) — preserves
       semantic paragraph boundaries. Merge short adjacent paragraphs.
    2. SENTENCE-AWARE FALLBACK: If a paragraph exceeds max_chunk_size,
       split on sentence boundaries (". ", "! ", "? ").
    3. HARD FALLBACK: Character-based split with word boundary respect.

    Overlap:
    The last `overlap` characters of each chunk are prepended to the next.
    This prevents a sentence from being cut in half across a chunk boundary.

    Metadata preservation:
    Each chunk carries the page number of the FIRST page that contributes
    to it. For multi-page spanning chunks, the lower page number is used.
    """

    def __init__(
        self,
        chunk_size:  int = 800,   # Target characters per chunk
        overlap:     int = 150,   # Overlap characters between chunks
        min_length:  int = 60,    # Discard chunks shorter than this
    ) -> None:
        self._chunk_size = chunk_size
        self._overlap    = overlap
        self._min_length = min_length

    def chunk_document(
        self,
        pages: list[PageContent],
        source: str,
        filename: str,
        title: str,
        category: str,
    ) -> list[TextChunk]:
        """
        Convert a multi-page document into indexed TextChunks.

        Pipeline:
        1. Join all page texts, tracking character offsets per page
        2. Split into paragraphs
        3. Group paragraphs into chunks with target size
        4. Apply overlap between adjacent chunks
        5. Map each chunk back to its originating page number
        6. Filter out empty / too-short chunks

        Returns:
            List of TextChunk objects ready for embedding.
        """
        if not pages:
            return []

        # Build page-offset map for page number attribution
        page_texts:   list[str] = [p.text for p in pages]
        page_numbers: list[int] = [p.page_number for p in pages]

        # Produce raw chunks from all pages
        all_chunks: list[TextChunk] = []
        chunk_index = 0

        for page_content in pages:
            if not page_content.text.strip():
                continue

            page_chunks = self._chunk_text(
                text=page_content.text,
                page_number=page_content.page_number,
                source=source,
                filename=filename,
                title=title,
                category=category,
                start_chunk_index=chunk_index,
            )
            all_chunks.extend(page_chunks)
            chunk_index += len(page_chunks)

        # Filter out empty and very short chunks
        valid_chunks = [c for c in all_chunks if len(c.content.strip()) >= self._min_length]

        logger.debug(
            "DocumentChunker: {} → {} raw chunks → {} valid chunks",
            filename, len(all_chunks), len(valid_chunks),
        )
        return valid_chunks

    def _chunk_text(
        self,
        text: str,
        page_number: int,
        source: str,
        filename: str,
        title: str,
        category: str,
        start_chunk_index: int,
    ) -> list[TextChunk]:
        """Split a single page's text into chunks."""
        # Split on paragraph boundaries
        paragraphs = [p.strip() for p in re.split(r'\n\n+', text) if p.strip()]

        if not paragraphs:
            return []

        chunks: list[TextChunk] = []
        current_text = ""
        chunk_idx    = start_chunk_index

        for para in paragraphs:
            # If adding this paragraph would exceed chunk_size, flush current
            if current_text and len(current_text) + len(para) + 2 > self._chunk_size:
                # Flush current chunk
                if len(current_text.strip()) >= self._min_length:
                    chunks.append(TextChunk(
                        content=current_text.strip(),
                        source=source,
                        page_number=page_number,
                        chunk_index=chunk_idx,
                        category=category,
                        filename=filename,
                        title=title,
                        metadata={
                            "year": 0,
                            "chunk_char_count": len(current_text),
                        },
                    ))
                    chunk_idx += 1

                # Start new chunk with overlap from end of previous
                overlap_text = current_text[-self._overlap:] if len(current_text) > self._overlap else current_text
                # Find word boundary in overlap
                space_idx = overlap_text.find(' ')
                if space_idx > 0:
                    overlap_text = overlap_text[space_idx:].strip()
                current_text = overlap_text + " " + para if overlap_text else para
            else:
                # Accumulate paragraph
                current_text = (current_text + "\n\n" + para).strip() if current_text else para

            # If a single paragraph exceeds chunk_size, split by sentences
            if len(current_text) > self._chunk_size * 1.5:
                sentence_chunks = self._split_by_sentences(
                    current_text, page_number, source, filename,
                    title, category, chunk_idx,
                )
                if sentence_chunks:
                    # Keep all but the last for flushing, carry the last forward
                    chunks.extend(sentence_chunks[:-1])
                    chunk_idx += len(sentence_chunks) - 1
                    current_text = sentence_chunks[-1].content
                    chunk_idx += 1

        # Flush remaining text
        if current_text.strip() and len(current_text.strip()) >= self._min_length:
            chunks.append(TextChunk(
                content=current_text.strip(),
                source=source,
                page_number=page_number,
                chunk_index=chunk_idx,
                category=category,
                filename=filename,
                title=title,
                metadata={"chunk_char_count": len(current_text)},
            ))

        return chunks

    def _split_by_sentences(
        self,
        text: str,
        page_number: int,
        source: str,
        filename: str,
        title: str,
        category: str,
        start_idx: int,
    ) -> list[TextChunk]:
        """Split long text by sentence boundaries as fallback."""
        # Split on sentence-ending punctuation followed by space + capital
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

        chunks:       list[TextChunk] = []
        current:      str = ""
        chunk_idx:    int = start_idx

        for sent in sentences:
            if current and len(current) + len(sent) + 1 > self._chunk_size:
                if len(current.strip()) >= self._min_length:
                    chunks.append(TextChunk(
                        content=current.strip(),
                        source=source, page_number=page_number,
                        chunk_index=chunk_idx, category=category,
                        filename=filename, title=title,
                        metadata={"split_method": "sentence"},
                    ))
                    chunk_idx += 1
                # Carry overlap
                current = current[-self._overlap:].strip() + " " + sent
            else:
                current = (current + " " + sent).strip() if current else sent

        if current.strip() and len(current.strip()) >= self._min_length:
            chunks.append(TextChunk(
                content=current.strip(),
                source=source, page_number=page_number,
                chunk_index=chunk_idx, category=category,
                filename=filename, title=title,
                metadata={"split_method": "sentence_tail"},
            ))

        return chunks


# ===========================================================================
# INDEX MANIFEST
# ===========================================================================

@dataclass
class IndexEntry:
    """Tracks one indexed PDF document."""
    filename:     str
    sha256:       str
    category:     str
    title:        str
    source:       str
    indexed_at:   str
    chunk_count:  int
    vector_count: int
    page_count:   int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IndexManifest:
    """
    JSON-backed manifest tracking all indexed documents.

    Path: data/qdrant/index_manifest.json
    Keyed by filename for O(1) lookup.
    Updated atomically after each successful ingestion.
    """

    def __init__(self, path: Path = INDEX_MANIFEST) -> None:
        self._path    = path
        self._entries: dict[str, IndexEntry] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                for key, entry_dict in data.get("indexed", {}).items():
                    self._entries[key] = IndexEntry(**entry_dict)
                logger.debug("IndexManifest: loaded {} entries", len(self._entries))
            except (json.JSONDecodeError, TypeError, KeyError) as exc:
                logger.warning("IndexManifest: could not load ({}), starting fresh", exc)

    def save(self) -> None:
        """Persist manifest atomically."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version":       "1.0",
            "generated_at":  datetime.now(timezone.utc).isoformat(),
            "indexed_count": len(self._entries),
            "indexed": {k: v.to_dict() for k, v in self._entries.items()},
        }
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)

    def is_indexed(self, filename: str, sha256: str) -> bool:
        """Return True if this file (by name + checksum) is already indexed."""
        entry = self._entries.get(filename)
        return entry is not None and entry.sha256 == sha256

    def has_file(self, filename: str) -> bool:
        """Return True if this filename is in the manifest (any checksum)."""
        return filename in self._entries

    def add(self, entry: IndexEntry) -> None:
        self._entries[entry.filename] = entry

    def remove(self, filename: str) -> None:
        self._entries.pop(filename, None)

    def clear(self) -> None:
        self._entries.clear()

    def count(self) -> int:
        return len(self._entries)

    def get_all(self) -> list[IndexEntry]:
        return list(self._entries.values())

    def total_chunks(self) -> int:
        return sum(e.chunk_count for e in self._entries.values())

    def total_vectors(self) -> int:
        return sum(e.vector_count for e in self._entries.values())

    def summary_by_category(self) -> dict[str, dict[str, int]]:
        summary: dict[str, dict[str, int]] = {}
        for e in self._entries.values():
            cat = e.category
            if cat not in summary:
                summary[cat] = {"files": 0, "chunks": 0}
            summary[cat]["files"]  += 1
            summary[cat]["chunks"] += e.chunk_count
        return summary


# ===========================================================================
# MEDICAL RETRIEVER PIPELINE
# ===========================================================================

class MedicalRetrieverPipeline:
    """
    Orchestrates the complete PDF → Qdrant ingestion pipeline.

    Usage:
        pipeline = MedicalRetrieverPipeline()

        # Ingest all new PDFs
        stats = pipeline.ingest_all()

        # Ingest specific category
        stats = pipeline.ingest_category("diabetes")

        # Ingest specific file
        result = pipeline.ingest_file(Path("data/medical_pdfs/diabetes/WHO_Diabetes.pdf"))

        # Full rebuild
        stats = pipeline.rebuild_index()

        # Statistics
        info = pipeline.get_stats()
    """

    def __init__(
        self,
        chunk_size:  int = 800,
        overlap:     int = 150,
        reindex:     bool = False,
        batch_size:  int = 32,
    ) -> None:
        self._chunk_size  = chunk_size
        self._overlap     = overlap
        self._reindex     = reindex     # Force re-ingestion even if indexed
        self._batch_size  = batch_size  # Embedding batch size

        self._extractor  = TextExtractor()
        self._cleaner    = TextCleaner()
        self._chunker    = DocumentChunker(chunk_size=chunk_size, overlap=overlap)
        self._manifest   = IndexManifest()

        # Lazy-load vector tool (avoids heavy model loading until needed)
        self._vector_tool = None

        logger.info(
            "RetrieverPipeline: init — chunk_size={} overlap={} reindex={}",
            chunk_size, overlap, reindex,
        )

    def _get_vector_tool(self):
        """Lazy-load the VectorSearchTool singleton."""
        if self._vector_tool is None:
            from src.agent.tools.vector_search import get_vector_search_tool
            self._vector_tool = get_vector_search_tool()
            logger.debug("RetrieverPipeline: VectorSearchTool loaded")
        return self._vector_tool

    # -----------------------------------------------------------------------
    # PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def health_check(self) -> tuple[bool, dict[str, tuple[bool, str]]]:
        """
        Verify all pipeline components are available.

        Returns:
            (overall_healthy: bool, component_results: dict)
        """
        results: dict[str, tuple[bool, str]] = {}

        # 1. PDF directory
        if PDF_BASE_DIR.exists():
            discovered = self._discover_pdfs()
            results["pdf_directory"] = (True, f"Exists — {len(discovered)} PDFs found recursively")
        else:
            results["pdf_directory"] = (False, f"Not found: {PDF_BASE_DIR}")

        # 2. Download manifest (optional now)
        if DOWNLOAD_MANIFEST.exists():
            try:
                data = json.loads(DOWNLOAD_MANIFEST.read_text())
                n = len(data.get("downloads", {}))
                results["download_manifest"] = (True, f"Found — {n} documents described")
            except Exception as exc:
                results["download_manifest"] = (False, f"Cannot read: {exc}")
        else:
            results["download_manifest"] = (True, "Not found — using filesystem discovery only")

        # 3. PyMuPDF
        try:
            import fitz
            results["pymupdf"] = (True, f"PyMuPDF {fitz.__version__} available")
        except ImportError:
            results["pymupdf"] = (False, "PyMuPDF not installed: pip install pymupdf")

        # 4. VectorSearchTool (embedding model + Qdrant)
        try:
            vt = self._get_vector_tool()
            ok, msg = vt.health_check()
            results["vector_search_tool"] = (ok, msg)
        except Exception as exc:
            results["vector_search_tool"] = (False, f"VectorSearchTool error: {exc}")

        # Overall: PyMuPDF + VectorSearchTool must both be healthy
        pymupdf_ok = results.get("pymupdf", (False,))[0]
        vector_ok  = results.get("vector_search_tool", (False,))[0]
        overall    = pymupdf_ok and vector_ok

        return overall, results

    def _discover_pdfs(self) -> list[dict[str, Any]]:
        """
        Discover all PDFs in the medical_pdfs directory recursively.
        Merges filesystem discovery with metadata from downloads_manifest.json.
        """
        # 1. Load manifest metadata for enrichment
        manifest_meta = {}
        if DOWNLOAD_MANIFEST.exists():
            try:
                data = json.loads(DOWNLOAD_MANIFEST.read_text(encoding="utf-8"))
                for url, info in data.get("downloads", {}).items():
                    fname = info.get("filename")
                    if fname:
                        manifest_meta[fname] = info
            except Exception as e:
                logger.error("Error reading manifest: {}", e)

        # 2. Scan filesystem
        discovered = []
        pdf_files = list(PDF_BASE_DIR.rglob("*.pdf"))
        
        for pdf_path in pdf_files:
            filename = pdf_path.name
            
            # Category is parent folder name (relative to PDF_BASE_DIR)
            try:
                rel_path = pdf_path.relative_to(PDF_BASE_DIR)
                if len(rel_path.parts) > 1:
                    category = rel_path.parts[0]
                else:
                    category = "general"
            except ValueError:
                category = "general"
            
            # Base info
            doc_info = {
                "filename": filename,
                "category": category,
                "title": pdf_path.stem.replace("_", " "),
                "source": "Local File",
                "full_path": pdf_path
            }
            
            # Enrich from manifest if available
            if filename in manifest_meta:
                doc_info.update(manifest_meta[filename])
                # Ensure full_path is set
                doc_info["full_path"] = pdf_path
                # Keep the filesystem category as it's more accurate for location
                doc_info["category"] = category
            
            discovered.append(doc_info)
            
        logger.debug("Discovered {} PDFs in {}", len(discovered), PDF_BASE_DIR)
        return discovered

    def ingest_all(self) -> IngestStats:
        """
        Ingest all discovered PDFs.

        Recursively scans PDF_BASE_DIR for available PDFs.
        Skips PDFs already indexed (unless --reindex).

        Returns:
            IngestStats with aggregate results.
        """
        discovered = self._discover_pdfs()
        if not discovered:
            logger.warning("RetrieverPipeline: no PDFs found in {}", PDF_BASE_DIR)
            return IngestStats()

        logger.info(
            "RetrieverPipeline: ingest_all — {} documents discovered (reindex={})",
            len(discovered), self._reindex,
        )

        return self._ingest_document_list(discovered)

    def ingest_category(self, category: str) -> IngestStats:
        """
        Ingest all PDFs in a specific category.

        Args:
            category: One of cardiovascular, diabetes, kidney, hypertension,
                      emergency, general.
        Returns:
            IngestStats for the category.
        """
        all_docs = self._discover_pdfs()
        filtered = [d for d in all_docs if d.get("category") == category]

        if not filtered:
            logger.warning("RetrieverPipeline: no documents discovered for category '{}'", category)
            return IngestStats()

        logger.info(
            "RetrieverPipeline: ingest_category='{}' — {} documents",
            category, len(filtered),
        )
        return self._ingest_document_list(filtered)

    def ingest_file(self, pdf_path: Path, category: str = "general", title: str = "") -> IngestResult:
        """
        Ingest a single PDF file into Qdrant.

        This method bypasses the downloads manifest and ingests the file directly.
        Useful for testing or ingesting custom PDFs.

        Args:
            pdf_path: Path to the PDF file.
            category: Clinical category for metadata.
            title:    Document title (defaults to filename stem).

        Returns:
            IngestResult with chunk count and success status.
        """
        if not pdf_path.exists():
            return IngestResult(
                filename=pdf_path.name, category=category,
                success=False, chunks_created=0, vectors_indexed=0,
                pages_extracted=0, latency_ms=0.0,
                error=f"File not found: {pdf_path}",
            )

        doc_info = {
            "filename": pdf_path.name,
            "category": category,
            "title": title or pdf_path.stem.replace("_", " "),
            "source": "Manual Import",
            "year": 0,
            "tags": [],
        }
        return self._ingest_single(pdf_path, doc_info)

    def rebuild_index(self) -> IngestStats:
        """
        Rebuild the entire Qdrant index from scratch.

        1. Clear the index manifest
        2. Re-ingest all documents from the downloads manifest
        """
        logger.warning("RetrieverPipeline: REBUILD INDEX — clearing all indexed documents")

        # Clear index manifest
        self._manifest.clear()
        self._manifest.save()

        # Clear Qdrant collection via VectorSearchTool
        try:
            vt = self._get_vector_tool()
            if hasattr(vt, 'clear_collection'):
                vt.clear_collection()
                logger.info("RetrieverPipeline: Qdrant collection cleared")
            else:
                logger.warning("RetrieverPipeline: VectorSearchTool has no clear_collection — proceeding anyway")
        except Exception as exc:
            logger.error("RetrieverPipeline: could not clear Qdrant collection: {}", exc)

        # Re-ingest with force
        old_reindex = self._reindex
        self._reindex = True
        stats = self.ingest_all()
        self._reindex = old_reindex
        return stats

    def get_stats(self) -> dict[str, Any]:
        """
        Return current indexing statistics.

        Combines IndexManifest data with live Qdrant collection info.
        """
        vt_info: dict[str, Any] = {}
        try:
            vt = self._get_vector_tool()
            if hasattr(vt, 'get_collection_info'):
                vt_info = vt.get_collection_info()
        except Exception as exc:
            vt_info = {"error": str(exc)}

        manifest_entries = self._manifest.get_all()
        category_summary = self._manifest.summary_by_category()

        return {
            "indexed_pdfs":       self._manifest.count(),
            "total_chunks":       self._manifest.total_chunks(),
            "total_vectors":      self._manifest.total_vectors(),
            "by_category":        category_summary,
            "qdrant_collection":  vt_info,
            "manifest_path":      str(INDEX_MANIFEST),
            "recent_files": [
                {
                    "filename":   e.filename,
                    "category":   e.category,
                    "chunks":     e.chunk_count,
                    "indexed_at": e.indexed_at[:19],
                }
                for e in sorted(manifest_entries, key=lambda x: x.indexed_at, reverse=True)[:5]
            ],
        }

    # -----------------------------------------------------------------------
    # INTERNAL PIPELINE
    # -----------------------------------------------------------------------

    def _ingest_document_list(
        self,
        documents: list[dict[str, Any]],
    ) -> IngestStats:
        """Ingest a list of document descriptors."""
        stats   = IngestStats()
        t_start = time.perf_counter()
        total   = len(documents)

        for i, doc in enumerate(documents, start=1):
            filename = doc.get("filename", "")
            category = doc.get("category", "general")

            # Resolve full path
            pdf_path = doc.get("full_path")
            if not pdf_path:
                pdf_path = PDF_BASE_DIR / category / filename
                if not pdf_path.exists():
                    # Try base directory
                    pdf_path = PDF_BASE_DIR / filename

            logger.info(
                "RetrieverPipeline [{}/{}]: {}",
                i, total, filename,
            )

            result = self._ingest_single(pdf_path, doc)
            stats.add_result(result)

            icon = "✅" if result.success else ("⏭" if result.skipped else "❌")
            logger.info(
                "  {} {} — {} chunks | {} pages | {:.0f}ms",
                icon, filename,
                result.chunks_created, result.pages_extracted, result.latency_ms,
            )

            # Brief pause between documents to avoid overwhelming Qdrant
            if i < total:
                time.sleep(0.3)

        stats.elapsed_seconds = time.perf_counter() - t_start
        return stats

    def _ingest_single(
        self,
        pdf_path: Path,
        doc_info: dict[str, Any],
    ) -> IngestResult:
        """
        Full ingestion pipeline for one PDF file.

        Returns IngestResult with success/failure details.
        """
        t_start  = time.perf_counter()
        filename = doc_info.get("filename", pdf_path.name)
        category = doc_info.get("category", "general")
        title    = doc_info.get("title", pdf_path.stem)
        source   = doc_info.get("source", "Medical Reference")

        # ------------------------------------------------------------------
        # Check: file exists?
        # ------------------------------------------------------------------
        if not pdf_path.exists():
            logger.warning("RetrieverPipeline: PDF not found — {}", pdf_path)
            return IngestResult(
                filename=filename, category=category,
                success=False, chunks_created=0, vectors_indexed=0,
                pages_extracted=0, latency_ms=0.0,
                skipped=False, error=f"File not found: {pdf_path}",
            )

        # ------------------------------------------------------------------
        # Check: already indexed? (incremental mode)
        # ------------------------------------------------------------------
        sha256 = self._extractor.compute_checksum(pdf_path)

        if not self._reindex and self._manifest.is_indexed(filename, sha256):
            logger.debug("RetrieverPipeline: SKIP (already indexed): {}", filename)
            return IngestResult(
                filename=filename, category=category,
                success=True, chunks_created=0, vectors_indexed=0,
                pages_extracted=0, latency_ms=0.0,
                skipped=True, skip_reason="Already indexed (checksum match)",
            )

        # ------------------------------------------------------------------
        # Step 1: Text extraction
        # ------------------------------------------------------------------
        try:
            pages = self._extractor.extract(pdf_path)
        except Exception as exc:
            logger.error("RetrieverPipeline: extraction failed for {}: {}", filename, exc)
            return IngestResult(
                filename=filename, category=category,
                success=False, chunks_created=0, vectors_indexed=0,
                pages_extracted=0, latency_ms=(time.perf_counter() - t_start) * 1000,
                error=f"Extraction error: {exc}",
            )

        if not pages:
            return IngestResult(
                filename=filename, category=category,
                success=False, chunks_created=0, vectors_indexed=0,
                pages_extracted=0, latency_ms=(time.perf_counter() - t_start) * 1000,
                error="No pages extracted (may be image-only or encrypted PDF)",
            )

        # ------------------------------------------------------------------
        # Step 2: Text cleaning
        # ------------------------------------------------------------------
        cleaned_pages = self._cleaner.clean_pages(pages)
        non_empty     = sum(1 for p in cleaned_pages if len(p.text.strip()) > 50)
        logger.debug(
            "RetrieverPipeline: {} — {} pages, {} non-empty after cleaning",
            filename, len(cleaned_pages), non_empty,
        )

        # ------------------------------------------------------------------
        # Step 3: Chunking
        # ------------------------------------------------------------------
        source_label = f"{title} — {source}"
        chunks = self._chunker.chunk_document(
            pages=cleaned_pages,
            source=source_label,
            filename=filename,
            title=title,
            category=category,
        )

        if not chunks:
            return IngestResult(
                filename=filename, category=category,
                success=False, chunks_created=0, vectors_indexed=0,
                pages_extracted=len(pages), latency_ms=(time.perf_counter() - t_start) * 1000,
                error="No chunks produced (document may have no extractable text)",
            )

        logger.debug(
            "RetrieverPipeline: {} — {} chunks (avg {:.0f} chars)",
            filename, len(chunks),
            sum(len(c.content) for c in chunks) / len(chunks),
        )

        # ------------------------------------------------------------------
        # Step 4 & 5: Embed + Store via VectorSearchTool
        # ------------------------------------------------------------------
        try:
            vectors_indexed = self._store_chunks(chunks, doc_info)
        except Exception as exc:
            logger.error("RetrieverPipeline: storage failed for {}: {}", filename, exc)
            return IngestResult(
                filename=filename, category=category,
                success=False, chunks_created=len(chunks), vectors_indexed=0,
                pages_extracted=len(pages), latency_ms=(time.perf_counter() - t_start) * 1000,
                error=f"Storage error: {exc}",
            )

        # ------------------------------------------------------------------
        # Record in index manifest
        # ------------------------------------------------------------------
        entry = IndexEntry(
            filename=filename,
            sha256=sha256,
            category=category,
            title=title,
            source=source,
            indexed_at=datetime.now(timezone.utc).isoformat(),
            chunk_count=len(chunks),
            vector_count=vectors_indexed,
            page_count=len(pages),
        )
        self._manifest.add(entry)
        self._manifest.save()

        latency_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "RetrieverPipeline: ✅ {} — {} chunks → {} vectors | {} pages | {:.0f}ms",
            filename, len(chunks), vectors_indexed, len(pages), latency_ms,
        )

        return IngestResult(
            filename=filename, category=category,
            success=True, chunks_created=len(chunks), vectors_indexed=vectors_indexed,
            pages_extracted=len(pages), latency_ms=latency_ms,
        )

    def _store_chunks(
        self,
        chunks: list[TextChunk],
        doc_info: dict[str, Any],
    ) -> int:
        """
        Store chunks in Qdrant via VectorSearchTool.

        Attempts two strategies in priority order:
        1. index_chunks(chunks) — if VectorSearchTool exposes this method
        2. ingest_pdf(path) — fallback to full file-level ingestion

        Returns:
            Number of vectors successfully stored.
        """
        vt = self._get_vector_tool()

        # Strategy 1: Use VectorSearchTool.index_chunks() if available
        if hasattr(vt, 'index_chunks'):
            return vt.index_chunks(chunks)

        # Strategy 2: Use VectorSearchTool.index_text_chunks() if available
        if hasattr(vt, 'index_text_chunks'):
            return vt.index_text_chunks(
                chunks=[
                    {
                        "content":     c.content,
                        "source":      c.source,
                        "page_number": c.page_number,
                        "chunk_id":    f"{c.filename}_{c.chunk_index:04d}",
                        "category":    c.category,
                        "title":       c.title,
                    }
                    for c in chunks
                ]
            )

        # Strategy 3: Delegate full file ingestion to VectorSearchTool
        try:
            from src.agent.tools.vector_search import get_vector_search_tool
            vt = get_vector_search_tool()

            # Instead of manually hacking _model and _client, we rebuild the
            # document logic or delegate. However, since the retriever already
            # chunked the PDF, the cleanest path is to expose the qdrant manager
            # or use an index_chunks method. Since VectorSearchTool has `_qdrant`
            # and `_embedding`, we'll access those correctly instead of `_model`.
            
            embedding_model = vt._embedding
            qdrant_manager  = vt._qdrant

            qdrant_manager.ensure_collection()
            
            texts      = [c.content for c in chunks]
            n_stored   = 0
            batch_size = self._batch_size

            for i in range(0, len(texts), batch_size):
                batch_texts  = texts[i: i + batch_size]
                batch_chunks = chunks[i: i + batch_size]

                # Generate embeddings using the centralized singleton
                embeddings = embedding_model.encode(batch_texts)

                from qdrant_client.models import PointStruct
                import uuid as _uuid
                
                points: list[PointStruct] = []
                for j, (chunk, embedding) in enumerate(zip(batch_chunks, embeddings)):
                    point_id = str(_uuid.uuid5(
                        _uuid.NAMESPACE_DNS,
                        f"{chunk.filename}_{chunk.chunk_index}",
                    ))
                    points.append(PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload={
                            "content":     chunk.content,
                            "source":      chunk.source,
                            "page_number": chunk.page_number,
                            "chunk_index": chunk.chunk_index,
                            "category":    chunk.category,
                            "filename":    chunk.filename,
                            "title":       chunk.title,
                            "word_count":  chunk.word_count,
                        },
                    ))

                # Upsert to Qdrant
                client = qdrant_manager._get_client()
                client.upsert(collection_name=qdrant_manager._collection, points=points)
                n_stored += len(points)
                
            return n_stored

        except Exception as e:
            logger.error("Storage strategy 3 failed: {}", e)
            raise e

    def _read_download_manifest(self) -> list[dict[str, Any]]:
        """
        Read documents from the downloads manifest.

        Returns:
            List of document descriptor dicts from downloads_manifest.json.
        """
        if not DOWNLOAD_MANIFEST.exists():
            logger.warning(
                "RetrieverPipeline: downloads manifest not found — run "
                "python scripts/download_medical_pdfs.py first"
            )
            return []

        try:
            data = json.loads(DOWNLOAD_MANIFEST.read_text(encoding="utf-8"))
            downloads = data.get("downloads", {})
            return list(downloads.values())
        except (json.JSONDecodeError, KeyError) as exc:
            logger.error("RetrieverPipeline: cannot read downloads manifest: {}", exc)
            return []


# ===========================================================================
# REPORT PRINTER
# ===========================================================================

def print_ingestion_report(stats: IngestStats) -> None:
    """Print a formatted ingestion report to stdout."""
    print("\n" + "=" * 65)
    print("  MediGuard AI — PDF Ingestion Report")
    print("=" * 65)
    print(f"\n  PDFs discovered:  {stats.pdfs_processed}")
    print(f"  ✅ Succeeded:      {stats.pdfs_succeeded}")
    print(f"  ⏭  Skipped:       {stats.pdfs_skipped}")
    print(f"  ❌ Failed:         {stats.pdfs_failed}")
    print(f"  📄 Chunks created: {stats.total_chunks}")
    print(f"  🔢 Vectors stored: {stats.total_vectors}")
    print(f"  📖 Pages indexed:  {stats.total_pages}")
    print(f"  ⏱  Elapsed:        {stats.elapsed_seconds:.1f}s")

    if stats.per_category:
        print("\n  Chunks by category:")
        for cat, count in sorted(stats.per_category.items()):
            bar = "█" * min(count // 5, 20)
            print(f"    {cat:<20} {bar} {count}")

    if stats.failures:
        print(f"\n  ⚠️  Failures ({len(stats.failures)}):")
        for f in stats.failures:
            print(f"    {f['filename']}: {f['error'][:70]}")

    print("\n  ✅ Knowledge base ready. Start MediGuard AI:")
    print("     streamlit run streamlit_app.py")
    print("=" * 65)


def print_stats_report(stats_dict: dict[str, Any]) -> None:
    """Print index statistics."""
    print("\n" + "=" * 65)
    print("  MediGuard AI — Vector Index Statistics")
    print("=" * 65)
    print(f"\n  Indexed PDFs:     {stats_dict['indexed_pdfs']}")
    print(f"  Total chunks:     {stats_dict['total_chunks']}")
    print(f"  Total vectors:    {stats_dict['total_vectors']}")

    if stats_dict.get("by_category"):
        print("\n  By category:")
        for cat, info in sorted(stats_dict["by_category"].items()):
            print(f"    {cat:<20} {info['files']} files | {info['chunks']} chunks")

    qdrant = stats_dict.get("qdrant_collection", {})
    if qdrant and not qdrant.get("error"):
        print(f"\n  Qdrant collection: {qdrant.get('name', 'medical_guidelines')}")
        print(f"  Qdrant vectors:    {qdrant.get('vector_count', '?')}")
        print(f"  Qdrant status:     {qdrant.get('status', '?')}")

    if stats_dict.get("recent_files"):
        print("\n  Recently indexed:")
        for f in stats_dict["recent_files"]:
            print(f"    [{f['category']:<15}] {f['filename'][:40]} — {f['chunks']} chunks")

    print("=" * 65)


# ===========================================================================
# CLI ENTRY POINT
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="retriever.py",
        description="MediGuard AI — Ingest medical PDFs into Qdrant vector database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/retriever.py                      # Ingest all new PDFs
  python scripts/retriever.py --reindex             # Force full rebuild
  python scripts/retriever.py --category diabetes   # One category only
  python scripts/retriever.py --file path/to.pdf    # One file only
  python scripts/retriever.py --stats               # Show index stats
  python scripts/retriever.py --health-check        # System health check
        """,
    )
    parser.add_argument(
        "--reindex", action="store_true",
        help="Force re-ingestion of all documents (ignore index manifest)",
    )
    parser.add_argument(
        "--category",
        choices=["cardiovascular", "diabetes", "kidney", "hypertension", "emergency", "general"],
        help="Ingest only this category",
    )
    parser.add_argument(
        "--file", type=Path,
        help="Ingest a specific PDF file",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Show index statistics and exit",
    )
    parser.add_argument(
        "--health-check", action="store_true",
        help="Run health check and exit",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=800,
        help="Target characters per chunk (default: 800)",
    )
    parser.add_argument(
        "--overlap", type=int, default=150,
        help="Overlap characters between chunks (default: 150)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Embedding batch size (default: 32)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Configure logger
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:.1s}</level> | {message}",
        level="INFO",
        colorize=True,
    )

    print("\n" + "=" * 65)
    print("  MediGuard AI — Medical PDF Ingestion Pipeline")
    print(f"  PDFs:    {PDF_BASE_DIR}")
    print(f"  Index:   {INDEX_MANIFEST}")
    print("=" * 65 + "\n")

    pipeline = MedicalRetrieverPipeline(
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        reindex=args.reindex,
        batch_size=args.batch_size,
    )

    # ─── --health-check ──────────────────────────────────────────────────────
    if args.health_check:
        print("Running health check...\n")
        overall, results = pipeline.health_check()
        for component, (ok, msg) in results.items():
            icon = "✅" if ok else "❌"
            print(f"  {icon} {component:<25} {msg[:55]}")
        print(f"\n  Overall: {'✅ Healthy' if overall else '❌ Degraded'}")
        return 0 if overall else 1

    # ─── --stats ─────────────────────────────────────────────────────────────
    if args.stats:
        stats_dict = pipeline.get_stats()
        print_stats_report(stats_dict)
        return 0

    # ─── Pre-flight check ────────────────────────────────────────────────────
    overall, results = pipeline.health_check()
    if not overall:
        print("⚠️  Pre-flight check found issues:")
        for component, (ok, msg) in results.items():
            if not ok:
                print(f"  ❌ {component}: {msg}")
        print("\nFix issues above and retry.\n")
        return 1

    # ─── --file: single file ─────────────────────────────────────────────────
    if args.file:
        print(f"Ingesting single file: {args.file}\n")
        result = pipeline.ingest_file(args.file)
        icon = "✅" if result.success else ("⏭" if result.skipped else "❌")
        print(f"  {icon} {result.filename}")
        print(f"     Chunks: {result.chunks_created}")
        print(f"     Vectors: {result.vectors_indexed}")
        print(f"     Pages: {result.pages_extracted}")
        if result.error:
            print(f"     Error: {result.error}")
        return 0 if (result.success or result.skipped) else 1

    # ─── --reindex: full rebuild ──────────────────────────────────────────────
    if args.reindex and not args.category and not args.file:
        print("⚠️  Full index rebuild requested — this will re-ingest all documents.\n")
        stats = pipeline.rebuild_index()
        print_ingestion_report(stats)
        return 0

    # ─── --category: filtered ingestion ──────────────────────────────────────
    if args.category:
        print(f"Ingesting category: {args.category}\n")
        stats = pipeline.ingest_category(args.category)
        print_ingestion_report(stats)
        return 0 if stats.pdfs_failed == 0 else 1

    # ─── Default: ingest all new PDFs ────────────────────────────────────────
    print("Ingesting all new PDFs discovered in data/medical_pdfs...\n")
    stats = pipeline.ingest_all()
    print_ingestion_report(stats)
    return 0 if stats.pdfs_failed == 0 else 1



# ===========================================================================
# STANDALONE TESTS
# ===========================================================================

def _run_tests() -> None:
    """Internal test suite (not exposed via CLI)."""
    print("=" * 65)
    print("MediGuard AI — Retriever Pipeline Tests")
    print("=" * 65)

    pipeline = MedicalRetrieverPipeline(chunk_size=500, overlap=100)

    # Test 1: TextCleaner
    print("\n📋 Test 1: TextCleaner")
    cleaner = TextCleaner()
    raw = (
        "Hypertension treat-\nment guidelines\n\n"
        "47\n\n"
        "Blood pressure should be measured\u00a0regularly.\n"
        "Target SBP < 130 mmHg for most\npatients with CVD risk.\n\n"
        "Page 47 of 120\n"
    )
    cleaned = cleaner.clean(raw)
    print(f"   Raw length:     {len(raw)} chars")
    print(f"   Cleaned length: {len(cleaned)} chars")
    print(f"   Sample: {cleaned[:100]}")
    assert "treat-\nment" not in cleaned, "Hyphenation not repaired"
    assert "47 of 120" not in cleaned, "Page number not removed"
    print("   ✅ TextCleaner working correctly")

    # Test 2: DocumentChunker
    print("\n📋 Test 2: DocumentChunker")
    chunker = DocumentChunker(chunk_size=300, overlap=60)
    sample_pages = [
        PageContent(
            page_number=1,
            text=(
                "Metformin is the first-line medication for type 2 diabetes management. "
                "It improves insulin sensitivity and reduces hepatic glucose production "
                "without causing significant hypoglycemia.\n\n"
                "The recommended starting dose of metformin is 500 mg twice daily with "
                "meals, titrated to 1000 mg twice daily over 4 weeks as tolerated.\n\n"
                "Contraindications include eGFR below 30 mL/min/1.73m2, acute kidney "
                "injury, and metabolic acidosis. Dose reduction is required for "
                "eGFR 30-45 mL/min/1.73m2."
            ),
            char_count=500,
        ),
    ]

    chunks = chunker.chunk_document(
        pages=sample_pages,
        source="NIDDK Diabetes Guide",
        filename="diabetes_test.pdf",
        title="Diabetes Management",
        category="diabetes",
    )
    print(f"   Chunks produced: {len(chunks)}")
    for i, chunk in enumerate(chunks, 1):
        print(f"   Chunk {i}: {len(chunk.content)} chars, page {chunk.page_number}")
        print(f"     Preview: {chunk.content[:60]}...")
    assert len(chunks) >= 1, "Should produce at least 1 chunk"
    print("   ✅ DocumentChunker working correctly")

    # Test 3: IndexManifest
    print("\n📋 Test 3: IndexManifest (in-memory)")
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        tmp_path = Path(f.name)

    try:
        manifest = IndexManifest(tmp_path)
        entry = IndexEntry(
            filename="test.pdf", sha256="abc123", category="diabetes",
            title="Test Document", source="NIDDK", indexed_at="2026-01-01T00:00:00Z",
            chunk_count=45, vector_count=45, page_count=12,
        )
        manifest.add(entry)
        manifest.save()

        # Reload and verify
        manifest2 = IndexManifest(tmp_path)
        assert manifest2.is_indexed("test.pdf", "abc123"), "Entry not found after reload"
        assert not manifest2.is_indexed("test.pdf", "different_hash"), "Wrong hash should not match"
        assert manifest2.count() == 1, "Should have 1 entry"
        print(f"   Entry count: {manifest2.count()} ✅")
        print(f"   is_indexed(abc123): {manifest2.is_indexed('test.pdf', 'abc123')} ✅")
        print(f"   is_indexed(wrong):  {manifest2.is_indexed('test.pdf', 'wrong')} ✅")
        print("   ✅ IndexManifest working correctly")
    finally:
        os.unlink(tmp_path)

    # Test 4: Health check
    print("\n🏥 Test 4: Pipeline Health Check")
    overall, results = pipeline.health_check()
    for component, (ok, msg) in results.items():
        icon = "✅" if ok else "❌"
        print(f"   {icon} {component:<25} {msg[:55]}")
    print(f"   Overall: {'✅ Healthy' if overall else '⚠️  Degraded'}")

    # Test 5: IngestStats accumulation
    print("\n📊 Test 5: IngestStats")
    stats = IngestStats()
    stats.add_result(IngestResult("a.pdf", "diabetes", True, 42, 42, 15, 1200.0))
    stats.add_result(IngestResult("b.pdf", "cardiovascular", True, 38, 38, 12, 980.0))
    stats.add_result(IngestResult("c.pdf", "diabetes", False, 0, 0, 0, 50.0, error="Error"))
    stats.add_result(IngestResult("d.pdf", "general", True, 0, 0, 0, 0.0, skipped=True, skip_reason="Already indexed"))
    print(f"   PDFs processed: {stats.pdfs_processed}")
    print(f"   Succeeded: {stats.pdfs_succeeded}")
    print(f"   Skipped: {stats.pdfs_skipped}")
    print(f"   Failed: {stats.pdfs_failed}")
    print(f"   Total chunks: {stats.total_chunks}")
    print(f"   By category: {stats.per_category}")
    assert stats.pdfs_processed == 4
    assert stats.total_chunks == 80
    print("   ✅ IngestStats working correctly")

    print("\n" + "=" * 65)
    print("✅ All retriever tests passed")


if __name__ == "__main__":
    if "--test" in sys.argv:
        _run_tests()
    else:
        sys.exit(main())
