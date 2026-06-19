"""
MediGuard AI — Production Health Check
========================================
Single-command diagnostic for every system component.

Usage:
  python scripts/health_check.py              # Full check
  python scripts/health_check.py --quick      # Skip inference tests
  python scripts/health_check.py --json       # Machine-readable JSON output
  python scripts/health_check.py --component ollama
  python scripts/health_check.py --fix        # Attempt auto-remediation hints

Exit codes:
  0  — All checks PASS
  1  — One or more FAIL
  2  — Warnings only (partial functionality)

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# ANSI color codes (disabled on Windows when not supported)
# ---------------------------------------------------------------------------
_use_color = sys.stdout.isatty() or os.environ.get("FORCE_COLOR", "0") == "1"

class C:
    RESET   = "\033[0m"    if _use_color else ""
    BOLD    = "\033[1m"    if _use_color else ""
    DIM     = "\033[2m"    if _use_color else ""
    GREEN   = "\033[92m"   if _use_color else ""
    YELLOW  = "\033[93m"   if _use_color else ""
    RED     = "\033[91m"   if _use_color else ""
    CYAN    = "\033[96m"   if _use_color else ""
    BLUE    = "\033[94m"   if _use_color else ""
    MAGENTA = "\033[95m"   if _use_color else ""
    WHITE   = "\033[97m"   if _use_color else ""
    GRAY    = "\033[90m"   if _use_color else ""


# ===========================================================================
# RESULT TYPES
# ===========================================================================

PASS    = "PASS"
WARNING = "WARNING"
FAIL    = "FAIL"
SKIP    = "SKIP"


@dataclass
class CheckResult:
    """Result of a single health check."""
    component:  str
    check:      str
    status:     str          # PASS / WARNING / FAIL / SKIP
    message:    str
    detail:     str = ""
    latency_ms: float = 0.0
    remedy:     str = ""     # Auto-remediation hint

    @property
    def icon(self) -> str:
        return {"PASS":"✓","WARNING":"⚠","FAIL":"✗","SKIP":"–"}.get(self.status, "?")

    @property
    def color(self) -> str:
        return {
            "PASS":    C.GREEN,
            "WARNING": C.YELLOW,
            "FAIL":    C.RED,
            "SKIP":    C.GRAY,
        }.get(self.status, C.RESET)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComponentReport:
    """Aggregated results for one system component."""
    name:    str
    results: list[CheckResult] = field(default_factory=list)

    @property
    def status(self) -> str:
        statuses = {r.status for r in self.results}
        if "FAIL"    in statuses: return FAIL
        if "WARNING" in statuses: return WARNING
        return PASS

    @property
    def pass_count(self) -> int:
        return sum(1 for r in self.results if r.status == PASS)

    @property
    def fail_count(self) -> int:
        return sum(1 for r in self.results if r.status == FAIL)

    @property
    def warn_count(self) -> int:
        return sum(1 for r in self.results if r.status == WARNING)


# ===========================================================================
# INDIVIDUAL COMPONENT CHECKERS
# ===========================================================================

class OllamaChecker:
    """Checks LLM server connectivity, model presence, and inference for the configured provider."""

    def __init__(self, base_url: str = "http://localhost:11434", quick: bool = False):
        self._base_url = base_url
        self._quick    = quick

    def run(self) -> ComponentReport:
        try:
            from src.agent.config import get_config
            cfg = get_config()
            provider = cfg.llm_provider
        except Exception:
            provider = "ollama"
            cfg = None

        if provider == "gemini":
            return self._run_gemini(cfg)
        else:
            return self._run_ollama(cfg)

    def _run_gemini(self, cfg) -> ComponentReport:
        report = ComponentReport("Gemini / LLM")
        t0 = time.perf_counter()
        
        if not cfg or not cfg.gemini.api_key:
            report.results.append(CheckResult(
                "Gemini", "API Key Config", FAIL,
                "Gemini API key is not configured in .env",
                remedy="Set GEMINI_API_KEY in your .env file",
            ))
            return report
            
        model = cfg.gemini.model
        url = f"{cfg.gemini.api_url}/models/{model}:generateContent?key={cfg.gemini.api_key}"
        
        # 1. Connectivity & Model Availability
        try:
            import httpx
            payload = {
                "contents": [{"role": "user", "parts": [{"text": "Reply with only: OK"}]}],
                "generationConfig": {"maxOutputTokens": 5, "temperature": 0.0},
            }
            resp = httpx.post(url, json=payload, timeout=8)
            ms = (time.perf_counter() - t0) * 1000
            
            if resp.status_code == 200:
                report.results.append(CheckResult(
                    "Gemini", f"Model ({model})", PASS,
                    f"Gemini API reachable and model '{model}' available",
                    f"HTTP 200", ms,
                ))
            else:
                report.results.append(CheckResult(
                    "Gemini", f"Model ({model})", FAIL,
                    f"Unexpected HTTP status {resp.status_code}: {resp.text[:100]}",
                    remedy="Check your Gemini API key and model setting",
                ))
                return report
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000
            report.results.append(CheckResult(
                "Gemini", f"Model ({model})", FAIL,
                f"Cannot reach Gemini: {exc}",
                remedy="Check internet connection and API configuration",
            ))
            return report
            
        # 2. Inference test (skip in quick mode)
        if self._quick:
            report.results.append(CheckResult(
                "Gemini", "Inference Test", SKIP, "Skipped in quick mode"
            ))
            return report
            
        try:
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                candidate = candidates[0]
                content = candidate.get("content", {}).get("parts", [{}])[0].get("text", "")
                if content.strip():
                    report.results.append(CheckResult(
                        "Gemini", "Inference Test", PASS,
                        "LLM inference check passed",
                        f"Response: '{content.strip()}'", ms,
                    ))
                else:
                    report.results.append(CheckResult(
                        "Gemini", "Inference Test", WARNING,
                        f"Empty response text received (finishReason: {candidate.get('finishReason')})"
                    ))
            else:
                report.results.append(CheckResult(
                    "Gemini", "Inference Test", FAIL,
                    "No candidates in response",
                    remedy="Check API limits or safety settings",
                ))
        except Exception as exc:
            report.results.append(CheckResult(
                "Gemini", "Inference Test", FAIL,
                f"Parsing inference response failed: {exc}"
            ))
            
        return report

    def _run_ollama(self, cfg) -> ComponentReport:
        base_url = cfg.ollama.base_url if cfg else self._base_url
        model_name = cfg.ollama.model if cfg else "qwen2.5"
        fallback_model = cfg.ollama.fallback_model if cfg else "qwen2.5:7b"
        
        report = ComponentReport("Ollama / LLM")
        t0 = time.perf_counter()

        # 1. Connectivity
        try:
            import httpx
            resp = httpx.get(f"{base_url}/", timeout=5)
            ms   = (time.perf_counter() - t0) * 1000
            if resp.status_code == 200:
                report.results.append(CheckResult(
                    "Ollama", "Server Connectivity", PASS,
                    f"Ollama server reachable at {base_url}",
                    f"HTTP {resp.status_code}", ms,
                ))
            else:
                report.results.append(CheckResult(
                    "Ollama", "Server Connectivity", FAIL,
                    f"Unexpected HTTP {resp.status_code}",
                    remedy="Start Ollama: ollama serve",
                ))
                return report
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000
            report.results.append(CheckResult(
                "Ollama", "Server Connectivity", FAIL,
                f"Cannot reach Ollama: {exc}",
                remedy="Run: ollama serve  (in a separate terminal)",
            ))
            return report

        # 2. Model availability
        try:
            import httpx
            t1   = time.perf_counter()
            resp = httpx.get(f"{base_url}/api/tags", timeout=8)
            ms   = (time.perf_counter() - t1) * 1000
            models = [m["name"] for m in resp.json().get("models", [])]

            target_models  = [model_name, f"{model_name}:latest"]
            found_model    = next((m for m in models if any(t in m for t in target_models)), None)
            fallback_found = next((m for m in models if fallback_model in m), None) if not found_model else None
            actual_fallback = fallback_found or (models[0] if models else None)

            if found_model:
                report.results.append(CheckResult(
                    "Ollama", f"Model ({model_name})", PASS,
                    f"{model_name} available: {found_model}",
                    f"Installed models: {', '.join(models[:3])}", ms,
                ))
            elif actual_fallback:
                report.results.append(CheckResult(
                    "Ollama", f"Model ({model_name})", WARNING,
                    f"{model_name} not found — using fallback: {actual_fallback}",
                    f"Available: {', '.join(models)}",
                    remedy=f"Run: ollama pull {model_name}",
                ))
            else:
                report.results.append(CheckResult(
                    "Ollama", f"Model ({model_name})", FAIL,
                    "No models installed",
                    remedy=f"Run: ollama pull {model_name}",
                ))
                return report
        except Exception as exc:
            report.results.append(CheckResult(
                "Ollama", f"Model ({model_name})", FAIL, f"Cannot list models: {exc}"
            ))
            return report

        # 3. Inference test (skip in quick mode)
        if self._quick:
            report.results.append(CheckResult(
                "Ollama", "Inference Test", SKIP, "Skipped in quick mode"
            ))
            return report

        try:
            import httpx
            t2       = time.perf_counter()
            payload  = {
                "model": found_model or actual_fallback or model_name,
                "messages": [{"role": "user", "content": "Reply with only: OK"}],
                "stream": False,
                "options": {"num_predict": 5, "temperature": 0},
            }
            resp = httpx.post(
                f"{base_url}/api/chat",
                json=payload, timeout=60,
            )
            ms       = (time.perf_counter() - t2) * 1000
            response = resp.json().get("message", {}).get("content", "")
            if response.strip():
                report.results.append(CheckResult(
                    "Ollama", "Inference Test", PASS,
                    f"LLM responded in {ms:.0f}ms",
                    f"Response sample: '{response.strip()[:40]}'", ms,
                ))
            else:
                report.results.append(CheckResult(
                    "Ollama", "Inference Test", WARNING,
                    f"Empty response from model ({ms:.0f}ms)"
                ))
        except Exception as exc:
            report.results.append(CheckResult(
                "Ollama", "Inference Test", FAIL,
                f"Inference failed: {exc}",
                remedy="Ensure Ollama is running and model is loaded",
            ))

        return report


class QdrantChecker:
    """Checks Qdrant vector database connection, collection, and data integrity."""

    def run(self) -> ComponentReport:
        report = ComponentReport("Qdrant Vector DB")
        from src.agent.config import get_config
        cfg = get_config()
        collection_name = cfg.qdrant.collection_name
        qdrant_path = cfg.qdrant.local_path

        # 1. Import
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import CollectionInfo
        except ImportError:
            report.results.append(CheckResult(
                "Qdrant", "Library Import", FAIL,
                "qdrant-client not installed",
                remedy="pip install qdrant-client",
            ))
            return report

        report.results.append(CheckResult(
            "Qdrant", "Library Import", PASS, "qdrant-client installed"
        ))

        # 2. Connection (local persistent mode)
        try:
            t0     = time.perf_counter()
            client = QdrantClient(path=str(qdrant_path))
            ms     = (time.perf_counter() - t0) * 1000
            report.results.append(CheckResult(
                "Qdrant", "Local Storage", PASS,
                f"Connected to local Qdrant at {qdrant_path.name}",
                f"Connection time: {ms:.0f}ms", ms,
            ))
        except Exception as exc:
            report.results.append(CheckResult(
                "Qdrant", "Local Storage", FAIL,
                f"Cannot open Qdrant storage: {exc}",
                remedy=f"Ensure directory exists: mkdir {qdrant_path}",
            ))
            return report

        # 3. Collection existence
        try:
            t1           = time.perf_counter()
            collections  = client.get_collections().collections
            coll_names   = [c.name for c in collections]
            ms           = (time.perf_counter() - t1) * 1000

            if collection_name in coll_names:
                info = client.get_collection(collection_name)
                n    = info.points_count or 0
                report.results.append(CheckResult(
                    "Qdrant", "Collection", PASS,
                    f"Collection '{collection_name}' exists with {n:,} vectors",
                    f"Status: {info.status}", ms,
                ))
            elif coll_names:
                report.results.append(CheckResult(
                    "Qdrant", "Collection", WARNING,
                    f"Expected collection not found. Available: {', '.join(coll_names)}",
                    remedy="Run: python scripts/retriever.py",
                ))
            else:
                report.results.append(CheckResult(
                    "Qdrant", "Collection", WARNING,
                    "No collections found — knowledge base empty",
                    remedy="Run: python scripts/retriever.py",
                ))
        except Exception as exc:
            report.results.append(CheckResult(
                "Qdrant", "Collection", FAIL, f"Cannot list collections: {exc}"
            ))

        # 4. Vector count threshold
        try:
            if collection_name in [c.name for c in client.get_collections().collections]:
                info = client.get_collection(collection_name)
                n    = info.points_count or 0
                if n >= 500:
                    report.results.append(CheckResult(
                        "Qdrant", "Vector Count", PASS,
                        f"{n:,} vectors indexed — knowledge base adequate",
                    ))
                elif n > 0:
                    report.results.append(CheckResult(
                        "Qdrant", "Vector Count", WARNING,
                        f"Only {n:,} vectors — consider ingesting more PDFs",
                        remedy="python scripts/download_medical_pdfs.py && python scripts/retriever.py",
                    ))
                else:
                    report.results.append(CheckResult(
                        "Qdrant", "Vector Count", WARNING,
                        "Collection exists but has 0 vectors",
                        remedy="python scripts/retriever.py",
                    ))
        except Exception:
            pass

        return report


class SQLiteChecker:
    """Checks SQLite medical database availability, schema, and record counts."""

    EXPECTED_TABLES = ["drugs", "interactions", "lab_reference", "icd_codes"]
    MIN_RECORDS     = {"drugs": 5, "interactions": 3, "lab_reference": 5, "icd_codes": 5}

    def run(self) -> ComponentReport:
        report   = ComponentReport("SQLite Medical DB")
        from src.agent.config import get_config
        cfg = get_config()
        
        db_paths = [
            cfg.sqlite.db_path,
            PROJECT_ROOT / "data" / "sqlite" / "mediguard.db",
            PROJECT_ROOT / "data" / "mediguard.db",
        ]

        # Find the database
        db_path = next((p for p in db_paths if p.exists()), None)

        if db_path is None:
            # Try initializing via SQLiteTool
            try:
                from src.agent.tools.sqlite_tool import get_sqlite_tool
                tool     = get_sqlite_tool()
                ok, msg  = tool.health_check()
                db_path  = next((p for p in db_paths if p.exists()), None)
                if db_path:
                    report.results.append(CheckResult(
                        "SQLite", "Database File", PASS,
                        f"Initialized by SQLiteTool: {db_path.name}"
                    ))
                else:
                    report.results.append(CheckResult(
                        "SQLite", "Database File", FAIL,
                        "Database not created — SQLiteTool initialization failed",
                        remedy="Ensure src/agent/tools/sqlite_tool.py runs without errors",
                    ))
                    return report
            except Exception as exc:
                report.results.append(CheckResult(
                    "SQLite", "Database File", FAIL,
                    f"Database file not found and auto-init failed: {exc}",
                    remedy="Run: python -c \"from src.agent.tools.sqlite_tool import get_sqlite_tool; get_sqlite_tool()\"",
                ))
                return report
        else:
            report.results.append(CheckResult(
                "SQLite", "Database File", PASS,
                f"Database found: {db_path.name} ({db_path.stat().st_size/1024:.0f} KB)"
            ))

        # Connect
        try:
            conn   = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
        except Exception as exc:
            report.results.append(CheckResult(
                "SQLite", "Connection", FAIL, f"Cannot connect: {exc}"
            ))
            return report

        # Schema validation
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        existing_tables = {row[0] for row in cursor.fetchall()}

        missing = [t for t in self.EXPECTED_TABLES if t not in existing_tables]
        if not missing:
            report.results.append(CheckResult(
                "SQLite", "Schema", PASS,
                f"All {len(self.EXPECTED_TABLES)} expected tables present",
                f"Tables: {', '.join(self.EXPECTED_TABLES)}",
            ))
        elif missing:
            report.results.append(CheckResult(
                "SQLite", "Schema", WARNING if len(missing) < len(self.EXPECTED_TABLES) else FAIL,
                f"Missing tables: {', '.join(missing)}",
                remedy="Rebuild database: python -c \"from src.agent.tools.sqlite_tool import get_sqlite_tool; get_sqlite_tool()\"",
            ))

        # Record counts
        total_records = 0
        row_details   = []
        for table in self.EXPECTED_TABLES:
            if table in existing_tables:
                try:
                    cursor.execute(f"SELECT COUNT(*) FROM {table}")
                    n = cursor.fetchone()[0]
                    total_records += n
                    row_details.append(f"{table}:{n}")
                    min_req = self.MIN_RECORDS.get(table, 1)
                    if n < min_req:
                        report.results.append(CheckResult(
                            "SQLite", f"Records ({table})", WARNING,
                            f"Only {n} records in {table} (expected ≥{min_req})",
                            remedy="Check sqlite_tool.py seed_data() method",
                        ))
                except Exception:
                    pass

        if total_records >= 20:
            report.results.append(CheckResult(
                "SQLite", "Record Counts", PASS,
                f"{total_records} total records across all tables",
                " | ".join(row_details),
            ))
        elif total_records > 0:
            report.results.append(CheckResult(
                "SQLite", "Record Counts", WARNING,
                f"Low record count: {total_records} (expected ≥20)",
                " | ".join(row_details),
            ))
        else:
            report.results.append(CheckResult(
                "SQLite", "Record Counts", FAIL,
                "No records in any table — database not seeded",
                remedy="sqlite_tool initializer should seed data automatically",
            ))

        conn.close()
        return report


class VectorSearchChecker:
    """Checks embedding model availability and end-to-end retrieval."""

    def __init__(self, quick: bool = False):
        self._quick = quick

    def run(self) -> ComponentReport:
        report = ComponentReport("Vector Search")

        # 1. SentenceTransformers import
        try:
            import sentence_transformers
            report.results.append(CheckResult(
                "VectorSearch", "SentenceTransformers", PASS,
                f"sentence-transformers {sentence_transformers.__version__} installed",
            ))
        except ImportError:
            report.results.append(CheckResult(
                "VectorSearch", "SentenceTransformers", FAIL,
                "sentence-transformers not installed",
                remedy="pip install sentence-transformers",
            ))
            return report

        # 2. Model cache / loading test
        if not self._quick:
            try:
                from src.agent.config import get_config
                cfg        = get_config()
                model_name = cfg.embedding.model_name
                t0         = time.perf_counter()
                from sentence_transformers import SentenceTransformer
                model      = SentenceTransformer(model_name)
                ms         = (time.perf_counter() - t0) * 1000
                report.results.append(CheckResult(
                    "VectorSearch", "Embedding Model", PASS,
                    f"Model '{model_name}' loaded in {ms:.0f}ms",
                    latency_ms=ms,
                ))

                # 3. Embedding generation test
                t1         = time.perf_counter()
                test_embed = model.encode(["drug interaction metformin"], normalize_embeddings=True)
                ms2        = (time.perf_counter() - t1) * 1000
                dim        = test_embed.shape[1]
                report.results.append(CheckResult(
                    "VectorSearch", "Embedding Generation", PASS,
                    f"Generated {dim}-dim embedding in {ms2:.0f}ms",
                    latency_ms=ms2,
                ))
            except Exception as exc:
                report.results.append(CheckResult(
                    "VectorSearch", "Embedding Model", FAIL,
                    f"Model loading failed: {exc}",
                    remedy="Check internet connection — model downloads on first run",
                ))
                return report
        else:
            report.results.append(CheckResult(
                "VectorSearch", "Embedding Model", SKIP, "Skipped in quick mode"
            ))

        # 4. VectorSearchTool initialization
        try:
            from src.agent.tools.vector_search import get_vector_search_tool
            t3   = time.perf_counter()
            vt   = get_vector_search_tool()
            ok, msg = vt.health_check()
            ms   = (time.perf_counter() - t3) * 1000
            report.results.append(CheckResult(
                "VectorSearch", "Tool Health", PASS if ok else WARNING,
                msg[:80], latency_ms=ms,
            ))
        except Exception as exc:
            report.results.append(CheckResult(
                "VectorSearch", "Tool Health", FAIL,
                f"VectorSearchTool init failed: {exc}",
            ))

        return report


class WebSearchChecker:
    """Checks DuckDuckGo availability and domain trust configuration."""

    def run(self) -> ComponentReport:
        report = ComponentReport("Web Search")

        # 1. duckduckgo_search import
        try:
            import duckduckgo_search
            from duckduckgo_search import DDGS
            report.results.append(CheckResult(
                "WebSearch", "DDG Library", PASS,
                "duckduckgo-search installed"
            ))
        except ImportError:
            report.results.append(CheckResult(
                "WebSearch", "DDG Library", FAIL,
                "duckduckgo-search not installed",
                remedy="pip install duckduckgo-search",
            ))
            return report

        # 2. Live search test with retries
        max_retries = 3
        backoff = 2.0
        success = False
        message = ""
        latency = 0.0
        status = FAIL
        
        for attempt in range(1, max_retries + 1):
            try:
                t0 = time.perf_counter()
                with DDGS(timeout=10) as ddgs:
                    results = list(ddgs.text("metformin type 2 diabetes", max_results=2))
                latency = (time.perf_counter() - t0) * 1000
                
                if results:
                    status = PASS
                    message = f"Search returned {len(results)} results in {latency:.0f}ms"
                    success = True
                    break
                else:
                    status = WARNING
                    message = "DDG reachable but returned 0 results"
                    if attempt < max_retries:
                        time.sleep(backoff * attempt)
            except Exception as exc:
                status = FAIL
                message = f"DDG search failed: {exc}"
                if attempt < max_retries:
                    time.sleep(backoff * attempt)

        report.results.append(CheckResult(
            "WebSearch", "Live DDG Search", status,
            message, latency_ms=latency,
            remedy="Check internet connectivity if FAIL" if status == FAIL else ""
        ))

        # 3. Trusted domain configuration
        try:
            from src.agent.config import get_config
            cfg = get_config()
            n_domains = len(cfg.web_search.trusted_domains)
            if n_domains >= 5:
                report.results.append(CheckResult(
                    "WebSearch", "Domain Filter", PASS,
                    f"{n_domains} trusted medical domains configured",
                ))
            else:
                report.results.append(CheckResult(
                    "WebSearch", "Trusted Domains", WARNING,
                    f"Only {n_domains} trusted domains configured",
                ))
        except Exception as exc:
            report.results.append(CheckResult(
                "WebSearch", "Trusted Domains", WARNING,
                f"Cannot verify domain config: {exc}",
            ))

        return report


class RetrieverChecker:
    """Checks download manifest and index manifest integrity."""

    def run(self) -> ComponentReport:
        report = ComponentReport("PDF Retriever")

        # 1. PDF directory
        pdf_dir  = PROJECT_ROOT / "data" / "medical_pdfs"
        pdfs     = list(pdf_dir.rglob("*.pdf")) if pdf_dir.exists() else []
        n_pdfs   = len(pdfs)
        total_mb = sum(p.stat().st_size for p in pdfs) / (1024 * 1024)

        if n_pdfs >= 5:
            report.results.append(CheckResult(
                "Retriever", "PDF Files", PASS,
                f"{n_pdfs} PDFs downloaded ({total_mb:.1f} MB)",
            ))
        elif n_pdfs > 0:
            report.results.append(CheckResult(
                "Retriever", "PDF Files", WARNING,
                f"Only {n_pdfs} PDFs found — run full download",
                remedy="python scripts/download_medical_pdfs.py",
            ))
        else:
            report.results.append(CheckResult(
                "Retriever", "PDF Files", WARNING,
                "No PDFs downloaded yet",
                remedy="python scripts/download_medical_pdfs.py",
            ))

        # 2. Downloads manifest
        dl_manifest = pdf_dir / "downloads_manifest.json"
        if dl_manifest.exists():
            try:
                data = json.loads(dl_manifest.read_text())
                n_dl = len(data.get("downloads", {}))
                report.results.append(CheckResult(
                    "Retriever", "Downloads Manifest", PASS,
                    f"Manifest valid — {n_dl} documented downloads",
                    f"Path: {dl_manifest}",
                ))
            except Exception as exc:
                report.results.append(CheckResult(
                    "Retriever", "Downloads Manifest", FAIL,
                    f"Manifest corrupted: {exc}",
                ))
        else:
            report.results.append(CheckResult(
                "Retriever", "Downloads Manifest", WARNING,
                "downloads_manifest.json not found",
                remedy="python scripts/download_medical_pdfs.py",
            ))

        # 3. Index manifest
        idx_manifest = PROJECT_ROOT / "data" / "qdrant" / "index_manifest.json"
        if idx_manifest.exists():
            try:
                data    = json.loads(idx_manifest.read_text())
                n_idx   = len(data.get("indexed", {}))
                entries = list(data.get("indexed", {}).values())
                n_chunks = sum(e.get("chunk_count", 0) for e in entries)
                report.results.append(CheckResult(
                    "Retriever", "Index Manifest", PASS,
                    f"{n_idx} PDFs indexed → {n_chunks:,} chunks",
                ))
            except Exception as exc:
                report.results.append(CheckResult(
                    "Retriever", "Index Manifest", FAIL,
                    f"Index manifest corrupted: {exc}",
                ))
        else:
            report.results.append(CheckResult(
                "Retriever", "Index Manifest", WARNING,
                "index_manifest.json not found — no PDFs ingested",
                remedy="python scripts/retriever.py",
            ))

        # 4. PyMuPDF
        try:
            import fitz
            report.results.append(CheckResult(
                "Retriever", "PyMuPDF", PASS,
                f"PyMuPDF {fitz.__version__} available",
            ))
        except ImportError:
            report.results.append(CheckResult(
                "Retriever", "PyMuPDF", FAIL,
                "PyMuPDF not installed",
                remedy="pip install pymupdf",
            ))

        return report


class AgentPipelineChecker:
    """Checks end-to-end agent pipeline imports and initialization."""

    COMPONENTS = [
        ("Router",       "src.agent.router",       "get_router"),
        ("Executor",     "src.agent.executor",     "get_executor"),
        ("Generator",    "src.agent.generator",    "get_generator"),
        ("Validator",    "src.agent.validator",    "get_validator"),
        ("Orchestrator", "src.agent.orchestrator", "get_orchestrator"),
    ]

    def run(self) -> ComponentReport:
        report = ComponentReport("Agent Pipeline")

        # 1. Check each component import + init
        for name, module_path, factory_fn in self.COMPONENTS:
            try:
                t0     = time.perf_counter()
                module = __import__(module_path, fromlist=[factory_fn])
                factory = getattr(module, factory_fn, None)
                if factory is None:
                    report.results.append(CheckResult(
                        "Pipeline", name, WARNING,
                        f"Module imports OK but {factory_fn}() not found",
                    ))
                    continue

                instance = factory()
                ms       = (time.perf_counter() - t0) * 1000

                if instance is not None:
                    report.results.append(CheckResult(
                        "Pipeline", name, PASS,
                        f"{name} initialized in {ms:.0f}ms",
                        latency_ms=ms,
                    ))
                else:
                    report.results.append(CheckResult(
                        "Pipeline", name, FAIL,
                        f"{factory_fn}() returned None",
                    ))
            except Exception as exc:
                report.results.append(CheckResult(
                    "Pipeline", name, FAIL,
                    f"{name} initialization failed: {str(exc)[:80]}",
                    remedy=f"Check {module_path}.py for errors",
                ))

        # 2. Full orchestrator health check
        try:
            from src.agent.orchestrator import get_orchestrator
            orch          = get_orchestrator()
            ok, hc_results = orch.health_check()
            n_ok          = sum(1 for ok_v, _ in hc_results.values() if ok_v)
            n_total       = len(hc_results)
            status        = PASS if ok else (WARNING if n_ok >= n_total // 2 else FAIL)
            report.results.append(CheckResult(
                "Pipeline", "Orchestrator Health", status,
                f"{n_ok}/{n_total} sub-components healthy",
                detail=" | ".join(
                    f"{k}:{'✓' if ok_v else '✗'}"
                    for k, (ok_v, _) in hc_results.items()
                )[:100],
            ))
        except Exception as exc:
            report.results.append(CheckResult(
                "Pipeline", "Orchestrator Health", FAIL,
                f"Orchestrator health check failed: {str(exc)[:80]}",
            ))

        # 3. Models / config import
        for module_name in ["src.agent.models", "src.agent.config"]:
            try:
                __import__(module_name)
                report.results.append(CheckResult(
                    "Pipeline", f"Import: {module_name.split('.')[-1]}", PASS,
                    f"{module_name} imports successfully",
                ))
            except Exception as exc:
                report.results.append(CheckResult(
                    "Pipeline", f"Import: {module_name.split('.')[-1]}", FAIL,
                    f"Import error: {exc}",
                    remedy=f"Check {module_name.replace('.', '/')}.py",
                ))

        return report


class DependencyChecker:
    """Checks all required Python packages are installed."""

    REQUIRED = [
        ("streamlit",             "streamlit"),
        ("httpx",                 "httpx"),
        ("pydantic",              "pydantic"),
        ("loguru",                "loguru"),
        ("qdrant_client",         "qdrant-client"),
        ("sentence_transformers", "sentence-transformers"),
        ("duckduckgo_search",     "duckduckgo-search"),
        ("fitz",                  "pymupdf"),
    ]

    def run(self) -> ComponentReport:
        report   = ComponentReport("Python Dependencies")
        missing  = []
        for import_name, pkg_name in self.REQUIRED:
            try:
                mod = __import__(import_name)
                ver = getattr(mod, "__version__", "?")
                report.results.append(CheckResult(
                    "Deps", pkg_name, PASS, f"{pkg_name} {ver} installed"
                ))
            except ImportError:
                missing.append(pkg_name)
                report.results.append(CheckResult(
                    "Deps", pkg_name, FAIL,
                    f"{pkg_name} not installed",
                    remedy=f"pip install {pkg_name}",
                ))
        return report


# ===========================================================================
# HEALTH CHECK ORCHESTRATOR
# ===========================================================================

class HealthChecker:
    """
    Orchestrates all component health checks and produces a unified report.
    """

    def __init__(self, quick: bool = False, components: list[str] | None = None):
        self._quick      = quick
        self._components = components  # None = all
        self._checkers   = {
            "dependencies": DependencyChecker,
            "ollama":       lambda: OllamaChecker(quick=quick),
            "qdrant":       QdrantChecker,
            "sqlite":       SQLiteChecker,
            "vector":       lambda: VectorSearchChecker(quick=quick),
            "web":          WebSearchChecker,
            "retriever":    RetrieverChecker,
            "pipeline":     AgentPipelineChecker,
        }

    def run(self) -> list[ComponentReport]:
        selected = self._components or list(self._checkers.keys())
        reports  = []

        for key in selected:
            if key not in self._checkers:
                continue
            checker_factory = self._checkers[key]
            checker         = checker_factory() if callable(checker_factory) else checker_factory
            if not hasattr(checker, 'run'):
                checker = checker()
            reports.append(checker.run())

        return reports


# ===========================================================================
# REPORT PRINTER
# ===========================================================================

def print_banner():
    print(f"\n{C.BOLD}{C.CYAN}{'═'*65}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  MediGuard AI — Production Health Check{C.RESET}")
    print(f"{C.GRAY}  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'═'*65}{C.RESET}\n")


def print_component_report(report: ComponentReport) -> None:
    status_color = {PASS: C.GREEN, WARNING: C.YELLOW, FAIL: C.RED, SKIP: C.GRAY}
    c = status_color.get(report.status, C.RESET)

    print(f"\n{C.BOLD}  {report.name}{C.RESET}  {c}[{report.status}]{C.RESET}")
    print(f"  {'─'*55}")

    for result in report.results:
        icon   = result.icon
        rc     = result.color
        status = f"[{result.status:<7}]"
        lat    = f" {C.GRAY}{result.latency_ms:.0f}ms{C.RESET}" if result.latency_ms > 0 else ""
        print(f"  {rc}{icon} {status}{C.RESET}  {result.check:<28} {result.message[:42]}{lat}")

        if result.detail and len(result.detail) > 0:
            print(f"  {C.GRAY}{'':>10}{result.detail[:58]}{C.RESET}")

        if result.remedy and result.status in (FAIL, WARNING):
            print(f"  {C.YELLOW}{'':>10}→ {result.remedy[:58]}{C.RESET}")


def print_summary(reports: list[ComponentReport], elapsed: float) -> tuple[int, int, int]:
    """Print summary table. Returns (pass, warn, fail) counts."""
    n_pass = n_warn = n_fail = 0

    print(f"\n\n{C.BOLD}{'═'*65}{C.RESET}")
    print(f"{C.BOLD}  Summary{C.RESET}")
    print(f"  {'─'*55}")

    for report in reports:
        s       = report.status
        c       = {PASS: C.GREEN, WARNING: C.YELLOW, FAIL: C.RED}.get(s, C.GRAY)
        p, w, f = report.pass_count, report.warn_count, report.fail_count
        line    = f"  {c}{'■':<3}{C.RESET} {report.name:<30} {c}[{s}]{C.RESET}  {C.GRAY}{p}✓ {w}⚠ {f}✗{C.RESET}"
        print(line)

        if s == PASS:    n_pass += 1
        elif s == WARNING: n_warn += 1
        else:            n_fail += 1

    print(f"\n  {'─'*55}")
    print(f"  Components:  {C.GREEN}{n_pass} PASS{C.RESET}  {C.YELLOW}{n_warn} WARNING{C.RESET}  {C.RED}{n_fail} FAIL{C.RESET}")
    print(f"  Elapsed:     {elapsed:.1f}s")

    if n_fail == 0 and n_warn == 0:
        verdict = f"{C.GREEN}{C.BOLD}  ✓ SYSTEM READY — All components healthy{C.RESET}"
        print(f"\n{verdict}")
        print(f"  {C.GRAY}Run: streamlit run streamlit_app.py{C.RESET}")
    elif n_fail == 0:
        verdict = f"{C.YELLOW}{C.BOLD}  ⚠ PARTIALLY READY — Core functional, some warnings{C.RESET}"
        print(f"\n{verdict}")
        print(f"  {C.GRAY}Web search or vector search may be limited — chat still works{C.RESET}")
    else:
        verdict = f"{C.RED}{C.BOLD}  ✗ NOT READY — {n_fail} component(s) require attention{C.RESET}"
        print(f"\n{verdict}")
        print(f"  {C.GRAY}Fix FAIL items above, then re-run: python scripts/health_check.py{C.RESET}")

    print(f"{C.BOLD}{'═'*65}{C.RESET}\n")
    return n_pass, n_warn, n_fail


def print_fix_guide(reports: list[ComponentReport]) -> None:
    """Print consolidated fix guide for all failed/warned checks."""
    remedies = [
        (r.status, r.component, r.check, r.remedy)
        for report in reports
        for r in report.results
        if r.status in (FAIL, WARNING) and r.remedy
    ]

    if not remedies:
        return

    print(f"\n{C.BOLD}  Quick Fix Guide{C.RESET}")
    print(f"  {'─'*55}")

    fails   = [(c, ch, rem) for s, c, ch, rem in remedies if s == FAIL]
    warns   = [(c, ch, rem) for s, c, ch, rem in remedies if s == WARNING]

    if fails:
        print(f"\n  {C.RED}FAIL — Fix these first:{C.RESET}")
        for comp, check, remedy in fails:
            print(f"  {C.RED}✗{C.RESET} [{comp} / {check}]")
            print(f"    {C.YELLOW}$ {remedy}{C.RESET}")

    if warns:
        print(f"\n  {C.YELLOW}WARNING — Optional improvements:{C.RESET}")
        for comp, check, remedy in warns[:5]:
            print(f"  {C.YELLOW}⚠{C.RESET} [{comp} / {check}]")
            print(f"    {C.GRAY}$ {remedy}{C.RESET}")


# ===========================================================================
# JSON OUTPUT
# ===========================================================================

def output_json(reports: list[ComponentReport], elapsed: float) -> None:
    """Output machine-readable JSON report to stdout."""
    data = {
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "elapsed_s":    round(elapsed, 2),
        "overall":      FAIL if any(r.status == FAIL for r in reports) else
                        WARNING if any(r.status == WARNING for r in reports) else PASS,
        "components":   [
            {
                "name":   r.name,
                "status": r.status,
                "checks": [c.to_dict() for c in r.results],
            }
            for r in reports
        ],
    }
    print(json.dumps(data, indent=2, default=str))


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="health_check.py",
        description="MediGuard AI — Production health check and readiness verifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/health_check.py              # Full check
  python scripts/health_check.py --quick      # Skip slow inference tests
  python scripts/health_check.py --json       # Machine-readable JSON
  python scripts/health_check.py --fix        # Show fix guide
  python scripts/health_check.py --component ollama sqlite
        """,
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Skip inference and embedding tests (faster, ~5s vs ~30s)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output machine-readable JSON instead of formatted text",
    )
    parser.add_argument(
        "--fix", action="store_true",
        help="Show consolidated fix guide for all issues",
    )
    parser.add_argument(
        "--component", nargs="+",
        choices=["dependencies","ollama","qdrant","sqlite","vector","web","retriever","pipeline"],
        help="Check only specific components",
    )
    return parser.parse_args()


def main() -> int:
    args    = parse_args()
    t_start = time.perf_counter()

    checker = HealthChecker(
        quick=args.quick,
        components=args.component,
    )

    if not args.json:
        print_banner()
        mode_parts = []
        if args.quick:     mode_parts.append("quick mode")
        if args.component: mode_parts.append(f"components: {', '.join(args.component)}")
        if mode_parts:
            print(f"  {C.GRAY}Mode: {' | '.join(mode_parts)}{C.RESET}")
        print(f"  {C.GRAY}Project: {PROJECT_ROOT}{C.RESET}")

    reports = checker.run()
    elapsed = time.perf_counter() - t_start

    if args.json:
        output_json(reports, elapsed)
        overall = "FAIL" if any(r.status == FAIL for r in reports) else \
                  "WARNING" if any(r.status == WARNING for r in reports) else "PASS"
        return 0 if overall == "PASS" else (2 if overall == "WARNING" else 1)

    # Formatted output
    for report in reports:
        print_component_report(report)

    n_pass, n_warn, n_fail = print_summary(reports, elapsed)

    if args.fix:
        print_fix_guide(reports)

    if n_fail > 0:   return 1
    if n_warn > 0:   return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
