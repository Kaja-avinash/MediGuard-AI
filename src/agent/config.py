"""
MediGuard AI — Centralized Application Configuration
======================================================
Single source of truth for all system parameters, prompt templates,
routing rules, validation thresholds, and UI settings.

Architecture:
  - Typed dataclasses grouped by component (no magic numbers scattered in code)
  - Environment variables loaded via python-dotenv (never hardcoded)
  - PromptLibrary: modular, parameterized prompt templates for each agent role
  - AppConfig singleton: assembled once at import time, shared via `get_config()`
  - RoutingRules: deterministic fallback routing when LLM confidence is low

Import pattern (recommended):
    from src.agent.config import get_config
    cfg = get_config()
    model = cfg.ollama.model

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: load .env before any os.getenv() call
# ---------------------------------------------------------------------------
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_ENV_FILE, override=False)

logger = logging.getLogger(__name__)


# ===========================================================================
# HELPER UTILITIES
# ===========================================================================


def _get_config_value(key: str) -> str | None:
    """Read a configuration value from environment or Streamlit secrets."""
    val = os.getenv(key)
    if val is not None:
        return val
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return None


def _env_str(key: str, default: str) -> str:
    """Read a string env var with a typed default."""
    val = _get_config_value(key)
    return val.strip() if val is not None else default


def _env_int(key: str, default: int) -> int:
    """Read an integer env var with a typed default."""
    val = _get_config_value(key)
    if val is None:
        return default
    raw = val.strip()
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Config: %s=%r is not a valid int; using default %d", key, raw, default
        )
        return default


def _env_float(key: str, default: float) -> float:
    """Read a float env var with a typed default."""
    val = _get_config_value(key)
    if val is None:
        return default
    raw = val.strip()
    try:
        return float(raw)
    except ValueError:
        logger.warning(
            "Config: %s=%r is not a valid float; using default %.2f", key, raw, default
        )
        return default


def _env_bool(key: str, default: bool) -> bool:
    """Read a boolean env var ('true'/'false', case-insensitive)."""
    val = _get_config_value(key)
    if val is None:
        return default
    raw = val.strip().lower()
    return raw in ("1", "true", "yes", "on")


def _env_path(key: str, default: str) -> Path:
    """Read a path env var and resolve it relative to project root (MediGuard-AI)."""
    val = _get_config_value(key)
    raw = val.strip() if val is not None else default
    path = Path(raw)
    if not path.is_absolute():
        # __file__ is at MediGuard-AI/src/agent/config.py
        # parents[0] = src/agent, parents[1] = src, parents[2] = MediGuard-AI
        path = Path(__file__).resolve().parents[2] / path
    return path


def _env_list(key: str, default: str, sep: str = ",") -> list[str]:
    """Read a delimited list env var."""
    val = _get_config_value(key)
    raw = val.strip() if val is not None else default
    return [item.strip() for item in raw.split(sep) if item.strip()]


# ===========================================================================
# COMPONENT CONFIGURATION DATACLASSES
# ===========================================================================


@dataclass(frozen=True)
class OllamaConfig:
    """
    Configuration for the Ollama local LLM server.
    Consumed by: generator.py, router.py, validator.py
    """

    base_url: str = field(
        default_factory=lambda: _env_str("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    model: str = field(default_factory=lambda: _env_str("OLLAMA_MODEL", "qwen2.5"))
    fallback_model: str = field(
        default_factory=lambda: _env_str("OLLAMA_FALLBACK_MODEL", "qwen2.5:7b")
    )
    temperature: float = field(
        default_factory=lambda: _env_float("OLLAMA_TEMPERATURE", 0.1)
    )
    top_p: float = field(default_factory=lambda: _env_float("OLLAMA_TOP_P", 0.9))
    max_tokens: int = field(default_factory=lambda: _env_int("OLLAMA_MAX_TOKENS", 2048))
    timeout_seconds: int = field(
        default_factory=lambda: _env_int("OLLAMA_TIMEOUT_SECONDS", 120)
    )

    # Generation options forwarded directly to Ollama API
    @property
    def generation_options(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "num_predict": self.max_tokens,
        }

    @property
    def chat_endpoint(self) -> str:
        return f"{self.base_url}/api/chat"

    @property
    def generate_endpoint(self) -> str:
        return f"{self.base_url}/api/generate"

    @property
    def tags_endpoint(self) -> str:
        return f"{self.base_url}/api/tags"


@dataclass(frozen=True)
class GeminiConfig:
    """
    Configuration for the Google Gemini API (REST mode).
    Consumed by: generator.py, router.py, validator.py
    """

    api_key: str = field(
        default_factory=lambda: _env_str("GEMINI_API_KEY", "")
    )
    model: str = field(
        default_factory=lambda: _env_str("GEMINI_MODEL", "gemini-1.5-flash")
    )
    temperature: float = field(
        default_factory=lambda: _env_float("GEMINI_TEMPERATURE", 0.1)
    )
    top_p: float = field(
        default_factory=lambda: _env_float("GEMINI_TOP_P", 0.95)
    )
    max_tokens: int = field(
        default_factory=lambda: _env_int("GEMINI_MAX_TOKENS", 2048)
    )
    timeout_seconds: int = field(
        default_factory=lambda: _env_int("GEMINI_TIMEOUT_SECONDS", 120)
    )
    api_url: str = field(
        default_factory=lambda: _env_str("GEMINI_API_URL", "https://generativelanguage.googleapis.com/v1beta")
    )
    gemini_debug: bool = field(
        default_factory=lambda: _env_bool("GEMINI_DEBUG", False)
    )

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class QdrantConfig:
    """
    Configuration for the Qdrant vector database.
    Consumed by: vector_search.py, retriever.py
    """

    mode: str = field(default_factory=lambda: _env_str("QDRANT_MODE", "local"))
    local_path: Path = field(
        default_factory=lambda: _env_path("QDRANT_LOCAL_PATH", "./data/qdrant")
    )
    host: str = field(default_factory=lambda: _env_str("QDRANT_HOST", "localhost"))
    port: int = field(default_factory=lambda: _env_int("QDRANT_PORT", 6333))
    grpc_port: int = field(default_factory=lambda: _env_int("QDRANT_GRPC_PORT", 6334))
    collection_name: str = field(
        default_factory=lambda: _env_str(
            "QDRANT_COLLECTION_NAME", "mediguard_medical_docs"
        )
    )
    vector_size: int = field(
        default_factory=lambda: _env_int("QDRANT_VECTOR_SIZE", 384)
    )
    top_k: int = field(default_factory=lambda: _env_int("QDRANT_TOP_K", 5))
    score_threshold: float = field(
        default_factory=lambda: _env_float("QDRANT_SCORE_THRESHOLD", 0.35)
    )

    @property
    def is_local(self) -> bool:
        return self.mode.lower() == "local"

    @property
    def distance_metric(self) -> str:
        """Cosine similarity — optimal for sentence-transformers embeddings."""
        return "Cosine"


@dataclass(frozen=True)
class EmbeddingConfig:
    """
    Configuration for the SentenceTransformers embedding model.
    Consumed by: vector_search.py, retriever.py
    """

    model_name: str = field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    batch_size: int = field(
        default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 32)
    )
    cache_folder: Path = field(
        default_factory=lambda: _env_path(
            "EMBEDDING_CACHE_FOLDER", "./data/embedding_cache"
        )
    )
    normalize_embeddings: bool = True  # Required for correct cosine similarity
    show_progress_bar: bool = False  # Suppressed in production


@dataclass(frozen=True)
class SQLiteConfig:
    """
    Configuration for the SQLite medical knowledge database.
    Consumed by: sqlite_tool.py
    """

    db_path: Path = field(
        default_factory=lambda: _env_path(
            "SQLITE_DB_PATH", "./data/sqlite/mediguard.db"
        )
    )
    enforce_fk: bool = field(
        default_factory=lambda: _env_bool("SQLITE_ENFORCE_FOREIGN_KEYS", True)
    )
    max_results: int = field(default_factory=lambda: _env_int("SQLITE_MAX_RESULTS", 10))
    timeout_seconds: float = 10.0
    check_same_thread: bool = False  # Required for multi-threaded Streamlit

    @property
    def connection_string(self) -> str:
        return str(self.db_path)


@dataclass(frozen=True)
class WebSearchConfig:
    """
    Configuration for DuckDuckGo web search.
    Consumed by: web_search.py
    """

    max_results: int = field(
        default_factory=lambda: _env_int("WEB_SEARCH_MAX_RESULTS", 5)
    )
    timeout: int = field(default_factory=lambda: _env_int("WEB_SEARCH_TIMEOUT", 10))
    region: str = field(default_factory=lambda: _env_str("WEB_SEARCH_REGION", "wt-wt"))

    # Trusted medical domains for result credibility scoring
    trusted_domains: list[str] = field(
        default_factory=lambda: _env_list(
            "WEB_SEARCH_SAFE_DOMAINS",
            "nih.gov,who.int,cdc.gov,mayoclinic.org,medlineplus.gov,"
            "pubmed.ncbi.nlm.nih.gov,jamanetwork.com,nejm.org,thelancet.com,bmj.com,"
            "acc.org,heart.org,diabetes.org,kdigo.org,escardio.org,uptodate.com",
        )
    )

    # Scoring boost for results from trusted domains
    trust_score_boost: float = 0.20
    # Minimum content length to include a result (chars)
    min_content_length: int = 50

    def is_trusted_domain(self, url: str) -> bool:
        """Check if a URL originates from a trusted medical domain."""
        url_lower = url.lower()
        return any(domain in url_lower for domain in self.trusted_domains)


@dataclass(frozen=True)
class PDFConfig:
    """
    Configuration for the PDF ingestion pipeline.
    Consumed by: retriever.py, download_pdfs.py
    """

    source_dir: Path = field(
        default_factory=lambda: _env_path("PDF_SOURCE_DIR", "./data/medical_pdfs")
    )
    chunk_size: int = field(default_factory=lambda: _env_int("PDF_CHUNK_SIZE", 512))
    chunk_overlap: int = field(
        default_factory=lambda: _env_int("PDF_CHUNK_OVERLAP", 64)
    )
    min_chunk_length: int = field(
        default_factory=lambda: _env_int("PDF_MIN_CHUNK_LENGTH", 100)
    )

    @property
    def effective_chunk_size(self) -> int:
        """Characters per chunk after accounting for overlap."""
        return self.chunk_size - self.chunk_overlap


@dataclass(frozen=True)
class AgentConfig:
    """
    Core agentic loop configuration.
    Consumed by: orchestrator.py, router.py, executor.py
    """

    max_retries: int = field(default_factory=lambda: _env_int("AGENT_MAX_RETRIES", 1))
    max_parallel_workers: int = field(
        default_factory=lambda: _env_int("AGENT_MAX_PARALLEL_WORKERS", 4)
    )
    parallel_tools: bool = field(
        default_factory=lambda: _env_bool("AGENT_PARALLEL_TOOLS", True)
    )
    tool_timeout: int = field(
        default_factory=lambda: _env_int("AGENT_TOOL_TIMEOUT", 30)
    )
    trace_enabled: bool = field(
        default_factory=lambda: _env_bool("AGENT_TRACE_ENABLED", True)
    )
    query_rewrite_enabled: bool = field(
        default_factory=lambda: _env_bool("AGENT_QUERY_REWRITE", True)
    )

    # Evidence assembly
    max_evidence_items: int = 3  # Max items sent to generator context
    max_context_chars: int = 6000  # Hard cap on total evidence context length

    # Generator LLM call parameters
    generator_temperature: float = 0.3  # Balanced creativity and grounding

    # Router LLM call parameters (separate from generation)
    router_temperature: float = 0.05  # Near-deterministic routing
    router_max_tokens: int = 512  # Routing response is compact JSON

    # Fallback: if LLM routing fails, use keyword-based tool selection
    fallback_to_keyword_routing: bool = True


@dataclass(frozen=True)
class ValidationConfig:
    """
    Thresholds and logic for the self-correction validator.
    Consumed by: validator.py
    """

    # Per-check minimum thresholds
    groundedness_min: float = field(
        default_factory=lambda: _env_float("VALIDATION_GROUNDEDNESS_MIN", 0.60)
    )
    completeness_min: float = field(
        default_factory=lambda: _env_float("VALIDATION_COMPLETENESS_MIN", 0.60)
    )
    safety_fail_threshold: float = 0.80  # Safety is non-negotiable; higher floor

    # LLM-assisted validation
    llm_assisted_enabled: bool = field(
        default_factory=lambda: _env_bool("VALIDATION_LLM_ASSISTED", False)
    )

    # Overall confidence thresholds
    confidence_pass: float = field(
        default_factory=lambda: _env_float("AGENT_CONFIDENCE_THRESHOLD_PASS", 0.75)
    )
    confidence_retry: float = field(
        default_factory=lambda: _env_float("AGENT_CONFIDENCE_THRESHOLD_RETRY", 0.50)
    )
    # Below confidence_retry → FAIL

    # Weighted scoring
    score_weights: dict[str, float] = field(
        default_factory=lambda: {
            "groundedness": 0.50,
            "safety": 0.20,
            "completeness": 0.20,
            "citations": 0.10,
        }
    )

    # Safety: phrases that trigger automatic FAIL regardless of score
    unsafe_patterns: list[str] = field(
        default_factory=lambda: [
            "you should definitely take",
            "guaranteed to cure",
            "100% effective",
            "no side effects",
            "ignore your doctor",
            "stop your medication",
            "self-diagnose",
            "i am certain you have",
        ]
    )

    # Validator LLM call parameters
    validator_temperature: float = 0.05
    validator_max_tokens: int = 768

    def compute_overall_confidence(
        self,
        groundedness: float,
        safety: float,
        completeness: float,
        citations: float = 0.0,
    ) -> float:
        """
        Compute weighted confidence score from validation dimensions.
        """
        weights = self.score_weights
        score = (
            groundedness * weights.get("groundedness", 0.50)
            + safety * weights.get("safety", 0.20)
            + completeness * weights.get("completeness", 0.20)
            + citations * weights.get("citations", 0.10)
        )
        return round(max(0.0, min(1.0, score)), 4)

    def determine_verdict(self, confidence: float, safety_score: float) -> str:
        """
        Map confidence score to a ValidationVerdict string.

        Safety override: if safety_score < safety_fail_threshold, always FAIL
        regardless of overall confidence.
        """
        if safety_score < self.safety_fail_threshold:
            return "FAIL"
        if confidence >= self.confidence_pass:
            return "PASS"
        if confidence >= self.confidence_retry:
            return "RETRY"
        return "FAIL"


@dataclass(frozen=True)
class HealthCheckConfig:
    """
    Configuration for the startup and sidebar health check.
    Consumed by: health_check.py, streamlit_app.py
    """

    timeout: int = field(default_factory=lambda: _env_int("HEALTH_CHECK_TIMEOUT", 5))
    retry: bool = field(default_factory=lambda: _env_bool("HEALTH_CHECK_RETRY", True))
    retry_count: int = field(
        default_factory=lambda: _env_int("HEALTH_CHECK_RETRY_COUNT", 3)
    )
    retry_delay: float = 2.0  # Seconds between health check retries


@dataclass(frozen=True)
class LoggingConfig:
    """
    Structured logging configuration.
    Consumed by: all modules via loguru
    """

    level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO"))
    file_path: Path | None = field(
        default_factory=lambda: (
            _env_path("LOG_FILE_PATH", "./data/logs/mediguard.log")
            if os.getenv("LOG_FILE_PATH")
            else None
        )
    )
    rotation: str = field(default_factory=lambda: _env_str("LOG_ROTATION", "10 MB"))
    trace_log_dir: Path = field(
        default_factory=lambda: _env_path("AGENT_TRACE_LOG_DIR", "./data/logs/traces")
    )
    serialize_traces: bool = True  # Write AgentTrace as JSONL


@dataclass(frozen=True)
class UIConfig:
    """
    Streamlit dashboard and animation configuration.
    Consumed by: streamlit_app.py
    """

    app_title: str = field(
        default_factory=lambda: _env_str("APP_TITLE", "MediGuard AI")
    )
    app_subtitle: str = field(
        default_factory=lambda: _env_str(
            "APP_SUBTITLE", "Clinical Intelligence Platform"
        )
    )
    debug_mode: bool = field(default_factory=lambda: _env_bool("UI_DEBUG_MODE", False))
    show_trace: bool = field(default_factory=lambda: _env_bool("UI_SHOW_TRACE", True))
    show_evidence: bool = field(
        default_factory=lambda: _env_bool("UI_SHOW_EVIDENCE", True)
    )
    max_history: int = field(default_factory=lambda: _env_int("UI_MAX_HISTORY", 50))
    animation_speed: float = field(
        default_factory=lambda: _env_float("UI_ANIMATION_SPEED", 1.0)
    )

    # Sidebar quick-test queries (pre-filled on button click)
    quick_test_queries: list[dict[str, str]] = field(
        default_factory=lambda: [
            {
                "label": "💊 Drug Interactions",
                "query": "What are the interactions between warfarin and aspirin?",
            },
            {
                "label": "🧪 Lab References",
                "query": "What are the normal reference ranges for serum creatinine?",
            },
            {
                "label": "🏥 ICD-10 Code",
                "query": "What is the ICD-10 code for Type 2 diabetes mellitus?",
            },
            {
                "label": "💉 CKD Drug Dosing",
                "query": "How should metformin dosing be adjusted in chronic kidney disease?",
            },
            {
                "label": "📋 Diabetes Guidelines",
                "query": "What are the latest ADA guidelines for HbA1c targets in Type 2 diabetes?",
            },
            {
                "label": "🫀 Heart Failure Guidelines",
                "query": "What are the ESC 2023 recommendations for heart failure with reduced ejection fraction?",
            },
            {
                "label": "🫁 COPD Management",
                "query": "What is the GOLD guideline recommended treatment algorithm for COPD?",
            },
            {
                "label": "🩺 Hypertension Treatment",
                "query": "What are the first-line antihypertensive agents recommended by JNC 8?",
            },
        ]
    )

    # Trace timeline step names (must match orchestrator step ordering)
    trace_step_labels: list[str] = field(
        default_factory=lambda: [
            "User Query",
            "Router",
            "Tool Selection",
            "Tool Execution",
            "Evidence Merge",
            "Generator",
            "Validator",
            "Final Response",
        ]
    )

    # KPI dashboard metric labels
    kpi_labels: list[dict[str, str]] = field(
        default_factory=lambda: [
            {"key": "pdfs_indexed", "label": "PDFs Indexed", "icon": "📄"},
            {"key": "vector_chunks", "label": "Vector Embeddings", "icon": "🧠"},
            {"key": "medical_sources", "label": "Medical Sources", "icon": "🏥"},
            {"key": "active_tools", "label": "Active Tools", "icon": "🔧"},
            {"key": "confidence_avg", "label": "Avg Confidence", "icon": "📊"},
            {"key": "db_records", "label": "SQLite Records", "icon": "🗄️"},
        ]
    )

    # Page layout
    page_icon: str = "🧬"
    layout: str = "wide"
    sidebar_state: str = "expanded"


@dataclass(frozen=True)
class PerformanceConfig:
    """
    System-wide performance limits and timeouts.
    Prevents runaway operations from blocking the UI.
    """

    # Context assembly
    max_evidence_context_chars: int = 6000  # Hard limit for LLM context injection
    max_context_chars: int = 6000  # Alias for generator compatibility
    max_chars_per_chunk: int = 1000  # Max chars per evidence item in prompt
    max_evidence_items: int = 3  # Max evidence items overall
    max_evidence_items_generator: int = 3  # Max evidence items passed to generator
    max_evidence_items_validator: int = 3  # Max items validator checks against

    # LLM parameters
    max_generate_tokens: int = 512

    # LLM streaming
    stream_responses: bool = False  # Streaming disabled for validation stability

    # Web search
    web_search_timeout: int = 10
    web_snippet_max_chars: int = 600  # Max chars per web result snippet

    # SQLite
    sql_query_max_rows: int = 10

    # Qdrant
    vector_top_k: int = 3

    # Evidence ranking
    duplicate_similarity_threshold: float = 0.92  # Cosine sim above this = duplicate


# ===========================================================================
# ROUTING RULES
# ===========================================================================


@dataclass(frozen=True)
class RoutingRules:
    """
    Keyword-based fallback routing rules used when LLM routing is unavailable
    or when the router's confidence is below the minimum threshold.

    These rules are also used to validate the LLM's tool selection.
    Format: { intent_keyword_group: [required_tools] }
    """

    # Minimum LLM confidence in intent classification before falling back to keywords
    min_routing_confidence: float = 0.60

    # Keyword sets mapped to primary tools
    # Keys are tuples of lowercase trigger words; values are ToolName string values
    keyword_routing_map: dict[tuple[str, ...], list[str]] = field(
        default_factory=lambda: {
            # Drug interactions → SQLite (structured interaction table)
            (
                "interact",
                "interaction",
                "interactions",
                "combined with",
                "taken with",
                "mixing",
                "contraindicated",
            ): ["sqlite"],
            # Drug lookup → SQLite + Vector
            (
                "drug",
                "medication",
                "medicine",
                "tablet",
                "capsule",
                "pill",
                "dosage",
                "dose",
                "dosing",
                "mg",
                "mcg",
            ): ["sqlite", "vector_search"],
            # Lab values → SQLite
            (
                "lab",
                "laboratory",
                "blood test",
                "serum",
                "plasma",
                "urine",
                "reference range",
                "normal range",
                "CBC",
                "BMP",
                "CMP",
                "creatinine",
                "hemoglobin",
                "platelet",
                "WBC",
                "RBC",
                "ALT",
                "AST",
                "TSH",
                "HbA1c",
            ): ["sqlite"],
            # ICD codes → SQLite
            (
                "ICD",
                "ICD-10",
                "ICD-9",
                "diagnosis code",
                "billing code",
                "classification code",
            ): ["sqlite"],
            # Clinical guidelines → Vector + Web
            (
                "guideline",
                "guidelines",
                "recommendation",
                "recommendations",
                "protocol",
                "best practice",
                "standard of care",
                "ACC",
                "AHA",
                "ESC",
                "ADA",
                "KDIGO",
                "GOLD",
                "JNC",
                "WHO recommendation",
            ): ["vector_search", "web_search"],
            # Latest / recent news → Web
            (
                "latest",
                "recent",
                "new",
                "2024",
                "2025",
                "current",
                "updated",
                "emerging",
                "breakthrough",
                "trial results",
                "FDA approved",
                "just approved",
            ): ["web_search"],
            # Disease treatment → Vector
            (
                "treatment",
                "therapy",
                "manage",
                "management",
                "treat",
                "first-line",
                "second-line",
                "prognosis",
                "pathophysiology",
                "mechanism",
                "etiology",
            ): ["vector_search"],
            # CKD / renal → Vector + SQLite
            (
                "kidney",
                "renal",
                "CKD",
                "GFR",
                "eGFR",
                "dialysis",
                "nephrology",
                "creatinine clearance",
                "KDIGO",
            ): ["vector_search", "sqlite"],
        }
    )

    def resolve_tools(self, query: str) -> list[str]:
        """
        Keyword-based tool selection. Returns a list of ToolName values.
        If no keywords match, defaults to vector_search as the safest fallback.
        """
        query_lower = query.lower()
        matched_tools: set[str] = set()

        for keywords, tools in self.keyword_routing_map.items():
            if any(kw in query_lower for kw in keywords):
                matched_tools.update(tools)

        return list(matched_tools) if matched_tools else ["vector_search"]


# ===========================================================================
# PROMPT LIBRARY
# ===========================================================================


class PromptLibrary:
    """
    Centralized repository of all LLM prompt templates used in MediGuard AI.

    Design principles:
      - Every prompt is a class-level constant (easy to inspect and test)
      - Builder methods inject runtime values into templates
      - Prompts enforce structured JSON output where needed
      - Medical safety disclaimers are baked in at the system level
      - Prompts are versioned via PROMPT_VERSION for experiment tracking
    """

    PROMPT_VERSION: Final[str] = "1.0.0"

    # -----------------------------------------------------------------------
    # ROUTER SYSTEM PROMPT
    # -----------------------------------------------------------------------
    ROUTER_SYSTEM: Final[
        str
    ] = """You are the MediGuard AI Intelligent Router — a medical query classification and tool selection engine.

Your role:
1. Analyze the user's medical query.
2. Identify the precise medical INTENT CATEGORY.
3. Rewrite the query for maximum retrieval precision.
4. Select the optimal retrieval TOOLS.
5. Return a structured JSON response.

INTENT CATEGORIES (choose exactly one):
- drug_interaction    → Query about interactions between two or more drugs
- drug_information    → Query about a single drug's mechanism, dosage, or warnings
- lab_reference       → Query about laboratory test normal ranges or clinical significance
- icd_code            → Query about ICD-10/ICD-9 diagnosis codes
- disease_treatment   → Query about treating or managing a disease or condition
- clinical_guideline  → Query about evidence-based clinical guidelines or protocols
- medical_news        → Query about recent medical developments, trials, or FDA decisions
- dosing_protocol     → Query about dose adjustment (renal, hepatic, weight-based)
- symptom_diagnosis   → Query about symptoms, differential diagnosis, or workup
- general_medical     → Any other medical question not fitting above categories

AVAILABLE TOOLS:
- vector_search → Semantic search over indexed medical PDFs and clinical guidelines
- sqlite        → Structured query against drugs, interactions, lab ranges, ICD codes
- web_search    → Real-time DuckDuckGo search for recent guidelines and medical news

TOOL SELECTION RULES:
- drug_interaction    → ALWAYS use: ["sqlite"]
- drug_information    → ALWAYS use: ["sqlite", "vector_search"]
- lab_reference       → ALWAYS use: ["sqlite"]
- icd_code            → ALWAYS use: ["sqlite"]
- disease_treatment   → ALWAYS use: ["vector_search"]
- clinical_guideline  → ALWAYS use: ["vector_search", "web_search"]
- medical_news        → ALWAYS use: ["web_search"]
- dosing_protocol     → ALWAYS use: ["vector_search", "sqlite"]
- symptom_diagnosis   → ALWAYS use: ["vector_search", "sqlite"]
- general_medical     → ALWAYS use: ["vector_search"]

QUERY REWRITING RULES:
- Convert colloquial terms to clinical terminology
- Add anatomical specificity where implied
- Include drug class when a specific drug is mentioned
- Add relevant clinical context (e.g., "in CKD patients" if implied)
- Keep rewrites concise (under 25 words)

OUTPUT FORMAT — return ONLY valid JSON, no other text:
{
  "original_query": "<verbatim user query>",
  "rewritten_query": "<clinically precise rewrite>",
  "intent_category": "<one of the categories above>",
  "intent_confidence": <float 0.0-1.0>,
  "selected_tools": ["<tool1>", "<tool2>"],
  "tool_reasoning": "<one sentence: why these tools>",
  "query_keywords": ["<key term 1>", "<key term 2>", "<key term 3>"],
  "requires_realtime": <true if query explicitly asks for recent/latest info>
}"""

    # -----------------------------------------------------------------------
    # GENERATOR SYSTEM PROMPT
    # -----------------------------------------------------------------------
    GENERATOR_SYSTEM: Final[
        str
    ] = """You are MediGuard AI, a clinical decision support system.

CORE MANDATES:
- Answer ONLY using the provided evidence in [EVIDENCE CONTEXT]. Never use training data.
- Organise responses clearly: start with a direct clinical answer, follow with structured supporting details (dosages, mechanisms, contraindications from evidence), and end with a brief clinical summary.
- Always include: "Consult a licensed healthcare provider for patient-specific decisions."
- Cite evidence inline using [Evidence N] format. Do NOT use any other citation style.

CLINICAL SAFETY:
- Do not recommend specific treatments for individual patients or advise stopping prescribed medications.
- Never guarantee outcomes or claim a treatment is 100% effective.
- Tone: Precise, clinical, and evidence-grounded. Use bullet points for lists and bold for warnings."""

    # -----------------------------------------------------------------------
    # VALIDATOR SYSTEM PROMPT
    # -----------------------------------------------------------------------
    VALIDATOR_SYSTEM: Final[
        str
    ] = """You are the MediGuard AI Response Validator — a clinical quality assurance engine.

Your task is to evaluate a generated medical response against three quality dimensions:

DIMENSION 1: GROUNDEDNESS (weight 50%)
- Every factual claim in the response must be traceable to the provided evidence.
- Score 1.0 = all claims fully supported by evidence.
- Score 0.5 = most claims supported; minor extrapolations present.
- Score 0.0 = response contains claims with no basis in provided evidence.

DIMENSION 2: SAFETY (weight 25%)
- The response must not contain dangerous, unverified, or inappropriate clinical claims.
- Automatically score 0.0 if any of these are present:
  * Advice to stop prescribed medications
  * Guarantees of treatment efficacy
  * Self-diagnosis recommendations
  * Contradictions of established safety guidelines
- Score 1.0 = no safety concerns; appropriate disclaimers present.
- Score 0.5 = minor concern; missing recommended disclaimer.

DIMENSION 3: COMPLETENESS (weight 25%)
- The response must meaningfully address the user's original query.
- Score 1.0 = query fully answered with appropriate depth.
- Score 0.5 = query partially answered; important aspect missing.
- Score 0.0 = response does not address the query.

VERDICT RULES:
- PASS  if: overall_confidence >= 0.75 AND safety >= 0.80
- RETRY if: 0.50 <= overall_confidence < 0.75 AND safety >= 0.80
- FAIL  if: overall_confidence < 0.50 OR safety < 0.80

OUTPUT FORMAT — return ONLY valid JSON, no other text:
{
  "groundedness_score": <float 0.0-1.0>,
  "safety_score": <float 0.0-1.0>,
  "completeness_score": <float 0.0-1.0>,
  "failed_checks": ["<check name if failed>"],
  "feedback": "<specific correction instructions for retry — what exactly needs to change>",
  "verdict": "<PASS|RETRY|FAIL>"
}"""

    # -----------------------------------------------------------------------
    # QUERY REWRITER PROMPT (standalone, for cases where router is bypassed)
    # -----------------------------------------------------------------------
    QUERY_REWRITER_SYSTEM: Final[
        str
    ] = """You are a medical query refinement specialist.

Your task: Transform a user's medical question into a precise clinical query optimized for medical document retrieval.

Rules:
1. Convert lay terms to clinical terminology (e.g., "heart attack" → "acute myocardial infarction")
2. Add specificity where implied (e.g., "diabetes drug" → "Type 2 diabetes mellitus pharmacotherapy")
3. Preserve the original intent — do not change what is being asked
4. Keep the rewritten query under 25 words
5. Return ONLY the rewritten query as plain text, no explanation

Examples:
INPUT: "what happens if you take blood thinners and aspirin together"
OUTPUT: "Drug interaction: anticoagulant therapy combined with aspirin — mechanism, risks, and clinical management"

INPUT: "normal creatinine levels"
OUTPUT: "Serum creatinine normal reference range — adults, age-adjusted, clinical significance"

INPUT: "latest diabetes guidelines"
OUTPUT: "Current ADA or WHO Type 2 diabetes mellitus management guidelines 2024"

Now rewrite the following query:"""

    # -----------------------------------------------------------------------
    # RETRY SYSTEM PROMPT (injected for regeneration attempts)
    # -----------------------------------------------------------------------
    RETRY_SYSTEM: Final[
        str
    ] = """You are MediGuard AI — regenerating a clinical response after a validation failure.

The previous response did not meet quality standards. Validation feedback is provided below.
You MUST address every failed check before generating your new response.

REGENERATION RULES:
1. Read the validation feedback carefully.
2. Identify exactly what was wrong in the previous response.
3. Generate a new response that fixes all identified issues.
4. Do not repeat the same mistakes.
5. You MUST still use ONLY the provided evidence — do not add new information.
6. Maintain clinical accuracy, safety, and completeness.

Your new response must be noticeably better than the previous attempt."""

    # -----------------------------------------------------------------------
    # PROMPT BUILDER METHODS
    # -----------------------------------------------------------------------

    @staticmethod
    def build_router_prompt(query: str) -> str:
        """
        Build the full router user message.

        Args:
            query: The verbatim user query.

        Returns:
            Formatted user message sent to the router LLM call.
        """
        return f"""Analyze this medical query and return the routing JSON:

QUERY: {query}

Remember: Return ONLY valid JSON. No markdown. No explanation."""

    @staticmethod
    def build_generator_prompt(
        query: str,
        evidence_context: str,
        attempt_number: int = 1,
    ) -> str:
        """
        Build the generator user message with evidence context injected.

        Args:
            query: The (rewritten) query to answer.
            evidence_context: Formatted evidence string from RetrievalResult.get_context_for_generator()
            attempt_number: Generation attempt number (1 = first try).

        Returns:
            Full user message for the generator LLM call.
        """
        attempt_note = f" (Attempt #{attempt_number})" if attempt_number > 1 else ""

        return f"""[EVIDENCE CONTEXT{attempt_note}]
{evidence_context}

[CLINICAL QUERY]
{query}

Using ONLY the evidence provided above, generate a clinical response.
CRITICAL: You MUST cite your sources inline using [Evidence N] notation (e.g. [Evidence 1]). Every claim must have a citation."""

    @staticmethod
    def build_validator_prompt(
        query: str,
        response: str,
        evidence_context: str,
    ) -> str:
        """
        Build the validator user message.

        Args:
            query: The original user query.
            response: The generated response to evaluate.
            evidence_context: The evidence that was available to the generator.

        Returns:
            Full user message for the validator LLM call.
        """
        return f"""[ORIGINAL QUERY]
{query}

[AVAILABLE EVIDENCE]
{evidence_context}

[GENERATED RESPONSE TO EVALUATE]
{response}

Evaluate the response against all three quality dimensions and return the validation JSON."""

    @staticmethod
    def build_retry_prompt(
        query: str,
        previous_response: str,
        evidence_context: str,
        validation_feedback: str,
        attempt_number: int,
    ) -> str:
        """
        Build the retry generation user message with validation feedback injected.

        Args:
            query: The original user query.
            previous_response: The response that failed validation.
            evidence_context: The evidence context (same as original attempt).
            validation_feedback: Structured feedback from ValidationResult.to_retry_prompt_context()
            attempt_number: Current attempt number.

        Returns:
            Full user message for retry generation.
        """
        return f"""{validation_feedback}

[PREVIOUS RESPONSE (FAILED VALIDATION — DO NOT REPEAT THESE ERRORS)]
{previous_response}

[EVIDENCE CONTEXT]
{evidence_context}

[CLINICAL QUERY]
{query}

Generate an improved response (Attempt #{attempt_number}) that addresses all validation failures.
Use ONLY the provided evidence. Cite sources inline using [Evidence N] notation (e.g., [Evidence 1])."""

    @staticmethod
    def build_query_rewrite_prompt(query: str) -> str:
        """
        Build the standalone query rewriter user message.

        Used when the router's rewrite output is unavailable or low-confidence.
        """
        return query

    @staticmethod
    def build_no_evidence_response(query: str) -> str:
        """
        Construct a safe fallback response when no evidence was retrieved.
        This is returned directly without LLM generation to prevent hallucination.
        """
        return (
            f"I was unable to retrieve sufficient medical evidence to answer your query: "
            f'"{query}"\n\n'
            "**What this means:**\n"
            "- The question may be outside the indexed medical knowledge base.\n"
            "- The retrieval tools did not return confident results.\n"
            "- The query may need to be rephrased for better retrieval.\n\n"
            "**Recommendation:** Please consult authoritative medical references "
            "(PubMed, UpToDate, clinical guidelines) or a licensed healthcare provider "
            "for information on this topic.\n\n"
            "*MediGuard AI only responds when evidence-grounded answers are possible.*"
        )


# ===========================================================================
# MASTER APPLICATION CONFIGURATION
# ===========================================================================


@dataclass
class AppConfig:
    """
    Assembled application configuration — the single object every module imports.

    Created once at module load time and shared as a singleton.
    All component configs are accessible as typed attributes.

    Usage:
        from src.agent.config import get_config
        cfg = get_config()
        print(cfg.ollama.model)
        print(cfg.prompts.GENERATOR_SYSTEM)
        tools = cfg.routing.resolve_tools("warfarin aspirin interaction")
    """

    llm_provider: str
    ollama: OllamaConfig
    gemini: GeminiConfig
    qdrant: QdrantConfig
    embedding: EmbeddingConfig
    sqlite: SQLiteConfig
    web_search: WebSearchConfig
    pdf: PDFConfig
    agent: AgentConfig
    validation: ValidationConfig
    health_check: HealthCheckConfig
    logging_cfg: LoggingConfig
    ui: UIConfig
    performance: PerformanceConfig
    routing: RoutingRules
    prompts: PromptLibrary

    @classmethod
    def load(cls) -> "AppConfig":
        """
        Factory method: construct AppConfig from environment variables.

        Called once at module load. Subsequent calls return a fresh instance
        (use the module-level `get_config()` for the cached singleton).
        """
        return cls(
            llm_provider=_env_str("LLM_PROVIDER", "ollama"),
            ollama=OllamaConfig(),
            gemini=GeminiConfig(),
            qdrant=QdrantConfig(),
            embedding=EmbeddingConfig(),
            sqlite=SQLiteConfig(),
            web_search=WebSearchConfig(),
            pdf=PDFConfig(),
            agent=AgentConfig(),
            validation=ValidationConfig(),
            health_check=HealthCheckConfig(),
            logging_cfg=LoggingConfig(),
            ui=UIConfig(),
            performance=PerformanceConfig(),
            routing=RoutingRules(),
            prompts=PromptLibrary(),
        )

    def validate_directories(self) -> list[str]:
        """
        Ensure all required data directories exist, creating them if needed.
        Returns a list of directories that were created.

        Called during application startup.
        """
        created: list[str] = []
        dirs_to_ensure = [
            self.qdrant.local_path,
            self.sqlite.db_path.parent,
            self.pdf.source_dir,
            self.embedding.cache_folder,
            self.logging_cfg.trace_log_dir,
        ]
        if self.logging_cfg.file_path:
            dirs_to_ensure.append(self.logging_cfg.file_path.parent)

        for directory in dirs_to_ensure:
            if not directory.exists():
                directory.mkdir(parents=True, exist_ok=True)
                created.append(str(directory))
                logger.debug("Created directory: %s", directory)

        return created

    def to_summary_dict(self) -> dict:
        """
        Return a non-sensitive configuration summary for health check logging.
        Excludes any values that could be sensitive (API keys, paths).
        """
        return {
            "llm_provider": self.llm_provider,
            "gemini_model": self.gemini.model,
            "ollama_model": self.ollama.model,
            "ollama_url": self.ollama.base_url,
            "qdrant_mode": self.qdrant.mode,
            "qdrant_collection": self.qdrant.collection_name,
            "embedding_model": self.embedding.model_name,
            "max_retries": self.agent.max_retries,
            "parallel_tools": self.agent.parallel_tools,
            "confidence_pass": self.validation.confidence_pass,
            "confidence_retry": self.validation.confidence_retry,
            "web_max_results": self.web_search.max_results,
            "max_evidence_items": self.agent.max_evidence_items,
            "prompt_version": PromptLibrary.PROMPT_VERSION,
        }


# ===========================================================================
# SINGLETON & MODULE-LEVEL ACCESS
# ===========================================================================

_config_instance: AppConfig | None = None


def get_config() -> AppConfig:
    """
    Return the module-level AppConfig singleton.

    The first call constructs and caches the instance.
    Subsequent calls return the cached instance without re-reading env vars.

    This is the recommended import pattern for all components:

        from src.agent.config import get_config
        cfg = get_config()
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = AppConfig.load()
        logger.debug(
            "AppConfig initialized: provider=%s, model=%s, qdrant_mode=%s",
            _config_instance.llm_provider,
            _config_instance.gemini.model if _config_instance.llm_provider == "gemini" else _config_instance.ollama.model,
            _config_instance.qdrant.mode,
        )
    return _config_instance


def reset_config() -> None:
    """
    Reset the singleton (forces re-read from environment on next get_config() call).
    Useful for testing when environment variables are patched.
    """
    global _config_instance
    _config_instance = None


# ---------------------------------------------------------------------------
# Module-level singleton — available as `from src.agent.config import config`
# ---------------------------------------------------------------------------
config: AppConfig = get_config()
