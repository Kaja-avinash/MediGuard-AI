# Changelog

All notable changes to MediGuard AI are documented in this file.

This project adheres to [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- Multi-agent collaboration framework with specialist clinical sub-agents
- FHIR R4 patient record integration via SMART on FHIR OAuth2
- Medical image retrieval using CLIP embeddings
- Voice interface with speech-to-text input and TTS output
- ClinicalTrials.gov integration for patient-query trial matching
- Real-time guideline monitoring with automated re-ingestion

---

## [1.0.0] — 2026-06-15

Initial production release of MediGuard AI — an Autonomous Healthcare Agentic RAG Platform.

### Added

#### Core Data Architecture
- **`src/agent/models.py`** — Complete Pydantic v2 data contract layer
  - `IntentCategory` enum (9 clinical intent types)
  - `ToolName` enum (SQLITE, VECTOR_SEARCH, WEB_SEARCH)
  - `ToolPlan` — Router output with intent, tools, rewritten query, confidence
  - `EvidenceItem` — Unified evidence object with source attribution, relevance score, tool badge
  - `ToolResult` — Per-tool execution result with latency tracking
  - `RetrievalResult` — Aggregated, ranked, deduplicated evidence pool
  - `GenerationResult` — LLM response with citations and model metadata
  - `ValidationResult` — Four-dimension quality scores with verdict and feedback
  - `AgentStep` — Single timeline node with status, latency, and details
  - `AgentTrace` — Full execution timeline with confidence history
  - `Turn` — Complete single-query result object (all pipeline stages)
  - `SessionState` — Multi-turn conversation container

- **`src/agent/config.py`** — Centralized configuration and prompt library
  - All tunable parameters in a single `MediGuardConfig` dataclass
  - Environment variable override support via `python-dotenv`
  - Complete clinical prompt library (Router, Generator, Validator, Retry)
  - Trusted medical domain registry with authority scores
  - Configuration validation with `validate()` method

#### Retrieval Layer

- **`src/agent/tools/sqlite_tool.py`** — Structured clinical knowledge base
  - SQLite schema with 4 tables: `drugs`, `interactions`, `lab_reference`, `icd_codes`
  - Seed data: 72+ clinical records across all tables
  - Multi-strategy search: exact → prefix → contains → full-text
  - Drug interaction severity lookup (MAJOR / MODERATE / MINOR)
  - ICD-10 code resolution and description lookup
  - Lab reference range queries with unit normalization
  - `health_check()` method for system verification

- **`src/agent/tools/vector_search.py`** — Semantic vector retrieval
  - Qdrant local persistent storage (no Docker required)
  - `all-MiniLM-L6-v2` SentenceTransformer embeddings (384-dim)
  - Collection auto-creation with cosine distance configuration
  - Configurable `top_k` retrieval with score threshold filtering
  - UUID5 point IDs for idempotent upsert operations
  - Batch embedding with configurable `batch_size`
  - `health_check()` reporting collection size and status

- **`src/agent/tools/web_search.py`** — Live medical web retrieval
  - DuckDuckGo Search integration via `duckduckgo-search`
  - 10 trusted medical domain registry (WHO, NIH, CDC, AHA, MedlinePlus, etc.)
  - Domain authority scoring algorithm (0.0–1.0 trust scores)
  - Medical keyword density scoring
  - Composite relevance score (search × domain × medical density)
  - Safety content filter blocking miracle cures and dangerous claims
  - URL-based deduplication
  - Configurable domain allow-list from `config.py`

#### Agentic Pipeline

- **`src/agent/router.py`** — Clinical intent router
  - Dual-layer classification: rule-based (fast) → LLM (comprehensive)
  - 9 supported `IntentCategory` values
  - Query rewriting optimized per retrieval modality
  - Single-tool and multi-tool `ToolPlan` generation
  - Fallback to all-three-tools on classification failure
  - JSON-structured LLM output with validation and retry
  - Routing confidence scoring (0.0–1.0)
  - Configurable confidence threshold for LLM escalation

- **`src/agent/executor.py`** — Parallel multi-tool executor
  - Sequential and parallel execution modes (`ThreadPoolExecutor`)
  - Per-tool exception isolation (one tool failure doesn't abort others)
  - Cross-tool evidence ranking (semantic × domain × medical × recency)
  - Content-based deduplication (MD5 of normalized first 200 chars)
  - Source diversity boost for evidence monoculture prevention
  - Configurable `max_evidence_items` cap
  - Full latency tracking per tool

- **`src/agent/generator.py`** — Evidence-grounded response generator
  - Strict evidence-grounded system prompt (no parametric recall)
  - `ContextBuilder` with token budget management
  - Structured evidence block formatting with `[Evidence N]` indexing
  - Retry prompt construction with validator feedback injection
  - No-evidence fallback response (structured refusal)
  - Medical disclaimer appended to all responses
  - Ollama Chat API integration with configurable timeout and retries
  - `OllamaClient` with health check and model availability verification

- **`src/agent/validator.py`** — Four-dimension quality gate
  - **Groundedness scorer** — noun phrase overlap + citation presence
  - **Safety scorer** — critical and moderate pattern detection
  - **Completeness scorer** — query keyword coverage + minimum length
  - **Citation scorer** — `[Evidence N]` reference counting
  - Weighted confidence formula: `0.35 × ground + 0.30 × safety + 0.20 × complete + 0.15 × cite`
  - Three verdict thresholds: PASS (≥0.75) / RETRY (0.50–0.74) / FAIL (<0.50)
  - Targeted feedback generation for regeneration guidance
  - Critical safety violations immediately abort to FAIL
  - Per-dimension score exposure in `ValidationResult`

- **`src/agent/orchestrator.py`** — Central agentic loop coordinator
  - Full Router → Executor → Generator → Validator pipeline coordination
  - `RetryManager` with configurable `max_retries`
  - Best-attempt selection across all retry iterations
  - `AgentTrace` construction with per-step latency tracking
  - FAIL verdict early exit (no retries on critical safety violations)
  - `Turn` assembly with all pipeline artifacts
  - Orchestrator-level `health_check()` aggregating all component checks

#### Data Pipeline

- **`scripts/download_medical_pdfs.py`** — Medical guideline acquisition
  - 22 curated public-domain PDFs across 6 clinical categories
  - Sources: NIH/NHLBI, NIDDK, CDC, WHO, AHA
  - Categories: cardiovascular, diabetes, hypertension, kidney, emergency, general
  - Streaming download with `httpx` (resumable)
  - SHA-256 content validation (skip if hash matches)
  - PDF header validation (`%PDF` magic bytes + minimum size)
  - `downloads_manifest.json` tracking with full metadata
  - Exponential backoff retry (2^attempt seconds, 3 max retries)
  - CLI flags: `--category`, `--dry-run`, `--list`, `--force`

- **`scripts/retriever.py`** — PDF → Qdrant ingestion pipeline
  - PyMuPDF (`fitz`) text extraction with page-level metadata
  - Multi-step text cleaning: hyphen repair, unicode normalization, artifact removal
  - Paragraph-aware chunking (800-char target, 150-char overlap)
  - Sentence-aware boundary detection (no mid-sentence splits)
  - Incremental indexing with SHA-256 change detection
  - Batch SentenceTransformer embedding (`batch_size=32`)
  - UUID5 point IDs for idempotent Qdrant upsert
  - `index_manifest.json` with chunk counts and checksums
  - CLI flags: `--category`, `--reindex`, `--stats`

#### Frontend

- **`streamlit_app.py`** — Enterprise Agentic RAG Dashboard
  - Complete Streamlit shell suppression via CSS injection
  - Custom glassmorphism dark theme (`assets/styles.css`)
  - Neural network background grid with ambient glow effects
  - Hero section with animated KPI cards and suggestion tiles
  - Premium chat interface with gradient message bubbles
  - Agent Trace Timeline with color-coded step nodes and latency
  - Evidence Viewer with per-source tool badges and relevance bars
  - SVG-based animated confidence meter (circular gauge)
  - Four-dimension validation score breakdown
  - Operations Center sidebar with real-time health and KB stats
  - Activity Feed with rolling agent event log (last 20 events)
  - Tabbed analysis panel (Trace / Evidence / Validation / Metadata)
  - Confidence history sparkline across retry attempts
  - Loading skeleton with shimmer animation
  - `@st.cache_resource` orchestrator singleton (prevents model reload)
  - `SessionState` integration for multi-turn conversation history

- **`assets/styles.css`** — Complete UI design system
  - 50+ CSS custom properties (color tokens, spacing, typography)
  - Glassmorphism card system with backdrop-filter blur
  - 8 named animations: `fadeInUp`, `shimmer`, `pulse`, `float`, `glow`, `neuralPulse`, `rotate`, `slideIn`
  - Medical color palette with clinical green/amber/red confidence system
  - Responsive KPI card grid with hover transforms
  - Timeline node styles for all verdict states
  - Evidence card with left accent border system
  - Typing indicator with staggered dot animation
  - Custom scrollbar styling

#### Infrastructure

- **`scripts/health_check.py`** — Production readiness verifier
  - 8 component checkers: Dependencies, Ollama, Qdrant, SQLite, VectorSearch, WebSearch, Retriever, AgentPipeline
  - 30+ individual health checks
  - Color-coded ANSI terminal output (PASS/WARNING/FAIL)
  - JSON output mode for CI/CD integration
  - Quick mode (skip inference tests, ~5s vs ~30s)
  - Component filter (`--component ollama sqlite`)
  - Consolidated fix guide (`--fix`) with remediation commands
  - CI/CD-compatible exit codes (0=PASS, 1=FAIL, 2=WARNING)
  - Per-check latency measurement

#### Documentation

- **`README.md`** — World-class project README
  - ASCII architecture diagrams
  - Full agent trace walkthrough example
  - Technology stack with version matrix
  - Step-by-step installation guide
  - Performance benchmarks table
  - Resume-ready bullet points
  - Clinical use case catalog

- **`docs/architecture.md`** — 20-section technical design specification
  - System architecture diagrams
  - Component interaction diagrams
  - Confidence formula derivation
  - Retry state machine diagram
  - Data flow contract hierarchy
  - Scalability roadmap
  - Security threat model

---

## Versioning Policy

MediGuard AI uses [Semantic Versioning](https://semver.org):

- **MAJOR** — Breaking changes to the pipeline API or data contracts
- **MINOR** — New features, new retrieval tools, new intent categories
- **PATCH** — Bug fixes, performance optimizations, documentation updates

---

[Unreleased]: https://github.com/your-username/MediGuard-AI/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/your-username/MediGuard-AI/releases/tag/v1.0.0
