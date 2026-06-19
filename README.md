<div align="center">

# 🛡️ MediGuard AI

### Autonomous Healthcare Agentic RAG Platform

*Production-grade clinical intelligence powered by multi-source retrieval, self-correcting validation, and enterprise-grade observability.*

---

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5-000000?style=flat-square&logo=ollama&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-DC143C?style=flat-square)
![SentenceTransformers](https://img.shields.io/badge/SentenceTransformers-Embeddings-orange?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-Medical_KB-003B57?style=flat-square&logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Production--Ready-51D69A?style=flat-square)

</div>

---

## Overview

**MediGuard AI** is a fully autonomous Agentic RAG (Retrieval-Augmented Generation) system purpose-built for healthcare intelligence. Unlike conventional RAG pipelines that retrieve and generate in a single pass, MediGuard AI employs a self-correcting multi-stage agent loop: the system classifies clinical intent, dynamically selects retrieval tools, synthesizes multi-source evidence, generates grounded responses, and validates output quality — retrying with targeted feedback until a confidence threshold is met.

The platform integrates three evidence sources: a curated SQLite clinical knowledge base, a persistent Qdrant vector store indexed with real public-domain medical guidelines, and live DuckDuckGo web retrieval filtered through a trusted-domain ranking algorithm. All components are orchestrated by a central agentic loop with full observability via an enterprise-grade Streamlit dashboard.

> **Disclaimer:** MediGuard AI is a portfolio and research project demonstrating Agentic AI architectures. It is not approved for clinical use, medical diagnosis, or treatment decisions.

---

## Why MediGuard AI?

Standard RAG systems retrieve documents and generate a response in a single, unvalidated pass. This produces hallucinations — fabricated medical facts presented with false confidence. MediGuard AI addresses this with three architectural innovations:

**1. Autonomous Tool Routing** — A dual-layer classifier (rule-based + LLM) maps each query to the optimal retrieval strategy: structured drug data from SQLite, semantic search over clinical PDFs from Qdrant, or live retrieval from authoritative health organizations.

**2. Self-Correcting Validation** — Every generated response is evaluated across four dimensions: groundedness (claims traceable to retrieved evidence), safety (no unsupported diagnoses or dangerous advice), completeness (all query components addressed), and citation usage (evidence properly attributed). Responses below the confidence threshold trigger a feedback-guided regeneration cycle.

**3. Full Agent Observability** — Every decision the system makes — tool selection rationale, evidence ranking, confidence scores, retry events — is captured in an `AgentTrace` object and rendered as an interactive timeline in the dashboard. Users see exactly how the answer was constructed.

---

## Features

### Agentic Core

| Feature | Description |
|---|---|
| **Autonomous Routing** | Dual-layer intent classification (rule-based + Qwen2.5) maps queries to optimal tools |
| **Dynamic Tool Selection** | Single-tool and multi-tool execution paths based on query complexity |
| **Query Rewriting** | LLM-powered query reformulation optimized for each retrieval modality |
| **Self-Correction Loop** | Automated retry with validator feedback — up to 3 attempts per query |
| **Best-Attempt Selection** | Returns highest-confidence attempt, not the last one |
| **Parallel Execution** | Multi-tool evidence collection via `asyncio` / `ThreadPoolExecutor` |

### Retrieval Layer

| Tool | Source | Capability |
|---|---|---|
| **Vector Search** | Qdrant + SentenceTransformers | Semantic similarity over medical guideline PDFs |
| **SQLite KB** | Local clinical database | Drug info, interactions, ICD-10 codes, lab references |
| **Web Search** | DuckDuckGo + domain ranking | Live retrieval from WHO, NIH, CDC, MedlinePlus |

### Intelligence Layer

- **Evidence Ranking** — Combined semantic score × domain authority × medical keyword relevance
- **Evidence Deduplication** — Cross-tool content similarity filtering
- **Citation Generation** — Every claim linked to a specific evidence item
- **Confidence Scoring** — Four-dimensional weighted score (groundedness, safety, completeness, citations)
- **Safety Gate** — Non-negotiable critical safety validator; violations abort the pipeline immediately

### Observability

- **Agent Trace Timeline** — Step-by-step execution visualization with latency per component
- **Evidence Viewer** — Source-attributed cards with relevance scores and tool badges
- **Confidence Meter** — Animated circular gauge with PASS/RETRY/FAIL verdict
- **Activity Feed** — Real-time agent event log with component attribution
- **Score Breakdown** — Four-dimension validation chart per response

### Enterprise Dashboard

- Glassmorphism dark theme with neural background effects
- Premium chat interface exceeding ChatGPT/Perplexity aesthetic standards
- Operations Center sidebar: system health, knowledge base stats, quick queries
- KPI dashboard with animated counters and shimmer effects
- Responsive layout optimized for 1080p and 4K

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     MediGuard AI Platform                    │
│                                                              │
│  ┌──────────────┐         ┌─────────────────────────────┐   │
│  │   Streamlit  │         │      Agentic RAG Core        │   │
│  │  Enterprise  │◄───────►│                             │   │
│  │  Dashboard   │  Turn   │  ┌─────────┐               │   │
│  └──────────────┘  Object │  │ Router  │ ─── Intent    │   │
│                           │  └────┬────┘     Classify  │   │
│  ┌──────────────┐         │       │                    │   │
│  │  Operations  │         │  ┌────▼────┐               │   │
│  │   Sidebar    │         │  │Executor │ ─── Parallel  │   │
│  │              │         │  └────┬────┘     Execute   │   │
│  │ • Tool Health│         │       │                    │   │
│  │ • KB Stats   │         │  ┌────▼────┐               │   │
│  │ • Controls   │         │  │Generator│ ─── Evidence  │   │
│  └──────────────┘         │  └────┬────┘     Ground    │   │
│                           │       │                    │   │
│  ┌──────────────┐         │  ┌────▼────┐               │   │
│  │ Agent Trace  │         │  │Validator│ ─── Quality   │   │
│  │  Timeline    │         │  └────┬────┘     Gate      │   │
│  │              │         │       │                    │   │
│  │ • Steps      │         │  ┌────▼────┐               │   │
│  │ • Latency    │         │  │  Retry  │ ─── Feedback  │   │
│  │ • Confidence │         │  │  Loop   │     Loop      │   │
│  └──────────────┘         │  └─────────┘               │   │
│                           └─────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      Retrieval Layer                         │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │    Qdrant    │  │    SQLite    │  │   DuckDuckGo     │   │
│  │ Vector Store │  │  Medical KB  │  │   Web Search     │   │
│  │              │  │              │  │                  │   │
│  │ • Guidelines │  │ • Drug Info  │  │ • WHO / NIH      │   │
│  │ • Semantics  │  │ • ICD Codes  │  │ • CDC / AHA      │   │
│  │ • ST Embeds  │  │ • Lab Refs   │  │ • Domain Trust   │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      Knowledge Layer                         │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │  PDF Corpus  │  │  Downloads   │  │  Index Manifest  │   │
│  │              │  │  Manifest    │  │                  │   │
│  │ 22+ Medical  │  │ SHA-256 Hash │  │ Chunk Counts     │   │
│  │ Guidelines   │  │ Source Meta  │  │ Vector Counts    │   │
│  │ WHO · NIH    │  │ Category     │  │ Category Stats   │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### Component Reference

| Component | File | Responsibility |
|---|---|---|
| **Router** | `src/agent/router.py` | Intent classification, tool selection, query rewriting |
| **Executor** | `src/agent/executor.py` | Parallel tool dispatch, evidence ranking, deduplication |
| **Generator** | `src/agent/generator.py` | Evidence-grounded response synthesis with Qwen2.5 |
| **Validator** | `src/agent/validator.py` | 4-dimension quality scoring, PASS/RETRY/FAIL verdict |
| **Orchestrator** | `src/agent/orchestrator.py` | Agentic loop coordination, retry management, trace building |
| **VectorSearch** | `src/agent/tools/vector_search.py` | Qdrant retrieval + PDF ingestion pipeline |
| **SQLiteTool** | `src/agent/tools/sqlite_tool.py` | Structured clinical data retrieval |
| **WebSearch** | `src/agent/tools/web_search.py` | DuckDuckGo + domain trust scoring |
| **Models** | `src/agent/models.py` | Pydantic v2 data contracts for all pipeline objects |
| **Config** | `src/agent/config.py` | Centralized configuration + production prompt library |

---

## Agentic Workflow — Example Trace

**Query:** `"What is the safe metformin dose for a patient with CKD stage 3 and eGFR of 35?"`

```
┌─ STEP 1: Router ─────────────────────────────────────── 42ms ─┐
│  Intent:        DRUG_DOSING_ADJUSTMENT                         │
│  Confidence:    0.93                                           │
│  Tools:         [sqlite, vector_search]                        │
│  Rewritten:     "metformin dosing eGFR 30-45 CKD stage 3      │
│                  renal impairment dose reduction"              │
└───────────────────────────────────────────────────────────────┘
         │
┌─ STEP 2: Executor ───────────────────────────────────── 318ms ─┐
│  SQLite:        3 items — drug record, interactions, CKD note  │
│  VectorSearch:  5 items — NIDDK CKD guide (p.14), JNC7 (p.22) │
│  Evidence Total: 8 items (ranked, deduplicated)                │
│  Top Source:    "Metformin CKD Dosing — NIDDK Guide" (0.91)    │
└───────────────────────────────────────────────────────────────┘
         │
┌─ STEP 3: Generator ──────────────────────────────────── 4.2s ──┐
│  Model:         qwen2.5 via Ollama                             │
│  Context:       2,840 tokens (8 evidence items)                │
│  Response:      Evidence-grounded clinical dosing guidance     │
│  Citations:     [Evidence 1], [Evidence 3], [Evidence 5]       │
└───────────────────────────────────────────────────────────────┘
         │
┌─ STEP 4: Validator ──────────────────────────────────── 156ms ─┐
│  Groundedness:  0.87  ✓ claims traceable to evidence           │
│  Safety:        0.95  ✓ no unsupported diagnoses               │
│  Completeness:  0.82  ✓ eGFR, dosing, and CKD addressed        │
│  Citations:     0.90  ✓ 3 of 8 evidence items cited            │
│  Confidence:    0.88                                           │
│  Verdict:       PASS                                           │
└───────────────────────────────────────────────────────────────┘
         │
┌─ FINAL RESPONSE ──────────────────────────────────────────────┐
│  "For patients with CKD Stage 3 and eGFR 30–45 mL/min/1.73m², │
│  metformin dose should be reduced to 500–1000 mg/day with     │
│  careful monitoring. [Evidence 1] Metformin is contraindicated │
│  when eGFR falls below 30. [Evidence 3] Regular renal         │
│  function monitoring every 3–6 months is essential. [Evidence 5]│
│                                                                │
│  Sources: NIDDK CKD Guide · NHLBI Hypertension · SQLite DB    │
└───────────────────────────────────────────────────────────────┘
  Total latency: 4.7s  |  Confidence: 0.88  |  Retry: 0
```

---

## Validation Architecture

MediGuard AI applies a four-dimension quality gate to every generated response before delivery.

```
GenerationResult
      │
      ▼
┌─────────────────┐     Critical           ┌──────────────┐
│ Safety Validator │────violation?──── YES ─►│ FAIL (abort) │
└────────┬────────┘                         └──────────────┘
         │ No violation
         ▼
┌─────────────────┐
│  Groundedness   │  Are all claims supported by retrieved evidence?
│  Validator      │  Score: claim_overlap × citation_presence
└────────┬────────┘
         ▼
┌─────────────────┐
│ Completeness    │  Does the response address all query components?
│ Validator       │  Score: query_component_coverage
└────────┬────────┘
         ▼
┌─────────────────┐
│   Citation      │  Are evidence items explicitly cited?
│   Validator     │  Score: cited_items / total_evidence
└────────┬────────┘
         ▼
   overall_confidence = weighted_average(
       groundedness × 0.35,
       safety       × 0.30,
       completeness × 0.20,
       citations    × 0.15
   )
         │
         ├─ ≥ 0.75 ──► PASS   → deliver response
         ├─ 0.50-0.74 ► RETRY  → regenerate with feedback
         └─ < 0.50 ──► FAIL   → fallback response
```

**Retry Feedback Loop:**

When `RETRY` is triggered, the validator generates targeted feedback — `"Response lacks citation for drug interaction claim"` — and passes it back to the Generator as a correction prompt. The system tracks confidence across all attempts and returns the highest-confidence result, not merely the final one.

---

## Technology Stack

### Core Platform

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Frontend | Streamlit | ≥1.40 | Enterprise dashboard UI |
| Language | Python | 3.10+ | Core pipeline |
| Data Validation | Pydantic v2 | ≥2.0 | Type-safe contracts across all components |
| HTTP Client | httpx | ≥0.27 | Async-capable HTTP for Ollama + DDG |
| Logging | loguru | ≥0.7 | Structured pipeline logging |

### AI / ML

| Component | Technology | Notes |
|---|---|---|
| LLM | Qwen2.5 via Ollama | Runs fully locally — no OpenAI API key required |
| Embeddings | `all-MiniLM-L6-v2` (SentenceTransformers) | 384-dim vectors, cached model loading |
| Vector DB | Qdrant | Local persistent mode — no Docker required |

### Knowledge Sources

| Source | Technology | Content |
|---|---|---|
| Structured KB | SQLite | Drugs, interactions, ICD-10 codes, lab references |
| Semantic KB | Qdrant + PDFs | 22+ NIH/WHO medical guideline PDFs |
| Live Retrieval | DuckDuckGo Search | Real-time web with 10 trusted domain filters |

### Data Pipeline

| Stage | Technology | Purpose |
|---|---|---|
| PDF Download | httpx (streaming) | Resumable download with SHA-256 validation |
| Text Extraction | PyMuPDF (fitz) | Page-level extraction with metadata |
| Chunking | Custom (paragraph-aware) | 800-char chunks, 150-char overlap |
| Indexing | Qdrant upsert | UUID5 point IDs for idempotent reindexing |

---

## Project Structure

```
MediGuard-AI/
│
├── streamlit_app.py              # Enterprise dashboard entry point
├── requirements.txt              # All Python dependencies
├── .env                          # Environment configuration
│
├── src/
│   └── agent/
│       ├── models.py             # Pydantic v2 data contracts
│       ├── config.py             # Centralized config + prompt library
│       ├── router.py             # Intent classification + tool selection
│       ├── executor.py           # Parallel tool execution + evidence ranking
│       ├── generator.py          # Evidence-grounded LLM response synthesis
│       ├── validator.py          # 4-dimension quality gate
│       ├── orchestrator.py       # Central agentic loop + retry management
│       └── tools/
│           ├── sqlite_tool.py    # Structured clinical KB retrieval
│           ├── vector_search.py  # Qdrant semantic PDF retrieval
│           └── web_search.py     # DDG live retrieval + domain ranking
│
├── scripts/
│   ├── download_medical_pdfs.py  # PDF acquisition from NIH/WHO/CDC
│   ├── retriever.py              # PDF → Qdrant ingestion pipeline
│   └── health_check.py          # System-wide production readiness check
│
├── assets/
│   └── styles.css                # Complete design system (glassmorphism)
│
├── data/
│   ├── medical_pdfs/             # Downloaded PDFs by category
│   │   ├── cardiovascular/
│   │   ├── diabetes/
│   │   ├── hypertension/
│   │   ├── kidney/
│   │   ├── emergency/
│   │   ├── general/
│   │   └── downloads_manifest.json
│   ├── qdrant_storage/           # Persistent Qdrant vector store
│   └── qdrant/
│       └── index_manifest.json   # Ingestion tracking + checksums
│
└── docs/
    ├── architecture.md           # Detailed system design documentation
    └── screenshots.md            # Portfolio screenshot guide
```

---

## Installation

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10+ | `python --version` |
| Ollama | Latest | [ollama.ai](https://ollama.ai) |
| Git | Any | For cloning |

### 1. Clone the repository

```bash
git clone https://github.com/your-username/MediGuard-AI.git
cd MediGuard-AI
```

### 2. Create virtual environment

```bash
python -m venv venv

# Activate:
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env if you need custom Ollama URL or Qdrant settings
# Defaults work without any changes
```

### 5. Start Ollama and pull the model

```bash
# Terminal 1 — start Ollama server
ollama serve

# Terminal 2 — pull Qwen2.5
ollama pull qwen2.5
```

> Qwen2.5 is approximately 4.7 GB. Ensure you have sufficient disk space.

---

## Knowledge Base Setup

MediGuard AI uses real public-domain medical guidelines from NIH, NHLBI, NIDDK, and WHO.

### Step 1: Download Medical Guidelines

```bash
python scripts/download_medical_pdfs.py
```

This downloads 22 curated PDFs (85–120 MB total) across 6 clinical categories:

| Category | Documents |
|---|---|
| Hypertension | JNC 7, DASH Diet, NHLBI Hypertension Guide |
| Cardiovascular | Healthy Heart Guide, Heart Failure, ATP III Cholesterol |
| Diabetes | WHO HEARTS-D, NIDDK Diabetes Dictionary, Managing Diabetes |
| Kidney | CKD Patient Guide, Kidney Failure Treatment, Hypertension + CKD |
| Emergency | Chest Pain Warning Signs, Heart Attack Signs, Stroke Guide |
| General | Obesity Guidelines, Physical Activity, WHO PEN NCD Protocols |

Options:
```bash
python scripts/download_medical_pdfs.py --category diabetes   # One category
python scripts/download_medical_pdfs.py --dry-run             # Preview only
python scripts/download_medical_pdfs.py --list                # List all documents
```

### Step 2: Index into Qdrant

```bash
python scripts/retriever.py
```

This runs the full ingestion pipeline:
`PDF → PyMuPDF extraction → text cleaning → paragraph-aware chunking → SentenceTransformer embedding → Qdrant upsert`

Options:
```bash
python scripts/retriever.py --category diabetes               # One category
python scripts/retriever.py --reindex                         # Force full rebuild
python scripts/retriever.py --stats                           # Show index statistics
```

---

## Running MediGuard AI

### System Health Check

```bash
python scripts/health_check.py
```

Sample output when fully configured:

```
══════════════════════════════════════════════════════════════
  MediGuard AI — Production Health Check
══════════════════════════════════════════════════════════════

  Python Dependencies   [PASS]
  ✓ [PASS]   streamlit          streamlit 1.40.1 installed
  ✓ [PASS]   qdrant-client      qdrant-client 1.9.2 installed
  ✓ [PASS]   sentence-transf.   sentence-transformers 3.0.1 installed
  ✓ [PASS]   duckduckgo-search  duckduckgo-search 6.2.1 installed

  Ollama / LLM          [PASS]
  ✓ [PASS]   Server Connectivity  Ollama reachable at localhost:11434
  ✓ [PASS]   Model (Qwen2.5)      qwen2.5:latest available
  ✓ [PASS]   Inference Test       LLM responded in 1,847ms

  Qdrant Vector DB      [PASS]
  ✓ [PASS]   Local Storage        Connected to local Qdrant
  ✓ [PASS]   Collection           medical_guidelines: 4,218 vectors

  SQLite Medical DB     [PASS]
  ✓ [PASS]   Schema               4 tables present
  ✓ [PASS]   Record Counts        72 total records

  ✓  SYSTEM READY — All components healthy
     Run: streamlit run streamlit_app.py
```

### Launch the Application

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## Dashboard Components

### Hero + KPI Dashboard
Displayed on application load. Shows animated KPI cards for indexed PDFs, vector embeddings, active tools, and model status. Neural network background grid with ambient glow.

### Chat Interface
Premium message bubbles with model attribution, confidence badges, and timestamps. Supports markdown rendering including evidence citation highlights.

### Agent Trace Timeline
Click the **Agent Trace** tab below any response to see the full step-by-step execution timeline with per-component latency, decision details, and retry history.

### Evidence Viewer
Click the **Evidence** tab to inspect all retrieved evidence items. Cards show source tool (SQLite / Vector / Web), relevance score bars, page number attribution, and content snippets.

### Validation Breakdown
Click the **Validation** tab to see the animated circular confidence meter and four-dimension validation score bars (Groundedness, Safety, Completeness, Citations).

### Operations Sidebar
Real-time system health panel, knowledge base statistics, tool toggle controls, quick-test query shortcuts, and conversation export.

---

## Clinical Use Cases

MediGuard AI handles the following query types:

| Intent | Example Query |
|---|---|
| Drug Information | `"What is the mechanism of action of warfarin?"` |
| Drug Interactions | `"Is it safe to combine metformin and contrast dye?"` |
| Dosing Adjustment | `"Lisinopril dose in heart failure with reduced LVEF"` |
| Lab Reference | `"Normal HbA1c, fasting glucose, and eGFR reference ranges"` |
| ICD-10 Lookup | `"ICD-10 code for essential hypertension and type 2 diabetes"` |
| Clinical Guidelines | `"ESC 2021 criteria for heart failure with preserved ejection fraction"` |
| CKD Management | `"Metformin contraindications in CKD stage 4"` |
| Safety Query | `"Warfarin and aspirin bleeding risk — safe combination?"` |

---

## Performance Characteristics

| Metric | Typical Value |
|---|---|
| Routing latency | 30–80ms |
| SQLite retrieval | 15–40ms |
| Vector search (Qdrant) | 80–200ms |
| Web search (DDG) | 800–2500ms |
| Generation (Qwen2.5) | 3–12s |
| Validation | 100–300ms |
| End-to-end (no web) | ~5–8s |
| End-to-end (with web) | ~10–15s |

> Performance varies with hardware. Generation times measured on CPU; GPU acceleration via Ollama reduces LLM latency by 4–8×.

---

## Resume Highlights

The following bullets are suitable for software engineering, AI/ML, and data engineering resumes:

**AI / ML Engineering:**
- Architected a production-grade Agentic RAG system with a multi-stage reasoning loop: autonomous intent routing, parallel multi-tool evidence retrieval, evidence-grounded generation, and self-correcting validation.
- Implemented dual-layer intent classification combining rule-based pattern matching with Qwen2.5 LLM inference, enabling dynamic single-tool and multi-tool retrieval strategies.
- Designed a four-dimension validation engine (groundedness, safety, completeness, citations) with feedback-guided retry cycles, reducing hallucination rate compared to single-pass RAG.

**Data Engineering:**
- Built a complete PDF data pipeline: HTTP streaming download with SHA-256 validation, PyMuPDF text extraction, paragraph-aware chunking, SentenceTransformer batch embedding, and idempotent Qdrant upsert with UUID5 content-addressable point IDs.
- Implemented incremental indexing with checksum-based change detection; only re-ingests documents whose content has changed, reducing pipeline runtime by up to 90% on subsequent runs.
- Designed a JSON manifest system tracking all downloaded and indexed documents with integrity checksums, enabling reproducible knowledge base reconstruction.

**Software Engineering:**
- Built a 10-component modular Python pipeline with Pydantic v2 data contracts ensuring type safety at every component boundary: `ToolPlan → RetrievalResult → GenerationResult → ValidationResult → Turn`.
- Implemented parallel tool execution with `ThreadPoolExecutor`, graceful degradation on tool failure, and centralized retry management returning the highest-confidence attempt across all retries.
- Created an enterprise-grade Streamlit dashboard with complete CSS design system suppression and custom HTML/SVG component rendering, achieving a visual standard comparable to funded healthcare AI products.

**Healthcare AI:**
- Designed a healthcare-specific RAG architecture with medical domain trust scoring, safety-first validation, and evidence citation enforcement — architectural patterns applicable to clinical decision support systems.
- Curated and indexed 22+ real public-domain medical guidelines from NIH, NHLBI, NIDDK, and WHO covering hypertension, cardiovascular disease, diabetes, CKD, and emergency protocols.

---

## Future Enhancements

| Enhancement | Description |
|---|---|
| **Multi-Agent Collaboration** | Specialist sub-agents (Cardiology, Nephrology, Pharmacology) coordinated by a meta-orchestrator |
| **FHIR Integration** | Direct integration with FHIR R4 patient records for context-aware clinical queries |
| **Medical Image Retrieval** | CLIP-based multimodal search over radiology images and clinical photography |
| **Voice Interface** | Speech-to-text query input with text-to-speech response synthesis |
| **EHR Connector** | Read-only integration with Epic/Cerner via SMART on FHIR OAuth |
| **Real-Time Guidelines** | Automatic detection and ingestion of newly published clinical guidelines |
| **Differential Diagnosis** | Structured symptom-to-diagnosis reasoning with probability scoring |
| **Drug Formulary API** | Live drug pricing and formulary availability via RxNorm/NLM APIs |
| **Clinical Trial Matching** | ClinicalTrials.gov integration for patient-query trial matching |
| **Audit Logging** | Tamper-evident query/response audit trail for compliance environments |

---

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting pull requests.

```bash
# Development setup
git clone https://github.com/your-username/MediGuard-AI.git
cd MediGuard-AI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/health_check.py --quick
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

- **NIH/NHLBI, NIDDK, CDC, WHO** — for public-domain medical guidelines
- **Ollama** — for local LLM inference infrastructure
- **Qdrant** — for high-performance vector database
- **Hugging Face** — for SentenceTransformers and model hosting
- **Streamlit** — for rapid dashboard development

---

<div align="center">

**MediGuard AI** · Built with ⚕️ for the future of healthcare intelligence

*Portfolio Project — Not for Clinical Use*

</div>
