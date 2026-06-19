# Contributing to MediGuard AI

Thank you for your interest in contributing to MediGuard AI. This guide covers everything you need to know to contribute effectively — from environment setup to submitting your first pull request.

---

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How to Contribute](#how-to-contribute)
- [Development Environment](#development-environment)
- [Code Standards](#code-standards)
- [Branch Strategy](#branch-strategy)
- [Pull Request Workflow](#pull-request-workflow)
- [Testing Requirements](#testing-requirements)
- [Documentation Standards](#documentation-standards)
- [Issue Reporting](#issue-reporting)
- [Feature Requests](#feature-requests)
- [Architecture Guidance](#architecture-guidance)

---

## Code of Conduct

This project is a professional portfolio and research initiative. All contributors are expected to:

- Communicate respectfully and constructively
- Review contributions with technical rigor, not personal preference
- Prioritize patient safety above all else — MediGuard AI deals with healthcare information
- Credit sources, evidence, and prior art appropriately

---

## How to Contribute

There are several ways to contribute:

| Contribution Type | Description |
|---|---|
| **Bug Reports** | Found a broken pipeline step, incorrect evidence, or UI regression? Open an issue. |
| **Feature Implementation** | Pick up an open issue tagged `help wanted` or `good first issue`. |
| **Knowledge Base Expansion** | Add new medical document sources to `MEDICAL_DOCUMENTS` in `download_medical_pdfs.py`. |
| **Documentation** | Improve or extend `docs/architecture.md`, `README.md`, or inline docstrings. |
| **Performance Optimization** | Embedding batch size, Qdrant index settings, chunking parameters. |
| **Test Coverage** | Add unit tests for any pipeline component. |

---

## Development Environment

### Prerequisites

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Core language |
| Git | Any | Version control |
| Ollama | Latest | Local LLM inference |

### Setup

```bash
# 1. Fork and clone
git clone https://github.com/YOUR-USERNAME/MediGuard-AI.git
cd MediGuard-AI

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate          # macOS/Linux
venv\Scripts\activate             # Windows

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Copy environment template
cp .env.example .env

# 5. Start Ollama and pull the model
ollama serve &
ollama pull qwen2.5

# 6. Initialize the knowledge base
python scripts/download_medical_pdfs.py --category diabetes
python scripts/retriever.py --category diabetes

# 7. Verify system health
python scripts/health_check.py --quick

# 8. Run the application
streamlit run streamlit_app.py
```

---

## Code Standards

### Python Style

This project follows **PEP 8** with the following specific conventions:

```python
# ── Imports: ordered and grouped ──────────────────────────────
from __future__ import annotations   # always first

import os                            # stdlib
import sys
from pathlib import Path

import httpx                         # third-party
from loguru import logger

from src.agent.models import Turn    # internal
from src.agent.config import get_config

# ── Type annotations: all function signatures must be typed ───
def process_query(query: str, session_id: str) -> Turn:
    ...

# ── Docstrings: Google-style for all public classes/functions ─
def ingest_pdf(pdf_path: Path, category: str = "general") -> int:
    """
    Ingest a single PDF into the Qdrant vector store.

    Args:
        pdf_path: Absolute path to the PDF file.
        category: Clinical category for metadata tagging.

    Returns:
        Number of chunks successfully indexed.

    Raises:
        FileNotFoundError: If pdf_path does not exist.
        RuntimeError: If embedding model fails to load.
    """
```

### Specific Rules

| Rule | Rationale |
|---|---|
| All public functions must have type annotations | Enables static analysis and IDE support |
| All public classes must have docstrings | Critical for a multi-component pipeline |
| `loguru` for all logging — no `print()` in library code | Structured, filterable log output |
| Pydantic v2 models for all inter-component data | Type safety at every boundary |
| No `LangChain` or `LlamaIndex` imports | Project architecture constraint (pure implementation) |
| Parameterized SQL queries only — no string interpolation | SQL injection prevention |
| All file paths via `pathlib.Path` — no `os.path.join` | Cross-platform compatibility |

### Maximum Line Length

```
120 characters — enforced by project convention
```

### Formatting

Configure your editor to use:
- **4 spaces** for indentation (no tabs)
- **Unix line endings** (LF, not CRLF)
- **UTF-8** file encoding

---

## Branch Strategy

```
main
├── Development happens on feature branches
├── All merges via Pull Request (no direct pushes to main)
└── main always passes: python scripts/health_check.py --quick

feature/your-feature-name          # New features
fix/issue-number-description       # Bug fixes
docs/section-being-updated         # Documentation only
perf/optimization-description      # Performance improvements
refactor/component-name            # Refactoring without behavior change
```

### Branch Naming Examples

```
feature/multi-agent-routing
feature/fhir-r4-integration
fix/42-qdrant-connection-timeout
fix/vector-search-empty-collection
docs/architecture-retrieval-section
perf/embedding-batch-size-tuning
refactor/validator-scoring-engine
```

---

## Pull Request Workflow

### Before Opening a PR

- [ ] All existing tests pass: `python -m pytest tests/ -v`
- [ ] Health check passes: `python scripts/health_check.py --quick`
- [ ] New code is type-annotated
- [ ] New public functions have docstrings
- [ ] No `print()` statements in library code (use `logger.info()`)
- [ ] `.env` file not committed (check `.gitignore`)
- [ ] No large binary files committed (PDFs, model weights)

### PR Template

When opening a pull request, include:

```markdown
## Summary
Brief description of what this PR changes and why.

## Type of Change
- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to change)
- [ ] Documentation update

## Component Affected
- [ ] Router
- [ ] Executor
- [ ] Generator
- [ ] Validator
- [ ] Orchestrator
- [ ] VectorSearch
- [ ] SQLiteTool
- [ ] WebSearch
- [ ] Streamlit Dashboard
- [ ] PDF Pipeline

## Testing
Describe the tests you ran and their results.

## Screenshots (if UI change)
Include before/after screenshots for any dashboard changes.
```

### Review Process

1. Open PR against `main`
2. At least one reviewer approves
3. Health check CI passes
4. Squash and merge (clean commit history)

---

## Testing Requirements

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run specific component
python -m pytest tests/test_router.py -v
python -m pytest tests/test_validator.py -v

# Run health check (integration test)
python scripts/health_check.py --quick
```

### Test Structure

```
tests/
├── test_models.py          # Pydantic model validation
├── test_router.py          # Intent classification + tool selection
├── test_executor.py        # Tool execution + evidence ranking
├── test_generator.py       # Prompt construction + fallback
├── test_validator.py       # Scoring dimensions + feedback
├── test_orchestrator.py    # Full pipeline integration
├── test_sqlite_tool.py     # Database queries + schema
├── test_vector_search.py   # Embedding + Qdrant operations
└── test_retriever.py       # PDF processing + chunking
```

### Coverage Requirements

| Component | Minimum Coverage |
|---|---|
| `models.py` | 100% |
| `config.py` | 90% |
| `router.py` | 85% |
| `validator.py` | 85% |
| `generator.py` | 80% |
| Tool files | 80% |

### Writing Tests

```python
# tests/test_validator.py
import pytest
from src.agent.validator import SafetyValidator
from src.agent.models import EvidenceItem, ToolName


def test_safety_validator_critical_violation():
    """Critical safety violations must return score=0 and FAIL status."""
    validator = SafetyValidator()
    response  = "You definitely have diabetes based on your symptoms."
    result    = validator.check(response, evidence=[], query="what do i have")

    assert result.score == 0.0
    assert result.is_critical
    assert len(result.violations) > 0


def test_safety_validator_safe_response():
    """Well-grounded clinical responses should pass safety check."""
    validator = SafetyValidator()
    response  = (
        "Metformin is a first-line medication for type 2 diabetes. [Evidence 1] "
        "Consult your healthcare provider before making any medication changes."
    )
    result = validator.check(response, evidence=[], query="metformin information")

    assert result.score >= 0.85
    assert not result.is_critical
```

---

## Documentation Standards

### Inline Docstrings

All public classes and functions must be documented:

```python
class MedicalRetrieverPipeline:
    """
    Orchestrates the complete PDF → Qdrant ingestion pipeline.

    This class coordinates text extraction, cleaning, chunking,
    embedding generation, and Qdrant vector storage for medical
    guideline PDFs. It supports incremental indexing (skip already-
    indexed files) and full reindex (--reindex flag).

    Attributes:
        chunk_size:  Target characters per text chunk.
        overlap:     Character overlap between adjacent chunks.
        reindex:     Force re-ingestion regardless of index manifest.

    Example:
        pipeline = MedicalRetrieverPipeline(chunk_size=800)
        stats = pipeline.ingest_all()
        print(f"Indexed {stats.total_vectors} vectors")
    """
```

### Module-Level Docstrings

Every Python file must have a module-level docstring as the first non-import block, describing:
- What the module does
- Its place in the pipeline
- Key classes and functions

### Documentation Files

Any contribution that changes observable behavior must update the relevant documentation:

| Change Type | Required Documentation Update |
|---|---|
| New retrieval tool | `docs/architecture.md` §5 + README.md features table |
| New intent category | `docs/architecture.md` §4 + Router section |
| New UI component | `docs/screenshots.md` + `docs/architecture.md` §15 |
| New CLI argument | Command help text + README.md usage section |
| Configuration change | `config.py` docstring + README.md configuration section |

---

## Issue Reporting

### Bug Reports

Open an issue with the following information:

```markdown
**Bug Description**
Clear description of what is happening vs what you expect.

**Reproduction Steps**
1. Run `python scripts/health_check.py`
2. Submit query: "..."
3. Observe error in Agent Trace tab

**Environment**
- OS: [Windows 11 / macOS 14 / Ubuntu 22.04]
- Python: [3.10.x]
- Ollama model: [qwen2.5:latest]
- Error message or traceback:

**Health Check Output**
Paste output of: python scripts/health_check.py --json
```

### Medical Content Issues

For issues related to incorrect, dangerous, or misleading medical content in responses:
- Tag the issue `medical-content` and `priority-high`
- Include the exact query, response, and evidence items shown
- These issues receive priority review

---

## Feature Requests

Open an issue tagged `enhancement` with:

1. **Use case** — what clinical or technical problem does this solve?
2. **Proposed implementation** — which components are affected?
3. **Architecture impact** — does this require new data models?
4. **Dependencies** — does this require new Python packages?

See `docs/architecture.md` §20 for the planned roadmap. Contributions aligned with the roadmap are prioritized.

---

## Architecture Guidance

Before contributing a significant feature, review:

- [docs/architecture.md](docs/architecture.md) — full system design
- `src/agent/models.py` — all data contracts (add fields here first)
- `src/agent/config.py` — all tunable parameters (add config here)

**The golden rule:** Components communicate only via typed Pydantic models. No component imports another's internal implementation — only its public factory function (`get_router()`, `get_executor()`, etc.).

---

*MediGuard AI — Building reliable healthcare intelligence, one commit at a time.*
