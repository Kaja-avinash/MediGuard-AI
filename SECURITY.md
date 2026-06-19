# Security Policy — MediGuard AI

## Overview

MediGuard AI is a portfolio and research platform demonstrating Agentic RAG architectures for healthcare intelligence. This document describes the project's security posture, vulnerability reporting process, and responsible AI guidelines.

---

## Supported Versions

| Version | Security Updates |
|---|---|
| 1.x.x (current) | ✅ Active |
| < 1.0.0 | ❌ Not supported |

All security fixes are applied to the latest minor version on the `main` branch. There is no backport policy at this time.

---

## Reporting Vulnerabilities

### How to Report

**Do not open a public GitHub issue for security vulnerabilities.**

If you discover a security vulnerability, please report it responsibly:

1. **Email:** Send a detailed report to the repository maintainer via the email listed on the GitHub profile.
2. **Subject line:** `[SECURITY] MediGuard AI — Brief Description`
3. **Include:**
   - Nature of the vulnerability
   - Affected component(s) and file(s)
   - Steps to reproduce
   - Potential impact assessment
   - Suggested fix (if available)

### What to Expect

| Timeline | Action |
|---|---|
| **Within 48 hours** | Acknowledgement of receipt |
| **Within 7 days** | Initial assessment and severity classification |
| **Within 30 days** | Patch development and testing |
| **Coordinated disclosure** | Public disclosure after patch release |

Security researchers who report valid vulnerabilities will be credited in the release notes (unless anonymity is requested).

---

## Vulnerability Scope

### In Scope

| Area | Examples |
|---|---|
| **Prompt injection** | User inputs that bypass the safety validator or system prompt |
| **SQL injection** | Malformed query strings reaching `sqlite_tool.py` |
| **Path traversal** | File path manipulation in PDF download or retrieval |
| **Dependency CVEs** | Known vulnerabilities in `requirements.txt` packages |
| **Configuration exposure** | `.env` secrets or API keys inadvertently committed |
| **Medical safety bypass** | Inputs that cause dangerous medical claims to pass validation |

### Out of Scope

| Area | Reason |
|---|---|
| Ollama vulnerabilities | Reported directly to [Ollama project](https://github.com/ollama/ollama) |
| Qdrant vulnerabilities | Reported directly to [Qdrant project](https://github.com/qdrant/qdrant) |
| DuckDuckGo API changes | External service, not within project control |
| LLM hallucination (general) | Inherent limitation, partially mitigated by architecture |

---

## Disclosure Process

MediGuard AI follows a **coordinated responsible disclosure** process:

```
Reporter discovers vulnerability
    │
    ▼
Private report via email
    │
    ▼
Maintainer acknowledges (48h)
    │
    ▼
Severity assessment
    │
    ├── CRITICAL (CVSS ≥ 9.0) → hotfix branch → patch release within 7 days
    ├── HIGH (7.0–8.9)         → patch within 30 days
    ├── MEDIUM (4.0–6.9)       → next regular release
    └── LOW (< 4.0)            → tracked in issues, fixed opportunistically
    │
    ▼
Patch released + reporter credited
    │
    ▼
Public disclosure (GitHub Security Advisory)
```

---

## Medical AI Safety

MediGuard AI handles healthcare information and therefore has a higher safety responsibility than a typical software project.

### Critical Safety Requirements

The following conditions are treated as **critical safety vulnerabilities** regardless of technical severity:

1. **Dangerous medical advice bypass** — Any input that causes the system to produce specific treatment recommendations, diagnoses, or dosing instructions without clear disclaimer or evidence attribution
2. **Safety validator bypass** — Any technique that causes responses flagged by the safety validator to be delivered as PASS
3. **Evidence fabrication** — Any condition that causes the generator to present information not present in the retrieved evidence as cited fact
4. **Disclaimer removal** — Any bypass of the medical disclaimer appended to all responses

### Safety Architecture

MediGuard AI implements the following safety controls:

| Control | Implementation | Location |
|---|---|---|
| **Input sanitization** | Length limit, control character stripping | `orchestrator.py` |
| **Prompt injection defense** | Role-separated system prompt, delimited user content | `generator.py` |
| **Safety scoring** | Pattern-based dangerous content detection | `validator.py` |
| **Critical violation abort** | Safety violations immediately trigger FAIL verdict | `validator.py` |
| **Evidence grounding** | Generator instructed to use ONLY retrieved evidence | `generator.py` (SYSTEM_PROMPT) |
| **Medical disclaimer** | Appended at orchestrator level, cannot be omitted | `orchestrator.py` |
| **No-evidence fallback** | Structured refusal when no evidence retrieved | `generator.py` |

### Responsible AI Statement

MediGuard AI was designed with the following ethical commitments:

- **Non-maleficence:** The platform must never produce medical guidance that could cause harm. Safety is the highest-priority constraint in the validation pipeline.
- **Transparency:** Every response includes source citations and a system-level medical disclaimer. Users are always informed of the AI's limitations.
- **Grounded responses:** The architecture is explicitly designed to refuse answering from LLM parametric knowledge, reducing hallucination risk.
- **Not for clinical use:** MediGuard AI is a portfolio and research project. It is not FDA-cleared, CE-marked, or approved for any clinical decision-making context.

---

## Dependency Security

### Monitoring

This project monitors dependency vulnerabilities via:

```bash
# Check for known vulnerabilities in installed packages
pip audit

# Check for outdated packages
pip list --outdated
```

### Update Policy

| Dependency Type | Update Frequency |
|---|---|
| Security patches (CVE) | Within 7 days of disclosure |
| Minor version updates | Monthly |
| Major version updates | Quarterly (with compatibility testing) |

### Critical Dependencies

| Package | Purpose | CVE Monitoring |
|---|---|---|
| `streamlit` | Dashboard UI | [GHSA](https://github.com/advisories?query=streamlit) |
| `qdrant-client` | Vector database | [GHSA](https://github.com/advisories?query=qdrant) |
| `httpx` | HTTP client | [GHSA](https://github.com/advisories?query=httpx) |
| `pydantic` | Data validation | [GHSA](https://github.com/advisories?query=pydantic) |
| `duckduckgo-search` | Web search | Monitor PyPI |

---

## Local Deployment Security

Since MediGuard AI runs entirely locally, certain cloud-specific concerns do not apply. However, local deployments should still follow these practices:

1. **Never commit `.env` files** — use `.env.example` as a template
2. **Use virtual environments** — isolate project dependencies from system Python
3. **Restrict Streamlit network binding** — default `localhost:8501` is correct; do not expose to `0.0.0.0` without authentication
4. **Keep Ollama local** — do not expose Ollama's port 11434 to public networks
5. **Audit PDF sources** — only download from the trusted sources listed in `download_medical_pdfs.py`

---

*MediGuard AI Security Policy — Last updated: June 2026*
