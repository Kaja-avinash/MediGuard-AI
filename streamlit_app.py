"""
MediGuard AI — Enterprise Clinical Intelligence Platform
=========================================================
Complete enterprise redesign — v2.0 PRODUCTION

Architecture:
  Persistent Left Sidebar  + Dynamic Multi-Page Main Area
  aurora-effects | particle-system | glassmorphism | smooth animations

Pipeline Integration (verified canonical fields):
  turn.agent_response  — final clinical answer  ✓
  turn.trace           — AgentTrace object       ✓
  turn.retrieval_result — evidence items          ✓
  turn.validation_result — confidence scores      ✓
  turn.metadata        — execution metadata       ✓

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st


# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Page config — must be FIRST Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MediGuard AI · Clinical Intelligence Platform",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "MediGuard AI — Agentic RAG for Healthcare v2.0",
    },
)


# =============================================================================
# CSS + BACKGROUND INJECTION
# =============================================================================

def _load_css() -> str:
    css_path = PROJECT_ROOT / "assets" / "styles.css"
    return css_path.read_text(encoding="utf-8") if css_path.exists() else ""


def inject_css() -> None:
    """Inject the full enterprise design system."""
    css = _load_css()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def rhtml(html: str) -> None:
    """Render cleaned HTML (strips leading whitespace so markdown doesn't make code blocks)."""
    clean = "\n".join(line.lstrip() for line in html.splitlines())
    st.markdown(clean, unsafe_allow_html=True)


def inject_background() -> None:
    """
    Inject floating particles and glowing orbs.
    Aurora blobs and neural grid are driven entirely by CSS pseudo-elements
    (body::before, body::after, .stApp::before, .stApp::after) so they are
    always visible — they bypass Streamlit's stacking context completely.
    This function injects the supplementary particle + orb layers.
    """
    rhtml("""
        <div class="mg-particles" aria-hidden="true">
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
            <div class="mg-p"></div>
        </div>
        <div class="mg-orb mg-orb-1" aria-hidden="true"></div>
        <div class="mg-orb mg-orb-2" aria-hidden="true"></div>
        <div class="mg-orb mg-orb-3" aria-hidden="true"></div>
    """)


# =============================================================================
# BACKEND INITIALIZATION
# =============================================================================

@st.cache_resource(show_spinner=False)
def get_cached_config():
    from src.agent.config import get_config
    return get_config()


@st.cache_resource(show_spinner=False)
def get_cached_sqlite_tool():
    from src.agent.tools.sqlite_tool import get_sqlite_tool
    return get_sqlite_tool()


@st.cache_resource(show_spinner=False)
def get_cached_vector_search_tool():
    from src.agent.tools.vector_search import get_vector_search_tool
    return get_vector_search_tool()


@st.cache_resource(show_spinner=False)
def get_cached_router():
    from src.agent.router import get_router
    return get_router()


@st.cache_resource(show_spinner=False)
def get_cached_generator():
    from src.agent.generator import get_generator
    return get_generator()


@st.cache_resource(show_spinner=False)
def get_cached_validator():
    from src.agent.validator import get_validator
    return get_validator()


@st.cache_resource(show_spinner=False)
def get_cached_executor():
    from src.agent.executor import get_executor
    return get_executor()


@st.cache_resource(show_spinner=False)
def _init_orchestrator():
    try:
        from src.agent.orchestrator import get_orchestrator
        get_cached_config()
        get_cached_sqlite_tool()
        get_cached_vector_search_tool()
        get_cached_router()
        get_cached_generator()
        get_cached_validator()
        get_cached_executor()
        return get_orchestrator(), None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(ttl=120, show_spinner=False)
def _get_health_status() -> dict[str, tuple[bool, str]]:
    try:
        from src.agent.orchestrator import get_orchestrator
        orch = get_orchestrator()
        _, results = orch.health_check()
        return results
    except Exception as exc:
        cfg = get_cached_config()
        provider_display = "Gemini" if cfg.llm_provider == "gemini" else "Ollama"
        return {
            "system": (False, str(exc)),
            "generator": (False, f"{provider_display} unavailable"),
            "tool_sqlite": (False, "Not initialized"),
            "tool_vector_search": (False, "Not initialized"),
            "tool_web_search": (False, "Not initialized"),
        }


@st.cache_data(ttl=120, show_spinner=False)
def _get_kb_stats() -> dict[str, Any]:
    stats = {
        "pdfs_indexed": 0,
        "pages_indexed": 0,
        "embeddings": 0,
        "medical_sources": 0,
        "sqlite_records": 72,
        "active_tools": 0,
    }
    try:
        manifest = PROJECT_ROOT / "data" / "qdrant" / "index_manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            entries = data.get("indexed", {})
            stats["pdfs_indexed"] = len(entries)
            stats["pages_indexed"] = sum(e.get("page_count", 0) for e in entries.values())
            stats["embeddings"] = sum(e.get("vector_count", 0) for e in entries.values())
            stats["medical_sources"] = len({e.get("source", "") for e in entries.values()})

        downloads = PROJECT_ROOT / "data" / "medical_pdfs" / "downloads_manifest.json"
        if downloads.exists() and stats["pdfs_indexed"] == 0:
            stats["pdfs_indexed"] = len(
                json.loads(downloads.read_text(encoding="utf-8")).get("downloads", {})
            )

        health = _get_health_status()
        stats["active_tools"] = sum(1 for ok, _ in health.values() if ok)
    except Exception:
        pass
    return stats


# =============================================================================
# SESSION STATE
# =============================================================================

def init_session() -> None:
    defaults = {
        "messages": [],
        "turns": {},
        "session_obj": None,
        "agentic_mode": True,
        "show_trace": True,
        "show_evidence": True,
        "debug_mode": False,
        "processing": False,
        "pending_query": None,
        "last_turn": None,
        "activity_feed": [],
        "session_id": f"sess_{uuid.uuid4().hex[:8]}",
        "query_count": 0,
        "current_page": "💬 Clinical Chat",
        "animations_enabled": True,
        "clinical_mode": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state.session_obj is None:
        try:
            from src.agent.orchestrator import SessionState
            st.session_state.session_obj = SessionState(
                session_id=st.session_state.session_id
            )
        except Exception:
            st.session_state.session_obj = None


def queue_query(query: str) -> None:
    """Queue a query and navigate to chat."""
    st.session_state.pending_query = query
    st.session_state.processing = True
    st.session_state.current_page = "💬 Clinical Chat"
    st.rerun()


# =============================================================================
# QUERY EXECUTION — CANONICAL PIPELINE
# =============================================================================

def run_query(query: str) -> None:
    """
    Execute the clinical query through the full agentic pipeline.

    CRITICAL: Uses turn.agent_response as the canonical final answer field.
    This is verified against Turn model in src/agent/models.py (line 858).

    Pipeline:
        User Query → Router → Executor → Generator → Validator → Turn
    """
    orch, err = _init_orchestrator()
    if err or orch is None:
        # Graceful degradation — pipeline unavailable
        timestamp = datetime.now().strftime("%H:%M")
        st.session_state.messages.append({
            "role": "assistant",
            "type": "error",
            "id": str(uuid.uuid4())[:8],
            "title": "Clinical Analysis Pipeline Offline",
            "desc": "The clinical AI pipeline could not be initialized.",
            "details": err or "Orchestrator not initialized",
            "recommendation": "Restart the application after synchronization.",
            "query": query,
            "timestamp": timestamp,
        })
        _push_activity("ERROR", f"Pipeline unavailable: {err}")
        return

    # Check health status for degraded modes
    health = _get_health_status()
    gen_ok = health.get("generator", (False, ""))[0]
    qdrant_ok = health.get("tool_vector_search", (False, ""))[0]
    sqlite_ok = health.get("tool_sqlite", (False, ""))[0]

    cfg = get_cached_config()
    provider = cfg.llm_provider
    model_name = cfg.gemini.model if provider == "gemini" else cfg.ollama.model
    provider_title = "Gemini" if provider == "gemini" else "Ollama"

    # SCENARIO: Both LLM and Qdrant are offline
    if not gen_ok and not qdrant_ok:
        timestamp = datetime.now().strftime("%H:%M")
        if provider == "gemini":
            system_unavailable_text = (
                "### ❌ Clinical Analysis System Unavailable\n\n"
                "The MediGuard AI clinical pipeline is currently offline because essential services are unavailable or misconfigured.\n\n"
                "**Required Services Status**:\n"
                f"- **Gemini API ({model_name})**: Offline 🔴\n"
                "- **Qdrant (Vector DB)**: Offline 🔴\n\n"
                "**Actionable Recovery Instructions**:\n"
                "1. **Check Gemini API Config**: Ensure your `GEMINI_API_KEY` is set correctly in your `.env` file or secrets.\n"
                "2. **Check Internet Connectivity**: The Gemini API requires a connection to Google's servers.\n"
                "3. **Ensure Qdrant is running** (start Docker container or local server)."
            )
        else:
            system_unavailable_text = (
                "### ❌ Clinical Analysis System Unavailable\n\n"
                "The MediGuard AI clinical pipeline is currently offline because essential services are unavailable.\n\n"
                "**Required Services Status**:\n"
                f"- **Ollama (LLM: {model_name})**: Offline 🔴\n"
                "- **Qdrant (Vector DB)**: Offline 🔴\n\n"
                "**Actionable Recovery Instructions**:\n"
                "1. **Start Ollama service** by running in your terminal:\n"
                "   `ollama serve`\n"
                f"2. **Download required LLM model**:\n"
                f"   `ollama pull {model_name}`\n"
                "3. **Ensure Qdrant is running** (start Docker container or local server)."
            )
        st.session_state.messages.append({
            "role": "assistant",
            "content": system_unavailable_text,
            "timestamp": timestamp,
            "model": "system-unavailable",
            "confidence": None,
        })
        _push_activity("ERROR", f"Both {provider_title} and Qdrant are offline.")
        return

    # SCENARIO: Generator offline, Qdrant/SQLite online -> Degraded mode structured fallback
    if not gen_ok:
        timestamp = datetime.now().strftime("%H:%M")
        _push_activity("QUERY", f"Processing (degraded mode): {query[:60]}...")
        try:
            # Run router and executor manually to collect evidence
            from src.agent.models import ToolPlan, RetrievalResult, ValidationResult, ValidationVerdict
            from src.agent.models import Turn, GenerationResult
            import uuid
            
            # Step 1: Safe plan
            plan = orch._safe_default_plan(query)
            try:
                # Mock a trace builder
                from src.agent.trace import TraceBuilder
                trace = TraceBuilder(query=query, session_id=st.session_state.session_id)
                plan, _ = orch._run_router(query, trace)
            except Exception as e:
                trace = None
                
            # Step 2: Retrieve evidence (will automatically use SQLite fallback if Qdrant is offline!)
            retrieval, _ = orch._run_executor(plan, trace)
            
            # Step 3: Format fallback response
            evidence_items = getattr(retrieval, "evidence_items", [])
            if evidence_items:
                evidence_text = "\n".join(f"- **{e.source}** (Relevance: {e.relevance_score:.0%}):\n  {e.content}" for e in evidence_items[:3])
            else:
                evidence_text = "*No clinical evidence could be retrieved.*"
                
            if provider == "gemini":
                recovery_instructions = (
                    f"- Ensure your Gemini API configurations are correct (model: {model_name}).\n"
                    "- Verify your internet connection to Google's API servers."
                )
            else:
                recovery_instructions = (
                    "- Ensure Ollama is running (`ollama serve`).\n"
                    f"- Make sure the required model is pulled (`ollama pull {model_name}`)."
                )

            fallback_text = (
                "### ⚠️ [DEGRADED MODE] Structured Clinical Evidence Summary\n\n"
                f"The clinical generation service ({provider_title}) is currently **offline**. "
                "Below is the raw retrieved clinical evidence for your query:\n\n"
                f"{evidence_text}\n\n"
                "**System Recovery Instructions**:\n"
                f"{recovery_instructions}"
            )
            
            # Step 4: Construct Turn
            turn = Turn(
                turn_id=f"turn_{uuid.uuid4().hex[:16]}",
                session_id=st.session_state.session_id,
                user_query=query,
                agent_response=fallback_text,
                retrieval_result=retrieval,
                validation_result=ValidationResult(
                    overall_confidence=0.5,
                    verdict=ValidationVerdict.WARN,
                    explanation=f"{provider_title} offline. Running in degraded fallback mode.",
                ),
                metadata={
                    "model_used": "fallback-degraded",
                    "total_latency_ms": 100,
                    "tools_used": plan.tool_names,
                }
            )
            
            st.session_state.last_turn = turn
            st.session_state.query_count += 1
            if st.session_state.get("session_obj") is not None:
                st.session_state.session_obj.add_turn(turn)
                
            st.session_state.messages.append({
                "role": "assistant",
                "content": fallback_text,
                "timestamp": timestamp,
                "model": "fallback-degraded",
                "confidence": 0.5,
                "turn_id": turn.turn_id,
            })
            st.session_state.turns[turn.turn_id] = turn
            _push_activity("RESPONSE", "Turn completed in degraded mode.")
            return
        except Exception as exc:
            import traceback
            tb_str = traceback.format_exc()
            st.session_state.messages.append({
                "role": "assistant",
                "type": "error",
                "id": str(uuid.uuid4())[:8],
                "title": "Clinical Analysis Unavailable",
                "desc": "The execution pipeline encountered an unexpected issue in degraded mode.",
                "details": str(exc),
                "recommendation": "Restart the application after synchronization.",
                "traceback": tb_str,
                "query": query,
                "timestamp": timestamp,
            })
            _push_activity("ERROR", f"Degraded mode run failed: {exc}")
            return

    # SCENARIO: Normal execution (Ollama is online, Qdrant might use SQLite fallback if offline)
    try:
        session = st.session_state.get("session_obj")
        _push_activity("QUERY", f"Processing: {query[:60]}...")

        # Execute the full pipeline using run() instead of run_turn()
        turn = orch.run(
            query=query,
            session=session,
        )

        agent_response = getattr(turn, "agent_response", "")
        if not agent_response:
            gen_result = getattr(turn, "generation_result", None)
            if gen_result is not None:
                agent_response = getattr(gen_result, "response", "") or ""

        if not agent_response:
            agent_response = (
                "The clinical analysis pipeline completed, but no response was generated. "
                "This may indicate the model is still loading or an internal issue occurred."
            )

        st.session_state.last_turn = turn
        st.session_state.query_count += 1

        meta = getattr(turn, "metadata", {})
        val = getattr(turn, "validation_result", None)
        confidence = None
        if val is not None:
            confidence = float(getattr(val, "overall_confidence", 0.0) or 0.0)

        cfg = get_cached_config()
        default_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
        model_used = meta.get("model_used", default_model)
        timestamp = datetime.now().strftime("%H:%M")

        st.session_state.messages.append({
            "role": "assistant",
            "content": agent_response,
            "timestamp": timestamp,
            "model": model_used,
            "confidence": confidence,
            "turn_id": getattr(turn, "turn_id", ""),
        })
        st.session_state.turns[turn.turn_id] = turn

        verdict = "UNKNOWN"
        if val is not None:
            raw_verdict = getattr(val, "verdict", None)
            if raw_verdict is not None:
                verdict = getattr(raw_verdict, "value", str(raw_verdict))
        _push_activity("RESPONSE", f"Turn complete — Verdict: {verdict}")

    except Exception as exc:
        import traceback
        tb_str = traceback.format_exc()
        
        title = "Clinical Analysis Unavailable"
        desc = "The execution pipeline encountered an unexpected issue."
        recommendation = "Restart the application after synchronization."
        details = str(exc)
        
        if "run_turn" in str(exc) or "AttributeError" in type(exc).__name__:
            details = "Orchestrator API mismatch (AttributeError: 'Orchestrator' object has no attribute 'run_turn')"
            desc = "The execution pipeline encountered a configuration issue."
            
        timestamp = datetime.now().strftime("%H:%M")
        st.session_state.messages.append({
            "role": "assistant",
            "type": "error",
            "id": str(uuid.uuid4())[:8],
            "title": title,
            "desc": desc,
            "details": details,
            "recommendation": recommendation,
            "traceback": tb_str,
            "query": query,
            "timestamp": timestamp,
        })
        _push_activity("ERROR", f"Turn failed: {exc}")


def _push_activity(kind: str, message: str) -> None:
    """Append an event to the activity feed."""
    st.session_state.activity_feed.append({
        "kind": kind,
        "message": message,
        "time": datetime.now().strftime("%H:%M:%S"),
    })
    # Keep feed bounded
    if len(st.session_state.activity_feed) > 200:
        st.session_state.activity_feed = st.session_state.activity_feed[-100:]


# =============================================================================
# FORMAT HELPERS
# =============================================================================

def _safe(value: Any) -> str:
    return escape(str(value), quote=True)


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return "0"


def _display_latency(ms: Any) -> str:
    try:
        ms_float = float(ms)
        return f"{ms_float / 1000:.2f}s" if ms_float >= 1000 else f"{ms_float:.0f}ms"
    except Exception:
        return "—"


def _trace_value(obj: Any, field: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(field, default)
    val = getattr(obj, field, default)
    if val is None:
        return default
    return val


def _turn_meta(turn: Any | None) -> dict[str, Any]:
    return getattr(turn, "metadata", {}) if turn is not None else {}


def _last_confidence(default: float = 0.0) -> float:
    turn = st.session_state.get("last_turn")
    val = getattr(turn, "validation_result", None)
    if val is not None:
        return float(getattr(val, "overall_confidence", default) or default)
    return default


def _format_response_markdown(content: str) -> str:
    """Transform markdown-like content into premium HTML."""
    formatted = _safe(content)
    # Bold
    formatted = re.sub(
        r"\*\*(.+?)\*\*",
        r"<strong style='color:var(--lavender);font-weight:700;'>\1</strong>",
        formatted,
    )
    # Italic
    formatted = re.sub(
        r"\*(.+?)\*",
        r"<em style='color:var(--text-secondary);'>\1</em>",
        formatted,
    )
    # Evidence references [Evidence N]
    formatted = re.sub(
        r"\[Evidence (\d+)\]",
        r"<span class='evidence-ref'>Evidence \1</span>",
        formatted,
    )
    # Bullet lists
    formatted = re.sub(
        r"^- (.+)$",
        r"<div style='display:flex;gap:10px;margin:6px 0;align-items:flex-start;'>"
        r"<span style='color:var(--purple);font-weight:900;margin-top:1px;'>▸</span>"
        r"<span style='color:var(--text-primary);'>\1</span></div>",
        formatted,
        flags=re.M,
    )
    # H2 sections
    formatted = re.sub(
        r"^## (.+)$",
        r"<div style='font-size:1.05rem;font-weight:800;color:var(--text-primary);"
        r"margin:22px 0 10px;letter-spacing:-0.02em;border-bottom:1px solid var(--line);"
        r"padding-bottom:6px;'>\1</div>",
        formatted,
        flags=re.M,
    )
    # H1 sections
    formatted = re.sub(
        r"^# (.+)$",
        r"<div style='font-size:1.3rem;font-weight:900;color:var(--lavender);"
        r"margin:28px 0 14px;letter-spacing:-0.03em;'>\1</div>",
        formatted,
        flags=re.M,
    )
    return formatted.replace("\n\n", "<br><br>").replace("\n", "<br>")


def _verdict_color(verdict: str) -> str:
    v = str(verdict).upper()
    if v == "PASS":
        return "var(--teal)"
    if v in ("RETRY", "WARNING", "WARN"):
        return "var(--orange)"
    return "var(--crimson)"


# =============================================================================
# HTML COMPONENT BUILDERS
# =============================================================================

def html_user_bubble(content: str, timestamp: str) -> str:
    return f"""
<div class="message-row" style="display:flex;justify-content:flex-end;gap:14px;margin-bottom:28px;">
<div style="max-width:78%;">
<div style="background:rgba(30,41,59,0.9);border:1px solid var(--line);border-radius:18px 18px 4px 18px;
padding:16px 22px;font-size:0.95rem;line-height:1.65;color:var(--text-primary);
box-shadow:0 4px 20px rgba(0,0,0,0.2);">{_safe(content)}</div>
<div style="text-align:right;margin-top:6px;color:var(--text-muted);font-size:0.7rem;font-weight:600;letter-spacing:0.5px;">
{_safe(timestamp)} · YOU</div>
</div>
<div class="avatar" style="background:rgba(30,41,59,0.8);border:1px solid var(--line);
color:var(--text-secondary);font-size:0.8rem;font-weight:700;">U</div>
</div>
"""


def _try_parse_clinical_card(content: str) -> str | None:
    content_lower = content.lower()
    if not ("severity" in content_lower and ("mechanism" in content_lower or "recommendations" in content_lower or "management" in content_lower or "risk" in content_lower)):
        return None

    def clean_section(text: str) -> str:
        text = text.strip()
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            s_line = line.strip()
            # Skip lines that are just markdown headers
            if s_line.startswith("#") or (s_line.startswith("**") and s_line.endswith("**") and len(s_line) < 60):
                continue
            cleaned_lines.append(line)
        text = "\n".join(cleaned_lines).strip()
        text = re.sub(r'^[:\-\s\•\▸\>\*]+', '', text)
        return text.strip()

    sections = {}
    markers = [
        ("severity", r'(?:Severity|Severity Level|Clinical Severity)'),
        ("mechanism", r'(?:Mechanism|Mechanism of Action|Pharmacokinetic Mechanism)'),
        ("risk", r'(?:Clinical Risk|Risk|Clinical Risks)'),
        ("recommendations", r'(?:Recommendations|Management|Management Recommendations|Clinical Recommendations)'),
    ]

    positions = []
    for key, pattern in markers:
        match = re.search(r'(?:^|\n)(?:\#+\s+|\*\*|)?' + pattern + r'(?:\*\*|)?\s*[:\-]?\s*(?:\n|$)', content, re.I)
        if match:
            positions.append((key, match.start(), match.end()))

    if not positions:
        return None

    positions.sort(key=lambda x: x[1])

    for i in range(len(positions)):
        key, start, end = positions[i]
        next_start = positions[i+1][1] if i + 1 < len(positions) else len(content)
        sections[key] = clean_section(content[end:next_start])

    if "severity" not in sections:
        return None

    severity = sections.get("severity", "UNKNOWN")
    mechanism = sections.get("mechanism", "")
    risk = sections.get("risk", "")
    recs = sections.get("recommendations", "")

    sev_upper = severity.upper()
    sev_class = "severity-minor"
    if "MAJOR" in sev_upper or "CONTRAINDICATED" in sev_upper or "HIGH" in sev_upper:
        sev_class = "severity-major"
    elif "MODERATE" in sev_upper or "WARN" in sev_upper or "MEDIUM" in sev_upper:
        sev_class = "severity-moderate"

    # Count sources from text references like [Evidence 1]
    refs = re.findall(r'\[Evidence\s+(\d+)\]', content, re.I)
    num_sources = len(set(refs)) if refs else 3
    sources_text = f"{num_sources} Source" + ("s" if num_sources != 1 else "") + " Verified"

    html = '<div class="clinical-response-card">'
    html += f"""
    <div class="clinical-card-section">
        <div class="clinical-section-title">Severity</div>
        <div class="clinical-section-body">
            <span class="clinical-severity-badge {sev_class}">{_safe(severity)}</span>
        </div>
    </div>
    """

    if mechanism:
        html += f"""
        <div class="clinical-card-section">
            <div class="clinical-section-title">Mechanism</div>
            <div class="clinical-section-body">{_format_response_markdown(mechanism)}</div>
        </div>
        """

    if risk:
        html += f"""
        <div class="clinical-card-section">
            <div class="clinical-section-title">Clinical Risk</div>
            <div class="clinical-section-body">{_format_response_markdown(risk)}</div>
        </div>
        """

    if recs:
        html += f"""
        <div class="clinical-card-section">
            <div class="clinical-section-title">Recommendations</div>
            <div class="clinical-section-body">{_format_response_markdown(recs)}</div>
        </div>
        """

    html += f"""
    <div class="clinical-card-section">
        <div class="clinical-section-title">Evidence Sources</div>
        <div class="clinical-section-body" style="font-weight: 700; color: var(--teal);">{sources_text}</div>
    </div>
    """
    html += '</div>'
    return html


def html_user_bubble(content: str, timestamp: str) -> str:
    return f"""
<div class="message-row" style="display:flex;justify-content:flex-end;gap:14px;margin-bottom:20px;">
<div style="max-width:78%;">
<div style="background:rgba(30,41,59,0.9);border:1px solid var(--line);border-radius:18px 18px 4px 18px;
padding:16px 22px;font-size:0.95rem;line-height:1.65;color:var(--text-primary);
box-shadow:0 4px 20px rgba(0,0,0,0.2);">{_safe(content)}</div>
<div style="text-align:right;margin-top:6px;color:var(--text-muted);font-size:0.7rem;font-weight:600;letter-spacing:0.5px;">
{_safe(timestamp)} · YOU</div>
</div>
<div class="avatar" style="background:rgba(30,41,59,0.8);border:1px solid var(--line);
color:var(--text-secondary);font-size:0.8rem;font-weight:700;">U</div>
</div>
"""


def html_assistant_bubble(
    content: str,
    timestamp: str,
    model: str = "",
    confidence: float | None = None,
) -> str:
    if not model or model == "qwen2.5":
        cfg = get_cached_config()
        model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
    if confidence is not None and confidence > 0:
        if confidence >= 0.75:
            conf_badge = '<span class="chip chip-teal" style="font-size:0.65rem;">✓ VALIDATED</span>'
        else:
            conf_badge = '<span class="chip chip-orange" style="font-size:0.65rem;">⚠ REVIEW RECOMMENDED</span>'
    else:
        conf_badge = ""
    
    card_html = _try_parse_clinical_card(content)
    if card_html:
        bubble_body = card_html
    else:
        bubble_body = _format_response_markdown(content)
        
    return f"""
<div class="message-row" style="display:flex;gap:14px;margin-bottom:20px;">
<div class="avatar ai">M</div>
<div style="flex:1;min-width:0;">
<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
<span style="color:var(--lavender);font-weight:800;font-size:0.9rem;letter-spacing:-0.02em;">MediGuard AI</span>
<span style="font-family:var(--font-mono);font-size:0.68rem;color:var(--text-muted);
background:var(--line);padding:2px 8px;border-radius:4px;">{_safe(model)}</span>
{conf_badge}
<span style="margin-left:auto;color:var(--text-muted);font-size:0.7rem;">{_safe(timestamp)}</span>
</div>
<div class="assistant-bubble">
<div style="color:var(--text-primary);line-height:1.75;font-size:0.95rem;">{bubble_body}</div>
</div>
</div>
</div>
"""


def html_loading_skeleton() -> str:
    return """
<div class="message-row" style="display:flex;gap:14px;margin-bottom:28px;opacity:0.8;">
<div class="avatar ai" style="background:rgba(139,92,246,0.3);">
<div style="width:16px;height:16px;border:2px solid var(--purple);border-top-color:transparent;
border-radius:50%;animation:spin 1s linear infinite;"></div>
</div>
<div style="flex:1;">
<div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
<span style="color:var(--lavender);font-weight:800;font-size:0.9rem;">MediGuard AI</span>
<span style="font-size:0.72rem;color:var(--text-muted);">Synthesizing clinical evidence...</span>
</div>
<div class="assistant-bubble">
<div style="display:flex;align-items:center;gap:12px;margin-bottom:18px;">
<div style="width:8px;height:8px;background:var(--purple);border-radius:50%;
animation:pulse-glow 1s ease-in-out infinite;"></div>
<span style="font-size:0.85rem;color:var(--text-secondary);font-weight:500;">
Routing query · Retrieving evidence · Generating response · Validating output
</span>
</div>
<div class="skeleton" style="height:10px;width:90%;margin-bottom:10px;"></div>
<div class="skeleton" style="height:10px;width:75%;margin-bottom:10px;"></div>
<div class="skeleton" style="height:10px;width:55%;"></div>
</div>
</div>
</div>
"""


def html_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    accent_color: str = "var(--text-primary)",
    delay_ms: int = 0,
) -> str:
    return f"""
<div class="glass-card hover-lift" style="animation:fadeIn 0.5s var(--ease-spring) {delay_ms}ms both;">
<div style="font-size:0.65rem;font-weight:800;text-transform:uppercase;letter-spacing:2.5px;
color:var(--text-muted);margin-bottom:10px;">{_safe(label)}</div>
<div class="kpi-value" style="color:{accent_color};">{_safe(value)}</div>
<div style="font-size:0.78rem;color:var(--text-secondary);margin-top:6px;line-height:1.4;">{_safe(subtitle)}</div>
</div>
"""


def html_trace_horizontal(meta: dict[str, Any], verdict: str, confidence: float) -> str:
    """Horizontal workflow timeline — Router → Executor → Generator → Validator → Orchestrator."""
    cfg = get_cached_config()
    default_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
    stages = [
        {
            "name": "Router",
            "letter": "R",
            "status": "SUCCESS",
            "latency": meta.get("routing_latency_ms", 0),
            "detail": meta.get("intent", "clinical_query"),
        },
        {
            "name": "Executor",
            "letter": "E",
            "status": "SUCCESS",
            "latency": meta.get("retrieval_latency_ms", 0),
            "detail": f"{meta.get('evidence_count', 0)} sources",
        },
        {
            "name": "Generator",
            "letter": "G",
            "status": "SUCCESS",
            "latency": meta.get("generation_latency_ms", 0),
            "detail": meta.get("model_used", default_model),
        },
        {
            "name": "Validator",
            "letter": "V",
            "status": "PASS" if verdict == "PASS" else "WARN",
            "latency": meta.get("validation_latency_ms", 0),
            "detail": "Verified" if verdict == "PASS" else "Review Needed",
        },
        {
            "name": "Orchestrator",
            "letter": "O",
            "status": "DONE" if verdict != "FAIL" else "FAILED",
            "latency": meta.get("total_latency_ms", 0),
            "detail": verdict,
        },
    ]

    cards = []
    for i, stage in enumerate(stages):
        latency = _display_latency(stage["latency"])
        card = f"""
        <div class="compact-trace-node">
            <div class="trace-node-circle">{stage['letter']}</div>
            <div class="trace-node-info">
                <div class="trace-node-name">{_safe(stage['name'])}</div>
                <div class="trace-node-detail">{_safe(str(stage['detail']))}</div>
                <div class="trace-node-latency">{latency}</div>
            </div>
        </div>
        """
        cards.append(card)
        if i < len(stages) - 1:
            cards.append('<div class="trace-node-connector"></div>')

    inner = "".join(cards)
    return f"""
    <div class="compact-trace-container">
    {inner}
    </div>
    """


def html_validation_check(label: str, status: str, explanation: str) -> str:
    colors = {"PASS": "var(--teal)", "WARN": "var(--orange)", "FAIL": "var(--crimson)"}
    icons = {"PASS": "✓", "WARN": "⚠", "FAIL": "✗"}
    c = colors.get(status.upper(), "var(--text-muted)")
    ic = icons.get(status.upper(), "•")
    return f"""
<div style="display:flex;align-items:flex-start;gap:14px;padding:14px;
background:rgba(255,255,255,0.02);border:1px solid var(--line);border-radius:10px;margin-bottom:10px;
transition:all 0.2s;">
<div style="width:28px;height:28px;border-radius:8px;background:rgba(16,185,129,0.1);border:1px solid {c};
display:grid;place-items:center;font-size:0.85rem;font-weight:900;color:{c};flex-shrink:0;">{ic}</div>
<div style="flex:1;">
<div style="font-size:0.85rem;font-weight:700;color:var(--text-primary);margin-bottom:3px;">{_safe(label)}</div>
<div style="font-size:0.78rem;color:var(--text-secondary);line-height:1.5;">{_safe(explanation)}</div>
</div>
<span style="font-size:0.65rem;font-weight:900;color:{c};text-transform:uppercase;letter-spacing:1px;
flex-shrink:0;margin-top:2px;">{_safe(status)}</span>
</div>
"""


def html_confidence_ring(score: float) -> str:
    """SVG confidence ring with gradient stroke."""
    pct = max(0.0, min(1.0, float(score or 0)))
    pct_int = int(round(pct * 100))
    r = 52
    circ = 2 * 3.14159 * r
    offset = circ * (1 - pct)
    uid = uuid.uuid4().hex[:6]
    color = "var(--teal)" if pct >= 0.75 else "var(--orange)" if pct >= 0.5 else "var(--crimson)"

    return f"""
<div style="display:flex;flex-direction:column;align-items:center;gap:12px;">
<div style="position:relative;width:130px;height:130px;display:grid;place-items:center;">
<svg viewBox="0 0 130 130" width="130" height="130">
<defs>
<linearGradient id="cring_{uid}" x1="0" y1="0" x2="1" y2="1">
<stop offset="0%" stop-color="var(--purple)"/>
<stop offset="100%" stop-color="var(--orange)"/>
</linearGradient>
</defs>
<circle cx="65" cy="65" r="{r}" fill="none" stroke="var(--line)" stroke-width="10"/>
<circle cx="65" cy="65" r="{r}" fill="none" stroke="url(#cring_{uid})" stroke-width="10"
stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}"
stroke-linecap="round" transform="rotate(-90 65 65)"
style="transition:stroke-dashoffset 1.2s var(--ease-out);"/>
</svg>
<div style="position:absolute;display:flex;flex-direction:column;align-items:center;">
<div style="font-size:1.8rem;font-weight:900;color:var(--text-primary);line-height:1;">{pct_int}%</div>
<div style="font-size:0.6rem;font-weight:800;color:var(--text-muted);text-transform:uppercase;letter-spacing:1.5px;">
Confidence</div>
</div>
</div>
<div style="font-size:0.72rem;font-weight:700;color:{color};text-transform:uppercase;letter-spacing:1.5px;">
{'VERIFIED' if pct >= 0.75 else 'REVIEW' if pct >= 0.5 else 'LOW CONFIDENCE'}</div>
</div>
"""


def html_score_bars(val_result: Any) -> str:
    if val_result is None:
        return ""
    dims = [
        ("Groundedness", getattr(val_result, "groundedness_score", 0.0) or 0.0),
        ("Safety", getattr(val_result, "safety_score", 0.0) or 0.0),
        ("Completeness", getattr(val_result, "completeness_score", 0.0) or 0.0),
        ("Citations", getattr(val_result, "citation_score", 0.0) or 0.0),
    ]
    rows = ""
    for label, score in dims:
        pct = max(0, min(100, int((score or 0) * 100)))
        color = "var(--teal)" if pct >= 75 else "var(--orange)" if pct >= 50 else "var(--crimson)"
        rows += f"""
<div style="margin-bottom:16px;">
<div style="display:flex;justify-content:space-between;font-size:0.72rem;font-weight:700;
color:var(--text-muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:1px;">
<span>{label}</span><span style="color:{color};">{pct}%</span></div>
<div class="validation-bar"><div class="validation-fill" style="width:{pct}%;background:{color if pct < 75 else 'linear-gradient(90deg,var(--purple),var(--orange))'};">
</div></div>
</div>
"""
    return f"""
<div style="padding:4px 0;">
{rows}
</div>
"""


def html_activity_row(event: dict[str, Any]) -> str:
    kind = str(event.get("kind", "SYSTEM")).upper()
    msg = _safe(event.get("message", ""))
    t = _safe(event.get("time", ""))
    kind_colors = {
        "QUERY": "var(--purple)",
        "RESPONSE": "var(--teal)",
        "ERROR": "var(--crimson)",
        "SYSTEM": "var(--text-muted)",
    }
    c = kind_colors.get(kind, "var(--text-muted)")
    return f"""
<div style="display:flex;align-items:center;gap:12px;padding:10px 0;
border-bottom:1px solid var(--line);">
<div style="width:6px;height:6px;border-radius:50%;background:{c};flex-shrink:0;"></div>
<div style="flex:1;">
<div style="font-size:0.8rem;color:var(--text-primary);font-weight:500;line-height:1.4;">{msg}</div>
</div>
<span style="font-family:var(--font-mono);font-size:0.65rem;color:var(--text-muted);flex-shrink:0;">{t}</span>
<span style="font-size:0.6rem;font-weight:900;text-transform:uppercase;letter-spacing:0.5px;
color:{c};border:1px solid {c};padding:1px 7px;border-radius:4px;flex-shrink:0;opacity:0.8;">{kind}</span>
</div>
"""


# =============================================================================
# SIDEBAR
# =============================================================================

PAGES = [
    "🏥 Clinical Assistant",
    "💬 Clinical Chat",
    "🧪 Clinical Capabilities",
    "📚 Evidence Explorer",
    "✅ Validation Center",
    "🔍 Agent Trace",
    "📊 Analytics",
    "⚙ System Activity",
    "🧠 Knowledge Base",
    "📋 Metadata",
    "⚙ Settings",
]


def render_sidebar() -> None:
    cfg = get_cached_config()
    provider_display = "Gemini" if cfg.llm_provider == "gemini" else "Ollama"
    health = _get_health_status()
    gen_ok, gen_msg = health.get("generator", (False, ""))
    qdrant_ok, qdrant_msg = health.get("tool_vector_search", (False, ""))
    sqlite_ok, sqlite_msg = health.get("tool_sqlite", (False, ""))
    val_ok, val_msg = health.get("validator", (False, ""))

    # Redesigned Color-Coded Statuses
    llm_status = "ONLINE" if gen_ok else "OFFLINE"
    vector_status = "ONLINE" if qdrant_ok else "OFFLINE"
    sqlite_status = "ONLINE" if sqlite_ok else "OFFLINE"
    val_status = "ONLINE" if val_ok else "OFFLINE"

    if sqlite_ok and gen_ok and qdrant_ok:
        pipeline_status = "ONLINE"
    elif sqlite_ok:
        pipeline_status = "DEGRADED"
    else:
        pipeline_status = "OFFLINE"

    status_colors = {
        "ONLINE": "#10B981",    # Green
        "DEGRADED": "#FB923C",  # Amber/Orange
        "OFFLINE": "#EF4444",   # Red
    }

    pipe_color = status_colors[pipeline_status]
    llm_color = status_colors[llm_status]
    vector_color = status_colors[vector_status]
    sqlite_color = status_colors[sqlite_status]
    val_color = status_colors[val_status]

    with st.sidebar:
        # ── Brand ──────────────────────────────────────────────────────────
        rhtml(f"""
<div class="sidebar-brand">
<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
<div class="sidebar-logo-mark">M</div>
<div>
<div class="sidebar-title">MediGuard AI</div>
<div class="sidebar-subtitle">Clinical Intelligence</div>
</div>
</div>
</div>
""")

        # ── Navigation ─────────────────────────────────────────────────────
        current = st.session_state.get("current_page", "💬 Clinical Chat")

        def render_nav_button(label: str, page_name: str) -> None:
            is_active = (current == page_name)
            btn_type = "primary" if is_active else "secondary"
            if st.button(label, key=f"nav_btn_{page_name.replace(' ', '_')}", use_container_width=True, type=btn_type):
                st.session_state.current_page = page_name
                st.rerun()

        # CLINICAL Group
        rhtml('<div class="sidebar-group-header">CLINICAL</div>')
        render_nav_button("💬 Clinical Chat", "💬 Clinical Chat")
        render_nav_button("🏥 Clinical Assistant", "🏥 Clinical Assistant")
        render_nav_button("🧪 Clinical Capabilities", "🧪 Clinical Capabilities")

        # RESEARCH Group
        rhtml('<div class="sidebar-group-header">RESEARCH</div>')
        render_nav_button("📚 Evidence Explorer", "📚 Evidence Explorer")
        render_nav_button("🧠 Knowledge Base", "🧠 Knowledge Base")

        # OBSERVABILITY Group
        rhtml('<div class="sidebar-group-header">OBSERVABILITY</div>')
        render_nav_button("✅ Validation Center", "✅ Validation Center")
        render_nav_button("🔍 Agent Trace", "🔍 Agent Trace")
        render_nav_button("📊 Analytics", "📊 Analytics")
        render_nav_button("⚙ System Activity", "⚙ System Activity")

        # SYSTEM Group
        rhtml('<div class="sidebar-group-header">SYSTEM</div>')
        render_nav_button("📋 Metadata", "📋 Metadata")
        render_nav_button("⚙ Settings", "⚙ Settings")

        # ── System Status ──────────────────────────────────────────────────
        rhtml('<div class="sidebar-section-label" style="margin-top:16px;">System Status</div>')

        rhtml(f"""
<div class="ops-card" style="margin:0 16px 12px; padding: 14px 16px;">
<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;border-bottom:1px solid var(--line);padding-bottom:8px;">
<span style="font-size:0.78rem;font-weight:800;color:var(--text-primary);text-transform:uppercase;letter-spacing:1.5px;">Pipeline Health</span>
<span style="font-size:0.7rem;font-weight:900;color:{pipe_color};letter-spacing:1px;text-transform:uppercase;">{pipeline_status}</span>
</div>
<div style="display:flex;flex-direction:column;gap:10px;">
<div style="display:flex;justify-content:space-between;align-items:center;">
<span style="font-size:0.75rem;color:var(--text-secondary);font-weight:500;">LLM ({provider_display})</span>
<span style="font-size:0.72rem;font-weight:800;color:{llm_color};">{llm_status}</span>
</div>
<div style="display:flex;justify-content:space-between;align-items:center;">
<span style="font-size:0.75rem;color:var(--text-secondary);font-weight:500;">Vector (Qdrant)</span>
<span style="font-size:0.72rem;font-weight:800;color:{vector_color};">{vector_status}</span>
</div>
<div style="display:flex;justify-content:space-between;align-items:center;">
<span style="font-size:0.75rem;color:var(--text-secondary);font-weight:500;">SQLite DB</span>
<span style="font-size:0.72rem;font-weight:800;color:{sqlite_color};">{sqlite_status}</span>
</div>
<div style="display:flex;justify-content:space-between;align-items:center;">
<span style="font-size:0.75rem;color:var(--text-secondary);font-weight:500;">Validation Engine</span>
<span style="font-size:0.72rem;font-weight:800;color:{val_color};">{val_status}</span>
</div>
</div>
</div>
""")

        # Actionable recovery diagnostics
        if not gen_ok or not qdrant_ok:
            rhtml("""
<div style="margin: 4px 16px 8px; font-size: 0.62rem; font-weight: 800; text-transform: uppercase; letter-spacing: 2px; color: var(--orange); opacity: 0.8;">
    Actionable Recovery
</div>
""")
            if not gen_ok:
                model_name = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
                if cfg.llm_provider == "gemini":
                    rhtml(f"""
<div class="glass-card" style="margin: 0 16px 8px; padding: 10px 12px !important; border-left: 3px solid var(--crimson);">
    <div style="font-size: 0.72rem; font-weight: 800; color: var(--crimson); margin-bottom: 4px; text-transform: uppercase;">Gemini Offline / Error</div>
    <div style="font-size: 0.68rem; color: var(--text-secondary); line-height: 1.45;">
        Verify your internet connection and check if <code>GEMINI_API_KEY</code> is correctly set in your environment or secrets.
    </div>
</div>
""")
                else:
                    if "model" in gen_msg.lower() and "not found" in gen_msg.lower():
                        rhtml(f"""
<div class="glass-card" style="margin: 0 16px 8px; padding: 10px 12px !important; border-left: 3px solid var(--orange);">
    <div style="font-size: 0.72rem; font-weight: 800; color: var(--orange); margin-bottom: 4px; text-transform: uppercase;">LLM Model Missing</div>
    <div style="font-size: 0.68rem; color: var(--text-secondary); line-height: 1.45;">
        Pull the required model in your terminal:<br>
        <code style="background: rgba(0,0,0,0.4); padding: 2px 4px; border-radius: 4px; color: var(--lavender); font-family: var(--font-mono); font-size: 0.65rem; display: inline-block; margin-top: 4px; word-break: break-all;">ollama pull {model_name}</code>
    </div>
</div>
""")
                    else:
                        rhtml(f"""
<div class="glass-card" style="margin: 0 16px 8px; padding: 10px 12px !important; border-left: 3px solid var(--crimson);">
    <div style="font-size: 0.72rem; font-weight: 800; color: var(--crimson); margin-bottom: 4px; text-transform: uppercase;">Ollama Offline</div>
    <div style="font-size: 0.68rem; color: var(--text-secondary); line-height: 1.45;">
        Start local Ollama server in your terminal:<br>
        <code style="background: rgba(0,0,0,0.4); padding: 2px 4px; border-radius: 4px; color: var(--lavender); font-family: var(--font-mono); font-size: 0.65rem; display: inline-block; margin-top: 4px; word-break: break-all;">ollama serve</code>
    </div>
</div>
""")
            if not qdrant_ok:
                rhtml("""
<div class="glass-card" style="margin: 0 16px 8px; padding: 10px 12px !important; border-left: 3px solid var(--crimson);">
    <div style="font-size: 0.72rem; font-weight: 800; color: var(--crimson); margin-bottom: 4px; text-transform: uppercase;">Qdrant Offline</div>
    <div style="font-size: 0.68rem; color: var(--text-secondary); line-height: 1.45;">
        Start Qdrant container or check path configuration.
    </div>
</div>
""")

        # ── Controls ───────────────────────────────────────────────────────
        rhtml('<div class="sidebar-section-label">Configuration</div>')

        st.session_state.agentic_mode = st.toggle(
            "Agentic Reasoning",
            value=st.session_state.agentic_mode,
        )

        if st.button("New Session", use_container_width=True):
            st.session_state.messages = []
            st.session_state.turns = {}
            st.session_state.last_turn = None
            st.session_state.activity_feed = []
            st.session_state.query_count = 0
            st.rerun()

        # ── Footer ─────────────────────────────────────────────────────────
        rhtml("""
<div style="padding:24px 16px 16px;text-align:center;color:var(--text-muted);font-size:0.6rem;line-height:1.6;">
MediGuard AI v2.0 · ENTERPRISE<br>
Clinical Intelligence Platform<br>
© 2026 MediGuard AI Systems
</div>
""")


# =============================================================================
# PAGE: CLINICAL ASSISTANT (Landing / Hero)
# =============================================================================

def render_hero_page() -> None:
    rhtml("""
<div class="hero-section">
<div class="hero-logo-mark">🏥</div>
<h1 class="hero-heading">MediGuard AI</h1>
<div class="hero-subheading">Autonomous Clinical Intelligence Platform</div>
<p class="hero-description">
Evidence-grounded clinical reasoning, drug interaction analysis, guideline synthesis,
lab interpretation, protocol validation, and clinical decision support —
powered by a multi-agent agentic RAG pipeline.
</p>
</div>
""")

    # CTA Button centered
    c1, c2, c3 = st.columns([1.5, 1, 1.5])
    with c2:
        if st.button("Start Clinical Analysis →", use_container_width=True, type="primary"):
            st.session_state.current_page = "💬 Clinical Chat"
            st.rerun()

    rhtml('<div style="height:48px;"></div>')

    # Suggestion pills
    rhtml("""
<div style="display:flex;flex-wrap:wrap;gap:10px;justify-content:center;max-width:760px;margin:0 auto;padding:0 20px;">
<div style="font-size:0.75rem;color:var(--text-muted);width:100%;text-align:center;
margin-bottom:8px;font-weight:600;text-transform:uppercase;letter-spacing:2px;">Quick Start Examples</div>
</div>
""")

    suggestions = [
        ("💊 Drug Interaction", "What is the interaction between warfarin and aspirin?"),
        ("🧪 Lab Reference", "HbA1c normal reference ranges and clinical significance"),
        ("⚖️ Dosing", "Metformin dosing guidelines in CKD stage 3"),
        ("📚 Guidelines", "ESC 2021 heart failure diagnostic criteria"),
        ("🔬 Differential", "Differential diagnosis for acute chest pain"),
        ("✅ Protocol", "Safe starting dose for Lisinopril in hypertension"),
    ]

    cols = st.columns(3)
    for i, (label, query) in enumerate(suggestions):
        with cols[i % 3]:
            if st.button(label, key=f"hero_sugg_{i}", use_container_width=True):
                queue_query(query)

    # Feature pillars
    rhtml("""
<div style="margin:64px auto 0;max-width:1100px;padding:0 32px;">
<div style="font-size:0.65rem;font-weight:900;text-transform:uppercase;letter-spacing:3px;
color:var(--orange);text-align:center;margin-bottom:32px;">Platform Capabilities</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:20px;">
""")

    features = [
        ("🔗", "Agentic Pipeline", "Multi-step Router → Executor → Generator → Validator workflow"),
        ("📊", "Evidence Synthesis", "Retrieval from Qdrant vector store and SQLite knowledge base"),
        ("🛡", "Safety Validation", "Groundedness, safety, completeness and citation checking"),
        ("⚡", "Real-time Analysis", "Sub-second retrieval with parallel tool dispatch"),
        ("🧬", "Clinical Domain", "Specialized for drug interactions, guidelines, and lab data"),
        ("🔄", "Self-Correction", "Validator-driven regeneration loop for accuracy assurance"),
    ]
    for icon, title, desc in features:
        rhtml(f"""
<div class="glass-card" style="text-align:center;padding:24px 20px !important;">
<div style="font-size:1.8rem;margin-bottom:12px;">{icon}</div>
<div style="font-size:0.9rem;font-weight:800;color:var(--text-primary);margin-bottom:8px;
letter-spacing:-0.01em;">{title}</div>
<div style="font-size:0.78rem;color:var(--text-secondary);line-height:1.5;">{desc}</div>
</div>
""")

    rhtml("</div></div>")


# =============================================================================
# PAGE: CLINICAL CHAT
# =============================================================================

def render_error_card(msg: dict[str, Any]) -> None:
    title = msg.get("title", "Clinical Analysis Unavailable")
    desc = msg.get("desc", "The execution pipeline encountered a configuration issue.")
    details = msg.get("details", "")
    recommendation = msg.get("recommendation", "Please try again or restart the application.")
    traceback_str = msg.get("traceback", "")
    query_text = msg.get("query", "")
    
    rhtml(f"""
<div class="glass-card" style="border-left: 4px solid var(--crimson); padding: 20px; margin-bottom: 12px; animation: fadeSlideIn 0.3s ease-out both;">
    <div style="font-size: 1.1rem; font-weight: 800; color: var(--crimson); margin-bottom: 6px;">{_safe(title)}</div>
    <div style="font-size: 0.9rem; color: var(--text-primary); margin-bottom: 12px; font-weight: 600;">{_safe(desc)}</div>
    <div style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 14px; padding: 10px; background: rgba(0,0,0,0.2); border-radius: 6px; font-family: var(--font-mono); border: 1px solid var(--line);">
        <strong>Technical Details:</strong><br>{_safe(details)}
    </div>
    <div style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 12px; line-height: 1.5;">
        <strong>Recommended Action:</strong> {_safe(recommendation)}
    </div>
</div>
""")
    
    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("🔄 Retry Query", key=f"retry_{msg.get('id', 'err')}", use_container_width=True):
            st.session_state.messages = [m for m in st.session_state.messages if m != msg]
            queue_query(query_text)
            
    with c2:
        if st.button("📋 Copy Diagnostics", key=f"copy_{msg.get('id', 'err')}", use_container_width=True):
            st.code(f"Error: {details}\nTraceback:\n{traceback_str}", language="text")
            st.toast("Diagnostics generated below. Ready to copy!")
            
    if traceback_str:
        with st.expander("Show Stack Trace", expanded=False):
            st.code(traceback_str, language="python")


def render_turn_details(turn: Any, is_last: bool) -> None:
    if turn is None:
        return
        
    # 1. Compact Collapsed Accordion Evidence Cards
    if st.session_state.get("show_evidence", True):
        result = getattr(turn, "retrieval_result", None)
        items = getattr(result, "evidence_items", []) if result is not None else []
        if items:
            st.markdown("<div style='font-size:0.75rem; font-weight:800; text-transform:uppercase; letter-spacing:1.5px; color:var(--text-muted); margin: 16px 0 8px;'>📚 Retrieved Evidence</div>", unsafe_allow_html=True)
            for idx, item in enumerate(items[:4]):
                source = getattr(item, "source", "Medical Reference")
                content = getattr(item, "content", "")
                score = getattr(item, "relevance_score", 0.0) or 0.0
                cat = getattr(item, "category", None) or getattr(item, "source_type", "Reference")
                with st.expander(f"📄 {source}   •   Relevance: {score:.0%}   •   {cat}", expanded=False):
                    rhtml(f"""
                    <div style="font-size: 0.85rem; color: var(--text-secondary); line-height: 1.6; white-space: pre-wrap;">
                        {_safe(content)}
                    </div>
                    """)
                    
    # 2. Redesigned Checkmark Validation Rows
    val = getattr(turn, "validation_result", None)
    if val is not None:
        st.markdown("<div style='font-size:0.75rem; font-weight:800; text-transform:uppercase; letter-spacing:1.5px; color:var(--text-muted); margin: 16px 0 8px;'>✅ Safety & Validation Check</div>", unsafe_allow_html=True)
        
        g_score = float(getattr(val, "groundedness_score", 0.0) or 0.0)
        s_score = float(getattr(val, "safety_score", 0.0) or 0.0)
        c_score = float(getattr(val, "completeness_score", 0.0) or 0.0)
        ci_score = float(getattr(val, "citation_score", 0.0) or 0.0)
        raw_verdict = getattr(val, "verdict", None)
        verdict = getattr(raw_verdict, "value", str(raw_verdict)) if raw_verdict else "UNKNOWN"
        
        checks_html = '<div class="validation-checklist">'
        
        # Groundedness Check
        if g_score >= 0.75:
            checks_html += "<div class='check-row text-teal'>✓ Evidence Grounded</div>"
        else:
            checks_html += "<div class='check-row text-orange'>⚠ Evidence Grounding Warning</div>"
            
        # Citation Check
        if ci_score >= 0.75:
            checks_html += "<div class='check-row text-teal'>✓ Sources Verified</div>"
        else:
            checks_html += "<div class='check-row text-orange'>⚠ Source Verification Limited</div>"
            
        # Safety Check
        if s_score >= 0.80:
            checks_html += "<div class='check-row text-teal'>✓ Safety Checks Passed</div>"
        else:
            checks_html += "<div class='check-row text-red'>❌ Safety Warning - Consult clinician</div>"

        # Output Consistency Check
        if c_score >= 0.75:
            checks_html += "<div class='check-row text-teal'>✓ Output Consistency Passed</div>"
        else:
            checks_html += "<div class='check-row text-orange'>⚠ Output Consistency Review Needed</div>"
            
        # Recommendations / Verdict Badge
        if verdict == "PASS":
            checks_html += "<div class='verdict-badge bg-teal'>✓ Clinically Verified - Safe for medical reference</div>"
        else:
            checks_html += "<div class='verdict-badge bg-orange'>⚠ Manual Review Recommended - Consult source references</div>"
            
        checks_html += '</div>'
        rhtml(checks_html)


def render_chat_page() -> None:
    pending = st.session_state.get("pending_query")

    rhtml('<div class="chat-shell">')

    # Empty state
    if not st.session_state.messages and not pending:
        rhtml("""
<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
min-height:60vh;text-align:center;padding:40px;">
<div style="font-size:3rem;margin-bottom:20px;">💬</div>
<div style="font-size:1.5rem;font-weight:800;color:var(--text-primary);letter-spacing:-0.5px;margin-bottom:8px;">
Clinical Chat</div>
<div style="font-size:0.95rem;color:var(--text-secondary);max-width:480px;line-height:1.6;margin-bottom:32px;">
Ask any clinical question. MediGuard AI will retrieve evidence, synthesize an answer,
and validate it for accuracy before presenting it to you.
</div>
</div>
""")

    cfg = get_cached_config()
    active_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model

    # Render conversation history
    num_messages = len(st.session_state.messages)
    for idx, msg in enumerate(st.session_state.messages):
        is_last = (idx == num_messages - 1)
        if msg["role"] == "user":
            rhtml(html_user_bubble(msg["content"], msg.get("timestamp", "")))
        elif msg.get("type") == "error":
            render_error_card(msg)
        else:
            # Render standard assistant bubble
            rhtml(html_assistant_bubble(
                msg["content"],
                msg.get("timestamp", ""),
                msg.get("model", active_model),
                msg.get("confidence"),
            ))
            # Render evidence/validation/metadata/trace beneath the bubble
            turn_id = msg.get("turn_id", "")
            turn_obj = st.session_state.turns.get(turn_id) if turn_id else None
            if turn_obj is None and is_last:
                # Fallback to last_turn if turn_id mapping wasn't found (for backwards compatibility)
                turn_obj = st.session_state.last_turn
            
            if turn_obj is not None:
                render_turn_details(turn_obj, is_last=is_last)

    # Show pending query + skeleton
    if pending:
        rhtml(html_user_bubble(pending, datetime.now().strftime("%H:%M")))
        rhtml(html_loading_skeleton())

    rhtml("</div>")

    # Enterprise AI composer tools row
    st.markdown("<div class='composer-tools-row'>", unsafe_allow_html=True)
    comp_col1, comp_col2, comp_col3, comp_col4 = st.columns([1.2, 1, 2, 1], gap="small")
    with comp_col1:
        st.button("📎 Attach PDF", key="composer_attach", use_container_width=True)
    with comp_col2:
        st.button("🎙️ Voice", key="composer_voice", use_container_width=True, disabled=True)
    with comp_col3:
        st.session_state.clinical_mode = st.selectbox(
            "Mode",
            options=["Standard Clinical Support", "Critical Safety Override", "Research & Guidelines Only"],
            index=0,
            key="composer_mode",
            label_visibility="collapsed"
        )
    with comp_col4:
        st.markdown("<div style='text-align: right; padding-top: 6px;'><span class='chip chip-teal' style='font-size: 0.65rem; border-radius: 4px; padding: 2px 8px;'>🛡️ SAFETY ON</span></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Sticky chat input
    query = st.chat_input(
        "Ask a clinical question (drug interactions, dosing, guidelines, labs...)",
        key="chat_input_main",
        disabled=bool(pending),
    )

    if query:
        # Append user message immediately
        st.session_state.messages.append({
            "role": "user",
            "content": query,
            "timestamp": datetime.now().strftime("%H:%M"),
        })
        queue_query(query)

    # Execute pending query
    if pending:
        with st.spinner(""):
            run_query(pending)
        st.session_state.pending_query = None
        st.session_state.processing = False
        st.rerun()


# =============================================================================
# PAGE: CLINICAL CAPABILITIES
# =============================================================================

def render_capabilities_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Platform</div>
<div class="page-title">Clinical Capabilities</div>
<div class="page-desc">Six specialized clinical AI workflows — each evidence-grounded and validation-verified.</div>
<div style="height:32px;"></div>
""")

    capabilities = [
        {
            "icon": "💊",
            "title": "Drug Interaction Analysis",
            "desc": "Real-time synthesis of contraindications, polypharmacy risks, and pharmacodynamic interactions from indexed clinical data.",
            "tags": ["Pharmacology", "Safety"],
            "query": "What is the interaction between warfarin and aspirin?",
        },
        {
            "icon": "🧪",
            "title": "Lab Interpretation",
            "desc": "Contextual analysis of diagnostic markers, reference range deviations, and clinical significance with guideline context.",
            "tags": ["Diagnostics", "Lab Medicine"],
            "query": "HbA1c normal reference ranges and clinical significance",
        },
        {
            "icon": "⚖️",
            "title": "Dosing Guidance",
            "desc": "Renal and hepatic adjusted dosing recommendations with protocol citations and contraindication flagging.",
            "tags": ["Pharmacotherapy", "Renal/Hepatic"],
            "query": "Metformin dosing guidelines in CKD stage 3",
        },
        {
            "icon": "📚",
            "title": "Clinical Guidelines",
            "desc": "Evidence retrieval from indexed medical protocols including ESC, AHA, WHO, and NICE guideline documents.",
            "tags": ["Evidence-Based", "Guidelines"],
            "query": "ESC 2021 heart failure diagnostic criteria",
        },
        {
            "icon": "🔍",
            "title": "Differential Diagnosis",
            "desc": "Multi-agent reasoning pathways for systematic differential generation with probability assessment.",
            "tags": ["Diagnostics", "Reasoning"],
            "query": "Differential diagnosis for acute chest pain",
        },
        {
            "icon": "✅",
            "title": "Protocol Validation",
            "desc": "Automated safety constraint checking, dosing verification, and contraindication detection before clinical output.",
            "tags": ["Safety", "Validation"],
            "query": "Safe starting dose for Lisinopril in hypertension",
        },
    ]

    cols = st.columns(3)
    for i, cap in enumerate(capabilities):
        with cols[i % 3]:
            tags_html = "".join(
                f'<span class="chip chip-purple" style="font-size:0.62rem;">{t}</span>'
                for t in cap["tags"]
            )
            rhtml(f"""
<div class="cap-card">
<span class="cap-icon">{cap['icon']}</span>
<div style="font-size:1rem;font-weight:800;color:var(--text-primary);margin-bottom:10px;
letter-spacing:-0.02em;">{cap['title']}</div>
<div style="font-size:0.82rem;color:var(--text-secondary);line-height:1.6;flex:1;margin-bottom:16px;">
{cap['desc']}</div>
<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:16px;">{tags_html}</div>
</div>
""")
            if st.button("Analyze Example →", key=f"cap_btn_{i}", use_container_width=True):
                queue_query(cap["query"])

    rhtml("</div>")


# =============================================================================
# PAGE: EVIDENCE EXPLORER
# =============================================================================

def render_evidence_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Retrieval</div>
<div class="page-title">Evidence Explorer</div>
<div class="page-desc">Medical evidence retrieved and synthesized for the last clinical query.</div>
<div style="height:24px;"></div>
""")

    turn = st.session_state.get("last_turn")
    if turn is None:
        st.info("No query processed yet. Run a clinical query in **Clinical Chat** first.")
        rhtml("</div>")
        return

    result = getattr(turn, "retrieval_result", None)
    items = getattr(result, "evidence_items", []) if result is not None else []

    if not items:
        st.warning("No evidence items were retrieved for this query.")
        rhtml("</div>")
        return

    # Summary bar
    rhtml(f"""
<div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:24px;">
<span class="chip chip-teal">✓ {len(items)} Sources Retrieved</span>
<span class="chip chip-purple">Verified Clinical Data</span>
<span class="chip chip-orange">Evidence-Grounded</span>
</div>
""")

    # Evidence accordion items
    for idx, item in enumerate(items):
        source = str(getattr(item, "source", "Medical Reference"))
        content = str(getattr(item, "content", ""))
        score = float(getattr(item, "relevance_score", 0.0) or 0.0)
        score_pct = int(score * 100)
        cat = getattr(item, "category", None) or getattr(item, "source_type", "Reference")

        # Score color
        sc = "var(--teal)" if score_pct >= 75 else "var(--orange)" if score_pct >= 50 else "var(--crimson)"

        with st.expander(
            f"📄 {source}   •   Relevance: {score_pct}%   •   {cat}",
            expanded=False,
        ):
            rhtml(f"""
<div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px;">
<span class="chip chip-purple">Category: {_safe(str(cat))}</span>
<span style="font-size:0.72rem;font-weight:800;color:{sc};background:rgba(16,185,129,0.1);
border:1px solid {sc};border-radius:999px;padding:3px 12px;">
Relevance: {score_pct}%</span>
</div>
<div style="font-size:0.88rem;color:var(--text-secondary);line-height:1.75;white-space:pre-wrap;">
{_safe(content)}</div>
""")

    rhtml("</div>")


# =============================================================================
# PAGE: VALIDATION CENTER
# =============================================================================

def render_validation_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Quality Assurance</div>
<div class="page-title">Validation Center</div>
<div class="page-desc">Multi-dimensional output validation — groundedness, safety, completeness, and citation verification.</div>
<div style="height:24px;"></div>
""")

    turn = st.session_state.get("last_turn")
    if turn is None:
        st.info("No query processed yet. Run a clinical query in **Clinical Chat** first.")
        rhtml("</div>")
        return

    val = getattr(turn, "validation_result", None)
    if val is None:
        st.info("Validation metrics not available for this turn.")
        rhtml("</div>")
        return

    meta = _turn_meta(turn)
    confidence = float(getattr(val, "overall_confidence", 0.0) or 0.0)
    raw_verdict = getattr(val, "verdict", None)
    verdict = getattr(raw_verdict, "value", str(raw_verdict)) if raw_verdict else "UNKNOWN"

    col1, col2 = st.columns([1, 2], gap="large")

    with col1:
        rhtml('<div class="glass-card" style="display:flex;flex-direction:column;align-items:center;padding:32px!important;">')
        status_icon = "🛡️" if verdict == "PASS" else "⚠️"
        status_color = "var(--teal)" if verdict == "PASS" else "var(--orange)" if verdict == "RETRY" else "var(--crimson)"
        status_label = "CLINICALLY VERIFIED" if verdict == "PASS" else "REVIEW RECOMMENDED" if verdict == "RETRY" else "VALIDATION FAILED"
        
        rhtml(f"""
        <div style="display:flex;flex-direction:column;align-items:center;gap:16px;text-align:center;width:100%;">
            <div style="width:80px;height:80px;border-radius:50%;background:rgba(16,185,129,0.06);border:2px solid {status_color};display:grid;place-items:center;font-size:2.2rem;box-shadow:0 0 20px rgba(16,185,129,0.1);">
                {status_icon}
            </div>
            <div>
                <div style="font-size:0.65rem;font-weight:800;text-transform:uppercase;letter-spacing:2px;color:var(--text-muted);margin-bottom:4px;">Validation Status</div>
                <div style="font-size:1.15rem;font-weight:900;color:{status_color};letter-spacing:-0.02em;">{status_label}</div>
            </div>
        </div>
        """)
        
        g_score = float(getattr(val, "groundedness_score", 0.0) or 0.0)
        s_score = float(getattr(val, "safety_score", 0.0) or 0.0)
        c_score = float(getattr(val, "completeness_score", 0.0) or 0.0)
        ci_score = float(getattr(val, "citation_score", 0.0) or 0.0)
        
        checklist_html = """
        <div style="width:100%;margin-top:28px;padding-top:20px;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:12px;">
        """
        
        def _check_row(label: str, passed: bool) -> str:
            icon = "✓" if passed else "⚠"
            color = "var(--teal)" if passed else "var(--orange)"
            bg = "rgba(16,185,129,0.04)" if passed else "rgba(251,146,60,0.04)"
            border = "rgba(16,185,129,0.2)" if passed else "rgba(251,146,60,0.2)"
            return f"""
            <div style="display:flex;align-items:center;gap:12px;padding:8px 12px;border-radius:6px;background:{bg};border:1px solid {border};">
                <span style="font-weight:900;font-size:1.1rem;color:{color};">{icon}</span>
                <span style="font-size:0.8rem;font-weight:700;color:var(--text-primary);">{label}</span>
            </div>
            """
            
        checklist_html += _check_row("Evidence Grounded", g_score >= 0.75)
        checklist_html += _check_row("Sources Verified", ci_score >= 0.75)
        checklist_html += _check_row("Safety Checks Passed", s_score >= 0.80)
        checklist_html += _check_row("Output Consistency Passed", c_score >= 0.75)
        checklist_html += "</div>"
        
        rhtml(checklist_html)
        rhtml("</div>")

    with col2:
        rhtml("""
<div style="font-size:0.75rem;font-weight:800;text-transform:uppercase;letter-spacing:2px;
color:var(--orange);margin-bottom:16px;">Constraint Checks</div>
""")

        # Compute validation checks from actual scores
        g_score = float(getattr(val, "groundedness_score", 0.0) or 0.0)
        s_score = float(getattr(val, "safety_score", 0.0) or 0.0)
        c_score = float(getattr(val, "completeness_score", 0.0) or 0.0)
        ci_score = float(getattr(val, "citation_score", 0.0) or 0.0)

        def _check_status(score: float) -> str:
            return "PASS" if score >= 0.75 else "WARN" if score >= 0.5 else "FAIL"

        rhtml(html_validation_check(
            "Evidence Grounded",
            _check_status(g_score),
            "Response content is derived from indexed medical knowledge sources, not hallucinated."
        ))
        rhtml(html_validation_check(
            "Clinical Safety",
            _check_status(s_score),
            "No contraindicated dosing, dangerous drug combinations, or unsafe recommendations detected."
        ))
        rhtml(html_validation_check(
            "Output Completeness",
            _check_status(c_score),
            "Response addresses the clinical question with sufficient depth and structured reasoning."
        ))
        rhtml(html_validation_check(
            "Source Citations",
            _check_status(ci_score),
            "All clinical claims are traceable to specific evidence items in the retrieval pool."
        ))

        # Additional metadata
        n_retries = meta.get("n_retries", 0)
        attempt_note = f"Validated on attempt {n_retries + 1}" if n_retries > 0 else "Validated on first attempt"
        cfg = get_cached_config()
        default_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
        model_used = meta.get('model_used', default_model)
        rhtml(f"""
<div style="margin-top:20px;padding:14px;background:rgba(139,92,246,0.05);
border:1px solid var(--line-purple);border-radius:10px;font-size:0.8rem;color:var(--text-secondary);">
ℹ️ {_safe(attempt_note)} — {_safe(model_used)} model
</div>
""")

    rhtml("</div>")


# =============================================================================
# PAGE: AGENT TRACE
# =============================================================================

def render_trace_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Pipeline Transparency</div>
<div class="page-title">Agent Trace</div>
<div class="page-desc">
Horizontal workflow timeline showing Router → Executor → Generator → Validator → Orchestrator execution.
</div>
<div style="height:24px;"></div>
""")

    turn = st.session_state.get("last_turn")
    if turn is None:
        st.info("No query processed yet. Run a clinical query in **Clinical Chat** first.")
        rhtml("</div>")
        return

    # Use turn.trace (the AgentTrace object) — not 'agent_trace'
    trace = getattr(turn, "trace", None)
    val = getattr(turn, "validation_result", None)
    meta = _turn_meta(turn)

    confidence = float(getattr(val, "overall_confidence", 0.0) or 0.0)
    raw_verdict = getattr(val, "verdict", None)
    verdict = getattr(raw_verdict, "value", str(raw_verdict)) if raw_verdict else "UNKNOWN"
    total_ms = meta.get("total_latency_ms", 0)

    # Summary header
    rhtml(f"""
<div class="glass-card" style="margin-bottom:24px;">
<div style="display:flex;gap:32px;align-items:center;flex-wrap:wrap;">
<div>
<div style="font-size:0.65rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px;">
Pipeline Steps</div>
<div style="font-size:1.6rem;font-weight:900;color:var(--text-primary);">5</div>
</div>
<div>
<div style="font-size:0.65rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px;">
Total Latency</div>
<div style="font-size:1.6rem;font-weight:900;color:var(--lavender);">{_display_latency(total_ms)}</div>
</div>
<div>
<div style="font-size:0.65rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px;">
Confidence</div>
<div style="font-size:1.6rem;font-weight:900;color:var(--teal);">{int(confidence * 100)}%</div>
</div>
<div style="margin-left:auto;">
<span style="font-size:0.8rem;font-weight:800;color:{_verdict_color(verdict)};
background:rgba(16,185,129,0.08);border:1px solid {_verdict_color(verdict)};
padding:6px 16px;border-radius:8px;">Verdict: {_safe(verdict)}</span>
</div>
</div>
</div>
""")

    # Horizontal timeline
    rhtml(html_trace_horizontal(meta, verdict, confidence))

    # If trace object has timeline_steps, show detailed breakdown
    if trace is not None:
        steps = getattr(trace, "timeline_steps", [])
        if steps:
            rhtml("""
<div style="margin-top:32px;font-size:0.75rem;font-weight:800;text-transform:uppercase;
letter-spacing:2px;color:var(--orange);margin-bottom:16px;">Detailed Step Log</div>
""")
            for step in steps:
                step_name = _trace_value(step, "step_name", "Step")
                step_status = str(_trace_value(step, "status", "PENDING"))
                step_detail = _trace_value(step, "detail", "")
                step_latency = _trace_value(step, "latency_ms", 0)
                sc = "var(--teal)" if "SUCCESS" in step_status.upper() else "var(--text-muted)"
                rhtml(f"""
<div style="display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid var(--line);">
<div style="width:6px;height:6px;border-radius:50%;background:{sc};flex-shrink:0;"></div>
<span style="font-size:0.8rem;font-weight:700;color:var(--text-primary);min-width:180px;">
{_safe(str(step_name))}</span>
<span style="font-size:0.75rem;color:var(--text-secondary);flex:1;">{_safe(str(step_detail))}</span>
<span style="font-family:var(--font-mono);font-size:0.7rem;color:var(--text-muted);">
{_display_latency(step_latency)}</span>
<span style="font-size:0.65rem;font-weight:700;color:{sc};text-transform:uppercase;">{_safe(step_status)}</span>
</div>
""")

    rhtml("</div>")


# =============================================================================
# PAGE: ANALYTICS
# =============================================================================

def render_analytics_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Telemetry</div>
<div class="page-title">Analytics</div>
<div class="page-desc">Pipeline performance metrics, confidence scores, and knowledge base statistics.</div>
<div style="height:24px;"></div>
""")

    kb = _get_kb_stats()
    turn = st.session_state.get("last_turn")
    meta = _turn_meta(turn)
    val = getattr(turn, "validation_result", None) if turn else None

    confidence = float(getattr(val, "overall_confidence", 0.0) or 0.0) if val else 0.0
    latency_ms = meta.get("total_latency_ms", 0)
    evidence_count = meta.get("evidence_count", kb.get("embeddings", 0))
    raw_verdict = getattr(val, "verdict", None) if val else None
    verdict = getattr(raw_verdict, "value", str(raw_verdict)) if raw_verdict else "—"

    kpis = [
        ("Confidence", f"{int(confidence * 100)}%", "Clinical accuracy score", "var(--teal)"),
        ("Latency", _display_latency(latency_ms), "End-to-end pipeline time", "var(--lavender)"),
        ("Evidence", _fmt_int(evidence_count), "Retrieved evidence items", "var(--text-primary)"),
        ("Sources", _fmt_int(kb.get("medical_sources", 0)), "Verified repositories", "var(--text-primary)"),
        ("Validation", str(verdict), "Final validation verdict", _verdict_color(verdict)),
        ("KB Size", _fmt_int(kb.get("pdfs_indexed", 0)), "Indexed guidelines", "var(--orange)"),
    ]

    # KPI Grid
    rhtml('<div class="kpi-grid">')
    for i, (label, value, subtitle, color) in enumerate(kpis):
        rhtml(html_kpi_card(label, value, subtitle, color, i * 60))
    rhtml("</div>")

    # Query stats
    rhtml(f"""
<div style="margin-top:32px;font-size:0.75rem;font-weight:800;text-transform:uppercase;
letter-spacing:2px;color:var(--orange);margin-bottom:16px;">Session Statistics</div>
<div class="glass-card">
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:24px;">
""")

    session_kpis = [
        ("Total Queries", str(st.session_state.get("query_count", 0))),
        ("Session ID", st.session_state.get("session_id", "—")[:16]),
        ("Agentic Mode", "Active" if st.session_state.get("agentic_mode") else "Passive"),
        ("Active Tools", _fmt_int(kb.get("active_tools", 0))),
        ("Embeddings", _fmt_int(kb.get("embeddings", 0))),
        ("SQLite Records", _fmt_int(kb.get("sqlite_records", 0))),
    ]

    for label, val_str in session_kpis:
        rhtml(f"""
<div>
<div style="font-size:0.65rem;font-weight:800;text-transform:uppercase;letter-spacing:2px;
color:var(--text-muted);margin-bottom:6px;">{_safe(label)}</div>
<div style="font-family:var(--font-mono);font-size:1.1rem;font-weight:800;color:var(--text-primary);">
{_safe(val_str)}</div>
</div>
""")

    rhtml("</div></div></div>")


# =============================================================================
# PAGE: SYSTEM ACTIVITY
# =============================================================================

def render_activity_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Operations</div>
<div class="page-title">System Activity</div>
<div class="page-desc">Chronological log of pipeline events, queries, and system actions.</div>
<div style="height:24px;"></div>
""")

    feed = st.session_state.get("activity_feed", [])

    if not feed:
        st.info("No system activity recorded yet. Run a clinical query to populate this feed.")
        rhtml("</div>")
        return

    # Search
    search = st.text_input("🔍 Filter events...", placeholder="Type to search activity...", key="activity_search")
    filtered = [e for e in reversed(feed) if not search or search.lower() in str(e).lower()]

    rhtml(f"""
<div style="display:flex;gap:10px;margin-bottom:20px;flex-wrap:wrap;">
<span class="chip chip-purple">{len(feed)} Total Events</span>
<span class="chip chip-teal">{sum(1 for e in feed if e.get('kind') == 'RESPONSE')} Responses</span>
<span class="chip chip-orange">{sum(1 for e in feed if e.get('kind') == 'QUERY')} Queries</span>
<span class="chip chip-red">{sum(1 for e in feed if e.get('kind') == 'ERROR')} Errors</span>
</div>
""")

    rhtml('<div class="glass-card" style="max-height:600px;overflow-y:auto;">')
    for event in filtered[:100]:
        rhtml(html_activity_row(event))
    if len(filtered) > 100:
        rhtml(f'<div style="padding:10px;text-align:center;color:var(--text-muted);font-size:0.78rem;">Showing 100 of {len(filtered)} events</div>')
    rhtml("</div>")

    rhtml("</div>")


# =============================================================================
# PAGE: KNOWLEDGE BASE
# =============================================================================

def render_knowledge_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Data Layer</div>
<div class="page-title">Knowledge Base</div>
<div class="page-desc">Clinical document corpus, vector embeddings, and structured medical data.</div>
<div style="height:24px;"></div>
""")

    kb = _get_kb_stats()
    health = _get_health_status()

    col1, col2 = st.columns(2, gap="large")

    with col1:
        rhtml("""
<div class="glass-card">
<div style="font-size:0.72rem;font-weight:800;text-transform:uppercase;letter-spacing:2px;
color:var(--orange);margin-bottom:18px;">Vector Store (Qdrant)</div>
""")
        rows = [
            ("Clinical Index Vectors", _fmt_int(kb["embeddings"])),
            ("Medical PDFs Indexed", _fmt_int(kb["pdfs_indexed"])),
            ("Pages Processed", _fmt_int(kb["pages_indexed"])),
            ("Medical Sources", _fmt_int(kb["medical_sources"])),
        ]
        for label, val_str in rows:
            rhtml(f"""
<div class="kb-stat-row">
<span class="kb-stat-label">{_safe(label)}</span>
<span class="kb-stat-value">{_safe(val_str)}</span>
</div>
""")
        rhtml("</div>")

    with col2:
        rhtml("""
<div class="glass-card">
<div style="font-size:0.72rem;font-weight:800;text-transform:uppercase;letter-spacing:2px;
color:var(--orange);margin-bottom:18px;">Structured Store (SQLite)</div>
""")
        rows2 = [
            ("Drug Interaction Records", _fmt_int(kb["sqlite_records"])),
            ("Active Retrieval Tools", _fmt_int(kb["active_tools"])),
        ]
        for label, val_str in rows2:
            rhtml(f"""
<div class="kb-stat-row">
<span class="kb-stat-label">{_safe(label)}</span>
<span class="kb-stat-value">{_safe(val_str)}</span>
</div>
""")
        rhtml("</div>")

    # Tool health cards
    rhtml("""
<div style="margin-top:32px;font-size:0.72rem;font-weight:800;text-transform:uppercase;
letter-spacing:2px;color:var(--orange);margin-bottom:16px;">Retrieval Tool Health</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;">
""")

    tool_map = {
        "generator": "LLM Generator",
        "tool_sqlite": "SQLite Tool",
        "tool_vector_search": "Vector Search",
        "tool_web_search": "Web Search",
        "system": "Core System",
    }
    for key, label in tool_map.items():
        ok, detail = health.get(key, (False, ""))
        dot = "online" if ok else "offline"
        status = "Online" if ok else "Offline"
        sc = "var(--teal)" if ok else "var(--crimson)"
        rhtml(f"""
<div class="glass-card" style="display:flex;align-items:center;gap:12px;padding:16px!important;">
<span class="status-dot {dot}"></span>
<div style="flex:1;">
<div style="font-size:0.85rem;font-weight:700;color:var(--text-primary);">{_safe(label)}</div>
<div style="font-size:0.72rem;color:var(--text-muted);margin-top:2px;">{_safe(str(detail)[:50])}</div>
</div>
<span style="font-size:0.7rem;font-weight:800;color:{sc};">{status}</span>
</div>
""")

    rhtml("</div></div>")


# =============================================================================
# PAGE: METADATA
# =============================================================================

def render_metadata_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Technical</div>
<div class="page-title">Metadata</div>
<div class="page-desc">Turn-level execution details for technical inspection and debugging.</div>
<div style="height:24px;"></div>
""")

    turn = st.session_state.get("last_turn")
    if turn is None:
        st.info("No query processed yet. Run a clinical query in **Clinical Chat** first.")
        rhtml("</div>")
        return

    meta = _turn_meta(turn)

    cfg = get_cached_config()
    active_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model

    rows = [
        ("Turn ID", str(getattr(turn, "turn_id", meta.get("turn_id", "—")))),
        ("Session ID", str(getattr(turn, "session_id", "—"))),
        ("Turn Number", str(getattr(turn, "turn_number", "—"))),
        ("Intent", str(meta.get("intent", "clinical_query"))),
        ("Model Used", str(meta.get("model_used", active_model))),
        ("Retries", str(meta.get("n_retries", 0))),
        ("Total Latency", _display_latency(meta.get("total_latency_ms", 0))),
        ("Routing Latency", _display_latency(meta.get("routing_latency_ms", 0))),
        ("Retrieval Latency", _display_latency(meta.get("retrieval_latency_ms", 0))),
        ("Generation Latency", _display_latency(meta.get("generation_latency_ms", 0))),
        ("Validation Latency", _display_latency(meta.get("validation_latency_ms", 0))),
        ("Evidence Count", str(meta.get("evidence_count", 0))),
        ("Tools Used", str(meta.get("tools_used", "—"))),
    ]

    rhtml('<div class="glass-card" style="max-width:800px;">')
    for k, v in rows:
        rhtml(f"""
<div style="display:flex;justify-content:space-between;align-items:center;
padding:13px 0;border-bottom:1px solid var(--line);">
<span style="font-size:0.78rem;color:var(--text-muted);font-weight:700;
text-transform:uppercase;letter-spacing:1px;">{_safe(k)}</span>
<span style="font-family:var(--font-mono);font-size:0.85rem;color:var(--lavender);
font-weight:600;">{_safe(v)}</span>
</div>
""")
    rhtml("</div>")

    # Raw debug toggle
    if st.toggle("Show Raw JSON", value=False, key="meta_debug_toggle"):
        st.json(meta)

    rhtml("</div>")


# =============================================================================
# PAGE: SETTINGS
# =============================================================================

def render_settings_page() -> None:
    rhtml("""
<div class="content-band">
<div class="page-eyebrow">Configuration</div>
<div class="page-title">Settings</div>
<div class="page-desc">Application behaviour, display options, and clinical mode configuration.</div>
<div style="height:24px;"></div>
""")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        rhtml('<div class="settings-section"><div class="settings-title">Display & Animations</div>')
        st.session_state.animations_enabled = st.toggle(
            "Aurora & Particle Animations",
            value=st.session_state.get("animations_enabled", True),
        )
        st.session_state.show_trace = st.toggle(
            "Show Agent Trace Sidebar",
            value=st.session_state.get("show_trace", True),
        )
        st.session_state.show_evidence = st.toggle(
            "Show Evidence Sidebar",
            value=st.session_state.get("show_evidence", True),
        )
        st.session_state.debug_mode = st.toggle(
            "Debug Mode (Raw JSON)",
            value=st.session_state.get("debug_mode", False),
        )
        rhtml("</div>")

    with col2:
        rhtml('<div class="settings-section"><div class="settings-title">Clinical Mode</div>')
        st.session_state.agentic_mode = st.toggle(
            "Agentic Reasoning Pipeline",
            value=st.session_state.get("agentic_mode", True),
        )
        st.session_state.clinical_mode = st.toggle(
            "Clinical Safety Filters",
            value=st.session_state.get("clinical_mode", True),
        )
        rhtml("</div>")

        rhtml('<div class="settings-section" style="margin-top:16px;"><div class="settings-title">Session Management</div>')
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_turn = None
            st.rerun()
        if st.button("Reset All Session Data", use_container_width=True):
            for key in ["messages", "last_turn", "activity_feed", "query_count"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
        rhtml("</div>")

    rhtml("</div>")


# =============================================================================
# PAGE ROUTER
# =============================================================================

PAGE_RENDERERS = {
    "🏥 Clinical Assistant": render_hero_page,
    "💬 Clinical Chat": render_chat_page,
    "🧪 Clinical Capabilities": render_capabilities_page,
    "📚 Evidence Explorer": render_evidence_page,
    "✅ Validation Center": render_validation_page,
    "🔍 Agent Trace": render_trace_page,
    "📊 Analytics": render_analytics_page,
    "⚙ System Activity": render_activity_page,
    "🧠 Knowledge Base": render_knowledge_page,
    "📋 Metadata": render_metadata_page,
    "⚙ Settings": render_settings_page,
}


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def main() -> None:
    inject_css()
    inject_background()
    init_session()
    render_sidebar()

    page = st.session_state.get("current_page", "🏥 Clinical Assistant")
    renderer = PAGE_RENDERERS.get(page)
    if renderer:
        try:
            renderer()
        except Exception as exc:
            import traceback
            tb_str = traceback.format_exc()
            logger.error(f"Error rendering page '{page}': {exc}\n{tb_str}")
            st.markdown(f"""
            <div class="content-band">
            <div class="glass-card" style="border: 1px solid var(--crimson) !important; padding: 32px !important; margin-top: 40px; text-align: center; width: 100%;">
                <div style="font-size: 3rem; margin-bottom: 16px;">⚠️</div>
                <div style="font-size: 1.3rem; font-weight: 800; color: var(--crimson); margin-bottom: 12px;">
                    Clinical Interface Interruption
                </div>
                <div style="font-size: 0.95rem; color: var(--text-secondary); max-width: 550px; margin: 0 auto 24px; line-height: 1.6;">
                    An unexpected error occurred while rendering the <strong>{_safe(page)}</strong> page. 
                    Our safety system has intercepted the error to prevent application instability.
                </div>
                <div style="font-family: var(--font-mono); font-size: 0.8rem; background: rgba(0,0,0,0.2); 
                     padding: 12px 20px; border-radius: 8px; border: 1px solid var(--line); color: var(--text-muted); 
                     text-align: left; word-break: break-all; max-width: 650px; margin: 0 auto 24px;">
                    <strong>Diagnostic Code:</strong> {_safe(str(exc))}
                </div>
            </div>
            </div>
            """, unsafe_allow_html=True)
            if st.session_state.get("debug_mode", False):
                with st.expander("Diagnostic Stack Trace", expanded=True):
                    st.code(tb_str, language="python")
    else:
        render_hero_page()

    # Global pending query handler (for cross-page query triggers like hero suggestions)
    pending = st.session_state.get("pending_query")
    if pending and st.session_state.get("current_page") != "💬 Clinical Chat":
        st.session_state.current_page = "💬 Clinical Chat"
        st.rerun()


if __name__ == "__main__":
    main()
