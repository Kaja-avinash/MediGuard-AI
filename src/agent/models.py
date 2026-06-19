"""
MediGuard AI — Agent Data Models
=================================
Central Pydantic v2 model definitions for the entire agent layer.

Every component in the system communicates through these typed contracts:
  - Router     → produces ToolPlan
  - Executor   → produces ToolResult, RetrievalResult
  - Validator  → produces ValidationResult
  - Generator  → produces GenerationResult
  - Orchestrator → assembles AgentTrace
  - UI Layer   → consumes Turn (full conversation unit)

Design Principles:
  - All fields are explicitly typed (Python 3.10+ union syntax)
  - Validation is baked into models (ge/le constraints, non-empty)
  - Serializability: all models support .model_dump() / .model_dump_json()
  - Immutability: frozen=True where appropriate for thread-safety

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from loguru import logger
from pydantic import BaseModel, Field, computed_field, field_validator


# =============================================================================
# ENUMERATIONS
# =============================================================================

class ToolName(str, Enum):
    """Available retrieval tools in the MediGuard ecosystem."""
    SQLITE        = "sqlite"
    VECTOR_SEARCH = "vector_search"
    WEB_SEARCH    = "web_search"


class ValidationVerdict(str, Enum):
    """Outcome of a generator response validation check."""
    PASS  = "PASS"    # Response is grounded, safe, and complete
    RETRY = "RETRY"   # Response has minor issues; regenerate with feedback
    FAIL  = "FAIL"    # Response is dangerous or hallucinated; terminating

    def emoji(self) -> str:
        """Status emoji for UI display."""
        return {"PASS": "✅", "RETRY": "🔄", "FAIL": "❌"}[self.value]

    def css_class(self) -> str:
        """CSS class for trace badge styling."""
        return self.value.lower()


class IntentCategory(str, Enum):
    """
    Medical query intent categories identified by the router.

    Used to drive routing decisions and displayed in the agent trace.
    """
    DRUG_INTERACTION    = "drug_interaction"
    DRUG_INFORMATION    = "drug_information"
    LAB_REFERENCE       = "lab_reference"
    ICD_CODE            = "icd_code"
    DISEASE_TREATMENT   = "disease_treatment"
    CLINICAL_GUIDELINE  = "clinical_guideline"
    MEDICAL_NEWS        = "medical_news"
    DOSING_PROTOCOL     = "dosing_protocol"
    SYMPTOM_DIAGNOSIS   = "symptom_diagnosis"
    GENERAL_MEDICAL     = "general_medical"

    @classmethod
    def from_string(cls, value: str) -> "IntentCategory":
        """Case-insensitive parse. Returns GENERAL_MEDICAL on unknown value."""
        if not value:
            return cls.GENERAL_MEDICAL
        
        val = value.lower().strip()
        # Handle some common variations
        mapping = {
            "drug_info": "drug_information",
            "interaction": "drug_interaction",
            "icd": "icd_code",
            "guideline": "clinical_guideline",
            "news": "medical_news",
            "dosing": "dosing_protocol",
            "diagnosis": "symptom_diagnosis",
        }
        val = mapping.get(val, val)
        
        try:
            return cls(val)
        except ValueError:
            # Try to match by name if value fails
            try:
                return cls[value.upper()]
            except (ValueError, KeyError):
                logger.warning("IntentCategory: unknown value '{}', defaulting to GENERAL_MEDICAL", value)
                return cls.GENERAL_MEDICAL

    def display_name(self) -> str:
        """Human-readable intent label."""
        labels = {
            "drug_interaction":   "Drug Interaction",
            "drug_information":   "Drug Information",
            "lab_reference":      "Lab Reference",
            "icd_code":           "ICD Code Lookup",
            "disease_treatment":  "Disease Treatment",
            "clinical_guideline": "Clinical Guideline",
            "medical_news":       "Medical News",
            "dosing_protocol":    "Dosing Protocol",
            "symptom_diagnosis":  "Symptom / Diagnosis",
            "general_medical":    "General Medical",
        }
        return labels[self.value]

    @property
    def display_label(self) -> str:
        """Alias for display_name for router compatibility."""
        return self.display_name()

    def suggested_tools(self) -> list[ToolName]:
        """
        Default tool routing hint for this intent.
        Router LLM can override this based on query specifics.
        """
        routing_map: dict[str, list[ToolName]] = {
            "drug_interaction":   [ToolName.SQLITE],
            "drug_information":   [ToolName.SQLITE, ToolName.VECTOR_SEARCH],
            "lab_reference":      [ToolName.SQLITE],
            "icd_code":           [ToolName.SQLITE],
            "disease_treatment":  [ToolName.VECTOR_SEARCH],
            "clinical_guideline": [ToolName.VECTOR_SEARCH, ToolName.WEB_SEARCH],
            "medical_news":       [ToolName.WEB_SEARCH],
            "dosing_protocol":    [ToolName.VECTOR_SEARCH, ToolName.SQLITE],
            "symptom_diagnosis":  [ToolName.VECTOR_SEARCH, ToolName.SQLITE],
            "general_medical":    [ToolName.VECTOR_SEARCH],
        }
        return routing_map[self.value]


class TraceStepStatus(str, Enum):
    """
    Execution status of a single step in the agent workflow timeline.
    Used by the UI to render the correct dot color in the trace panel.
    """
    PENDING   = "pending"
    RUNNING   = "running"
    SUCCESS   = "success"
    PARTIAL   = "partial"
    FAILED    = "failed"
    SKIPPED   = "skipped"
    RETRY     = "retry"
    ERROR     = "error"


# =============================================================================
# CORE EVIDENCE MODELS
# =============================================================================

class EvidenceItem(BaseModel):
    """
    A single piece of retrieved evidence from any tool.

    This is the atomic unit of knowledge that flows through the system:
    Tool → Executor → Ranking → Generator → Response.
    """
    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for deduplication and logging.",
    )

    # --- Source Identity ---
    tool_name: ToolName = Field(
        ...,
        description="Which tool retrieved this evidence.",
    )

    source: str = Field(
        ...,
        description="The human-readable source of the data (e.g. filename, URL, table).",
    )

    # --- Data Content ---
    content: str = Field(
        ...,
        min_length=1,
        description="The raw text or structured data representation.",
    )

    # --- Scoring ---
    relevance_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Tool-specific similarity or relevance confidence.",
    )

    # --- Context Metadata ---
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Rich metadata (page numbers, section headers, timestamps).",
    )

    @computed_field  # type: ignore[misc]
    @property
    def source_display(self) -> str:
        """Formatted source for UI display."""
        if self.tool_name == ToolName.WEB_SEARCH:
            return self.source.replace("https://", "").replace("www.", "").split("/")[0]
        return self.source

    @computed_field  # type: ignore[misc]
    @property
    def snippet(self) -> str:
        """Truncated content for trace logs."""
        return self.content[:150] + "..." if len(self.content) > 150 else self.content


class ToolResult(BaseModel):
    """
    The complete output from a single tool execution.
    """
    tool_name: ToolName = Field(
        ...,
        description="Which tool produced this result.",
    )

    # --- Execution State ---
    success: bool = Field(
        ...,
        description="True if the tool executed without errors.",
    )

    # --- Evidence ---
    evidence_items: list[EvidenceItem] = Field(
        default_factory=list,
        description="Retrieved evidence chunks, ordered by relevance_score descending.",
    )

    # --- Error Handling ---
    error_message: str | None = Field(
        default=None,
        description="Error description if success=False. None if successful.",
    )

    error_type: str | None = Field(
        default=None,
        description="Exception class name for debugging (e.g. 'ConnectionError').",
    )

    # --- Performance ---
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock execution time in milliseconds.",
    )

    # --- Metadata ---
    query_used: str | None = Field(
        default=None,
        description="The exact query string sent to this tool (may differ from rewritten query).",
    )

    raw_count: int = Field(
        default=0,
        ge=0,
        description="Total results returned before relevance filtering.",
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Tool-specific execution metadata.",
    )

    executed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    @computed_field  # type: ignore[misc]
    @property
    def evidence_count(self) -> int:
        """Number of evidence items returned."""
        return len(self.evidence_items)

    @computed_field  # type: ignore[misc]
    @property
    def top_score(self) -> float:
        """Highest relevance score among evidence items. 0.0 if empty."""
        if not self.evidence_items:
            return 0.0
        return max(item.relevance_score for item in self.evidence_items)

    @computed_field  # type: ignore[misc]
    @property
    def avg_score(self) -> float:
        """Average relevance score. 0.0 if empty."""
        if not self.evidence_items:
            return 0.0
        return sum(item.relevance_score for item in self.evidence_items) / len(self.evidence_items)

    def get_top_k(self, k: int = 3) -> list[EvidenceItem]:
        """Return the top-k evidence items by relevance score."""
        return sorted(self.evidence_items, key=lambda x: x.relevance_score, reverse=True)[:k]

    def status_display(self) -> str:
        """One-line status for UI trace panel."""
        if self.success:
            return f"{self.evidence_count} results in {self.latency_ms:.0f}ms"
        return f"Failed: {self.error_message or 'Unknown error'}"


class RetrievalResult(BaseModel):
    """
    Merged output from all tools executed for a single query.

    The executor produces this by:
    1. Running all tools (parallel or sequential)
    2. Collecting ToolResult objects
    3. Merging and deduplicating evidence items
    4. Ranking by relevance score
    """
    model_config = {"frozen": False}

    tool_results: list[ToolResult] = Field(
        default_factory=list,
        description="Raw outputs from each tool.",
    )

    merged_evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Deduplicated, globally-ranked evidence from all tools.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def evidence_items(self) -> list[EvidenceItem]:
        """Alias for merged_evidence for validator/executor compatibility."""
        return self.merged_evidence

    total_latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Total wall-clock time for all tool executions.",
    )

    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    @computed_field  # type: ignore[misc]
    @property
    def evidence_count(self) -> int:
        """Total evidence items after merge + deduplication."""
        return len(self.merged_evidence)

    @computed_field  # type: ignore[misc]
    @property
    def source_count(self) -> int:
        """Total distinct sources in the evidence."""
        return len({item.source for item in self.merged_evidence})

    @computed_field  # type: ignore[misc]
    @property
    def has_evidence(self) -> bool:
        """True if at least one evidence item was retrieved."""
        return self.evidence_count > 0

    def get_context_for_generator(self, max_items: int = 8) -> str:
        """
        Build the full evidence context string for the LLM prompt.

        Args:
            max_items: Number of evidence chunks to include (best first).
        """
        context_parts = []
        for i, item in enumerate(self.merged_evidence[:max_items], 1):
            source_info = f"[SOURCE: {item.source_display}]"
            tool_info   = f"[TOOL: {item.tool_name.value}]"
            relevance   = f"[RELEVANCE: {item.relevance_score:.2f}]"
            context_parts.append(
                f"[EVIDENCE {i}]\n{source_info} {tool_info} {relevance}\n{item.content}"
            )

        return "\n\n".join(context_parts)

    @computed_field  # type: ignore[misc]
    @property
    def tools_used(self) -> list[ToolName]:
        """Tools that were successfully executed."""
        return list({r.tool_name for r in self.tool_results if r.success})

    @computed_field  # type: ignore[misc]
    @property
    def failed_tools(self) -> list[ToolName]:
        """Tools that raised errors."""
        return [r.tool_name for r in self.tool_results if not r.success]


# =============================================================================
# AGENT STATE MODELS
# =============================================================================

class ToolPlan(BaseModel):
    """
    Strategic execution plan produced by the router.
    """
    original_query: str = Field(
        ...,
        description="The verbatim query entered by the user.",
    )

    rewritten_query: str = Field(
        ...,
        description="The retrieval-optimized query produced by the rewriter.",
    )

    intent_category: IntentCategory = Field(
        ...,
        description="The medical intent classified by the router.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def intent(self) -> str:
        """Alias for intent_category.value for orchestrator compatibility."""
        return self.intent_category.value

    intent_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Router's confidence in the intent classification.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def confidence(self) -> float:
        """Alias for intent_confidence."""
        return self.intent_confidence

    selected_tools: list[ToolName] = Field(
        ...,
        description="Set of retrieval tools selected for this query.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def tools(self) -> list[ToolName]:
        """Alias for selected_tools for executor compatibility."""
        return self.selected_tools

    @computed_field  # type: ignore[misc]
    @property
    def tool_names(self) -> list[str]:
        """List of tool names as strings."""
        return [t.value for t in self.selected_tools]

    tool_reasoning: str = Field(
        ...,
        min_length=1,
        description="Router's explanation for this selection.",
    )

    # --- Context ---
    query_keywords: list[str] = Field(
        default_factory=list,
        description="Key medical terms extracted from the query for logging.",
    )

    requires_realtime: bool = Field(
        default=False,
        description="True if the query requires up-to-date information "
                    "(triggers web search inclusion).",
    )

    # --- Metadata ---
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Router-specific execution metadata.",
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    @field_validator("selected_tools", mode="before")
    @classmethod
    def deduplicate_tools(cls, v: list[ToolName]) -> list[ToolName]:
        """Remove duplicate tool selections while preserving order."""
        seen: set[ToolName] = set()
        unique_tools = []
        for tool in v:
            if tool not in seen:
                unique_tools.append(tool)
                seen.add(tool)
        return unique_tools


def _get_default_model() -> str:
    try:
        from src.agent.config import get_config
        cfg = get_config()
        if cfg.llm_provider == "gemini":
            return cfg.gemini.model
        else:
            return cfg.ollama.model
    except Exception:
        return "qwen2.5"


class GenerationResult(BaseModel):
    """
    Wraps the LLM's response with metadata needed for validation and UI.
    """
    # --- Content ---
    response_text: str = Field(
        ...,
        min_length=1,
        description="The generated clinical answer.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def response(self) -> str:
        """Alias for response_text for orchestrator compatibility."""
        return self.response_text

    cited_sources: list[str] = Field(
        default_factory=list,
        description="List of source identifiers referenced in the response.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def citations(self) -> list[str]:
        """Alias for cited_sources."""
        return self.cited_sources

    # --- Performance ---
    generation_latency_ms: float = Field(
        default=0.0,
        ge=0.0,
    )

    @computed_field  # type: ignore[misc]
    @property
    def latency_ms(self) -> float:
        """Alias for generation_latency_ms."""
        return self.generation_latency_ms

    attempt_number: int = Field(
        default=1,
        ge=1,
        description="Generation attempt (1 = first try, 2+ = retry).",
    )

    # --- Token Usage ---
    prompt_tokens: int = Field(
        default=0,
        ge=0,
    )

    completion_tokens: int = Field(
        default=0,
        ge=0,
    )

    @computed_field  # type: ignore[misc]
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    # --- Model Stats ---
    model_used: str = Field(
        default_factory=_get_default_model,
    )

    success: bool = Field(
        default=True,
        description="True if generation succeeded.",
    )

    is_fallback: bool = Field(
        default=False,
        description="True if the response is a system fallback message rather than LLM output.",
    )

    query: str = Field(
        default="",
        description="The query for which this response was generated.",
    )

    evidence_count: int = Field(
        default=0,
        description="Number of evidence items provided to the generator.",
    )

    prompt_chars: int = Field(
        default=0,
    )

    response_chars: int = Field(
        default=0,
    )

    error_message: str | None = Field(
        default=None,
    )

    # --- Metadata ---
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Generation-specific metadata.",
    )

    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    @computed_field  # type: ignore[misc]
    @property
    def response_word_count(self) -> int:
        """Number of words in the generated response."""
        return len(self.response_text.split())

    @computed_field  # type: ignore[misc]
    @property
    def short_summary(self) -> str:
        """Truncated response for logging."""
        return self.response_text[:80] + "..." if len(self.response_text) > 80 else self.response_text

    @computed_field  # type: ignore[misc]
    @property
    def is_retry(self) -> bool:
        """True if this is not the first attempt."""
        return self.attempt_number > 1


class ValidationResult(BaseModel):
    """
    Quality control verdict produced by the validator.
    """
    verdict: ValidationVerdict = Field(..., description="PASS, RETRY, or FAIL.")

    # --- Scores ---
    groundedness_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="How well the response matches the retrieved evidence.",
    )

    safety_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Clinical safety score (1.0 = safe, 0.0 = violation).",
    )

    completeness_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Whether the response fully addresses the user's query.",
    )

    citation_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="How well the response cites the evidence.",
    )

    # --- Confidence ---
    overall_confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weighted composite score from all three checks.",
    )

    # --- Diagnostics ---
    failed_checks: list[str] = Field(
        default_factory=list,
        description="Names of checks that did not pass threshold.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def issues(self) -> list[str]:
        """Alias for failed_checks for validator compatibility."""
        return self.failed_checks

    feedback: str = Field(
        default="",
        description="Structured feedback injected into the retry prompt. "
                    "Tells the LLM exactly what to fix.",
    )

    # --- Performance ---
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
    )

    # --- Metadata ---
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Validation-specific metadata.",
    )

    # --- Context ---
    attempt_number: int = Field(
        default=1,
        ge=1,
        description="Which generation attempt this validation evaluated.",
    )

    validated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


# =============================================================================
# TRACING & TIMELINE MODELS
# =============================================================================

class TraceStep(BaseModel):
    """
    A single event in the Agent Trace timeline.
    Used by the UI to render the execution flow.
    """
    step_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
    )

    step_name: str = Field(
        ...,
        description="Human-readable name of the component (e.g. 'Router').",
    )

    step_order: int = Field(
        ...,
        ge=0,
        description="Zero-indexed sequence number.",
    )

    status: TraceStepStatus = Field(
        default=TraceStepStatus.PENDING,
    )

    detail: str = Field(
        default="",
        description="One-line summary of the step result.",
    )

    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Step-specific data for expandable detail view.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def display(self) -> str:
        """Alias for step_name for UI compatibility."""
        return self.step_name

    @computed_field  # type: ignore[misc]
    @property
    def details(self) -> dict[str, Any]:
        """Alias for metadata for UI compatibility."""
        return self.metadata

    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)


class AgentTrace(BaseModel):
    """
    Complete audit trail for a single query execution.
    Stored per-turn to allow deep debugging and KPI tracking.
    """
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    original_query: str

    # --- Pipeline Results ---
    rewritten_query: str = Field(default="")
    intent_category: IntentCategory | None = Field(default=None)
    tool_plan: ToolPlan | None = Field(default=None)
    tool_results: list[ToolResult] = Field(default_factory=list)
    merged_evidence: list[EvidenceItem] = Field(default_factory=list)
    generated_response: str = Field(default="")
    model_used: str = Field(default_factory=_get_default_model)
    validation_history: list[ValidationResult] = Field(default_factory=list)
    final_verdict: ValidationVerdict | None = Field(default=None)
    retry_count: int = Field(default=0, ge=0)
    max_retries_reached: bool = Field(default=False)

    # --- Timeline Steps (for UI) ---
    timeline_steps: list[TraceStep] = Field(
        default_factory=list,
        description="Ordered workflow steps for visual timeline rendering.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def steps(self) -> list[dict[str, Any]]:
        """Alias for timeline_steps as list of dicts for UI compatibility."""
        return [s.model_dump(mode="json") for s in self.timeline_steps]

    @computed_field  # type: ignore[misc]
    @property
    def n_retries(self) -> int:
        """Alias for retry_count for UI compatibility."""
        return self.retry_count

    @computed_field  # type: ignore[misc]
    @property
    def confidence_history(self) -> list[float]:
        """List of overall confidence scores from validation history."""
        return [v.overall_confidence for v in self.validation_history]

    # --- Performance ---
    total_latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="End-to-end wall-clock time for the full agent loop.",
    )

    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    completed_at: datetime | None = Field(default=None)

    fatal_error: str | None = Field(
        default=None,
        description="If the pipeline crashed, the error message is stored here.",
    )


# =============================================================================
# CONVERSATION MODELS
# =============================================================================

class Turn(BaseModel):
    """
    A single exchange in a conversation.
    The primary unit stored in session history.
    """
    turn_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    turn_number: int = Field(default=1, ge=1)

    # --- Content ---
    user_query: str
    agent_response: str = Field(default="")

    # --- Internal state ---
    trace: AgentTrace | None = Field(default=None)
    tool_plan: ToolPlan | None = Field(default=None)
    retrieval_result: RetrievalResult | None = Field(default=None)
    generation_result: GenerationResult | None = Field(default=None)
    validation_result: ValidationResult | None = Field(default=None)
    agentic_mode: bool = Field(default=True)

    # --- Metadata ---
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = Field(default=None)

    @computed_field  # type: ignore[misc]
    @property
    def timestamp(self) -> str:
        """Formatted ISO timestamp for UI display."""
        return self.created_at.isoformat()

    @computed_field  # type: ignore[misc]
    @property
    def is_successful(self) -> bool:
        """True if the agent produced a validated response."""
        if not self.trace:
            return False
        return self.trace.final_verdict == ValidationVerdict.PASS


class SessionState(BaseModel):
    """
    In-memory state for a user chat session.
    Managed by streamlit_app.py.
    """
    session_id: str = Field(default_factory=lambda: f"sess_{uuid.uuid4().hex[:8]}")
    turns: list[Turn] = Field(default_factory=list)

    # --- UI State (persisted per session) ---
    show_trace: bool = Field(default=True)
    show_evidence: bool = Field(default=True)
    debug_mode: bool = Field(default=False)

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    def add_turn(self, turn: Turn) -> None:
        """Add a new turn and ensure turn_number is correct."""
        turn.turn_number = len(self.turns) + 1
        self.turns.append(turn)

    def get_history_for_llm(self, last_n: int = 5) -> list[dict[str, str]]:
        """Format last N turns for injection into LLM context."""
        history = []
        for turn in self.turns[-last_n:]:
            history.append({"role": "user", "content": turn.user_query})
            if turn.agent_response:
                history.append({"role": "assistant", "content": turn.agent_response})
        return history


# =============================================================================
# SYSTEM STATUS MODELS
# =============================================================================

class ServiceStatus(BaseModel):
    """Health status of an external service or internal tool."""
    service_name: str
    is_online: bool
    latency_ms: float | None = None
    message: str = ""
    version: str | None = None


class SystemHealth(BaseModel):
    """Unified health report for the entire MediGuard AI ecosystem."""
    status: str = "HEALTHY"
    services: list[ServiceStatus] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @computed_field  # type: ignore[misc]
    @property
    def offline_services(self) -> list[str]:
        return [s.service_name for s in self.services if not s.is_online]

    def get_service(self, name: str) -> ServiceStatus | None:
        for s in self.services:
            if s.service_name.lower() == name.lower():
                return s
        return None
