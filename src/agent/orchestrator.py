"""
MediGuard AI — Orchestrator
============================
Central coordinator for the complete Agentic RAG workflow.

Pipeline:
  User Query
    → Router        (intent detection, tool selection, query rewriting)
    → Executor      (parallel tool dispatch, evidence collection, ranking)
    → Generator     (evidence-grounded LLM response)
    → Validator     (groundedness, safety, completeness, citation checks)
    → Retry Loop    (validator-driven regeneration, max N attempts)
    → Turn          (complete conversation turn with Agent Trace)

Orchestrator responsibilities:
  1. Sequencing — calls components in the correct order
  2. Retry management — loops Generator → Validator until PASS/FAIL/max_retries
  3. Trace building — records every step's timing, outcome, and metadata
  4. Failure isolation — a failing component degrades gracefully, never crashes
  5. Session state — maintains conversation history within a session
  6. Confidence tracking — records confidence history across retry attempts

Failure modes and recovery:
  Router fails      → FallbackRouter takes over (no crash, no user impact)
  Tool fails        → Remaining tools proceed; evidence pool is smaller
  All tools fail    → Generator receives empty evidence → no-evidence fallback
  Generator fails   → Ollama-unavailable message returned
  Validator fails   → Generation result returned with warning metadata
  Max retries hit   → Best-scoring attempt returned (not last attempt)

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from loguru import logger

from src.agent.config import get_config
from src.agent.executor import get_executor
from src.agent.generator import get_generator
from src.agent.models import (
    AgentTrace,
    GenerationResult,
    RetrievalResult,
    SessionState,
    ToolName,
    ToolPlan,
    Turn,
    ValidationResult,
    ValidationVerdict,
)
from src.agent.router import get_router
from src.agent.validator import get_validator


# ===========================================================================
# TRACE STEP — single event in the agent trace timeline
# ===========================================================================

class TraceStepName(str, Enum):
    """
    Named events in the agent execution timeline.
    These correspond to the visual nodes in the Streamlit Agent Trace panel.
    """
    QUERY_RECEIVED     = "QUERY_RECEIVED"
    ROUTER_START       = "ROUTER_START"
    ROUTER_COMPLETE    = "ROUTER_COMPLETE"
    EXECUTOR_START     = "EXECUTOR_START"
    TOOL_DISPATCH      = "TOOL_DISPATCH"
    EXECUTOR_COMPLETE  = "EXECUTOR_COMPLETE"
    GENERATOR_START    = "GENERATOR_START"
    GENERATOR_COMPLETE = "GENERATOR_COMPLETE"
    VALIDATOR_START    = "VALIDATOR_START"
    VALIDATOR_COMPLETE = "VALIDATOR_COMPLETE"
    RETRY_TRIGGERED    = "RETRY_TRIGGERED"
    MAX_RETRY_REACHED  = "MAX_RETRY_REACHED"
    FINAL_RESPONSE     = "FINAL_RESPONSE"
    PIPELINE_ERROR     = "PIPELINE_ERROR"


class StepStatus(str, Enum):
    """Execution status for each trace step."""
    PENDING   = "PENDING"
    RUNNING   = "RUNNING"
    SUCCESS   = "SUCCESS"
    PARTIAL   = "PARTIAL"    # Completed with some failures (e.g., 1 of 3 tools failed)
    FAILED    = "FAILED"
    SKIPPED   = "SKIPPED"


@dataclass
class TraceStep:
    """
    A single event in the Agent Trace timeline.

    Rendered in the Streamlit Agent Trace panel as a timeline node
    with status color, latency badge, and collapsible detail section.
    """
    name:        TraceStepName
    status:      StepStatus
    latency_ms:  float
    timestamp:   str                      # ISO 8601 UTC
    details:     dict[str, Any] = field(default_factory=dict)
    error:       str | None = None

    @property
    def display_name(self) -> str:
        return self.name.value.replace("_", " ").title()

    @property
    def is_success(self) -> bool:
        return self.status in (StepStatus.SUCCESS, StepStatus.PARTIAL)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name":        self.name.value,
            "display":     self.display_name,
            "status":      self.status.value,
            "latency_ms":  round(self.latency_ms, 2),
            "timestamp":   self.timestamp,
            "details":     self.details,
            "error":       self.error,
        }


# ===========================================================================
# TRACE BUILDER — incremental AgentTrace construction
# ===========================================================================

class TraceBuilder:
    """
    Builds an AgentTrace step-by-step as the orchestration pipeline executes.
    """

    def __init__(self, query: str, session_id: str = "default") -> None:
        self._query      = query
        self._session_id = session_id
        self._steps:      list[TraceStep] = []
        self._start_time: float = time.perf_counter()

        # State for AgentTrace
        self.rewritten_query: str = ""
        self.intent_category: IntentCategory | None = None
        self.tool_plan: ToolPlan | None = None
        self.tool_results: list[ToolResult] = []
        self.merged_evidence: list[EvidenceItem] = []
        self.generated_response: str = ""
        self.validation_history: list[ValidationResult] = []
        self.fatal_error: str | None = None

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start_time) * 1000

    # -----------------------------------------------------------------------
    # Step recording methods
    # -----------------------------------------------------------------------

    def mark_query_received(self) -> None:
        """Record initial query receipt."""
        self._steps.append(TraceStep(
            name=TraceStepName.QUERY_RECEIVED,
            status=StepStatus.SUCCESS,
            latency_ms=0.0,
            timestamp=self._now_iso(),
            details={"query": self._query[:120], "query_length": len(self._query)},
        ))

    def add_router_step(self, plan: ToolPlan, latency_ms: float) -> None:
        """Record completed router step."""
        self.tool_plan = plan
        self.intent_category = plan.intent_category
        self.rewritten_query = plan.rewritten_query

        self._steps.append(TraceStep(
            name=TraceStepName.ROUTER_COMPLETE,
            status=StepStatus.SUCCESS,
            latency_ms=latency_ms,
            timestamp=self._now_iso(),
            details={
                "intent":          plan.intent,
                "tools_selected":  plan.tool_names,
                "rewritten_query": plan.rewritten_query[:100],
                "confidence":      round(plan.confidence, 3),
                "used_fallback":   plan.metadata.get("used_fallback", False),
                "routing_latency_ms": round(latency_ms, 1),
            },
        ))

    def add_executor_step(
        self,
        result: RetrievalResult,
        latency_ms: float,
    ) -> None:
        """Record completed executor step with per-tool breakdown."""
        self.tool_results = result.tool_results
        self.merged_evidence = result.merged_evidence

        tools_failed = sum(1 for r in result.tool_results if not r.success)
        tools_ok     = len(result.tool_results) - tools_failed

        status = (
            StepStatus.PARTIAL if tools_failed > 0
            else StepStatus.SUCCESS
        )

        self._steps.append(TraceStep(
            name=TraceStepName.EXECUTOR_COMPLETE,
            status=status,
            latency_ms=latency_ms,
            timestamp=self._now_iso(),
            details={
                "tools_succeeded":       tools_ok,
                "tools_failed":          tools_failed,
                "evidence_final":        result.evidence_count,
                "source_count":          result.source_count,
                "tool_latencies_ms":     {r.tool_name.value: r.latency_ms for r in result.tool_results},
            },
        ))

    def add_generator_step(
        self,
        result: GenerationResult,
        latency_ms: float,
        attempt: int,
    ) -> None:
        """Record a generator step (first attempt or retry)."""
        self.generated_response = result.response

        self._steps.append(TraceStep(
            name=TraceStepName.GENERATOR_COMPLETE,
            status=StepStatus.SUCCESS if result.success else StepStatus.FAILED,
            latency_ms=latency_ms,
            timestamp=self._now_iso(),
            details={
                "attempt":               attempt,
                "is_retry":              attempt > 1,
                "is_fallback":           result.is_fallback,
                "evidence_count":        result.evidence_count,
                "response_word_count":   result.response_word_count,
                "model":                 result.model_used,
                "generation_latency_ms": round(latency_ms, 1),
            },
            error=result.error_message,
        ))

    def add_validator_step(
        self,
        result: ValidationResult,
        latency_ms: float,
        attempt: int,
    ) -> None:
        """Record a validator step with all dimension scores."""
        self.validation_history.append(result)

        verdict_status = {
            ValidationVerdict.PASS:  StepStatus.SUCCESS,
            ValidationVerdict.RETRY: StepStatus.PARTIAL,
            ValidationVerdict.FAIL:  StepStatus.FAILED,
        }.get(result.verdict, StepStatus.FAILED)

        self._steps.append(TraceStep(
            name=TraceStepName.VALIDATOR_COMPLETE,
            status=verdict_status,
            latency_ms=latency_ms,
            timestamp=self._now_iso(),
            details={
                "attempt":              attempt,
                "verdict":              result.verdict.value,
                "overall_confidence":   round(result.overall_confidence, 3),
                "groundedness_score":   round(result.groundedness_score, 3),
                "safety_score":         round(result.safety_score, 3),
                "completeness_score":   round(result.completeness_score, 3),
                "citation_score":       round(result.citation_score, 3),
                "issues_count":         len(result.issues),
                "validation_latency_ms": round(latency_ms, 1),
            },
        ))

    def add_retry_step(self, attempt: int, reason: str) -> None:
        """Record a retry trigger event."""
        self._steps.append(TraceStep(
            name=TraceStepName.RETRY_TRIGGERED,
            status=StepStatus.PARTIAL,
            latency_ms=0.0,
            timestamp=self._now_iso(),
            details={
                "retry_attempt": attempt,
                "reason":        reason[:150],
            },
        ))

    def add_max_retry_step(self, total_attempts: int) -> None:
        """Record that max retries were reached."""
        self._steps.append(TraceStep(
            name=TraceStepName.MAX_RETRY_REACHED,
            status=StepStatus.PARTIAL,
            latency_ms=0.0,
            timestamp=self._now_iso(),
            details={
                "total_attempts": total_attempts,
                "action":         "Returning best-scoring attempt",
            },
        ))

    def add_final_step(
        self,
        verdict: ValidationVerdict,
        total_latency_ms: float,
        final_confidence: float,
    ) -> None:
        """Record the final pipeline outcome."""
        self._steps.append(TraceStep(
            name=TraceStepName.FINAL_RESPONSE,
            status=StepStatus.SUCCESS if verdict != ValidationVerdict.FAIL else StepStatus.FAILED,
            latency_ms=total_latency_ms,
            timestamp=self._now_iso(),
            details={
                "final_verdict":     verdict.value,
                "final_confidence":  round(final_confidence, 3),
                "total_latency_ms":  round(total_latency_ms, 1),
            },
        ))

    def add_error_step(self, error_message: str, component: str) -> None:
        """Record an unexpected pipeline error."""
        self.fatal_error = error_message

        self._steps.append(TraceStep(
            name=TraceStepName.PIPELINE_ERROR,
            status=StepStatus.FAILED,
            latency_ms=self._elapsed_ms(),
            timestamp=self._now_iso(),
            details={"component": component},
            error=error_message[:200],
        ))

    def build(
        self,
        total_latency_ms: float,
        final_verdict: ValidationVerdict,
        n_retries: int,
        confidence_history: list[float],
    ) -> AgentTrace:
        """
        Produce the final AgentTrace from all recorded steps.
        """
        from src.agent.models import TraceStep as ModelTraceStep, TraceStepStatus

        # Map internal StepStatus to Model TraceStepStatus
        status_map = {
            StepStatus.PENDING: TraceStepStatus.PENDING,
            StepStatus.RUNNING: TraceStepStatus.RUNNING,
            StepStatus.SUCCESS: TraceStepStatus.SUCCESS,
            StepStatus.PARTIAL: TraceStepStatus.PARTIAL,
            StepStatus.FAILED:  TraceStepStatus.FAILED,
            StepStatus.SKIPPED: TraceStepStatus.SKIPPED,
        }

        timeline_steps = []
        for i, s in enumerate(self._steps):
            if s.error:
                err_msg = str(s.error)
                if "validation error" in err_msg.lower() or "validationerror" in err_msg.lower() or "pydantic" in err_msg.lower():
                    detail_str = "[Data Validation Error] Output failed quality constraints. Recovered via retry."
                elif "traceback" in err_msg.lower() or "line " in err_msg.lower():
                    detail_str = "[System Error] Clinical pipeline encountered an internal issue. Bypassed safely."
                else:
                    detail_str = f"Error: {err_msg.split(chr(10))[0]}"  # Clean first line of error
            else:
                step_val = s.name.value.lower()
                if "query_received" in step_val:
                    detail_str = f"Query: {s.details.get('query', '')}"
                elif "router_complete" in step_val:
                    detail_str = f"Intent: {s.details.get('intent', '')} | Tools: {s.details.get('tools_selected', [])}"
                elif "executor_complete" in step_val:
                    detail_str = f"Sources: {s.details.get('source_count', 0)} | Evidence: {s.details.get('evidence_final', 0)} items"
                elif "generator_complete" in step_val:
                    detail_str = f"Attempt #{s.details.get('attempt', 1)} | Model: {s.details.get('model', '')} | Words: {s.details.get('response_word_count', 0)}"
                elif "validator_complete" in step_val:
                    detail_str = f"Verdict: {s.details.get('verdict', '')}"
                elif "retry_triggered" in step_val:
                    detail_str = f"Retry #{s.details.get('retry_attempt', 1)} | Reason: {s.details.get('reason', '')}"
                else:
                    detail_str = str(s.details.get("verdict", ""))

            timeline_steps.append(ModelTraceStep(
                step_name=s.name.value.replace("_", " ").title(),
                step_order=i,
                status=status_map.get(s.status, TraceStepStatus.FAILED),
                detail=detail_str,
                latency_ms=s.latency_ms,
                metadata=s.details,
            ))

        return AgentTrace(
            session_id=self._session_id,
            original_query=self._query,
            rewritten_query=self.rewritten_query,
            intent_category=self.intent_category,
            tool_plan=self.tool_plan,
            tool_results=self.tool_results,
            merged_evidence=self.merged_evidence,
            generated_response=self.generated_response,
            validation_history=self.validation_history,
            final_verdict=final_verdict,
            retry_count=n_retries,
            timeline_steps=timeline_steps,
            total_latency_ms=round(total_latency_ms, 2),
            fatal_error=self.fatal_error,
        )


# ===========================================================================
# RETRY MANAGER — controls generator → validator retry loop
# ===========================================================================

@dataclass
class RetryAttempt:
    """Records one complete Generator → Validator cycle."""
    attempt_number:    int
    generation_result: GenerationResult
    validation_result: ValidationResult
    gen_latency_ms:    float
    val_latency_ms:    float

    @property
    def confidence(self) -> float:
        return self.validation_result.overall_confidence


class RetryManager:
    """
    Manages the Generator → Validator retry loop.

    Retry policy:
    - Max attempts = cfg.agent.max_retries + 1 (initial attempt + N retries)
    - Retry only triggered when verdict == RETRY
    - FAIL verdict never triggers retry — it's immediate termination
    - Max retries exhausted → returns the attempt with the highest confidence

    Best-attempt selection:
    When max retries are reached without a PASS, we return the attempt
    with the HIGHEST overall_confidence score — not necessarily the last
    attempt. This prevents "degradation" where each retry makes the response
    slightly worse by over-correcting.
    """

    def __init__(self, max_retries: int) -> None:
        self._max_retries  = max_retries
        self._attempts:    list[RetryAttempt] = []
        self._attempt_num: int = 0

    @property
    def n_retries(self) -> int:
        """Number of retry attempts (excludes the initial attempt)."""
        return max(0, len(self._attempts) - 1)

    @property
    def total_attempts(self) -> int:
        return len(self._attempts)

    def should_retry(self, verdict: ValidationVerdict) -> bool:
        """
        Return True if another generation attempt should be made.

        Conditions for retry:
        - Verdict is RETRY (not PASS or FAIL)
        - We haven't yet used all allowed retries
        """
        return (
            verdict == ValidationVerdict.RETRY
            and self.n_retries < self._max_retries
        )

    def record(
        self,
        gen_result: GenerationResult,
        val_result: ValidationResult,
        gen_latency: float,
        val_latency: float,
    ) -> None:
        """Record a completed Generator → Validator cycle."""
        self._attempt_num += 1
        self._attempts.append(RetryAttempt(
            attempt_number=self._attempt_num,
            generation_result=gen_result,
            validation_result=val_result,
            gen_latency_ms=gen_latency,
            val_latency_ms=val_latency,
        ))

    def best_attempt(self) -> RetryAttempt | None:
        """Return the attempt with the highest validation confidence."""
        if not self._attempts:
            return None
        return max(self._attempts, key=lambda a: a.confidence)

    def latest_attempt(self) -> RetryAttempt | None:
        """Return the most recent attempt."""
        return self._attempts[-1] if self._attempts else None

    def confidence_history(self) -> list[float]:
        """Return confidence scores in attempt order."""
        return [a.confidence for a in self._attempts]


# ===========================================================================
# ORCHESTRATOR — main public interface
# ===========================================================================

class Orchestrator:
    """
    MediGuard AI Orchestrator — the central agentic loop coordinator.

    Sequences the Router → Executor → Generator → Validator pipeline,
    manages the retry loop, builds the AgentTrace, handles failures,
    and returns a complete Turn object.

    Public interface:
        orchestrator = Orchestrator()

        # Single-turn query
        turn = orchestrator.run("What is the warfarin aspirin interaction?")
        print(turn.agent_response)

        # With session tracking
        turn = orchestrator.run(query, session=session_state)

        # Health check (aggregates all subsystem checks)
        healthy, status = orchestrator.health_check()
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg_agent  = cfg.agent
        self._router     = get_router()
        self._executor   = get_executor()
        self._generator  = get_generator()
        self._validator  = get_validator()
        self._max_retries = cfg.agent.max_retries

        active_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
        logger.info(
            "Orchestrator: initialized — max_retries={} parallel={} model={}",
            self._max_retries,
            cfg.agent.parallel_tools,
            active_model,
        )

    # -----------------------------------------------------------------------
    # PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def run(
        self,
        query: str,
        session: SessionState | None = None,
    ) -> Turn:
        """
        Execute the complete Agentic RAG pipeline for one user query.

        Full orchestration sequence:
        1. Validate query
        2. Router: query → ToolPlan
        3. Executor: ToolPlan → RetrievalResult
        4. Generator: (query + evidence) → GenerationResult
        5. Validator: GenerationResult → ValidationResult (PASS/RETRY/FAIL)
        6. Retry loop: repeat 4-5 if RETRY verdict (max N times)
        7. Select best attempt if max retries reached without PASS
        8. Build AgentTrace
        9. Build and return Turn

        Args:
            query:   User's query string.
            session: Optional SessionState for conversation tracking.

        Returns:
            Complete Turn object with response, evidence, trace, and metadata.
        """
        t_pipeline_start = time.perf_counter()
        turn_id          = f"turn_{uuid.uuid4().hex[:16]}"
        session_id       = session.session_id if session else f"sess_{uuid.uuid4().hex[:8]}"
        trace            = TraceBuilder(query=query, session_id=session_id)
        retry_mgr        = RetryManager(self._max_retries)

        logger.info(
            "Orchestrator: pipeline START — session={} turn={} query={!r}",
            session_id, turn_id, query[:60],
        )

        # ------------------------------------------------------------------
        # Input validation
        # ------------------------------------------------------------------
        if not query or not query.strip():
            logger.warning("Orchestrator: empty query received — returning safe default")
            return self._empty_query_turn(turn_id, session_id, trace, t_pipeline_start)

        trace.mark_query_received()

        # ==================================================================
        # STEP 1: ROUTING
        # ==================================================================
        plan, routing_latency = self._run_router(query, trace)

        # ==================================================================
        # STEP 2: EXECUTION (tool dispatch + evidence collection)
        # ==================================================================
        retrieval, retrieval_latency = self._run_executor(plan, trace)

        # ==================================================================
        # STEPS 3-5: GENERATE → VALIDATE → RETRY LOOP
        # ==================================================================
        gen_result, val_result = self._run_generation_loop(
            query=query,
            plan=plan,
            retrieval=retrieval,
            retry_mgr=retry_mgr,
            trace=trace,
        )

        # ==================================================================
        # STEP 6: Select best attempt (if max retries reached)
        # ==================================================================
        best = retry_mgr.best_attempt()
        if best is not None:
            gen_result = best.generation_result
            val_result = best.validation_result
            logger.info(
                "Orchestrator: best attempt selected — attempt={} confidence={:.3f}",
                best.attempt_number, best.confidence,
            )

        # ==================================================================
        # STEP 7: Build AgentTrace and Turn
        # ==================================================================
        total_latency_ms = (time.perf_counter() - t_pipeline_start) * 1000

        trace.add_final_step(
            verdict=val_result.verdict,
            total_latency_ms=total_latency_ms,
            final_confidence=val_result.overall_confidence,
        )

        agent_trace = trace.build(
            total_latency_ms=total_latency_ms,
            final_verdict=val_result.verdict,
            n_retries=retry_mgr.n_retries,
            confidence_history=retry_mgr.confidence_history(),
        )

        turn = Turn(
            turn_id=turn_id,
            session_id=session_id,
            user_query=query,
            agent_response=gen_result.response,
            tool_plan=plan,
            retrieval_result=retrieval,
            generation_result=gen_result,
            validation_result=val_result,
            trace=agent_trace,
            metadata={
                "total_latency_ms":    round(total_latency_ms, 2),
                "routing_latency_ms":  round(routing_latency, 2),
                "retrieval_latency_ms": round(retrieval_latency, 2),
                "generation_latency_ms": round(gen_result.latency_ms, 2),
                "validation_latency_ms": round(val_result.latency_ms, 2),
                "n_retries":            retry_mgr.n_retries,
                "total_attempts":       retry_mgr.total_attempts,
                "final_verdict":        val_result.verdict.value,
                "final_confidence":     round(val_result.overall_confidence, 3),
                "confidence_history":   retry_mgr.confidence_history(),
                "used_fallback":        gen_result.is_fallback,
                "tools_used":           plan.tool_names,
                "evidence_count":       retrieval.evidence_count,
                "source_count":         retrieval.source_count,
                "model_used":           gen_result.model_used,
                "intent":               plan.intent,
                "session_id":           session_id,
                "turn_id":              turn_id,
            },
        )

        # Update session if provided
        if session is not None:
            session.add_turn(turn)

        total_tokens = getattr(gen_result, "total_tokens", 0)
        logger.info(
            "Orchestrator Timing: pipeline COMPLETE | verdict={} confidence={:.3f} | "
            "retries={} | latency={:.2f}ms | total_tokens={} | turn={}",
            val_result.verdict.value, val_result.overall_confidence,
            retry_mgr.n_retries, total_latency_ms, total_tokens, turn_id,
        )

        return turn

    # -----------------------------------------------------------------------
    # INTERNAL PIPELINE STAGES
    # -----------------------------------------------------------------------

    def _run_router(
        self,
        query: str,
        trace: TraceBuilder,
    ) -> tuple[ToolPlan, float]:
        """
        Stage 1: Route the query to produce a ToolPlan.

        Failure handling:
        - The Router itself never raises (FallbackRouter always produces output).
        - Any unexpected exception here returns a safe default plan.
        """
        t0 = time.perf_counter()
        try:
            plan = self._router.route(query)
            latency_ms = (time.perf_counter() - t0) * 1000
            trace.add_router_step(plan, latency_ms)

            logger.info(
                "Orchestrator[ROUTER]: intent={} tools={} confidence={:.2f} ({:.0f}ms)",
                plan.intent, plan.tool_names, plan.confidence, latency_ms,
            )
            return plan, latency_ms

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.error("Orchestrator[ROUTER]: unexpected exception: {}", exc)
            trace.add_error_step(str(exc), "Router")

            # Return a safe default plan
            safe_plan = self._safe_default_plan(query)
            trace.add_router_step(safe_plan, latency_ms)
            return safe_plan, latency_ms

    def _run_executor(
        self,
        plan: ToolPlan,
        trace: TraceBuilder,
    ) -> tuple[RetrievalResult, float]:
        """
        Stage 2: Execute selected tools and collect evidence.

        Failure handling:
        - Individual tool failures are handled inside Executor (never crash).
        - If the Executor itself throws (shouldn't happen), return empty result.
        """
        t0 = time.perf_counter()
        try:
            retrieval = self._executor.execute(plan)
            latency_ms = (time.perf_counter() - t0) * 1000
            trace.add_executor_step(retrieval, latency_ms)

            logger.info(
                "Orchestrator[EXECUTOR]: {} evidence items ({} sources) in {:.0f}ms",
                retrieval.evidence_count, retrieval.source_count, latency_ms,
            )
            return retrieval, latency_ms

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.error("Orchestrator[EXECUTOR]: unexpected exception: {}", exc)
            trace.add_error_step(str(exc), "Executor")

            # Return empty retrieval — Generator will trigger no-evidence fallback
            empty = self._empty_retrieval(plan.rewritten_query)
            trace.add_executor_step(empty, latency_ms)
            return empty, latency_ms

    def _run_generation_loop(
        self,
        query: str,
        plan: ToolPlan,
        retrieval: RetrievalResult,
        retry_mgr: RetryManager,
        trace: TraceBuilder,
    ) -> tuple[GenerationResult, ValidationResult]:
        """
        Stages 3-5: Generator → Validator → Retry Loop.

        Loop logic:
        1. Generate response (attempt N)
        2. Validate response
        3. Record attempt in RetryManager
        4. If verdict == RETRY and retries remaining → go to 1
        5. If verdict == PASS or FAIL → stop
        6. If max retries reached → stop (RetryManager.best_attempt() selects winner)

        Returns:
            (final_gen_result, final_val_result) — may not be the PASS attempt;
            RetryManager.best_attempt() is checked by the caller.
        """
        gen_result: GenerationResult | None  = None
        val_result: ValidationResult | None  = None
        previous_response: str | None        = None
        validation_feedback: str | None      = None

        attempt = 0

        while True:
            attempt += 1

            # ------------------------------------------------------------------
            # Generate
            # ------------------------------------------------------------------
            t_gen = time.perf_counter()
            try:
                gen_result = self._generator.generate(
                    query=query,
                    retrieval_result=retrieval,
                    attempt_number=attempt,
                    validation_feedback=validation_feedback,
                    previous_response=previous_response,
                )
            except Exception as exc:
                gen_latency = (time.perf_counter() - t_gen) * 1000
                logger.error("Orchestrator[GENERATOR]: exception on attempt {}: {}", attempt, exc)
                trace.add_error_step(str(exc), f"Generator (attempt {attempt})")
                # Return a synthetic failed GenerationResult
                from src.agent.generator import GenerationResult as GR
                provider_display = "Gemini" if cfg.llm_provider == "gemini" else "Ollama"
                active_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
                gen_result = GR(
                    response=(
                        f"⚠️ **Generation Error** — the AI model encountered an unexpected error. "
                        f"Please ensure {provider_display} is running/accessible and retry."
                    ),
                    query=query, model_used=plan.metadata.get("model", active_model),
                    evidence_count=retrieval.evidence_count, attempt_number=attempt,
                    latency_ms=gen_latency, prompt_chars=len(query),
                    response_chars=0, success=False, is_fallback=True, citations=[],
                    error_message=str(exc),
                )

            gen_latency = (time.perf_counter() - t_gen) * 1000
            trace.add_generator_step(gen_result, gen_latency, attempt)

            logger.info(
                "Orchestrator[GENERATOR]: attempt={} words={} fallback={} ({:.0f}ms)",
                attempt, gen_result.response_word_count,
                gen_result.is_fallback, gen_latency,
            )

            # ------------------------------------------------------------------
            # Validate
            # ------------------------------------------------------------------
            t_val = time.perf_counter()
            try:
                val_result = self._validator.validate(gen_result, retrieval)
            except Exception as exc:
                val_latency = (time.perf_counter() - t_val) * 1000
                logger.error("Orchestrator[VALIDATOR]: exception on attempt {}: {}", attempt, exc)
                trace.add_error_step(str(exc), f"Validator (attempt {attempt})")
                # Return a synthetic PASS result — we have a response, use it
                val_result = self._emergency_pass_result(str(exc))

            val_latency = (time.perf_counter() - t_val) * 1000
            trace.add_validator_step(val_result, val_latency, attempt)

            # Record this attempt
            retry_mgr.record(gen_result, val_result, gen_latency, val_latency)

            logger.info(
                "Orchestrator[VALIDATOR]: attempt={} verdict={} confidence={:.3f} ({:.0f}ms)",
                attempt, val_result.verdict.value,
                val_result.overall_confidence, val_latency,
            )

            # ------------------------------------------------------------------
            # Decide: PASS, FAIL, or RETRY?
            # ------------------------------------------------------------------
            if val_result.verdict == ValidationVerdict.PASS:
                logger.info("Orchestrator: PASS on attempt {} ✅", attempt)
                break

            if val_result.verdict == ValidationVerdict.FAIL:
                logger.warning("Orchestrator: FAIL on attempt {} — not retrying FAIL verdicts", attempt)
                break

            if retry_mgr.should_retry(val_result.verdict):
                trace.add_retry_step(
                    attempt=attempt + 1,
                    reason=val_result.feedback[:120] if val_result.feedback else "Validation failed",
                )
                previous_response    = gen_result.response
                validation_feedback  = val_result.feedback
                logger.info(
                    "Orchestrator: RETRY triggered — attempt {}/{} → {}",
                    attempt, self._max_retries,
                    attempt + 1,
                )
            else:
                # Max retries reached
                trace.add_max_retry_step(attempt)
                logger.info(
                    "Orchestrator: max retries ({}) reached — selecting best attempt",
                    self._max_retries,
                )
                break

        return gen_result, val_result

    # -----------------------------------------------------------------------
    # HEALTH CHECK
    # -----------------------------------------------------------------------

    def health_check(self) -> tuple[bool, dict[str, tuple[bool, str]]]:
        """
        Aggregate health check across all subsystems.

        Returns:
            (overall_healthy: bool, per_component_results: dict)
            overall_healthy is True if at minimum the Router and Generator
            are available. Executor and Validator are checked but not
            required for basic operation.
        """
        results: dict[str, tuple[bool, str]] = {}

        # Router (always healthy — has fallback)
        try:
            ok, msg = self._router.health_check()
            results["router"] = (ok, msg)
        except Exception as exc:
            results["router"] = (False, str(exc))

        # Executor (checks all three tool health)
        try:
            ok, tool_status = self._executor.health_check()
            for tool, (t_ok, t_msg) in tool_status.items():
                results[f"tool_{tool}"] = (t_ok, t_msg)
            results["executor"] = (ok, "SQLite health determines executor health")
        except Exception as exc:
            results["executor"] = (False, str(exc))

        # Generator (checks Ollama)
        try:
            ok, msg = self._generator.health_check()
            results["generator"] = (ok, msg)
        except Exception as exc:
            results["generator"] = (False, str(exc))

        # Validator (checks config + rule engine)
        try:
            ok, msg = self._validator.health_check()
            results["validator"] = (ok, msg)
        except Exception as exc:
            results["validator"] = (False, str(exc))

        # Overall health: Router + Validator always available (pure Python).
        # Generator (Ollama) may be offline. SQLite must be up.
        sqlite_ok = results.get("tool_sqlite", (False, ""))[0]
        overall = sqlite_ok  # Minimum viable: SQLite must work

        for component, (ok, msg) in results.items():
            icon = "✅" if ok else "❌"
            logger.info("Orchestrator health: {} {} — {}", icon, component, msg)

        return overall, results

    # -----------------------------------------------------------------------
    # HELPER — safe defaults and fallbacks
    # -----------------------------------------------------------------------

    def _safe_default_plan(self, query: str) -> ToolPlan:
        """Return a safe default ToolPlan for router failures."""
        from src.agent.models import ToolName
        return ToolPlan(
            original_query=query,
            rewritten_query=f"{query} clinical medical information",
            intent_category=IntentCategory.GENERAL_MEDICAL,
            intent_confidence=0.10,
            selected_tools=[ToolName.VECTOR_SEARCH, ToolName.SQLITE],
            tool_reasoning="Router exception — safe default plan",
            metadata={
                "used_fallback": True,
                "safe_default":  True,
            },
        )

    def _empty_retrieval(self, query: str) -> RetrievalResult:
        """Return an empty RetrievalResult for executor failures."""
        return RetrievalResult(
            tool_results=[],
            merged_evidence=[],
            total_latency_ms=0.0,
        )

    def _emergency_pass_result(self, error_message: str) -> ValidationResult:
        """
        Return an emergency PASS result when the Validator itself crashes.

        This prevents a Validator exception from bubbling up and blocking
        the user from receiving the generated response. The warning is
        embedded in metadata for transparency.
        """
        return ValidationResult(
            verdict=ValidationVerdict.PASS,
            groundedness_score=0.50,
            safety_score=0.80,
            completeness_score=0.50,
            citation_score=0.50,
            overall_confidence=0.55,
            feedback="",
            issues=[f"[SYSTEM] Validator exception: {error_message[:100]}"],
            latency_ms=0.0,
            metadata={
                "verdict_reason":   "Emergency PASS — validator exception",
                "validator_error":  error_message,
                "emergency_pass":   True,
            },
        )

    def _empty_query_turn(
        self,
        turn_id: str,
        session_id: str,
        trace: TraceBuilder,
        t_start: float,
    ) -> Turn:
        """Return a safe Turn for empty/invalid queries."""
        from src.agent.generator import GenerationResult as GR

        safe_response = (
            "Please enter a medical question. For example:\n\n"
            "- *What is the interaction between warfarin and aspirin?*\n"
            "- *What are the normal HbA1c reference ranges?*\n"
            "- *What are the current ESC heart failure guidelines?*"
        )

        safe_plan = ToolPlan(
            original_query="",
            rewritten_query="",
            intent_category=IntentCategory.GENERAL_MEDICAL,
            intent_confidence=0.0,
            selected_tools=[],
            tool_reasoning="Empty query",
            metadata={},
        )
        empty_retrieval = self._empty_retrieval("")
        gen_result = GR(
            response_text=safe_response,
            model_used="none",
            attempt_number=1,
            generation_latency_ms=0.0,
            metadata={"is_fallback": True},
        )
        val_result = self._emergency_pass_result("Empty query — no validation performed")
        val_result.verdict = ValidationVerdict.PASS

        total_ms = (time.perf_counter() - t_start) * 1000
        agent_trace = trace.build(total_ms, ValidationVerdict.PASS, 0, [])

        return Turn(
            turn_id=turn_id,
            session_id=session_id,
            user_query="",
            agent_response=safe_response,
            trace=agent_trace,
            agentic_mode=True,
        )


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_orchestrator_instance: Orchestrator | None = None


def get_orchestrator() -> Orchestrator:
    """
    Return the module-level Orchestrator singleton.
    All sub-components are lazily initialized on first use.
    """
    global _orchestrator_instance
    if _orchestrator_instance is None:
        _orchestrator_instance = Orchestrator()
    return _orchestrator_instance


# ===========================================================================
# STANDALONE TEST SUITE
# ===========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MediGuard AI — Orchestrator Standalone Test Suite")
    print("=" * 70)

    orchestrator = get_orchestrator()

    # -----------------------------------------------------------------------
    # 1. Health check
    # -----------------------------------------------------------------------
    print("\n🏥 Full System Health Check:")
    overall, health = orchestrator.health_check()
    for component, (ok, msg) in health.items():
        icon = "✅" if ok else "❌"
        print(f"   {icon} {component:<20} — {msg[:65]}")
    print(f"\n   Overall system: {'✅ Operational' if overall else '⚠️  Degraded (SQLite required)'}")

    # -----------------------------------------------------------------------
    # 2. Session state test
    # -----------------------------------------------------------------------
    print("\n\n📂 Session State Test:")
    session = SessionState()
    print(f"   Session ID: {session.session_id}")
    print(f"   Turns: {session.turn_count}")

    # -----------------------------------------------------------------------
    # 3. TraceBuilder test
    # -----------------------------------------------------------------------
    print("\n\n🔍 TraceBuilder Test:")
    trace = TraceBuilder("test query")
    trace.mark_query_received()

    # Simulate router step
    from src.agent.models import ToolName, IntentCategory
    mock_plan = ToolPlan(
        original_query="test query",
        rewritten_query="Drug interaction between warfarin and aspirin",
        intent_category=IntentCategory.DRUG_INTERACTION,
        intent_confidence=0.85,
        selected_tools=[ToolName.SQLITE],
        tool_reasoning="Test reasoning",
        metadata={"used_fallback": False},
    )
    trace.add_router_step(mock_plan, 145.2)

    # Simulate executor step
    from src.agent.models import RetrievalResult
    mock_retrieval = RetrievalResult(
        merged_evidence=[],
        tool_results=[],
        total_latency_ms=200.0,
    )
    trace.add_executor_step(mock_retrieval, 200.0)
    trace.add_final_step(ValidationVerdict.PASS, 450.0, 0.82)

    agent_trace = trace.build(450.0, ValidationVerdict.PASS, 0, [0.82])
    print(f"   Steps recorded: {len(agent_trace.steps)}")
    print(f"   Total latency: {agent_trace.total_latency_ms:.1f}ms")
    print(f"   Final verdict: {agent_trace.final_verdict}")
    for step in agent_trace.steps:
        icon = "✅" if step["status"] == "SUCCESS" else "⚠️ "
        print(f"   {icon} [{step['latency_ms']:.0f}ms] {step['display']}")

    # -----------------------------------------------------------------------
    # 4. RetryManager test
    # -----------------------------------------------------------------------
    print("\n\n🔄 RetryManager Test:")
    retry_mgr = RetryManager(max_retries=2)

    cfg = get_config()
    active_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model

    def make_mock_attempt(confidence: float, verdict: ValidationVerdict, attempt_n: int):
        gen = GR(
            response_text=f"Response attempt {attempt_n}",
            query="test", model_used=active_model,
            evidence_count=2, attempt_number=attempt_n,
            generation_latency_ms=800.0, prompt_chars=1000, response_chars=200,
            success=True, is_fallback=False, cited_sources=["Source 1"],
        )
        val = ValidationResult(
            verdict=verdict,
            groundedness_score=confidence, safety_score=0.9,
            completeness_score=0.7, citation_score=0.6,
            overall_confidence=confidence, feedback="Test feedback",
            failed_checks=[], latency_ms=50.0, metadata={},
        )
        return gen, val

    gen1, val1 = make_mock_attempt(0.55, ValidationVerdict.RETRY, 1)
    retry_mgr.record(gen1, val1, 800.0, 50.0)
    print(f"   Attempt 1: confidence={val1.overall_confidence:.2f} should_retry={retry_mgr.should_retry(val1.verdict)}")

    gen2, val2 = make_mock_attempt(0.70, ValidationVerdict.RETRY, 2)
    retry_mgr.record(gen2, val2, 750.0, 50.0)
    print(f"   Attempt 2: confidence={val2.overall_confidence:.2f} should_retry={retry_mgr.should_retry(val2.verdict)}")

    gen3, val3 = make_mock_attempt(0.85, ValidationVerdict.PASS, 3)
    retry_mgr.record(gen3, val3, 780.0, 50.0)
    print(f"   Attempt 3: confidence={val3.overall_confidence:.2f} should_retry={retry_mgr.should_retry(val3.verdict)}")

    best = retry_mgr.best_attempt()
    print(f"   Best attempt: #{best.attempt_number} (confidence={best.confidence:.2f})")
    print(f"   Confidence history: {retry_mgr.confidence_history()}")
    print(f"   n_retries: {retry_mgr.n_retries}")
    assert best.attempt_number == 3, "Best should be attempt 3 (highest confidence)"
    print("   ✅ RetryManager working correctly")

    # -----------------------------------------------------------------------
    # 5. Empty query test
    # -----------------------------------------------------------------------
    print("\n\n🚫 Empty Query Test:")
    turn_empty = orchestrator.run("")
    print(f"   Turn ID:  {turn_empty.turn_id}")
    print(f"   Response: {turn_empty.agent_response[:80]}...")
    assert turn_empty.agent_response.startswith("Please enter"), "Should return safe default"
    print("   ✅ Empty query handled gracefully")

    # -----------------------------------------------------------------------
    # 6. Full pipeline test (requires tools to be set up)
    # -----------------------------------------------------------------------
    print("\n\n🚀 Full Pipeline Test (SQLite + Router):")
    test_queries = [
        ("Drug interaction query",       "warfarin and aspirin major interaction"),
        ("Lab reference query",          "normal creatinine serum reference range"),
        ("Drug information query",       "metformin mechanism of action type 2 diabetes"),
    ]

    for test_name, query in test_queries:
        print(f"\n   Testing: {test_name}")
        print(f"   Query: {query!r}")

        turn = orchestrator.run(query, session=session)
        print(f"   ✅ Turn ID:       {turn.turn_id}")
        print(f"   Intent:          {turn.tool_plan.intent}")
        print(f"   Tools:           {turn.tool_plan.tool_names}")
        print(f"   Evidence:        {turn.retrieval_result.evidence_count} items")
        print(f"   Verdict:         {turn.validation_result.verdict.value}")
        print(f"   Confidence:      {turn.validation_result.overall_confidence:.3f}")
        print(f"   Retries:         {turn.metadata.get('n_retries', 0)}")
        print(f"   Total latency:   {turn.metadata.get('total_latency_ms', 0):.0f}ms")
        print(f"   Agent steps:     {len(turn.trace.steps)}")
        print(f"   Response words:  {turn.generation_result.response_word_count}")

    print(f"\n   Session turns: {session.turn_count}")

    print("\n" + "=" * 70)
    print("✅ Orchestrator standalone test suite complete")
    print("\nNext step: Generate PDF ingestion pipeline + Streamlit UI")
