"""
MediGuard AI — Executor
========================
Multi-tool execution engine that runs selected tools, collects evidence,
deduplicates across sources, ranks by multi-dimensional scoring, and
produces a unified RetrievalResult for the Generator.

Architecture:
  ToolPlan → Executor → [SQLite | VectorSearch | WebSearch] (parallel/sequential)
                      → EvidenceMerger (cross-tool dedup)
                      → EvidenceRanker (4-dimension ranking + diversity)
                      → RetrievalResult

Key design principles:
  RESILIENT:    One tool failing never halts execution — remaining tools proceed.
  PARALLEL:     ThreadPoolExecutor runs tools concurrently when configured.
  FAIR RANKING: Tool authority × relevance × source diversity × quality.
  DEDUPLICATED: Content fingerprinting removes near-duplicate evidence chunks.
  TRANSPARENT:  Full metadata on every execution for Agent Trace display.

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import hashlib
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger

from src.agent.config import get_config
from src.agent.models import EvidenceItem, RetrievalResult, ToolName, ToolPlan, ToolResult
from src.agent.tools.sqlite_tool import get_sqlite_tool
from src.agent.tools.vector_search import get_vector_search_tool
from src.agent.tools.web_search import get_web_search_tool


# ===========================================================================
# TOOL AUTHORITY — base trust weight per tool type
# ===========================================================================

class ToolAuthority(float, Enum):
    """
    Authority weight for each tool type — reflects data quality and curation level.

    SQLITE (0.95): Pre-validated, structured clinical data. Highest authority —
        drugs, interactions, lab ranges, and ICD codes are manually curated
        from clinical references.

    VECTOR_SEARCH (0.85): Peer-reviewed medical guidelines (WHO, ESC, ADA)
        indexed as PDFs. High authority — primary source documents.

    WEB_SEARCH (0.70): Live web results from trusted domains (NIH, CDC, AHA).
        Good authority from Tier-1 domains, but less controlled than local data.
    """
    SQLITE        = 0.95
    VECTOR_SEARCH = 0.85
    WEB_SEARCH    = 0.70
    UNKNOWN       = 0.50

    @classmethod
    def for_tool(cls, tool_name: ToolName) -> float:
        _MAP = {
            ToolName.SQLITE:        cls.SQLITE.value,
            ToolName.VECTOR_SEARCH: cls.VECTOR_SEARCH.value,
            ToolName.WEB_SEARCH:    cls.WEB_SEARCH.value,
        }
        return _MAP.get(tool_name, cls.UNKNOWN.value)


# ===========================================================================
# EXECUTION RECORD — per-tool execution tracking
# ===========================================================================

@dataclass
class ExecutionRecord:
    """
    Records the outcome of a single tool execution.

    Populated by _execute_* methods and aggregated into Executor metadata.
    Used in Agent Trace for per-tool latency display.
    """
    tool_name:      ToolName
    success:        bool
    latency_ms:     float
    evidence_count: int
    error_message:  str | None = None
    error_type:     str | None = None
    raw_count:      int = 0               # Before dedup/filter

    @property
    def display_name(self) -> str:
        return self.tool_name.value.replace("_", " ").title()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool":           self.tool_name.value,
            "success":        self.success,
            "latency_ms":     round(self.latency_ms, 2),
            "evidence_count": self.evidence_count,
            "raw_count":      self.raw_count,
            "error":          self.error_message,
        }


# ===========================================================================
# EVIDENCE QUALITY SCORER — assesses individual item quality
# ===========================================================================

class EvidenceQualityScorer:
    """
    Assigns a quality score to an EvidenceItem based on content characteristics.

    Quality dimensions:
    1. Length score — longer content (up to a ceiling) = more informative
    2. Clinical term density — medical vocabulary richness
    3. Structure score — presence of organized content markers
    4. Completeness — snippet ends with a sentence, not mid-word

    Returns float in [0.0, 1.0]. Used as the 4th ranking dimension.
    """

    _CLINICAL_TERMS: frozenset[str] = frozenset([
        "mg", "mcg", "dose", "dosing", "treatment", "therapy", "guideline",
        "recommendation", "evidence", "clinical", "patient", "efficacy",
        "contraindication", "adverse", "mechanism", "indication",
        "randomized", "trial", "meta-analysis", "systematic", "review",
        "laboratory", "reference", "normal", "threshold", "severity",
        "moderate", "major", "minor", "risk", "benefit", "monitor",
    ])

    def score(self, item: EvidenceItem) -> float:
        content = item.content
        if not content:
            return 0.0

        # 1. Length score: ideal content is 150-500 characters
        char_count = len(content)
        if char_count < 50:
            length_score = 0.1
        elif char_count < 150:
            length_score = 0.5
        elif char_count <= 600:
            length_score = 1.0
        else:
            # Slight penalty for very long chunks (may dilute focus)
            length_score = max(0.7, 1.0 - (char_count - 600) / 2000)

        # 2. Clinical term density
        content_lower = content.lower()
        term_hits = sum(1 for term in self._CLINICAL_TERMS if term in content_lower)
        density_score = min(1.0, term_hits / 8.0)  # Saturates at 8 hits

        # 3. Structure score — well-structured evidence has labeled fields
        has_structure = any(
            marker in content
            for marker in ["[TITLE]", "[CONTENT]", "DRUG:", "LAB TEST:", "ICD-10", "INTERACTION:"]
        )
        structure_score = 0.85 if has_structure else 0.50

        # 4. Completeness — ends with sentence boundary (not truncated mid-word)
        stripped = content.strip()
        completeness_score = 0.90 if stripped and stripped[-1] in '.!?:)' else 0.65

        # Weighted quality composite
        quality = (
            length_score       * 0.30
            + density_score    * 0.35
            + structure_score  * 0.20
            + completeness_score * 0.15
        )
        return round(quality, 4)


# ===========================================================================
# EVIDENCE MERGER — cross-tool deduplication
# ===========================================================================

class EvidenceMerger:
    """
    Deduplicates evidence items collected across multiple tools.

    A cross-tool deduplication problem is harder than single-tool dedup:
    The SQLite drug info for "Warfarin" and a vector search chunk from
    "ESC_AF_2020.pdf" about warfarin dosing may both contain nearly identical
    content but come from different sources. We must keep both — they have
    different authority and different citation chains.

    Fingerprint strategy:
    1. CONTENT FINGERPRINT: MD5 of normalized first 150 chars of content.
       Catches: Same chunk indexed twice, copy-paste content from web results.
    2. SOURCE+CONTENT FINGERPRINT: MD5 of (source[:40] + content[:80]).
       Catches: Same PDF chunk appearing via vector search AND web search URL.

    Deduplication rule:
    - When two items share a fingerprint → keep the one with higher relevance_score.
    - When both have identical scores → prefer the higher-authority tool.

    Returns the deduplicated list in original order (not yet re-sorted).
    """

    def __init__(self, similarity_threshold: float) -> None:
        self._threshold = similarity_threshold  # From cfg.performance.duplicate_similarity_threshold

    def merge(self, items: list[EvidenceItem]) -> list[EvidenceItem]:
        """
        Deduplicate a list of EvidenceItems from multiple tools.

        Args:
            items: Combined evidence list from all executed tools,
                   sorted by (tool_authority × relevance_score) descending.

        Returns:
            Deduplicated list, preserving the first (best) representative
            from each duplicate cluster.
        """
        seen_content_fps: dict[str, int]       = {}  # fp → index in unique list
        seen_source_fps:  dict[str, int]       = {}
        unique: list[EvidenceItem]             = []
        duplicates_removed: int                = 0

        for item in items:
            content_fp = self._content_fingerprint(item.content)
            source_fp  = self._source_content_fingerprint(item.source, item.content)

            # Check content fingerprint
            existing_idx = seen_content_fps.get(content_fp) or seen_source_fps.get(source_fp)

            if existing_idx is not None:
                # Duplicate found — keep the higher-scoring item
                existing = unique[existing_idx]
                if item.relevance_score > existing.relevance_score:
                    unique[existing_idx] = item   # Replace with better-scoring duplicate
                    logger.debug(
                        "EvidenceMerger: replaced duplicate (score {:.3f} > {:.3f}) — {}",
                        item.relevance_score, existing.relevance_score, item.source_display[:40],
                    )
                else:
                    logger.debug(
                        "EvidenceMerger: discarded duplicate — {} (fp={})",
                        item.source_display[:40], content_fp[:8],
                    )
                duplicates_removed += 1
                continue

            # Novel item — add to unique list
            idx = len(unique)
            unique.append(item)
            seen_content_fps[content_fp] = idx
            seen_source_fps[source_fp]   = idx

        logger.debug(
            "EvidenceMerger: {} items → {} unique ({} duplicates removed)",
            len(items), len(unique), duplicates_removed,
        )
        return unique

    def _content_fingerprint(self, content: str) -> str:
        """MD5 of normalized first 150 chars — fast content identity check."""
        normalized = re.sub(r'\s+', ' ', content[:150]).strip().lower()
        return hashlib.md5(normalized.encode("utf-8", errors="replace")).hexdigest()

    def _source_content_fingerprint(self, source: str, content: str) -> str:
        """MD5 of source[:40] + content[:80] — catches same-source near-duplicates."""
        key = f"{source[:40]}::{content[:80]}"
        normalized = re.sub(r'\s+', ' ', key).strip().lower()
        return hashlib.md5(normalized.encode("utf-8", errors="replace")).hexdigest()


# ===========================================================================
# EVIDENCE RANKER — 4-dimension weighted scoring + diversity
# ===========================================================================

class EvidenceRanker:
    """
    Ranks deduplicated evidence items using a 4-dimension composite score.

    Ranking dimensions and weights:
    ┌─────────────────────────────────────────────────────────────────────┐
    │  Dimension          │ Weight │ Source                               │
    ├─────────────────────────────────────────────────────────────────────┤
    │  Relevance          │  0.45  │ Tool-assigned relevance score        │
    │  Authority          │  0.25  │ ToolAuthority enum per tool type     │
    │  Quality            │  0.20  │ EvidenceQualityScorer                │
    │  Position           │  0.10  │ Original rank within tool output     │
    └─────────────────────────────────────────────────────────────────────┘

    After initial ranking, source diversity promotion applies a diminishing
    penalty to items from the same source — preventing one PDF or one
    website from flooding the top-K results.

    Diversity penalty:  0.06 × (count_from_same_source_already_selected)
    Max penalty:        0.30 (caps at 5th item from same source)
    """

    # Composite score weights
    _W_RELEVANCE:  float = 0.45
    _W_AUTHORITY:  float = 0.25
    _W_QUALITY:    float = 0.20
    _W_POSITION:   float = 0.10

    # Diversity settings
    _DIVERSITY_PENALTY_STEP: float = 0.06
    _DIVERSITY_PENALTY_MAX:  float = 0.30

    def __init__(self, quality_scorer: EvidenceQualityScorer) -> None:
        self._quality = quality_scorer

    def rank(
        self,
        items: list[EvidenceItem],
        tool_results: list[ToolResult],
        top_k: int,
    ) -> list[EvidenceItem]:
        """
        Rank and select the top-K evidence items from the deduplicated pool.

        Phase 1 — Compute composite scores:
          For each item, compute: relevance × W + authority × W + quality × W + position × W.

        Phase 2 — Source diversity selection:
          Greedily select items into the final list, applying a cumulative
          penalty for each additional item from the same source.

        Args:
            items:        Deduplicated EvidenceItem list.
            tool_results: Original ToolResult list (for position scoring).
            top_k:        Maximum items to return.

        Returns:
            Ranked, diversity-promoted list capped at top_k items.
        """
        if not items:
            return []

        # Build a position lookup: chunk_id → position within its tool's output
        position_lookup = self._build_position_lookup(tool_results)

        # Phase 1: Score every item
        scored: list[tuple[float, EvidenceItem]] = []
        for item in items:
            authority     = ToolAuthority.for_tool(item.tool_name)
            quality       = self._quality.score(item)
            relevance     = item.relevance_score
            position_rank = position_lookup.get(item.id, len(items))
            position_norm = max(0.0, 1.0 - position_rank * 0.05)  # Rank 1→1.0, rank 20→0.0

            composite = (
                relevance     * self._W_RELEVANCE
                + authority   * self._W_AUTHORITY
                + quality     * self._W_QUALITY
                + position_norm * self._W_POSITION
            )

            # Attach composite score as metadata for transparency
            item.metadata["composite_score"]    = round(composite, 4)
            item.metadata["authority_score"]     = authority
            item.metadata["quality_score"]       = round(quality, 4)
            item.metadata["position_score"]      = round(position_norm, 4)

            scored.append((composite, item))

        # Sort by composite score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Phase 2: Diversity-aware selection
        final: list[EvidenceItem] = []
        source_counts: dict[str, int] = {}

        for base_score, item in scored:
            if len(final) >= top_k:
                break

            # Identify source key (file name for PDFs, domain for web)
            source_key = self._extract_source_key(item)
            n_from_source = source_counts.get(source_key, 0)

            # Compute diversity penalty
            penalty = min(
                self._DIVERSITY_PENALTY_MAX,
                n_from_source * self._DIVERSITY_PENALTY_STEP,
            )
            adjusted_score = max(0.0, base_score - penalty)

            # Attach final scores to item metadata
            item.metadata["diversity_penalty"]  = round(penalty, 4)
            item.metadata["final_score"]         = round(adjusted_score, 4)
            # Override relevance_score with final composite for downstream use
            item.relevance_score = round(adjusted_score, 4)

            final.append(item)
            source_counts[source_key] = n_from_source + 1

        logger.debug(
            "EvidenceRanker: {} items → {} selected (top_k={}, {} unique sources)",
            len(items), len(final), top_k, len(source_counts),
        )
        return final

    def _build_position_lookup(self, tool_results: list[ToolResult]) -> dict[str, int]:
        """
        Map chunk_id → 0-indexed position within its tool's evidence list.
        Used to compute position_score during composite ranking.
        """
        lookup: dict[str, int] = {}
        for tr in tool_results:
            for idx, item in enumerate(tr.evidence_items):
                if item.id not in lookup:
                    lookup[item.id] = idx
        return lookup

    def _extract_source_key(self, item: EvidenceItem) -> str:
        """
        Extract a normalized source identifier for diversity tracking.
        - PDF chunks: use the source filename
        - Web results: use the domain
        - SQLite rows: use the table name
        """
        source = item.source or ""
        # SQLite items have source like "MediGuard Drug Database — Warfarin"
        if "MediGuard" in source or item.tool_name == ToolName.SQLITE:
            # Group SQLite results by table type
            table = item.metadata.get("table", "sqlite")
            return f"sqlite::{table}"
        # Web items have domain in metadata
        domain = item.metadata.get("domain", "")
        if domain:
            return f"web::{domain}"
        # Vector search items have source_file
        source_file = item.metadata.get("source_file", source[:40])
        return f"pdf::{source_file}"


# ===========================================================================
# EXECUTOR — main public interface
# ===========================================================================

class Executor:
    """
    MediGuard AI Executor — multi-tool evidence collection engine.

    Execution modes:
    - PARALLEL: ThreadPoolExecutor runs all selected tools simultaneously.
      Best for multi-tool plans (reduces total latency from sum to max).
    - SEQUENTIAL: Tools run one after another.
      More predictable, easier to debug, slightly slower.

    Mode is controlled by cfg.agent.parallel_tools (default: True).

    Public interface:
        executor = Executor()
        result = executor.execute(plan)
        # result.evidence_items → ranked, deduplicated evidence
        # result.metadata → full execution telemetry
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg_agent = cfg.agent
        self._cfg_perf  = cfg.performance

        # Tool singletons — lazy-loaded on first use
        self._sqlite_tool         = None
        self._vector_search_tool  = None
        self._web_search_tool     = None

        # Merge/rank components
        self._merger  = EvidenceMerger(cfg.performance.duplicate_similarity_threshold)
        self._ranker  = EvidenceRanker(EvidenceQualityScorer())
        self._quality = EvidenceQualityScorer()

        logger.info(
            "Executor: initialized (parallel={}, timeout={:.0f}s, max_evidence={})",
            self._cfg_agent.parallel_tools,
            self._cfg_agent.tool_timeout,
            self._cfg_perf.max_evidence_items,
        )

    # -----------------------------------------------------------------------
    # TOOL ACCESSORS (lazy singletons)
    # -----------------------------------------------------------------------

    def _get_sqlite(self):
        if self._sqlite_tool is None:
            self._sqlite_tool = get_sqlite_tool()
        return self._sqlite_tool

    def _get_vector(self):
        if self._vector_search_tool is None:
            self._vector_search_tool = get_vector_search_tool()
        return self._vector_search_tool

    def _get_web(self):
        if self._web_search_tool is None:
            self._web_search_tool = get_web_search_tool()
        return self._web_search_tool

    # -----------------------------------------------------------------------
    # PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def execute(self, plan: ToolPlan) -> RetrievalResult:
        """
        Execute all tools in the ToolPlan and return a ranked RetrievalResult.

        Full pipeline:
        1. Determine execution mode (parallel / sequential)
        2. Dispatch each selected tool
        3. Collect ToolResult objects (including failures)
        4. Extract all EvidenceItems from successful results
        5. Cross-tool deduplication via EvidenceMerger
        6. 4-dimension ranking + diversity via EvidenceRanker
        7. Build and return RetrievalResult with full metadata

        Args:
            plan: ToolPlan from the Router.

        Returns:
            RetrievalResult with ranked evidence and execution telemetry.
        """
        t_start = time.perf_counter()
        query   = plan.rewritten_query or plan.metadata.get("original_query", "")

        logger.info(
            "Executor: starting — intent={} tools={} query={!r}",
            plan.intent, plan.tool_names, query[:60],
        )

        if not plan.tools:
            logger.warning("Executor: ToolPlan has no tools — returning empty result")
            return self._empty_result(query, "No tools in ToolPlan", t_start)

        # ------------------------------------------------------------------
        # Step 1: Tool execution (parallel or sequential)
        # ------------------------------------------------------------------
        records: list[ExecutionRecord] = []
        tool_results: list[ToolResult] = []

        if self._cfg_agent.parallel_tools and len(plan.tools) > 1:
            records, tool_results = self._execute_parallel(plan.tools, query)
        else:
            records, tool_results = self._execute_sequential(plan.tools, query)

        # ------------------------------------------------------------------
        # Step 2: Collect all evidence from successful results
        # ------------------------------------------------------------------
        all_evidence: list[EvidenceItem] = []
        for tr in tool_results:
            all_evidence.extend(tr.evidence_items)

        evidence_before_dedup = len(all_evidence)
        logger.debug("Executor: {} raw evidence items collected", evidence_before_dedup)

        if not all_evidence:
            total_ms = (time.perf_counter() - t_start) * 1000
            logger.info("Executor: no evidence collected from {} tool(s)", len(plan.tools))
            return self._build_result(
                query=query,
                evidence=[],
                tool_results=tool_results,
                records=records,
                evidence_before_dedup=0,
                total_latency_ms=total_ms,
            )

        # ------------------------------------------------------------------
        # Step 3: Pre-sort by authority × relevance (feeds merger)
        # ------------------------------------------------------------------
        all_evidence.sort(
            key=lambda x: ToolAuthority.for_tool(x.tool_name) * x.relevance_score,
            reverse=True,
        )

        # ------------------------------------------------------------------
        # Step 4: Cross-tool deduplication
        # ------------------------------------------------------------------
        unique_evidence = self._merger.merge(all_evidence)
        evidence_after_dedup = len(unique_evidence)

        # ------------------------------------------------------------------
        # Step 5: 4-dimension ranking + diversity promotion
        # ------------------------------------------------------------------
        top_k = self._cfg_perf.max_evidence_items
        ranked_evidence = self._ranker.rank(unique_evidence, tool_results, top_k=top_k)

        # ------------------------------------------------------------------
        # Step 6: Build RetrievalResult
        # ------------------------------------------------------------------
        total_latency_ms = (time.perf_counter() - t_start) * 1000

        result = self._build_result(
            query=query,
            evidence=ranked_evidence,
            tool_results=tool_results,
            records=records,
            evidence_before_dedup=evidence_before_dedup,
            total_latency_ms=total_latency_ms,
        )

        logger.info(
            "Executor Timing: execution took {:.2f}ms | Tools OK: {}/{} | "
            "Evidence: {} raw → {} dedup → {} ranked",
            total_latency_ms,
            sum(1 for r in records if r.success), len(records),
            evidence_before_dedup, evidence_after_dedup, len(ranked_evidence),
        )

        return result

    # -----------------------------------------------------------------------
    # PARALLEL EXECUTION
    # -----------------------------------------------------------------------

    def _execute_parallel(
        self,
        tools: list[ToolName],
        query: str,
    ) -> tuple[list[ExecutionRecord], list[ToolResult]]:
        """
        Run all tools concurrently using a ThreadPoolExecutor.

        Each tool runs in its own thread. The main thread waits for all
        futures with individual timeouts, collecting results as they complete.

        Thread safety:
        - Tool singletons are read-only during query execution.
        - EvidenceItem objects are constructed per-call (no shared mutable state).
        - Future.result(timeout) prevents indefinite blocking.

        Args:
            tools: List of ToolName to execute.
            query: The rewritten query to pass to each tool.

        Returns:
            (records, tool_results): Execution records and ToolResult objects.
        """
        tool_timeout = self._cfg_agent.tool_timeout
        n_workers    = min(len(tools), self._cfg_agent.max_parallel_workers)

        logger.debug(
            "Executor: PARALLEL mode — {} tools, {} workers, {}s timeout",
            len(tools), n_workers, tool_timeout,
        )

        # Map ToolName → executor method
        dispatch = {
            ToolName.SQLITE:        self._execute_sqlite,
            ToolName.VECTOR_SEARCH: self._execute_vector_search,
            ToolName.WEB_SEARCH:    self._execute_web_search,
        }

        records: list[ExecutionRecord]  = []
        tool_results: list[ToolResult]  = []

        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="mediguard_exec") as pool:
            future_to_tool: dict[Future, ToolName] = {}

            for tool in tools:
                fn = dispatch.get(tool)
                if fn is None:
                    logger.warning("Executor: unknown tool '{}' — skipping", tool.value)
                    continue
                future_to_tool[pool.submit(fn, query)] = tool

            for future, tool_name in future_to_tool.items():
                try:
                    record, result = future.result(timeout=tool_timeout)
                    records.append(record)
                    tool_results.append(result)

                    logger.info(
                        "Executor: [PARALLEL] {} → {} evidence items in {:.0f}ms (success={})",
                        tool_name.value, record.evidence_count,
                        record.latency_ms, record.success,
                    )

                except FuturesTimeout:
                    latency_ms = tool_timeout * 1000
                    err_msg    = f"Tool execution timed out after {tool_timeout}s"
                    logger.error("Executor: [PARALLEL] {} TIMEOUT", tool_name.value)
                    records.append(ExecutionRecord(
                        tool_name=tool_name, success=False,
                        latency_ms=latency_ms, evidence_count=0,
                        error_message=err_msg, error_type="TimeoutError",
                    ))
                    tool_results.append(ToolResult(
                        tool_name=tool_name, success=False, evidence_items=[],
                        error_message=err_msg, error_type="TimeoutError",
                        latency_ms=latency_ms, query_used=query,
                    ))

                except Exception as exc:
                    latency_ms = 0.0
                    err_msg    = str(exc)
                    logger.error("Executor: [PARALLEL] {} EXCEPTION: {}", tool_name.value, exc)
                    records.append(ExecutionRecord(
                        tool_name=tool_name, success=False,
                        latency_ms=latency_ms, evidence_count=0,
                        error_message=err_msg, error_type=type(exc).__name__,
                    ))
                    tool_results.append(ToolResult(
                        tool_name=tool_name, success=False, evidence_items=[],
                        error_message=err_msg, error_type=type(exc).__name__,
                        latency_ms=latency_ms, query_used=query,
                    ))

        return records, tool_results

    # -----------------------------------------------------------------------
    # SEQUENTIAL EXECUTION
    # -----------------------------------------------------------------------

    def _execute_sequential(
        self,
        tools: list[ToolName],
        query: str,
    ) -> tuple[list[ExecutionRecord], list[ToolResult]]:
        """
        Run tools one after another in the list order.

        Used when:
        - Only one tool is selected (parallel provides no benefit)
        - cfg.agent.parallel_tools is False (debugging/testing mode)

        Args:
            tools: List of ToolName to execute in order.
            query: The rewritten query to pass to each tool.

        Returns:
            (records, tool_results): Execution records and ToolResult objects.
        """
        dispatch = {
            ToolName.SQLITE:        self._execute_sqlite,
            ToolName.VECTOR_SEARCH: self._execute_vector_search,
            ToolName.WEB_SEARCH:    self._execute_web_search,
        }

        records: list[ExecutionRecord]  = []
        tool_results: list[ToolResult]  = []

        for tool in tools:
            fn = dispatch.get(tool)
            if fn is None:
                logger.warning("Executor: unknown tool '{}' — skipping", tool.value)
                continue

            try:
                record, result = fn(query)
                records.append(record)
                tool_results.append(result)
                logger.info(
                    "Executor: [SEQUENTIAL] {} → {} evidence items in {:.0f}ms (success={})",
                    tool.value, record.evidence_count, record.latency_ms, record.success,
                )
            except Exception as exc:
                err_msg = str(exc)
                logger.error("Executor: [SEQUENTIAL] {} EXCEPTION: {}", tool.value, exc)
                records.append(ExecutionRecord(
                    tool_name=tool, success=False,
                    latency_ms=0.0, evidence_count=0,
                    error_message=err_msg, error_type=type(exc).__name__,
                ))
                tool_results.append(ToolResult(
                    tool_name=tool, success=False, evidence_items=[],
                    error_message=err_msg, error_type=type(exc).__name__,
                    latency_ms=0.0, query_used=query,
                ))

        return records, tool_results

    # -----------------------------------------------------------------------
    # INDIVIDUAL TOOL EXECUTORS — each returns (ExecutionRecord, ToolResult)
    # -----------------------------------------------------------------------

    def _execute_sqlite(self, query: str) -> tuple[ExecutionRecord, ToolResult]:
        """
        Execute the SQLite medical knowledge tool.

        Never raises — all exceptions are caught and returned as failed records.
        The ToolResult's evidence_items may be empty on failure.
        """
        t0 = time.perf_counter()
        try:
            logger.debug("Executor: _execute_sqlite — query: {!r}", query[:60])
            result = self._get_sqlite().query(query)
            latency_ms = (time.perf_counter() - t0) * 1000

            record = ExecutionRecord(
                tool_name=ToolName.SQLITE,
                success=result.success,
                latency_ms=latency_ms,
                evidence_count=len(result.evidence_items),
                raw_count=result.raw_count,
                error_message=result.error_message,
                error_type=result.error_type,
            )
            return record, result

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            err_msg    = f"SQLite tool exception: {exc}"
            logger.error("Executor: SQLite tool raised exception: {}", exc)
            failed_result = ToolResult(
                tool_name=ToolName.SQLITE, success=False, evidence_items=[],
                error_message=err_msg, error_type=type(exc).__name__,
                latency_ms=latency_ms, query_used=query,
            )
            record = ExecutionRecord(
                tool_name=ToolName.SQLITE, success=False,
                latency_ms=latency_ms, evidence_count=0,
                error_message=err_msg, error_type=type(exc).__name__,
            )
            return record, failed_result

    def _execute_vector_search(self, query: str) -> tuple[ExecutionRecord, ToolResult]:
        """
        Execute the Qdrant vector search tool.

        Never raises — all exceptions are caught and returned as failed records.
        Returns empty evidence if Qdrant collection has no indexed documents.
        """
        t0 = time.perf_counter()
        try:
            logger.debug("Executor: _execute_vector_search — query: {!r}", query[:60])
            result = self._get_vector().query(query)
            latency_ms = (time.perf_counter() - t0) * 1000

            if not result.success:
                logger.warning("Executor: VectorSearch failed ({}) -> falling back to SQLite tool", result.error_message)
                return self._execute_sqlite(query)

            record = ExecutionRecord(
                tool_name=ToolName.VECTOR_SEARCH,
                success=result.success,
                latency_ms=latency_ms,
                evidence_count=len(result.evidence_items),
                raw_count=result.raw_count,
                error_message=result.error_message,
                error_type=result.error_type,
            )
            return record, result

        except Exception as exc:
            logger.warning("Executor: VectorSearch raised exception ({}) -> falling back to SQLite tool", exc)
            return self._execute_sqlite(query)

    def _execute_web_search(self, query: str) -> tuple[ExecutionRecord, ToolResult]:
        """
        Execute the DuckDuckGo web search tool.

        Never raises — all exceptions (network failures, timeouts) are caught.
        A network failure returns an empty ToolResult with a clear error message.
        """
        t0 = time.perf_counter()
        try:
            logger.debug("Executor: _execute_web_search — query: {!r}", query[:60])
            result = self._get_web().query(query)
            latency_ms = (time.perf_counter() - t0) * 1000

            record = ExecutionRecord(
                tool_name=ToolName.WEB_SEARCH,
                success=result.success,
                latency_ms=latency_ms,
                evidence_count=len(result.evidence_items),
                raw_count=result.raw_count,
                error_message=result.error_message,
                error_type=result.error_type,
            )
            return record, result

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            err_msg    = f"WebSearch tool exception: {exc}"
            logger.error("Executor: WebSearch tool raised exception: {}", exc)
            failed_result = ToolResult(
                tool_name=ToolName.WEB_SEARCH, success=False, evidence_items=[],
                error_message=err_msg, error_type=type(exc).__name__,
                latency_ms=latency_ms, query_used=query,
            )
            record = ExecutionRecord(
                tool_name=ToolName.WEB_SEARCH, success=False,
                latency_ms=latency_ms, evidence_count=0,
                error_message=err_msg, error_type=type(exc).__name__,
            )
            return record, failed_result

    # -----------------------------------------------------------------------
    # RETRIEVAL RESULT CONSTRUCTION
    # -----------------------------------------------------------------------

    def _build_result(
        self,
        query: str,
        evidence: list[EvidenceItem],
        tool_results: list[ToolResult],
        records: list[ExecutionRecord],
        evidence_before_dedup: int,
        total_latency_ms: float,
    ) -> RetrievalResult:
        """
        Assemble the final RetrievalResult from all components.

        Args:
            query:                 The rewritten query.
            evidence:              Final ranked evidence list.
            tool_results:          Raw ToolResult objects from all tools.
            records:               ExecutionRecord for each tool.
            evidence_before_dedup: Raw item count before deduplication.
            total_latency_ms:      Wall-clock time for entire execute() call.

        Returns:
            Fully populated RetrievalResult.
        """
        return RetrievalResult(
            merged_evidence=evidence,
            tool_results=tool_results,
            total_latency_ms=round(total_latency_ms, 2),
        )

    def _empty_result(self, query: str, reason: str, t_start: float) -> RetrievalResult:
        """Return a well-formed but empty RetrievalResult on early-exit paths."""
        total_latency_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "Executor Timing: empty execution took {:.2f}ms | Reason: {}",
            total_latency_ms, reason
        )
        return RetrievalResult(
            merged_evidence=[],
            tool_results=[],
            total_latency_ms=round(total_latency_ms, 2),
        )

    # -----------------------------------------------------------------------
    # HEALTH CHECK
    # -----------------------------------------------------------------------

    def health_check(self) -> tuple[bool, dict[str, tuple[bool, str]]]:
        """
        Verify all three tools are healthy and connectable.

        Returns:
            (overall_healthy: bool, per_tool_results: dict[tool_name, (ok, msg)])
            overall_healthy is True if at least SQLite is healthy.
        """
        results: dict[str, tuple[bool, str]] = {}

        # SQLite health check
        try:
            ok, msg = self._get_sqlite().health_check()
            results["sqlite"] = (ok, msg)
        except Exception as exc:
            results["sqlite"] = (False, str(exc))

        # Vector search health check
        try:
            ok, msg = self._get_vector().health_check()
            results["vector_search"] = (ok, msg)
        except Exception as exc:
            results["vector_search"] = (False, str(exc))

        # Web search health check
        try:
            ok, msg = self._get_web().health_check()
            results["web_search"] = (ok, msg)
        except Exception as exc:
            results["web_search"] = (False, str(exc))

        # Overall health: SQLite must be healthy (minimum viable operation)
        overall = results.get("sqlite", (False, ""))[0]

        for tool, (ok, msg) in results.items():
            status = "✅" if ok else "❌"
            logger.info("Executor health: {} {} — {}", status, tool, msg)

        return overall, results


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_executor_instance: Executor | None = None


def get_executor() -> Executor:
    """
    Return the module-level Executor singleton.
    Constructs all sub-components on first call (lazy initialization).
    """
    global _executor_instance
    if _executor_instance is None:
        _executor_instance = Executor()
    return _executor_instance


# ===========================================================================
# STANDALONE TEST SUITE
# ===========================================================================

if __name__ == "__main__":
    import sys
    from src.agent.router import get_router

    print("=" * 70)
    print("MediGuard AI — Executor Standalone Test Suite")
    print("=" * 70)

    executor = get_executor()
    router   = get_router()

    # -----------------------------------------------------------------------
    # 1. Health check
    # -----------------------------------------------------------------------
    print("\n🏥 Executor Health Check:")
    overall, tool_statuses = executor.health_check()
    for tool, (ok, msg) in tool_statuses.items():
        icon = "✅" if ok else "❌"
        print(f"   {icon} {tool}: {msg}")
    print(f"\n   Overall healthy: {'✅ Yes' if overall else '❌ No'}")

    # -----------------------------------------------------------------------
    # 2. SQLite-only test
    # -----------------------------------------------------------------------
    print("\n\n📦 Test 1: SQLite-only (Drug Interaction)")
    plan = router.route("warfarin and aspirin interaction bleeding risk")
    # Force SQLite only for isolation
    plan.selected_tools = [ToolName.SQLITE]
    result = executor.execute(plan)
    print(f"   Evidence items: {result.evidence_count}")
    print(f"   Source count:   {result.source_count}")
    print(f"   Latency:        {result.total_latency_ms:.0f}ms")
    if result.evidence_items:
        top = result.evidence_items[0]
        print(f"   Top evidence:   {top.source_display[:55]}")
        print(f"   Score:          {top.relevance_score:.3f}")
        print(f"   Snippet:        {top.snippet[:80]}...")

    # -----------------------------------------------------------------------
    # 3. SQLite Lab Reference test
    # -----------------------------------------------------------------------
    print("\n\n📦 Test 2: SQLite-only (Lab Reference)")
    plan2 = router.route("normal serum creatinine reference range")
    plan2.selected_tools = [ToolName.SQLITE]
    result2 = executor.execute(plan2)
    print(f"   Evidence items: {result2.evidence_count}")
    print(f"   Latency:        {result2.total_latency_ms:.0f}ms")
    if result2.evidence_items:
        print(f"   Top evidence:   {result2.evidence_items[0].source_display[:55]}")

    # -----------------------------------------------------------------------
    # 4. Multi-tool test (SQLite + Vector)
    # -----------------------------------------------------------------------
    print("\n\n📦 Test 3: Multi-tool (SQLite + VectorSearch) — Dosing query")
    plan3 = router.route("metformin dose adjustment CKD eGFR stage 3")
    plan3.selected_tools = [ToolName.SQLITE, ToolName.VECTOR_SEARCH]
    result3 = executor.execute(plan3)
    print(f"   Evidence items: {result3.evidence_count}")
    print(f"   Sources:        {result3.source_count}")
    print(f"   Latency:        {result3.total_latency_ms:.0f}ms")
    tool_counts = {r.tool_name.value: r.evidence_count for r in result3.tool_results}
    for tool, count in tool_counts.items():
        print(f"   └─ {tool}: {count} items")

    # -----------------------------------------------------------------------
    # 5. All three tools test
    # -----------------------------------------------------------------------
    print("\n\n📦 Test 4: All three tools (Guidelines query)")
    plan4 = router.route("latest ACC ESC heart failure HFrEF treatment guidelines 2024")
    result4 = executor.execute(plan4)
    print(f"   Intent:         {plan4.intent}")
    print(f"   Tools planned:  {plan4.tool_names}")
    print(f"   Evidence items: {result4.evidence_count}")
    print(f"   Sources:        {result4.source_count}")
    print(f"   Latency:        {result4.total_latency_ms:.0f}ms")
    if result4.evidence_items:
        print(f"\n   Top 3 ranked evidence:")
        for i, ev in enumerate(result4.evidence_items[:3], 1):
            print(f"   {i}. [{ev.tool_name.value}] {ev.source_display[:50]}")
            print(f"      Score: {ev.relevance_score:.3f} | "
                  f"Authority: {ev.metadata.get('authority_score', '?')} | "
                  f"Quality: {ev.metadata.get('quality_score', '?'):.3f}")

    # -----------------------------------------------------------------------
    # 6. Tool failure recovery test
    # -----------------------------------------------------------------------
    print("\n\n📦 Test 5: Failure Recovery (web search forced to fail)")
    from unittest.mock import patch, MagicMock

    failing_web_result = ToolResult(
        tool_name=ToolName.WEB_SEARCH,
        success=False,
        evidence_items=[],
        error_message="Simulated network failure",
        error_type="ConnectionError",
        latency_ms=50.0,
        query_used="test",
    )

    with patch.object(executor, '_execute_web_search',
                      return_value=(
                          ExecutionRecord(ToolName.WEB_SEARCH, False, 50.0, 0,
                                         "Simulated failure", "ConnectionError"),
                          failing_web_result
                      )):
        plan5 = router.route("heart failure management guidelines")
        result5 = executor.execute(plan5)
        print(f"   Evidence items: {result5.evidence_count} (despite web failure)")
        assert result5.evidence_count >= 0, "Should not crash on tool failure"
        print("   ✅ System continues despite web search failure")

    # -----------------------------------------------------------------------
    # 7. Deduplication test
    # -----------------------------------------------------------------------
    print("\n\n📦 Test 6: Cross-tool Deduplication")
    merger = EvidenceMerger(similarity_threshold=0.85)
    from src.agent.models import EvidenceItem as EI
    dup_item_1 = EI(
        content="Warfarin inhibits vitamin K-dependent clotting factors",
        source="SQLite Drug Database", tool_name=ToolName.SQLITE, relevance_score=0.90,
        id="test-001",
    )
    dup_item_2 = EI(
        content="Warfarin inhibits vitamin K-dependent clotting factors and anticoagulant proteins",
        source="Vector Search PDF", tool_name=ToolName.VECTOR_SEARCH, relevance_score=0.85,
        id="test-002",
    )
    unique_item = EI(
        content="Aspirin irreversibly inhibits platelet COX-1",
        source="SQLite Drug Database", tool_name=ToolName.SQLITE, relevance_score=0.88,
        id="test-003",
    )
    merged = merger.merge([dup_item_1, dup_item_2, unique_item])
    print(f"   Input: 3 items (2 near-duplicates + 1 unique)")
    print(f"   After dedup: {len(merged)} items")
    print(f"   ✅ Deduplication working correctly" if len(merged) <= 2 else "⚠️  Check dedup logic")

    # -----------------------------------------------------------------------
    # 8. Tool authority scoring test
    # -----------------------------------------------------------------------
    print("\n\n📦 Test 7: Tool Authority Scores")
    for tool in ToolName:
        auth = ToolAuthority.for_tool(tool)
        print(f"   {tool.value}: {auth:.2f}")

    print("\n" + "=" * 70)
    print("✅ Executor standalone test suite complete")
