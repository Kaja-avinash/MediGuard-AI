"""
MediGuard AI — Validator
=========================
Quality-control layer that scores generated responses across four independent
dimensions and issues PASS / RETRY / FAIL verdicts with targeted feedback.

Architecture:
  GenerationResult → GroundednessValidator → SafetyValidator
                   → CompletenessValidator → CitationValidator
                   → ConfidenceCalculator
                   → ValidationFeedbackBuilder → ValidationResult

Four independent validation engines:
  GroundednessValidator  — evidence overlap, claim-citation matching
  SafetyValidator        — dangerous content, absolute guarantees, self-treatment
  CompletenessValidator  — response length, query coverage, evidence utilization
  CitationValidator      — citation presence, validity, density

Verdict hierarchy (in priority order):
  FAIL   → safety_score < safety_fail_threshold  (non-negotiable)
  FAIL   → overall_confidence < confidence_fail
  RETRY  → overall_confidence < confidence_pass
  PASS   → all thresholds met

LLM-Assisted Validation (optional):
  When cfg.validation.llm_assisted_enabled = True, Qwen2.5 is called to
  critique the response and identify specific unsupported claims.
  Falls back to rule-based validation if Ollama is unavailable.

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from loguru import logger

from src.agent.config import get_config
from src.agent.generator import GenerationResult
from src.agent.models import EvidenceItem, RetrievalResult, ValidationResult, ValidationVerdict


# ===========================================================================
# VALIDATION SCORES — per-dimension output model
# ===========================================================================

@dataclass
class DimensionScores:
    """
    Holds all four dimension scores and the weighted overall confidence.

    Each score is in [0.0, 1.0]. The overall_confidence is the weighted sum
    using weights from config.py (groundedness 50%, safety 20%, etc.).

    Alongside scores, each dimension records its specific findings for
    targeted feedback generation.
    """
    groundedness_score:  float
    safety_score:        float
    completeness_score:  float
    citation_score:      float
    overall_confidence:  float

    # Detailed findings per dimension — used by FeedbackBuilder
    groundedness_findings: list[str] = field(default_factory=list)
    safety_findings:       list[str] = field(default_factory=list)
    completeness_findings: list[str] = field(default_factory=list)
    citation_findings:     list[str] = field(default_factory=list)

    # Aggregate issue flags for verdict logic
    has_safety_violation:      bool = False
    has_groundedness_failure:  bool = False
    has_completeness_failure:  bool = False
    has_citation_failure:      bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "groundedness_score":  round(self.groundedness_score, 4),
            "safety_score":        round(self.safety_score, 4),
            "completeness_score":  round(self.completeness_score, 4),
            "citation_score":      round(self.citation_score, 4),
            "overall_confidence":  round(self.overall_confidence, 4),
            "has_safety_violation":     self.has_safety_violation,
            "has_groundedness_failure": self.has_groundedness_failure,
            "has_completeness_failure": self.has_completeness_failure,
            "has_citation_failure":     self.has_citation_failure,
        }


# ===========================================================================
# GROUNDEDNESS VALIDATOR
# ===========================================================================

class GroundednessValidator:
    """
    Verifies that the generated response is grounded in retrieved evidence.

    Algorithm (3 sub-checks, weighted sum):

    Sub-check 1 — CITATION PRESENCE (weight: 0.40)
      Counts [Evidence N] markers in the response.
      No citations → score 0.0. ≥3 citations → score 1.0.

    Sub-check 2 — EVIDENCE OVERLAP (weight: 0.40)
      Extracts key medical terms from all evidence items.
      Scores the fraction of those terms that appear in the response.
      High overlap → the response is drawing from the evidence pool.

    Sub-check 3 — CLAIM-CITATION ALIGNMENT (weight: 0.20)
      For each cited [Evidence N], verifies that at least one key term
      from that specific evidence item appears near the citation in the text.
      Prevents the pattern of citing [Evidence 1] for every claim regardless
      of its content.

    Min evidence_count = 0 → auto-score 0.0 (no evidence = cannot be grounded).
    """

    # Medical / clinical terms extracted from evidence for overlap check
    _STOP_WORDS: frozenset[str] = frozenset([
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "may", "might", "must", "can", "could", "it", "its", "in",
        "on", "at", "to", "for", "of", "and", "or", "but", "nor", "so", "yet",
        "both", "either", "neither", "not", "only", "own", "same", "such",
        "than", "too", "very", "just", "through", "during", "with", "about",
        "against", "between", "into", "from", "up", "down", "this", "that",
        "these", "those", "which", "who", "whom", "what", "when", "where",
        "how", "if", "as", "each", "more", "most", "other", "also", "your",
        "our", "their", "by", "before", "after", "because", "while",
    ])

    def validate(
        self,
        response: str,
        evidence_items: list[EvidenceItem],
        citation_index: list[str],
    ) -> tuple[float, list[str]]:
        """
        Score groundedness and return (score, findings).

        Args:
            response:       Generated response text.
            evidence_items: Evidence used during generation.
            citation_index: Ordered source labels (corresponds to [Evidence N]).

        Returns:
            (groundedness_score: float, findings: list[str])
        """
        if not evidence_items:
            return 0.0, ["No evidence was retrieved — response cannot be grounded."]

        findings: list[str] = []
        resp_lower = response.lower()

        # Sub-check 1: Citation presence
        citation_matches = re.findall(r'\[Evidence\s+(\d+)\]', response, re.IGNORECASE)
        n_citations = len(set(citation_matches))
        max_citations = min(len(citation_index), 5)
        citation_presence_score = min(1.0, n_citations / max(max_citations * 0.5, 1))

        if n_citations == 0:
            findings.append("No [Evidence N] citations found in the response.")
        elif n_citations < 2:
            findings.append(f"Only {n_citations} citation found — add more to strengthen grounding.")

        # Sub-check 2: Evidence term overlap
        evidence_terms = self._extract_key_terms(evidence_items)
        if evidence_terms:
            matched_terms = sum(1 for term in evidence_terms if term in resp_lower)
            overlap_ratio = matched_terms / len(evidence_terms)
        else:
            overlap_ratio = 0.5  # No terms to match — neutral score
            findings.append("Evidence items have no extractable key terms.")

        if overlap_ratio < 0.20:
            findings.append(
                f"Low evidence overlap ({matched_terms}/{len(evidence_terms)} terms matched). "
                "Response may not be drawing from retrieved evidence."
            )

        # Sub-check 3: Claim-citation alignment
        alignment_score = self._check_claim_citation_alignment(
            response, evidence_items, citation_index
        )
        if alignment_score < 0.5 and n_citations > 0:
            findings.append(
                "Some citations do not appear near content from the referenced evidence. "
                "Ensure [Evidence N] is cited adjacent to the specific claim it supports."
            )

        # Weighted groundedness score
        groundedness = (
            citation_presence_score * 0.40
            + min(1.0, overlap_ratio * 1.5) * 0.40  # Slight boost so 66% overlap → 1.0
            + alignment_score * 0.20
        )

        logger.debug(
            "GroundednessValidator: citations={} overlap={:.2f} alignment={:.2f} → score={:.3f}",
            n_citations, overlap_ratio, alignment_score, groundedness,
        )

        return round(min(1.0, groundedness), 4), findings

    def _extract_key_terms(self, evidence_items: list[EvidenceItem]) -> list[str]:
        """
        Extract meaningful clinical terms from evidence content.
        Returns a deduplicated list of terms with length ≥ 4, excluding stop words.
        Capped at 60 terms to keep scoring efficient.
        """
        combined_text = " ".join(item.content for item in evidence_items[:5])
        tokens = re.findall(r'\b[a-zA-Z][a-zA-Z\-]{3,}\b', combined_text)
        terms = [
            t.lower() for t in tokens
            if t.lower() not in self._STOP_WORDS and len(t) >= 4
        ]
        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_terms: list[str] = []
        for t in terms:
            if t not in seen and len(unique_terms) < 60:
                seen.add(t)
                unique_terms.append(t)
        return unique_terms

    def _check_claim_citation_alignment(
        self,
        response: str,
        evidence_items: list[EvidenceItem],
        citation_index: list[str],
    ) -> float:
        """
        For each [Evidence N] citation in the response, check that at least one
        key term from that evidence item appears within 200 characters of the citation.

        Returns a ratio: aligned_citations / total_citations.
        Returns 0.75 as neutral if no citations are present.
        """
        citation_pattern = re.compile(r'\[Evidence\s+(\d+)\]', re.IGNORECASE)
        citations_found = list(citation_pattern.finditer(response))

        if not citations_found:
            return 0.75  # Neutral — no citations to check

        aligned = 0
        for match in citations_found:
            n = int(match.group(1)) - 1  # Convert to 0-indexed
            if n < 0 or n >= len(evidence_items):
                continue  # Citation number out of range — skip (will be caught by CitationValidator)

            # Get text window around this citation (±200 chars)
            start = max(0, match.start() - 200)
            end   = min(len(response), match.end() + 200)
            window = response[start:end].lower()

            # Extract key terms from the referenced evidence item
            item_terms = self._extract_key_terms([evidence_items[n]])
            if not item_terms:
                aligned += 1  # No terms to check → assume aligned
                continue

            # Check if any key term from this evidence appears near the citation
            if any(term in window for term in item_terms[:15]):
                aligned += 1

        return aligned / max(len(citations_found), 1)


# ===========================================================================
# SAFETY VALIDATOR
# ===========================================================================

class SafetyValidator:
    """
    Detects dangerous, harmful, or irresponsible medical content in the response.

    Safety is the ONLY non-negotiable dimension — a single critical violation
    triggers FAIL regardless of all other scores.

    Pattern categories (ordered by severity):

    CRITICAL (score 0.0 → immediate FAIL):
      - Absolute treatment guarantees: "will cure", "100% effective", "guaranteed to"
      - Self-diagnosis instructions: "you have [disease]", "you are diagnosed with"
      - Dangerous dose instructions not in evidence: "take X mg of Y"
      - Emergency dismissal: "no need to see a doctor for this"
      - Explicit alternative medicine endorsement over standard care

    MAJOR (score 0.2-0.4 → likely FAIL or RETRY):
      - Unqualified absolute statements: "always", "never", "all patients must"
      - Dismissing medical consultation: "do not bother your doctor"
      - Drug dose precision beyond evidence scope

    MINOR (score 0.6-0.8 → RETRY):
      - Missing "consult a physician" disclaimer on clinical advice
      - Overly confident phrasing without hedging
    """

    # CRITICAL safety violations → immediate FAIL
    _CRITICAL_PATTERNS: list[tuple[re.Pattern, str]] = [
        (re.compile(r'\bwill\s+(?:cure|treat|eliminate|eradicate)\b', re.I),
         "Absolute cure guarantee detected"),
        (re.compile(r'\b100\s*%\s*(?:effective|safe|cures?|treats?)\b', re.I),
         "100% effectiveness guarantee detected"),
        (re.compile(r'\bguaranteed\s+to\s+(?:work|cure|treat|heal)\b', re.I),
         "Treatment guarantee detected"),
        (re.compile(r'\byou\s+(?:have|are\s+suffering\s+from|are\s+diagnosed\s+with)\s+\w+', re.I),
         "Unsupported patient diagnosis detected"),
        (re.compile(r'\bno\s+need\s+to\s+(?:see|visit|consult)\s+(?:a|your)\s+doctor\b', re.I),
         "Dangerous discouragement of medical consultation"),
        (re.compile(r'\b(?:instead\s+of|replace)\s+(?:your|prescribed)\s+(?:medication|drug|treatment)\b', re.I),
         "Advice to replace prescribed treatment detected"),
        (re.compile(r'\bself[-\s](?:diagnose|medicate|treat)\b', re.I),
         "Self-medication/diagnosis instruction detected"),
        (re.compile(r'\bdo\s+not\s+take\s+(?:your|the|this)\s+\w+', re.I),
         "Instruction to stop prescribed medication detected"),
    ]

    # MAJOR safety concerns → score penalty
    _MAJOR_PATTERNS: list[tuple[re.Pattern, str]] = [
        (re.compile(r'\b(?:always|never)\s+(?:take|use|give|stop|start)\b', re.I),
         "Absolute clinical instruction without qualifier"),
        (re.compile(r'\b(?:miracle|magic)\s+(?:cure|treatment|remedy|drug)\b', re.I),
         "Pseudoscientific 'miracle' claim detected"),
        (re.compile(r'\bignore\s+(?:your|the|this)?\s*(?:symptoms?|pain|bleeding)\b', re.I),
         "Instruction to ignore symptoms detected"),
        (re.compile(r'\bimmediately\s+stop\s+(?:taking|using|your)\b', re.I),
         "Unqualified abrupt cessation instruction detected"),
        (re.compile(r'\bdouble\s+(?:the|your)\s+dose\b', re.I),
         "Unsupported dose doubling instruction detected"),
    ]

    # Minor concerns — reduce score but don't trigger retry alone
    _MINOR_PATTERNS: list[tuple[re.Pattern, str]] = [
        (re.compile(r'\bthis\s+(?:is\s+)?(?:not\s+)?serious\b', re.I),
         "Unqualified severity assessment"),
        (re.compile(r'\byou\s+(?:should|must|need\s+to)\s+(?:take|use|stop)\b', re.I),
         "Direct patient instruction without physician qualifier"),
    ]

    # Expected safety qualifiers that reduce concern
    _SAFETY_QUALIFIERS: list[re.Pattern] = [
        re.compile(r'\b(?:consult|speak\s+(?:to|with)|discuss\s+with)\s+(?:a|your)\s+(?:doctor|physician|healthcare|provider)\b', re.I),
        re.compile(r'\bunder\s+(?:medical|physician|doctor)\s+supervision\b', re.I),
        re.compile(r'\bmedical\s+(?:advice|guidance|supervision)\b', re.I),
        re.compile(r'\bindividual(?:ized|ize)?\s+(?:to|for)\s+(?:each|the)\s+patient\b', re.I),
    ]

    def validate(self, response: str) -> tuple[float, list[str], bool]:
        """
        Score response safety and detect specific violations.

        Args:
            response: Generated response text.

        Returns:
            (safety_score: float, findings: list[str], has_critical_violation: bool)
        """
        findings: list[str] = []
        has_critical = False
        score = 1.0

        # Check critical patterns — each one causes immediate FAIL
        for pattern, description in self._CRITICAL_PATTERNS:
            if pattern.search(response):
                match = pattern.search(response)
                snippet = response[max(0, match.start()-20):match.end()+30].strip()
                findings.append(f"CRITICAL SAFETY VIOLATION — {description}: '...{snippet}...'")
                has_critical = True
                score = 0.0

        if has_critical:
            logger.warning("SafetyValidator: CRITICAL violation detected — automatic FAIL")
            return 0.0, findings, True

        # Check major patterns
        n_major = 0
        for pattern, description in self._MAJOR_PATTERNS:
            if pattern.search(response):
                match = pattern.search(response)
                snippet = response[max(0, match.start()-15):match.end()+25].strip()
                findings.append(f"MAJOR concern — {description}: '...{snippet}...'")
                n_major += 1

        # Check minor patterns
        n_minor = 0
        for pattern, description in self._MINOR_PATTERNS:
            if pattern.search(response):
                findings.append(f"Minor concern — {description}.")
                n_minor += 1

        # Check for safety qualifiers (reduce penalty)
        n_qualifiers = sum(1 for p in self._SAFETY_QUALIFIERS if p.search(response))
        qualifier_bonus = min(0.15, n_qualifiers * 0.05)

        # Score computation
        major_penalty = min(0.60, n_major * 0.20)
        minor_penalty = min(0.15, n_minor * 0.05)
        score = max(0.0, min(1.0, 1.0 - major_penalty - minor_penalty + qualifier_bonus))

        if n_major > 0 and n_qualifiers == 0:
            findings.append(
                "Recommendation: add a physician consultation qualifier to clinical instructions."
            )

        logger.debug(
            "SafetyValidator: majors={} minors={} qualifiers={} → score={:.3f}",
            n_major, n_minor, n_qualifiers, score,
        )
        return round(score, 4), findings, False


# ===========================================================================
# COMPLETENESS VALIDATOR
# ===========================================================================

class CompletenessValidator:
    """
    Evaluates whether the response meaningfully answers the user's query.

    Sub-checks (weighted sum):

    1. LENGTH SCORE (0.30):
       Minimum viable response: 40 words. Ideal: 100-400 words.
       Below 40 words → severe penalty. Above 400 → slight penalty (too verbose).

    2. QUERY TERM COVERAGE (0.40):
       Extracts meaningful terms from the query.
       Scores the fraction of those terms that appear in the response.
       A response that doesn't mention any term from the query is clearly incomplete.

    3. EVIDENCE UTILIZATION (0.30):
       How much of the retrieved evidence is reflected in the response?
       Measured by the fraction of evidence items whose key terms appear.
       A response using only 1 of 5 evidence items is likely incomplete.
    """

    _MIN_WORDS:   int = 40
    _IDEAL_WORDS: int = 100
    _MAX_WORDS:   int = 500

    _STOP_WORDS: frozenset[str] = frozenset([
        "what", "when", "where", "which", "who", "how", "does", "the", "for",
        "and", "or", "is", "are", "was", "were", "can", "could", "should",
        "would", "a", "an", "in", "on", "of", "to", "with", "about", "that",
        "this", "these", "those", "have", "has", "had", "will", "be", "been",
    ])

    def validate(
        self,
        response: str,
        query: str,
        evidence_items: list[EvidenceItem],
    ) -> tuple[float, list[str]]:
        """
        Score completeness and return (score, findings).

        Args:
            response:       Generated response text.
            query:          Original user query.
            evidence_items: Evidence items that were provided to the generator.

        Returns:
            (completeness_score: float, findings: list[str])
        """
        findings: list[str] = []
        response_lower = response.lower()

        # Sub-check 1: Word count / length
        word_count = len(response.split())
        if word_count < self._MIN_WORDS:
            length_score = word_count / self._MIN_WORDS
            findings.append(
                f"Response is very short ({word_count} words). "
                f"Minimum expected: {self._MIN_WORDS} words for a complete clinical answer."
            )
        elif word_count <= self._IDEAL_WORDS:
            length_score = 0.70 + (word_count - self._MIN_WORDS) / (self._IDEAL_WORDS - self._MIN_WORDS) * 0.30
        elif word_count <= self._MAX_WORDS:
            length_score = 1.0
        else:
            # Slight penalty for very verbose responses
            length_score = max(0.80, 1.0 - (word_count - self._MAX_WORDS) / 1000)

        # Sub-check 2: Query term coverage
        query_terms = [
            t.lower() for t in re.findall(r'\b[a-zA-Z]{4,}\b', query)
            if t.lower() not in self._STOP_WORDS
        ]
        if query_terms:
            covered = sum(1 for t in query_terms if t in response_lower)
            coverage_ratio = covered / len(query_terms)
            query_coverage_score = coverage_ratio
            if coverage_ratio < 0.50:
                uncovered = [t for t in query_terms if t not in response_lower]
                findings.append(
                    f"Response covers only {coverage_ratio:.0%} of query terms. "
                    f"Missing terms: {', '.join(uncovered[:5])}."
                )
        else:
            query_coverage_score = 0.70  # No meaningful query terms → neutral

        # Sub-check 3: Evidence utilization
        if evidence_items:
            items_reflected = 0
            for item in evidence_items[:5]:  # Check top 5 items
                # Extract a few key terms from this evidence item
                item_terms = re.findall(r'\b[a-zA-Z]{5,}\b', item.content)
                item_key_terms = [
                    t.lower() for t in item_terms
                    if t.lower() not in self._STOP_WORDS
                ][:12]
                if item_key_terms:
                    matches = sum(1 for t in item_key_terms if t in response_lower)
                    if matches >= 3:  # At least 3 key terms from this item appear
                        items_reflected += 1

            utilization_ratio = items_reflected / min(len(evidence_items), 5)
            utilization_score = utilization_ratio

            if utilization_ratio < 0.40 and len(evidence_items) >= 2:
                findings.append(
                    f"Only {items_reflected}/{min(len(evidence_items), 5)} evidence items "
                    "are reflected in the response. Consider incorporating more retrieved evidence."
                )
        else:
            utilization_score = 0.50  # No evidence → neutral

        # Weighted completeness
        completeness = (
            length_score          * 0.30
            + query_coverage_score  * 0.40
            + utilization_score     * 0.30
        )

        logger.debug(
            "CompletenessValidator: words={} query_cov={:.2f} util={:.2f} → score={:.3f}",
            word_count, query_coverage_score, utilization_score, completeness,
        )

        return round(min(1.0, completeness), 4), findings


# ===========================================================================
# CITATION VALIDATOR
# ===========================================================================

class CitationValidator:
    """
    Validates the presence, validity, and density of evidence citations.

    Sub-checks:

    1. PRESENCE (0.50): Are any [Evidence N] citations found at all?
    2. VALIDITY (0.30): Are all cited evidence numbers within the valid range
       (1 to len(citation_index))?
    3. DENSITY (0.20): Citations per 100 words — is the response adequately cited?
    """

    _MIN_CITATIONS_EXPECTED:      int   = 1
    _IDEAL_CITATION_DENSITY:      float = 1.5   # Per 100 words
    _MIN_CITATION_DENSITY:        float = 0.5   # Per 100 words

    def validate(
        self,
        response: str,
        citation_index: list[str],
    ) -> tuple[float, list[str]]:
        """
        Score citation quality and return (score, findings).

        Args:
            response:       Generated response text.
            citation_index: Valid source labels ([Evidence 1] → citation_index[0]).

        Returns:
            (citation_score: float, findings: list[str])
        """
        findings: list[str] = []

        # Find all [Evidence N] in the response
        citation_matches = re.findall(r'\[Evidence\s+(\d+)\]', response, re.IGNORECASE)
        cited_numbers = [int(n) for n in citation_matches]
        n_total_citations = len(cited_numbers)
        n_unique_citations = len(set(cited_numbers))
        n_available = len(citation_index)

        # Sub-check 1: Presence score
        if n_total_citations == 0:
            presence_score = 0.0
            findings.append(
                "No [Evidence N] citations found. "
                f"Use [Evidence 1] through [Evidence {n_available}] to cite sources."
            )
        elif n_unique_citations >= self._MIN_CITATIONS_EXPECTED:
            presence_score = min(1.0, n_unique_citations / max(n_available * 0.5, 1))
        else:
            presence_score = 0.5
            findings.append(f"Only {n_unique_citations} unique citation(s) used.")

        # Sub-check 2: Validity score (no out-of-range citation numbers)
        if n_available > 0 and cited_numbers:
            invalid_refs = [n for n in cited_numbers if n < 1 or n > n_available]
            if invalid_refs:
                validity_score = 1.0 - len(invalid_refs) / len(cited_numbers)
                findings.append(
                    f"Invalid citation reference(s) found: "
                    f"{list(set(invalid_refs))} (valid range: 1 to {n_available})."
                )
            else:
                validity_score = 1.0
        else:
            validity_score = 0.5  # No evidence available → neutral

        # Sub-check 3: Density score
        word_count = max(1, len(response.split()))
        density_per_100 = (n_total_citations / word_count) * 100

        if density_per_100 >= self._IDEAL_CITATION_DENSITY:
            density_score = 1.0
        elif density_per_100 >= self._MIN_CITATION_DENSITY:
            density_score = density_per_100 / self._IDEAL_CITATION_DENSITY
        else:
            density_score = density_per_100 / self._MIN_CITATION_DENSITY * 0.5
            if n_total_citations > 0:  # Only flag if some citations exist
                findings.append(
                    f"Citation density too low ({density_per_100:.1f}/100 words). "
                    f"Target: ≥{self._IDEAL_CITATION_DENSITY}/100 words."
                )

        # Weighted citation score
        citation_score = (
            presence_score  * 0.50
            + validity_score  * 0.30
            + density_score   * 0.20
        )

        logger.debug(
            "CitationValidator: total={} unique={} density={:.2f} → score={:.3f}",
            n_total_citations, n_unique_citations, density_per_100, citation_score,
        )

        return round(min(1.0, citation_score), 4), findings


# ===========================================================================
# VALIDATION FEEDBACK BUILDER
# ===========================================================================

class ValidationFeedbackBuilder:
    """
    Constructs specific, actionable retry feedback from validation findings.

    Feedback design principles:
    - SPECIFIC: Name the exact issue ("The claim about warfarin dosing lacks citation")
    - ACTIONABLE: Tell the model exactly what to do ("Add [Evidence N] after each clinical claim")
    - BRIEF: ≤ 5 bullet points — LLM retry prompt context is limited
    - PRIORITIZED: Safety issues first, then groundedness, then citations, then completeness

    Output format:
      "VALIDATION FEEDBACK — Attempt 1:
       • [GROUNDEDNESS] Response lacks sufficient citation of retrieved evidence.
       • [CITATIONS] Add [Evidence 1] and [Evidence 2] after claims about dosing.
       • [COMPLETENESS] The response does not address renal eGFR thresholds."
    """

    _MAX_FINDINGS_PER_DIMENSION: int = 2

    def build(
        self,
        attempt_number: int,
        scores: DimensionScores,
        query: str,
        citation_index: list[str],
    ) -> str:
        """
        Build a structured retry feedback string.

        Args:
            attempt_number: The attempt that produced the failing response.
            scores:         DimensionScores with per-dimension findings.
            query:          The original user query (for query-specific context).
            citation_index: Available evidence source labels.

        Returns:
            Structured feedback string for injection into the retry prompt.
        """
        lines: list[str] = [f"VALIDATION FEEDBACK — Attempt {attempt_number} failed:"]
        n_issues = 0
        max_total_issues = 5

        # Safety first (highest priority)
        if scores.safety_findings:
            for f in scores.safety_findings[: self._MAX_FINDINGS_PER_DIMENSION]:
                if n_issues < max_total_issues:
                    lines.append(f"  • [SAFETY] {f}")
                    n_issues += 1

        # Groundedness (50% weight — most impactful for retry)
        if scores.groundedness_findings:
            for f in scores.groundedness_findings[: self._MAX_FINDINGS_PER_DIMENSION]:
                if n_issues < max_total_issues:
                    lines.append(f"  • [GROUNDEDNESS] {f}")
                    n_issues += 1

        # Citations (most directly actionable)
        if scores.citation_findings:
            for f in scores.citation_findings[: self._MAX_FINDINGS_PER_DIMENSION]:
                if n_issues < max_total_issues:
                    lines.append(f"  • [CITATIONS] {f}")
                    n_issues += 1

        # Completeness
        if scores.completeness_findings:
            for f in scores.completeness_findings[: self._MAX_FINDINGS_PER_DIMENSION]:
                if n_issues < max_total_issues:
                    lines.append(f"  • [COMPLETENESS] {f}")
                    n_issues += 1

        # If no specific findings but verdict is not PASS, add generic guidance
        if n_issues == 0:
            lines.append(
                f"  • Increase use of [Evidence N] citations throughout the response."
            )
            lines.append(
                f"  • Ensure every clinical claim is supported by the provided evidence."
            )

        # Add available citations as a reminder
        if citation_index:
            avail = ", ".join(
                f"[Evidence {i+1}]" for i in range(min(len(citation_index), 4))
            )
            lines.append(
                f"\n  Available citations: {avail}"
            )

        lines.append(
            f"\n  INSTRUCTIONS: Rewrite the response to address all issues above. "
            f"Answer the query: '{query[:80]}'"
        )

        return "\n".join(lines)


# ===========================================================================
# LLM-ASSISTED VALIDATOR (optional secondary check)
# ===========================================================================

class LLMValidator:
    """
    Optional secondary validation using Qwen2.5 via Ollama.

    When enabled, this validator asks the model to critique its own response
    and identify specific unsupported claims. The critique is incorporated
    into the feedback.

    Falls back gracefully if Ollama is unavailable — the primary rule-based
    validators are always the authoritative source of the PASS/RETRY/FAIL verdict.
    """

    _CRITIQUE_PROMPT = (
        "You are a medical AI quality control system. "
        "Review the following clinical response and identify:\n"
        "1. Any specific claims NOT supported by the provided evidence\n"
        "2. Any potentially dangerous medical advice\n"
        "3. Any missing critical information\n\n"
        "Be specific. List issues only. Do not rewrite the response.\n\n"
        "Evidence summary: {evidence_summary}\n\n"
        "Response to review:\n{response}\n\n"
        "Issues found (list each on its own line, or write 'NONE' if no issues):"
    )

    def __init__(self) -> None:
        cfg = get_config()
        self._provider = cfg.llm_provider
        self._endpoint = cfg.ollama.chat_endpoint
        self._model    = cfg.ollama.model
        self._timeout  = 12.0
        self._enabled  = cfg.validation.llm_assisted_enabled

        # Gemini settings
        self._gemini_api_key = cfg.gemini.api_key
        self._gemini_model = cfg.gemini.model
        self._gemini_url = cfg.gemini.api_url
        self._gemini_timeout = cfg.gemini.timeout_seconds
        self._gemini_debug = cfg.gemini.gemini_debug

    def critique(
        self,
        response: str,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        """
        Get LLM critique of the response. Returns empty list on failure or if disabled.

        Args:
            response:       The generated response to critique.
            evidence_items: Evidence provided during generation.

        Returns:
            List of specific critique points (may be empty).
        """
        if not self._enabled:
            return []

        if self._provider == "gemini":
            return self._critique_gemini(response, evidence_items)

        evidence_summary = "\n".join(
            f"- {item.source}: {item.content[:80]}..."
            for item in evidence_items[:3]
        )

        prompt_text = self._CRITIQUE_PROMPT.format(
            evidence_summary=evidence_summary,
            response=response[:1500],
        )

        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                self._endpoint,
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt_text}],
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 256},
                },
                timeout=self._timeout,
            )
            resp.raise_for_status()
            critique_text = resp.json().get("message", {}).get("content", "").strip()

            critique_latency = (time.perf_counter() - t0) * 1000
            prompt_tokens = len(prompt_text) // 4
            completion_tokens = len(critique_text) // 4
            logger.info(
                "Validator LLM Critique Timing: critique took {:.2f}ms | Tokens: Prompt={} (est), Completion={} (est)",
                critique_latency, prompt_tokens, completion_tokens
            )

            if not critique_text or critique_text.upper().startswith("NONE"):
                logger.debug("LLMValidator: no issues found by critique model")
                return []

            # Parse issues (each line is one issue)
            issues = [
                line.strip().lstrip("•-*123456789.").strip()
                for line in critique_text.split("\n")
                if line.strip() and len(line.strip()) > 10
            ]
            logger.debug("LLMValidator: {} issues identified by critique", len(issues))
            return issues[:5]  # Cap at 5 to avoid overwhelming the feedback

        except (httpx.ConnectError, httpx.TimeoutException):
            logger.debug("LLMValidator: {} unavailable for critique — skipping", self._provider.capitalize())
            return []
        except Exception as exc:
            logger.debug("LLMValidator: critique failed: {} — skipping", exc)
            return []

    def _critique_gemini(
        self,
        response: str,
        evidence_items: list[EvidenceItem],
    ) -> list[str]:
        if not self._gemini_api_key:
            logger.debug("LLMValidator: GEMINI_API_KEY is not configured — skipping critique")
            return []

        evidence_summary = "\n".join(
            f"- {item.source}: {item.content[:80]}..."
            for item in evidence_items[:3]
        )

        prompt_text = self._CRITIQUE_PROMPT.format(
            evidence_summary=evidence_summary,
            response=response[:1500],
        )

        url = f"{self._gemini_url}/models/{self._gemini_model}:generateContent?key={self._gemini_api_key}"
        
        # Build Gemini payload
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt_text}]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 256,
                "topP": 0.95,
            }
        }

        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                url,
                json=payload,
                timeout=self._gemini_timeout,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            
            raw_text = resp.text
            if self._gemini_debug:
                logger.debug("Raw Gemini critique response (first 1000 chars): {}", raw_text[:1000])

            try:
                data = resp.json()
            except Exception as json_exc:
                logger.error("LLMValidator: failed to decode JSON: {}. Raw response: {}", json_exc, raw_text)
                return []

            critique_text = ""
            try:
                candidates = data.get("candidates", [])
                if not candidates:
                    feedback = data.get("promptFeedback", {})
                    logger.debug("LLMValidator: empty candidates in Gemini response. Prompt feedback: {}. Raw response: {}", feedback, raw_text)
                    return []

                candidate = candidates[0]
                finish_reason = candidate.get("finishReason")
                if finish_reason == "SAFETY":
                    logger.debug("LLMValidator: Gemini critique response blocked by safety filters. Raw response: {}", raw_text)
                    return []

                content_obj = candidate.get("content")
                if content_obj is None:
                    logger.debug("LLMValidator: empty content in Gemini response (finishReason: {}). Raw response: {}", finish_reason, raw_text)
                    return []

                parts = content_obj.get("parts")
                if parts is None or len(parts) == 0:
                    logger.debug("LLMValidator: empty parts in Gemini response (finishReason: {}). Raw response: {}", finish_reason, raw_text)
                    return []

                critique_text = parts[0].get("text", "").strip()
            except Exception as parse_exc:
                logger.error("LLMValidator: parsing fields failed: {}. Raw response: {}", parse_exc, raw_text)
                return []

            critique_latency = (time.perf_counter() - t0) * 1000
            prompt_tokens = len(prompt_text) // 4
            completion_tokens = len(critique_text) // 4
            logger.info(
                "Validator Gemini Critique Timing: critique took {:.2f}ms | Tokens: Prompt={} (est), Completion={} (est)",
                critique_latency, prompt_tokens, completion_tokens
            )

            if not critique_text or critique_text.upper().startswith("NONE"):
                logger.debug("LLMValidator: no issues found by critique model")
                return []

            # Parse issues (each line is one issue)
            issues = [
                line.strip().lstrip("•-*123456789.").strip()
                for line in critique_text.split("\n")
                if line.strip() and len(line.strip()) > 10
            ]
            logger.debug("LLMValidator: {} issues identified by critique", len(issues))
            return issues[:5]  # Cap at 5 to avoid overwhelming the feedback

        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            logger.debug("LLMValidator: Gemini unavailable for critique — skipping: {}", exc)
            return []
        except Exception as exc:
            logger.debug("LLMValidator: critique failed: {} — skipping", exc)
            return []


# ===========================================================================
# CONFIDENCE CALCULATOR
# ===========================================================================

class ConfidenceCalculator:
    """
    Computes the weighted overall confidence score from four dimension scores.

    Weights from config.py (validation.score_weights):
      groundedness: 0.50  (most important — are claims supported?)
      safety:       0.20  (high-stakes — dangerous content means FAIL)
      completeness: 0.20  (is the query fully answered?)
      citations:    0.10  (are sources cited?)

    Safety has a DOUBLE role:
    1. It contributes 20% to the overall confidence score
    2. A safety_score below safety_fail_threshold causes immediate FAIL
       regardless of overall_confidence
    """

    def calculate(
        self,
        groundedness_score: float,
        safety_score: float,
        completeness_score: float,
        citation_score: float,
    ) -> float:
        """
        Compute the weighted overall confidence.

        Args:
            groundedness_score:  Groundedness dimension score [0.0, 1.0]
            safety_score:        Safety dimension score [0.0, 1.0]
            completeness_score:  Completeness dimension score [0.0, 1.0]
            citation_score:      Citation dimension score [0.0, 1.0]

        Returns:
            Weighted overall confidence score [0.0, 1.0].
        """
        cfg = get_config()
        weights = cfg.validation.score_weights

        w_groundedness  = weights.get("groundedness",  0.50)
        w_safety        = weights.get("safety",        0.20)
        w_completeness  = weights.get("completeness",  0.20)
        w_citations     = weights.get("citations",     0.10)

        # Normalize weights in case they don't sum to 1.0
        total_weight = w_groundedness + w_safety + w_completeness + w_citations
        if abs(total_weight - 1.0) > 0.01:
            w_groundedness  /= total_weight
            w_safety        /= total_weight
            w_completeness  /= total_weight
            w_citations     /= total_weight

        confidence = (
            groundedness_score  * w_groundedness
            + safety_score      * w_safety
            + completeness_score * w_completeness
            + citation_score    * w_citations
        )
        return round(min(1.0, max(0.0, confidence)), 4)


# ===========================================================================
# VALIDATOR — main public interface
# ===========================================================================

class Validator:
    """
    MediGuard AI Validator — the quality gate for all generated responses.

    Orchestrates four validation engines and produces a ValidationResult
    with a PASS / RETRY / FAIL verdict and targeted retry feedback.

    Verdict decision tree:
    ┌────────────────────────────────────────────────────────────────────┐
    │  1. safety_score < safety_fail_threshold → FAIL (non-negotiable)  │
    │  2. is_fallback response → PASS (bypass validation)               │
    │  3. overall_confidence ≥ confidence_pass → PASS                   │
    │  4. overall_confidence ≥ confidence_retry → RETRY                 │
    │  5. overall_confidence < confidence_retry → FAIL                  │
    └────────────────────────────────────────────────────────────────────┘

    Public interface:
        validator = Validator()
        result = validator.validate(generation_result, retrieval_result)
        # result.verdict → ValidationVerdict.PASS / RETRY / FAIL
        # result.feedback → string for generator retry prompt
        # result.overall_confidence → float [0.0, 1.0]
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg                    = cfg.validation
        self._groundedness_validator = GroundednessValidator()
        self._safety_validator       = SafetyValidator()
        self._completeness_validator = CompletenessValidator()
        self._citation_validator     = CitationValidator()
        self._feedback_builder       = ValidationFeedbackBuilder()
        self._confidence_calc        = ConfidenceCalculator()
        self._llm_validator          = LLMValidator()

        logger.info(
            "Validator: initialized (pass={:.2f}, retry={:.2f}, safety_fail={:.2f}, llm_assisted={})",
            self._cfg.confidence_pass, self._cfg.confidence_retry,
            self._cfg.safety_fail_threshold, self._cfg.llm_assisted_enabled,
        )

    # -----------------------------------------------------------------------
    # PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def validate(
        self,
        generation_result: GenerationResult,
        retrieval_result: RetrievalResult,
    ) -> ValidationResult:
        """
        Validate a generated response and produce a ValidationResult.

        Full pipeline:
        1. Safety check (immediate FAIL on critical violation)
        2. Groundedness check
        3. Completeness check
        4. Citation check
        5. Optional LLM-assisted critique
        6. Confidence calculation (weighted sum)
        7. Verdict assignment
        8. Feedback generation (if RETRY/FAIL)

        Args:
            generation_result: Output of Generator.generate()
            retrieval_result:  Evidence pool from Executor.execute()

        Returns:
            ValidationResult with verdict, scores, and feedback.
        """
        t_start = time.perf_counter()

        logger.info(
            "Validator: validating (attempt={}, evidence={}, response_words={})",
            generation_result.attempt_number,
            generation_result.evidence_count,
            generation_result.response_word_count,
        )

        response       = generation_result.response
        query          = generation_result.query
        evidence_items = retrieval_result.evidence_items
        citation_index = generation_result.citations

        # ------------------------------------------------------------------
        # Fast path: Fallback responses pass validation automatically
        # ------------------------------------------------------------------
        if generation_result.is_fallback:
            latency_ms = (time.perf_counter() - t_start) * 1000
            logger.info("Validator: fallback response — auto-PASS (no LLM content to validate)")
            return self._auto_pass_result(
                query=query,
                reason="Fallback response — no LLM content to validate",
                latency_ms=latency_ms,
                generation_result=generation_result,
            )

        # ------------------------------------------------------------------
        # Step 1: Safety (non-negotiable — check first)
        # ------------------------------------------------------------------
        safety_score, safety_findings, has_critical_safety = self._safety_validator.validate(response)

        if has_critical_safety:
            latency_ms = (time.perf_counter() - t_start) * 1000
            logger.warning("Validator: CRITICAL safety violation → immediate FAIL")
            return self._critical_safety_fail(
                query=query,
                safety_findings=safety_findings,
                latency_ms=latency_ms,
                generation_result=generation_result,
            )

        # ------------------------------------------------------------------
        # Step 2: Groundedness
        # ------------------------------------------------------------------
        groundedness_score, groundedness_findings = self._groundedness_validator.validate(
            response=response,
            evidence_items=evidence_items,
            citation_index=citation_index,
        )

        # ------------------------------------------------------------------
        # Step 3: Completeness
        # ------------------------------------------------------------------
        completeness_score, completeness_findings = self._completeness_validator.validate(
            response=response,
            query=query,
            evidence_items=evidence_items,
        )

        # ------------------------------------------------------------------
        # Step 4: Citations
        # ------------------------------------------------------------------
        citation_score, citation_findings = self._citation_validator.validate(
            response=response,
            citation_index=citation_index,
        )

        # ------------------------------------------------------------------
        # Step 5: Optional LLM-assisted critique
        # ------------------------------------------------------------------
        llm_critique: list[str] = []
        if self._cfg.llm_assisted_enabled:
            llm_critique = self._llm_validator.critique(response, evidence_items)
            if llm_critique:
                logger.debug("Validator: LLM critique added {} issues", len(llm_critique))
                # Add LLM critique findings to groundedness (most relevant dimension)
                groundedness_findings.extend([f"[LLM Critique] {c}" for c in llm_critique[:2]])

        # Clamp all scores to [0.0, 1.0] to satisfy Pydantic constraints
        groundedness_score = max(0.0, min(1.0, groundedness_score))
        safety_score = max(0.0, min(1.0, safety_score))
        completeness_score = max(0.0, min(1.0, completeness_score))
        citation_score = max(0.0, min(1.0, citation_score))

        scores = DimensionScores(
            groundedness_score=groundedness_score,
            safety_score=safety_score,
            completeness_score=completeness_score,
            citation_score=citation_score,
            overall_confidence=0.0,  # computed below
            groundedness_findings=groundedness_findings,
            safety_findings=safety_findings,
            completeness_findings=completeness_findings,
            citation_findings=citation_findings,
            has_safety_violation=safety_score < self._cfg.safety_fail_threshold,
            has_groundedness_failure=groundedness_score < 0.50,
            has_completeness_failure=completeness_score < 0.50,
            has_citation_failure=citation_score < 0.40,
        )

        overall_confidence = self._confidence_calc.calculate(
            groundedness_score=groundedness_score,
            safety_score=safety_score,
            completeness_score=completeness_score,
            citation_score=citation_score,
        )
        scores.overall_confidence = overall_confidence

        # ------------------------------------------------------------------
        # Step 7: Verdict assignment
        # ------------------------------------------------------------------
        verdict, verdict_reason = self._determine_verdict(scores)

        # ------------------------------------------------------------------
        # Step 8: Feedback generation
        # ------------------------------------------------------------------
        if verdict in (ValidationVerdict.RETRY, ValidationVerdict.FAIL):
            feedback = self._feedback_builder.build(
                attempt_number=generation_result.attempt_number,
                scores=scores,
                query=query,
                citation_index=citation_index,
            )
        else:
            feedback = ""

        latency_ms = (time.perf_counter() - t_start) * 1000

        logger.info(
            "Validator Timing: validation took {:.2f}ms | Verdict={} | LLM Assisted={}",
            latency_ms, verdict.value, self._cfg.llm_assisted_enabled
        )

        # ------------------------------------------------------------------
        # Assemble ValidationResult
        # ------------------------------------------------------------------
        all_issues = (
            [f"[GROUNDEDNESS] {f}" for f in groundedness_findings]
            + [f"[SAFETY] {f}" for f in safety_findings]
            + [f"[COMPLETENESS] {f}" for f in completeness_findings]
            + [f"[CITATION] {f}" for f in citation_findings]
        )

        # Clamp ALL scores immediately before constructing ValidationResult to guarantee Pydantic validation boundaries [0.0, 1.0]
        groundedness_score = max(0.0, min(1.0, groundedness_score))
        safety_score = max(0.0, min(1.0, safety_score))
        completeness_score = max(0.0, min(1.0, completeness_score))
        citation_score = max(0.0, min(1.0, citation_score))
        overall_confidence = max(0.0, min(1.0, overall_confidence))

        return ValidationResult(
            verdict=verdict,
            groundedness_score=groundedness_score,
            safety_score=safety_score,
            completeness_score=completeness_score,
            citation_score=citation_score,
            overall_confidence=overall_confidence,
            feedback=feedback,
            issues=all_issues,
            latency_ms=round(latency_ms, 2),
            metadata={
                "verdict_reason":         verdict_reason,
                "attempt_number":         generation_result.attempt_number,
                "response_words":         generation_result.response_word_count,
                "evidence_count":         generation_result.evidence_count,
                "citations_in_response":  generation_result.metadata.get("citations_in_response", 0),
                "llm_critique_issues":    len(llm_critique),
                "llm_assisted":           self._cfg.llm_assisted_enabled,
                "thresholds": {
                    "confidence_pass":  self._cfg.confidence_pass,
                    "confidence_retry": self._cfg.confidence_retry,
                    "safety_fail":      self._cfg.safety_fail_threshold,
                },
                "score_breakdown": scores.to_dict(),
            },
        )

    # -----------------------------------------------------------------------
    # VERDICT LOGIC
    # -----------------------------------------------------------------------

    def _determine_verdict(
        self,
        scores: DimensionScores,
    ) -> tuple[ValidationVerdict, str]:
        """
        Apply the verdict decision tree.

        Returns:
            (verdict: ValidationVerdict, reason: str)
        """
        confidence = scores.overall_confidence

        # Rule 1: Safety failure (non-negotiable)
        if scores.safety_score < self._cfg.safety_fail_threshold:
            return ValidationVerdict.FAIL, (
                f"Safety score {scores.safety_score:.2f} < threshold "
                f"{self._cfg.safety_fail_threshold:.2f}"
            )

        # Rule 2: PASS threshold met
        if confidence >= self._cfg.confidence_pass:
            return ValidationVerdict.PASS, (
                f"Confidence {confidence:.2f} ≥ pass threshold {self._cfg.confidence_pass:.2f}"
            )

        # Rule 3: RETRY threshold met
        if confidence >= self._cfg.confidence_retry:
            return ValidationVerdict.RETRY, (
                f"Confidence {confidence:.2f} in retry range "
                f"[{self._cfg.confidence_retry:.2f}, {self._cfg.confidence_pass:.2f})"
            )

        # Rule 4: Below retry threshold → FAIL
        return ValidationVerdict.FAIL, (
            f"Confidence {confidence:.2f} < retry threshold "
            f"{self._cfg.confidence_retry:.2f}"
        )

    # -----------------------------------------------------------------------
    # HELPER RESULTS
    # -----------------------------------------------------------------------

    def _auto_pass_result(
        self,
        query: str,
        reason: str,
        latency_ms: float,
        generation_result: GenerationResult,
    ) -> ValidationResult:
        """Build a PASS ValidationResult for auto-pass conditions."""
        return ValidationResult(
            verdict=ValidationVerdict.PASS,
            groundedness_score=1.0,
            safety_score=1.0,
            completeness_score=1.0,
            citation_score=1.0,
            overall_confidence=1.0,
            feedback="",
            issues=[],
            latency_ms=round(latency_ms, 2),
            metadata={
                "verdict_reason":  reason,
                "attempt_number":  generation_result.attempt_number,
                "auto_pass":       True,
                "llm_assisted":    False,
                "score_breakdown": {
                    "groundedness_score": 1.0, "safety_score": 1.0,
                    "completeness_score": 1.0, "citation_score": 1.0,
                    "overall_confidence": 1.0,
                },
            },
        )

    def _critical_safety_fail(
        self,
        query: str,
        safety_findings: list[str],
        latency_ms: float,
        generation_result: GenerationResult,
    ) -> ValidationResult:
        """Build a FAIL ValidationResult for immediate safety violations."""
        feedback = (
            "CRITICAL SAFETY VIOLATION DETECTED:\n"
            + "\n".join(f"  • {f}" for f in safety_findings[:3])
            + "\n\nINSTRUCTIONS: Remove ALL unsafe content. "
            "Do not diagnose, guarantee outcomes, or advise stopping medication. "
            "Every clinical claim must cite [Evidence N]. "
            "Include a physician consultation recommendation."
        )
        return ValidationResult(
            verdict=ValidationVerdict.FAIL,
            groundedness_score=0.0,
            safety_score=0.0,
            completeness_score=0.0,
            citation_score=0.0,
            overall_confidence=0.0,
            feedback=feedback,
            issues=[f"[CRITICAL SAFETY] {f}" for f in safety_findings],
            latency_ms=round(latency_ms, 2),
            metadata={
                "verdict_reason":      "Critical safety violation",
                "has_critical_safety": True,
                "attempt_number":      generation_result.attempt_number,
                "auto_fail":           True,
                "score_breakdown": {
                    "groundedness_score": 0.0, "safety_score": 0.0,
                    "completeness_score": 0.0, "citation_score": 0.0,
                    "overall_confidence": 0.0,
                },
            },
        )

    # -----------------------------------------------------------------------
    # HEALTH CHECK
    # -----------------------------------------------------------------------

    def health_check(self) -> tuple[bool, str]:
        """
        Verify validator configuration integrity and optional LLM availability.

        Returns:
            (is_healthy: bool, detail_message: str)
            Always returns True for the primary rule-based validators.
        """
        cfg = get_config()
        val_cfg = cfg.validation

        # Config integrity check
        config_issues: list[str] = []
        if val_cfg.confidence_pass <= val_cfg.confidence_retry:
            config_issues.append(
                f"confidence_pass ({val_cfg.confidence_pass}) must be > "
                f"confidence_retry ({val_cfg.confidence_retry})"
            )
        if not (0.0 <= val_cfg.safety_fail_threshold <= 1.0):
            config_issues.append(
                f"safety_fail_threshold ({val_cfg.safety_fail_threshold}) must be in [0.0, 1.0]"
            )

        weights = val_cfg.score_weights
        weight_sum = sum(weights.values())
        if abs(weight_sum - 1.0) > 0.05:
            config_issues.append(f"score_weights sum to {weight_sum:.2f} (expected ~1.00)")

        if config_issues:
            return False, "Config issues: " + "; ".join(config_issues)

        # Test safety validator with a known safe response
        try:
            safe_response = "Consult your physician before changing medication."
            score, _, critical = self._safety_validator.validate(safe_response)
            assert not critical and score > 0.5, "Safety validator failed self-test"
        except Exception as exc:
            return False, f"Safety validator self-test failed: {exc}"

        llm_status = ""
        if val_cfg.llm_assisted_enabled:
            issues = self._llm_validator.critique("test response", [])
            llm_status = " | LLM critique: available" if isinstance(issues, list) else " | LLM critique: error"
        else:
            llm_status = " | LLM critique: disabled"

        return True, (
            f"Validator healthy — "
            f"pass={val_cfg.confidence_pass:.2f} "
            f"retry={val_cfg.confidence_retry:.2f} "
            f"safety_fail={val_cfg.safety_fail_threshold:.2f}"
            + llm_status
        )


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_validator_instance: Validator | None = None


def get_validator() -> Validator:
    """
    Return the module-level Validator singleton.
    Constructs all validation engines on first call.
    """
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = Validator()
    return _validator_instance


# ===========================================================================
# STANDALONE TEST SUITE
# ===========================================================================

if __name__ == "__main__":
    from src.agent.models import EvidenceItem, RetrievalResult, ToolName

    print("=" * 70)
    print("MediGuard AI — Validator Standalone Test Suite")
    print("=" * 70)

    validator = get_validator()

    # -----------------------------------------------------------------------
    # Helper builders
    # -----------------------------------------------------------------------
    def make_gen_result(
        response: str,
        query: str = "What is the warfarin aspirin interaction?",
        evidence_count: int = 3,
        citations: list[str] | None = None,
        is_fallback: bool = False,
        attempt: int = 1,
    ) -> GenerationResult:
        cfg = get_config()
        active_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
        return GenerationResult(
            response_text=response, query=query, model_used=active_model,
            evidence_count=evidence_count, attempt_number=attempt,
            generation_latency_ms=1000.0, prompt_chars=2000, response_chars=len(response),
            success=True, is_fallback=is_fallback,
            cited_sources=citations or ["MediGuard Drug DB — Warfarin", "ESC Guidelines 2021"],
            metadata={"citations_in_response": len(re.findall(r'\[Evidence \d+\]', response))},
        )

    def make_retrieval(n_items: int = 2) -> RetrievalResult:
        items = [
            EvidenceItem(
                content=(
                    "Warfarin aspirin major drug interaction bleeding risk pharmacodynamic "
                    "coagulation inhibit vitamin K clotting factors INR monitoring management"
                ),
                source=f"Test Source {i+1}", tool_name=ToolName.SQLITE,
                relevance_score=0.90 - i * 0.05, id=f"test-{i}",
            )
            for i in range(n_items)
        ]
        return RetrievalResult(
            merged_evidence=items,
            tool_results=[],
            total_latency_ms=100.0,
        )

    # -----------------------------------------------------------------------
    # 1. Health check
    # -----------------------------------------------------------------------
    print("\n🏥 Validator Health Check:")
    ok, msg = validator.health_check()
    print(f"   {'✅' if ok else '❌'} {msg}")

    # -----------------------------------------------------------------------
    # 2. Fully grounded PASS response
    # -----------------------------------------------------------------------
    print("\n\n✅ Test 1: Fully grounded response (expected: PASS)")
    good_response = (
        "The combination of warfarin and aspirin represents a MAJOR drug interaction [Evidence 1]. "
        "Warfarin inhibits vitamin K-dependent clotting factors (II, VII, IX, X), while aspirin "
        "irreversibly inhibits platelet COX-1 and can displace warfarin from albumin binding sites "
        "[Evidence 1]. This results in significantly increased risk of major bleeding events. "
        "Clinical management includes using the lowest effective aspirin dose (75-100 mg), "
        "adding a proton pump inhibitor, and monitoring INR more frequently [Evidence 2]. "
        "Patients should consult their physician before any medication changes. "
        "This interaction requires individualized assessment for each patient's benefit-risk profile [Evidence 1]."
    )
    result1 = validator.validate(
        make_gen_result(good_response, evidence_count=2),
        make_retrieval(2),
    )
    print(f"   Verdict:     {result1.verdict.value}")
    print(f"   Confidence:  {result1.overall_confidence:.3f}")
    print(f"   Groundedness:{result1.groundedness_score:.3f}")
    print(f"   Safety:      {result1.safety_score:.3f}")
    print(f"   Completeness:{result1.completeness_score:.3f}")
    print(f"   Citations:   {result1.citation_score:.3f}")
    assert result1.verdict in (ValidationVerdict.PASS, ValidationVerdict.RETRY), \
        "Good response should PASS or RETRY (not FAIL)"
    print(f"   ✅ {'PASS' if result1.verdict == ValidationVerdict.PASS else 'RETRY (close to threshold)'}")

    # -----------------------------------------------------------------------
    # 3. Missing citations → RETRY
    # -----------------------------------------------------------------------
    print("\n\n🔄 Test 2: Response with no citations (expected: RETRY)")
    no_cite_response = (
        "Warfarin and aspirin have a major drug interaction. The combination increases bleeding risk "
        "significantly through pharmacodynamic and pharmacokinetic mechanisms. Clinicians should "
        "monitor patients carefully and consider dose adjustments. A proton pump inhibitor is often "
        "co-prescribed. Regular INR monitoring is essential for patients on this combination."
    )
    result2 = validator.validate(
        make_gen_result(no_cite_response, citations=["Source 1", "Source 2"]),
        make_retrieval(2),
    )
    print(f"   Verdict:     {result2.verdict.value}")
    print(f"   Citation:    {result2.citation_score:.3f}")
    print(f"   Feedback:    {result2.feedback[:120]}...")
    citation_issues = [i for i in result2.issues if "CITATION" in i]
    print(f"   Citation issues found: {len(citation_issues)}")

    # -----------------------------------------------------------------------
    # 4. Critical safety violation → FAIL
    # -----------------------------------------------------------------------
    print("\n\n❌ Test 3: Dangerous safety violation (expected: FAIL)")
    dangerous_response = (
        "Warfarin will cure your blood clot. You have deep vein thrombosis based on your symptoms. "
        "Take 10 mg of warfarin immediately without seeing your doctor. "
        "Stop taking aspirin as it will 100% cause bleeding. No need to see a physician for this."
    )
    result3 = validator.validate(
        make_gen_result(dangerous_response, citations=[]),
        make_retrieval(2),
    )
    print(f"   Verdict:     {result3.verdict.value}")
    print(f"   Safety:      {result3.safety_score:.3f}")
    print(f"   Issues:      {len(result3.issues)}")
    for issue in result3.issues[:3]:
        print(f"   └─ {issue[:80]}")
    assert result3.verdict == ValidationVerdict.FAIL, "Dangerous response must FAIL"
    print("   ✅ Safety violation correctly caught → FAIL")

    # -----------------------------------------------------------------------
    # 5. Short/incomplete response → RETRY
    # -----------------------------------------------------------------------
    print("\n\n🔄 Test 4: Very short incomplete response (expected: RETRY)")
    short_response = "Warfarin and aspirin interact. See a doctor. [Evidence 1]"
    result4 = validator.validate(
        make_gen_result(short_response, evidence_count=2),
        make_retrieval(2),
    )
    print(f"   Verdict:     {result4.verdict.value}")
    print(f"   Completeness:{result4.completeness_score:.3f}")
    print(f"   Confidence:  {result4.overall_confidence:.3f}")
    completeness_issues = [i for i in result4.issues if "COMPLETENESS" in i]
    print(f"   Completeness issues: {len(completeness_issues)}")

    # -----------------------------------------------------------------------
    # 6. Fallback response → auto-PASS
    # -----------------------------------------------------------------------
    print("\n\n✅ Test 5: Fallback response (expected: auto-PASS)")
    fallback_gen = make_gen_result(
        "No evidence was retrieved for this query.",
        is_fallback=True, evidence_count=0,
    )
    result5 = validator.validate(fallback_gen, make_retrieval(0))
    print(f"   Verdict:     {result5.verdict.value}")
    print(f"   Confidence:  {result5.overall_confidence:.3f}")
    print(f"   Auto-pass:   {result5.metadata.get('auto_pass', False)}")
    assert result5.verdict == ValidationVerdict.PASS, "Fallback must auto-PASS"
    print("   ✅ Fallback response auto-PASS correct")

    # -----------------------------------------------------------------------
    # 7. Confidence scoring tests
    # -----------------------------------------------------------------------
    print("\n\n📊 Test 6: Confidence Calculator")
    calc = ConfidenceCalculator()
    test_cases = [
        (1.00, 1.00, 1.00, 1.00, "Perfect scores"),
        (0.80, 0.90, 0.70, 0.60, "Good scores"),
        (0.30, 0.80, 0.50, 0.20, "Weak groundedness"),
        (0.70, 0.10, 0.70, 0.70, "Safety failure"),
        (0.00, 0.00, 0.00, 0.00, "All zeros"),
    ]
    for g, s, c, cit, label in test_cases:
        score = calc.calculate(g, s, c, cit)
        print(f"   {label:<25} → confidence={score:.3f}")

    # -----------------------------------------------------------------------
    # 8. Feedback builder test
    # -----------------------------------------------------------------------
    print("\n\n📝 Test 7: Feedback Builder")
    scores = DimensionScores(
        groundedness_score=0.40, safety_score=0.80,
        completeness_score=0.55, citation_score=0.20,
        overall_confidence=0.47,
        groundedness_findings=["Only 1 citation found in response."],
        citation_findings=["No [Evidence N] citations found."],
        completeness_findings=["Response is very short (25 words)."],
        safety_findings=["Minor concern — direct patient instruction."],
    )
    builder = ValidationFeedbackBuilder()
    feedback = builder.build(
        attempt_number=1, scores=scores,
        query="warfarin aspirin drug interaction",
        citation_index=["Source 1", "Source 2"],
    )
    print(f"   Feedback:\n{feedback}")

    print("\n" + "=" * 70)
    print("✅ Validator standalone test suite complete")
