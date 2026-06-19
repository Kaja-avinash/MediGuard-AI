"""
MediGuard AI — Web Search Tool
================================
Live medical web retrieval using DuckDuckGo with trusted-domain ranking,
medical relevance scoring, and structured EvidenceItem output.

Pipeline:
  Query → DuckDuckGo Search → Result Cleaning → Domain Trust Scoring
  → Medical Relevance Scoring → Deduplication → EvidenceItem List → ToolResult

Key Design Principles:
  - TRUSTED-DOMAIN-FIRST: Authoritative sources (WHO, NIH, CDC, AHA, ESC)
    always rank above commercial or unknown domains regardless of raw DDG score.
  - MEDICAL RELEVANCE GATE: Results with insufficient medical term density
    are filtered out before reaching the generator — prevents off-topic content.
  - GRACEFUL DEGRADATION: Network failures return an empty ToolResult with a
    clear error message — never crash the agentic loop.
  - NO RATE-LIMIT HAMMERING: Configurable delay + exponential backoff respects
    DuckDuckGo's rate limits and prevents IP bans.

Safety Filters:
  - Spam/commercial domain blocklist
  - Minimum snippet length requirement
  - Medical keyword density gate
  - URL deduplication (exact + normalized)

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import hashlib
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.agent.config import get_config
from src.agent.models import EvidenceItem, ToolName, ToolResult


# ===========================================================================
# CONSTANTS — Domain Authority and Medical Filtering
# ===========================================================================

# ---------------------------------------------------------------------------
# Tier 1 — Premier authoritative medical sources (trust score: 1.00)
# ---------------------------------------------------------------------------
_TIER1_DOMAINS: dict[str, str] = {
    "who.int":                   "World Health Organization",
    "nih.gov":                   "National Institutes of Health",
    "ncbi.nlm.nih.gov":          "NCBI / PubMed / NLM",
    "pubmed.ncbi.nlm.nih.gov":   "PubMed",
    "pmc.ncbi.nlm.nih.gov":      "PubMed Central",
    "cdc.gov":                   "Centers for Disease Control and Prevention",
    "heart.org":                 "American Heart Association",
    "escardio.org":              "European Society of Cardiology",
    "diabetesjournals.org":      "American Diabetes Association",
    "kdigo.org":                 "KDIGO (Kidney Disease: Improving Global Outcomes)",
    "medlineplus.gov":           "MedlinePlus (NLM)",
    "ahrq.gov":                  "Agency for Healthcare Research and Quality",
    "fda.gov":                   "U.S. Food and Drug Administration",
    "acc.org":                   "American College of Cardiology",
    "thoracic.org":              "American Thoracic Society",
    "asn-online.org":            "American Society of Nephrology",
    "endocrine.org":             "Endocrine Society",
    "hematology.org":            "American Society of Hematology",
    "nhlbi.nih.gov":             "NHLBI (National Heart, Lung, and Blood Institute)",
    "cancer.gov":                "National Cancer Institute",
    "niddk.nih.gov":             "NIDDK (National Institute of Diabetes)",
    "kidney.org":                "National Kidney Foundation",
    "nice.org.uk":               "NICE (UK National Institute for Health and Care Excellence)",
    "bmj.com":                   "The BMJ (British Medical Journal)",
    "nejm.org":                  "New England Journal of Medicine",
    "thelancet.com":             "The Lancet",
    "jamanetwork.com":           "JAMA Network",
    "annals.org":                "Annals of Internal Medicine",
    "ahajournals.org":           "AHA Journals",
    "academic.oup.com":          "Oxford Academic Journals",
}

# ---------------------------------------------------------------------------
# Tier 2 — Reputable medical institutions and resources (trust score: 0.75)
# ---------------------------------------------------------------------------
_TIER2_DOMAINS: dict[str, str] = {
    "mayoclinic.org":            "Mayo Clinic",
    "clevelandclinic.org":       "Cleveland Clinic",
    "hopkinsmedicine.org":       "Johns Hopkins Medicine",
    "health.harvard.edu":        "Harvard Health Publishing",
    "medicinenet.com":           "MedicineNet",
    "drugs.com":                 "Drugs.com",
    "rxlist.com":                "RxList",
    "merckmanuals.com":          "Merck Manuals",
    "uptodate.com":              "UpToDate",
    "mdcalc.com":                "MDCalc",
    "emedicine.medscape.com":    "Medscape eMedicine",
    "medscape.com":              "Medscape",
    "webmd.com":                 "WebMD",
    "healthline.com":            "Healthline",
    "patient.info":              "Patient.info (UK)",
    "nhs.uk":                    "NHS (UK National Health Service)",
    "cochrane.org":              "Cochrane Reviews",
    "clinicaltrials.gov":        "ClinicalTrials.gov",
    "pharmacist.com":            "American Pharmacists Association",
    "pharmacytimes.com":         "Pharmacy Times",
    "healio.com":                "Healio Medical News",
}

# ---------------------------------------------------------------------------
# Tier 3 — General medical content (trust score: 0.45)
# ---------------------------------------------------------------------------
_TIER3_DOMAINS: dict[str, str] = {
    "mdpi.com":                  "MDPI Open Access Journals",
    "frontiersin.org":           "Frontiers in Medicine",
    "plos.org":                  "PLOS Medicine",
    "springer.com":              "Springer Medical",
    "nature.com":                "Nature Publishing Group",
    "sciencedirect.com":         "ScienceDirect (Elsevier)",
    "wiley.com":                 "Wiley Online Library",
    "researchgate.net":          "ResearchGate",
    "semantic scholar.org":      "Semantic Scholar",
}

# ---------------------------------------------------------------------------
# Blocklist — Domains that should never be used as medical evidence
# ---------------------------------------------------------------------------
_BLOCKED_DOMAINS: frozenset[str] = frozenset([
    "wikipedia.org",        # Not peer-reviewed, no clinical authority
    "reddit.com",           # User-generated, high variance quality
    "quora.com",            # User-generated Q&A, not clinically validated
    "youtube.com",          # Video — no text snippet retrieval
    "twitter.com",          # Social media
    "x.com",                # Social media
    "facebook.com",         # Social media
    "instagram.com",        # Social media
    "pinterest.com",        # Social media
    "tiktok.com",           # Social media
    "buzzfeed.com",         # Clickbait content
    "dailymail.co.uk",      # Tabloid — sensationalist health reporting
    "thesun.co.uk",         # Tabloid
    "naturalhealth365.com", # Pseudoscience/alternative medicine
    "mercola.com",          # FDA-warned health misinformation site
    "naturalnews.com",      # Known misinformation source
    "healthimpactnews.com", # Conspiracy health claims
    "greenmedinfo.com",     # Anti-evidence-based medicine
    "altmedicine.about.com",# Alternative medicine, non-evidence-based
])

# ---------------------------------------------------------------------------
# Medical keyword sets for relevance scoring
# ---------------------------------------------------------------------------
_MEDICAL_TERMS_HIGH: frozenset[str] = frozenset([
    # Clinical terms
    "clinical", "treatment", "therapy", "therapeutic", "diagnosis",
    "pathophysiology", "etiology", "prognosis", "pharmacology",
    "pharmacokinetics", "pharmacodynamics", "mechanism of action",
    # Drug-related
    "drug", "medication", "dosage", "dose", "contraindication",
    "adverse effect", "side effect", "drug interaction", "toxicity",
    "efficacy", "bioavailability", "half-life",
    # Disease-related
    "disease", "disorder", "syndrome", "condition", "complication",
    "mortality", "morbidity", "incidence", "prevalence",
    # Evidence hierarchy
    "randomized controlled trial", "rct", "meta-analysis",
    "systematic review", "clinical trial", "evidence-based",
    "guideline", "recommendation", "standard of care",
    # Lab/diagnostics
    "laboratory", "biomarker", "serum level", "blood pressure",
    "hemoglobin", "creatinine", "echocardiogram", "imaging",
])

_MEDICAL_TERMS_MEDIUM: frozenset[str] = frozenset([
    "patient", "physician", "doctor", "hospital", "clinic",
    "medical", "health", "cardiovascular", "cardiac", "heart",
    "pulmonary", "renal", "kidney", "hepatic", "liver",
    "diabetes", "hypertension", "obesity", "cancer", "oncology",
    "infection", "inflammation", "antibiotic", "anticoagulant",
    "statin", "insulin", "aspirin", "warfarin",
    "prevention", "screening", "monitoring",
])

# Patterns that indicate low-quality or off-topic content
_SPAM_PATTERNS: list[re.Pattern] = [
    re.compile(r'\b(buy|purchase|order|cheap|discount|price|coupon|deal)\b', re.I),
    re.compile(r'\b(click here|learn more|sign up|subscribe now)\b', re.I),
    re.compile(r'\b(natural cure|miracle|guaranteed|100% safe|detox)\b', re.I),
    re.compile(r'\b(weight loss|diet pill|supplement|superfood)\b', re.I),
]

# Recency patterns to detect year mentions in snippets
_YEAR_PATTERN = re.compile(r'\b(20(?:2[0-9]|1[89]))\b')


# ===========================================================================
# DATA STRUCTURES
# ===========================================================================

@dataclass
class RawSearchResult:
    """
    A single raw result from DuckDuckGo before scoring and filtering.

    This is an internal model — never exposed outside this module.
    The public interface returns EvidenceItem objects only.
    """
    title:    str
    url:      str
    snippet:  str
    position: int           # Original search rank (1-indexed)
    domain:   str = ""      # Extracted from URL

    def __post_init__(self) -> None:
        self.domain = _extract_domain(self.url)

    @property
    def is_blocked(self) -> bool:
        return self.domain in _BLOCKED_DOMAINS

    @property
    def snippet_length(self) -> int:
        return len(self.snippet)


@dataclass
class ScoredResult:
    """
    A search result after all scoring dimensions have been computed.

    composite_score is the final ranking signal:
      composite_score = (trust × trust_weight) + (medical_rel × med_weight) + (position × pos_weight)
    """
    raw:                 RawSearchResult
    trust_score:         float = 0.0    # Domain authority [0.0, 1.0]
    medical_score:       float = 0.0    # Medical relevance [0.0, 1.0]
    position_score:      float = 0.0    # Inverse search rank [0.0, 1.0]
    recency_score:       float = 0.0    # Year mention bonus [0.0, 0.2]
    composite_score:     float = 0.0    # Final weighted score
    tier:                int   = 0      # Domain tier (1/2/3/0=unknown)
    organization:        str   = ""     # Human-readable source name


# ===========================================================================
# UTILITY FUNCTIONS
# ===========================================================================

def _extract_domain(url: str) -> str:
    """
    Extract the registrable domain from a URL.

    Examples:
        https://pubmed.ncbi.nlm.nih.gov/12345/ → ncbi.nlm.nih.gov
        https://www.mayoclinic.org/diseases/... → mayoclinic.org
        https://emedicine.medscape.com/article → emedicine.medscape.com
    """
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = parsed.netloc.lower()
        # Remove www. prefix
        hostname = re.sub(r'^www\.', '', hostname)
        return hostname
    except Exception:
        return ""


def _normalize_url(url: str) -> str:
    """
    Normalize URL for deduplication — strip query params, fragments, trailing slashes.
    Handles minor URL variations that point to the same page.
    """
    try:
        parsed = urllib.parse.urlparse(url)
        normalized = urllib.parse.urlunparse((
            parsed.scheme.lower(),
            parsed.netloc.lower().lstrip("www."),
            parsed.path.rstrip("/"),
            "",   # params
            "",   # query
            "",   # fragment
        ))
        return normalized
    except Exception:
        return url


def _clean_snippet(snippet: str) -> str:
    """
    Clean a DDG snippet for presentation and scoring.

    - Remove HTML entities and tags
    - Normalize whitespace
    - Strip leading/trailing ellipsis
    - Ensure sentence completeness where possible
    """
    if not snippet:
        return ""

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', snippet)
    # Decode common HTML entities
    entities = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&nbsp;": " "}
    for entity, char in entities.items():
        text = text.replace(entity, char)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Strip leading/trailing ellipsis
    text = text.strip('…').strip('...').strip()
    return text


def _contains_spam(text: str) -> bool:
    """Return True if the text matches known spam/low-quality patterns."""
    return any(pattern.search(text) for pattern in _SPAM_PATTERNS)


# ===========================================================================
# DOMAIN TRUST SCORING ENGINE
# ===========================================================================

class DomainTrustEngine:
    """
    Assigns authority scores to search result domains.

    Trust Score Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │  Tier 1 (1.00) — WHO, NIH, CDC, AHA, ESC, NEJM, JAMA  │
    │  Tier 2 (0.75) — Mayo, Cleveland Clinic, Medscape, NHS │
    │  Tier 3 (0.45) — MDPI, Frontiers, Springer, ResGate    │
    │  Unknown (0.10) — Unrecognized domain                  │
    │  Blocked (0.00) — Wikipedia, Reddit, Quora, etc.       │
    └─────────────────────────────────────────────────────────┘

    Subdomain matching: "pubmed.ncbi.nlm.nih.gov" matches "nih.gov"
    because we check both exact domain AND all parent domain suffixes.
    """

    def __init__(self) -> None:
        cfg = get_config()
        # Merge configurable trusted domains from config with our built-in lists
        config_trusted = {d: "Configured Trusted Domain" for d in cfg.web_search.trusted_domains}

        self._tier1 = {**_TIER1_DOMAINS, **config_trusted}
        self._tier2 = _TIER2_DOMAINS
        self._tier3 = _TIER3_DOMAINS
        self._blocked = _BLOCKED_DOMAINS

    def score(self, domain: str) -> tuple[float, int, str]:
        """
        Score a domain for trustworthiness.

        Args:
            domain: The registrable domain string (e.g., 'ncbi.nlm.nih.gov').

        Returns:
            Tuple of (trust_score: float, tier: int, organization: str).
            trust_score ∈ [0.0, 1.0], tier ∈ {0, 1, 2, 3}.
        """
        if not domain:
            return 0.05, 0, "Unknown"

        # Check blocked list (exact and parent domain)
        if self._is_domain_match(domain, self._blocked):
            return 0.00, 0, "Blocked Domain"

        # Tier 1 — Premier authority
        org = self._get_org_name(domain, self._tier1)
        if org:
            return 1.00, 1, org

        # Tier 2 — Reputable institutional
        org = self._get_org_name(domain, self._tier2)
        if org:
            return 0.75, 2, org

        # Tier 3 — General peer-reviewed or academic
        org = self._get_org_name(domain, self._tier3)
        if org:
            return 0.45, 3, org

        # Unknown domain — minimal trust
        return 0.10, 0, f"General Source ({domain})"

    def _is_domain_match(self, domain: str, domain_set: frozenset[str]) -> bool:
        """
        Check if domain matches any entry in domain_set,
        including subdomain matching (parent domain suffix check).
        """
        if domain in domain_set:
            return True
        # Check if any blocked domain is a suffix of the input domain
        return any(domain.endswith("." + blocked) for blocked in domain_set)

    def _get_org_name(self, domain: str, domain_dict: dict[str, str]) -> str:
        """
        Return the organization name if domain matches any key,
        including subdomain → parent matching.
        """
        # Exact match first
        if domain in domain_dict:
            return domain_dict[domain]
        # Subdomain matching: ncbi.nlm.nih.gov → check "nlm.nih.gov", "nih.gov"
        parts = domain.split(".")
        for i in range(1, len(parts) - 1):
            parent = ".".join(parts[i:])
            if parent in domain_dict:
                return domain_dict[parent]
        return ""


# ===========================================================================
# MEDICAL RELEVANCE SCORER
# ===========================================================================

class MedicalRelevanceScorer:
    """
    Scores search results for medical content relevance.

    Scoring dimensions:
    1. High-value medical term density in snippet (weighted 60%)
    2. Medium-value medical term presence in title (weighted 25%)
    3. Query term overlap with snippet (weighted 15%)

    A result scoring below the minimum threshold is filtered out
    even if it comes from a trusted domain — domain trust alone
    is not sufficient to include poor medical content.
    """

    _MIN_MEDICAL_SCORE: float = 0.05  # Very permissive gate — just require some medical relevance

    def score(self, result: RawSearchResult, query: str) -> float:
        """
        Compute medical relevance score for a search result.

        Returns:
            float in [0.0, 1.0]
        """
        text_combined = f"{result.title} {result.snippet}".lower()
        snippet_lower = result.snippet.lower()
        query_lower = query.lower()

        # 1. High-value medical terms in snippet (60% weight)
        high_hits = sum(1 for term in _MEDICAL_TERMS_HIGH if term in snippet_lower)
        high_score = min(1.0, high_hits / 5.0)  # Saturates at 5 unique high-value terms

        # 2. Medium-value medical terms in title+snippet (25% weight)
        medium_hits = sum(1 for term in _MEDICAL_TERMS_MEDIUM if term in text_combined)
        medium_score = min(1.0, medium_hits / 4.0)  # Saturates at 4

        # 3. Query term overlap with snippet (15% weight)
        query_terms = {
            t for t in re.split(r'\W+', query_lower)
            if len(t) > 3 and t not in {"what", "when", "where", "which", "with", "that", "this"}
        }
        if query_terms:
            overlap = sum(1 for term in query_terms if term in snippet_lower)
            overlap_score = min(1.0, overlap / max(len(query_terms), 1))
        else:
            overlap_score = 0.3  # Default if no meaningful query terms

        # Weighted sum
        medical_score = (high_score * 0.60) + (medium_score * 0.25) + (overlap_score * 0.15)
        return round(medical_score, 4)

    def compute_recency_bonus(self, snippet: str) -> float:
        """
        Award a small bonus for snippets that mention recent years.

        Rationale: A result mentioning "2024 guidelines" is more likely
        to contain current clinical recommendations than one with no year.
        Max bonus: +0.15 (capped to avoid over-weighting recency over authority).
        """
        years_found = _YEAR_PATTERN.findall(snippet)
        if not years_found:
            return 0.0
        most_recent = max(int(y) for y in years_found)
        current_year = 2025
        recency = max(0, most_recent - 2018) / (current_year - 2018)
        return round(min(0.15, recency * 0.15), 4)

    def passes_gate(self, score: float) -> bool:
        """Return True if the result passes the minimum medical relevance threshold."""
        return score >= self._MIN_MEDICAL_SCORE


# ===========================================================================
# WEB SEARCH TOOL — Main public interface
# ===========================================================================

class WebSearchTool:
    """
    Live medical web search using DuckDuckGo with multi-dimensional ranking.

    Architecture highlights:
    - DuckDuckGo via duckduckgo_search (no API key required)
    - Trust + Medical Relevance + Position + Recency composite scoring
    - URL deduplication (normalized URL fingerprinting)
    - Graceful network failure handling
    - Configurable retry with exponential backoff

    Public interface:
        tool = WebSearchTool()
        result = tool.query("latest ACC heart failure guidelines 2024")
        # Returns: ToolResult with ranked EvidenceItem list

        ok, msg = tool.health_check()
        # Returns: (True, "DDG available | 10 trusted domains configured")
    """

    # Composite score weights
    _W_TRUST:    float = 0.45    # Domain authority (most important)
    _W_MEDICAL:  float = 0.30    # Medical content relevance
    _W_POSITION: float = 0.15    # Search engine rank (inverse)
    _W_RECENCY:  float = 0.10    # Year recency bonus

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg         = cfg.web_search
        self._max_results = cfg.web_search.max_results
        self._timeout     = cfg.performance.web_search_timeout
        self._trust_engine = DomainTrustEngine()
        self._med_scorer   = MedicalRelevanceScorer()
        self._min_snippet_length = 60  # Minimum snippet length (chars)
        logger.info(
            "WebSearchTool: initialized — max_results={}, timeout={}s",
            self._max_results, self._timeout,
        )

    # -----------------------------------------------------------------------
    # MAIN PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def query(self, query: str) -> ToolResult:
        """
        Execute a live web search for medical information.

        Full pipeline:
        1. Augment query with medical context terms
        2. Search DuckDuckGo
        3. Clean and filter raw results
        4. Score each result (trust + medical + position + recency)
        5. Deduplicate by normalized URL
        6. Sort by composite score
        7. Convert top results to EvidenceItem objects
        8. Return ToolResult

        Args:
            query: The (rewritten) medical query from the router.

        Returns:
            ToolResult with ranked EvidenceItem list.
        """
        start_time = time.perf_counter()
        logger.info("WebSearchTool: searching — {!r}", query[:80])

        try:
            # Step 1: Build augmented query
            augmented_query = self._augment_query(query)
            logger.debug("WebSearchTool: augmented query → {!r}", augmented_query)

            # Step 2: Fetch raw DDG results
            raw_results = self._search_ddg(augmented_query)
            raw_count = len(raw_results)
            logger.debug("WebSearchTool: DDG returned {} raw results", raw_count)

            if not raw_results:
                latency_ms = (time.perf_counter() - start_time) * 1000
                return ToolResult(
                    tool_name=ToolName.WEB_SEARCH,
                    success=True,
                    evidence_items=[],
                    latency_ms=latency_ms,
                    query_used=query,
                    raw_count=0,
                    metadata={"reason": "no_ddg_results", "augmented_query": augmented_query},
                )

            # Step 3: Clean, filter, and score
            scored_results = self._process_results(raw_results, query)

            # Step 4: Deduplicate
            deduplicated = self._deduplicate(scored_results)

            # Step 5: Sort by composite score
            deduplicated.sort(key=lambda r: r.composite_score, reverse=True)

            # Step 6: Cap at max_results
            final_results = deduplicated[: self._max_results]

            # Step 7: Convert to EvidenceItem
            evidence_items = [
                self._scored_to_evidence(result, rank + 1)
                for rank, result in enumerate(final_results)
            ]

            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                "WebSearchTool: {} raw → {} after filter/dedup → {} final in {:.0f}ms",
                raw_count, len(deduplicated), len(evidence_items), latency_ms,
            )

            return ToolResult(
                tool_name=ToolName.WEB_SEARCH,
                success=True,
                evidence_items=evidence_items,
                latency_ms=latency_ms,
                query_used=query,
                raw_count=raw_count,
                metadata={
                    "augmented_query":      augmented_query,
                    "after_filter":         len(scored_results),
                    "after_dedup":          len(deduplicated),
                    "tier1_results":        sum(1 for r in final_results if r.tier == 1),
                    "tier2_results":        sum(1 for r in final_results if r.tier == 2),
                    "trusted_domain_count": len(self._cfg.trusted_domains),
                },
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.error("WebSearchTool: query failed: {} — query: {!r}", exc, query[:80])
            return ToolResult(
                tool_name=ToolName.WEB_SEARCH,
                success=False,
                evidence_items=[],
                error_message=str(exc),
                error_type=type(exc).__name__,
                latency_ms=latency_ms,
                query_used=query,
            )

    # -----------------------------------------------------------------------
    # DDG SEARCH — with retry and backoff
    # -----------------------------------------------------------------------

    def _search_ddg(self, query: str) -> list[RawSearchResult]:
        """
        Call DuckDuckGo search with retry/backoff on transient failures.

        Uses duckduckgo_search (DDGS) — no API key required.
        Fetches more results than needed (fetch_count) to allow for filtering.

        Returns:
            List of RawSearchResult objects (may be empty on failure).
        """
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            raise ImportError(
                "duckduckgo-search is not installed. Run: pip install duckduckgo-search"
            )

        fetch_count = min(self._max_results * 3, 20)  # Over-fetch for filtering buffer
        max_retries = 3
        backoff_seconds = 2.0

        for attempt in range(1, max_retries + 1):
            try:
                with DDGS(timeout=self._timeout) as ddgs:
                    results = list(ddgs.text(
                        keywords=query,
                        region="wt-wt",      # Worldwide English
                        safesearch="moderate",
                        max_results=fetch_count,
                    ))

                raw_results = []
                for pos, r in enumerate(results, start=1):
                    title   = r.get("title", "").strip()
                    url     = r.get("href", r.get("url", "")).strip()
                    snippet = r.get("body", r.get("snippet", "")).strip()

                    if url and (title or snippet):
                        raw_results.append(RawSearchResult(
                            title=title,
                            url=url,
                            snippet=snippet,
                            position=pos,
                        ))

                logger.debug(
                    "WebSearchTool: DDG attempt {}/{} — {} results",
                    attempt, max_retries, len(raw_results),
                )
                return raw_results

            except Exception as exc:
                logger.warning(
                    "WebSearchTool: DDG attempt {}/{} failed: {}",
                    attempt, max_retries, exc,
                )
                if attempt < max_retries:
                    sleep_time = backoff_seconds * attempt
                    logger.debug("WebSearchTool: backing off {:.1f}s", sleep_time)
                    time.sleep(sleep_time)

        logger.error("WebSearchTool: all {} DDG attempts failed", max_retries)
        return []

    # -----------------------------------------------------------------------
    # QUERY AUGMENTATION
    # -----------------------------------------------------------------------

    def _augment_query(self, query: str) -> str:
        """
        Optionally augment the search query with medical context terms.

        Augmentation strategy:
        - If query already contains medical keywords → leave it unchanged
        - If query lacks medical context (e.g., "warfarin" alone) → add "clinical guidelines"
        - Always ensure the query doesn't become too long for DDG

        This prevents the search engine from returning general/commercial results
        for queries that are clearly medical in context.
        """
        query = query.strip()
        query_lower = query.lower()

        # Check if query already has strong medical signals
        has_medical_context = any(
            kw in query_lower
            for kw in {"guideline", "treatment", "clinical", "management", "therapy",
                       "medication", "drug", "diagnosis", "evidence", "review"}
        )

        if not has_medical_context and len(query.split()) <= 4:
            # Short query with no clinical context — add medical framing
            augmented = f"{query} clinical guidelines treatment evidence"
            if len(augmented) < 200:
                return augmented

        return query

    # -----------------------------------------------------------------------
    # RESULT PROCESSING PIPELINE
    # -----------------------------------------------------------------------

    def _process_results(
        self,
        raw_results: list[RawSearchResult],
        query: str,
    ) -> list[ScoredResult]:
        """
        Apply all filtering and scoring stages to raw DDG results.

        Filtering stages (in order):
        1. Blocked domain check
        2. Minimum snippet length check
        3. Spam content check
        4. Medical relevance gate

        Scoring stages (all remaining results):
        1. Domain trust score
        2. Medical relevance score
        3. Position score (inverse rank)
        4. Recency bonus

        Args:
            raw_results: Unfiltered DDG results.
            query: Original query for relevance scoring.

        Returns:
            List of ScoredResult objects that passed all filters.
        """
        scored: list[ScoredResult] = []
        total = len(raw_results)

        for result in raw_results:
            # --- Filtering Stage ---

            # 1. Blocked domain
            if result.is_blocked:
                logger.debug("WebSearchTool: blocked domain — {}", result.domain)
                continue

            # 2. Missing domain
            if not result.domain:
                continue

            # 3. Minimum snippet length
            cleaned_snippet = _clean_snippet(result.snippet)
            if len(cleaned_snippet) < self._min_snippet_length:
                logger.debug(
                    "WebSearchTool: snippet too short ({} chars) — {}",
                    len(cleaned_snippet), result.url[:50],
                )
                continue
            result.snippet = cleaned_snippet  # Use cleaned version henceforth

            # 4. Spam content filter
            if _contains_spam(f"{result.title} {result.snippet}"):
                logger.debug("WebSearchTool: spam filter hit — {}", result.url[:50])
                continue

            # --- Scoring Stage ---

            # Domain trust
            trust_score, tier, org = self._trust_engine.score(result.domain)

            # Medical relevance
            medical_score = self._med_scorer.score(result, query)

            # Medical relevance gate (minimal threshold)
            if not self._med_scorer.passes_gate(medical_score):
                logger.debug(
                    "WebSearchTool: medical gate FAIL (score={:.3f}) — {}",
                    medical_score, result.url[:50],
                )
                continue

            # Position score: rank 1 = 1.0, rank 10 = 0.1
            position_score = max(0.0, 1.0 - (result.position - 1) * 0.1)

            # Recency bonus
            recency_score = self._med_scorer.compute_recency_bonus(result.snippet)

            # Composite score
            composite = (
                trust_score    * self._W_TRUST
                + medical_score  * self._W_MEDICAL
                + position_score * self._W_POSITION
                + recency_score  * self._W_RECENCY
            )

            scored.append(ScoredResult(
                raw=result,
                trust_score=round(trust_score, 4),
                medical_score=round(medical_score, 4),
                position_score=round(position_score, 4),
                recency_score=round(recency_score, 4),
                composite_score=round(composite, 4),
                tier=tier,
                organization=org,
            ))

        logger.debug(
            "WebSearchTool: {}/{} results passed all filters",
            len(scored), total,
        )
        return scored

    # -----------------------------------------------------------------------
    # DEDUPLICATION
    # -----------------------------------------------------------------------

    def _deduplicate(self, results: list[ScoredResult]) -> list[ScoredResult]:
        """
        Remove duplicate URLs using normalized URL fingerprinting.

        Two URLs are duplicates if their normalized form (no scheme variation,
        no trailing slash, no query params) produces the same SHA-256 hash.

        Preserves the first (highest-scored) result from each duplicate group.

        Args:
            results: ScoredResult list (already filtered, not yet sorted).

        Returns:
            Deduplicated list.
        """
        seen_url_hashes: set[str] = set()
        seen_domains_titles: set[str] = set()
        unique: list[ScoredResult] = []

        for result in results:
            # URL deduplication
            normalized = _normalize_url(result.raw.url)
            url_hash = hashlib.sha256(normalized.encode()).hexdigest()[:20]

            # Title + domain deduplication (catches mirrors and reposts)
            title_domain_key = f"{result.raw.domain}::{result.raw.title[:60].lower().strip()}"

            if url_hash in seen_url_hashes or title_domain_key in seen_domains_titles:
                logger.debug(
                    "WebSearchTool: dedup — skipping {} ({})",
                    result.raw.url[:50], result.raw.domain,
                )
                continue

            seen_url_hashes.add(url_hash)
            seen_domains_titles.add(title_domain_key)
            unique.append(result)

        return unique

    # -----------------------------------------------------------------------
    # EVIDENCE ITEM CONVERSION
    # -----------------------------------------------------------------------

    def _scored_to_evidence(
        self,
        result: ScoredResult,
        final_rank: int,
    ) -> EvidenceItem:
        """
        Convert a ScoredResult to an EvidenceItem for the agent pipeline.

        Evidence content format:
          [TITLE] {title}
          [SOURCE] {organization} ({domain})
          [URL] {url}
          [CONTENT] {snippet}

        This structured format makes it easy for the LLM generator to:
        1. Extract the source name for citation
        2. Identify the URL for attribution
        3. Read the content without parsing noise

        Args:
            result: A fully scored and filtered ScoredResult.
            final_rank: The final position in the output list (1-indexed).

        Returns:
            EvidenceItem with all fields populated.
        """
        raw = result.raw
        content = (
            f"[TITLE] {raw.title}\n"
            f"[SOURCE] {result.organization} ({raw.domain})\n"
            f"[URL] {raw.url}\n"
            f"[CONTENT] {raw.snippet}"
        )

        # Source display for citation: "Mayo Clinic — mayoclinic.org"
        source_display = f"{result.organization} — {raw.url}"

        return EvidenceItem(
            content=content,
            source=source_display,
            tool_name=ToolName.WEB_SEARCH,
            relevance_score=result.composite_score,
            chunk_id=hashlib.sha256(raw.url.encode()).hexdigest()[:32],
            metadata={
                "url":            raw.url,
                "domain":         raw.domain,
                "organization":   result.organization,
                "domain_tier":    result.tier,
                "trust_score":    result.trust_score,
                "medical_score":  result.medical_score,
                "position_score": result.position_score,
                "recency_score":  result.recency_score,
                "composite_score": result.composite_score,
                "original_rank":  raw.position,
                "final_rank":     final_rank,
                "title":          raw.title,
            },
        )

    # -----------------------------------------------------------------------
    # HEALTH CHECKS
    # -----------------------------------------------------------------------

    def health_check(self) -> tuple[bool, str]:
        """
        Verify DuckDuckGo availability and trusted domain configuration.

        Performs a lightweight connectivity test with retries and backoff.
        
        Returns:
            (is_healthy: bool, detail_message: str)
        """
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return False, "duckduckgo-search package not installed"

        max_retries = 3
        backoff = 2.0
        last_exc = None
        
        for attempt in range(1, max_retries + 1):
            try:
                with DDGS(timeout=10) as ddgs:
                    results = list(ddgs.text(
                        keywords="WHO clinical guidelines 2024",
                        max_results=2,
                    ))
                
                n_trusted = len(self._cfg.trusted_domains)
                if results:
                    return True, f"DDG available ({len(results)} test results) | {n_trusted} trusted domains configured"
                else:
                    # Reachable but no results — could be temporary or specific to query
                    if attempt < max_retries:
                        time.sleep(backoff * attempt)
                        continue
                    return True, f"DDG reachable but returned 0 results | {n_trusted} trusted domains configured"
                    
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(backoff * attempt)
                    continue
        
        return False, f"DDG unreachable after {max_retries} attempts: {last_exc}"

    def get_trusted_domain_summary(self) -> dict[str, Any]:
        """
        Return a summary of trusted domain configuration for the UI sidebar.
        """
        return {
            "tier1_count":       len(_TIER1_DOMAINS),
            "tier2_count":       len(_TIER2_DOMAINS),
            "tier3_count":       len(_TIER3_DOMAINS),
            "blocked_count":     len(_BLOCKED_DOMAINS),
            "config_domains":    list(self._cfg.trusted_domains),
            "trust_weights":     {
                "trust":    self._W_TRUST,
                "medical":  self._W_MEDICAL,
                "position": self._W_POSITION,
                "recency":  self._W_RECENCY,
            },
        }

    def check_domain_trust(self, url_or_domain: str) -> dict[str, Any]:
        """
        Inspect the trust score for a specific domain or URL.
        Useful for debugging and transparency in the UI.

        Args:
            url_or_domain: A full URL or just a domain name.

        Returns:
            Dict with trust_score, tier, organization, is_blocked.
        """
        if url_or_domain.startswith("http"):
            domain = _extract_domain(url_or_domain)
        else:
            domain = url_or_domain.lower().lstrip("www.")

        trust_score, tier, org = self._trust_engine.score(domain)
        return {
            "domain":      domain,
            "trust_score": trust_score,
            "tier":        tier,
            "organization": org,
            "is_blocked":  trust_score == 0.0,
        }


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_web_search_instance: WebSearchTool | None = None


def get_web_search_tool() -> WebSearchTool:
    """
    Return the module-level WebSearchTool singleton.
    Constructs the tool on first call (lightweight — no network calls).
    """
    global _web_search_instance
    if _web_search_instance is None:
        _web_search_instance = WebSearchTool()
    return _web_search_instance


# ===========================================================================
# STANDALONE EXECUTION — full pipeline test
# ===========================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("MediGuard AI — Web Search Tool Standalone Test")
    print("=" * 65)

    tool = WebSearchTool()

    # 1. Trust engine spot-checks
    print("\n🔍 Domain Trust Scoring Tests:")
    test_domains = [
        "https://pubmed.ncbi.nlm.nih.gov/12345/",
        "https://www.mayoclinic.org/diseases/heart-failure/",
        "https://www.nejm.org/doi/full/10.1056/example",
        "https://www.webmd.com/heart-disease/",
        "https://reddit.com/r/medicine/",
        "https://www.mercola.com/miracle-cure/",
        "https://escardio.org/guidelines/",
        "https://www.ncbi.nlm.nih.gov/pmc/articles/",
    ]
    for url in test_domains:
        result = tool.check_domain_trust(url)
        tier_label = {1: "🥇 Tier 1", 2: "🥈 Tier 2", 3: "🥉 Tier 3", 0: "⚪ Unknown/Blocked"}.get(result["tier"], "?")
        blocked = " 🚫 BLOCKED" if result["is_blocked"] else ""
        print(
            f"   {tier_label} | Score: {result['trust_score']:.2f} | "
            f"{result['organization']}{blocked}"
        )
        print(f"   └─ Domain: {result['domain']}")

    # 2. Trusted domain summary
    print("\n📊 Trusted Domain Configuration:")
    summary = tool.get_trusted_domain_summary()
    print(f"   Tier 1 domains: {summary['tier1_count']}")
    print(f"   Tier 2 domains: {summary['tier2_count']}")
    print(f"   Tier 3 domains: {summary['tier3_count']}")
    print(f"   Blocked domains: {summary['blocked_count']}")
    print(f"   Score weights: Trust={summary['trust_weights']['trust']:.0%} | "
          f"Medical={summary['trust_weights']['medical']:.0%} | "
          f"Position={summary['trust_weights']['position']:.0%} | "
          f"Recency={summary['trust_weights']['recency']:.0%}")

    # 3. Health check
    print("\n🏥 Health Check:")
    ok, msg = tool.health_check()
    status = "✅" if ok else "❌"
    print(f"   {status} {msg}")

    if not ok:
        print("\n⚠️  Network unavailable. Skipping live query tests.")
        exit(0)

    # 4. Live search queries
    test_queries = [
        ("Heart failure guidelines", "ESC ACC heart failure HFrEF guidelines 2024 management"),
        ("Drug interaction query", "warfarin aspirin interaction bleeding risk management guidelines"),
        ("Diabetes treatment", "type 2 diabetes mellitus metformin first line therapy ADA guidelines"),
        ("Hypertension query", "hypertension treatment ACE inhibitor first line WHO CDC guidelines"),
    ]

    print("\n🔍 Live Search Query Tests:")
    for test_name, query in test_queries:
        result = tool.query(query)
        status_icon = "✅" if result.success else "❌"
        print(f"\n   {status_icon} {test_name}")
        print(f"   Query: {query[:65]}...")
        print(f"   Raw DDG results: {result.metadata.get('raw_count', result.raw_count)}")
        print(f"   After filter: {result.metadata.get('after_filter', '?')}")
        print(f"   Final evidence: {result.evidence_count} items | Latency: {result.latency_ms:.0f}ms")
        print(f"   Tier 1 sources: {result.metadata.get('tier1_results', '?')}")
        if result.evidence_items:
            top = result.evidence_items[0]
            print(f"   Top result:")
            print(f"     Score: {top.relevance_score:.3f}")
            print(f"     Source: {top.metadata.get('organization', 'Unknown')} "
                  f"(Trust={top.metadata.get('trust_score', 0):.2f}, "
                  f"Medical={top.metadata.get('medical_score', 0):.2f})")
            print(f"     URL: {top.metadata.get('url', 'N/A')[:65]}")
            print(f"     Snippet: {top.snippet[:100]}...")

    print("\n" + "=" * 65)
    print("✅ Web Search Tool standalone test complete")
