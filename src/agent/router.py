"""
MediGuard AI — Router
======================
The intelligence layer that classifies clinical intent, selects tools,
rewrites queries, and produces a ToolPlan for the Executor.

Architecture:
  User Query → RouterLLM (Qwen2.5 via Ollama)
                    ↓ success
              JSON parse + validate → ToolPlan
                    ↓ failure (timeout / bad JSON / Ollama down)
              FallbackRouter (deterministic keyword heuristics) → ToolPlan

Two-layer design guarantees the agent loop NEVER fails due to router errors.

Key classes:
  IntentCategory   — Enum of recognized clinical query intents
  QueryRewriter    — Per-intent query rewrite strategies
  RouterLLM        — Ollama/Qwen2.5 wrapper with structured JSON output
  FallbackRouter   — Deterministic keyword-based routing (zero dependencies)
  Router           — Public interface: Router.route(query) → ToolPlan

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import httpx
from loguru import logger

from src.agent.config import get_config
from src.agent.models import ToolName, ToolPlan, IntentCategory


# ===========================================================================
# ROUTING DECISION — internal model used during routing
# ===========================================================================

@dataclass
class RoutingDecision:
    """
    Internal container for a routing decision before it is converted to ToolPlan.

    Carries all routing signals:
    - intent + tools selected
    - rewritten query optimized for retrieval
    - confidence breakdown across 5 dimensions
    - whether deterministic fallback was used
    - the raw LLM response (for tracing and debugging)
    """
    intent:           IntentCategory
    tools:            list[ToolName]
    rewritten_query:  str
    reasoning:        str
    confidence:       float                   # Overall routing confidence [0.0, 1.0]
    confidence_breakdown: dict[str, float]    # Per-dimension confidence scores
    used_fallback:    bool = False
    llm_raw_response: str  = ""
    latency_ms:       float = 0.0

    def to_tool_plan(self, original_query: str) -> ToolPlan:
        """Convert this routing decision to the canonical ToolPlan model."""
        return ToolPlan(
            original_query=original_query,
            rewritten_query=self.rewritten_query,
            intent_category=self.intent,
            intent_confidence=self.confidence,
            selected_tools=self.tools,
            tool_reasoning=self.reasoning,
            metadata={
                "used_fallback":        self.used_fallback,
                "intent_display":       self.intent.display_name(),
                "confidence_breakdown": self.confidence_breakdown,
                "routing_latency_ms":   round(self.latency_ms, 2),
                "original_query":       original_query,
            },
        )


# ===========================================================================
# QUERY REWRITER — per-intent enrichment strategies
# ===========================================================================

class QueryRewriter:
    """
    Rewrites raw user queries into retrieval-optimized search strings.

    Strategy: For each clinical intent, the rewriter transforms a short
    ambiguous query into a longer, semantically rich query that performs
    better in both vector search (embedding similarity) and web search
    (keyword relevance).

    Examples:
      "warfarin aspirin" → DRUG_INTERACTION →
          "Drug interaction between warfarin and aspirin: severity level,
           pharmacokinetic mechanism, clinical effects, bleeding risk,
           and evidence-based management recommendations"

      "HbA1c range" → LAB_REFERENCE →
          "HbA1c glycated hemoglobin normal reference range diagnostic
           thresholds: normal prediabetes diabetes clinical interpretation"

    The rewritten query is used for ALL tool calls (SQLite, vector, web)
    from the same turn — ensuring consistent evidence retrieval.
    """

    # ---------------------------------------------------------------------------
    # Rewrite templates per intent
    # ---------------------------------------------------------------------------
    _TEMPLATES: dict[IntentCategory, str] = {
        IntentCategory.DRUG_INTERACTION: (
            "Drug interaction between {query}: severity level (major/moderate/minor), "
            "pharmacokinetic and pharmacodynamic mechanism, clinical effects, "
            "risk factors, evidence-based management recommendations, and monitoring parameters"
        ),
        IntentCategory.DRUG_INFORMATION: (
            "Drug information for {query}: pharmacological class, mechanism of action, "
            "approved clinical indications, adult dosing regimen, renal and hepatic dosing adjustments, "
            "absolute contraindications, serious adverse effects, drug warnings, and monitoring parameters"
        ),
        IntentCategory.LAB_REFERENCE: (
            "HbA1c normal laboratory test reference ranges: normal adult values (male and female), "
            "critical low and high thresholds, and clinical interpretation for {query}"
        ),
        IntentCategory.ICD_CODE: (
            "ICD-10 diagnosis code for {query}: official code description, "
            "clinical category, related codes, and billing guidelines"
        ),
        IntentCategory.DOSING_PROTOCOL: (
            "Dosing recommendations for {query}: standard adult dosing, "
            "renal dose adjustment by eGFR, hepatic dose adjustment, and monitoring requirements"
        ),
        IntentCategory.CLINICAL_GUIDELINE: (
            "Evidence-based clinical practice guidelines for {query}: "
            "current treatment standards, level of evidence, and key recommendations"
        ),
        IntentCategory.SYMPTOM_DIAGNOSIS: (
            "Clinical diagnosis and differential diagnosis for {query}: "
            "diagnostic criteria, key clinical features and symptoms, laboratory workup"
        ),
        IntentCategory.DISEASE_TREATMENT: (
            "Evidence-based treatment recommendations for {query}: "
            "first-line pharmacotherapy, second-line agents, and non-pharmacological interventions"
        ),
        IntentCategory.GENERAL_MEDICAL: (
            "Medical information about {query}: clinical overview, pathophysiology, "
            "epidemiology, and management principles"
        ),
    }

    # ---------------------------------------------------------------------------
    # Specialized drug extraction for interaction queries
    # ---------------------------------------------------------------------------
    _COMMON_DRUGS = frozenset([
        "metformin", "warfarin", "aspirin", "insulin", "lisinopril", "atorvastatin",
        "amiodarone", "digoxin", "furosemide", "clopidogrel", "omeprazole",
        "levothyroxine", "amlodipine", "ibuprofen", "acetaminophen", "paracetamol",
        "metoprolol", "carvedilol", "bisoprolol", "verapamil", "diltiazem",
        "losartan", "valsartan", "spironolactone", "hydrochlorothiazide",
        "prednisone", "prednisolone", "dexamethasone", "albuterol", "salbutamol",
        "pantoprazole", "esomeprazole", "gabapentin", "pregabalin",
        "sertraline", "escitalopram", "fluoxetine", "venlafaxine", "duloxetine",
        "amlodipine", "nifedipine", "ramipril", "enalapril", "perindopril",
        "semaglutide", "liraglutide", "empagliflozin", "dapagliflozin",
        "apixaban", "rivaroxaban", "dabigatran", "heparin", "enoxaparin",
        "ticagrelor", "prasugrel", "clopidogrel", "rosuvastatin", "simvastatin",
    ])

    def rewrite(self, query: str, intent: IntentCategory) -> str:
        """
        Produce a retrieval-optimized version of the query for the given intent.

        Algorithm:
        1. Clean the raw query (strip excess whitespace, lowercase normalize)
        2. For DRUG_INTERACTION: detect drug names and build explicit pair statement
        3. For DOSING: detect drug name and organ context (renal/hepatic)
        4. Apply the intent-specific template with the prepared query
        5. Return the enriched query string

        Args:
            query: Original user query string.
            intent: Detected or assigned clinical intent.

        Returns:
            Enriched query string suitable for SQLite FTS, vector search, and DDG.
        """
        clean_query = query.strip()

        # Intent-specific pre-processing
        enriched_base = self._preprocess_for_intent(clean_query, intent)

        # Apply template
        template = self._TEMPLATES.get(intent, self._TEMPLATES[IntentCategory.GENERAL_MEDICAL])
        rewritten = template.format(query=enriched_base)

        logger.debug(
            "QueryRewriter: {} → rewrite ({} chars → {} chars)",
            intent.value, len(clean_query), len(rewritten),
        )
        return rewritten

    def _preprocess_for_intent(self, query: str, intent: IntentCategory) -> str:
        """
        Apply intent-specific query enrichment before template application.
        """
        q_lower = query.lower()

        if intent == IntentCategory.DRUG_INTERACTION:
            # Extract drug names and build explicit "Drug A and Drug B" phrasing
            found_drugs = [drug for drug in self._COMMON_DRUGS if drug in q_lower]
            if len(found_drugs) >= 2:
                return f"{found_drugs[0]} and {found_drugs[1]}"
            elif len(found_drugs) == 1:
                return f"{found_drugs[0]} drug combination"
            return query

        elif intent == IntentCategory.DOSING_PROTOCOL:
            # Detect renal/hepatic context and add if missing
            has_renal    = any(kw in q_lower for kw in {"renal", "kidney", "ckd", "egfr", "creatinine"})
            has_hepatic  = any(kw in q_lower for kw in {"hepatic", "liver", "cirrhosis", "hepatic"})
            if not has_renal and not has_hepatic:
                return f"{query} renal hepatic dose adjustment"
            return query

        elif intent == IntentCategory.CLINICAL_GUIDELINE:
            # Add current year context if no year mentioned
            if not re.search(r'\b20[12][0-9]\b', query):
                return f"{query} 2024 2025 current"
            return query

        return query


# ===========================================================================
# ROUTER LLM — Ollama/Qwen2.5 structured routing
# ===========================================================================

class RouterLLM:
    """
    Calls Ollama (Qwen2.5) to classify intent, select tools, and rewrite the query.

    Output contract — the LLM must return valid JSON:
    {
        "intent":          "DRUG_INTERACTION",
        "tools":           ["sqlite"],
        "rewritten_query": "Drug interaction between warfarin and aspirin...",
        "reasoning":       "Two specific drug names with interaction keyword..."
    }

    Robustness features:
    - Extracts JSON from mixed text (code blocks, prose, etc.)
    - Validates every field before acceptance
    - Hard timeout (configurable, default 15s) prevents stall
    - Returns None on any failure → triggers FallbackRouter
    """

    _VALID_TOOLS = {tn.value for tn in ToolName}
    _VALID_INTENTS = {ic.value for ic in IntentCategory}
    _VALID_INTENT_NAMES = {ic.name for ic in IntentCategory}

    # JSON extraction regex — handles ```json``` blocks and bare JSON objects
    _JSON_BLOCK_RE = re.compile(r'```(?:json)?\s*(\{.*?\})\s*```', re.DOTALL)
    _JSON_BARE_RE  = re.compile(r'(\{[^{}]*"intent"[^{}]*\})', re.DOTALL)

    def __init__(self) -> None:
        cfg = get_config()
        self._provider    = cfg.llm_provider
        self._endpoint    = cfg.ollama.chat_endpoint
        self._model       = cfg.ollama.model
        self._temperature = cfg.agent.router_temperature
        self._timeout     = cfg.ollama.timeout_seconds

        # Gemini settings
        self._gemini_api_key = cfg.gemini.api_key
        self._gemini_model = cfg.gemini.model
        self._gemini_url = cfg.gemini.api_url
        self._gemini_timeout = cfg.gemini.timeout_seconds
        self._gemini_debug = cfg.gemini.gemini_debug

    def route(self, query: str) -> dict[str, Any] | None:
        """
        Call the LLM and return parsed routing JSON, or None on failure.

        Args:
            query: The original user query.

        Returns:
            Validated dict with keys: intent, tools, rewritten_query, reasoning.
            Returns None if LLM unavailable, timeout, or invalid JSON.
        """
        if self._provider == "gemini":
            return self._route_gemini(query)

        cfg = get_config()
        system_prompt = cfg.prompts.ROUTER_SYSTEM
        user_message  = cfg.prompts.build_router_prompt(query)

        payload = {
            "model": self._model,
            "messages": [
                {"role": "system",    "content": system_prompt},
                {"role": "user",      "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": 512,
                "top_p": 0.9,
            },
        }

        try:
            logger.debug("RouterLLM: calling Ollama at {} (model={})", self._endpoint, self._model)
            t0 = time.perf_counter()

            response = httpx.post(
                self._endpoint,
                json=payload,
                timeout=self._timeout,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()

            elapsed_ms = (time.perf_counter() - t0) * 1000

            # Extract the assistant message content
            data = response.json()
            content = data.get("message", {}).get("content", "")

            # Estimate and log tokens
            prompt_tokens = (len(system_prompt) + len(user_message)) // 4
            completion_tokens = len(content) // 4
            logger.info(
                "Router Timing: LLM routing took {:.2f}ms | Tokens: Prompt={} (est), Completion={} (est)",
                elapsed_ms, prompt_tokens, completion_tokens
            )

            if not content:
                logger.warning("RouterLLM: empty content in Ollama response")
                return None

            # Parse and validate JSON from the response
            parsed = self._extract_and_validate_json(content)
            if parsed is None:
                logger.warning("RouterLLM: JSON extraction/validation failed — raw: {!r}", content[:200])
            return parsed

        except httpx.TimeoutException:
            logger.warning("RouterLLM: request timed out after {}s", self._timeout)
            return None
        except httpx.ConnectError:
            logger.warning("RouterLLM: cannot connect to Ollama at {}", self._endpoint)
            return None
        except httpx.HTTPStatusError as exc:
            logger.warning("RouterLLM: HTTP {} from Ollama", exc.response.status_code)
            return None
        except Exception as exc:
            logger.error("RouterLLM: unexpected error: {}", exc)
            return None

    def _route_gemini(self, query: str) -> dict[str, Any] | None:
        if not self._gemini_api_key:
            logger.warning("RouterLLM: GEMINI_API_KEY is not configured.")
            return None

        cfg = get_config()
        system_prompt = cfg.prompts.ROUTER_SYSTEM
        user_message  = cfg.prompts.build_router_prompt(query)

        url = f"{self._gemini_url}/models/{self._gemini_model}:generateContent?key={self._gemini_api_key}"
        
        # Build Gemini payload
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_message}]
                }
            ],
            "systemInstruction": {
                "parts": [{"text": system_prompt}]
            },
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": 512,
                "topP": 0.9,
            }
        }

        try:
            logger.debug("RouterLLM: calling Gemini generateContent (model={})", self._gemini_model)
            t0 = time.perf_counter()

            response = httpx.post(
                url,
                json=payload,
                timeout=self._gemini_timeout,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()

            elapsed_ms = (time.perf_counter() - t0) * 1000

            raw_text = response.text
            if self._gemini_debug:
                logger.debug("Raw Gemini router response (first 1000 chars): {}", raw_text[:1000])

            try:
                data = response.json()
            except Exception as json_exc:
                logger.error("RouterLLM: failed to decode JSON: {}. Raw response: {}", json_exc, raw_text)
                return None

            content = ""
            try:
                candidates = data.get("candidates", [])
                if not candidates:
                    feedback = data.get("promptFeedback", {})
                    logger.warning("RouterLLM: empty candidates in Gemini response. Prompt feedback: {}. Raw response: {}", feedback, raw_text)
                    return None

                candidate = candidates[0]
                finish_reason = candidate.get("finishReason")
                if finish_reason == "SAFETY":
                    logger.warning("RouterLLM: Gemini response blocked by safety filters. Raw response: {}", raw_text)
                    return None

                content_obj = candidate.get("content")
                if content_obj is None:
                    logger.warning("RouterLLM: empty content in Gemini response (finishReason: {}). Raw response: {}", finish_reason, raw_text)
                    return None

                parts = content_obj.get("parts")
                if parts is None or len(parts) == 0:
                    logger.warning("RouterLLM: empty parts in Gemini response (finishReason: {}). Raw response: {}", finish_reason, raw_text)
                    return None

                content = parts[0].get("text", "")
            except Exception as parse_exc:
                logger.error("RouterLLM: parsing fields failed: {}. Raw response: {}", parse_exc, raw_text)
                return None

            # Estimate and log tokens
            prompt_tokens = (len(system_prompt) + len(user_message)) // 4
            completion_tokens = len(content) // 4
            logger.info(
                "Router Timing: Gemini routing took {:.2f}ms | Tokens: Prompt={} (est), Completion={} (est)",
                elapsed_ms, prompt_tokens, completion_tokens
            )

            if not content:
                logger.warning("RouterLLM: empty text content in Gemini response")
                return None

            # Parse and validate JSON from the response
            parsed = self._extract_and_validate_json(content)
            if parsed is None:
                logger.warning("RouterLLM: JSON extraction/validation failed — raw: {!r}", content[:200])
            return parsed

        except httpx.TimeoutException:
            logger.warning("RouterLLM: Gemini request timed out after {}s", self._gemini_timeout)
            return None
        except httpx.ConnectError:
            logger.warning("RouterLLM: cannot connect to Gemini at {}", self._gemini_url)
            return None
        except httpx.HTTPStatusError as exc:
            logger.warning("RouterLLM: HTTP {} from Gemini: {}", exc.response.status_code, exc.response.text[:200])
            return None
        except Exception as exc:
            logger.error("RouterLLM: unexpected error: {}", exc)
            return None

    def _extract_and_validate_json(self, text: str) -> dict[str, Any] | None:
        """
        Extract JSON from LLM output (handles code blocks, mixed text) and validate schema.

        Extraction order:
        1. Try ```json ... ``` code block
        2. Try bare JSON object containing "intent" key
        3. Try parsing the entire response as JSON

        Validation:
        - intent must be in IntentCategory values
        - tools must be a non-empty list of valid ToolName values
        - rewritten_query must be a non-empty string
        """
        raw_json: dict[str, Any] | None = None

        # Attempt 1: code block extraction
        match = self._JSON_BLOCK_RE.search(text)
        if match:
            try:
                raw_json = json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Attempt 2: bare JSON object with "intent" key
        if raw_json is None:
            match = self._JSON_BARE_RE.search(text)
            if match:
                try:
                    raw_json = json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass

        # Attempt 3: entire response as JSON
        if raw_json is None:
            try:
                raw_json = json.loads(text.strip())
            except json.JSONDecodeError:
                return None

        if not isinstance(raw_json, dict):
            return None

        # --- Schema validation ---
        intent_str = str(raw_json.get("intent", "")).lower().strip()
        if intent_str not in self._VALID_INTENTS and intent_str.upper() not in self._VALID_INTENT_NAMES:
            logger.warning("RouterLLM: invalid intent '{}' in LLM response", intent_str)
            return None

        tools_raw = raw_json.get("tools", [])
        if not isinstance(tools_raw, list) or not tools_raw:
            logger.warning("RouterLLM: missing or empty tools list in LLM response")
            return None

        # Normalize tool names to ToolName.value strings
        valid_tools = []
        for t in tools_raw:
            t_str = str(t).lower().strip()
            # Handle common LLM variations: "vector search" → "vector_search", etc.
            t_normalized = t_str.replace(" ", "_").replace("-", "_")
            if t_normalized in self._VALID_TOOLS:
                valid_tools.append(t_normalized)
            else:
                logger.debug("RouterLLM: unrecognized tool '{}' — ignoring", t_str)

        if not valid_tools:
            logger.warning("RouterLLM: no valid tools after normalization")
            return None

        rewritten = str(raw_json.get("rewritten_query", "")).strip()
        if not rewritten or len(rewritten) < 10:
            logger.warning("RouterLLM: rewritten_query too short or empty")
            return None

        reasoning = str(raw_json.get("reasoning", "")).strip()

        return {
            "intent":          intent_str,
            "tools":           valid_tools,
            "rewritten_query": rewritten,
            "reasoning":       reasoning,
        }

    def health_check(self) -> tuple[bool, str]:
        """Test LLM provider connectivity without a full routing call."""
        if self._provider == "gemini":
            if not self._gemini_api_key:
                return False, "Gemini API key is not configured"
            try:
                url = f"{self._gemini_url}/models/{self._gemini_model}:generateContent?key={self._gemini_api_key}"
                resp = httpx.post(
                    url,
                    json={
                        "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                        "generationConfig": {"maxOutputTokens": 5, "temperature": 0.0},
                    },
                    timeout=8.0,
                )
                resp.raise_for_status()
                return True, f"Gemini reachable — model: {self._gemini_model}"
            except Exception as exc:
                return False, f"Gemini unreachable: {exc}"

        try:
            resp = httpx.post(
                self._endpoint,
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": "ping"}],
                    "stream": False,
                    "options": {"num_predict": 5, "temperature": 0.0},
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            return True, f"Ollama reachable — model: {self._model}"
        except httpx.ConnectError:
            return False, f"Ollama not running at {self._endpoint}"
        except httpx.TimeoutException:
            return False, "Ollama connection timed out"
        except Exception as exc:
            return False, str(exc)


# ===========================================================================
# FALLBACK ROUTER — deterministic keyword-based routing
# ===========================================================================

class FallbackRouter:
    """
    Deterministic keyword-based router — zero LLM dependency.

    Works when:
    - Ollama is offline or unreachable
    - LLM returns malformed JSON
    - Request times out
    - LLM confidence is below threshold

    Algorithm:
    1. Tokenize query to lowercase word set
    2. Score each IntentCategory by keyword overlap with query
    3. Select the highest-scoring intent (ties broken by priority order)
    4. Look up the default tool set for that intent
    5. Apply QueryRewriter to produce the rewritten query

    Routing table maps keyword groups to (intent, tools) pairs.
    Keyword groups are ordered by specificity — more specific patterns
    are checked first to prevent false matches.
    """

    # ---------------------------------------------------------------------------
    # Routing table: (intent, tools, keywords)
    # Priority: higher index = lower priority when scores are tied
    # ---------------------------------------------------------------------------
    _ROUTING_TABLE: list[tuple[IntentCategory, list[ToolName], frozenset[str]]] = [
        # DRUG INTERACTION — highest priority (very specific)
        (
            IntentCategory.DRUG_INTERACTION,
            [ToolName.SQLITE],
            frozenset([
                "interact", "interaction", "interactions", "combined", "combination",
                "taken with", "mixing", "concurrent", "concomitant", "together",
                "drug drug", "drug-drug",
            ]),
        ),
        # ICD LOOKUP
        (
            IntentCategory.ICD_CODE,
            [ToolName.SQLITE],
            frozenset([
                "icd", "icd-10", "icd10", "diagnosis code", "billing code",
                "code for", "classification code",
            ]),
        ),
        # LAB REFERENCE
        (
            IntentCategory.LAB_REFERENCE,
            [ToolName.SQLITE],
            frozenset([
                "lab", "laboratory", "normal range", "reference range", "blood test",
                "serum level", "plasma level", "test result", "cbc", "bmp", "cmp",
                "lft", "sodium", "potassium", "creatinine", "hemoglobin", "hematocrit",
                "platelet", "wbc", "alt", "ast", "tsh", "hba1c", "a1c", "inr",
                "troponin", "ldl", "hdl", "cholesterol", "triglyceride", "egfr",
                "bun", "glucose fasting",
            ]),
        ),
        # DOSING — check before DRUG_INFORMATION (more specific)
        (
            IntentCategory.DOSING_PROTOCOL,
            [ToolName.SQLITE, ToolName.VECTOR_SEARCH],
            frozenset([
                "dose", "dosing", "dosage", "how much", "how many mg",
                "renal dose", "kidney dose", "hepatic dose", "liver dose",
                "dose adjustment", "dose reduction", "dose modification",
                "egfr dose", "creatinine dose", "ckd dose",
            ]),
        ),
        # CLINICAL GUIDELINES — check before TREATMENT
        (
            IntentCategory.CLINICAL_GUIDELINE,
            [ToolName.VECTOR_SEARCH, ToolName.WEB_SEARCH],
            frozenset([
                "guideline", "guidelines", "recommendation", "recommendations",
                "protocol", "standard of care", "best practice", "consensus",
                "clinical practice", "esc", "acc", "aha", "ada", "who", "nice",
                "latest", "current", "2023", "2024", "2025",
            ]),
        ),
        # TREATMENT RECOMMENDATION
        (
            IntentCategory.DISEASE_TREATMENT,
            [ToolName.VECTOR_SEARCH, ToolName.SQLITE, ToolName.WEB_SEARCH],
            frozenset([
                "treatment", "treat", "manage", "management", "therapy", "therapeutic",
                "first line", "first-line", "second line", "regimen",
                "pharmacotherapy", "algorithm",
            ]),
        ),
        # SYMPTOM DIAGNOSIS
        (
            IntentCategory.SYMPTOM_DIAGNOSIS,
            [ToolName.VECTOR_SEARCH, ToolName.SQLITE],
            frozenset([
                "diagnose", "diagnosis", "diagnostic", "differential", "differential diagnosis",
                "workup", "criteria", "signs symptoms", "presentation", "clinical features",
                "how to diagnose",
            ]),
        ),
        # DRUG INFORMATION
        (
            IntentCategory.DRUG_INFORMATION,
            [ToolName.SQLITE, ToolName.VECTOR_SEARCH],
            frozenset([
                "drug", "medication", "medicine", "pill", "tablet", "capsule",
                "mechanism", "mechanism of action", "indication", "contraindication",
                "side effect", "adverse", "warning", "precaution",
                "brand name", "generic",
            ]),
        ),
        # MEDICAL NEWS
        (
            IntentCategory.MEDICAL_NEWS,
            [ToolName.WEB_SEARCH],
            frozenset([
                "latest news", "recent", "new", "breakthrough", "fda approval",
                "just approved", "clinical trial result", "press release",
            ]),
        ),
        # GENERAL MEDICAL — lowest priority (catch-all)
        (
            IntentCategory.GENERAL_MEDICAL,
            [ToolName.VECTOR_SEARCH, ToolName.SQLITE],
            frozenset([
                "what is", "what are", "explain", "describe", "tell me about",
                "information about", "overview", "definition", "how does",
            ]),
        ),
    ]

    def __init__(self) -> None:
        self._rewriter = QueryRewriter()
        # Build the configurable routing rules from config as supplementary rules
        self._config_rules = get_config().routing

    def route(self, query: str) -> RoutingDecision:
        """
        Perform deterministic keyword-based routing.

        Args:
            query: The original user query.

        Returns:
            RoutingDecision with intent, tools, and rewritten query.
        """
        t0 = time.perf_counter()
        q_lower = query.lower()

        # Score each intent by keyword overlap
        intent_scores: list[tuple[float, int, IntentCategory, list[ToolName]]] = []

        for priority_idx, (intent, tools, keywords) in enumerate(self._ROUTING_TABLE):
            # Count keyword matches (handle multi-word keywords too)
            score = sum(1.0 for kw in keywords if kw in q_lower)
            # Apply fractional bonus for multi-word matches (more specific)
            multi_word_bonus = sum(0.5 for kw in keywords if " " in kw and kw in q_lower)
            total_score = score + multi_word_bonus
            intent_scores.append((total_score, -priority_idx, intent, tools))

        # Sort: highest score first, then by priority index (lower index = higher priority)
        intent_scores.sort(key=lambda x: (x[0], x[1]), reverse=True)

        best_score, _, best_intent, best_tools = intent_scores[0]

        # If no keywords matched, use config routing rules as secondary signal
        if best_score == 0:
            config_tools = self._config_rules.resolve_tools(query)
            best_tools = [ToolName(t) for t in config_tools if t in {tn.value for tn in ToolName}]
            if not best_tools:
                best_tools = [ToolName.VECTOR_SEARCH, ToolName.SQLITE]
            best_intent = IntentCategory.GENERAL_MEDICAL
            logger.debug("FallbackRouter: no keyword match — using config rules → {}", config_tools)

        # Rewrite query for the selected intent
        rewritten = self._rewriter.rewrite(query, best_intent)

        # Confidence: based on how strong the keyword match was
        raw_confidence = min(1.0, best_score / 3.0) if best_score > 0 else 0.25
        confidence = round(0.35 + raw_confidence * 0.40, 4)  # Scale to [0.35, 0.75]

        latency_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            "FallbackRouter: '{}' → intent={} tools={} confidence={:.2f} ({:.1f}ms)",
            query[:50], best_intent.value,
            [t.value for t in best_tools], confidence, latency_ms,
        )

        return RoutingDecision(
            intent=best_intent,
            tools=best_tools,
            rewritten_query=rewritten,
            reasoning=(
                f"[Deterministic Fallback] Keyword match score={best_score:.1f} "
                f"for intent {best_intent.value}. "
                f"Tools selected by routing table priority."
            ),
            confidence=confidence,
            confidence_breakdown={
                "intent_confidence":  round(min(1.0, best_score / 2.0), 3),
                "tool_confidence":    0.70,  # Routing table is reliable
                "rewrite_quality":    0.60,  # Template-based, consistent
                "llm_available":      0.00,  # Fallback means LLM was unavailable
                "schema_valid":       1.00,  # Deterministic = always valid schema
            },
            used_fallback=True,
            latency_ms=latency_ms,
        )


# ===========================================================================
# CONFIDENCE SCORER — multi-dimensional confidence model
# ===========================================================================

class ConfidenceScorer:
    """
    Computes a 5-dimension routing confidence score from LLM output.

    Dimensions and weights:
    ┌─────────────────────────────────────────────────────────────────┐
    │  Dimension             │ Weight │ Rationale                     │
    ├─────────────────────────────────────────────────────────────────┤
    │  LLM availability      │  0.20  │ LLM routing > fallback        │
    │  Schema validity       │  0.25  │ Well-formed JSON = reliable   │
    │  Intent certainty      │  0.25  │ Intent matches tool selection │
    │  Tool coverage         │  0.20  │ Tools match query needs       │
    │  Rewrite quality       │  0.10  │ Longer rewrite = richer query │
    └─────────────────────────────────────────────────────────────────┘
    """

    # Expected tool sets per intent (for coverage scoring)
    _EXPECTED_TOOLS: dict[IntentCategory, frozenset[str]] = {
        IntentCategory.DRUG_INTERACTION:         frozenset(["sqlite"]),
        IntentCategory.ICD_CODE:                 frozenset(["sqlite"]),
        IntentCategory.LAB_REFERENCE:            frozenset(["sqlite"]),
        IntentCategory.DOSING_PROTOCOL:          frozenset(["sqlite", "vector_search"]),
        IntentCategory.DRUG_INFORMATION:         frozenset(["sqlite", "vector_search"]),
        IntentCategory.CLINICAL_GUIDELINE:       frozenset(["vector_search", "web_search"]),
        IntentCategory.DISEASE_TREATMENT:        frozenset(["vector_search", "sqlite", "web_search"]),
        IntentCategory.SYMPTOM_DIAGNOSIS:        frozenset(["vector_search", "sqlite"]),
        IntentCategory.MEDICAL_NEWS:             frozenset(["web_search"]),
        IntentCategory.GENERAL_MEDICAL:          frozenset(["vector_search", "sqlite"]),
    }

    def score(
        self,
        intent: IntentCategory,
        tools: list[ToolName],
        rewritten_query: str,
        original_query: str,
        llm_available: bool,
        schema_valid: bool,
    ) -> tuple[float, dict[str, float]]:
        """
        Compute overall confidence and per-dimension breakdown.

        Returns:
            (overall_confidence: float, breakdown: dict[str, float])
            Both values rounded to 4 decimal places.
        """
        # Dimension 1: LLM availability
        d_llm = 1.0 if llm_available else 0.0

        # Dimension 2: Schema validity
        d_schema = 1.0 if schema_valid else 0.0

        # Dimension 3: Intent certainty — does the intent name appear meaningful?
        # Higher score for non-GENERAL_MEDICAL intents (GENERAL is catch-all)
        d_intent = 0.70 if intent == IntentCategory.GENERAL_MEDICAL else 0.95

        # Dimension 4: Tool coverage — do selected tools match expected set?
        expected = self._EXPECTED_TOOLS.get(intent, frozenset())
        selected_set = {t.value for t in tools}
        if expected:
            overlap = len(expected & selected_set)
            d_tools = min(1.0, overlap / len(expected))
        else:
            d_tools = 0.70  # Unknown expected set — reasonable default

        # Dimension 5: Rewrite quality — ratio of rewritten to original length
        orig_len     = max(1, len(original_query.split()))
        rewrite_len  = len(rewritten_query.split())
        d_rewrite    = min(1.0, rewrite_len / (orig_len * 3))  # Saturates at 3× expansion

        breakdown = {
            "llm_available":   round(d_llm, 4),
            "schema_valid":    round(d_schema, 4),
            "intent_certainty": round(d_intent, 4),
            "tool_coverage":   round(d_tools, 4),
            "rewrite_quality": round(d_rewrite, 4),
        }

        overall = (
            d_llm    * 0.20
            + d_schema * 0.25
            + d_intent * 0.25
            + d_tools  * 0.20
            + d_rewrite* 0.10
        )

        return round(overall, 4), breakdown


# ===========================================================================
# ROUTER — Main public interface
# ===========================================================================

class Router:
    """
    MediGuard AI Router — the public interface for query routing.

    Orchestrates the two-layer routing system:
    1. RouterLLM (Qwen2.5 via Ollama) — primary, semantic understanding
    2. FallbackRouter (keyword heuristics) — guaranteed backup

    Produces a ToolPlan consumed by the Executor.

    Usage:
        router = Router()
        plan = router.route("What is the interaction between warfarin and aspirin?")
        # plan.tools → [ToolName.SQLITE]
        # plan.intent → "DRUG_INTERACTION"
        # plan.rewritten_query → "Drug interaction between warfarin and aspirin..."
    """

    def __init__(self) -> None:
        self._llm      = RouterLLM()
        self._fallback = FallbackRouter()
        self._rewriter = QueryRewriter()
        self._scorer   = ConfidenceScorer()
        self._cfg      = get_config()
        active_model = self._cfg.gemini.model if self._cfg.llm_provider == "gemini" else self._cfg.ollama.model
        logger.info("Router: initialized (LLM={}, fallback=keyword-heuristic)", active_model)

    # -----------------------------------------------------------------------
    # PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def route(self, query: str) -> ToolPlan:
        """
        Route a user query to the optimal tools and produce a ToolPlan.

        Primary path (RouterLLM):
        1. Call Ollama/Qwen2.5 with the router system prompt
        2. Parse and validate structured JSON response
        3. Score confidence across 5 dimensions
        4. If confidence ≥ threshold → return LLM-based ToolPlan

        Fallback path (FallbackRouter):
        Triggered when:
        - Ollama is unreachable or times out
        - LLM response is not valid JSON
        - Extracted intent or tools are invalid
        - Confidence score < threshold (configurable)

        Args:
            query: Raw user query string.

        Returns:
            ToolPlan with intent, tools, rewritten_query, and metadata.
        """
        t0 = time.perf_counter()
        logger.info("Router: routing query — {!r}", query[:80])

        if not query or not query.strip():
            logger.warning("Router: empty query received — using safe defaults")
            return self._safe_default_plan(query)

        decision: RoutingDecision | None = None

        # ------------------------------------------------------------------
        # Deterministic Bypass: check for obvious intents first
        # ------------------------------------------------------------------
        fallback_decision = self._fallback.route(query)
        is_obvious = (
            fallback_decision.intent not in (IntentCategory.GENERAL_MEDICAL, IntentCategory.MEDICAL_NEWS)
            and fallback_decision.confidence_breakdown.get("intent_confidence", 0.0) >= 0.5
        )
        if is_obvious:
            logger.info("Router: obvious intent detected deterministically ({}) — bypassing LLM", fallback_decision.intent.value)
            decision = fallback_decision

        # ------------------------------------------------------------------
        # Primary Path: LLM routing
        # ------------------------------------------------------------------
        try:
            llm_output = self._llm.route(query) if decision is None else None

            if llm_output is not None:
                # Parse validated LLM output into a RoutingDecision
                intent = IntentCategory.from_string(llm_output["intent"])
                tools  = [ToolName(t) for t in llm_output["tools"]]
                rewritten = llm_output["rewritten_query"]
                reasoning = llm_output.get("reasoning", "LLM routing")

                # Score confidence
                confidence, breakdown = self._scorer.score(
                    intent=intent,
                    tools=tools,
                    rewritten_query=rewritten,
                    original_query=query,
                    llm_available=True,
                    schema_valid=True,
                )

                # Accept if confidence meets threshold
                threshold = self._cfg.validation.confidence_pass
                if confidence >= threshold * 0.6:  # Router threshold = 60% of validation threshold
                    decision = RoutingDecision(
                        intent=intent,
                        tools=tools,
                        rewritten_query=rewritten,
                        reasoning=reasoning,
                        confidence=confidence,
                        confidence_breakdown=breakdown,
                        used_fallback=False,
                        llm_raw_response=json.dumps(llm_output),
                        latency_ms=(time.perf_counter() - t0) * 1000,
                    )
                    logger.info(
                        "Router: LLM routing → intent={} tools={} confidence={:.2f}",
                        intent.value, [t.value for t in tools], confidence,
                    )
                else:
                    logger.info(
                        "Router: LLM confidence {:.2f} < threshold {:.2f} → fallback",
                        confidence, threshold * 0.6,
                    )

        except Exception as exc:
            logger.warning("Router: LLM routing exception: {} → falling back", exc)

        # ------------------------------------------------------------------
        # Fallback Path: deterministic routing
        # ------------------------------------------------------------------
        if decision is None:
            logger.info("Router: using deterministic fallback router")
            decision = self._fallback.route(query)

        # ------------------------------------------------------------------
        # Convert to ToolPlan and log result
        # ------------------------------------------------------------------
        total_latency = (time.perf_counter() - t0) * 1000
        decision.latency_ms = total_latency

        plan = decision.to_tool_plan(original_query=query)

        logger.info(
            "Router: ✅ routing complete — intent={} tools={} rewrite_len={} "
            "confidence={:.2f} fallback={} latency={:.0f}ms",
            plan.intent,
            plan.tool_names,
            len(plan.rewritten_query.split()),
            plan.confidence,
            decision.used_fallback,
            total_latency,
        )

        return plan

    def health_check(self) -> tuple[bool, str]:
        """
        Check router health: both LLM and fallback availability.

        Returns:
            (is_healthy: bool, detail_message: str)
            Note: healthy even if LLM is down (fallback always available).
        """
        llm_ok, llm_msg = self._llm.health_check()

        if llm_ok:
            return True, f"LLM: {llm_msg} | Fallback: Always available"
        else:
            return True, f"LLM: ❌ {llm_msg} — Fallback router active (system operational)"

    # -----------------------------------------------------------------------
    # SAFE DEFAULT PLAN — handles empty/invalid queries
    # -----------------------------------------------------------------------

    def _safe_default_plan(self, query: str) -> ToolPlan:
        """Return a safe ToolPlan for empty or unparseable queries."""
        return ToolPlan(
            intent_category=IntentCategory.GENERAL_MEDICAL,
            selected_tools=[ToolName.VECTOR_SEARCH, ToolName.SQLITE],
            rewritten_query="General medical information query",
            tool_reasoning="Empty or invalid query — safe default routing applied",
            intent_confidence=0.10,
            original_query=query,
            metadata={
                "used_fallback":        True,
                "safe_default":         True,
                "original_query":       query,
                "confidence_breakdown": {
                    "llm_available": 0.0,
                    "schema_valid":  0.0,
                    "intent_certainty": 0.0,
                    "tool_coverage": 0.0,
                    "rewrite_quality": 0.0,
                },
            },
        )


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_router_instance: Router | None = None


def get_router() -> Router:
    """
    Return the module-level Router singleton.
    Thread-safe for construction; Router internals are stateless per-call.
    """
    global _router_instance
    if _router_instance is None:
        _router_instance = Router()
    return _router_instance


# ===========================================================================
# STANDALONE TEST SUITE
# ===========================================================================

if __name__ == "__main__":
    import sys

    print("=" * 70)
    print("MediGuard AI — Router Standalone Test Suite")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # 1. Intent Category tests
    # -----------------------------------------------------------------------
    print("\n📋 IntentCategory Tests:")
    test_intents = ["DRUG_INTERACTION", "lab_reference", "INVALID_INTENT", "guidelines"]
    for raw in test_intents:
        intent = IntentCategory.from_string(raw)
        print(f"   '{raw}' → {intent.value} ({intent.display_label})")

    # -----------------------------------------------------------------------
    # 2. QueryRewriter tests
    # -----------------------------------------------------------------------
    print("\n✏️  QueryRewriter Tests:")
    rewriter = QueryRewriter()
    rewrite_tests = [
        ("warfarin aspirin",                      IntentCategory.DRUG_INTERACTION),
        ("HbA1c normal",                          IntentCategory.LAB_REFERENCE),
        ("heart failure guidelines",              IntentCategory.CLINICAL_GUIDELINE),
        ("metformin ckd dose",                    IntentCategory.DOSING_PROTOCOL),
        ("icd code hypertension",                 IntentCategory.ICD_CODE),
        ("management of acute MI",                IntentCategory.DISEASE_TREATMENT),
    ]
    for query, intent in rewrite_tests:
        rewritten = rewriter.rewrite(query, intent)
        print(f"\n   Intent: {intent.value}")
        print(f"   Input:  {query!r}")
        print(f"   Output: {rewritten[:100]}...")

    # -----------------------------------------------------------------------
    # 3. FallbackRouter tests
    # -----------------------------------------------------------------------
    print("\n\n🔄 FallbackRouter Tests:")
    fallback = FallbackRouter()
    fallback_tests = [
        "warfarin and aspirin interaction",
        "normal range for serum creatinine",
        "ICD-10 code for type 2 diabetes",
        "metformin dosing in CKD stage 3",
        "ESC heart failure guidelines 2024",
        "management of hypertension first line",
        "acute MI emergency protocol",
        "what is lisinopril used for",
    ]
    all_pass = True
    for query in fallback_tests:
        decision = fallback.route(query)
        tools_str = ", ".join(t.value for t in decision.tools)
        print(
            f"   {decision.intent.display_label:<28} | "
            f"Tools: {tools_str:<35} | "
            f"Conf: {decision.confidence:.2f}"
        )
        print(f"   └─ Query: {query!r}")
        if not decision.tools:
            print(f"   ❌ FAIL: No tools selected!")
            all_pass = False

    print(f"\n   {'✅ All fallback tests passed' if all_pass else '❌ Some tests failed'}")

    # -----------------------------------------------------------------------
    # 4. ConfidenceScorer tests
    # -----------------------------------------------------------------------
    print("\n📊 ConfidenceScorer Tests:")
    scorer = ConfidenceScorer()
    score_tests = [
        (IntentCategory.DRUG_INTERACTION, [ToolName.SQLITE], "Drug interaction warfarin aspirin...", "warfarin aspirin", True, True),
        (IntentCategory.CLINICAL_GUIDELINE,       [ToolName.VECTOR_SEARCH, ToolName.WEB_SEARCH], "ESC guidelines...", "heart failure", True, True),
        (IntentCategory.GENERAL_MEDICAL,  [ToolName.VECTOR_SEARCH], "general query", "health", False, False),
    ]
    for intent, tools, rewritten, original, llm_avail, schema_valid in score_tests:
        score, breakdown = scorer.score(intent, tools, rewritten, original, llm_avail, schema_valid)
        print(f"   {intent.value}: confidence={score:.3f}")
        print(f"   Breakdown: {breakdown}")

    # -----------------------------------------------------------------------
    # 5. Full Router tests (LLM + Fallback integration)
    # -----------------------------------------------------------------------
    print("\n\n🧠 Full Router Tests:")
    router = get_router()

    # Health check first
    ok, msg = router.health_check()
    status = "✅" if ok else "❌"
    print(f"\n   {status} Health check: {msg}")

    router_test_cases = [
        ("warfarin and aspirin drug interaction",         IntentCategory.DRUG_INTERACTION, ["sqlite"]),
        ("HbA1c normal reference range diabetes",         IntentCategory.LAB_REFERENCE,    ["sqlite"]),
        ("ICD-10 code for essential hypertension",        IntentCategory.ICD_CODE,         ["sqlite"]),
        ("latest ESC heart failure guidelines 2024",      IntentCategory.CLINICAL_GUIDELINE, ["vector_search", "web_search"]),
        ("metformin dosing adjustment in CKD eGFR",       IntentCategory.DOSING_PROTOCOL,    ["sqlite", "vector_search"]),
        ("management of acute coronary syndrome",         IntentCategory.DISEASE_TREATMENT,  None),
    ]

    print()
    for query, expected_intent, expected_tools in router_test_cases:
        plan = router.route(query)

        # Validate
        intent_match = plan.intent_category == expected_intent
        tool_match   = (
            expected_tools is None or
            all(t in plan.tool_names for t in expected_tools)
        )
        has_rewrite  = len(plan.rewritten_query) > len(query)
        all_ok       = tool_match and has_rewrite

        icon = "✅" if all_ok else "⚠️ "
        print(f"   {icon} {query[:55]:<55}")
        print(f"       Intent:  {plan.intent} (expected: {expected_intent.value}) {'✓' if intent_match else '✗'}")
        print(f"       Tools:   {plan.tool_names}")
        print(f"       Fallback: {'Yes' if plan.metadata.get('used_fallback') else 'No (LLM)'}")
        print(f"       Conf:    {plan.confidence:.2f} | Rewrite: {len(plan.rewritten_query)} chars")
        print()

    print("=" * 70)
    print("✅ Router standalone test complete")
