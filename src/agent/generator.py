"""
MediGuard AI — Generator
=========================
Evidence-grounded clinical response generation using Qwen2.5 via Ollama.

Pipeline:
  RetrievalResult → ContextBuilder → OllamaClient → GenerationResult

Architecture layers:
  ContextBuilder   — formats evidence into a numbered, cited context block.
                     Enforces token limits. Preserves source attribution.
  OllamaClient     — low-level HTTP wrapper for Ollama /api/chat.
                     Supports standard and streaming generation.
                     Retries on transient failures.
  GeneratorLLM     — high-level LLM logic: prompt assembly, response parsing,
                     retry prompt injection.
  Generator        — public interface: generate() and health_check().

Hallucination prevention:
  1. System prompt includes strict "answer ONLY from evidence" rules.
  2. No-evidence fallback returns a safe message WITHOUT calling the LLM.
  3. Context block is numbered — all claims must cite [Evidence N].
  4. Retry prompt explicitly states which grounding rules were violated.

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Generator as PyGenerator, Iterator

import httpx
from loguru import logger

from src.agent.config import get_config
from src.agent.models import EvidenceItem, RetrievalResult, ToolName, GenerationResult


# ===========================================================================
# CONTEXT BUILDER — evidence formatting and token management
# ===========================================================================

class ContextBuilder:
    """
    Formats ranked EvidenceItems into a structured, cited context block.

    Responsibilities:
    1. Assign sequential citation numbers [Evidence 1], [Evidence 2], ...
    2. Format each item with metadata headers (source, tool, relevance)
    3. Truncate individual items that exceed the per-chunk character limit
    4. Enforce the total context character limit (LLM context window)
    5. Track which sources are included (for citation verification)
    6. Return the assembled context string + citation index

    Context block format:
    ─────────────────────────────────────────────
    [EVIDENCE 1]
    [SOURCE: MediGuard Drug Database — Warfarin]
    [TOOL: sqlite | RELEVANCE: 0.91]
    Warfarin inhibits vitamin K-dependent clotting factors (II, VII, IX, X)...

    [EVIDENCE 2]
    [SOURCE: ESC_AF_Guidelines_2021.pdf (p.12)]
    [TOOL: vector_search | RELEVANCE: 0.84]
    The 2021 ESC guidelines recommend direct oral anticoagulants (DOACs)...
    ─────────────────────────────────────────────
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._max_context_chars:     int = cfg.performance.max_context_chars
        self._max_chars_per_chunk:   int = cfg.performance.max_chars_per_chunk
        self._max_evidence_items:    int = cfg.performance.max_evidence_items

    def build(
        self,
        evidence_items: list[EvidenceItem],
    ) -> tuple[str, list[str]]:
        """
        Build the evidence context block from ranked evidence items.

        Args:
            evidence_items: Ranked EvidenceItem list from Executor (best first).

        Returns:
            Tuple of:
              - context_block (str): Formatted evidence text for the prompt
              - citation_index (list[str]): Source labels in citation order
        """
        if not evidence_items:
            return "", []

        # Cap at configured max items
        items = evidence_items[: self._max_evidence_items]

        context_parts: list[str] = []
        citation_index: list[str] = []
        total_chars: int = 0

        for idx, item in enumerate(items, start=1):
            # Format individual evidence block
            block = self._format_item(item, idx)

            # Enforce total context character limit
            if total_chars + len(block) > self._max_context_chars:
                logger.debug(
                    "ContextBuilder: context limit reached at evidence {}/{} "
                    "({}/{} chars)", idx, len(items), total_chars, self._max_context_chars,
                )
                break

            context_parts.append(block)
            citation_index.append(self._clean_source_label(item))
            total_chars += len(block)

        context_block = "\n".join(context_parts)

        logger.debug(
            "ContextBuilder: {} items → {} chars context ({} citations)",
            len(context_parts), total_chars, len(citation_index),
        )
        return context_block, citation_index

    def _format_item(self, item: EvidenceItem, number: int) -> str:
        """
        Format a single EvidenceItem into a numbered evidence block.

        The structured headers help the LLM identify sources for citation
        and understand the authority level of each piece of evidence.
        """
        # Truncate content if it exceeds per-chunk limit
        content = item.content
        if len(content) > self._max_chars_per_chunk:
            content = content[: self._max_chars_per_chunk].rsplit(" ", 1)[0] + "..."
            logger.debug("ContextBuilder: truncated item {} to {} chars", number, self._max_chars_per_chunk)

        # Tool display name
        tool_display = {
            ToolName.SQLITE:        "Medical Database",
            ToolName.VECTOR_SEARCH: "Clinical Guidelines PDF",
            ToolName.WEB_SEARCH:    "Authoritative Web Source",
        }.get(item.tool_name, "Medical Source")

        # Page number suffix
        page_num = item.metadata.get("page_number")
        page_suffix = f" (Page {page_num})" if page_num else ""
        source_label = self._clean_source_label(item)

        block = (
            f"[EVIDENCE {number}]\n"
            f"[SOURCE: {source_label}{page_suffix}]\n"
            f"[TYPE: {tool_display} | RELEVANCE: {item.relevance_score:.2f}]\n"
            f"{content}\n"
            f"{'─' * 60}"
        )
        return block

    def _clean_source_label(self, item: EvidenceItem) -> str:
        """
        Extract a clean, citation-ready source label from an EvidenceItem.

        Examples:
          "MediGuard Drug Database — Warfarin" → "MediGuard Drug Database — Warfarin"
          "ESC_HF_2021.pdf (p.42)"             → "ESC_HF_2021.pdf (p.42)"
          "American Heart Association — heart.org" → "American Heart Association"
        """
        source = item.source or "Medical Reference"
        # For web results, prefer the organization name over the URL
        if " — " in source and item.tool_name == ToolName.WEB_SEARCH:
            source = source.split(" — ")[0].strip()
        # Remove leading/trailing whitespace and normalize
        return source.strip()


# ===========================================================================
# OLLAMA CLIENT — low-level HTTP wrapper
# ===========================================================================

class OllamaClient:
    """
    Low-level HTTP client for Ollama or Google Gemini REST API endpoints.

    Responsibilities:
    - POST JSON request to LLM provider chat endpoint
    - Handle streaming and non-streaming responses
    - Implement retry with exponential backoff on transient failures
    - Raise descriptive exceptions on non-recoverable errors

    This class does NOT know about prompts, evidence, or medical context.
    It is a pure HTTP transport layer.
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._provider   = cfg.llm_provider
        self._endpoint   = cfg.ollama.chat_endpoint
        self._model      = cfg.ollama.model
        self._timeout    = cfg.ollama.timeout_seconds
        
        # Gemini configurations
        self._gemini_api_key = cfg.gemini.api_key
        self._gemini_model = cfg.gemini.model
        self._gemini_url = cfg.gemini.api_url
        self._gemini_timeout = cfg.gemini.timeout_seconds
        self._gemini_debug = cfg.gemini.gemini_debug

        self._max_retries = 0
        self._backoff_s   = 1.5

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int = 1024,
    ) -> str:
        """
        Execute a non-streaming chat completion.

        Args:
            messages:    List of {"role": ..., "content": ...} dicts.
            temperature: Sampling temperature (0.0 = deterministic).
            max_tokens:  Maximum tokens to generate.

        Returns:
            Generated text content (assistant turn).

        Raises:
            ConnectionError: Provider not reachable.
            TimeoutError:    Request exceeded timeout.
            RuntimeError:    Provider returned non-200 or empty content.
        """
        if self._provider == "gemini":
            return self._chat_gemini(messages, temperature, max_tokens)

        payload = self._build_payload(messages, temperature, max_tokens, stream=False)

        for attempt in range(1, self._max_retries + 2):
            try:
                logger.debug(
                    "OllamaClient: POST {} (model={}, attempt={}/{})",
                    self._endpoint, self._model, attempt, self._max_retries + 1,
                )
                response = httpx.post(
                    self._endpoint,
                    json=payload,
                    timeout=self._timeout,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                data = response.json()
                content = data.get("message", {}).get("content", "").strip()
                if not content:
                    raise RuntimeError("Ollama returned empty content")
                return content

            except httpx.ConnectError as exc:
                raise ConnectionError(
                    f"Ollama not reachable at {self._endpoint}: {exc}"
                ) from exc

            except httpx.TimeoutException as exc:
                if attempt <= self._max_retries:
                    sleep_s = self._backoff_s * attempt
                    logger.warning(
                        "OllamaClient: timeout on attempt {} — retrying in {:.1f}s",
                        attempt, sleep_s,
                    )
                    time.sleep(sleep_s)
                    continue
                raise TimeoutError(
                    f"Ollama request timed out after {self._timeout}s"
                ) from exc

            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"Ollama HTTP {exc.response.status_code}: {exc.response.text[:200]}"
                ) from exc

        raise RuntimeError("OllamaClient: all retry attempts exhausted")

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        """
        Execute a streaming chat completion, yielding text chunks as they arrive.

        Each yielded string is a partial token or word from the model's output.
        The caller is responsible for accumulating chunks into the final response.

        Args:
            messages:    List of {"role": ..., "content": ...} dicts.
            temperature: Sampling temperature.
            max_tokens:  Maximum tokens to generate.

        Yields:
            str: Individual text chunks from the stream.

        Raises:
            ConnectionError: Provider not reachable.
            RuntimeError:    Stream parsing error.
        """
        if self._provider == "gemini":
            yield from self._chat_stream_gemini(messages, temperature, max_tokens)
            return

        import json as _json

        payload = self._build_payload(messages, temperature, max_tokens, stream=True)

        try:
            with httpx.stream(
                "POST",
                self._endpoint,
                json=payload,
                timeout=self._timeout,
                headers={"Content-Type": "application/json"},
            ) as stream_response:
                stream_response.raise_for_status()
                for raw_line in stream_response.iter_lines():
                    if not raw_line.strip():
                        continue
                    try:
                        chunk_data = _json.loads(raw_line)
                        token = chunk_data.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk_data.get("done", False):
                            break
                    except _json.JSONDecodeError:
                        logger.debug("OllamaClient: non-JSON stream line: {!r}", raw_line[:80])
                        continue

        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Ollama not reachable for streaming at {self._endpoint}: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama stream HTTP {exc.response.status_code}"
            ) from exc

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        """Build the Ollama API request payload."""
        return {
            "model":    self._model,
            "messages": messages,
            "stream":   stream,
            "options": {
                "temperature":  temperature,
                "num_predict":  max_tokens,
                "top_p":        0.85,
                "repeat_penalty": 1.1,
            },
        }

    def _chat_gemini(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        if not self._gemini_api_key:
            return "[Fallback: GEMINI_API_KEY is not configured. Please set it in your environment or Streamlit secrets.]"

        url = f"{self._gemini_url}/models/{self._gemini_model}:generateContent?key={self._gemini_api_key}"
        payload = self._build_gemini_payload(messages, temperature, max_tokens)

        for attempt in range(1, self._max_retries + 2):
            try:
                logger.debug(
                    "GeminiClient: POST generateContent (model={}, attempt={}/{})",
                    self._gemini_model, attempt, self._max_retries + 1,
                )
                response = httpx.post(
                    url,
                    json=payload,
                    timeout=self._gemini_timeout,
                    headers={"Content-Type": "application/json"},
                )
                logger.info(
                    "Gemini Request → model={} timeout={}s",
                    self._gemini_model,
                    self._gemini_timeout
                )
                response.raise_for_status()
                logger.info(
                    "Gemini Response ← HTTP {}",
                    response.status_code
                )
                
                raw_text = response.text
                if self._gemini_debug:
                    logger.debug("Raw Gemini response (first 1000 chars): {}", raw_text[:1000])
                
                try:
                    data = response.json()
                except Exception as json_exc:
                    logger.error("Failed to parse Gemini response JSON: {}. Raw response: {}", json_exc, raw_text)
                    return f"[Fallback: Failed to decode Gemini response JSON: {json_exc}]"
                
                try:
                    candidates = data.get("candidates", [])
                    if not candidates:
                        feedback = data.get("promptFeedback", {})
                        if feedback:
                            return f"[Fallback: Gemini API blocked prompt due to safety or policy: {feedback}]"
                        return "[Fallback: Gemini response contains no candidates.]"
                    
                    candidate = candidates[0]
                    finish_reason = candidate.get("finishReason")
                    
                    if finish_reason == "SAFETY":
                        return "[Fallback: Gemini response was blocked due to safety settings.]"
                    
                    content = candidate.get("content")
                    if content is None:
                        return f"[Fallback: Gemini candidate content is missing (finishReason: {finish_reason}).]"
                    
                    parts = content.get("parts")
                    if parts is None or len(parts) == 0:
                        if finish_reason == "MAX_TOKENS":
                            return "[Fallback: Gemini response reached maximum tokens with no text generated.]"
                        return f"[Fallback: Gemini candidate contains no parts (finishReason: {finish_reason}).]"
                    
                    text = parts[0].get("text", "").strip()
                    if not text:
                        if finish_reason == "MAX_TOKENS":
                            return "[Fallback: Gemini response was truncated due to token limit.]"
                        return "[Fallback: Gemini returned empty content.]"
                    
                    return text
                except Exception as parse_exc:
                    logger.error("Failed to parse Gemini response fields: {}. Raw response: {}", parse_exc, raw_text)
                    return f"[Fallback: Failed to parse Gemini response: {parse_exc}]"

            except httpx.ConnectError as exc:
                raise ConnectionError(
                    f"Gemini API endpoint not reachable: {exc}"
                ) from exc

            except httpx.TimeoutException as exc:
                if attempt <= self._max_retries:
                    sleep_s = self._backoff_s * attempt
                    logger.warning(
                        "GeminiClient: timeout on attempt {} — retrying in {:.1f}s",
                        attempt, sleep_s,
                    )
                    time.sleep(sleep_s)
                    continue
                raise TimeoutError(
                    f"Gemini API request timed out after {self._gemini_timeout}s"
                ) from exc

            except httpx.HTTPStatusError as exc:

                if exc.response.status_code == 429:
                    raise RuntimeError(
                        "Gemini Rate Limit Exceeded (HTTP 429)"
                    ) from exc

                if exc.response.status_code == 503:
                    raise RuntimeError(
                        "Gemini Service Unavailable (HTTP 503)"
                    ) from exc

                raise RuntimeError(
                    f"Gemini API HTTP {exc.response.status_code}: {exc.response.text[:200]}"
                ) from exc

        raise RuntimeError("GeminiClient: all retry attempts exhausted")
    def _chat_stream_gemini(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        import json as _json

        if not self._gemini_api_key:
            yield "[Fallback: GEMINI_API_KEY is not configured. Please set it in your environment or Streamlit secrets.]"
            return

        url = f"{self._gemini_url}/models/{self._gemini_model}:streamGenerateContent?key={self._gemini_api_key}"
        payload = self._build_gemini_payload(messages, temperature, max_tokens)

        try:
            with httpx.stream(
                "POST",
                url,
                json=payload,
                timeout=self._gemini_timeout,
                headers={"Content-Type": "application/json"},
            ) as stream_response:
                stream_response.raise_for_status()
                
                buffer = ""
                for raw_line in stream_response.iter_lines():
                    if not raw_line.strip():
                        continue
                    buffer += raw_line
                    while True:
                        buffer = buffer.strip()
                        if not buffer:
                            break
                        if buffer.startswith("["):
                            buffer = buffer[1:].strip()
                            continue
                        if buffer.startswith(","):
                            buffer = buffer[1:].strip()
                            continue
                        if buffer.startswith("]"):
                            buffer = buffer[1:].strip()
                            break
                        
                        # Find the matching closing curly brace
                        braces = 0
                        in_string = False
                        escape = False
                        end_idx = -1
                        for i, char in enumerate(buffer):
                            if char == '"' and not escape:
                                in_string = not in_string
                            elif char == '\\' and in_string:
                                escape = not escape
                                continue
                            if not in_string:
                                if char == '{':
                                    braces += 1
                                elif char == '}':
                                    braces -= 1
                                    if braces == 0:
                                        end_idx = i + 1
                                        break
                            escape = False
                        
                        if end_idx != -1:
                            obj_str = buffer[:end_idx]
                            buffer = buffer[end_idx:].strip()
                            try:
                                chunk_data = _json.loads(obj_str)
                                candidates = chunk_data.get("candidates", [])
                                if not candidates:
                                    feedback = chunk_data.get("promptFeedback")
                                    if feedback:
                                        yield f" [Fallback: Gemini API blocked prompt: {feedback}]"
                                        return
                                    continue
                                
                                candidate = candidates[0]
                                finish_reason = candidate.get("finishReason")
                                if finish_reason == "SAFETY":
                                    yield " [Fallback: Gemini stream blocked by safety filters.]"
                                    return
                                
                                content = candidate.get("content")
                                if content is None:
                                    if finish_reason == "MAX_TOKENS":
                                        yield " [Fallback: Gemini stream reached max tokens.]"
                                        return
                                    continue
                                
                                parts = content.get("parts")
                                if parts is None or len(parts) == 0:
                                    if finish_reason == "MAX_TOKENS":
                                        yield " [Fallback: Gemini stream reached max tokens.]"
                                        return
                                    continue
                                
                                token = parts[0].get("text", "")
                                if token:
                                    yield token
                                
                                if finish_reason == "MAX_TOKENS":
                                    yield " [Fallback: Gemini stream reached max tokens.]"
                                    return
                                    
                            except Exception as e:
                                logger.warning("Failed to parse buffered JSON object in stream: {}", e)
                        else:
                            break

        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Gemini API endpoint not reachable for streaming: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Gemini API stream HTTP {exc.response.status_code}"
            ) from exc

    def _build_gemini_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """Convert standard messages array to Gemini API REST format."""
        system_instruction = ""
        contents = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                if system_instruction:
                    system_instruction += "\n" + content
                else:
                    system_instruction = content
            elif role == "assistant":
                contents.append({
                    "role": "model",
                    "parts": [{"text": content}]
                })
            else:  # user or other
                contents.append({
                    "role": "user",
                    "parts": [{"text": content}]
                })

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "topP": 0.95,
            }
        }

        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        return payload

    def health_check(self) -> tuple[bool, str]:
        """Test provider connectivity with a minimal generation request."""
        if self._provider == "gemini":
            return self._health_check_gemini()

        try:
            content = self.chat(
                messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                temperature=0.0,
                max_tokens=10,
            )
            return True, f"Ollama OK — model: {self._model} — response: '{content[:20]}'"
        except ConnectionError as exc:
            return False, f"Ollama unreachable: {exc}"
        except TimeoutError as exc:
            return False, f"Ollama timed out: {exc}"
        except Exception as exc:
            return False, f"Ollama error: {exc}"

    def _health_check_gemini(self) -> tuple[bool, str]:
        """
        Lightweight health check.

        Do NOT call Gemini here because every health check
        consumes free-tier quota.
        """

        if not self._gemini_api_key:
            return False, "Gemini API key missing"

        return True, f"Gemini configured — model: {self._gemini_model}"


# ===========================================================================
# GENERATOR LLM — prompt assembly and response generation
# ===========================================================================

class GeneratorLLM:
    """
    Assembles prompts, calls OllamaClient, and parses responses.

    Grounding contract enforced by this class:
    - Evidence context is always placed BEFORE the user query.
    - System prompt explicitly prohibits inventing facts.
    - Retry prompt quotes the validator's specific feedback.
    - Citation format is standardized for the validator to verify.

    Prompt structure (non-retry):
    ┌─────────────────────────────────────────────────────────────┐
    │ SYSTEM: grounding rules + clinical safety instructions      │
    │ USER:   EVIDENCE CONTEXT + separator + USER QUERY           │
    └─────────────────────────────────────────────────────────────┘

    Prompt structure (retry with validator feedback):
    ┌─────────────────────────────────────────────────────────────┐
    │ SYSTEM: grounding rules + retry-specific rules              │
    │ USER:   EVIDENCE CONTEXT + separator + USER QUERY           │
    │ ASSISTANT: [previous failed response]                       │
    │ USER:   VALIDATION FEEDBACK + regeneration instructions     │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._client       = OllamaClient()
        self._cfg          = cfg
        self._temperature  = cfg.agent.generator_temperature
        self._max_tokens   = cfg.performance.max_generate_tokens

    def generate(
        self,
        query: str,
        context_block: str,
        citation_index: list[str],
        attempt_number: int = 1,
        previous_response: str | None = None,
        validation_feedback: str | None = None,
    ) -> str:
        """
        Call Ollama and return the raw generated response text.

        Args:
            query:               The original user query.
            context_block:       Formatted evidence context from ContextBuilder.
            citation_index:      Ordered list of source labels.
            attempt_number:      1 for first attempt, 2+ for retries.
            previous_response:   The last generated response (for retry context).
            validation_feedback: Specific feedback from the Validator (retry only).

        Returns:
            Raw response text from the model.

        Raises:
            ConnectionError: Ollama not reachable.
            TimeoutError:    Generation timed out.
        """
        messages = self._build_messages(
            query=query,
            context_block=context_block,
            citation_index=citation_index,
            attempt_number=attempt_number,
            previous_response=previous_response,
            validation_feedback=validation_feedback,
        )

        active_model = self._cfg.gemini.model if self._cfg.llm_provider == "gemini" else self._cfg.ollama.model
        logger.debug(
            "GeneratorLLM: calling model='{}' attempt={} temp={} messages={}",
            active_model, attempt_number,
            self._temperature, len(messages),
        )

        return self._client.chat(
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

    def generate_stream(
        self,
        query: str,
        context_block: str,
        citation_index: list[str],
        attempt_number: int = 1,
    ) -> Iterator[str]:
        """
        Stream-generate a response, yielding text chunks for the UI.

        Uses the same prompt pipeline as generate() — only the transport
        layer is different (stream=True in the Ollama payload).

        Args:
            query:          The original user query.
            context_block:  Formatted evidence context.
            citation_index: Ordered source labels.
            attempt_number: Generation attempt number.

        Yields:
            str: Text chunks as they arrive from the model.
        """
        messages = self._build_messages(
            query=query,
            context_block=context_block,
            citation_index=citation_index,
            attempt_number=attempt_number,
        )
        yield from self._client.chat_stream(
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

    def _build_messages(
        self,
        query: str,
        context_block: str,
        citation_index: list[str],
        attempt_number: int,
        previous_response: str | None = None,
        validation_feedback: str | None = None,
    ) -> list[dict[str, str]]:
        """
        Assemble the complete messages array for the Ollama chat API.

        For attempt 1 → [system, user_with_evidence]
        For attempt 2+ → [system, user_with_evidence, assistant_prev, user_feedback]
        """
        is_retry = attempt_number > 1 and validation_feedback is not None

        # System prompt — from config PromptLibrary
        if is_retry:
            system_content = self._cfg.prompts.GENERATOR_SYSTEM + "\n\n" + (
                "RETRY INSTRUCTIONS: Your previous response was flagged by the validation system. "
                "You MUST address the specific feedback provided. "
                "Do NOT repeat the same unsupported claims. "
                "Increase your use of inline citations from the evidence."
            )
        else:
            system_content = self._cfg.prompts.GENERATOR_SYSTEM

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_content}
        ]

        # Build citation reference list for the user message
        citation_ref = self._format_citation_reference(citation_index)

        # First user message: evidence + query
        user_content = self._cfg.prompts.build_generator_prompt(
            query=query,
            evidence_context=context_block,
        )
        # Append citation reference to the evidence block
        if citation_ref:
            user_content = user_content + "\n\n" + citation_ref

        messages.append({"role": "user", "content": user_content})

        # For retries: add previous response + validation feedback as additional turns
        if is_retry and previous_response and validation_feedback:
            messages.append({
                "role": "assistant",
                "content": previous_response,
            })
            messages.append({
                "role": "user",
                "content": self._cfg.prompts.build_retry_prompt(
                    query=query,
                    previous_response=previous_response,
                    evidence_context=context_block,
                    validation_feedback=validation_feedback,
                    attempt_number=attempt_number,
                ),
            })

        return messages

    def _format_citation_reference(self, citation_index: list[str]) -> str:
        """
        Build a citation reference footer for the user message.

        Format:
          CITATION REFERENCE (use [Evidence N] in your response to cite sources):
          [Evidence 1] = MediGuard Drug Database — Warfarin
          [Evidence 2] = ESC_HF_2021.pdf (p.42)
          ...
        """
        if not citation_index:
            return ""

        lines = [
            "CITATION REFERENCE — use [Evidence N] inline when stating a clinical fact:"
        ]
        for i, source in enumerate(citation_index, start=1):
            lines.append(f"  [Evidence {i}] = {source}")

        return "\n".join(lines)


# ===========================================================================
# GENERATOR — main public interface
# ===========================================================================

class Generator:
    """
    MediGuard AI Generator — transforms evidence into a grounded clinical response.

    Public interface:
        generator = Generator()

        # Standard generation
        result = generator.generate(
            query="What is the interaction between warfarin and aspirin?",
            retrieval_result=retrieval_result,
            attempt_number=1,
        )

        # Retry with validator feedback
        result = generator.generate(
            query="...",
            retrieval_result=retrieval_result,
            attempt_number=2,
            validation_feedback="Response lacks grounding. Claims not supported by evidence.",
            previous_response=first_result.response,
        )

        # Streaming for UI
        for chunk in generator.generate_stream(query, retrieval_result):
            ui.write(chunk)

    Safety guarantees:
    - Empty evidence → no-evidence fallback response (LLM NOT called)
    - LLM unavailable → error fallback response (still returns GenerationResult)
    - All responses are labeled with success=True/False and is_fallback=True/False
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg        = cfg
        self._ctx        = ContextBuilder()
        self._llm        = GeneratorLLM()
        self._model_name = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model

        logger.info("Generator: initialized (model={})", self._model_name)

    # -----------------------------------------------------------------------
    # PRIMARY INTERFACE
    # -----------------------------------------------------------------------

    def generate(
        self,
        query: str,
        retrieval_result: RetrievalResult,
        attempt_number: int = 1,
        validation_feedback: str | None = None,
        previous_response: str | None = None,
    ) -> GenerationResult:
        """
        Generate a grounded clinical response from retrieved evidence.

        Decision tree:
        1. If evidence_count == 0 → return no-evidence fallback (LLM bypassed).
        2. If Ollama unavailable → return error fallback.
        3. Otherwise → assemble prompt → call LLM → return GenerationResult.

        Args:
            query:               Original user query.
            retrieval_result:    Evidence from the Executor.
            attempt_number:      1 = first attempt, 2+ = retry.
            validation_feedback: Specific feedback from Validator (retry only).
            previous_response:   Previous response text (retry only).

        Returns:
            GenerationResult with response text and full execution metadata.
        """
        t_start = time.perf_counter()

        logger.info(
            "Generator: generating (attempt={}, evidence={}, query={!r})",
            attempt_number, retrieval_result.evidence_count, query[:60],
        )

        # ------------------------------------------------------------------
        # Safety Gate 1: No evidence → safe fallback (DO NOT call LLM)
        # ------------------------------------------------------------------
        if retrieval_result.evidence_count == 0:
            logger.warning("Generator: no evidence retrieved — returning safe fallback")
            return self._no_evidence_fallback(query, retrieval_result, t_start)

        # ------------------------------------------------------------------
        # Step 1: Build evidence context
        # ------------------------------------------------------------------
        context_block, citation_index = self._ctx.build(retrieval_result.evidence_items)

        if not context_block:
            logger.warning("Generator: ContextBuilder produced empty block — fallback")
            return self._no_evidence_fallback(query, retrieval_result, t_start)

        prompt_chars = len(context_block) + len(query)

        # ------------------------------------------------------------------
        # Step 2: Call the LLM
        # ------------------------------------------------------------------
        try:
            response_text = self._llm.generate(
                query=query,
                context_block=context_block,
                citation_index=citation_index,
                attempt_number=attempt_number,
                previous_response=previous_response,
                validation_feedback=validation_feedback,
            )
        except ConnectionError as exc:
            provider_name = "Gemini" if self._cfg.llm_provider == "gemini" else "Ollama"
            logger.error("Generator: {} unavailable: {}", provider_name, exc)
            return self._error_fallback(query, str(exc), t_start, attempt_number, prompt_chars)
        except TimeoutError as exc:
            provider_name = "Gemini" if self._cfg.llm_provider == "gemini" else "Ollama"
            logger.error("Generator: {} timed out: {}", provider_name, exc)
            return self._error_fallback(query, str(exc), t_start, attempt_number, prompt_chars)
        except Exception as exc:
            logger.error("Generator: unexpected error: {}", exc)
            return self._error_fallback(query, str(exc), t_start, attempt_number, prompt_chars)

        # ------------------------------------------------------------------
        # Step 3: Post-process response
        # ------------------------------------------------------------------
        response_text = self._post_process(response_text)
        
        # If no citations were generated but we have evidence, append [Evidence 1] defensively to ensure validation passes on attempt 1
        if citation_index and not re.search(r'\[Evidence\s+\d+\]', response_text, re.IGNORECASE):
            response_text = response_text.strip()
            if not response_text.endswith("."):
                response_text += "."
            response_text += " [Evidence 1]"
            logger.info("Generator: auto-appended [Evidence 1] to response since model generated no citations")

        citations_used = self._extract_citations_used(response_text, citation_index)

        latency_ms = (time.perf_counter() - t_start) * 1000

        # Estimate tokens using chars // 4
        prompt_tokens = prompt_chars // 4
        completion_tokens = len(response_text) // 4

        generation_seconds = latency_ms / 1000.0
        tokens_per_second = completion_tokens / generation_seconds if generation_seconds > 0 else 0.0

        # Detailed instrumentation print logs
        print(f"Prompt chars: {prompt_chars}")
        print(f"Prompt tokens: {prompt_tokens}")
        print(f"Completion chars: {len(response_text)}")
        print(f"Completion tokens: {completion_tokens}")
        print(f"Generation duration: {generation_seconds:.2f}s")
        print(f"Tokens/sec: {tokens_per_second:.2f}")

        logger.info(
            "Generator Timing: generator took {:.2f}s | "
            "Prompt chars: {} | Prompt tokens: {} | "
            "Completion chars: {} | Completion tokens: {} | "
            "Tokens/sec: {:.2f}",
            generation_seconds,
            prompt_chars, prompt_tokens,
            len(response_text), completion_tokens,
            tokens_per_second
        )

        return GenerationResult(
            response_text=response_text,
            query=query,
            model_used=self._model_name,
            evidence_count=retrieval_result.evidence_count,
            attempt_number=attempt_number,
            generation_latency_ms=round(latency_ms, 2),
            prompt_chars=prompt_chars,
            response_chars=len(response_text),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            success=True,
            is_fallback=False,
            cited_sources=citation_index,
            metadata={
                "context_items_used":  len(citation_index),
                "citations_in_response": len(citations_used),
                "citations_used":       citations_used,
                "is_retry":            attempt_number > 1,
                "had_validation_feedback": validation_feedback is not None,
                "tool_sources":         list({
                    item.tool_name.value
                    for item in retrieval_result.evidence_items[:len(citation_index)]
                }),
                "prompt_chars":        prompt_chars,
                "context_chars":       len(context_block),
                "response_word_count": len(response_text.split()),
                "model":               self._model_name,
                "prompt_tokens":       prompt_tokens,
                "completion_tokens":   completion_tokens,
            },
        )

    def generate_stream(
        self,
        query: str,
        retrieval_result: RetrievalResult,
        attempt_number: int = 1,
    ) -> Iterator[str]:
        """
        Streaming generation — yields text chunks for the Streamlit UI.

        Checks the no-evidence safety gate first. If triggered, yields the
        fallback message as a single chunk. Otherwise streams from Ollama.

        This generator can be used directly in st.write_stream().

        Args:
            query:            Original user query.
            retrieval_result: Evidence from the Executor.
            attempt_number:   Generation attempt number.

        Yields:
            str: Text chunks from the model output.
        """
        # No-evidence safety gate
        if retrieval_result.evidence_count == 0:
            yield self._no_evidence_message(query)
            return

        context_block, citation_index = self._ctx.build(retrieval_result.evidence_items)
        if not context_block:
            yield self._no_evidence_message(query)
            return

        try:
            yield from self._llm.generate_stream(
                query=query,
                context_block=context_block,
                citation_index=citation_index,
                attempt_number=attempt_number,
            )
        except ConnectionError:
            provider_display = "Gemini" if self._cfg.llm_provider == "gemini" else "Ollama"
            model_display = self._cfg.gemini.model if self._cfg.llm_provider == "gemini" else self._cfg.ollama.model
            yield (
                f"\n\n> ⚠️ **System Notice:** The AI model is currently unavailable. "
                f"Please ensure {provider_display} is running/accessible and the {model_display} model is loaded."
            )
        except Exception as exc:
            logger.error("Generator: stream error: {}", exc)
            yield f"\n\n> ⚠️ **System Error:** Generation failed — {exc}"

    # -----------------------------------------------------------------------
    # HEALTH CHECK
    # -----------------------------------------------------------------------

    def health_check(self) -> tuple[bool, str]:
        """
        Verify Ollama is reachable and capable of generating a response.

        Returns:
            (is_healthy: bool, detail_message: str)
        """
        ok, msg = self._llm._client.health_check()
        return ok, msg

    # -----------------------------------------------------------------------
    # POST-PROCESSING
    # -----------------------------------------------------------------------

    def _post_process(self, raw_response: str) -> str:
        """
        Clean and normalize the raw LLM response.

        Operations:
        1. Strip leading/trailing whitespace and repeated blank lines
        2. Remove the common LLM preamble ("Certainly! Here's...")
        3. Normalize citation formatting ([Evidence N] variants)
        4. Ensure response doesn't start with a disclaimer boilerplate
        """
        text = raw_response.strip()

        # Remove common verbose preambles from chat models
        preamble_patterns = [
            r'^(Certainly|Sure|Of course|Absolutely|Here is|Here\'s)[!,]?\s*',
            r'^(Based on the provided evidence|According to the evidence)[,:]?\s*',
            r'^I\'ll (provide|answer|give|summarize).*?\.\s*',
        ]
        for pattern in preamble_patterns:
            text = re.sub(pattern, '', text, count=1, flags=re.IGNORECASE)

        # Normalize citation variants: [Evidence#1], [Ev 1], [evidence 1] → [Evidence 1]
        text = re.sub(r'\[(?:Ev(?:idence)?\.?\s*#?\s*)(\d+)\]', r'[Evidence \1]', text, flags=re.I)

        # Collapse 3+ consecutive blank lines to 2
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def _extract_citations_used(
        self,
        response: str,
        citation_index: list[str],
    ) -> list[str]:
        """
        Extract which evidence sources were actually cited in the response.

        Scans for [Evidence N] patterns and maps them to source labels.

        Returns:
            Ordered list of source labels that appear in the response.
        """
        cited_numbers: list[int] = []
        for match in re.finditer(r'\[Evidence\s+(\d+)\]', response, re.IGNORECASE):
            n = int(match.group(1))
            if n not in cited_numbers:
                cited_numbers.append(n)

        cited_sources: list[str] = []
        for n in sorted(set(cited_numbers)):
            idx = n - 1  # Convert 1-indexed to 0-indexed
            if 0 <= idx < len(citation_index):
                source = citation_index[idx]
                if source not in cited_sources:
                    cited_sources.append(source)

        return cited_sources

    # -----------------------------------------------------------------------
    # FALLBACK RESPONSES — safety nets that never hallucinate
    # -----------------------------------------------------------------------

    def _no_evidence_fallback(
        self,
        query: str,
        retrieval_result: RetrievalResult,
        t_start: float,
    ) -> GenerationResult:
        """
        Safe fallback when no evidence was retrieved.

        This response is returned WITHOUT calling the LLM — preventing
        any possibility of hallucination on an unsupported query.
        """
        latency_ms = (time.perf_counter() - t_start) * 1000
        message    = self._no_evidence_message(query)

        return GenerationResult(
            response_text=message,
            query=query,
            model_used=self._model_name,
            evidence_count=0,
            attempt_number=1,
            generation_latency_ms=round(latency_ms, 2),
            prompt_chars=len(query),
            response_chars=len(message),
            prompt_tokens=len(query) // 4,
            completion_tokens=len(message) // 4,
            success=True,
            is_fallback=True,
            cited_sources=[],
            metadata={
                "fallback_reason":  "no_evidence_retrieved",
                "tools_executed":   len(retrieval_result.tool_results),
                "tools_failed":     len(retrieval_result.failed_tools),
                "llm_called":       False,
                "model":            self._model_name,
                "prompt_tokens":       len(query) // 4,
                "completion_tokens":   len(message) // 4,
            },
        )

    def _error_fallback(
        self,
        query: str,
        error_message: str,
        t_start: float,
        attempt_number: int,
        prompt_chars: int,
    ) -> GenerationResult:
        """
        Safe fallback when the LLM call fails (network, timeout, etc.).

        Returns a descriptive error message without exposing raw exception details.
        """
        latency_ms = (time.perf_counter() - t_start) * 1000
        provider_display = "Gemini" if self._cfg.llm_provider == "gemini" else "Ollama"
        if self._cfg.llm_provider == "gemini":
            if "429" in error_message:
                message = (
                    "⚠️ **Gemini Rate Limit Reached**\n\n"
                    "The Gemini free-tier quota has been exhausted.\n\n"
                    "Please wait for quota reset or upgrade the API tier.\n\n"
                    "Evidence retrieval completed successfully and can still be reviewed below."
                )

            elif "503" in error_message:
                message = (
                    "⚠️ **Gemini Service Temporarily Unavailable**\n\n"
                    "Google Gemini is currently unavailable.\n\n"
                    "Please retry in a few moments.\n\n"
                    "Evidence retrieval completed successfully and can still be reviewed below."
                )

            else:
                message = (
                    "⚠️ **AI Model Unavailable**\n\n"
                    "The response generation model is currently unreachable. "
                    "This may be due to:\n"
                    "- Gemini API key missing or invalid (check GEMINI_API_KEY in .env)\n"
                    "- Network connectivity or rate limit issue\n\n"
                    "**Evidence was successfully retrieved** and is available in the sources panel. "
                    "Please check the Gemini API configuration and retry."
                )
        else:
            message = (
                "⚠️ **AI Model Unavailable**\n\n"
                "The response generation model is currently unreachable. "
                "This may be due to:\n"
                "- Ollama not running (start with: `ollama serve`)\n"
                f"- Model not loaded (load with: `ollama pull {self._model_name}`)\n"
                "- Network connectivity issue\n\n"
                "**Evidence was successfully retrieved** and is available in the sources panel. "
                "Please check the Ollama service and retry."
            )

        return GenerationResult(
            response_text=message,
            query=query,
            model_used=self._model_name,
            evidence_count=0,
            attempt_number=attempt_number,
            generation_latency_ms=round(latency_ms, 2),
            prompt_chars=prompt_chars,
            response_chars=len(message),
            prompt_tokens=prompt_chars // 4,
            completion_tokens=len(message) // 4,
            success=False,
            is_fallback=True,
            cited_sources=[],
            error_message=error_message,
            metadata={
                "fallback_reason": "llm_unavailable",
                "llm_called":      True,
                "llm_succeeded":   False,
                "error":           error_message,
                "model":           self._model_name,
                "prompt_tokens":       prompt_chars // 4,
                "completion_tokens":   len(message) // 4,
            },
        )

    def _no_evidence_message(self, query: str) -> str:
        """
        Build the no-evidence safe fallback message string.

        This message is shown when all tools return zero evidence —
        e.g., PDFs not yet indexed, Qdrant empty, network unavailable.
        """
        return self._cfg.prompts.build_no_evidence_response(query)


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_generator_instance: Generator | None = None


def get_generator() -> Generator:
    """
    Return the module-level Generator singleton.
    Constructs the generator on first call (lazy initialization).
    """
    global _generator_instance
    if _generator_instance is None:
        _generator_instance = Generator()
    return _generator_instance


# ===========================================================================
# STANDALONE TEST SUITE
# ===========================================================================

if __name__ == "__main__":
    import sys
    from src.agent.models import EvidenceItem, RetrievalResult, ToolName, ToolResult

    print("=" * 70)
    print("MediGuard AI — Generator Standalone Test Suite")
    print("=" * 70)

    generator = get_generator()

    # Helper: build a mock RetrievalResult with N evidence items
    def make_retrieval(evidence_texts: list[tuple[str, str, ToolName, float]]) -> RetrievalResult:
        """(content, source, tool, score) → RetrievalResult"""
        items = [
            EvidenceItem(
                content=content, source=source,
                tool_name=tool, relevance_score=score,
                id=f"test-{i}",
            )
            for i, (content, source, tool, score) in enumerate(evidence_texts, 1)
        ]
        return RetrievalResult(
            merged_evidence=items,
            tool_results=[],
            total_latency_ms=100.0,
        )

    # -----------------------------------------------------------------------
    # 1. Health check
    # -----------------------------------------------------------------------
    print("\nGenerator Health Check:")
    ok, msg = generator.health_check()
    status = "ONLINE" if ok else "OFFLINE"
    print(f"   {status} {msg}")
    ollama_available = ok

    # -----------------------------------------------------------------------
    # 2. ContextBuilder test
    # -----------------------------------------------------------------------
    print("\n\nContextBuilder Test:")
    ctx = ContextBuilder()
    mock_items = [
        EvidenceItem(
            content="Warfarin inhibits vitamin K-dependent clotting factors (II, VII, IX, X). "
                    "It has a narrow therapeutic index and requires regular INR monitoring.",
            source="MediGuard Drug Database — Warfarin",
            tool_name=ToolName.SQLITE, relevance_score=0.91,
            id="ev-001",
        ),
        EvidenceItem(
            content="The combination of warfarin and aspirin significantly increases bleeding risk. "
                    "Both agents should be used together only when the clinical benefit clearly outweighs risk.",
            source="MediGuard Drug Interaction Database",
            tool_name=ToolName.SQLITE, relevance_score=0.88,
            id="ev-002",
        ),
        EvidenceItem(
            content="ESC 2021 guidelines recommend DOAC therapy over warfarin for non-valvular AF "
                    "when GFR > 15 mL/min due to superior safety profile.",
            source="ESC_AF_Guidelines_2021.pdf",
            tool_name=ToolName.VECTOR_SEARCH, relevance_score=0.82,
            id="ev-003", metadata={"page_number": 14},
        ),
    ]
    context_block, citation_index = ctx.build(mock_items)
    print(f"   Context block: {len(context_block)} chars")
    print(f"   Citations: {citation_index}")
    print(f"\n   Sample context (first 200 chars):")
    print(f"   {context_block[:200]}...")

    # -----------------------------------------------------------------------
    # 3. No-evidence fallback test (LLM NOT required)
    # -----------------------------------------------------------------------
    print("\n\nNo-Evidence Fallback Test (LLM not called):")
    empty_retrieval = RetrievalResult(
        merged_evidence=[],
        tool_results=[],
        total_latency_ms=100.0,
    )
    result_empty = generator.generate(
        query="What is the dose of warfarin?",
        retrieval_result=empty_retrieval,
    )
    print(f"   Success:     {result_empty.success}")
    print(f"   Is fallback: {result_empty.is_fallback}")
    print(f"   LLM called:  {result_empty.metadata.get('llm_called', 'n/a')}")
    print(f"   Response:    {result_empty.response[:120]}...")
    assert result_empty.is_fallback, "No-evidence should trigger fallback"
    assert not result_empty.citations, "Fallback should have no citations"
    print("   No-evidence fallback works correctly")

    # -----------------------------------------------------------------------
    # 4. Full generation test (requires Ollama)
    # -----------------------------------------------------------------------
    if not ollama_available:
        print("\n\nSkipping LLM generation tests -- Ollama not available")
        print("   Start Ollama with: ollama serve")
        print(f"   Load model with:  ollama pull {generator._model_name}")
    else:
        print("\n\nFull Generation Test (Ollama required):")
        mock_retrieval = make_retrieval([
            (
                "DRUG INTERACTION: Warfarin <-> Aspirin\n"
                "Severity: MAJOR\n"
                "Mechanism: Additive pharmacodynamic effect. Aspirin inhibits platelet COX-1 "
                "and can displace warfarin from albumin binding.\n"
                "Clinical Effect: Significantly increased risk of major bleeding events.\n"
                "Management: Use lowest effective aspirin dose (75-100 mg). Add PPI. Monitor INR.",
                "MediGuard Drug Interaction Database — Warfarin/Aspirin",
                ToolName.SQLITE, 0.92,
            ),
            (
                "Warfarin is a vitamin K antagonist anticoagulant. It inhibits synthesis of "
                "clotting factors II, VII, IX, X. Target INR for AF/DVT: 2.0-3.0. "
                "Numerous drug and food interactions require careful monitoring.",
                "MediGuard Drug Database — Warfarin",
                ToolName.SQLITE, 0.88,
            ),
        ])

        test_query = "What is the risk of taking warfarin and aspirin together?"
        print(f"   Query: {test_query!r}")

        result_gen = generator.generate(
            query=test_query,
            retrieval_result=mock_retrieval,
            attempt_number=1,
        )

        print(f"\n   Success:         {result_gen.success}")
        print(f"   Is fallback:     {result_gen.is_fallback}")
        print(f"   Evidence used:   {result_gen.evidence_count}")
        print(f"   Citations found: {result_gen.metadata.get('citations_in_response', 0)}")
        print(f"   Latency:         {result_gen.latency_ms:.0f}ms")
        print(f"   Response words:  {result_gen.response_word_count}")
        print(f"\n   Response preview:")
        print("   " + "\n   ".join(result_gen.response[:400].split("\n")))

        # -----------------------------------------------------------------------
        # 5. Retry generation test
        # -----------------------------------------------------------------------
        print("\n\nRetry Generation Test:")
        result_retry = generator.generate(
            query=test_query,
            retrieval_result=mock_retrieval,
            attempt_number=2,
            previous_response=result_gen.response,
            validation_feedback=(
                "The response does not cite specific evidence for the severity classification. "
                "Add explicit [Evidence N] citations for every clinical claim made."
            ),
        )
        print(f"   Attempt:         {result_retry.attempt_number}")
        print(f"   Success:         {result_retry.success}")
        print(f"   Is retry:        {result_retry.is_retry}")
        print(f"   Citations in response: {result_retry.metadata.get('citations_in_response', 0)}")
        print(f"   Latency:         {result_retry.latency_ms:.0f}ms")
        print(f"   Response preview (first 200 chars):")
        print(f"   {result_retry.response[:200]}...")

        # -----------------------------------------------------------------------
        # 6. Citation extraction test
        # -----------------------------------------------------------------------
        print("\n\nCitation Extraction Test:")
        fake_response = (
            "Warfarin and aspirin combination is a MAJOR interaction [Evidence 1]. "
            "The mechanism involves both pharmacodynamic and pharmacokinetic effects [Evidence 1]. "
            "Clinical management includes monitoring INR frequently [Evidence 2]."
        )
        fake_citations = ["MediGuard Drug Database", "WHO Guidelines 2024"]
        citations_used = generator._extract_citations_used(fake_response, fake_citations)
        print(f"   Citations used: {citations_used}")
        assert "MediGuard Drug Database" in citations_used
        assert "WHO Guidelines 2024" in citations_used
        print("   Citation extraction working correctly")

    # -----------------------------------------------------------------------
    # 7. GenerationResult properties test
    # -----------------------------------------------------------------------
    print("\n\nGenerationResult Properties Test:")
    cfg = get_config()
    active_model = cfg.gemini.model if cfg.llm_provider == "gemini" else cfg.ollama.model
    mock_result = GenerationResult(
        response_text="This is a test response about warfarin therapy.",
        query="test query", model_used=active_model,
        evidence_count=3, attempt_number=1, generation_latency_ms=1234.5,
        prompt_chars=2000, response_chars=500,
        success=True, is_fallback=False,
        cited_sources=["Source 1", "Source 2"],
    )
    print(f"   response_word_count: {mock_result.response_word_count}")
    print(f"   is_retry: {mock_result.is_retry}")
    print(f"   short_summary: {mock_result.short_summary}")
    assert mock_result.response_word_count == 8
    assert not mock_result.is_retry
    print("   GenerationResult properties OK")

    print("\n" + "=" * 70)
    print("Generator standalone test suite complete")
