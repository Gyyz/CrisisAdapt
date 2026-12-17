"""
LLM Client - Connect to vLLM, Ollama, or any OpenAI-compatible API
====================================================================
Auto-detects backend (vLLM/OpenAI-compatible vs Ollama).
Robust JSON parsing, configurable retries, structured error handling.

Per-call options (``call_options``) let one caller, such as a request of the
web demo, run without any model (rules only) or with a shorter timeout that
is not retried, without changing the settings of other callers (the
evaluation keeps config.LLM_TIMEOUT and config.LLM_MAX_RETRIES).
"""
import contextlib
import contextvars
import time
import os
import json
import re
import logging
import requests
from typing import Optional, Dict, Any, List
import config

logger = logging.getLogger(__name__)

# Options for the model calls made in the current context (thread or request):
# rules_only  no call reaches the model; every stage takes its rule path.
# timeout     seconds per call instead of config.LLM_TIMEOUT.
# fail_fast   a timed-out call is not retried and marks the server down, so
#             the remaining stages fall back to rules at once.
_CALL_OPTIONS: contextvars.ContextVar = contextvars.ContextVar("llm_call_options", default=None)
RULES_ONLY_ERROR = "rules only: no language model was called"


@contextlib.contextmanager
def call_options(rules_only: bool = False, timeout: Optional[float] = None, fail_fast: Optional[bool] = None):
    """Apply per-call options to every model call made inside the block."""
    token = _CALL_OPTIONS.set({"rules_only": bool(rules_only), "timeout": timeout, "fail_fast": fail_fast})
    try:
        yield
    finally:
        _CALL_OPTIONS.reset(token)


def _options() -> Dict[str, Any]:
    return _CALL_OPTIONS.get() or {}


def rules_only_active() -> bool:
    """True inside ``call_options(rules_only=True)``."""
    return bool(_options().get("rules_only"))


class LLMClientError(Exception):
    """Raised when LLM call fails after retries."""
    pass


class LLMClient:
    # Class-level flag: once we confirm the server is unreachable, skip
    # retries for all subsequent calls until is_available() succeeds.
    _server_confirmed_down = False
    _down_since = 0.0
    RETRY_AFTER_SECONDS = 30  # a server marked down is tried again after this long

    @classmethod
    def _mark_down(cls):
        cls._server_confirmed_down = True
        cls._down_since = time.time()

    @classmethod
    def _is_marked_down(cls) -> bool:
        """True while a recent connection failure should be trusted. The mark
        expires, so a server that starts later or recovers is used again
        without restarting the application."""
        if cls._server_confirmed_down and time.time() - cls._down_since > cls.RETRY_AFTER_SECONDS:
            cls._server_confirmed_down = False
        return cls._server_confirmed_down

    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = (base_url or config.LLM_BASE_URL).rstrip("/")
        self.model = model or config.LLM_MODEL
        self.timeout = getattr(config, 'LLM_TIMEOUT', 120)
        self.max_retries = getattr(config, 'LLM_MAX_RETRIES', 2)
        self._backend = None  # "ollama" or "openai", auto-detected

    def _detect_backend(self) -> str:
        """Auto-detect whether backend is Ollama or OpenAI-compatible (vLLM).

        Detection priority:
        1. URL contains '/v1' → OpenAI-compatible (vLLM), no probe needed
        2. Probe /v1/models → OpenAI-compatible
        3. Probe /api/tags → Ollama
        4. Fallback → OpenAI-compatible (since vLLM is the default backend)
        """
        if self._backend:
            return self._backend

        # If URL explicitly has /v1, it's OpenAI-compatible (vLLM)
        if "/v1" in self.base_url:
            self._backend = "openai"
            return "openai"

        # Try OpenAI-compatible endpoint first (vLLM is default)
        try:
            r = requests.get(f"{self.base_url}/v1/models", timeout=5)
            if r.status_code == 200:
                self._backend = "openai"
                return "openai"
        except Exception:
            pass

        # Try Ollama endpoint
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if r.status_code == 200:
                self._backend = "ollama"
                return "ollama"
        except Exception:
            pass

        # Default to openai-compatible (vLLM is the experiment default)
        self._backend = "openai"
        return "openai"

    def _build_request(
        self,
        messages: list,
        temperature: float,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> tuple:
        """Build (url, payload) for the detected backend.

        If ``json_schema`` is supplied, attach the appropriate constrained-decoding
        directive: vLLM honors ``extra_body.guided_json`` (and falls back to the
        OpenAI ``response_format`` shape), while Ollama supports the simpler
        ``format: "json"`` flag plus an inline schema in newer versions.
        """
        backend = self._detect_backend()
        base = self.base_url.rstrip("/")

        if backend == "openai":
            # Avoid double /v1 if base_url already ends with /v1
            if base.endswith("/v1"):
                url = f"{base}/chat/completions"
            else:
                url = f"{base}/v1/chat/completions"
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": config.LLM_MAX_TOKENS,
                "stream": False,
            }
            # Optional fixed sampling seed (LLM_SEED) for repeatable runs.
            if os.environ.get("LLM_SEED", "").strip().lstrip("-").isdigit():
                payload["seed"] = int(os.environ["LLM_SEED"])
            if json_schema is not None:
                # vLLM-specific: enforces grammar-constrained decoding so even
                # 0.5B / 1.5B models cannot emit malformed JSON.
                payload["guided_json"] = json_schema
                # OpenAI-spec form for backends that ignore guided_json.
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": json_schema.get("title", "response"),
                        "schema": json_schema,
                        "strict": True,
                    },
                }
        else:
            url = f"{base}/api/chat"
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "stream": False,
            }
            if json_schema is not None:
                # Ollama 0.5+ accepts a JSON-Schema dict directly in `format`.
                payload["format"] = json_schema

        return url, payload

    def _extract_content(self, result: dict) -> str:
        """Extract text content from response (handles both Ollama and OpenAI formats)."""
        # OpenAI format: {"choices": [{"message": {"content": "..."}}]}
        choices = result.get("choices")
        if choices and isinstance(choices, list):
            return choices[0].get("message", {}).get("content", "")

        # Ollama format: {"message": {"content": "..."}}
        return result.get("message", {}).get("content", "")

    def chat(
        self,
        message: str,
        system_prompt: str = None,
        temperature: float = 0.7,
        retries: int = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Send chat request to LLM with retry logic.
        Auto-detects Ollama vs OpenAI-compatible (vLLM) backend.

        Args:
            message: User message
            system_prompt: System prompt
            temperature: Temperature parameter
            retries: Number of retries (defaults to self.max_retries)

        Returns:
            LLM response text

        Raises:
            LLMClientError: If all retries exhausted
        """
        retries = retries if retries is not None else self.max_retries
        opts = _options()
        if opts.get("rules_only"):
            raise LLMClientError(RULES_ONLY_ERROR)
        timeout = opts.get("timeout") or self.timeout
        fail_fast = opts.get("fail_fast")
        if fail_fast is None:
            fail_fast = getattr(config, "LLM_FAIL_FAST", False)

        # Fast-fail if we already know the server is unreachable
        if LLMClient._is_marked_down():
            raise LLMClientError(
                f"LLM server at {self.base_url} previously confirmed unreachable. "
                f"Call is_available() to reset."
            )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": message})

        url, payload = self._build_request(messages, temperature, json_schema=json_schema)
        switched_backend = False  # track if we already tried the other API

        last_error = None
        for attempt in range(retries + 1):
            try:
                logger.debug(
                    f"LLM call attempt {attempt + 1}/{retries + 1} "
                    f"to {self.model} via {self._backend}"
                )
                response = requests.post(url, json=payload, timeout=timeout)
                response.raise_for_status()

                result = response.json()
                choices = result.get("choices") or [{}]
                if choices[0].get("finish_reason") == "length":
                    logger.warning("LLM output truncated at the token limit (finish_reason=length)")
                content = self._extract_content(result)
                if content:
                    return content
                else:
                    last_error = LLMClientError("Empty response from LLM")
                    logger.warning(f"Empty LLM response on attempt {attempt + 1}")

            except requests.exceptions.Timeout:
                last_error = LLMClientError(f"LLM request timeout ({timeout}s)")
                logger.warning(f"Timeout on attempt {attempt + 1}")
                if fail_fast:
                    # A server that hangs is treated like one that is down:
                    # no retry, and the next stages skip the model for a while.
                    LLMClient._mark_down()
                    break
            except requests.exceptions.ConnectionError:
                LLMClient._mark_down()
                last_error = LLMClientError(
                    f"Cannot connect to LLM at {self.base_url}. "
                    f"Is the server running? (backend={self._backend})"
                )
                logger.info(f"LLM server unreachable: fast-fail enabled for subsequent calls")
                break  # No point retrying connection errors
            except requests.exceptions.HTTPError as e:
                status_code = getattr(e.response, 'status_code', None)

                # 404 on Ollama /api/chat → try OpenAI /v1/chat/completions once
                if status_code == 404 and not switched_backend:
                    alt = "openai" if self._backend == "ollama" else "ollama"
                    logger.info(
                        f"{self._backend} endpoint returned 404, "
                        f"trying {alt}-compatible endpoint..."
                    )
                    self._backend = alt
                    switched_backend = True
                    url, payload = self._build_request(messages, temperature, json_schema=json_schema)
                    continue  # retry immediately with new endpoint

                # 404 after already switching → both endpoints fail, stop retrying
                if status_code == 404 and switched_backend:
                    last_error = LLMClientError(
                        f"Model '{self.model}' not found on either Ollama or "
                        f"OpenAI-compatible endpoint at {self.base_url}. "
                        f"Check that the model is loaded/pulled."
                    )
                    logger.warning(f"Model not found on either endpoint, giving up")
                    break

                body = getattr(e.response, "text", "") or ""
                last_error = LLMClientError(f"HTTP error: {e} {body[:300]}")
                logger.warning(f"HTTP error on attempt {attempt + 1}: {e} {body[:300]}")
                # With a fixed seed a retry would repeat the same generation and
                # the same failure (constrained decoding can reject an early
                # end-of-text token), so each retry moves to the next seed.
                if status_code and status_code >= 500 and isinstance(payload, dict) and "seed" in payload:
                    payload["seed"] += 1

            except Exception as e:
                last_error = LLMClientError(f"Unexpected error: {e}")
                logger.warning(f"Unexpected error on attempt {attempt + 1}: {e}")

        raise last_error

    def chat_safe(
        self,
        message: str,
        system_prompt: str = None,
        temperature: float = 0.7,
        model: str = None,
    ) -> str:
        """
        Like chat() but returns error string instead of raising.

        Args:
            message: User message
            system_prompt: System prompt
            temperature: Temperature parameter
            model: Override model name for this call (e.g. for baseline experiments)
        """
        if rules_only_active():
            return f"Error: {RULES_ONLY_ERROR}"
        # Fast-fail silently if server already confirmed down
        if LLMClient._is_marked_down():
            return f"Error: LLM server at {self.base_url} unreachable (skipped)"

        original_model = self.model
        try:
            if model:
                self.model = model
            return self.chat(message, system_prompt, temperature)
        except LLMClientError as e:
            return f"Error: {e}"
        finally:
            self.model = original_model

    def chat_with_json(
        self,
        message: str,
        system_prompt: str = None,
        temperature: float = 0.3,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Send request and parse JSON from response.

        Uses lower default temperature (0.3) for structured output.
        Tries multiple extraction strategies for robustness.

        Args:
            message: User message
            system_prompt: System prompt
            temperature: Temperature parameter (lower = more deterministic)
            json_schema: Optional JSON-Schema dict. When provided, the request
                uses constrained decoding (vLLM ``guided_json`` /
                Ollama ``format``) so the output is guaranteed to validate.
                Falls back to free-form parsing if the backend ignores it.

        Returns:
            Parsed JSON dict/list, or {"raw_response": ..., "error": ...} on failure
        """
        if rules_only_active():
            return {"raw_response": "", "error": RULES_ONLY_ERROR}
        # Fast-fail silently if server already confirmed down
        if LLMClient._is_marked_down():
            msg = f"LLM server at {self.base_url} unreachable (skipped)"
            return {"raw_response": msg, "error": msg}

        if json_schema is not None:
            # When constrained decoding is on, the model is *forced* to produce
            # valid JSON. We still nudge it via the prompt for backends that
            # silently drop the schema directive.
            full_prompt = f"{message}\n\nReturn ONLY a JSON value matching the supplied schema. No prose."
        else:
            full_prompt = f"{message}\n\nReturn results in JSON format only. No markdown, no explanation."

        try:
            response = self.chat(
                full_prompt, system_prompt, temperature, json_schema=json_schema
            )
        except LLMClientError as e:
            logger.warning(f"LLM call failed for JSON request: {e}")
            return {"raw_response": str(e), "error": str(e)}

        parsed = self.parse_json_response(response)
        if isinstance(parsed, dict) and "raw_response" in parsed and json_schema is not None:
            # guided_json was requested but the response still didn't parse:
            # log explicitly so we can track how often the constraint was
            # silently ignored by the backend.
            logger.warning(
                "guided_json was requested but response did not parse as JSON; "
                "backend may not support constrained decoding."
            )
        return parsed

    @staticmethod
    def parse_json_response(response: str) -> Any:
        """
        Robustly extract JSON from an LLM response string.

        Tries multiple strategies:
        1. Direct parse (response is pure JSON)
        2. Extract from markdown code block
        3. Find outermost balanced braces/brackets
        4. Regex-based extraction as last resort
        """
        if not response or not response.strip():
            return {"raw_response": response, "error": "Empty response"}

        text = response.strip()

        # Strategy 1: Direct parse
        try:
            return json.loads(text)
        except (json.JSONDecodeError, RecursionError):  # RecursionError: pathologically nested output
            pass

        # Strategy 2: Extract from markdown code blocks ```json ... ```
        code_block_match = re.search(
            r'```(?:json)?\s*\n?([\s\S]*?)\n?\s*```', text
        )
        if code_block_match:
            try:
                return json.loads(code_block_match.group(1).strip())
            except (json.JSONDecodeError, RecursionError):  # RecursionError: pathologically nested output
                pass

        # Strategy 3: Find balanced outermost JSON object or array
        parsed = LLMClient._extract_balanced_json(text)
        if parsed is not None:
            return parsed

        # Strategy 4: Aggressive regex - find any {...} or [...]
        for pattern in [
            r'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})',
            r'(\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\])',
        ]:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except (json.JSONDecodeError, RecursionError):  # RecursionError: pathologically nested output
                    pass

        logger.warning(f"All JSON extraction strategies failed. Response starts with: {text[:100]}")
        return {"raw_response": response, "error": "Failed to parse JSON response"}

    @staticmethod
    def _extract_balanced_json(text: str) -> Any:
        """
        Find the outermost balanced JSON structure (object or array) in text.
        Handles nested braces/brackets correctly.
        """
        for open_char, close_char in [('{', '}'), ('[', ']')]:
            start = text.find(open_char)
            if start == -1:
                continue

            depth = 0
            in_string = False
            escape_next = False

            for i in range(start, len(text)):
                ch = text[i]

                if escape_next:
                    escape_next = False
                    continue

                if ch == '\\' and in_string:
                    escape_next = True
                    continue

                if ch == '"' and not escape_next:
                    in_string = not in_string
                    continue

                if in_string:
                    continue

                if ch == open_char:
                    depth += 1
                elif ch == close_char:
                    depth -= 1
                    if depth == 0:
                        candidate = text[start:i + 1]
                        try:
                            return json.loads(candidate)
                        except (json.JSONDecodeError, RecursionError):  # RecursionError: pathologically nested output
                            break

        return None

    def is_available(self) -> bool:
        """Check if the LLM service is reachable (vLLM or Ollama)."""
        base = self.base_url.rstrip("/")

        # If URL has /v1, only check OpenAI-compatible
        if "/v1" in base:
            models_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
            try:
                response = requests.get(models_url, timeout=5)
                if response.status_code == 200:
                    self._backend = "openai"
                    LLMClient._server_confirmed_down = False
                    return True
            except Exception:
                pass
            LLMClient._mark_down()
            return False

        # Try OpenAI-compatible (vLLM) first
        try:
            response = requests.get(f"{base}/v1/models", timeout=5)
            if response.status_code == 200:
                self._backend = "openai"
                LLMClient._server_confirmed_down = False
                return True
        except Exception:
            pass

        # Try Ollama
        try:
            response = requests.get(f"{base}/api/tags", timeout=5)
            if response.status_code == 200:
                self._backend = "ollama"
                LLMClient._server_confirmed_down = False
                return True
        except Exception:
            pass

        LLMClient._mark_down()
        return False


# Global LLM client instance
llm_client = LLMClient()
