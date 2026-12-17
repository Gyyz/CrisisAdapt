"""
Base Agent class with structured error handling, logging, and fallback support.
"""
import json
import logging
from typing import Dict, Any, Optional, List
from core.llm_client import LLMClient, LLMClientError

logger = logging.getLogger(__name__)


class BaseAgent:
    """
    Base class for all pipeline stage agents.

    Provides:
    - LLM invocation with structured error handling
    - JSON invocation with automatic fallback
    - Safe JSON field parsing utilities
    - Logging throughout the pipeline
    """

    def __init__(self, name: str, system_prompt: str = None):
        self.name = name
        self.system_prompt = system_prompt or self._get_default_system_prompt()
        self.llm_client = LLMClient()
        self._llm_available: Optional[bool] = None

    def _get_default_system_prompt(self) -> str:
        return (
            "You are a professional crisis response assistant. Your responsibility is to help analyze "
            "historical disaster data, provide preparation suggestions for new disasters, monitor media "
            "information, and summarize lessons learned after disasters end. "
            "Please provide analysis that is accurate, comprehensive, and practical."
        )

    @property
    def llm_available(self) -> bool:
        """Check and cache LLM availability."""
        if self._llm_available is None:
            self._llm_available = self.llm_client.is_available()
            if not self._llm_available:
                logger.info(f"[{self.name}] LLM not available, will use fallback logic")
        return self._llm_available

    def invoke(self, user_message: str, temperature: float = 0.7) -> str:
        """
        Invoke LLM to get response.

        Args:
            user_message: User message
            temperature: Temperature parameter

        Returns:
            LLM response string

        Raises:
            LLMClientError: If LLM call fails
        """
        logger.debug(f"[{self.name}] Invoking LLM (temp={temperature})")
        return self.llm_client.chat(
            message=user_message,
            system_prompt=self.system_prompt,
            temperature=temperature
        )

    def invoke_json(
        self,
        user_message: str,
        temperature: float = 0.3,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Invoke LLM and expect JSON response.

        Args:
            user_message: User message
            temperature: Temperature (lower for structured output)
            json_schema: Optional JSON-Schema dict. When supplied, forwarded to
                the backend as ``guided_json`` (vLLM) / ``format`` (Ollama) so
                the response is grammar-constrained. Strongly recommended for
                small models (≤3B) where free-form JSON compliance is unreliable.

        Returns:
            Parsed JSON response, or {"raw_response": ..., "error": ...} on failure
        """
        logger.debug(f"[{self.name}] Invoking LLM for JSON response (guided={json_schema is not None})")
        return self.llm_client.chat_with_json(
            message=user_message,
            system_prompt=self.system_prompt,
            temperature=temperature,
            json_schema=json_schema,
        )

    def invoke_json_or_fallback(
        self,
        prompt: str,
        fallback_fn,
        *fallback_args,
        temperature: float = 0.3,
        **fallback_kwargs,
    ) -> Any:
        """
        Try LLM JSON call; on failure, invoke fallback function.

        This eliminates the duplicated try-LLM-then-fallback pattern
        across all agent subclasses.

        Args:
            prompt: LLM prompt
            fallback_fn: Callable to invoke on LLM failure
            *fallback_args: Positional args for fallback
            temperature: LLM temperature
            **fallback_kwargs: Keyword args for fallback

        Returns:
            LLM result or fallback result
        """
        if not self.llm_available:
            logger.info(f"[{self.name}] LLM unavailable, using fallback directly")
            return fallback_fn(*fallback_args, **fallback_kwargs)

        result = self.invoke_json(prompt, temperature=temperature)

        if isinstance(result, dict) and "raw_response" in result:
            logger.warning(
                f"[{self.name}] LLM returned unparseable response, using fallback. "
                f"Error: {result.get('error', 'unknown')}"
            )
            return fallback_fn(*fallback_args, **fallback_kwargs)

        return result

    def format_crisis_info(self, crisis: Dict[str, Any]) -> str:
        """Format crisis information for display."""
        return (
            f"Crisis Name: {crisis.get('name', 'Unknown')}\n"
            f"Type: {crisis.get('type', 'Unknown')}\n"
            f"Start Date: {crisis.get('start_date', 'Unknown')}\n"
            f"End Date: {crisis.get('end_date', 'Unknown') or 'Ongoing'}\n"
            f"Location: {crisis.get('location', 'Unknown')}\n"
            f"Severity: {crisis.get('severity', 3)}/5\n"
            f"Description: {crisis.get('description', 'None')}"
        )

    # ── Safe JSON field parsing utilities ─────────────────────────

    @staticmethod
    def safe_parse_json_field(value: Any) -> Any:
        """
        Safely parse a field that might be a JSON string, list, dict, or plain string.
        Returns parsed value or original value.
        """
        if value is None:
            return None
        if isinstance(value, (list, dict)):
            return value
        if isinstance(value, str):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, ValueError):
                return value
        return value

    @staticmethod
    def safe_parse_json_list(value: Any) -> List:
        """Parse a field into a list, handling str/list/dict."""
        parsed = BaseAgent.safe_parse_json_field(value)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return list(parsed.values())
        if isinstance(parsed, str) and parsed.strip():
            return [parsed]
        return []
