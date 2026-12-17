"""Shared test fixtures and deterministic LLM mock for Stage 2 tests."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


@dataclass
class RecordedLLMCall:
    """Captures parameters passed to LLMService.generate_structured."""

    system_instruction: str
    user_prompt: str
    response_schema: type[BaseModel]
    history: list[dict[str, str]]
    temperature: float


class FakeLLMService:
    """In-memory mock implementing LLMService without external network calls."""

    def __init__(
        self,
        handler: Callable[[RecordedLLMCall], BaseModel],
        *,
        configured: bool = True,
    ) -> None:
        self._handler = handler
        self._configured = configured
        self.calls: list[RecordedLLMCall] = []

    @property
    def is_configured(self) -> bool:
        return self._configured

    def generate_structured(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[SchemaT],
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.4,
    ) -> SchemaT:
        call = RecordedLLMCall(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            response_schema=response_schema,
            history=list(history or []),
            temperature=temperature,
        )
        self.calls.append(call)
        result = self._handler(call)
        return response_schema.model_validate(result.model_dump())


class FakeShoppingSearchService:
    """In-memory mock implementing ShoppingSearchService without external SerpAPI calls."""

    def __init__(
        self,
        search_handler: Callable[[str, str | None], dict[str, Any]],
        *,
        detail_handler: Callable[[str], dict[str, Any]] | None = None,
        configured: bool = True,
    ) -> None:
        self._search_handler = search_handler
        self._detail_handler = detail_handler
        self._configured = configured
        self.search_calls: list[tuple[str, str | None]] = []
        self.detail_calls: list[str] = []

    @property
    def is_configured(self) -> bool:
        return self._configured

    def search_google_shopping(
        self,
        *,
        query: str,
        location: str | None = None,
        gl: str | None = None,
        hl: str | None = None,
        shoprs: str | None = None,
        session_id: str | None = None,
        origin: str = "search_strategy",
        operation_type: str = "main_search",
        reason: str = "search",
        bypass_cache: bool = False,
        telemetry: Any = None,
    ) -> dict[str, Any]:
        _ = (gl, hl, shoprs, session_id, origin, operation_type, reason, bypass_cache, telemetry)
        self.search_calls.append((query, location))
        return self._search_handler(query, location)

    def fetch_product_detail(
        self,
        endpoint_url: str,
        *,
        session_id: str | None = None,
        origin: str = "enricher",
        reason: str = "finalist_enrichment",
        bypass_cache: bool = False,
        telemetry: Any = None,
    ) -> dict[str, Any]:
        _ = (session_id, origin, reason, bypass_cache, telemetry)
        self.detail_calls.append(endpoint_url)
        if self._detail_handler is None:
            return {}
        return self._detail_handler(endpoint_url)

