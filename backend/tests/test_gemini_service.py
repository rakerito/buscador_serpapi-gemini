"""Tests for GeminiService error handling, configuration, and response validation."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from app.core.config import Settings
from app.core.llm_service import GeminiConfigurationError, GeminiService, GeminiServiceError


class _DummyOutput(BaseModel):
    answer: str


def test_gemini_service_raises_configuration_error_when_key_missing() -> None:
    service = GeminiService(Settings(gemini_api_key=""))
    assert service.is_configured is False

    with pytest.raises(GeminiConfigurationError):
        service.generate_structured(
            system_instruction="sys",
            user_prompt="hola",
            response_schema=_DummyOutput,
        )


def test_gemini_service_parses_valid_json_text_and_handles_invalid_json() -> None:
    service = GeminiService(Settings(gemini_api_key=""))

    parsed_ok = service._parse_response(
        response=SimpleNamespace(parsed=None, text='{"answer": "ok"}'),
        response_schema=_DummyOutput,
    )
    assert parsed_ok.answer == "ok"

    with pytest.raises(GeminiServiceError):
        service._parse_response(
            response=SimpleNamespace(parsed=None, text="not json"),
            response_schema=_DummyOutput,
        )

    with pytest.raises(GeminiServiceError):
        service._parse_response(
            response=SimpleNamespace(parsed=None, text=""),
            response_schema=_DummyOutput,
        )

