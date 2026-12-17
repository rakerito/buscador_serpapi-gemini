"""Tests for FastAPI app startup, health endpoint, and HTTP chat API."""

from fastapi.testclient import TestClient

from app.main import create_app
from app.modules.phones.schemas import (
    BranchProgressFlags,
    GeminiBranchOutput,
    GeminiExtractedPhonePreferences,
    GeminiModeDetectionOutput,
    GeminiSuggestedOption,
)
from app.orchestrator.conversation_flow import _CoordinatorDynamicReply
from app.shared.response_schema import QuestionType, SearchMode
from tests.conftest import FakeLLMService, RecordedLLMCall


def _api_llm_handler(call: RecordedLLMCall):
    if call.response_schema is _CoordinatorDynamicReply:
        return _CoordinatorDynamicReply(
            message="¡Hola! Soy Alonso de MXcomp. ¿Qué equipo buscas hoy?",
            current_question="¿Qué producto te interesa?",
            suggested_options=[],
        )
    if call.response_schema is GeminiModeDetectionOutput:
        if "quiero un celular" in call.user_prompt.lower():
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.UNSPECIFIED,
                confidence="low",
                clarification_message="Con gusto te ayudo. ¿Cómo prefieres buscar tu celular?",
                current_question="¿Cómo prefieres buscar tu celular?",
            )
        return GeminiModeDetectionOutput(
            detected_mode=SearchMode.MAX_BUDGET,
            confidence="high",
            clarification_message="Entendido.",
            extracted_preferences=GeminiExtractedPhonePreferences(
                max_budget=8000,
                currency="MXN",
            ),
        )
    return GeminiBranchOutput(
        assistant_message="¡Perfecto! ¿Qué es lo que más valoras en ese celular dentro de $8,000 MXN?",
        current_question="¿Qué priorizas más?",
        question_type=QuestionType.SINGLE_CHOICE,
        suggested_options=[
            GeminiSuggestedOption(id="cam", label="Cámara", value="Priorizo la cámara")
        ],
        extracted_preferences=GeminiExtractedPhonePreferences(
            max_budget=8000,
            currency="MXN",
        ),
        progress=BranchProgressFlags(budget_captured=True, currency_confirmed=True),
        can_search_now=False,
        needs_more_info=True,
    )


def test_health_endpoint_returns_ok_and_active_modules() -> None:
    app = create_app(llm_service=FakeLLMService(_api_llm_handler))
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "phones" in payload["active_modules"]


def test_welcome_endpoint_initializes_session_dynamically() -> None:
    app = create_app(llm_service=FakeLLMService(_api_llm_handler))
    client = TestClient(app)

    response = client.get("/api/chat/welcome")

    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"]
    assert payload["status"] == "welcome"
    assert payload["search_mode"] == "unspecified"
    assert "Alonso" in payload["message"]
    assert len(payload["suggested_options"]) >= 2


def test_chat_endpoint_routes_phone_message_and_preserves_session_and_mode() -> None:
    llm = FakeLLMService(_api_llm_handler)
    app = create_app(llm_service=llm)
    client = TestClient(app)

    first = client.post("/api/chat", json={"message": "Quiero un celular"})
    assert first.status_code == 200
    first_data = first.json()

    assert first_data["session_id"]
    assert first_data["category"] == "phones"
    assert first_data["status"] == "awaiting_mode"
    assert len(first_data["suggested_options"]) == 3

    second = client.post(
        "/api/chat",
        json={
            "session_id": first_data["session_id"],
            "message": "Quiero establecer un presupuesto máximo.",
            "search_mode": "max_budget",
        },
    )
    assert second.status_code == 200
    second_data = second.json()
    assert second_data["session_id"] == first_data["session_id"]
    assert second_data["category"] == "phones"
    assert second_data["search_mode"] == "max_budget"
    assert second_data["status"] == "collecting_preferences"
    assert second_data["results"] == []


def test_chat_endpoint_rejects_blank_message() -> None:
    app = create_app(llm_service=FakeLLMService(_api_llm_handler))
    client = TestClient(app)

    response = client.post("/api/chat", json={"message": "   "})
    assert response.status_code == 422


def test_cors_headers_allow_local_frontend() -> None:
    app = create_app(llm_service=FakeLLMService(_api_llm_handler))
    client = TestClient(app)

    response = client.options(
        "/api/chat",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
