"""Tests for ProductClassifier, ModuleRouter, and CoordinatorAgent."""

from app.core.session import SessionStore
from app.modules.phones import PhonesModuleAgent
from app.modules.phones.schemas import (
    BranchProgressFlags,
    GeminiBranchOutput,
    GeminiExtractedPhonePreferences,
    GeminiModeDetectionOutput,
)
from app.orchestrator.conversation_flow import ConversationFlow, _CoordinatorDynamicReply
from app.orchestrator.coordinator import CoordinatorAgent
from app.orchestrator.module_router import ModuleRouter
from app.orchestrator.product_classifier import ProductClassifier, _LLMCategoryOutput
from app.shared.response_schema import ChatRequest, ConversationStatus, QuestionType, SearchMode
from tests.conftest import FakeLLMService, RecordedLLMCall


def _coordinator_llm_handler(call: RecordedLLMCall):
    if call.response_schema is _LLMCategoryOutput:
        if "fotos" in call.user_prompt.lower() or "llamar" in call.user_prompt.lower():
            return _LLMCategoryOutput(category="phones")
        return _LLMCategoryOutput(category=None)

    if call.response_schema is _CoordinatorDynamicReply:
        return _CoordinatorDynamicReply(
            message=f"Respuesta dinámica para: {call.user_prompt}",
            current_question="¿Deseas buscar un smartphone?",
            suggested_options=[],
        )

    if call.response_schema is GeminiModeDetectionOutput:
        return GeminiModeDetectionOutput(
            detected_mode=SearchMode.FEATURE_BASED,
            confidence="high",
            clarification_message="Entendido.",
            extracted_preferences=GeminiExtractedPhonePreferences(use_cases=["fotografía"]),
        )

    return GeminiBranchOutput(
        assistant_message="¿Qué tipo de fotos sueles tomar más?",
        current_question="¿Qué tipo de fotografía prefieres?",
        question_type=QuestionType.SINGLE_CHOICE,
        extracted_preferences=GeminiExtractedPhonePreferences(use_cases=["fotografía"]),
        progress=BranchProgressFlags(use_cases_understood=True),
    )


def _build_test_coordinator(llm: FakeLLMService | None = None) -> CoordinatorAgent:
    fake = llm or FakeLLMService(_coordinator_llm_handler)
    return CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=fake),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=fake)]),
        flow=ConversationFlow(llm_service=fake),
    )


def test_coordinator_identifies_and_routes_phones_with_history() -> None:
    llm = FakeLLMService(_coordinator_llm_handler)
    coordinator = _build_test_coordinator(llm)

    first = coordinator.process_message(
        ChatRequest(message="Necesito algo para tomar buenas fotos y llamar")
    )

    assert first.category == "phones"
    assert first.search_mode == SearchMode.FEATURE_BASED
    assert first.status == ConversationStatus.COLLECTING_PREFERENCES

    second = coordinator.process_message(
        ChatRequest(session_id=first.session_id, message="Fotos de noche")
    )
    assert second.session_id == first.session_id
    # Verify conversation history from turn 1 is passed to Gemini on turn 2.
    last_call = llm.calls[-1]
    assert len(last_call.history) == 2
    assert last_call.history[0]["role"] == "user"
    assert last_call.history[1]["role"] == "assistant"


def test_coordinator_handles_unimplemented_allowed_categories_dynamically() -> None:
    coordinator = _build_test_coordinator()

    for query, expected_cat in [
        ("Busco una Laptop", "computers"),
        ("Quiero una PC Gamer (ensamble)", "computers"),
        ("Me interesa una motocicleta eléctrica", "electric_motorcycles"),
        ("Necesito una Smart TV", "smart_tv"),
        ("Busco audífonos", "accessories"),
    ]:
        response = coordinator.process_message(ChatRequest(message=query))
        assert response.category == expected_cat
        assert response.status == ConversationStatus.UNSUPPORTED_CATEGORY
        assert response.results == []
        assert response.needs_clarification is True


def test_coordinator_handles_other_and_unclassified_messages_without_error() -> None:
    coordinator = _build_test_coordinator()

    other_resp = coordinator.process_message(ChatRequest(message="Otro"))
    assert other_resp.category == "other"
    assert other_resp.status == ConversationStatus.UNSUPPORTED_CATEGORY

    unknown_resp = coordinator.process_message(ChatRequest(message="Hola buenos días"))
    assert unknown_resp.category is None
    assert unknown_resp.status == ConversationStatus.AWAITING_CATEGORY
    assert len(unknown_resp.suggested_options) >= 2
