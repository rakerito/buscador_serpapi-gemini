"""Tests for contextual category classification distinguishing devices from features."""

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
from app.orchestrator.product_classifier import ProductClassifier
from app.shared.response_schema import ChatRequest, ConversationStatus, QuestionType, SearchMode
from tests.conftest import FakeLLMService, RecordedLLMCall


def test_contextual_classification_examples() -> None:
    classifier = ProductClassifier()

    cases = [
        ("Quiero un celular con pantalla AMOLED", "phones"),
        ("Busco un teléfono con pantalla OLED", "phones"),
        ("Quiero un celular con buena resolución", "phones"),
        ("Necesito una televisión AMOLED", "smart_tv"),
        ("Busco una pantalla para mi computadora", "smart_tv"),
        ("Quiero un celular con buena cámara", "phones"),
        ("Necesito un teléfono con batería de larga duración", "phones"),
        ("Quiero una laptop con pantalla OLED", "computers"),
    ]
    for text, expected in cases:
        result = classifier.classify(text)
        assert result.category == expected, f"Failed for {text!r}: got {result.category}"


def test_followup_feature_message_stays_in_active_phones_context() -> None:
    def handler(call: RecordedLLMCall):
        if call.response_schema is _CoordinatorDynamicReply:
            return _CoordinatorDynamicReply(message="Hola", current_question="¿Qué buscas?")
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.FEATURE_BASED,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(use_cases=["gaming"]),
            )
        return GeminiBranchOutput(
            assistant_message="Perfecto, buscaremos celular con pantalla AMOLED para jugar.",
            question_type=QuestionType.FREE_TEXT,
            extracted_preferences=GeminiExtractedPhonePreferences(
                must_have_features=["pantalla AMOLED"]
            ),
            progress=BranchProgressFlags(use_cases_understood=True),
        )

    llm = FakeLLMService(handler)
    coordinator = CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=llm)]),
        flow=ConversationFlow(llm_service=llm),
    )

    first = coordinator.process_message(ChatRequest(message="Quiero un celular para jugar"))
    assert first.category == "phones"

    second = coordinator.process_message(
        ChatRequest(session_id=first.session_id, message="Que tenga pantalla AMOLED")
    )
    assert second.category == "phones"
    assert "pantalla AMOLED" in second.collected_preferences["must_have_features"]

    # Explicit category switch still works when user asks for a laptop.
    third = coordinator.process_message(
        ChatRequest(session_id=first.session_id, message="Mejor quiero una laptop con pantalla OLED")
    )
    assert third.category == "computers"
    assert third.status == ConversationStatus.UNSUPPORTED_CATEGORY

