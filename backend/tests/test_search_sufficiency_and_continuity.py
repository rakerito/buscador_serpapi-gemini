"""Tests for timing, preference delta preservation, exact/partial/none matches, and continuity."""

from app.core.session import SessionStore
from app.modules.phones import PhonesModuleAgent
from app.modules.phones.agent import _SearchOutcomeFeedback
from app.modules.phones.schemas import (
    BranchProgressFlags,
    ConstraintLevelEntry,
    GeminiBranchOutput,
    GeminiExtractedPhonePreferences,
    GeminiModeDetectionOutput,
    GeminiSuggestedOption,
)
from app.orchestrator.conversation_flow import ConversationFlow, _CoordinatorDynamicReply
from app.orchestrator.coordinator import CoordinatorAgent
from app.orchestrator.module_router import ModuleRouter
from app.orchestrator.product_classifier import ProductClassifier
from app.shared.response_schema import ChatRequest, ConversationStatus, QuestionType, SearchMode
from tests.conftest import FakeLLMService, FakeShoppingSearchService, RecordedLLMCall


def test_no_auto_search_while_still_asking_followup_question() -> None:
    """Reproduces the iPhone 16 Pro Max -> nuevo -> color question scenario:
    Alonso must NOT search on the turn where he asks about color!"""

    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is _CoordinatorDynamicReply:
            return _CoordinatorDynamicReply(message="Hola", current_question="¿Qué buscas?")
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Apple",
                    model="iPhone 16 Pro Max",
                ),
            )
        if call.response_schema is _SearchOutcomeFeedback:
            return _SearchOutcomeFeedback(
                message="Encontré opciones pero sin confirmar el color.",
                current_question="¿Ajustamos el color?",
            )

        msg = call.user_prompt.split("Mensaje nuevo del usuario:")[-1].lower()
        if "titanio blanco" in msg:
            return GeminiBranchOutput(
                assistant_message="Perfecto, busco el iPhone 16 Pro Max nuevo de 256 GB en titanio blanco.",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    color="titanio blanco",
                    storage_gb=256,
                ),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        if "nuevo" in msg:
            # Turn 2: condition captured, now Alonso asks for color -> MUST NOT auto-search yet!
            return GeminiBranchOutput(
                assistant_message="Entendido, equipo nuevo. ¿Qué color prefieres y qué capacidad (256 GB, 512 GB o 1 TB)?",
                current_question="¿Qué color prefieres?",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    condition="nuevo",
                    constraint_updates=[ConstraintLevelEntry(field="condition", level="required")],
                ),
                asked_topic="color_and_storage",
                is_asking_user=True,
                can_search_now=True,
                needs_more_info=True,
                needs_sufficiently_understood=False,
            )
        # Turn 1: product identified, asks condition
        return GeminiBranchOutput(
            assistant_message="¡Excelente! ¿Lo buscas nuevo o reacondicionado?",
            current_question="¿Nuevo o reacondicionado?",
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Apple",
                model="iPhone 16 Pro Max",
            ),
            asked_topic="condition",
            is_asking_user=True,
            can_search_now=True,
            needs_more_info=True,
            needs_sufficiently_understood=False,
        )

    def serp_handler(query: str, location: str | None):
        assert "titanio blanco" in query.lower()
        assert "256gb" in query.lower()
        assert "nuevo" in query.lower()
        return {
            "shopping_results": [
                {
                    "position": 1,
                    "title": "Apple iPhone 16 Pro Max 256GB Titanio Blanco Nuevo",
                    "product_id": "ip16pm-tb-256",
                    "source": "MacStore",
                    "product_link": "https://www.google.com/search?ibp=oshop&q=ip16pm",
                    "price": "$29,999.00",
                    "extracted_price": 29999.0,
                    "rating": 4.9,
                    "reviews": 120,
                }
            ]
        }

    llm = FakeLLMService(llm_handler)
    serp = FakeShoppingSearchService(serp_handler)
    coordinator = CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=llm, search_service=serp)]),
        flow=ConversationFlow(llm_service=llm),
    )

    t1 = coordinator.process_message(ChatRequest(message="Quiero un iPhone 16 Pro Max"))
    assert t1.search_executed is False
    assert len(serp.search_calls) == 0

    t2 = coordinator.process_message(ChatRequest(session_id=t1.session_id, message="Nuevo"))
    assert t2.search_executed is False  # Still asking about color/storage!
    assert len(serp.search_calls) == 0

    t3 = coordinator.process_message(
        ChatRequest(session_id=t1.session_id, message="De 256 GB en titanio blanco")
    )
    assert t3.search_executed is True
    assert t3.match_status == "exact"
    assert len(t3.results) == 1
    assert t3.results[0].color == "Titanio Blanco"
    assert t3.results[0].match_type == "exact"


def test_color_change_updates_only_color_invalidates_stale_results_and_handles_partial_and_none() -> None:
    """Covers:
    - Adding & modifying color (titanio blanco -> titanio negro) while keeping model, condition, storage.
    - Invalidating stale results when criteria change without search.
    - Partial match when requested color is missing/unverified, explaining explicitly which feature is missing.
    - Required vs flexible handling and 'none' when all results conflict with required constraint.
    """

    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is _CoordinatorDynamicReply:
            return _CoordinatorDynamicReply(message="Hola", current_question="¿Qué buscas?")
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Apple",
                    model="iPhone 16 Pro Max",
                    storage_gb=256,
                    color="titanio blanco",
                    condition="nuevo",
                ),
            )
        if call.response_schema is _SearchOutcomeFeedback:
            prompt_low = call.user_prompt.lower()
            if "match_status='none'" in prompt_low:
                return _SearchOutcomeFeedback(
                    message="No encontré opciones que cumplan tu requisito indispensable de color titanio blanco.",
                    current_question="¿Deseas mantener titanio blanco o explorar otro color?",
                    suggested_options=[
                        GeminiSuggestedOption(
                            id="keep",
                            label="Mantener titanio blanco",
                            value="Quiero seguir buscando solo titanio blanco",
                        ),
                        GeminiSuggestedOption(
                            id="black",
                            label="Probar en titanio negro",
                            value="Mejor búscalo en titanio negro",
                        ),
                    ],
                )
            return _SearchOutcomeFeedback(
                message="Encontré opciones que coinciden con iPhone 16 Pro Max, nuevo y 256 GB, pero no pude confirmar o encontrar el color titanio blanco.",
                current_question="¿Te interesa alguna alternativa o prefieres cambiar el color?",
                suggested_options=[
                    GeminiSuggestedOption(
                        id="switch_black",
                        label="Cambiar a titanio negro",
                        value="Mejor búscalo en titanio negro",
                    ),
                    GeminiSuggestedOption(
                        id="any_color",
                        label="Aceptar cualquier color",
                        value="Cualquier color está bien",
                    ),
                ],
            )

        msg = call.user_prompt.split("Mensaje nuevo del usuario:")[-1].lower()
        if "solo titanio blanco" in msg:
            return GeminiBranchOutput(
                assistant_message="Entendido, mantengo titanio blanco como indispensable.",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    constraint_updates=[ConstraintLevelEntry(field="color", level="required")],
                ),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        if "titanio negro" in msg:
            return GeminiBranchOutput(
                assistant_message="Actualicé el color a titanio negro manteniendo el iPhone 16 Pro Max nuevo de 256 GB.",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    color="titanio negro",
                    constraint_updates=[ConstraintLevelEntry(field="color", level="preferred")],
                ),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        if "cualquier color" in msg:
            return GeminiBranchOutput(
                assistant_message="Perfecto, descarto la restricción de color y busco el mejor iPhone 16 Pro Max nuevo de 256 GB.",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    clear_fields=["color"],
                    constraint_updates=[ConstraintLevelEntry(field="color", level="flexible")],
                ),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        if "buena cámara" in msg:
            return GeminiBranchOutput(
                assistant_message="El modelo mostrado cuenta con calificación 4.8.",
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        return GeminiBranchOutput(
            assistant_message="Buscando el iPhone 16 Pro Max nuevo, 256 GB en titanio blanco.",
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Apple",
                model="iPhone 16 Pro Max",
                storage_gb=256,
                color="titanio blanco",
                condition="nuevo",
            ),
            user_has_no_more_preferences=True,
            is_asking_user=False,
            can_search_now=True,
            needs_more_info=False,
            needs_sufficiently_understood=True,
        )

    def serp_handler(query: str, location: str | None):
        if "titanio negro" in query.lower():
            return {
                "shopping_results": [
                    {
                        "position": 1,
                        "title": "Apple iPhone 16 Pro Max 256GB Titanio Negro Nuevo",
                        "product_id": "ip16pm-black",
                        "source": "Liverpool",
                        "product_link": "https://www.google.com/search?ibp=oshop&q=black",
                        "price": "$28,999.00",
                        "extracted_price": 28999.0,
                        "rating": 4.8,
                    }
                ]
            }
        # For titanio blanco or no-color, return Titanio Desierto Nuevo (color mismatch when blanco is requested!)
        return {
            "shopping_results": [
                {
                    "position": 1,
                    "title": "Apple iPhone 16 Pro Max 256GB Titanio Desierto Nuevo",
                    "product_id": "ip16pm-desierto",
                    "source": "Coppel",
                    "product_link": "https://www.google.com/search?ibp=oshop&q=desierto",
                    "price": "$27,999.00",
                    "extracted_price": 27999.0,
                }
            ]
        }

    session_store = SessionStore()
    llm = FakeLLMService(llm_handler)
    serp = FakeShoppingSearchService(serp_handler)
    coordinator = CoordinatorAgent(
        session_store=session_store,
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=llm, search_service=serp)]),
        flow=ConversationFlow(llm_service=llm),
    )

    # 1. Request Titanio Blanco (preferred) -> SerpAPI only has Titanio Desierto -> PARTIAL match!
    r1 = coordinator.process_message(
        ChatRequest(message="iPhone 16 Pro Max nuevo 256 GB titanio blanco, no tengo más preferencias")
    )
    assert r1.search_executed is True
    assert r1.match_status == "partial"
    assert len(r1.results) == 1
    assert r1.results[0].match_type == "partial"
    assert "titanio blanco" in " ".join(r1.missing_criteria).lower()
    assert "titanio blanco" in r1.message.lower()

    # 2. User insists Titanio Blanco is INDISPENSABLE -> required constraint rejects Titanio Desierto -> NONE!
    r2 = coordinator.process_message(
        ChatRequest(session_id=r1.session_id, message="Quiero seguir buscando solo titanio blanco")
    )
    assert r2.search_executed is True
    assert r2.match_status == "none"
    assert r2.results == []
    assert r2.collected_preferences["color"] == "titanio blanco"
    assert r2.collected_preferences["constraint_levels"]["color"] == "required"

    # 3. User switches ONLY color to Titanio Negro -> keeps model/256GB/nuevo and finds EXACT match!
    r3 = coordinator.process_message(
        ChatRequest(session_id=r1.session_id, message="Mejor búscalo en titanio negro")
    )
    assert r3.search_executed is True
    assert r3.match_status == "exact"
    assert r3.collected_preferences["model"] == "iPhone 16 Pro Max"
    assert r3.collected_preferences["storage_gb"] == 256
    assert r3.collected_preferences["condition"] == "nuevo"
    assert r3.collected_preferences["color"] == "titanio negro"
    assert "titanio negro" in (r3.search_query or "").lower()
    assert len(r3.results) == 1
    assert r3.results[0].color == "Titanio Negro"

    # 4. Question about existing results does NOT trigger duplicate search
    calls_before = len(serp.search_calls)
    r4 = coordinator.process_message(
        ChatRequest(session_id=r1.session_id, message="¿Tiene buena cámara?")
    )
    assert r4.search_executed is False
    assert len(serp.search_calls) == calls_before

    # 5. User discards color preference ('clear_fields') -> signature changes, color becomes None
    r5 = coordinator.process_message(
        ChatRequest(session_id=r1.session_id, message="Cualquier color está bien")
    )
    assert r5.collected_preferences["color"] is None
    assert r5.search_executed is True
    assert r5.match_status == "exact"


def test_stale_results_invalidated_when_preferences_change_without_immediate_search() -> None:
    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Samsung",
                    model="Galaxy S25 Ultra",
                    storage_gb=256,
                ),
            )
        if "512" in call.user_prompt.lower():
            return GeminiBranchOutput(
                assistant_message="Actualicé a 512 GB. ¿Lo prefieres nuevo o reacondicionado?",
                current_question="¿Qué condición prefieres?",
                extracted_preferences=GeminiExtractedPhonePreferences(storage_gb=512),
                is_asking_user=True,
                can_search_now=True,
                needs_more_info=True,
                needs_sufficiently_understood=False,
            )
        return GeminiBranchOutput(
            assistant_message="Listo el S25 Ultra de 256 GB.",
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Samsung",
                model="Galaxy S25 Ultra",
                storage_gb=256,
            ),
            user_has_no_more_preferences=True,
            is_asking_user=False,
            can_search_now=True,
            needs_more_info=False,
            needs_sufficiently_understood=True,
        )

    store = SessionStore()
    llm = FakeLLMService(llm_handler)
    serp = FakeShoppingSearchService(
        lambda q, l: {
            "shopping_results": [
                {
                    "position": 1,
                    "title": "Samsung Galaxy S25 Ultra 256 GB",
                    "product_id": "s25-256",
                    "source": "Walmart",
                    "price": "$25,999.00",
                    "extracted_price": 25999.0,
                }
            ]
        }
    )
    coordinator = CoordinatorAgent(
        session_store=store,
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=llm, search_service=serp)]),
        flow=ConversationFlow(llm_service=llm),
    )

    first = coordinator.process_message(
        ChatRequest(message="Samsung Galaxy S25 Ultra 256 GB sin más preferencias")
    )
    assert first.search_executed is True
    assert len(store.get(first.session_id).last_results) == 1

    # User changes storage to 512 GB while Alonso asks condition -> stale 256 GB results cleared!
    second = coordinator.process_message(
        ChatRequest(session_id=first.session_id, message="Mejor de 512 GB")
    )
    assert second.search_executed is False
    session = store.get(first.session_id)
    assert session.last_results == []
    assert session.last_search_signature is None


def test_max_budget_and_feature_based_do_not_auto_search_on_first_turn() -> None:
    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            if "10 mil" in call.user_prompt.lower():
                return GeminiModeDetectionOutput(
                    detected_mode=SearchMode.MAX_BUDGET,
                    confidence="high",
                    clarification_message="Ok",
                    extracted_preferences=GeminiExtractedPhonePreferences(
                        max_budget=10000,
                        currency="MXN",
                        use_cases=["fotografía"],
                    ),
                )
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.FEATURE_BASED,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    use_cases=["gaming"],
                    must_have_features=["AMOLED", "buena batería"],
                ),
            )
        if call.response_schema is _SearchOutcomeFeedback:
            return _SearchOutcomeFeedback(
                message="Encontré opciones parciales; algunas especificaciones no vienen confirmadas en el título.",
                current_question="¿Deseas ajustar criterios?",
            )
        if "MAX_BUDGET" in call.system_instruction:
            if "priorizo" in call.user_prompt.lower():
                return GeminiBranchOutput(
                    assistant_message="Perfecto, buscaremos opciones dentro de $10,000 MXN enfocadas en fotografía.",
                    extracted_preferences=GeminiExtractedPhonePreferences(
                        priorities=["cámara"],
                        tradeoffs_accepted=["carga inalámbrica"],
                        condition="indiferente",
                    ),
                    is_asking_user=False,
                    needs_sufficiently_understood=True,
                    needs_more_info=False,
                    can_search_now=True,
                )
            return GeminiBranchOutput(
                assistant_message="Excelente, $10,000 MXN para fotografía. ¿Qué priorizas más y qué estarías dispuesto a sacrificar?",
                asked_topic="camera_priorities",
                is_asking_user=True,
                needs_sufficiently_understood=False,
                needs_more_info=True,
                can_search_now=True,
            )
        if "12 gb" in call.user_prompt.lower():
            return GeminiBranchOutput(
                assistant_message="Todo claro: gaming con AMOLED, buena batería y 256 GB.",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    storage_gb=256,
                    must_have_features=["12 GB RAM"],
                    condition="nuevo",
                ),
                is_asking_user=False,
                needs_sufficiently_understood=True,
                needs_more_info=False,
                can_search_now=True,
            )
        return GeminiBranchOutput(
            assistant_message="Para videojuegos con pantalla AMOLED y buena batería, ¿qué almacenamiento mínimo prefieres?",
            asked_topic="gaming_storage",
            is_asking_user=True,
            needs_sufficiently_understood=False,
            needs_more_info=True,
            can_search_now=True,
        )

    serp = FakeShoppingSearchService(
        lambda q, loc: {
            "shopping_results": [
                {
                    "position": 1,
                    "title": "Samsung Galaxy A55 5G 256 GB AMOLED",
                    "product_id": "a55",
                    "source": "Mercado Libre",
                    "price": "$7,999.00",
                    "extracted_price": 7999.0,
                }
            ]
        }
    )
    llm = FakeLLMService(llm_handler)
    coordinator = CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=llm, search_service=serp)]),
        flow=ConversationFlow(llm_service=llm),
    )

    b1 = coordinator.process_message(
        ChatRequest(message="Quiero un celular de máximo 10 mil pesos para tomar fotografías")
    )
    assert b1.search_executed is False
    assert b1.can_search_now is True

    b2 = coordinator.process_message(
        ChatRequest(
            session_id=b1.session_id,
            message="Priorizo cámara y sacrifico carga inalámbrica",
        )
    )
    assert b2.search_executed is True
    assert len(b2.results) == 1

    f1 = coordinator.process_message(
        ChatRequest(message="Quiero un celular para jugar, con pantalla AMOLED y buena batería")
    )
    assert f1.search_executed is False

    f2 = coordinator.process_message(
        ChatRequest(session_id=f1.session_id, message="Mínimo 256 GB y 12 GB RAM")
    )
    assert f2.search_executed is True
    assert len(f2.results) == 1


def test_manual_search_works_before_exploration_completes() -> None:
    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.FEATURE_BASED,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(brand="Samsung"),
            )
        if call.response_schema is _SearchOutcomeFeedback:
            return _SearchOutcomeFeedback(
                message="No encontré resultados con ese criterio.",
                current_question="¿Deseas ajustar?",
            )
        return GeminiBranchOutput(
            assistant_message="¿Para qué usarás tu celular Samsung?",
            current_question="¿Qué uso le darás?",
            extracted_preferences=GeminiExtractedPhonePreferences(brand="Samsung"),
            is_asking_user=True,
            can_search_now=False,
            needs_more_info=True,
            needs_sufficiently_understood=False,
        )

    serp = FakeShoppingSearchService(lambda q, loc: {"shopping_results": []})
    llm = FakeLLMService(llm_handler)
    coordinator = CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=llm, search_service=serp)]),
        flow=ConversationFlow(llm_service=llm),
    )

    resp = coordinator.process_message(ChatRequest(message="Quiero un celular Samsung"))
    assert resp.search_executed is False
    assert len(serp.search_calls) == 0

    manual = coordinator.process_message(
        ChatRequest(session_id=resp.session_id, message="Ya hacer búsqueda", force_search=True)
    )
    assert manual.search_executed is True
    assert manual.status == ConversationStatus.READY_TO_SEARCH
    assert len(serp.search_calls) == 1
