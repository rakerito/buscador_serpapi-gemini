"""End-to-end regression tests for Scenarios A through G."""

from app.core.session import SessionStore
from app.modules.phones import PhonesModuleAgent
from app.modules.phones.agent import _SearchOutcomeFeedback
from app.modules.phones.schemas import (
    ConstraintLevelEntry,
    GeminiBranchOutput,
    GeminiExtractedPhonePreferences,
    GeminiModeDetectionOutput,
    PhonePreferences,
)
from app.modules.phones.search.normalizer import SerpApiPhoneNormalizer
from app.modules.phones.search.query_builder import PhoneQueryBuilder
from app.modules.phones.search.ranker import PhoneOfferRanker
from app.modules.phones.search.validator import PhoneOfferValidator
from app.orchestrator.conversation_flow import ConversationFlow, _CoordinatorDynamicReply
from app.orchestrator.coordinator import CoordinatorAgent
from app.orchestrator.module_router import ModuleRouter
from app.orchestrator.product_classifier import ProductClassifier
from app.shared.response_schema import ChatRequest, ConversationStatus, QuestionType, SearchMode
from app.shared.spec_translator import CategorySpecTranslator
from tests.conftest import FakeLLMService, FakeShoppingSearchService, RecordedLLMCall


# ---------------------------------------------------------------------------
# Scenario A: Category selection does NOT skip search mode selection
# ---------------------------------------------------------------------------


def test_scenario_a_selecting_smartphone_asks_search_mode_and_never_assumes_feature_based() -> None:
    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is _CoordinatorDynamicReply:
            return _CoordinatorDynamicReply(message="¡Hola! Soy Alonso.", current_question="¿Qué producto buscas?")
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.UNSPECIFIED,
                confidence="high",
                clarification_message="Con gusto te ayudo a buscar un smartphone. ¿Cómo prefieres buscarlo?",
                current_question="¿Qué modalidad prefieres?",
            )
        # When user selects "Sé qué características necesito.", branch receives is_mode_selection_turn
        assert "acaba de seleccionar esta modalidad" in call.user_prompt.lower()
        return GeminiBranchOutput(
            assistant_message="Perfecto, buscaremos por características. ¿Para qué usarás principalmente el celular o qué especificaciones son importantes para ti?",
            current_question="¿Qué características o uso buscas?",
            is_asking_user=True,
            needs_more_info=True,
            needs_sufficiently_understood=False,
        )

    llm = FakeLLMService(llm_handler)
    serp = FakeShoppingSearchService(lambda q, l: {"shopping_results": []})
    coordinator = CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(modules=[PhonesModuleAgent(llm_service=llm, search_service=serp)]),
        flow=ConversationFlow(llm_service=llm),
    )

    for category_phrase in ("Smartphone (celular)", "Quiero un celular", "Smartphone"):
        resp = coordinator.process_message(ChatRequest(message=category_phrase))
        assert resp.category == "phones"
        assert resp.status == ConversationStatus.AWAITING_MODE
        assert resp.search_mode == SearchMode.UNSPECIFIED
        assert resp.search_executed is False
        assert len(resp.suggested_options) == 3

    # Selecting "Sé qué características necesito." initializes feature_based cleanly
    r_cat = coordinator.process_message(ChatRequest(message="Smartphone (celular)"))
    r_mode = coordinator.process_message(
        ChatRequest(
            session_id=r_cat.session_id,
            message="Sé qué características necesito.",
            search_mode=SearchMode.FEATURE_BASED,
        )
    )
    assert r_mode.search_mode == SearchMode.FEATURE_BASED
    assert r_mode.search_executed is False
    assert r_mode.status == ConversationStatus.COLLECTING_PREFERENCES


# ---------------------------------------------------------------------------
# Scenario B: MAX_BUDGET $15,000 MXN prioritizes adequate tier over $3,000 entry phone
# ---------------------------------------------------------------------------


def test_scenario_b_max_budget_15000_prefers_adequate_tier_over_entry_level() -> None:
    payload = {
        "shopping_results": [
            {
                "position": 1,
                "title": "Celular Básico Gama Entrada 64 GB",
                "product_id": "entry-3k",
                "source": "Walmart",
                "price": "$2,999.00",
                "extracted_price": 2999.0,
                "rating": 4.9,
                "reviews": 800,
            },
            {
                "position": 2,
                "title": "Samsung Galaxy S24 FE 5G 256 GB Cámara Pro AMOLED Nuevo",
                "product_id": "upper-12k",
                "source": "Mercado Libre",
                "price": "$12,499.00",
                "extracted_price": 12499.0,
                "rating": 4.7,
                "reviews": 320,
            },
            {
                "position": 3,
                "title": "Xiaomi 14T 5G 512 GB AMOLED Cámara Leica Nuevo",
                "product_id": "upper-14k",
                "source": "Amazon MX",
                "price": "$13,999.00",
                "extracted_price": 13999.0,
                "rating": 4.8,
                "reviews": 210,
            },
        ]
    }
    prefs = PhonePreferences(
        max_budget=15000,
        currency="MXN",
        use_cases=["fotografía"],
        priorities=["cámara", "rendimiento"],
        condition="nuevo",
    )
    normalizer = SerpApiPhoneNormalizer()
    validator = PhoneOfferValidator()
    ranker = PhoneOfferRanker()

    candidates, _ = normalizer.normalize_search_response(payload)
    validated = validator.validate_and_deduplicate(candidates, prefs)
    selection = ranker.rank_and_select(
        candidates=validated,
        preferences=prefs,
        mode=SearchMode.MAX_BUDGET,
        max_results=2,
    )

    assert len(selection.selected) == 2
    selected_ids = {c.product.original_product_id for c in selection.selected}
    assert "entry-3k" not in selected_ids
    assert selected_ids == {"upper-12k", "upper-14k"}


# ---------------------------------------------------------------------------
# Scenario C: Spec translator concretizes vague needs & avoids RAM/storage confusion
# ---------------------------------------------------------------------------


def test_scenario_c_spec_translator_clarifies_vague_storage_and_builds_clean_query() -> None:
    translator = CategorySpecTranslator()

    # Vague "mucho almacenamiento" does NOT silently assume 512 GB
    report = translator.translate(
        category="phones",
        expressions=["mucho almacenamiento", "buena batería", "que sea rápido"],
        concrete_values={"storage_gb": None, "ram_gb": None, "technical_specs": {}},
    )
    assert "storage_gb" in report.ambiguous_needs
    assert report.suggested_clarification is not None
    assert "256 GB" in report.suggested_options
    # Must NOT dump "mucho almacenamiento" as a query token
    assert not any("mucho" in t.lower() for t in report.verifiable_query_terms)

    # Once user specifies 256 GB storage and 12 GB RAM, query uses concrete verifiable tokens
    prefs = PhonePreferences(
        use_cases=["gaming"],
        must_have_features=["mucho almacenamiento", "AMOLED"],
        storage_gb=256,
        ram_gb=12,
        condition="indiferente",
    )
    built = PhoneQueryBuilder(spec_translator=translator).build(
        preferences=prefs,
        mode=SearchMode.FEATURE_BASED,
    )
    assert "256GB" in built.query
    assert "12GB RAM" in built.query
    assert "AMOLED" in built.query
    assert "mucho" not in built.query.lower()
    assert "indiferente" not in built.query.lower()


# ---------------------------------------------------------------------------
# Scenario D & E: Condition collection, no cross-model contamination, no premature auto-search
# ---------------------------------------------------------------------------


def test_scenario_d_and_e_condition_explored_and_model_switch_clears_old_attributes() -> None:
    # 1. Cross-model contamination guard in PhonePreferences.merge_extracted
    iphone_prefs = PhonePreferences(
        brand="Apple",
        model="iPhone 16 Pro Max",
        color="Titanio Blanco",
        storage_gb=256,
        variant="Pro Max",
        condition="nuevo",
    )
    switched_prefs = iphone_prefs.merge_extracted(
        GeminiExtractedPhonePreferences(
            brand="Samsung",
            model="Galaxy S25 Ultra",
        )
    )
    assert switched_prefs.model == "Galaxy S25 Ultra"
    assert switched_prefs.color is None
    assert switched_prefs.storage_gb is None
    assert switched_prefs.variant is None

    # 2. Condition must be addressed before auto-search (even on turn 2 if condition still None!)
    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Samsung",
                    model="Galaxy S25 Ultra",
                ),
            )
        msg = call.user_prompt.split("Mensaje nuevo del usuario:")[-1].lower()
        if "reacondicionado" in msg:
            return GeminiBranchOutput(
                assistant_message="Perfecto, busco el Samsung Galaxy S25 Ultra de 256 GB reacondicionado.",
                extracted_preferences=GeminiExtractedPhonePreferences(condition="reacondicionado"),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        if "256" in msg:
            return GeminiBranchOutput(
                assistant_message="¿Lo prefieres nuevo, usado o reacondicionado?",
                current_question="¿Qué condición prefieres?",
                extracted_preferences=GeminiExtractedPhonePreferences(storage_gb=256),
                asked_topic="storage_gb",
                is_asking_user=True,
                can_search_now=True,
                needs_more_info=True,
                needs_sufficiently_understood=False,
            )
        return GeminiBranchOutput(
            assistant_message="¿Qué almacenamiento prefieres para el Galaxy S25 Ultra?",
            current_question="¿Qué almacenamiento prefieres?",
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Samsung",
                model="Galaxy S25 Ultra",
            ),
            asked_topic="storage_gb",
            is_asking_user=True,
            can_search_now=True,
            needs_more_info=True,
            needs_sufficiently_understood=False,
        )

    serp = FakeShoppingSearchService(
        lambda q, l: {
            "shopping_results": [
                {
                    "position": 1,
                    "title": "Samsung Galaxy S25 Ultra 256 GB (Reacondicionado)",
                    "product_id": "s25-refurb",
                    "second_hand_condition": "reacondicionado",
                    "source": "doto.com.mx",
                    "price": "$19,999.00",
                    "extracted_price": 19999.0,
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

    t1 = coordinator.process_message(ChatRequest(message="Quiero un Samsung S25 Ultra"))
    assert t1.search_executed is False
    assert len(serp.search_calls) == 0

    t2 = coordinator.process_message(ChatRequest(session_id=t1.session_id, message="256 GB"))
    assert t2.search_executed is False  # Condition not answered yet!
    assert len(serp.search_calls) == 0

    t3 = coordinator.process_message(
        ChatRequest(session_id=t1.session_id, message="Reacondicionado")
    )
    assert t3.search_executed is True
    assert t3.match_status == "exact"
    assert t3.results[0].condition == "refurbished"


# ---------------------------------------------------------------------------
# Scenario F & G: Partial transparency, mandatory preservation, and continuity
# ---------------------------------------------------------------------------


def test_scenario_f_and_g_ram_vs_storage_partial_and_continuity() -> None:
    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.FEATURE_BASED,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    ram_gb=12,
                    storage_gb=256,
                    condition="nuevo",
                ),
            )
        if call.response_schema is _SearchOutcomeFeedback:
            return _SearchOutcomeFeedback(
                message="Encontré opciones con 256 GB y condición nueva, pero la memoria RAM de 12 GB no se pudo confirmar en la ficha.",
                current_question="¿Deseas revisar estas opciones o ajustar el requisito de RAM?",
            )
        msg = call.user_prompt.split("Mensaje nuevo del usuario:")[-1].lower()
        if "512" in msg:
            return GeminiBranchOutput(
                assistant_message="Actualicé el almacenamiento a 512 GB manteniendo 12 GB de RAM y condición nueva.",
                extracted_preferences=GeminiExtractedPhonePreferences(storage_gb=512),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        return GeminiBranchOutput(
            assistant_message="Buscando celular nuevo con 256 GB de almacenamiento y 12 GB de RAM.",
            extracted_preferences=GeminiExtractedPhonePreferences(
                ram_gb=12,
                storage_gb=256,
                condition="nuevo",
                constraint_updates=[ConstraintLevelEntry(field="ram_gb", level="required")],
            ),
            user_has_no_more_preferences=True,
            is_asking_user=False,
            can_search_now=True,
            needs_more_info=False,
            needs_sufficiently_understood=True,
        )

    serp = FakeShoppingSearchService(
        lambda q, l: {
            "shopping_results": [
                {
                    "position": 1,
                    "title": "Smartphone Pro 256 GB Nuevo",
                    "product_id": "p-256",
                    "source": "Liverpool",
                    "price": "$11,999.00",
                    "extracted_price": 11999.0,
                },
                {
                    "position": 2,
                    "title": "Smartphone Ultra 512 GB 12 GB RAM Nuevo",
                    "product_id": "p-512-12ram",
                    "source": "Liverpool",
                    "price": "$14,999.00",
                    "extracted_price": 14999.0,
                },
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

    r1 = coordinator.process_message(
        ChatRequest(message="Celular nuevo con 256 GB y 12 GB RAM obligatorios, sin más preferencias")
    )
    assert r1.search_executed is True
    # Neither listing proves all 3 criteria -> MUST be 'partial', NOT 'exact'!
    assert r1.match_status == "partial"
    assert len(r1.results) >= 1
    assert all(item.match_type == "partial" for item in r1.results)
    assert any("ram" in u.lower() for u in r1.unverified_criteria)

    # Change storage to 512 GB -> preserves ram_gb=12 & condition="nuevo" -> finds exact match!
    r2 = coordinator.process_message(
        ChatRequest(session_id=r1.session_id, message="Mejor de 512 GB")
    )
    assert r2.search_executed is True
    assert r2.collected_preferences["ram_gb"] == 12
    assert r2.collected_preferences["condition"] == "nuevo"
    assert r2.collected_preferences["storage_gb"] == 512
    assert r2.match_status == "exact"
    assert r2.results[0].original_product_id == "p-512-12ram"
