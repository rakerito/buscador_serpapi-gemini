"""Comprehensive unit tests for the three specialized phone conversational branches."""

from app.core.llm_service import GeminiServiceError
from app.modules.phones import PhonesModuleAgent
from app.modules.phones.schemas import (
    BranchProgressFlags,
    GeminiBranchOutput,
    GeminiExtractedPhonePreferences,
    GeminiModeDetectionOutput,
    GeminiSuggestedOption,
    TechnicalSpecEntry,
)
from app.shared.response_schema import (
    ConversationStatus,
    ModuleRequest,
    QuestionType,
    SearchMode,
)
from tests.conftest import FakeLLMService, RecordedLLMCall


def _make_agent(handler):
    llm = FakeLLMService(handler)
    return PhonesModuleAgent(llm_service=llm), llm


# ---------------------------------------------------------------------------
# A. EXACT_PRODUCT scenarios
# ---------------------------------------------------------------------------


def test_exact_product_complete_brand_and_model_asks_only_missing_variant() -> None:
    def handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Entendido.",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Samsung",
                    model="Galaxy S25 Ultra",
                ),
            )
        assert "EXACT_PRODUCT" in call.system_instruction
        return GeminiBranchOutput(
            assistant_message="¡Excelente elección! Para ubicar la versión exacta del Samsung Galaxy S25 Ultra, ¿qué capacidad de almacenamiento buscas?",
            current_question="¿Qué almacenamiento prefieres?",
            question_type=QuestionType.SINGLE_CHOICE,
            suggested_options=[
                GeminiSuggestedOption(id="256", label="256 GB", value="256 GB"),
                GeminiSuggestedOption(id="512", label="512 GB", value="512 GB"),
            ],
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Samsung",
                model="Galaxy S25 Ultra",
            ),
            progress=BranchProgressFlags(product_identified=True),
            asked_topic="storage_gb",
            can_search_now=True,
            needs_more_info=True,
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="s1",
            category="phones",
            user_message="Quiero el Samsung S25 Ultra",
        )
    )

    assert resp.search_mode == SearchMode.EXACT_PRODUCT
    assert resp.collected_preferences["brand"] == "Samsung"
    assert resp.collected_preferences["model"] == "Galaxy S25 Ultra"
    assert "presupuesto" not in resp.message.lower()
    assert len(resp.suggested_options) == 2
    assert resp.allow_free_text is True


def test_exact_product_incomplete_model_requests_clarification() -> None:
    def handler(call: RecordedLLMCall):
        return GeminiBranchOutput(
            assistant_message="Para identificar exactamente el Samsung Galaxy que buscas, ¿qué modelo o serie tienes en mente?",
            current_question="¿Qué modelo específico de Samsung Galaxy buscas?",
            question_type=QuestionType.SINGLE_CHOICE,
            suggested_options=[
                GeminiSuggestedOption(id="s25", label="Galaxy S25 / S25 Ultra", value="Galaxy S25 Ultra"),
                GeminiSuggestedOption(id="a55", label="Galaxy A55", value="Galaxy A55"),
            ],
            extracted_preferences=GeminiExtractedPhonePreferences(brand="Samsung"),
            needs_clarification=True,
            can_search_now=False,
            needs_more_info=True,
            asked_topic="exact_model",
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="s2",
            category="phones",
            user_message="Quiero un Samsung Galaxy",
            search_mode=SearchMode.EXACT_PRODUCT,
        )
    )

    assert resp.needs_clarification is True
    assert resp.can_search_now is False
    assert resp.collected_preferences["brand"] == "Samsung"


def test_exact_product_normalizes_typos_in_model_name() -> None:
    def handler(call: RecordedLLMCall):
        return GeminiBranchOutput(
            assistant_message="Entiendo que buscas el Samsung Galaxy S24 Ultra. ¿Alguna capacidad en particular?",
            current_question="¿Qué almacenamiento prefieres?",
            question_type=QuestionType.SINGLE_CHOICE,
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Samsung",
                model="Galaxy S24 Ultra",
            ),
            progress=BranchProgressFlags(product_identified=True),
            can_search_now=True,
            needs_more_info=True,
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="s3",
            category="phones",
            user_message="Quiero un samsun galaxi s24 ulta",
            search_mode=SearchMode.EXACT_PRODUCT,
        )
    )

    assert resp.collected_preferences["brand"] == "Samsung"
    assert resp.collected_preferences["model"] == "Galaxy S24 Ultra"


def test_exact_product_with_model_and_storage_from_start_explores_before_ready() -> None:
    def handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Apple",
                    model="iPhone 16 Pro Max",
                    storage_gb=256,
                ),
            )
        if "nuevo" in call.user_prompt.lower():
            return GeminiBranchOutput(
                assistant_message="Perfecto, iPhone 16 Pro Max de 256 GB nuevo. Listo para buscar.",
                current_question=None,
                question_type=QuestionType.NONE,
                extracted_preferences=GeminiExtractedPhonePreferences(
                    condition="nuevo",
                ),
                progress=BranchProgressFlags(product_identified=True, variant_disambiguated=True),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        return GeminiBranchOutput(
            assistant_message="Excelente, iPhone 16 Pro Max de 256 GB. ¿Lo buscas nuevo o también considerarías reacondicionado?",
            current_question="¿Qué condición prefieres?",
            question_type=QuestionType.SINGLE_CHOICE,
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Apple",
                model="iPhone 16 Pro Max",
                storage_gb=256,
            ),
            progress=BranchProgressFlags(product_identified=True),
            asked_topic="condition",
            is_asking_user=True,
            can_search_now=True,
            needs_more_info=True,
            needs_sufficiently_understood=False,
        )

    agent, _ = _make_agent(handler)
    turn1 = agent.handle(
        ModuleRequest(
            session_id="s4",
            category="phones",
            user_message="Busco un iPhone 16 Pro Max de 256 GB",
        )
    )
    assert turn1.search_mode == SearchMode.EXACT_PRODUCT
    assert turn1.status == ConversationStatus.COLLECTING_PREFERENCES
    assert turn1.can_search_now is True
    assert turn1.needs_more_info is True

    turn2 = agent.handle(
        ModuleRequest(
            session_id="s4",
            category="phones",
            user_message="Nuevo",
            search_mode=SearchMode.EXACT_PRODUCT,
            preferences=turn1.collected_preferences,
            branch_state=turn1.branch_state,
        )
    )
    assert turn2.status == ConversationStatus.READY_TO_SEARCH
    assert turn2.can_search_now is True
    assert turn2.needs_more_info is False
    assert turn2.collected_preferences["storage_gb"] == 256
    assert turn2.collected_preferences["condition"] == "nuevo"
    assert turn2.results == []


# ---------------------------------------------------------------------------
# B. MAX_BUDGET scenarios
# ---------------------------------------------------------------------------


def test_max_budget_captures_ceiling_and_currency() -> None:
    def handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.MAX_BUDGET,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    max_budget=8000,
                    currency="MXN",
                ),
            )
        assert "MAX_BUDGET" in call.system_instruction
        return GeminiBranchOutput(
            assistant_message="Perfecto, respetaremos un tope de $8,000 MXN. ¿Para qué usarás principalmente el celular?",
            current_question="¿Cuál es el uso principal o prioridad que buscas?",
            question_type=QuestionType.SINGLE_CHOICE,
            suggested_options=[
                GeminiSuggestedOption(id="cam", label="Buena cámara", value="Priorizo buena cámara"),
                GeminiSuggestedOption(id="bat", label="Mucha batería", value="Priorizo batería duradera"),
            ],
            extracted_preferences=GeminiExtractedPhonePreferences(
                max_budget=8000,
                currency="MXN",
            ),
            progress=BranchProgressFlags(budget_captured=True, currency_confirmed=True),
            asked_topic="primary_priority",
            can_search_now=False,
            needs_more_info=True,
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="b1",
            category="phones",
            user_message="Quiero gastar máximo 8 mil pesos",
        )
    )

    assert resp.search_mode == SearchMode.MAX_BUDGET
    assert resp.collected_preferences["max_budget"] == 8000
    assert resp.collected_preferences["currency"] == "MXN"


def test_max_budget_missing_currency_asks_clarification() -> None:
    def handler(call: RecordedLLMCall):
        return GeminiBranchOutput(
            assistant_message="Para cuidar bien tu tope de 8 mil, ¿el presupuesto es en pesos mexicanos (MXN) o dólares (USD)?",
            current_question="¿En qué moneda está tu presupuesto?",
            question_type=QuestionType.SINGLE_CHOICE,
            suggested_options=[
                GeminiSuggestedOption(id="mxn", label="Pesos mexicanos (MXN)", value="MXN"),
                GeminiSuggestedOption(id="usd", label="Dólares (USD)", value="USD"),
            ],
            extracted_preferences=GeminiExtractedPhonePreferences(max_budget=8000),
            progress=BranchProgressFlags(budget_captured=True, currency_confirmed=False),
            needs_clarification=True,
            asked_topic="currency",
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="b2",
            category="phones",
            user_message="Tengo 8 mil",
            search_mode=SearchMode.MAX_BUDGET,
        )
    )

    assert resp.needs_clarification is True
    assert resp.collected_preferences["max_budget"] == 8000
    assert resp.collected_preferences["currency"] is None


def test_max_budget_updates_ceiling_and_preserves_priorities_and_tradeoffs() -> None:
    def handler(call: RecordedLLMCall):
        return GeminiBranchOutput(
            assistant_message="Actualicé tu tope a $12,000 MXN manteniendo tu prioridad en cámara y tu flexibilidad con el almacenamiento.",
            current_question=None,
            question_type=QuestionType.NONE,
            extracted_preferences=GeminiExtractedPhonePreferences(
                max_budget=12000,
                currency="MXN",
                priorities=["batería"],
                tradeoffs_accepted=["almacenamiento"],
            ),
            progress=BranchProgressFlags(
                budget_captured=True,
                currency_confirmed=True,
                tradeoffs_explored=True,
            ),
            can_search_now=True,
            needs_more_info=False,
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="b3",
            category="phones",
            user_message="Mejor subamos hasta 12 mil pesos y también me importa la batería, aunque sacrifique almacenamiento",
            search_mode=SearchMode.MAX_BUDGET,
            preferences={
                "max_budget": 8000,
                "currency": "MXN",
                "priorities": ["cámara"],
            },
        )
    )

    assert resp.collected_preferences["max_budget"] == 12000
    assert resp.collected_preferences["priorities"] == ["cámara", "batería"]
    assert "almacenamiento" in resp.collected_preferences["tradeoffs_accepted"]


# ---------------------------------------------------------------------------
# C. FEATURE_BASED scenarios
# ---------------------------------------------------------------------------


def test_feature_based_translates_everyday_needs_to_technical_specs() -> None:
    def handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.FEATURE_BASED,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    use_cases=["gaming"],
                ),
            )
        assert "FEATURE_BASED" in call.system_instruction
        return GeminiBranchOutput(
            assistant_message="Para que los juegos corran fluidos y la batería rinda todo el día, conviene buscar buen procesador, al menos 8 a 12 GB de RAM y batería amplia. ¿La pantalla fluida o carga rápida es indispensable para ti?",
            current_question="¿Qué característica consideras obligatoria y cuál opcional?",
            question_type=QuestionType.SINGLE_CHOICE,
            extracted_preferences=GeminiExtractedPhonePreferences(
                use_cases=["gaming"],
                must_have_features=["alto rendimiento", "batería de larga duración"],
                technical_specs=[
                    TechnicalSpecEntry(key="ram", value="8-12 GB mínimo"),
                    TechnicalSpecEntry(key="battery", value="5000 mAh o superior"),
                ],
            ),
            progress=BranchProgressFlags(use_cases_understood=True, specs_mapped=True),
            asked_topic="mandatory_vs_optional",
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="f1",
            category="phones",
            user_message="Quiero un celular para jugar, que no se trabe y tenga buena batería",
        )
    )

    assert resp.search_mode == SearchMode.FEATURE_BASED
    assert "gaming" in resp.collected_preferences["use_cases"]
    assert resp.collected_preferences["technical_specs"]["ram"] == "8-12 GB mínimo"


def test_feature_based_accepts_concrete_specs_and_mandatory_vs_optional() -> None:
    def handler(call: RecordedLLMCall):
        return GeminiBranchOutput(
            assistant_message="Anotado: 12 GB de RAM, pantalla AMOLED 120Hz y 5G como requisitos obligatorios, y carga inalámbrica como opcional.",
            current_question=None,
            question_type=QuestionType.NONE,
            extracted_preferences=GeminiExtractedPhonePreferences(
                must_have_features=["12 GB RAM", "AMOLED 120Hz", "5G"],
                nice_to_have_features=["carga inalámbrica"],
                technical_specs=[
                    TechnicalSpecEntry(key="min_ram_gb", value="12"),
                    TechnicalSpecEntry(key="display", value="AMOLED 120Hz"),
                ],
            ),
            progress=BranchProgressFlags(
                specs_mapped=True,
                mandatory_vs_optional_clarified=True,
            ),
            is_asking_user=False,
            can_search_now=True,
            needs_more_info=False,
            needs_sufficiently_understood=True,
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="f2",
            category="phones",
            user_message="Mínimo 12 GB RAM, pantalla AMOLED 120Hz y 5G obligatorio; carga inalámbrica opcional",
            search_mode=SearchMode.FEATURE_BASED,
            preferences={"condition": "nuevo"},
            branch_state={"active_mode": "feature_based", "turns_in_mode": 1, "asked_topics": ["use_cases", "condition"]},
        )
    )

    assert "12 GB RAM" in resp.collected_preferences["must_have_features"]
    assert "carga inalámbrica" in resp.collected_preferences["nice_to_have_features"]
    assert resp.status == ConversationStatus.READY_TO_SEARCH


def test_feature_based_allows_changing_priority_mid_conversation() -> None:
    def handler(call: RecordedLLMCall):
        return GeminiBranchOutput(
            assistant_message="Cambiamos el enfoque: ahora priorizaremos la cámara por encima del gaming.",
            current_question="¿Prefieres mejor cámara principal o zoom óptico?",
            question_type=QuestionType.SINGLE_CHOICE,
            extracted_preferences=GeminiExtractedPhonePreferences(
                priorities=["cámara"],
                replace_priorities=True,
            ),
            progress=BranchProgressFlags(use_cases_understood=True),
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="f3",
            category="phones",
            user_message="Ahora mi prioridad principal es la cámara",
            search_mode=SearchMode.FEATURE_BASED,
            preferences={"priorities": ["gaming", "batería"], "use_cases": ["gaming"]},
        )
    )

    assert resp.collected_preferences["priorities"] == ["cámara"]
    assert resp.collected_preferences["use_cases"] == ["gaming"]


# ---------------------------------------------------------------------------
# D. General & Cross-branch behaviors
# ---------------------------------------------------------------------------


def test_mode_switch_preserves_valid_preferences_and_runs_target_branch() -> None:
    def handler(call: RecordedLLMCall):
        if "EXACT_PRODUCT" in call.system_instruction:
            return GeminiBranchOutput(
                assistant_message="Cambiando a presupuesto máximo.",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Samsung",
                    max_budget=9500,
                    currency="MXN",
                ),
                requested_mode_switch=SearchMode.MAX_BUDGET,
            )
        assert "MAX_BUDGET" in call.system_instruction
        return GeminiBranchOutput(
            assistant_message="Perfecto, buscaremos opciones Samsung sin pasar de $9,500 MXN. ¿Qué valoras más además de la marca?",
            current_question="¿Qué característica priorizas?",
            question_type=QuestionType.SINGLE_CHOICE,
            extracted_preferences=GeminiExtractedPhonePreferences(
                max_budget=9500,
                currency="MXN",
            ),
            progress=BranchProgressFlags(budget_captured=True, currency_confirmed=True),
        )

    agent, llm = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="sw1",
            category="phones",
            user_message="Mejor recomiéndame un Samsung que no pase de 9500 pesos",
            search_mode=SearchMode.EXACT_PRODUCT,
            preferences={"brand": "Samsung"},
        )
    )

    assert resp.search_mode == SearchMode.MAX_BUDGET
    assert resp.collected_preferences["brand"] == "Samsung"
    assert resp.collected_preferences["max_budget"] == 9500
    assert len(llm.calls) == 2


def test_branch_injects_asked_topics_to_avoid_repeating_questions() -> None:
    def handler(call: RecordedLLMCall):
        assert "storage_gb" in call.system_instruction
        return GeminiBranchOutput(
            assistant_message="¿Prefieres versión desbloqueada de fábrica?",
            current_question="¿Necesitas equipo liberado?",
            question_type=QuestionType.CONFIRMATION,
            asked_topic="unlocked_status",
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="nr1",
            category="phones",
            user_message="256 GB está bien",
            search_mode=SearchMode.EXACT_PRODUCT,
            preferences={"brand": "Apple", "model": "iPhone 15"},
            branch_state={
                "active_mode": "exact_product",
                "turns_in_mode": 1,
                "asked_topics": ["storage_gb"],
                "progress": {"product_identified": True},
            },
        )
    )

    assert resp.branch_state["turns_in_mode"] == 2
    assert "storage_gb" in resp.branch_state["asked_topics"]
    assert "unlocked_status" in resp.branch_state["asked_topics"]


def test_force_search_early_returns_ready_to_search_with_empty_results() -> None:
    def handler(call: RecordedLLMCall):
        assert "force_search=true" in call.user_prompt
        return GeminiBranchOutput(
            assistant_message="Listo, iniciaremos la búsqueda con tu tope de $7,000 MXN en cuanto conectemos el catálogo real.",
            current_question=None,
            question_type=QuestionType.NONE,
            can_search_now=True,
            needs_more_info=False,
            user_requested_search_now=True,
        )

    agent, _ = _make_agent(handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="es1",
            category="phones",
            user_message="Buscar ahora con la información que ya te di",
            search_mode=SearchMode.MAX_BUDGET,
            preferences={"max_budget": 7000, "currency": "MXN"},
            force_search=True,
        )
    )

    assert resp.status == ConversationStatus.READY_TO_SEARCH
    assert resp.can_search_now is True
    assert resp.needs_more_info is False
    assert resp.results == []


def test_gemini_error_is_handled_cleanly_without_crashing() -> None:
    def failing_handler(call: RecordedLLMCall):
        raise GeminiServiceError("Error simulado de red")

    agent, _ = _make_agent(failing_handler)
    resp = agent.handle(
        ModuleRequest(
            session_id="err1",
            category="phones",
            user_message="Busco el Galaxy S25",
            search_mode=SearchMode.EXACT_PRODUCT,
        )
    )

    assert resp.category == "phones"
    assert resp.search_mode == SearchMode.EXACT_PRODUCT
    assert resp.needs_clarification is True
    assert "problema momentáneo" in resp.message.lower()
    assert resp.results == []

