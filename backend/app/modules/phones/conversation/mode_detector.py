"""Automatic and explicit search mode detection for the phones module."""

import re
import unicodedata

from app.core.llm_service import GeminiConfigurationError, GeminiServiceError, LLMService
from app.modules.phones.schemas import GeminiModeDetectionOutput, PhonePreferences
from app.shared.response_schema import (
    AgentResponse,
    ConversationStatus,
    ModuleRequest,
    QuestionType,
    SearchMode,
    SuggestedOption,
)

MODE_DEFINITIONS: tuple[dict[str, object], ...] = (
    {
        "id": "mode_exact_product",
        "search_mode": SearchMode.EXACT_PRODUCT,
        "label": "Sé exactamente qué producto quiero.",
        "description": "Conozco la marca y el modelo que estoy buscando.",
        "value": "Sé exactamente qué producto quiero.",
    },
    {
        "id": "mode_max_budget",
        "search_mode": SearchMode.MAX_BUDGET,
        "label": "Quiero establecer un presupuesto máximo.",
        "description": "Busco las mejores opciones sin superar cierta cantidad.",
        "value": "Quiero establecer un presupuesto máximo.",
    },
    {
        "id": "mode_feature_based",
        "search_mode": SearchMode.FEATURE_BASED,
        "label": "Sé qué características necesito.",
        "description": "Quiero elegir las especificaciones que debe tener mi equipo.",
        "value": "Sé qué características necesito.",
    },
)

# Pure category-selection phrases (contain NO model, NO budget, NO features/use-case)
_PURE_CATEGORY_SELECTION_PHRASES: frozenset[str] = frozenset(
    {
        "smartphone",
        "smartphone celular",
        "celular",
        "celulares",
        "telefono",
        "movil",
        "quiero un celular",
        "quiero un smartphone",
        "quiero buscar un celular",
        "busco un celular",
        "busco un smartphone",
        "necesito un celular",
        "necesito un smartphone",
        "un celular",
        "un smartphone",
        "hola quiero un celular",
    }
)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).strip()


def _normalize_alnum(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", _normalize(text))).strip()


def build_mode_options() -> list[SuggestedOption]:
    """Return the three specialized phone search mode options."""
    return [
        SuggestedOption(
            id=str(item["id"]),
            label=str(item["label"]),
            value=str(item["value"]),
            description=str(item["description"]),
            search_mode=item["search_mode"],  # type: ignore[arg-type]
        )
        for item in MODE_DEFINITIONS
    ]


class PhoneModeDetector:
    """Identifies which of the three specialized branches matches the user's intent."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self._llm_service = llm_service

    def is_explicit_mode_selection_text(self, user_message: str) -> bool:
        """Return True when the user message is literally one of the three mode labels."""
        return self._match_explicit_mode_selection(user_message) is not None

    def detect_or_clarify(
        self,
        *,
        request: ModuleRequest,
        preferences: PhonePreferences,
    ) -> tuple[SearchMode, PhonePreferences, AgentResponse | None]:
        """Return (resolved_mode, updated_preferences, optional_clarification_response)."""
        if request.search_mode != SearchMode.UNSPECIFIED:
            return request.search_mode, preferences, None

        explicit_match = self._match_explicit_mode_selection(request.user_message)
        if explicit_match is not None:
            return explicit_match, preferences, None

        # Pure category selection must ALWAYS ask the user which search mode they prefer,
        # never jump directly into feature_based or another branch!
        if self._is_pure_category_selection(request.user_message):
            return (
                SearchMode.UNSPECIFIED,
                preferences,
                self._ask_mode_selection(
                    request=request,
                    preferences=preferences,
                ),
            )

        if self._llm_service is None or not self._llm_service.is_configured:
            return (
                SearchMode.UNSPECIFIED,
                preferences,
                self.build_error_fallback(request.session_id, preferences),
            )

        system_instruction = (
            "Eres Alonso, asesor de compras de celulares en MXcomp.\n"
            "Tu tarea en este paso es analizar el mensaje del usuario y decidir si ya indicó "
            "claramente una modalidad de búsqueda, o si apenas seleccionó la categoría 'celular/smartphone'.\n\n"
            "REGLA FUNDAMENTAL:\n"
            "Seleccionar la categoría ('Smartphone', 'Quiero un celular', 'Busco teléfono') NO "
            "indica ninguna modalidad. Si no menciona un modelo concreto, un presupuesto máximo "
            "ni características/uso específico, DEBES devolver detected_mode='unspecified' y "
            "preguntar qué modalidad prefiere.\n\n"
            "Modalidades válidas cuando SÍ hay intención clara:\n"
            "1) exact_product: menciona un modelo específico (no solo la palabra celular).\n"
            "2) max_budget: expresa un tope económico o presupuesto máximo.\n"
            "3) feature_based: describe uso, necesidades o especificaciones concretas.\n"
            "4) unspecified: solo seleccionó la categoría celular/smartphone o es ambiguo.\n\n"
            "Reglas:\n"
            "- Solo asigna exact_product/max_budget/feature_based si confidence es 'high' o 'medium' "
            "y el mensaje aporta modelo, presupuesto o necesidad real.\n"
            "- Si detected_mode='unspecified', redacta clarification_message amable y breve en español "
            "preguntando cómo prefiere buscar su celular.\n"
            "- NUNCA inventes modelos, colores, precios ni resultados."
        )

        prompt = (
            f"Mensaje actual del usuario: «{request.user_message}»\n"
            f"Preferencias previas conocidas: {preferences.model_dump_json()}"
        )

        try:
            detection = self._llm_service.generate_structured(
                system_instruction=system_instruction,
                user_prompt=prompt,
                response_schema=GeminiModeDetectionOutput,
                history=request.history,
                temperature=0.1,
            )
        except (GeminiConfigurationError, GeminiServiceError):
            return (
                SearchMode.UNSPECIFIED,
                preferences,
                self.build_error_fallback(request.session_id, preferences),
            )

        updated_prefs = preferences.merge_extracted(detection.extracted_preferences)

        if detection.detected_mode != SearchMode.UNSPECIFIED and detection.confidence in (
            "high",
            "medium",
        ):
            return detection.detected_mode, updated_prefs, None

        clarification_response = AgentResponse(
            session_id=request.session_id,
            category="phones",
            search_mode=SearchMode.UNSPECIFIED,
            status=ConversationStatus.AWAITING_MODE,
            message=detection.clarification_message,
            current_question=detection.current_question
            or "¿Cómo prefieres que busquemos tu celular?",
            question_type=QuestionType.SINGLE_CHOICE,
            suggested_options=build_mode_options(),
            allow_free_text=True,
            can_search_now=False,
            needs_more_info=True,
            needs_clarification=True,
            results=[],
            collected_preferences=updated_prefs.model_dump(),
            branch_state=request.branch_state,
        )
        return SearchMode.UNSPECIFIED, updated_prefs, clarification_response

    def _ask_mode_selection(
        self,
        *,
        request: ModuleRequest,
        preferences: PhonePreferences,
    ) -> AgentResponse:
        """Ask the user which search mode they prefer after selecting Smartphone category."""
        if self._llm_service is not None and self._llm_service.is_configured:
            try:
                out = self._llm_service.generate_structured(
                    system_instruction=(
                        "Eres Alonso, asesor de compras en MXcomp.\n"
                        "El usuario acaba de elegir la categoría de celulares (Smartphone), pero "
                        "todavía NO ha elegido cómo quiere buscar.\n"
                        "Genera un mensaje breve y natural preguntándole cómo prefiere iniciar su "
                        "búsqueda entre las 3 modalidades disponibles.\n"
                        "IMPORTANTE: Devuelve detected_mode='unspecified' y confidence='high'. "
                        "NO asumas que quiere buscar por características ni por modelo exacto."
                    ),
                    user_prompt=f"Mensaje del usuario: «{request.user_message}».",
                    response_schema=GeminiModeDetectionOutput,
                    history=request.history,
                    temperature=0.4,
                )
                return AgentResponse(
                    session_id=request.session_id,
                    category="phones",
                    search_mode=SearchMode.UNSPECIFIED,
                    status=ConversationStatus.AWAITING_MODE,
                    message=out.clarification_message,
                    current_question=out.current_question or "¿Cómo prefieres buscar tu celular?",
                    question_type=QuestionType.SINGLE_CHOICE,
                    suggested_options=build_mode_options(),
                    allow_free_text=True,
                    can_search_now=False,
                    needs_more_info=True,
                    needs_clarification=True,
                    results=[],
                    collected_preferences=preferences.model_dump(),
                    branch_state=request.branch_state,
                )
            except (GeminiConfigurationError, GeminiServiceError):
                pass

        return self.build_error_fallback(request.session_id, preferences)

    @staticmethod
    def _is_pure_category_selection(user_message: str) -> bool:
        return _normalize_alnum(user_message) in _PURE_CATEGORY_SELECTION_PHRASES

    @staticmethod
    def _match_explicit_mode_selection(user_message: str) -> SearchMode | None:
        normalized = _normalize(user_message)
        for item in MODE_DEFINITIONS:
            if normalized == _normalize(str(item["label"])):
                return item["search_mode"]  # type: ignore[return-value]
        return None

    @staticmethod
    def build_error_fallback(
        session_id: str,
        preferences: PhonePreferences,
    ) -> AgentResponse:
        return AgentResponse(
            session_id=session_id,
            category="phones",
            search_mode=SearchMode.UNSPECIFIED,
            status=ConversationStatus.AWAITING_MODE,
            message=(
                "¡Con gusto te ayudo a encontrar tu celular! "
                "¿Cómo prefieres que hagamos la búsqueda?"
            ),
            current_question="¿Cómo prefieres buscar tu celular?",
            question_type=QuestionType.SINGLE_CHOICE,
            suggested_options=build_mode_options(),
            allow_free_text=True,
            can_search_now=False,
            needs_more_info=True,
            needs_clarification=True,
            results=[],
            collected_preferences=preferences.model_dump(),
            branch_state={},
        )
