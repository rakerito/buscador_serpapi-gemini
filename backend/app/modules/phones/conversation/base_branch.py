"""Shared abstract base and execution pipeline for phone conversational branches."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.core.llm_service import GeminiConfigurationError, GeminiServiceError, LLMService
from app.modules.phones.schemas import (
    GeminiBranchOutput,
    PhoneBranchState,
    PhonePreferences,
)
from app.shared.response_schema import (
    AgentResponse,
    ConversationStatus,
    ModuleRequest,
    QuestionType,
    SearchMode,
    SuggestedOption,
)


@dataclass
class BranchTurnResult:
    """Result returned by a single branch execution, including optional mode switch."""

    response: AgentResponse
    updated_preferences: PhonePreferences
    requested_mode_switch: SearchMode | None = None
    user_requested_search_now: bool = False
    is_asking_user: bool = False
    needs_more_info: bool = True
    needs_sufficiently_understood: bool = False
    user_has_no_more_preferences: bool = False


class PhoneConversationBranch(ABC):
    """Base strategy for each independent smartphone conversational branch."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self._llm_service = llm_service

    @property
    @abstractmethod
    def mode(self) -> SearchMode:
        """Canonical SearchMode handled by this branch."""

    @property
    @abstractmethod
    def title(self) -> str:
        """User-facing title of this branch."""

    @property
    @abstractmethod
    def description(self) -> str:
        """User-facing description of this branch."""

    @abstractmethod
    def build_system_instruction(
        self,
        *,
        preferences: PhonePreferences,
        branch_state: PhoneBranchState,
    ) -> str:
        """Return specialized Gemini system instructions for this branch."""

    def handle(
        self,
        *,
        request: ModuleRequest,
        preferences: PhonePreferences,
        branch_state: PhoneBranchState,
        allow_mode_switch: bool = True,
        is_mode_selection_turn: bool = False,
    ) -> BranchTurnResult:
        """Execute a turn in this branch using Gemini and return a validated AgentResponse."""
        if self._llm_service is None or not self._llm_service.is_configured:
            return self._build_service_error_result(
                request=request,
                preferences=preferences,
                branch_state=branch_state,
                error_message=(
                    "El servicio conversacional de Gemini no está disponible en este momento. "
                    "Verifica la configuración del servidor e inténtalo nuevamente."
                ),
            )

        system_instruction = self.build_system_instruction(
            preferences=preferences,
            branch_state=branch_state,
        )
        user_prompt = self._build_turn_prompt(
            request=request,
            preferences=preferences,
            branch_state=branch_state,
            is_mode_selection_turn=is_mode_selection_turn,
        )

        try:
            output = self._llm_service.generate_structured(
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                response_schema=GeminiBranchOutput,
                history=request.history,
                temperature=0.35,
            )
        except (GeminiConfigurationError, GeminiServiceError) as exc:
            return self._build_service_error_result(
                request=request,
                preferences=preferences,
                branch_state=branch_state,
                error_message=(
                    f"Tuve un problema momentáneo al procesar tu mensaje ({exc}). "
                    "¿Podrías intentarlo de nuevo?"
                ),
            )

        updated_prefs = preferences.merge_extracted(output.extracted_preferences)

        if (
            allow_mode_switch
            and output.requested_mode_switch is not None
            and output.requested_mode_switch != SearchMode.UNSPECIFIED
            and output.requested_mode_switch != self.mode
        ):
            return BranchTurnResult(
                response=AgentResponse(
                    session_id=request.session_id,
                    category="phones",
                    search_mode=output.requested_mode_switch,
                    status=ConversationStatus.COLLECTING_PREFERENCES,
                    message=output.assistant_message,
                    collected_preferences=updated_prefs.model_dump(),
                    branch_state=branch_state.model_dump(),
                ),
                updated_preferences=updated_prefs,
                requested_mode_switch=output.requested_mode_switch,
            )

        next_state = self._advance_branch_state(
            current=branch_state,
            output=output,
        )

        still_asking = bool(
            output.is_asking_user
            or (output.current_question and output.current_question.strip())
            or output.needs_more_info
        ) and not (request.force_search or output.user_requested_search_now or output.user_has_no_more_preferences)

        ready_now = bool(
            request.force_search
            or output.user_requested_search_now
            or (
                not still_asking
                and output.needs_sufficiently_understood
                and output.can_search_now
            )
        )
        status = (
            ConversationStatus.READY_TO_SEARCH
            if ready_now
            else ConversationStatus.COLLECTING_PREFERENCES
        )

        suggested = [
            SuggestedOption(
                id=opt.id,
                label=opt.label,
                value=opt.value,
                description=opt.description,
            )
            for opt in output.suggested_options[:5]
        ]

        response = AgentResponse(
            session_id=request.session_id,
            category="phones",
            search_mode=self.mode,
            status=status,
            message=output.assistant_message,
            current_question=None if ready_now else output.current_question,
            question_type=QuestionType.NONE if ready_now else output.question_type,
            suggested_options=[] if ready_now else suggested,
            allow_free_text=True,
            can_search_now=output.can_search_now or request.force_search or output.user_requested_search_now,
            needs_more_info=False if ready_now else (output.needs_more_info or still_asking),
            needs_clarification=output.needs_clarification,
            results=[],
            collected_preferences=updated_prefs.model_dump(),
            branch_state=next_state.model_dump(),
        )
        return BranchTurnResult(
            response=response,
            updated_preferences=updated_prefs,
            requested_mode_switch=None,
            user_requested_search_now=output.user_requested_search_now,
            is_asking_user=still_asking,
            needs_more_info=response.needs_more_info,
            needs_sufficiently_understood=output.needs_sufficiently_understood,
            user_has_no_more_preferences=output.user_has_no_more_preferences,
        )

    def _build_turn_prompt(
        self,
        *,
        request: ModuleRequest,
        preferences: PhonePreferences,
        branch_state: PhoneBranchState,
        is_mode_selection_turn: bool = False,
    ) -> str:
        force_note = (
            "\nIMPORTANTE: El usuario solicitó buscar AHORA con la información disponible "
            "(force_search=true). Resume brevemente los criterios recopilados y marca "
            "user_requested_search_now=true, can_search_now=true, needs_more_info=false."
            if request.force_search
            else ""
        )
        mode_selection_note = (
            "\nNOTA: El usuario acaba de seleccionar esta modalidad de búsqueda manualmente y "
            "todavía NO ha proporcionado los datos específicos (modelo, presupuesto o necesidades). "
            "No asumas características previas; dale la bienvenida a esta modalidad y haz la "
            "primera pregunta abierta adecuada al objetivo de la rama."
            if is_mode_selection_turn
            else ""
        )
        prior_results_note = ""
        if request.last_results:
            compact_results = [
                {
                    "title": item.get("title"),
                    "brand": item.get("brand"),
                    "model": item.get("model"),
                    "variant": item.get("variant"),
                    "storage_gb": item.get("storage_gb"),
                    "color": item.get("color"),
                    "price": item.get("price"),
                    "original_price_text": item.get("original_price_text"),
                    "currency": item.get("currency"),
                    "source": item.get("source"),
                    "multiple_sources": item.get("multiple_sources"),
                    "provider_tier": item.get("provider_tier"),
                    "provider_name": item.get("provider_name"),
                    "platform_name": item.get("platform_name"),
                    "seller_name": item.get("seller_name"),
                    "shipper_name": item.get("shipper_name"),
                    "condition": item.get("condition"),
                    "rating": item.get("rating"),
                    "reviews": item.get("reviews"),
                    "verified_specs": item.get("verified_specs"),
                    "link_type": item.get("link_type"),
                }
                for item in request.last_results
            ]
            prior_results_note = (
                f"\nResultados mostrados actualmente al usuario (usa SOLO estos datos verificables si pregunta sobre ellos): "
                f"{compact_results}"
            )
        return (
            f"Modalidad activa: {self.mode.value} ({self.title})\n"
            f"Preferencias recopiladas hasta ahora: {preferences.model_dump_json()}\n"
            f"Estado actual de la rama: {branch_state.model_dump_json()}"
            f"{prior_results_note}"
            f"{mode_selection_note}\n"
            f"Mensaje nuevo del usuario: «{request.user_message}»"
            f"{force_note}"
        )

    def _advance_branch_state(
        self,
        *,
        current: PhoneBranchState,
        output: GeminiBranchOutput,
    ) -> PhoneBranchState:
        asked_topics = list(current.asked_topics)
        if output.asked_topic and output.asked_topic.strip():
            topic = output.asked_topic.strip()
            if topic not in asked_topics:
                asked_topics.append(topic)

        merged_progress = dict(current.progress)
        for key, val in output.progress.model_dump().items():
            if val:
                merged_progress[key] = True

        return PhoneBranchState(
            active_mode=self.mode,
            turns_in_mode=current.turns_in_mode + 1,
            asked_topics=asked_topics,
            progress=merged_progress,
        )

    def _build_service_error_result(
        self,
        *,
        request: ModuleRequest,
        preferences: PhonePreferences,
        branch_state: PhoneBranchState,
        error_message: str,
    ) -> BranchTurnResult:
        response = AgentResponse(
            session_id=request.session_id,
            category="phones",
            search_mode=self.mode,
            status=ConversationStatus.COLLECTING_PREFERENCES,
            message=error_message,
            current_question=None,
            question_type=QuestionType.FREE_TEXT,
            suggested_options=[],
            allow_free_text=True,
            can_search_now=False,
            needs_more_info=True,
            needs_clarification=True,
            results=[],
            collected_preferences=preferences.model_dump(),
            branch_state=branch_state.model_dump(),
        )
        return BranchTurnResult(
            response=response,
            updated_preferences=preferences,
        )

