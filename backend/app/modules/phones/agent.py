"""Main agent entry point for the specialized phones module."""

from pydantic import BaseModel, Field

from app.core.diagnostics import (
    CONVERSATION_LOGGER,
    SEARCH_LOGGER,
    SearchCycleTelemetry,
)
from app.core.llm_service import GeminiConfigurationError, GeminiServiceError, LLMService
from app.core.search_service import ShoppingSearchService
from app.modules.base import ProductModuleAgent
from app.modules.phones.conversation import (
    ExactProductBranch,
    FeatureBasedBranch,
    MaxBudgetBranch,
    PhoneConversationBranch,
    PhoneModeDetector,
)
from app.modules.phones.conversation.sufficiency import SearchSufficiencyEvaluator
from app.modules.phones.product.catalog_spec import PhoneCatalogSpec
from app.modules.phones.schemas import (
    GeminiSuggestedOption,
    PhoneBranchState,
    PhonePreferences,
)
from app.modules.phones.search.normalizer import normalize_text
from app.modules.phones.search.strategy import PhoneSearchResult, PhoneSearchStrategy
from app.shared.response_schema import (
    AgentResponse,
    ConversationStatus,
    ModuleRequest,
    QuestionType,
    SearchMode,
    SuggestedOption,
)


class _SearchOutcomeFeedback(BaseModel):
    """Structured Gemini feedback when search yields partial or no matches."""

    message: str = Field(..., min_length=1)
    current_question: str | None = None
    suggested_options: list[GeminiSuggestedOption] = Field(default_factory=list)


class PhonesModuleAgent(ProductModuleAgent):
    """Handles smartphone shopping conversations across three branches and SerpAPI search."""

    def __init__(
        self,
        *,
        llm_service: LLMService | None = None,
        search_service: ShoppingSearchService | None = None,
        mode_detector: PhoneModeDetector | None = None,
        branches: dict[SearchMode, PhoneConversationBranch] | None = None,
        catalog_spec: PhoneCatalogSpec | None = None,
        search_strategy: PhoneSearchStrategy | None = None,
        sufficiency_evaluator: SearchSufficiencyEvaluator | None = None,
        default_location: str = "Mexico",
    ) -> None:
        self._llm_service = llm_service
        self._search_service = search_service
        self._mode_detector = mode_detector or PhoneModeDetector(llm_service=llm_service)
        self._branches: dict[SearchMode, PhoneConversationBranch] = branches or {
            SearchMode.EXACT_PRODUCT: ExactProductBranch(llm_service=llm_service),
            SearchMode.MAX_BUDGET: MaxBudgetBranch(llm_service=llm_service),
            SearchMode.FEATURE_BASED: FeatureBasedBranch(llm_service=llm_service),
        }
        self._catalog_spec = catalog_spec or PhoneCatalogSpec()
        self._search_strategy = search_strategy or (
            PhoneSearchStrategy(
                search_service=search_service,
                default_location=default_location,
            )
            if search_service is not None
            else None
        )
        self._sufficiency = sufficiency_evaluator or SearchSufficiencyEvaluator()

    @property
    def category(self) -> str:
        """Canonical category slug for smartphones."""
        return self._catalog_spec.category

    def handle(self, request: ModuleRequest) -> AgentResponse:
        """Detect or resume branch, evaluate search sufficiency, and run search when justified."""
        preferences = (
            PhonePreferences.model_validate(request.preferences)
            if request.preferences
            else PhonePreferences()
        )
        branch_state = (
            PhoneBranchState.model_validate(request.branch_state)
            if request.branch_state
            else PhoneBranchState(active_mode=request.search_mode)
        )

        active_mode = request.search_mode
        if active_mode == SearchMode.UNSPECIFIED:
            detected_mode, preferences, clarification_response = (
                self._mode_detector.detect_or_clarify(
                    request=request,
                    preferences=preferences,
                )
            )
            if clarification_response is not None:
                return clarification_response
            active_mode = detected_mode
            branch_state = PhoneBranchState(active_mode=active_mode)

        branch = self._branches.get(active_mode)
        if branch is None:
            return self._mode_detector.build_error_fallback(
                request.session_id,
                preferences,
            )

        if branch_state.active_mode != active_mode:
            branch_state = PhoneBranchState(active_mode=active_mode)

        is_mode_turn = self._mode_detector.is_explicit_mode_selection_text(
            request.user_message
        )

        result = branch.handle(
            request=request,
            preferences=preferences,
            branch_state=branch_state,
            allow_mode_switch=True,
            is_mode_selection_turn=is_mode_turn,
        )

        if (
            result.requested_mode_switch is not None
            and result.requested_mode_switch in self._branches
        ):
            target_branch = self._branches[result.requested_mode_switch]
            switched_state = PhoneBranchState(
                active_mode=target_branch.mode,
                asked_topics=list(branch_state.asked_topics),
            )
            result = target_branch.handle(
                request=request,
                preferences=result.updated_preferences,
                branch_state=switched_state,
                allow_mode_switch=False,
            )

        response = result.response
        updated_prefs = result.updated_preferences
        updated_branch_state = PhoneBranchState.model_validate(response.branch_state)

        decision = self._sufficiency.evaluate(
            mode=response.search_mode,
            preferences=updated_prefs,
            branch_state=updated_branch_state,
            user_message=request.user_message,
            force_search=request.force_search,
            user_requested_search_now=result.user_requested_search_now,
            is_asking_user=result.is_asking_user,
            needs_more_info=result.needs_more_info,
            needs_sufficiently_understood=result.needs_sufficiently_understood,
            user_has_no_more_preferences=result.user_has_no_more_preferences,
            last_search_signature=request.last_search_signature,
            needs_clarification=response.needs_clarification,
        )

        if request.force_search and decision.missing_critical_info:
            response.status = ConversationStatus.COLLECTING_PREFERENCES
            response.can_search_now = False
            response.needs_more_info = True
            response.needs_clarification = True
            response.search_executed = False
            response.message = decision.missing_critical_info
            response.current_question = decision.missing_critical_info
            return response

        response.can_search_now = decision.can_build_query
        response.search_signature = decision.search_signature

        required_fields = [
            k for k, v in updated_prefs.constraint_levels.items() if v == "required"
        ]
        compact_prefs = {
            k: v
            for k, v in updated_prefs.model_dump().items()
            if v not in (None, [], {}) and k != "constraint_levels"
        }
        CONVERSATION_LOGGER.info(
            "[session=%s] CONVERSACION | modalidad=%s | turno_rama=%d | prefs=%s | "
            "obligatorios=%s | estado=%s",
            request.session_id,
            response.search_mode.value,
            updated_branch_state.turns_in_mode,
            compact_prefs,
            required_fields,
            decision.reason,
        )

        if self._search_strategy is None:
            if not decision.should_search:
                response.status = ConversationStatus.COLLECTING_PREFERENCES
                response.needs_more_info = True
            return response

        if not decision.should_search:
            telemetry = SearchCycleTelemetry(session_id=request.session_id)
            if decision.reason == "criteria_unchanged_skip_duplicate_search":
                telemetry.dedup_skipped = 1
            SEARCH_LOGGER.info(
                "[session=%s] DECISION_BUSQUEDA | ejecutar=no | tipo=%s | suficiente_consulta=%s | "
                "motivo=%s | firma=%s | evitadas_dedup=%d",
                request.session_id,
                "manual" if request.force_search else "automatica",
                decision.can_build_query,
                decision.reason,
                decision.search_signature,
                telemetry.dedup_skipped,
            )
            response.status = ConversationStatus.COLLECTING_PREFERENCES
            response.needs_more_info = True
            response.search_executed = False
            response.results = []
            return response

        norm_msg = normalize_text(request.user_message)
        wants_fresh_refresh = any(
            phrase in norm_msg
            for phrase in ("busca otros", "buscar otros", "volver a buscar", "busca de nuevo", "nueva busqueda")
        )
        trigger_type = "manual" if (request.force_search or result.user_requested_search_now) else "automatica"
        SEARCH_LOGGER.info(
            "[session=%s] DECISION_BUSQUEDA | ejecutar=si | tipo=%s | motivo=%s | firma=%s | bypass_cache=%s",
            request.session_id,
            trigger_type,
            decision.reason,
            decision.search_signature,
            wants_fresh_refresh,
        )

        telemetry = SearchCycleTelemetry(session_id=request.session_id)
        search_outcome = self._search_strategy.search(
            updated_prefs,
            mode=response.search_mode,
            session_id=request.session_id,
            search_reason=f"{trigger_type}:{decision.reason}",
            bypass_cache=wants_fresh_refresh,
            telemetry=telemetry,
        )

        if search_outcome.error_message:
            response.search_executed = False
            response.search_query = search_outcome.query
            response.message = (
                f"{response.message}\n\n"
                f"Nota de búsqueda: {search_outcome.error_message} "
                "Podemos seguir ajustando tus preferencias o reintentarlo cuando gustes."
            )
            return response

        response.results = search_outcome.results
        response.search_executed = True
        response.search_query = search_outcome.query
        response.search_signature = decision.search_signature
        response.available_filters = search_outcome.filters
        response.match_status = search_outcome.match_status
        response.missing_criteria = search_outcome.missing_criteria
        response.unverified_criteria = search_outcome.unverified_criteria
        response.used_external_fallback = search_outcome.used_external_fallback
        response.preferred_results_count = search_outcome.preferred_results_count
        response.external_results_count = search_outcome.external_results_count
        response.status = ConversationStatus.READY_TO_SEARCH
        response.can_search_now = True

        if search_outcome.match_status == "exact" and search_outcome.results:
            response.needs_more_info = False
            response.needs_clarification = False
            response.current_question = None
            response.question_type = QuestionType.NONE
            response.suggested_options = []
            if search_outcome.used_external_fallback:
                if search_outcome.preferred_results_count > 0:
                    response.message = (
                        f"{response.message}\n\n"
                        "Nota sobre proveedores: no encontré suficientes ofertas válidas solo entre "
                        "los proveedores preferentes, así que complementé con una tienda externa "
                        "claramente identificada."
                    )
                else:
                    response.message = (
                        f"{response.message}\n\n"
                        "Nota sobre proveedores: no aparecieron ofertas válidas de los proveedores "
                        "preferentes para esta consulta en Google Shopping, por lo que muestro "
                        "alternativas válidas de tiendas externas."
                    )
            return response

        # Partial or no useful matches: communicate transparently what was missing/unverified
        # and let the user decide how to proceed without altering required criteria unilaterally.
        feedback = self._compose_partial_or_none_feedback(
            preferences=updated_prefs,
            outcome=search_outcome,
            history=request.history,
        )
        response.message = feedback.message
        response.current_question = feedback.current_question
        response.needs_more_info = True
        response.needs_clarification = True
        response.question_type = (
            QuestionType.SINGLE_CHOICE if feedback.suggested_options else QuestionType.FREE_TEXT
        )
        response.suggested_options = [
            SuggestedOption(
                id=opt.id,
                label=opt.label,
                value=opt.value,
                description=opt.description,
            )
            for opt in feedback.suggested_options[:4]
        ]
        return response

    def _compose_partial_or_none_feedback(
        self,
        *,
        preferences: PhonePreferences,
        outcome: PhoneSearchResult,
        history: list[dict[str, str]],
    ) -> _SearchOutcomeFeedback:
        """Generate an honest explanation of exact/partial gaps and contextual next options."""
        results_summary = [
            {
                "title": item.title,
                "matched_criteria": item.matched_criteria,
                "missing_criteria": item.missing_criteria,
                "unverified_criteria": item.unverified_criteria,
                "condition": item.condition,
                "color": item.color,
                "storage_gb": item.storage_gb,
                "price": item.original_price_text or item.price,
                "source": item.source,
            }
            for item in outcome.results
        ]

        if self._llm_service is not None and self._llm_service.is_configured:
            instruction = (
                "Eres Alonso, asesor honesto y transparente de compras en MXcomp.\n"
                "Acabas de ejecutar una búsqueda real en Google Shopping que devolvió "
                f"match_status='{outcome.match_status}'.\n"
                "REGLAS OBLIGATORIAS:\n"
                "1. Explica con claridad y empatía qué criterios SÍ cumplen los resultados "
                "(si hay resultados) y cuál característica específica NO se encontró o NO se pudo confirmar.\n"
                "2. Distingue explícitamente entre algo que NO coincide (conflicto) y algo que "
                "NO pudo verificarse en la ficha del producto.\n"
                "3. NUNCA presentes coincidencias parciales como exactas ni inventes datos.\n"
                "4. NUNCA elimines ni flexibilices por tu cuenta un requisito marcado como 'required'.\n"
                "5. Si used_external_fallback=true, aclara con naturalidad que se complementaron las "
                "opciones con tiendas externas (sin presentarlas como preferentes).\n"
                "6. Ofrece 2 a 4 suggested_options contextuales y específicas al problema actual "
                "(ej. mantener el requisito y probar otra estrategia/variante, cambiar la preferencia "
                "flexible, ajustar presupuesto o almacenamiento). No uses frases genéricas mecánicas."
            )
            prompt = (
                f"Preferencias del usuario: {preferences.model_dump_json()}\n"
                f"Consulta ejecutada: {outcome.query}\n"
                f"used_external_fallback={outcome.used_external_fallback} "
                f"(preferentes={outcome.preferred_results_count}, externas={outcome.external_results_count})\n"
                f"Criterios no encontrados/en conflicto: {outcome.missing_criteria}\n"
                f"Criterios no verificables en ficha: {outcome.unverified_criteria}\n"
                f"Resultados seleccionados: {results_summary}\n"
                f"Nota técnica: {outcome.note}"
            )
            try:
                return self._llm_service.generate_structured(
                    system_instruction=instruction,
                    user_prompt=prompt,
                    response_schema=_SearchOutcomeFeedback,
                    history=history,
                    temperature=0.3,
                )
            except (GeminiConfigurationError, GeminiServiceError):
                pass

        # Deterministic factual fallback strictly grounded in observed audit lists.
        parts: list[str] = []
        if outcome.match_status == "partial" and outcome.results:
            matched_preview = outcome.results[0].matched_criteria
            if matched_preview:
                parts.append(
                    "Encontré opciones parciales que sí cumplen: "
                    + ", ".join(matched_preview)
                    + "."
                )
            else:
                parts.append("Encontré opciones parciales cercanas a lo que buscas.")
            if outcome.missing_criteria:
                parts.append("Sin embargo, no coincide: " + "; ".join(outcome.missing_criteria) + ".")
            if outcome.unverified_criteria:
                parts.append(
                    "Además, no pude confirmar en la ficha: "
                    + "; ".join(outcome.unverified_criteria)
                    + "."
                )
            if outcome.used_external_fallback:
                parts.append(
                    "Complementé los resultados con tiendas externas al no haber suficientes "
                    "ofertas válidas entre los proveedores preferentes."
                )
            parts.append("¿Prefieres revisar estas alternativas o ajustar alguno de estos criterios?")
        else:
            parts.append(
                outcome.note
                or "No encontré opciones confiables que cumplan todos tus requisitos indispensables."
            )
            parts.append("¿Te gustaría modificar alguno de tus criterios o probar con otra variante?")

        return _SearchOutcomeFeedback(
            message=" ".join(parts),
            current_question="¿Cómo deseas continuar?",
            suggested_options=[],
        )
