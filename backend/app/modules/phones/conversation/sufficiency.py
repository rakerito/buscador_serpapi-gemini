"""Evaluates when collected smartphone preferences justify automatic vs manual search."""

import hashlib
import json
from dataclasses import dataclass

from app.modules.phones.schemas import PhoneBranchState, PhonePreferences
from app.modules.phones.search.normalizer import normalize_text
from app.shared.response_schema import SearchMode
from app.shared.spec_translator import CategorySpecTranslator

_EXPLICIT_REFRESH_PHRASES: tuple[str, ...] = (
    "busca otros",
    "buscar otros",
    "otras opciones",
    "otra busqueda",
    "nueva busqueda",
    "volver a buscar",
    "busca de nuevo",
    "ya busca",
    "ya hacer busqueda",
    "buscar ahora",
    "haz la busqueda",
)


@dataclass(frozen=True)
class SufficiencyDecision:
    """Decision on whether to execute SerpAPI search on the current turn."""

    should_search: bool
    can_build_query: bool
    search_signature: str
    criteria_changed: bool
    reason: str
    missing_critical_info: str | None = None


class SearchSufficiencyEvaluator:
    """Separates minimal query readiness from full conversational understanding."""

    def __init__(self, spec_translator: CategorySpecTranslator | None = None) -> None:
        self._spec_translator = spec_translator or CategorySpecTranslator()

    def evaluate(
        self,
        *,
        mode: SearchMode,
        preferences: PhonePreferences,
        branch_state: PhoneBranchState,
        user_message: str,
        force_search: bool,
        user_requested_search_now: bool,
        is_asking_user: bool,
        needs_more_info: bool,
        needs_sufficiently_understood: bool,
        user_has_no_more_preferences: bool,
        last_search_signature: str | None,
        needs_clarification: bool = False,
    ) -> SufficiencyDecision:
        """Decide whether SerpAPI should run automatically, manually, or wait for exploration."""
        signature = self.compute_signature(mode=mode, preferences=preferences)
        criteria_changed = signature != last_search_signature
        norm_msg = normalize_text(user_message)
        explicit_refresh = force_search or user_requested_search_now or any(
            phrase in norm_msg for phrase in _EXPLICIT_REFRESH_PHRASES
        )

        missing_for_query = self._missing_for_manual_search(mode=mode, preferences=preferences)
        can_build_query = missing_for_query is None

        # 1. Manual search («Ya hacer búsqueda» or explicit search command):
        #    Runs immediately using available preferences if minimal query info exists.
        if explicit_refresh:
            if missing_for_query is not None:
                return SufficiencyDecision(
                    should_search=False,
                    can_build_query=False,
                    search_signature=signature,
                    criteria_changed=criteria_changed,
                    reason="missing_critical_info_for_manual_search",
                    missing_critical_info=missing_for_query,
                )
            return SufficiencyDecision(
                should_search=True,
                can_build_query=True,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="explicit_user_search_request",
            )

        # 2. Prevent repeated automatic searches when search-affecting criteria did not change.
        if not criteria_changed and last_search_signature is not None:
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=False,
                reason="criteria_unchanged_skip_duplicate_search",
            )

        if not can_build_query or needs_clarification:
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="missing_query_data_or_clarification",
            )

        # 3. CRITICAL: Never run an automatic search if Alonso is STILL asking the user
        #    a preference question in this turn (unless user said they have no more preferences).
        if (is_asking_user or needs_more_info) and not user_has_no_more_preferences:
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="assistant_still_exploring_preferences",
            )

        # 4. Never auto-search on the first exploratory turn merely for recognizing a product,
        #    unless the user explicitly stated they have no further preferences.
        has_explored_followups = (
            branch_state.turns_in_mode >= 2 or len(branch_state.asked_topics) >= 1
        )
        if not has_explored_followups and not user_has_no_more_preferences:
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="explore_relevant_needs_before_auto_search",
            )

        # 5. Ensure product condition (nuevo / usado / reacondicionado / indiferente) was addressed
        #    before auto-searching, unless user indicated no further preferences.
        condition_addressed = (
            preferences.condition is not None
            or any("condition" in t.lower() or "condicion" in t.lower() for t in branch_state.asked_topics)
            or user_has_no_more_preferences
        )
        if not condition_addressed:
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="awaiting_product_condition_preference",
            )

        # 6. Do not auto-search if general needs (like "mucho almacenamiento") haven't been
        #    clarified into concrete verifiable specs yet (unless user skipped extra preferences).
        translation = self._spec_translator.translate(
            category="phones",
            expressions=[*preferences.must_have_features, *preferences.priorities, *preferences.use_cases],
            concrete_values={
                "storage_gb": preferences.storage_gb,
                "ram_gb": preferences.ram_gb,
                "technical_specs": preferences.technical_specs,
            },
        )
        if translation.ambiguous_needs and not user_has_no_more_preferences:
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="awaiting_clarification_of_ambiguous_specs",
            )

        # 7. Branch-specific automatic sufficiency checks (conversational understanding).
        if mode == SearchMode.EXACT_PRODUCT:
            variant_or_condition_known = bool(
                preferences.storage_gb is not None
                or preferences.condition
                or preferences.variant
                or preferences.color
                or user_has_no_more_preferences
            )
            if preferences.model and needs_sufficiently_understood and variant_or_condition_known:
                return SufficiencyDecision(
                    should_search=True,
                    can_build_query=True,
                    search_signature=signature,
                    criteria_changed=criteria_changed,
                    reason="exact_product_and_preferences_understood",
                )
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="awaiting_exact_product_preferences_exploration",
            )

        if mode == SearchMode.MAX_BUDGET:
            has_budget = preferences.max_budget is not None and preferences.max_budget > 0
            has_currency = bool(preferences.currency)
            has_direction = bool(preferences.priorities or preferences.use_cases)
            if has_budget and has_currency and has_direction and (
                needs_sufficiently_understood or user_has_no_more_preferences
            ):
                return SufficiencyDecision(
                    should_search=True,
                    can_build_query=True,
                    search_signature=signature,
                    criteria_changed=criteria_changed,
                    reason="max_budget_needs_understood",
                )
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="awaiting_max_budget_priorities_and_tradeoffs",
            )

        if mode == SearchMode.FEATURE_BASED:
            has_clear_reqs = bool(
                preferences.use_cases
                or preferences.must_have_features
                or preferences.priorities
                or preferences.technical_specs
                or preferences.storage_gb is not None
                or preferences.ram_gb is not None
            )
            if has_clear_reqs and (
                needs_sufficiently_understood or user_has_no_more_preferences
            ):
                return SufficiencyDecision(
                    should_search=True,
                    can_build_query=True,
                    search_signature=signature,
                    criteria_changed=criteria_changed,
                    reason="feature_based_needs_understood",
                )
            return SufficiencyDecision(
                should_search=False,
                can_build_query=can_build_query,
                search_signature=signature,
                criteria_changed=criteria_changed,
                reason="awaiting_feature_depth_or_mandatory_vs_optional",
            )

        return SufficiencyDecision(
            should_search=False,
            can_build_query=False,
            search_signature=signature,
            criteria_changed=criteria_changed,
            reason="mode_unspecified",
        )

    @staticmethod
    def _missing_for_manual_search(
        *,
        mode: SearchMode,
        preferences: PhonePreferences,
    ) -> str | None:
        if mode == SearchMode.EXACT_PRODUCT and not preferences.model:
            return "Indícame al menos el modelo aproximado del celular que quieres buscar."
        if mode == SearchMode.MAX_BUDGET and (preferences.max_budget is None or preferences.max_budget <= 0):
            return "Necesito que me indiques tu presupuesto máximo antes de buscar opciones dentro de ese límite."
        if mode == SearchMode.FEATURE_BASED and not (
            preferences.use_cases
            or preferences.must_have_features
            or preferences.priorities
            or preferences.technical_specs
            or preferences.storage_gb is not None
            or preferences.ram_gb is not None
            or preferences.brand
        ):
            return "Cuéntame al menos una característica o uso principal para hacer una búsqueda útil."
        return None

    @staticmethod
    def compute_signature(
        *,
        mode: SearchMode,
        preferences: PhonePreferences,
    ) -> str:
        """Build a canonical hash of all search-affecting criteria."""
        payload = {
            "mode": mode.value,
            "brand": (preferences.brand or "").strip().lower(),
            "model": (preferences.model or "").strip().lower(),
            "variant": (preferences.variant or "").strip().lower(),
            "storage_gb": preferences.storage_gb,
            "ram_gb": preferences.ram_gb,
            "color": (preferences.color or "").strip().lower(),
            "condition": (preferences.condition or "").strip().lower(),
            "max_budget": preferences.max_budget,
            "currency": (preferences.currency or "").strip().upper(),
            "budget_flexible": preferences.budget_flexible,
            "use_cases": sorted(v.strip().lower() for v in preferences.use_cases),
            "must_have_features": sorted(
                v.strip().lower() for v in preferences.must_have_features
            ),
            "nice_to_have_features": sorted(
                v.strip().lower() for v in preferences.nice_to_have_features
            ),
            "priorities": sorted(v.strip().lower() for v in preferences.priorities),
            "technical_specs": {
                k.strip().lower(): v.strip().lower()
                for k, v in sorted(preferences.technical_specs.items())
            },
            "constraint_levels": {
                k.strip().lower(): v
                for k, v in sorted(preferences.constraint_levels.items())
            },
        }
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
