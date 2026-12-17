"""Search execution pipeline for the phones module using SerpAPI Google Shopping."""

from dataclasses import dataclass, field
from typing import Any

from app.core.diagnostics import SEARCH_LOGGER, SearchCycleTelemetry
from app.core.search_service import (
    SerpApiConfigurationError,
    SerpApiServiceError,
    ShoppingSearchService,
)
from app.modules.phones.schemas import PhonePreferences
from app.modules.phones.search.enricher import PhoneFinalistEnricher
from app.modules.phones.search.normalizer import (
    FilterOptionGroup,
    SerpApiPhoneNormalizer,
    normalize_text,
)
from app.modules.phones.search.query_builder import PhoneQueryBuilder
from app.modules.phones.search.ranker import PhoneOfferRanker
from app.modules.phones.search.validator import PhoneOfferValidator
from app.shared.product_schema import MatchType, ProductItem
from app.shared.providers import ProviderClassifier
from app.shared.response_schema import SearchMode


@dataclass
class PhoneSearchResult:
    """Output of running the phone search pipeline end-to-end."""

    results: list[ProductItem] = field(default_factory=list)
    query: str = ""
    filters: list[dict[str, Any]] = field(default_factory=list)
    match_status: MatchType = "none"
    exact_match_found: bool = False
    all_exceed_budget: bool = False
    used_external_fallback: bool = False
    preferred_results_count: int = 0
    external_results_count: int = 0
    missing_criteria: list[str] = field(default_factory=list)
    unverified_criteria: list[str] = field(default_factory=list)
    note: str | None = None
    error_message: str | None = None
    real_serpapi_calls: int = 0
    cache_hits: int = 0


class PhoneSearchStrategy:
    """Orchestrates query building, SerpAPI call, justified refinement, ranking, and enrichment."""

    def __init__(
        self,
        *,
        search_service: ShoppingSearchService | None = None,
        query_builder: PhoneQueryBuilder | None = None,
        normalizer: SerpApiPhoneNormalizer | None = None,
        validator: PhoneOfferValidator | None = None,
        ranker: PhoneOfferRanker | None = None,
        enricher: PhoneFinalistEnricher | None = None,
        provider_classifier: ProviderClassifier | None = None,
        default_location: str = "Mexico",
    ) -> None:
        self._search_service = search_service
        self._provider_classifier = provider_classifier or ProviderClassifier()
        self._query_builder = query_builder or PhoneQueryBuilder()
        self._normalizer = normalizer or SerpApiPhoneNormalizer(
            provider_classifier=self._provider_classifier
        )
        self._validator = validator or PhoneOfferValidator()
        self._ranker = ranker or PhoneOfferRanker()
        self._enricher = enricher or PhoneFinalistEnricher(
            search_service=search_service,
            provider_classifier=self._provider_classifier,
        )
        self._default_location = default_location

    def search(
        self,
        preferences: PhonePreferences,
        *,
        mode: SearchMode = SearchMode.FEATURE_BASED,
        session_id: str | None = None,
        search_reason: str = "search",
        bypass_cache: bool = False,
        telemetry: SearchCycleTelemetry | None = None,
    ) -> PhoneSearchResult:
        """Execute Google Shopping search, justified refinements, and rank up to 2 offers."""
        cycle_telemetry = telemetry or SearchCycleTelemetry(session_id=session_id or "-")
        built = self._query_builder.build(
            preferences=preferences,
            mode=mode,
            default_location=self._default_location,
        )

        if self._search_service is None or not self._search_service.is_configured:
            return PhoneSearchResult(
                results=[],
                query=built.query,
                error_message="El servicio de búsqueda con SerpAPI no está configurado.",
            )

        try:
            raw_payload = self._search_service.search_google_shopping(
                query=built.query,
                location=built.location,
                session_id=session_id,
                origin="phones.search_strategy",
                operation_type="main_search",
                reason=search_reason,
                bypass_cache=bypass_cache,
                telemetry=cycle_telemetry,
            )
        except (SerpApiConfigurationError, SerpApiServiceError) as exc:
            cycle_telemetry.emit_summary()
            return PhoneSearchResult(
                results=[],
                query=built.query,
                error_message=str(exc),
                real_serpapi_calls=cycle_telemetry.total_real_calls,
                cache_hits=cycle_telemetry.total_cache_hits,
            )

        candidates, filter_groups = self._normalizer.normalize_search_response(raw_payload)
        filter_dicts = [group.to_dict() for group in filter_groups]
        cycle_telemetry.raw_received = len(candidates)

        if not candidates:
            cycle_telemetry.emit_summary()
            return PhoneSearchResult(
                results=[],
                query=built.query,
                filters=filter_dicts,
                match_status="none",
                note="Google Shopping no devolvió resultados para esa consulta.",
                real_serpapi_calls=cycle_telemetry.total_real_calls,
                cache_hits=cycle_telemetry.total_cache_hits,
            )

        validated = self._validator.validate_and_deduplicate(
            candidates,
            preferences,
            telemetry=cycle_telemetry,
        )
        selection = self._ranker.rank_and_select(
            candidates=validated,
            preferences=preferences,
            mode=mode,
            max_results=2,
        )

        executed_shoprs: set[str] = set()

        # Refinement 1 (justified only if user requires 'nuevo', NO valid 'new' offer exists yet,
        # and Google Shopping exposed a 'Nuevo' shoprs token).
        has_any_new = any(c.product.condition == "new" for c in validated)
        if (
            not selection.exact_match_found
            and not has_any_new
            and preferences.condition
            and "nuevo" in normalize_text(preferences.condition)
        ):
            new_shoprs = self._find_shoprs_token(filter_groups, ("nuevo", "new"))
            if new_shoprs and new_shoprs not in executed_shoprs:
                executed_shoprs.add(new_shoprs)
                SEARCH_LOGGER.info(
                    "[session=%s] REFINAMIENTO_JUSTIFICADO | motivo=sin_ofertas_nuevas_confirmadas | filtro=Nuevo",
                    session_id or "-",
                )
                try:
                    refined_payload = self._search_service.search_google_shopping(
                        query=built.query,
                        location=built.location,
                        shoprs=new_shoprs,
                        session_id=session_id,
                        origin="phones.search_strategy",
                        operation_type="refinement",
                        reason="filter_condition_new",
                        bypass_cache=bypass_cache,
                        telemetry=cycle_telemetry,
                    )
                    extra_candidates, _ = self._normalizer.normalize_search_response(refined_payload)
                    cycle_telemetry.raw_received += len(extra_candidates)
                    if extra_candidates:
                        merged = self._validator.validate_and_deduplicate(
                            [*candidates, *extra_candidates],
                            preferences,
                            telemetry=cycle_telemetry,
                        )
                        refined_selection = self._ranker.rank_and_select(
                            candidates=merged,
                            preferences=preferences,
                            mode=mode,
                            max_results=2,
                        )
                        if refined_selection.exact_match_found or (
                            len(refined_selection.selected) > len(selection.selected)
                        ):
                            candidates = [*candidates, *extra_candidates]
                            validated = merged
                            selection = refined_selection
                except (SerpApiConfigurationError, SerpApiServiceError):
                    pass

        # Refinement 2 (justified only when 0 preferred offers were selected, fewer than 2 valid
        # results or no exact preferred match exists, and a preferred store shoprs filter is present).
        if selection.preferred_count == 0:
            pref_shoprs = self._find_preferred_store_shoprs(filter_groups)
            if pref_shoprs and pref_shoprs not in executed_shoprs:
                executed_shoprs.add(pref_shoprs)
                SEARCH_LOGGER.info(
                    "[session=%s] REFINAMIENTO_JUSTIFICADO | motivo=cero_preferentes_en_seleccion_inicial | filtro=Tiendas_preferente",
                    session_id or "-",
                )
                try:
                    pref_payload = self._search_service.search_google_shopping(
                        query=built.query,
                        location=built.location,
                        shoprs=pref_shoprs,
                        session_id=session_id,
                        origin="phones.search_strategy",
                        operation_type="refinement",
                        reason="filter_preferred_store",
                        bypass_cache=bypass_cache,
                        telemetry=cycle_telemetry,
                    )
                    pref_candidates, _ = self._normalizer.normalize_search_response(pref_payload)
                    cycle_telemetry.raw_received += len(pref_candidates)
                    if pref_candidates:
                        merged = self._validator.validate_and_deduplicate(
                            [*candidates, *pref_candidates],
                            preferences,
                            telemetry=cycle_telemetry,
                        )
                        pref_selection = self._ranker.rank_and_select(
                            candidates=merged,
                            preferences=preferences,
                            mode=mode,
                            max_results=2,
                        )
                        if pref_selection.preferred_count > selection.preferred_count:
                            candidates = [*candidates, *pref_candidates]
                            validated = merged
                            selection = pref_selection
                except (SerpApiConfigurationError, SerpApiServiceError):
                    pass

        finalists = self._enricher.enrich_finalists(
            selection.selected,
            preferences,
            mode=mode,
            session_id=session_id,
            telemetry=cycle_telemetry,
        )

        # Re-evaluate finalists when enrichment resolved previously missing info or links.
        if finalists and any(
            c.product.color
            or c.product.condition != "unknown"
            or c.product.storage_gb is not None
            or c.product.technical_specs
            or c.product.direct_store_url
            for c in finalists
        ):
            re_selection = self._ranker.rank_and_select(
                candidates=finalists,
                preferences=preferences,
                mode=mode,
                max_results=2,
            )
            if re_selection.selected:
                selection = re_selection
                finalists = re_selection.selected

        for candidate in finalists:
            candidate.product.summary = self._build_contextual_summary(
                candidate.product,
                preferences,
            )

        pref_count = sum(1 for c in finalists if c.product.provider_tier == "preferred")
        ext_count = len(finalists) - pref_count

        cycle_telemetry.valid_candidates = len(validated)
        cycle_telemetry.preferred_candidates = sum(
            1 for c in validated if c.product.provider_tier == "preferred"
        )
        cycle_telemetry.external_candidates = len(validated) - cycle_telemetry.preferred_candidates
        cycle_telemetry.final_presented = len(finalists)
        cycle_telemetry.emit_summary()

        return PhoneSearchResult(
            results=[c.product for c in finalists],
            query=built.query,
            filters=filter_dicts,
            match_status=selection.match_status,
            exact_match_found=selection.exact_match_found,
            all_exceed_budget=selection.all_exceed_budget,
            used_external_fallback=ext_count > 0,
            preferred_results_count=pref_count,
            external_results_count=ext_count,
            missing_criteria=selection.missing_criteria,
            unverified_criteria=selection.unverified_criteria,
            note=selection.evaluation_note,
            real_serpapi_calls=cycle_telemetry.total_real_calls,
            cache_hits=cycle_telemetry.total_cache_hits,
        )

    @staticmethod
    def _build_contextual_summary(
        product: ProductItem,
        preferences: PhonePreferences,
    ) -> str | None:
        """Build a concise, strictly verifiable spec summary ordered by user context."""
        specs = product.technical_specs or {}
        need_text = normalize_text(
            " ".join(
                [
                    *preferences.use_cases,
                    *preferences.priorities,
                    *preferences.must_have_features,
                    *preferences.nice_to_have_features,
                ]
            )
        )

        # Order keys dynamically according to what matters most to the user.
        if any(k in need_text for k in ("juego", "jugar", "gaming", "rapido", "rendimiento", "fluido")):
            priority_keys = ("processor", "ram", "display", "battery", "storage", "connectivity", "color")
        elif any(k in need_text for k in ("foto", "fotografia", "camara", "video")):
            priority_keys = ("camera", "storage", "display", "ram", "battery", "processor", "color")
        elif any(k in need_text for k in ("bateria", "autonomia", "duracion", "trabajo")):
            priority_keys = ("battery", "storage", "ram", "processor", "display", "connectivity", "color")
        else:
            priority_keys = ("storage", "ram", "display", "camera", "processor", "battery", "connectivity", "color")

        labels = {
            "processor": "Proc.",
            "ram": "RAM",
            "storage": "Almac.",
            "display": "Pantalla",
            "camera": "Cámara",
            "battery": "Batería",
            "connectivity": "",
            "color": "Color",
        }

        summary_parts: list[str] = []
        for key in priority_keys:
            val = specs.get(key)
            if not val:
                continue
            prefix = labels.get(key, "")
            summary_parts.append(f"{prefix} {val}".strip() if prefix else val)
            if len(summary_parts) >= 4:
                break

        if not summary_parts and product.variant:
            summary_parts.append(product.variant)
        if not summary_parts and product.brand and product.model:
            summary_parts.append(f"{product.brand} {product.model}".strip())

        return " · ".join(summary_parts) if summary_parts else None

    def _find_preferred_store_shoprs(
        self,
        filter_groups: list[FilterOptionGroup],
    ) -> str | None:
        best_rank: int | None = None
        best_token: str | None = None
        for group in filter_groups:
            if "tienda" not in normalize_text(group.filter_type) and "store" not in normalize_text(group.filter_type):
                continue
            for option_label in group.options:
                provider = self._provider_classifier.match_filter_label(option_label)
                if provider is None:
                    continue
                token = group.option_shoprs.get(normalize_text(option_label))
                if not token:
                    continue
                if best_rank is None or provider.priority_rank < best_rank:
                    best_rank = provider.priority_rank
                    best_token = token
        return best_token

    @staticmethod
    def _find_shoprs_token(
        filter_groups: list[FilterOptionGroup],
        target_labels: tuple[str, ...],
    ) -> str | None:
        for group in filter_groups:
            for label in target_labels:
                token = group.option_shoprs.get(normalize_text(label))
                if token:
                    return token
        return None
