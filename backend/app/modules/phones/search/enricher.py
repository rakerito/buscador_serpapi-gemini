"""Selective finalist enrichment using SerpAPI product/immersive endpoints."""

from typing import Any

from app.core.diagnostics import SEARCH_LOGGER, SearchCycleTelemetry
from app.core.search_service import (
    SerpApiConfigurationError,
    SerpApiServiceError,
    ShoppingSearchService,
)
from app.modules.phones.schemas import PhonePreferences
from app.modules.phones.search.normalizer import (
    NormalizedPhoneCandidate,
    SerpApiPhoneNormalizer,
    normalize_text,
)
from app.shared.providers import ProviderClassifier
from app.shared.response_schema import SearchMode


class PhoneFinalistEnricher:
    """Enriches only top finalist candidates when critical merchant or variant info is missing."""

    def __init__(
        self,
        search_service: ShoppingSearchService | None = None,
        *,
        provider_classifier: ProviderClassifier | None = None,
        max_finalists: int = 2,
    ) -> None:
        self._search_service = search_service
        self._provider_classifier = provider_classifier or ProviderClassifier()
        self._max_finalists = max_finalists

    def enrich_finalists(
        self,
        finalists: list[NormalizedPhoneCandidate],
        preferences: PhonePreferences | None = None,
        *,
        mode: SearchMode = SearchMode.FEATURE_BASED,
        session_id: str | None = None,
        telemetry: SearchCycleTelemetry | None = None,
    ) -> list[NormalizedPhoneCandidate]:
        """Selectively query SerpAPI detail endpoint ONLY when justified and never fail search."""
        if self._search_service is None or not self._search_service.is_configured:
            return finalists

        seen_endpoints: set[str] = set()
        seen_product_ids: set[str] = set()
        seen_offer_keys: set[tuple[str, str, float | None]] = set()

        for candidate in finalists[: self._max_finalists]:
            reasons = self._enrichment_reasons(candidate, preferences, mode=mode)
            if not reasons:
                continue

            endpoint = candidate.serpapi_product_api or candidate.serpapi_immersive_product_api
            if not endpoint:
                continue

            prod_id = candidate.product.original_product_id
            offer_key = (
                normalize_text(candidate.product.commercial_name or candidate.product.title),
                normalize_text(candidate.product.source or ""),
                round(candidate.product.price, 2) if candidate.product.price is not None else None,
            )
            if (
                endpoint in seen_endpoints
                or (prod_id and prod_id in seen_product_ids)
                or offer_key in seen_offer_keys
            ):
                continue

            seen_endpoints.add(endpoint)
            if prod_id:
                seen_product_ids.add(prod_id)
            seen_offer_keys.add(offer_key)

            reason_str = ",".join(reasons)
            SEARCH_LOGGER.info(
                "[session=%s] ENRICH_SELECTED | producto=%r | motivo=%s",
                session_id or "-",
                candidate.product.title,
                reason_str,
            )
            if telemetry is not None:
                telemetry.enrichment_selected.append(candidate.product.title)
                telemetry.enrichment_reasons.append(f"{candidate.product.title[:35]} ({reason_str})")

            try:
                detail = self._search_service.fetch_product_detail(
                    endpoint,
                    session_id=session_id,
                    origin="enricher",
                    reason=reason_str,
                    telemetry=telemetry,
                )
            except (SerpApiConfigurationError, SerpApiServiceError, Exception):
                # Enrichment failure must never interrupt or discard search results.
                continue

            self._apply_enrichment(candidate, detail)

        return finalists

    @staticmethod
    def _enrichment_reasons(
        candidate: NormalizedPhoneCandidate,
        preferences: PhonePreferences | None = None,
        *,
        mode: SearchMode = SearchMode.FEATURE_BASED,
    ) -> list[str]:
        """Return concrete reasons for enrichment; empty list means no API call is justified."""
        p = candidate.product
        has_endpoint = bool(
            candidate.serpapi_product_api or candidate.serpapi_immersive_product_api
        )
        if not has_endpoint:
            return []

        reasons: list[str] = []
        if p.multiple_sources:
            reasons.append("multiple_sources_seller_disambiguation")
        if p.provider_tier == "unverified":
            reasons.append("unverified_provider")

        if preferences is not None:
            storage_imp = preferences.importance_of(
                "storage_gb",
                "required" if mode == SearchMode.EXACT_PRODUCT else "preferred",
            )
            if (
                preferences.storage_gb is not None
                and storage_imp != "flexible"
                and p.storage_gb is None
                and (storage_imp == "required" or mode == SearchMode.EXACT_PRODUCT)
            ):
                reasons.append("missing_requested_storage")

            if (
                preferences.color is not None
                and preferences.importance_of("color") == "required"
                and p.color is None
            ):
                reasons.append("missing_required_color")

            if (
                preferences.ram_gb is not None
                and preferences.importance_of("ram_gb") == "required"
                and "ram" not in p.technical_specs
            ):
                reasons.append("missing_required_ram")

            if preferences.must_have_features and PhoneFinalistEnricher._has_unverified_mandatory_feature(
                candidate, preferences.must_have_features
            ):
                reasons.append("missing_mandatory_feature")

            desired_cond = normalize_text(preferences.condition or "")
            cond_imp = preferences.importance_of("condition")
            if (
                desired_cond
                and not any(tok in desired_cond for tok in ("indiferente", "cualquiera"))
                and cond_imp == "required"
                and p.condition == "unknown"
            ):
                wants_second_hand = any(
                    tok in desired_cond for tok in ("usado", "used", "reacondicionado", "refurbished")
                )
                has_catalog_api = candidate.serpapi_product_api is not None
                if has_catalog_api or p.multiple_sources or p.provider_tier == "unverified" or wants_second_hand:
                    reasons.append("missing_requested_condition")

        return reasons

    @staticmethod
    def _has_unverified_mandatory_feature(
        candidate: NormalizedPhoneCandidate,
        must_have_features: list[str],
    ) -> bool:
        p = candidate.product
        searchable = normalize_text(
            " ".join(
                [
                    p.title,
                    *p.verified_specs,
                    *p.technical_specs.values(),
                ]
            )
        )
        for feat in must_have_features:
            tokens = [tok for tok in normalize_text(feat).split() if len(tok) >= 2]
            if tokens and not all(tok in searchable for tok in tokens):
                return True
        return False

    @staticmethod
    def _needs_enrichment(
        candidate: NormalizedPhoneCandidate,
        preferences: PhonePreferences | None = None,
        *,
        mode: SearchMode = SearchMode.FEATURE_BASED,
    ) -> bool:
        return bool(PhoneFinalistEnricher._enrichment_reasons(candidate, preferences, mode=mode))

    def _apply_enrichment(
        self,
        candidate: NormalizedPhoneCandidate,
        detail: dict[str, Any],
    ) -> None:
        """Apply strictly verified fields from product/immersive detail payload."""
        p = candidate.product
        if p.link_type == "google_shopping" and p.url and not p.google_shopping_url:
            p.google_shopping_url = p.url

        product_results = detail.get("product_results")
        stores_from_pr: list[Any] = []
        extra_detail_texts: list[str] = []

        if isinstance(product_results, dict):
            spec_lists: list[Any] = []
            for key in ("specs", "specifications", "highlights"):
                if isinstance(product_results.get(key), list):
                    spec_lists.extend(product_results[key])
            about = product_results.get("about_the_product")
            if isinstance(about, dict):
                if isinstance(about.get("description"), str):
                    extra_detail_texts.append(about["description"])
                if isinstance(about.get("features"), list):
                    spec_lists.extend(about["features"])

            for spec in spec_lists[:16]:
                if isinstance(spec, dict) and spec.get("title") and spec.get("value"):
                    title_str = str(spec["title"]).strip()
                    val_str = str(spec["value"]).strip()
                    label = f"{title_str}: {val_str}"
                    extra_detail_texts.append(label)
                    if label not in p.verified_specs:
                        p.verified_specs.append(label)
                    norm_key = normalize_text(title_str)
                    if "color" in norm_key and not p.color:
                        detected = SerpApiPhoneNormalizer.extract_color(val_str)
                        p.color = detected or val_str
                    elif any(k in norm_key for k in ("almacenamiento", "capacidad", "memoria interna", "storage")) and not p.storage_gb:
                        detected_storage = SerpApiPhoneNormalizer.extract_storage_gb(val_str)
                        if detected_storage:
                            p.storage_gb = detected_storage
                    elif "ram" in norm_key and "ram" not in p.technical_specs:
                        p.technical_specs["ram"] = val_str
                    elif any(k in norm_key for k in ("procesador", "chip", "cpu")) and "processor" not in p.technical_specs:
                        p.technical_specs["processor"] = val_str
                    elif any(k in norm_key for k in ("pantalla", "display")) and "display" not in p.technical_specs:
                        p.technical_specs["display"] = val_str
                    elif any(k in norm_key for k in ("camara", "camera")) and "camera" not in p.technical_specs:
                        p.technical_specs["camera"] = val_str
                    elif any(k in norm_key for k in ("bateria", "battery")) and "battery" not in p.technical_specs:
                        p.technical_specs["battery"] = val_str
                    elif any(k in norm_key for k in ("sistema operativo", "operating system", "os")) and "os" not in p.technical_specs:
                        p.technical_specs["os"] = val_str
                elif isinstance(spec, str) and spec.strip():
                    extra_detail_texts.append(spec.strip())
                    if spec.strip() not in p.verified_specs:
                        p.verified_specs.append(spec.strip())

            detail_title = product_results.get("title")
            if isinstance(detail_title, str) and detail_title.strip():
                extra_detail_texts.append(detail_title.strip())
                if not p.color:
                    detected_from_title = SerpApiPhoneNormalizer.extract_color(detail_title)
                    if detected_from_title:
                        p.color = detected_from_title
            if isinstance(product_results.get("stores"), list):
                stores_from_pr = product_results["stores"]

        sellers = (
            detail.get("sellers_results", {}).get("online_sellers")
            if isinstance(detail.get("sellers_results"), dict)
            else None
        )
        if not isinstance(sellers, list):
            sellers = (
                stores_from_pr
                if stores_from_pr
                else (detail.get("stores") if isinstance(detail.get("stores"), list) else [])
            )

        if sellers:
            chosen: dict[str, Any] | None = None
            if p.source:
                norm_src = normalize_text(p.source)
                for entry in sellers:
                    if isinstance(entry, dict) and norm_src in normalize_text(str(entry.get("name") or "")):
                        chosen = entry
                        break
            if chosen is None and isinstance(sellers[0], dict):
                chosen = sellers[0]

            if chosen:
                seller_link = chosen.get("link") or chosen.get("direct_link")
                seller_name = chosen.get("name")
                explicit_seller = chosen.get("seller") or chosen.get("sold_by")
                shipper_name = chosen.get("shipped_by") or chosen.get("fulfillment")
                for text_field in (chosen.get("title"), chosen.get("tag")):
                    if isinstance(text_field, str) and text_field.strip():
                        extra_detail_texts.append(text_field.strip())

                if isinstance(seller_link, str) and seller_link.startswith("http"):
                    if "google." not in seller_link.lower():
                        p.direct_store_url = seller_link
                        p.link_type = "direct_store"
                        p.url = seller_link
                if isinstance(seller_name, str) and seller_name.strip() and not p.source:
                    p.source = seller_name.strip()

                classification = self._provider_classifier.classify(
                    source=seller_name if isinstance(seller_name, str) else p.source,
                    direct_store_url=p.direct_store_url,
                    seller_name=explicit_seller if isinstance(explicit_seller, str) else None,
                    shipper_name=shipper_name if isinstance(shipper_name, str) else None,
                )
                p.provider_tier = classification.provider_tier
                p.provider_id = classification.provider_id
                p.provider_name = classification.provider_name
                p.platform_name = classification.platform_name
                p.seller_name = classification.seller_name
                p.shipper_name = classification.shipper_name
                candidate.provider_priority_rank = classification.priority_rank

                availability = chosen.get("availability") or chosen.get("in_stock")
                details_offers = chosen.get("details_and_offers")
                if isinstance(details_offers, list):
                    extra_detail_texts.extend(str(d) for d in details_offers if isinstance(d, str))
                if availability is True or (
                    isinstance(availability, str)
                    and "stock" in normalize_text(availability)
                ) or (
                    isinstance(details_offers, list)
                    and any("en stock" in normalize_text(str(d)) for d in details_offers)
                ):
                    p.availability_status = "confirmed"

        if extra_detail_texts:
            combined_extra = " · ".join(extra_detail_texts)
            if p.storage_gb is None:
                found_storage = SerpApiPhoneNormalizer.extract_storage_gb(combined_extra)
                if found_storage:
                    p.storage_gb = found_storage
                    p.technical_specs["storage"] = (
                        f"{found_storage // 1024} TB"
                        if found_storage >= 1024 and found_storage % 1024 == 0
                        else f"{found_storage} GB"
                    )
            if p.color is None:
                found_color = SerpApiPhoneNormalizer.extract_color(combined_extra)
                if found_color:
                    p.color = found_color
                    p.technical_specs["color"] = found_color
            if p.condition == "unknown":
                det_cond, det_raw = SerpApiPhoneNormalizer.extract_condition(title=combined_extra)
                if det_cond != "unknown":
                    p.condition = det_cond
                    p.condition_raw = p.condition_raw or det_raw
            extracted_extra = SerpApiPhoneNormalizer.extract_technical_specs(
                text=combined_extra,
                storage_gb=p.storage_gb,
                color=p.color,
            )
            for k, v in extracted_extra.items():
                p.technical_specs.setdefault(k, v)
