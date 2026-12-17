"""Validation and deduplication controls for normalized Google Shopping phone offers."""

import re
from statistics import median

from app.core.diagnostics import SearchCycleTelemetry
from app.modules.phones.schemas import PhonePreferences
from app.modules.phones.search.normalizer import NormalizedPhoneCandidate, normalize_text

_ACCESSORY_TERMS: tuple[str, ...] = (
    "funda",
    "case",
    "cover",
    "protector",
    "mica",
    "cristal templado",
    "tempered glass",
    "cargador",
    "charger",
    "cable",
    "adaptador",
    "adapter",
    "audifonos",
    "auriculares",
    "earbuds",
    "airpods",
    "soporte",
    "holder",
    "correa",
    "estuche",
    "carcasa",
    "bumper",
    "skin",
    "magsafe wallet",
    "power bank",
    "bateria externa",
    "tripie",
    "lente para",
)

_PHONE_SALVAGE_TERMS: tuple[str, ...] = ("smartphone", "celular", "telefono", "dual sim", "5g", "gb")


class PhoneOfferValidator:
    """Detects accessories, suspicious prices, duplicates, and condition mismatches."""

    def validate_and_deduplicate(
        self,
        candidates: list[NormalizedPhoneCandidate],
        preferences: PhonePreferences,
        *,
        telemetry: SearchCycleTelemetry | None = None,
    ) -> list[NormalizedPhoneCandidate]:
        """Flag quality issues, exclude accessories, and collapse duplicate offers."""
        annotated: list[NormalizedPhoneCandidate] = []
        excluded_accessories = 0
        for candidate in candidates:
            is_acc = self._is_accessory(candidate.product.title)
            candidate.is_accessory = is_acc
            if is_acc:
                candidate.product.quality_flags.append("accessory_detected")
                excluded_accessories += 1
                continue
            annotated.append(candidate)

        self._flag_suspicious_prices(annotated)
        suspicious_count = sum(1 for c in annotated if c.product.is_suspicious_price)
        deduped = self._deduplicate_offers(annotated)
        duplicates_collapsed = len(annotated) - len(deduped)
        filtered = self._apply_condition_filter(deduped, preferences)

        if telemetry is not None:
            telemetry.excluded_accessories = excluded_accessories
            telemetry.suspicious_prices = suspicious_count
            telemetry.duplicates_collapsed = duplicates_collapsed

        return filtered

    @staticmethod
    def _is_accessory(title: str) -> bool:
        norm = normalize_text(title)
        if norm.startswith(("for ", "para ")):
            if any(term in norm for term in _ACCESSORY_TERMS):
                return True
        for term in _ACCESSORY_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", norm):
                # Avoid false positive if title says e.g. "Smartphone 256GB incluye funda"
                if any(word in norm for word in ("incluye funda", "con funda", "con cargador")):
                    continue
                if "tempered glass" in norm or "phone cover" in norm or norm.startswith(("funda ", "case ", "mica ", "cargador ", "cable ")):
                    return True
                # If no genuine phone capacity/device context exists, treat as accessory.
                if not re.search(r"\b(128|256|512)\s*gb\b|\b1\s*tb\b", norm):
                    return True
                if any(w in norm for w in ("funda", "case", "cover", "mica", "protector", "carcasa")):
                    return True
        return False

    @staticmethod
    def _flag_suspicious_prices(candidates: list[NormalizedPhoneCandidate]) -> None:
        comparable_prices = [
            c.product.price
            for c in candidates
            if c.product.price is not None
            and not c.price_text_mismatch
            and 900.0 <= c.product.price <= 90000.0
            and c.product.currency in (None, "MXN")
        ]
        med = median(comparable_prices) if len(comparable_prices) >= 3 else None

        for candidate in candidates:
            product = candidate.product
            price = product.price
            if price is None or price <= 0:
                product.is_suspicious_price = True
                product.suspicious_price_reason = "Sin precio numérico verificable."
                product.confidence_score = min(product.confidence_score, 0.35)
                continue

            if candidate.price_text_mismatch:
                product.is_suspicious_price = True
                product.suspicious_price_reason = (
                    "El texto de precio difiere del valor numérico extraído."
                )
                product.confidence_score = min(product.confidence_score, 0.3)
                continue

            # Heuristic sanity checks for smartphone pricing (respecting currency when known).
            if product.currency in (None, "MXN"):
                if price < 900.0:
                    product.is_suspicious_price = True
                    product.suspicious_price_reason = (
                        "Precio anormalmente bajo para un smartphone completo."
                    )
                    product.confidence_score = min(product.confidence_score, 0.25)
                    continue
                if price > 95000.0:
                    product.is_suspicious_price = True
                    product.suspicious_price_reason = (
                        "Precio extremadamente elevado para un smartphone."
                    )
                    product.confidence_score = min(product.confidence_score, 0.2)
                    continue
                if med is not None and (price >= med * 3.2 or price <= med * 0.25):
                    product.is_suspicious_price = True
                    product.suspicious_price_reason = (
                        "Precio atípico respecto a ofertas comparables del mismo segmento."
                    )
                    product.confidence_score = min(product.confidence_score, 0.3)

    @staticmethod
    def _deduplicate_offers(
        candidates: list[NormalizedPhoneCandidate],
    ) -> list[NormalizedPhoneCandidate]:
        """Collapse identical seller/price/variant duplicates while preserving distinct offers."""
        seen_signatures: set[tuple[Any, ...]] = set()
        deduped: list[NormalizedPhoneCandidate] = []

        for candidate in candidates:
            p = candidate.product
            key_base = p.original_product_id or normalize_text(p.title)
            signature = (
                key_base,
                p.storage_gb,
                normalize_text(p.source or ""),
                round(p.price, 2) if p.price is not None else None,
                p.condition,
            )
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            deduped.append(candidate)
        return deduped

    @staticmethod
    def _apply_condition_filter(
        candidates: list[NormalizedPhoneCandidate],
        preferences: PhonePreferences,
    ) -> list[NormalizedPhoneCandidate]:
        """Exclude used/refurbished items only when user explicitly asks for new condition."""
        desired = normalize_text(preferences.condition or "")
        if any(tok in desired for tok in ("nuevo", "new", "sellado")):
            return [
                c
                for c in candidates
                if c.product.condition not in ("used", "refurbished")
            ]
        return candidates

