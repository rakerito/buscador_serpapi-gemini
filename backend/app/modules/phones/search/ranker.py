"""Deterministic + verifiable product evaluation and ranking (exact, partial, none)."""

import re
from dataclasses import dataclass, field

from app.modules.phones.schemas import ConstraintImportance, PhonePreferences
from app.modules.phones.search.normalizer import NormalizedPhoneCandidate, normalize_text
from app.shared.price_tiers import PriceTierEvaluator
from app.shared.product_schema import MatchType
from app.shared.response_schema import SearchMode

_COLOR_SYNONYM_GROUPS: tuple[set[str], ...] = (
    {"blanco", "white", "estelar", "starlight", "perla", "pearl"},
    {"negro", "black", "medianoche", "midnight", "obsidian", "obsidiana", "grafito", "graphite"},
    {"azul", "blue", "ultramar", "ultramarine", "celeste", "navy"},
    {"natural"},
    {"desierto", "desert"},
    {"verde", "green", "menta", "mint", "oliva", "salvia"},
    {"rosa", "pink", "rose"},
    {"morado", "purple", "violeta", "violet", "lavanda", "lila"},
    {"dorado", "gold", "oro"},
    {"plata", "silver", "plateado"},
    {"gris", "gray", "grey"},
    {"titanio", "titanium"},
)


@dataclass
class CandidateEvaluation:
    """Detailed audit of which user criteria a candidate matches, misses, or leaves unverified."""

    match_type: MatchType
    hard_conflict: bool
    matched_criteria: list[str] = field(default_factory=list)
    missing_criteria: list[str] = field(default_factory=list)
    unverified_criteria: list[str] = field(default_factory=list)
    tier_adequacy_score: float = 0.0
    preference_score: float = 0.0
    value_score: float = 0.0
    reliability_score: float = 0.0
    rating_score: float = 0.0


@dataclass
class RankedSelection:
    """Result of evaluating and selecting up to 2 best phone candidates."""

    selected: list[NormalizedPhoneCandidate]
    match_status: MatchType
    exact_match_found: bool
    all_exceed_budget: bool
    preferred_count: int = 0
    external_count: int = 0
    used_external_fallback: bool = False
    missing_criteria: list[str] = field(default_factory=list)
    unverified_criteria: list[str] = field(default_factory=list)
    evaluation_note: str | None = None


class PhoneOfferRanker:
    """Evaluates normalized offers against active preferences and budget tier adequacy."""

    def __init__(self, tier_evaluator: PriceTierEvaluator | None = None) -> None:
        self._tier_evaluator = tier_evaluator or PriceTierEvaluator()

    def rank_and_select(
        self,
        *,
        candidates: list[NormalizedPhoneCandidate],
        preferences: PhonePreferences,
        mode: SearchMode,
        max_results: int = 2,
    ) -> RankedSelection:
        """Select up to 2 best distinct recommendations honoring required constraints and tier adequacy."""
        reliable = [
            c
            for c in candidates
            if not c.is_accessory
            and not c.product.is_suspicious_price
            and c.product.price is not None
        ]

        if not reliable:
            return RankedSelection(
                selected=[],
                match_status="none",
                exact_match_found=False,
                all_exceed_budget=False,
                evaluation_note="No se encontraron ofertas con precio confiable y verificable.",
            )

        if mode == SearchMode.MAX_BUDGET and preferences.max_budget is not None:
            req_curr = (preferences.currency or "").upper() or None
            within = [
                c
                for c in reliable
                if not (c.product.currency and req_curr and c.product.currency != req_curr)
                and (c.product.price or 0.0) <= preferences.max_budget
            ]
            if not within:
                return RankedSelection(
                    selected=[],
                    match_status="none",
                    exact_match_found=False,
                    all_exceed_budget=True,
                    missing_criteria=[
                        f"Presupuesto máximo de {preferences.max_budget:,.0f} {req_curr or ''}".strip()
                    ],
                    evaluation_note=(
                        f"No se encontraron opciones confiables dentro de tu presupuesto máximo de "
                        f"{preferences.max_budget:,.0f} {req_curr or ''}".strip() + "."
                    ),
                )

        exact_pool: list[tuple[tuple[float, ...], NormalizedPhoneCandidate, CandidateEvaluation]] = []
        partial_pool: list[tuple[tuple[float, ...], NormalizedPhoneCandidate, CandidateEvaluation]] = []
        observed_missing: list[str] = []
        observed_unverified: list[str] = []

        for candidate in reliable:
            evaluation = self.evaluate_candidate(candidate, preferences, mode)
            for m in evaluation.missing_criteria:
                if m not in observed_missing:
                    observed_missing.append(m)
            for u in evaluation.unverified_criteria:
                if u not in observed_unverified:
                    observed_unverified.append(u)

            if evaluation.hard_conflict or evaluation.match_type == "none":
                continue

            # Ranking priority strictly follows:
            # 1. Exact/mandatory constraints compliance
            # 2. Offer identity & basic reliability (verified provider vs unverified)
            # 3. Provider priority (preferred -> external -> unverified)
            # 4. Adequacy to needs & expected price tier
            # 5. Quality-price value, detailed reliability & ratings
            provider_priority = (
                2.0
                if candidate.product.provider_tier == "preferred"
                else (1.0 if candidate.product.provider_tier == "external" else 0.0)
            )
            identity_reliability = (
                1.0 if candidate.product.provider_tier != "unverified" else 0.0
            )
            rank_key = (
                1.0 if evaluation.match_type == "exact" else 0.0,
                identity_reliability,
                provider_priority,
                evaluation.tier_adequacy_score + evaluation.preference_score,
                evaluation.reliability_score + evaluation.value_score + evaluation.rating_score,
                float(-(candidate.provider_priority_rank or 999)),
            )
            if evaluation.match_type == "exact":
                exact_pool.append((rank_key, candidate, evaluation))
            else:
                partial_pool.append((rank_key, candidate, evaluation))

        allow_diff_seller = mode == SearchMode.EXACT_PRODUCT

        if exact_pool:
            exact_pool.sort(key=lambda item: item[0], reverse=True)
            picked = self._pick_distinct_offers(
                exact_pool,
                max_results=max_results,
                allow_same_product_diff_seller=allow_diff_seller,
            )
            pref_count, ext_count = self._count_provider_tiers(picked)
            return RankedSelection(
                selected=picked,
                match_status="exact",
                exact_match_found=True,
                all_exceed_budget=False,
                preferred_count=pref_count,
                external_count=ext_count,
                used_external_fallback=ext_count > 0,
            )

        if partial_pool:
            partial_pool.sort(key=lambda item: item[0], reverse=True)
            picked = self._pick_distinct_offers(
                partial_pool,
                max_results=max_results,
                allow_same_product_diff_seller=allow_diff_seller,
            )
            pref_count, ext_count = self._count_provider_tiers(picked)
            agg_missing: list[str] = []
            agg_unverified: list[str] = []
            for item in picked:
                for m in item.product.missing_criteria:
                    if m not in agg_missing:
                        agg_missing.append(m)
                for u in item.product.unverified_criteria:
                    if u not in agg_unverified:
                        agg_unverified.append(u)

            return RankedSelection(
                selected=picked,
                match_status="partial",
                exact_match_found=False,
                all_exceed_budget=False,
                preferred_count=pref_count,
                external_count=ext_count,
                used_external_fallback=ext_count > 0,
                missing_criteria=agg_missing,
                unverified_criteria=agg_unverified,
                evaluation_note=self._build_partial_note(
                    missing=agg_missing,
                    unverified=agg_unverified,
                ),
            )

        return RankedSelection(
            selected=[],
            match_status="none",
            exact_match_found=False,
            all_exceed_budget=False,
            missing_criteria=observed_missing[:4],
            unverified_criteria=observed_unverified[:4],
            evaluation_note=self._build_none_note(
                missing=observed_missing[:4],
                unverified=observed_unverified[:4],
            ),
        )

    def evaluate_candidate(
        self,
        candidate: NormalizedPhoneCandidate,
        prefs: PhonePreferences,
        mode: SearchMode,
    ) -> CandidateEvaluation:
        """Evaluate every requested criterion and compute tier adequacy without inventing specs."""
        p = candidate.product
        norm_title = normalize_text(p.title)
        matched: list[str] = []
        missing: list[str] = []
        unverified: list[str] = []
        hard_conflict = False
        pref_score = 0.0

        # 1. Brand check
        if prefs.brand and prefs.importance_of("brand") != "flexible":
            req_brand = normalize_text(prefs.brand)
            item_brand = normalize_text(p.brand or "")
            if req_brand in norm_title or req_brand == item_brand:
                matched.append(f"Marca: {p.brand or prefs.brand}")
                pref_score += 1.0
            else:
                hard_conflict = True
                missing.append(f"Marca distinta (buscabas {prefs.brand})")

        # 2. Model / generation / variant check
        if prefs.model:
            model_state, model_msg = self._check_model_match(norm_title, prefs.model)
            if model_state == "match":
                matched.append(f"Modelo: {prefs.model}")
                pref_score += 2.0
            elif model_state == "mismatch":
                if mode == SearchMode.EXACT_PRODUCT or prefs.importance_of("model", "required") == "required":
                    if "generacion" in normalize_text(model_msg) or "parcial" in normalize_text(model_msg):
                        hard_conflict = True
                missing.append(model_msg)
            else:
                unverified.append(model_msg)

        # 3. Internal Storage (GB) check — strictly distinct from RAM!
        if prefs.storage_gb is not None and prefs.importance_of("storage_gb") != "flexible":
            storage_imp = prefs.importance_of(
                "storage_gb",
                "required" if mode == SearchMode.EXACT_PRODUCT else "preferred",
            )
            req_label = (
                f"{prefs.storage_gb // 1024} TB"
                if prefs.storage_gb >= 1024 and prefs.storage_gb % 1024 == 0
                else f"{prefs.storage_gb} GB"
            )
            if p.storage_gb is not None:
                if p.storage_gb == prefs.storage_gb:
                    matched.append(f"Almacenamiento: {req_label}")
                    pref_score += 1.2
                else:
                    if storage_imp == "required":
                        hard_conflict = True
                    missing.append(
                        f"Almacenamiento distinto ({p.storage_gb} GB en lugar de {req_label})"
                    )
            else:
                unverified.append(f"Almacenamiento de {req_label} no confirmado en la ficha")

        # 4. RAM (GB) check — strictly distinct from internal storage!
        if prefs.ram_gb is not None and prefs.importance_of("ram_gb") != "flexible":
            ram_imp = prefs.importance_of("ram_gb", "preferred")
            ram_from_specs = (
                [f"{p.technical_specs['ram']} RAM"] if "ram" in p.technical_specs else []
            )
            cand_ram = self._extract_ram_gb(norm_title, [*p.verified_specs, *ram_from_specs])
            if cand_ram is not None:
                if cand_ram >= prefs.ram_gb:
                    matched.append(f"RAM: {cand_ram} GB")
                    pref_score += 1.1
                else:
                    if ram_imp == "required":
                        hard_conflict = True
                    missing.append(f"RAM menor ({cand_ram} GB en lugar de {prefs.ram_gb} GB)")
            else:
                unverified.append(f"Memoria RAM de {prefs.ram_gb} GB no confirmada en la ficha")

        # 5. Color check
        if prefs.color and prefs.importance_of("color") != "flexible":
            color_imp = prefs.importance_of("color", "preferred")
            color_state, detected_label = self._check_color_match(
                candidate_color=p.color,
                title=p.title,
                verified_specs=p.verified_specs,
                requested_color=prefs.color,
            )
            if color_state == "match":
                matched.append(f"Color: {detected_label or prefs.color}")
                pref_score += 1.2
            elif color_state == "mismatch":
                if color_imp == "required":
                    hard_conflict = True
                missing.append(
                    f"Color distinto ({detected_label} en lugar de {prefs.color})"
                )
            else:
                unverified.append(f"Color {prefs.color} no confirmado en la ficha")

        # 6. Condition check
        if prefs.condition and prefs.importance_of("condition") != "flexible":
            desired_cond = self._normalize_condition_label(prefs.condition)
            cond_imp: ConstraintImportance = prefs.importance_of("condition", "required")
            if desired_cond != "unknown":
                if p.condition == desired_cond:
                    matched.append(f"Condición: {prefs.condition}")
                    pref_score += 1.1
                elif p.condition == "unknown":
                    unverified.append(f"Condición «{prefs.condition}» no confirmada en la ficha")
                else:
                    if cond_imp == "required":
                        hard_conflict = True
                    missing.append(
                        f"Condición distinta ({self._condition_es(p.condition)} en lugar de {prefs.condition})"
                    )

        # 7. Budget check
        if prefs.max_budget is not None and p.price is not None:
            req_curr = (prefs.currency or "").upper() or None
            if p.currency and req_curr and p.currency != req_curr:
                hard_conflict = True
                missing.append(f"Moneda distinta ({p.currency} vs {req_curr})")
            elif p.price > prefs.max_budget:
                hard_conflict = True
                missing.append(f"Supera el presupuesto máximo de {prefs.max_budget:,.0f}")
            else:
                matched.append("Dentro del presupuesto")
                pref_score += 1.0

        # 8. Mandatory features check
        extra_spec_values = [*p.verified_specs, *p.technical_specs.values()]
        for must in prefs.must_have_features:
            feat_state = self._check_feature_in_candidate(
                must,
                norm_title,
                p.storage_gb,
                extra_spec_values,
            )
            if feat_state == "match":
                matched.append(f"Requisito: {must}")
                pref_score += 1.1
            elif feat_state == "mismatch":
                hard_conflict = True
                missing.append(f"No cumple requisito obligatorio: {must}")
            else:
                unverified.append(f"Característica «{must}» no confirmada en el título")

        # 9. Soft priorities & use cases
        for soft in [*prefs.priorities, *prefs.use_cases, *prefs.nice_to_have_features]:
            soft_norm = normalize_text(soft)
            if any(tok in norm_title for tok in soft_norm.split() if len(tok) >= 3):
                matched.append(f"Afinidad: {soft}")
                pref_score += 0.45

        if hard_conflict:
            return CandidateEvaluation(
                match_type="none",
                hard_conflict=True,
                matched_criteria=matched,
                missing_criteria=missing,
                unverified_criteria=unverified,
            )

        if missing or unverified:
            match_type: MatchType = "partial"
        else:
            match_type = "exact"

        if mode == SearchMode.EXACT_PRODUCT and prefs.model and not any(
            m.startswith("Modelo:") for m in matched
        ):
            if not self._shares_base_model(norm_title, prefs.model):
                return CandidateEvaluation(
                    match_type="none",
                    hard_conflict=True,
                    matched_criteria=matched,
                    missing_criteria=missing,
                    unverified_criteria=unverified,
                )

        # Tier adequacy evaluation (when budget is set, prevents entry-level phones from dominating $15k+ budgets)
        needs_high_perf = any(
            tok in normalize_text(" ".join([*prefs.use_cases, *prefs.priorities, *prefs.must_have_features]))
            for tok in ("gaming", "jugar", "videojuegos", "fotografia", "camara", "rapido", "12 gb", "amoled")
        )
        tier_score, tier_note = self._tier_evaluator.adequacy_score(
            category="phones",
            product_price=p.price,
            product_currency=p.currency,
            max_budget=prefs.max_budget,
            budget_currency=prefs.currency,
            needs_high_performance=needs_high_perf,
        )
        if tier_note and prefs.max_budget is not None and "por debajo" not in tier_note:
            matched.append(tier_note)

        value_score = self._value_score(candidate, prefs)
        reliability_score = self._reliability_score(candidate)
        rating_score = self._rating_score(candidate)

        return CandidateEvaluation(
            match_type=match_type,
            hard_conflict=False,
            matched_criteria=list(dict.fromkeys(matched)),
            missing_criteria=list(dict.fromkeys(missing)),
            unverified_criteria=list(dict.fromkeys(unverified)),
            tier_adequacy_score=tier_score,
            preference_score=pref_score,
            value_score=value_score,
            reliability_score=reliability_score,
            rating_score=rating_score,
        )

    @staticmethod
    def _extract_ram_gb(norm_title: str, verified_specs: list[str]) -> int | None:
        combined = f"{norm_title} {normalize_text(' '.join(verified_specs))}"
        match = re.search(r"\b(4|6|8|12|16|24)\s*gb\s*(?:de\s*)?ram\b", combined)
        if match:
            return int(match.group(1))
        return None

    @staticmethod
    def _check_model_match(norm_title: str, requested_model: str) -> tuple[str, str]:
        req_model_norm = normalize_text(requested_model)
        req_numbers = set(re.findall(r"\b\d+\b", req_model_norm))
        title_numbers = set(re.findall(r"\b\d+\b", norm_title))
        if req_numbers and not req_numbers.issubset(title_numbers):
            return "mismatch", f"Generación o modelo distinto (buscabas {requested_model})"

        for variant_word in ("pro max", "ultra", "plus", "mini", "fe"):
            if variant_word in req_model_norm and variant_word not in norm_title:
                return "mismatch", f"Falta variante «{variant_word}» de {requested_model}"
            if variant_word not in req_model_norm and variant_word in norm_title:
                return "mismatch", f"Variante distinta ({variant_word}) a {requested_model}"

        if (
            "pro" in req_model_norm.split()
            and "pro max" not in req_model_norm
            and "pro max" in norm_title
        ):
            return "mismatch", f"Variante Pro Max distinta a {requested_model}"

        model_tokens = [tok for tok in req_model_norm.split() if len(tok) >= 1]
        matched_tokens = sum(1 for tok in model_tokens if tok in norm_title)
        if not model_tokens or matched_tokens / len(model_tokens) < 0.75:
            return "mismatch", f"Coincidencia parcial de modelo respecto a {requested_model}"
        return "match", requested_model

    @staticmethod
    def _shares_base_model(norm_title: str, requested_model: str) -> bool:
        req_tokens = [
            tok
            for tok in normalize_text(requested_model).split()
            if tok not in ("apple", "samsung", "xiaomi", "motorola")
        ]
        if not req_tokens:
            return False
        hits = sum(1 for tok in req_tokens if tok in norm_title)
        return hits >= max(1, len(req_tokens) - 1)

    @staticmethod
    def _check_color_match(
        *,
        candidate_color: str | None,
        title: str,
        verified_specs: list[str],
        requested_color: str,
    ) -> tuple[str, str | None]:
        req_tokens = set(re.sub(r"[^a-z0-9]+", " ", normalize_text(requested_color)).split())
        if not req_tokens:
            return "unverified", None

        haystack_parts = [title, *verified_specs]
        if candidate_color:
            haystack_parts.append(candidate_color)
        haystack = f" {re.sub(r'[^a-z0-9]+', ' ', normalize_text(' '.join(haystack_parts)))} "

        def token_matches_haystack(tok: str) -> bool:
            if f" {tok} " in haystack:
                return True
            for syn_group in _COLOR_SYNONYM_GROUPS:
                if tok in syn_group:
                    return any(f" {syn} " in haystack for syn in syn_group)
            return False

        core_req = {t for t in req_tokens if t not in ("color", "de", "en")}
        if core_req and all(token_matches_haystack(t) for t in core_req):
            return "match", candidate_color or requested_color

        if candidate_color:
            cand_tokens = set(re.sub(r"[^a-z0-9]+", " ", normalize_text(candidate_color)).split())
            hue_req = core_req - {"titanio", "titanium"}
            hue_cand = cand_tokens - {"titanio", "titanium"}
            if hue_req and hue_cand and not hue_req.intersection(hue_cand):
                return "mismatch", candidate_color
            if not hue_req and core_req != cand_tokens:
                return "mismatch", candidate_color

        return "unverified", candidate_color

    @staticmethod
    def _check_feature_in_candidate(
        feature: str,
        norm_title: str,
        storage_gb: int | None,
        verified_specs: list[str],
    ) -> str:
        norm_feat = normalize_text(feature)
        specs_blob = normalize_text(" ".join(verified_specs))
        combined = f"{norm_title} {specs_blob}"

        if "5g" in norm_feat:
            if re.search(r"\b5g\b", combined):
                return "match"
            if re.search(r"\b4g\b", combined):
                return "mismatch"
            return "unverified"

        if "ram" in norm_feat:
            ram_match = re.search(r"\b(4|6|8|12|16|24)\b", norm_feat)
            cand_ram = PhoneOfferRanker._extract_ram_gb(norm_title, verified_specs)
            if ram_match and cand_ram is not None:
                return "match" if cand_ram >= int(ram_match.group(1)) else "mismatch"
            return "unverified"

        if "256" in norm_feat:
            if storage_gb is not None:
                return "match" if storage_gb >= 256 else "mismatch"
            return "unverified"

        if "512" in norm_feat:
            if storage_gb is not None:
                return "match" if storage_gb >= 512 else "mismatch"
            return "unverified"

        tokens = [t for t in norm_feat.split() if len(t) >= 3]
        if tokens and all(t in combined for t in tokens):
            return "match"
        return "unverified"

    @staticmethod
    def _normalize_condition_label(raw: str) -> str:
        norm = normalize_text(raw)
        if any(tok in norm for tok in ("indiferente", "cualquiera", "no importa")):
            return "unknown"
        if any(tok in norm for tok in ("reacondicionado", "refurbished", "renewed")):
            return "refurbished"
        if any(tok in norm for tok in ("usado", "used", "segunda mano", "seminuevo")):
            return "used"
        if any(tok in norm for tok in ("nuevo", "new", "sellado")):
            return "new"
        return "unknown"

    @staticmethod
    def _condition_es(condition: str) -> str:
        return {
            "new": "nuevo",
            "used": "usado",
            "refurbished": "reacondicionado",
            "unknown": "condición no confirmada",
        }.get(condition, condition)

    @staticmethod
    def _reliability_score(candidate: NormalizedPhoneCandidate) -> float:
        p = candidate.product
        score = 0.0
        if not p.multiple_sources and p.source:
            score += 2.0
        elif p.source:
            score += 0.5
        if p.condition != "unknown":
            score += 1.0
        if p.storage_gb is not None:
            score += 0.5
        if p.color is not None:
            score += 0.5
        score += len(p.verified_specs) * 0.15
        return score

    @staticmethod
    def _value_score(candidate: NormalizedPhoneCandidate, prefs: PhonePreferences) -> float:
        p = candidate.product
        if p.price is None or p.price <= 0:
            return 0.0
        if prefs.max_budget is not None and prefs.max_budget > 0:
            ratio = p.price / prefs.max_budget
            if 0.60 <= ratio <= 0.96:
                return 1.5
            if 0.40 <= ratio < 0.60:
                return 1.1
            return 0.6
        return max(0.1, 1.0 / (1.0 + p.price / 20000.0))

    @staticmethod
    def _rating_score(candidate: NormalizedPhoneCandidate) -> float:
        p = candidate.product
        score = 0.0
        if p.rating is not None:
            score += p.rating / 5.0
        if p.reviews is not None and p.reviews >= 20:
            score += 0.2
        return score

    @staticmethod
    def _pick_distinct_offers(
        scored: list[tuple[tuple[float, ...], NormalizedPhoneCandidate, CandidateEvaluation]],
        *,
        max_results: int,
        allow_same_product_diff_seller: bool,
    ) -> list[NormalizedPhoneCandidate]:
        picked: list[NormalizedPhoneCandidate] = []
        seen_keys: set[tuple[object, ...]] = set()
        seen_title_price: set[tuple[str, float | None]] = set()

        for _, candidate, evaluation in scored:
            p = candidate.product
            title_price_key = (
                normalize_text(p.title),
                round(p.price, 2) if p.price is not None else None,
            )
            if title_price_key in seen_title_price:
                continue

            if allow_same_product_diff_seller:
                dedup_key: tuple[object, ...] = (
                    p.original_product_id or normalize_text(p.title),
                    p.storage_gb,
                    p.color or "",
                    normalize_text(p.source or ""),
                )
            else:
                dedup_key = (
                    p.original_product_id or normalize_text(p.model or p.title),
                    p.storage_gb,
                    p.color or "",
                )
            if dedup_key in seen_keys:
                continue

            seen_keys.add(dedup_key)
            seen_title_price.add(title_price_key)

            p.match_type = evaluation.match_type
            p.matched_criteria = evaluation.matched_criteria
            p.missing_criteria = evaluation.missing_criteria
            p.unverified_criteria = evaluation.unverified_criteria

            if evaluation.match_type == "exact":
                p.justification = (
                    " · ".join(evaluation.matched_criteria)
                    if evaluation.matched_criteria
                    else "Coincidencia exacta verificada"
                )
            else:
                parts: list[str] = []
                if evaluation.matched_criteria:
                    parts.append("Cumple: " + ", ".join(evaluation.matched_criteria))
                if evaluation.missing_criteria:
                    parts.append("No coincide: " + ", ".join(evaluation.missing_criteria))
                if evaluation.unverified_criteria:
                    parts.append("Sin confirmar: " + ", ".join(evaluation.unverified_criteria))
                p.justification = " | ".join(parts) if parts else "Alternativa parcial"

            picked.append(candidate)
            if len(picked) >= max_results:
                break

        return picked

    @staticmethod
    def _count_provider_tiers(picked: list[NormalizedPhoneCandidate]) -> tuple[int, int]:
        preferred = sum(1 for c in picked if c.product.provider_tier == "preferred")
        external = len(picked) - preferred
        return preferred, external

    @staticmethod
    def _build_partial_note(*, missing: list[str], unverified: list[str]) -> str:
        segments: list[str] = [
            "Encontré opciones parciales que coinciden con varios de tus criterios, pero no son una coincidencia exacta."
        ]
        if missing:
            segments.append("No coincide: " + "; ".join(missing) + ".")
        if unverified:
            segments.append("No pude confirmar en la ficha: " + "; ".join(unverified) + ".")
        return " ".join(segments)

    @staticmethod
    def _build_none_note(*, missing: list[str], unverified: list[str]) -> str:
        segments: list[str] = [
            "No encontré opciones suficientemente relevantes que respeten tus requisitos indispensables."
        ]
        if missing:
            segments.append("Criterios no encontrados o en conflicto: " + "; ".join(missing) + ".")
        if unverified:
            segments.append("Datos sin confirmar: " + "; ".join(unverified) + ".")
        return " ".join(segments)
