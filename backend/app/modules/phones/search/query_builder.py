"""Google Shopping query builder from structured PhonePreferences and translated specs."""

from dataclasses import dataclass

from app.modules.phones.schemas import PhonePreferences
from app.shared.response_schema import SearchMode
from app.shared.spec_translator import CategorySpecTranslator


@dataclass(frozen=True)
class BuiltQuery:
    """Structured query parameters prepared for SerpAPI Google Shopping."""

    query: str
    location: str
    mode: SearchMode


class PhoneQueryBuilder:
    """Builds concise Google Shopping search queries using verifiable technical criteria."""

    def __init__(self, spec_translator: CategorySpecTranslator | None = None) -> None:
        self._spec_translator = spec_translator or CategorySpecTranslator()

    def build(
        self,
        *,
        preferences: PhonePreferences,
        mode: SearchMode,
        default_location: str = "Mexico",
    ) -> BuiltQuery:
        """Construct a focused query string incorporating active verifiable criteria."""
        if mode == SearchMode.EXACT_PRODUCT:
            query = self._build_exact_query(preferences)
        elif mode == SearchMode.MAX_BUDGET:
            query = self._build_budget_query(preferences)
        else:
            query = self._build_feature_query(preferences)

        return BuiltQuery(
            query=query,
            location=default_location,
            mode=mode,
        )

    def _build_exact_query(self, prefs: PhonePreferences) -> str:
        tokens: list[str] = []
        if prefs.brand:
            tokens.append(prefs.brand.strip())
        if prefs.model:
            model_clean = prefs.model.strip()
            if not prefs.brand or prefs.brand.lower() not in model_clean.lower():
                tokens.append(model_clean)
            else:
                tokens = [model_clean]
        if prefs.variant and prefs.variant.lower() not in " ".join(tokens).lower():
            tokens.append(prefs.variant.strip())
        if prefs.storage_gb and prefs.importance_of("storage_gb") != "flexible":
            tokens.append(self._format_storage(prefs.storage_gb))
        if prefs.ram_gb and prefs.importance_of("ram_gb") != "flexible":
            tokens.append(f"{prefs.ram_gb}GB RAM")
        if prefs.color and prefs.importance_of("color") != "flexible":
            tokens.append(prefs.color.strip())
        self._append_condition_token(tokens, prefs)
        if not tokens:
            tokens.append("smartphone")
        return self._deduplicate_tokens(" ".join(tokens))

    def _build_budget_query(self, prefs: PhonePreferences) -> str:
        tokens: list[str] = ["celular"]
        if prefs.brand and prefs.importance_of("brand") != "flexible":
            tokens.append(prefs.brand.strip())
        self._append_translated_feature_tokens(tokens, prefs)
        if prefs.storage_gb and prefs.importance_of("storage_gb") != "flexible":
            tokens.append(self._format_storage(prefs.storage_gb))
        if prefs.ram_gb and prefs.importance_of("ram_gb") != "flexible":
            tokens.append(f"{prefs.ram_gb}GB RAM")
        if prefs.color and prefs.importance_of("color") != "flexible":
            tokens.append(prefs.color.strip())
        self._append_condition_token(tokens, prefs)
        return self._deduplicate_tokens(" ".join(tokens))

    def _build_feature_query(self, prefs: PhonePreferences) -> str:
        tokens: list[str] = ["celular"]
        if prefs.brand and prefs.importance_of("brand") != "flexible":
            tokens.append(prefs.brand.strip())
        self._append_translated_feature_tokens(tokens, prefs)
        if prefs.storage_gb and prefs.importance_of("storage_gb") != "flexible":
            tokens.append(self._format_storage(prefs.storage_gb))
        if prefs.ram_gb and prefs.importance_of("ram_gb") != "flexible":
            tokens.append(f"{prefs.ram_gb}GB RAM")
        if prefs.color and prefs.importance_of("color") != "flexible":
            tokens.append(prefs.color.strip())
        self._append_condition_token(tokens, prefs)
        return self._deduplicate_tokens(" ".join(tokens))

    def _append_translated_feature_tokens(self, tokens: list[str], prefs: PhonePreferences) -> None:
        report = self._spec_translator.translate(
            category="phones",
            expressions=[*prefs.must_have_features, *prefs.priorities, *prefs.use_cases],
            concrete_values={
                "storage_gb": prefs.storage_gb,
                "ram_gb": prefs.ram_gb,
                "technical_specs": prefs.technical_specs,
            },
        )
        for term in report.verifiable_query_terms[:4]:
            tokens.append(term)

    @staticmethod
    def _append_condition_token(tokens: list[str], prefs: PhonePreferences) -> None:
        if prefs.condition and prefs.importance_of("condition") != "flexible":
            cond = prefs.condition.strip().lower()
            if cond in ("nuevo", "reacondicionado", "usado"):
                tokens.append(cond)

    @staticmethod
    def _format_storage(storage_gb: int) -> str:
        if storage_gb >= 1024 and storage_gb % 1024 == 0:
            return f"{storage_gb // 1024}TB"
        return f"{storage_gb}GB"

    @staticmethod
    def _deduplicate_tokens(text: str) -> str:
        seen: set[str] = set()
        result: list[str] = []
        for word in text.split():
            norm = word.lower()
            if norm not in seen:
                seen.add(norm)
                result.append(word)
        return " ".join(result[:12])
