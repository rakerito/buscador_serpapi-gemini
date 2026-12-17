"""Contextual category classification and commercial scope validation."""

import unicodedata
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.core.llm_service import GeminiConfigurationError, GeminiServiceError, LLMService


def _normalize_text(text: str) -> str:
    """Lowercase text and remove diacritics for deterministic keyword matching."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


@dataclass(frozen=True)
class ClassificationResult:
    """Result of identifying a product category from user input or context."""

    category: str | None
    display_name: str | None
    is_allowed_category: bool
    source: str


class _LLMCategoryOutput(BaseModel):
    """Structured output used only when contextual classification is genuinely ambiguous."""

    category: str | None = Field(
        default=None,
        description=(
            "One of: 'phones', 'computers', 'electric_motorcycles', 'accessories', "
            "'smart_tv', 'other', or null if unclear/pure greeting."
        ),
    )


ALLOWED_CATEGORY_LABELS: dict[str, str] = {
    "phones": "Celulares y smartphones",
    "computers": "Computadoras y laptops",
    "electric_motorcycles": "Motocicletas eléctricas",
    "accessories": "Accesorios tecnológicos",
    "smart_tv": "Pantallas y Smart TV",
}

CATALOG_CATEGORY_METADATA: tuple[dict[str, str], ...] = (
    {"id": "phones", "label": "Smartphone (celular)", "value": "Smartphone (celular)"},
    {"id": "laptop", "label": "Laptop", "value": "Laptop"},
    {
        "id": "desktop_pc",
        "label": "PC (computadora de escritorio)",
        "value": "PC (computadora de escritorio)",
    },
    {
        "id": "aio_pc",
        "label": "Computadora AIO (todo en uno)",
        "value": "Computadora AIO (todo en uno)",
    },
    {"id": "gamer_pc", "label": "PC Gamer (ensamble)", "value": "PC Gamer (ensamble)"},
    {
        "id": "smart_tv",
        "label": "Smart TV (televisión/pantalla)",
        "value": "Smart TV (televisión/pantalla)",
    },
    {"id": "other", "label": "Otro", "value": "Otro"},
)

# Primary product nouns unambiguously identifying the target device category.
_PRIMARY_PRODUCT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "phones",
        (
            "celular",
            "celulares",
            "smartphone",
            "smartphones",
            "telefono",
            "telefonos",
            "movil",
            "moviles",
            "iphone",
            "galaxy",
            "redmi",
            "poco",
            "moto g",
            "moto edge",
            "pixel",
        ),
    ),
    (
        "computers",
        (
            "laptop",
            "laptops",
            "computadora",
            "computadoras",
            "pc gamer",
            "pc de escritorio",
            "computadora aio",
            "todo en uno",
            "ensamble",
            "notebook",
            "macbook",
        ),
    ),
    (
        "electric_motorcycles",
        (
            "motocicleta electrica",
            "motocicletas electricas",
            "moto electrica",
            "motos electricas",
            "scooter electrico",
            "bici electrica",
            "bicicleta electrica",
        ),
    ),
    (
        "smart_tv",
        (
            "smart tv",
            "television",
            "televisiones",
            "televisor",
            "televisores",
            "monitor",
            "monitores",
            "pantalla para pc",
            "pantalla para mi computadora",
            "pantalla de tv",
        ),
    ),
    (
        "accessories",
        (
            "audifonos",
            "auriculares",
            "cargador",
            "teclado",
            "mouse",
            "funda",
            "smartwatch",
            "reloj inteligente",
        ),
    ),
)

# Secondary/weak keywords only considered when no primary product noun or active session exists.
_WEAK_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("phones", ("samsung", "xiaomi", "motorola", "honor", "oppo", "realme", "oneplus")),
    ("computers", ("pc", "aio", "escritorio")),
    ("accessories", ("accesorio", "accesorios")),
)

# Component/feature words (e.g. 'pantalla AMOLED', 'pantalla OLED') must NOT trigger TV/monitor
# when attached to a device or spoken within an active session.
_AMBIGUOUS_STANDALONE_DISPLAY_TERMS: tuple[str, ...] = ("pantalla", "tv")

_EXPLICIT_SWITCH_PHRASES: tuple[str, ...] = (
    "mejor quiero",
    "mejor busco",
    "ahora quiero",
    "cambiar a",
    "cambiemos a",
    "en lugar de",
    "ya no quiero",
    "busco otra cosa",
)

_OTHER_KEYWORDS: tuple[str, ...] = ("otro", "otra cosa", "ninguno")


class ProductClassifier:
    """Identifies target product category using context, device nouns, and Gemini fallback."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self._llm_service = llm_service

    def classify(
        self,
        user_message: str,
        explicit_category: str | None = None,
        session_category: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> ClassificationResult:
        """Classify product category while distinguishing device intent from component features."""
        if explicit_category:
            normalized_explicit = _normalize_text(explicit_category).strip()
            if normalized_explicit in ALLOWED_CATEGORY_LABELS:
                return ClassificationResult(
                    category=normalized_explicit,
                    display_name=ALLOWED_CATEGORY_LABELS[normalized_explicit],
                    is_allowed_category=True,
                    source="explicit",
                )
            return ClassificationResult(
                category=normalized_explicit,
                display_name=explicit_category,
                is_allowed_category=False,
                source="explicit",
            )

        normalized_msg = _normalize_text(user_message)

        primary_match = self._match_keyword_table(normalized_msg, _PRIMARY_PRODUCT_KEYWORDS)
        if primary_match is not None:
            # Handle phrases like "busco una pantalla para mi computadora" -> smart_tv/monitor
            # vs "quiero una laptop con pantalla OLED" -> computers (primary laptop checked carefully).
            if primary_match == "computers" and any(
                phrase in normalized_msg
                for phrase in ("pantalla para pc", "pantalla para computadora", "pantalla para mi computadora", "monitor")
            ):
                primary_match = "smart_tv"
            return ClassificationResult(
                category=primary_match,
                display_name=ALLOWED_CATEGORY_LABELS[primary_match],
                is_allowed_category=True,
                source="message",
            )

        # If there is an active session category (e.g. 'phones') and no different primary
        # product noun was requested, keep the active session unless user explicitly asks to switch
        # or says "otro". Component features like "pantalla AMOLED" stay in the active category!
        if session_category and session_category in ALLOWED_CATEGORY_LABELS:
            if any(self._contains_keyword(normalized_msg, kw) for kw in _OTHER_KEYWORDS):
                if any(phrase in normalized_msg for phrase in _EXPLICIT_SWITCH_PHRASES) or normalized_msg.strip() in _OTHER_KEYWORDS:
                    return ClassificationResult(
                        category="other",
                        display_name="Otra categoría",
                        is_allowed_category=False,
                        source="message",
                    )

            # Only consult LLM when the user explicitly signals switching away or mentions an
            # ambiguous standalone product phrase that might be a category switch.
            if any(phrase in normalized_msg for phrase in _EXPLICIT_SWITCH_PHRASES):
                weak_match = self._match_keyword_table(normalized_msg, _WEAK_CATEGORY_KEYWORDS)
                if weak_match and weak_match != session_category:
                    return ClassificationResult(
                        category=weak_match,
                        display_name=ALLOWED_CATEGORY_LABELS[weak_match],
                        is_allowed_category=True,
                        source="message",
                    )
                if self._llm_service is not None and self._llm_service.is_configured:
                    llm_category = self._classify_with_llm(
                        user_message=user_message,
                        session_category=session_category,
                        history=history,
                    )
                    if llm_category in ALLOWED_CATEGORY_LABELS:
                        return ClassificationResult(
                            category=llm_category,
                            display_name=ALLOWED_CATEGORY_LABELS[llm_category],
                            is_allowed_category=True,
                            source="llm",
                        )
                    if llm_category == "other":
                        return ClassificationResult(
                            category="other",
                            display_name="Otra categoría",
                            is_allowed_category=False,
                            source="llm",
                        )

            return ClassificationResult(
                category=session_category,
                display_name=ALLOWED_CATEGORY_LABELS[session_category],
                is_allowed_category=True,
                source="session",
            )

        # No active session yet: check weak keywords, standalone "pantalla"/"tv", or "otro".
        weak_match = self._match_keyword_table(normalized_msg, _WEAK_CATEGORY_KEYWORDS)
        if weak_match is not None:
            return ClassificationResult(
                category=weak_match,
                display_name=ALLOWED_CATEGORY_LABELS[weak_match],
                is_allowed_category=True,
                source="message",
            )

        if any(self._contains_keyword(normalized_msg, kw) for kw in _OTHER_KEYWORDS):
            return ClassificationResult(
                category="other",
                display_name="Otra categoría",
                is_allowed_category=False,
                source="message",
            )

        # Ambiguous standalone display word ('pantalla', 'tv') with no active session:
        # let Gemini disambiguate TV/monitor vs smartphone/laptop feature, or map 'tv' cleanly.
        has_display_word = any(
            self._contains_keyword(normalized_msg, kw)
            for kw in _AMBIGUOUS_STANDALONE_DISPLAY_TERMS
        )
        if has_display_word and self._contains_keyword(normalized_msg, "tv"):
            return ClassificationResult(
                category="smart_tv",
                display_name=ALLOWED_CATEGORY_LABELS["smart_tv"],
                is_allowed_category=True,
                source="message",
            )

        if self._llm_service is not None and self._llm_service.is_configured:
            llm_category = self._classify_with_llm(
                user_message=user_message,
                session_category=None,
                history=history,
            )
            if llm_category in ALLOWED_CATEGORY_LABELS:
                return ClassificationResult(
                    category=llm_category,
                    display_name=ALLOWED_CATEGORY_LABELS[llm_category],
                    is_allowed_category=True,
                    source="llm",
                )
            if llm_category == "other":
                return ClassificationResult(
                    category="other",
                    display_name="Otra categoría",
                    is_allowed_category=False,
                    source="llm",
                )

        if has_display_word:
            return ClassificationResult(
                category="smart_tv",
                display_name=ALLOWED_CATEGORY_LABELS["smart_tv"],
                is_allowed_category=True,
                source="message",
            )

        return ClassificationResult(
            category=None,
            display_name=None,
            is_allowed_category=False,
            source="unclassified",
        )

    def _match_keyword_table(
        self,
        normalized_msg: str,
        table: tuple[tuple[str, tuple[str, ...]], ...],
    ) -> str | None:
        for category, keywords in table:
            if any(self._contains_keyword(normalized_msg, kw) for kw in keywords):
                return category
        return None

    def _classify_with_llm(
        self,
        *,
        user_message: str,
        session_category: str | None,
        history: list[dict[str, str]] | None,
    ) -> str | None:
        """Semantic category detection distinguishing product intent from component attributes."""
        if self._llm_service is None:
            return None
        instruction = (
            "Clasifica la categoría de producto que el usuario quiere COMPRAR.\n"
            "Categorías permitidas:\n"
            "- 'phones': celulares / smartphones (aunque mencionen pantalla AMOLED, OLED, cámara o batería).\n"
            "- 'computers': laptops, PC de escritorio, AIO (aunque mencionen pantalla OLED).\n"
            "- 'smart_tv': televisiones, Smart TV o monitores independientes.\n"
            "- 'electric_motorcycles': motos o scooters eléctricos.\n"
            "- 'accessories': accesorios comprados por separado (audífonos, fundas, cargadores).\n"
            "- 'other': producto fuera de estas categorías.\n"
            "- null: saludo o mensaje ambiguo sin categoría clara.\n\n"
            "REGLA CRÍTICA: Distingue entre el producto principal y sus características.\n"
            "Por ejemplo, 'celular con pantalla AMOLED' es 'phones', 'laptop con pantalla OLED' es "
            "'computers', y 'televisión AMOLED' o 'pantalla para mi computadora' es 'smart_tv'.\n"
            f"Categoría activa previa en la sesión: {session_category or 'ninguna'}."
        )
        try:
            result = self._llm_service.generate_structured(
                system_instruction=instruction,
                user_prompt=user_message,
                response_schema=_LLMCategoryOutput,
                history=history or [],
                temperature=0.0,
            )
            return result.category
        except (GeminiConfigurationError, GeminiServiceError):
            return None

    @staticmethod
    def _contains_keyword(normalized_message: str, keyword: str) -> bool:
        """Match keyword as substring for multi-word phrases or token-aware for short words."""
        if " " in keyword or len(keyword) > 3:
            return keyword in normalized_message
        padded = f" {normalized_message} "
        for sep in (",", ".", "!", "?", "(", ")", ":", ";"):
            padded = padded.replace(sep, " ")
        return f" {keyword} " in padded
