"""Reusable specification translator converting natural-language needs into verifiable criteria."""

import re
import unicodedata
from dataclasses import dataclass, field


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


@dataclass(frozen=True)
class SpecMappingRule:
    """Category-extensible rule mapping a natural-language phrase to a technical dimension."""

    dimension: str
    trigger_phrases: tuple[str, ...]
    query_tokens: tuple[str, ...]
    clarification_prompt: str
    clarification_options: tuple[str, ...]
    requires_concrete_value: bool = False


@dataclass
class SpecTranslationReport:
    """Result of translating user-expressed needs without inventing concrete numbers."""

    preserved_original_needs: list[str] = field(default_factory=list)
    translated_dimensions: dict[str, str] = field(default_factory=dict)
    verifiable_query_terms: list[str] = field(default_factory=list)
    ambiguous_needs: list[str] = field(default_factory=list)
    suggested_clarification: str | None = None
    suggested_options: list[str] = field(default_factory=list)


_PHONE_SPEC_RULES: tuple[SpecMappingRule, ...] = (
    SpecMappingRule(
        dimension="storage_gb",
        trigger_phrases=(
            "mucho almacenamiento",
            "gran almacenamiento",
            "bastante almacenamiento",
            "mucha memoria interna",
            "mucho espacio",
            "guardar muchas fotos",
            "muchas fotos y videos",
            "muchos videos",
        ),
        query_tokens=(),
        clarification_prompt=(
            "Para buscar opciones reales con la capacidad adecuada, ¿cuánto almacenamiento "
            "interno necesitas (por ejemplo 256 GB para uso amplio o 512 GB o más si grabas mucho video)?"
        ),
        clarification_options=("256 GB", "512 GB", "1 TB"),
        requires_concrete_value=True,
    ),
    SpecMappingRule(
        dimension="ram_gb",
        trigger_phrases=(
            "buena memoria ram",
            "mucha ram",
            "buena ram",
            "ram amplia",
        ),
        query_tokens=(),
        clarification_prompt=(
            "La memoria RAM influye en cuántas apps corren fluidas a la vez (distinta al "
            "almacenamiento). ¿Buscas al menos 8 GB de RAM o 12 GB de RAM o más?"
        ),
        clarification_options=("8 GB RAM", "12 GB RAM", "16 GB RAM"),
        requires_concrete_value=True,
    ),
    SpecMappingRule(
        dimension="battery",
        trigger_phrases=(
            "buena bateria",
            "mucha bateria",
            "bateria duradera",
            "bateria de larga duracion",
            "que le dure la pila",
            "mucha pila",
        ),
        query_tokens=("5000mAh",),
        clarification_prompt=(
            "Para priorizar autonomía real, ¿buscas una batería amplia (como 5000 mAh o más) "
            "o también te importa carga rápida?"
        ),
        clarification_options=("5000 mAh o más", "Carga rápida prioritaria", "Ambas"),
        requires_concrete_value=False,
    ),
    SpecMappingRule(
        dimension="camera",
        trigger_phrases=(
            "buenas fotografias",
            "buenas fotos",
            "buena camara",
            "excelente camara",
            "fotos de noche",
            "fotografia",
        ),
        query_tokens=("camara",),
        clarification_prompt=(
            "¿Qué valoras más en la cámara: fotos nocturnas/estabilización (OIS), buen zoom "
            "o cámara frontal para selfies?"
        ),
        clarification_options=("Fotos nocturnas (OIS)", "Buen zoom", "Uso general en fotos"),
        requires_concrete_value=False,
    ),
    SpecMappingRule(
        dimension="performance",
        trigger_phrases=(
            "que sea rapido",
            "no se trabe",
            "que no se trabe",
            "buen rendimiento",
            "muy fluido",
            "para jugar",
            "videojuegos",
            "gaming",
        ),
        query_tokens=("5G",),
        clarification_prompt=(
            "Para asegurar buen rendimiento y fluidez sin confusión con el almacenamiento, "
            "¿prefieres priorizar procesador potente y al menos 8 o 12 GB de RAM, o también pantalla de 120Hz?"
        ),
        clarification_options=("8 GB RAM o más", "12 GB RAM + 120Hz", "Fluidez equilibrada"),
        requires_concrete_value=False,
    ),
)

_CATEGORY_RULES: dict[str, tuple[SpecMappingRule, ...]] = {
    "phones": _PHONE_SPEC_RULES,
}


class CategorySpecTranslator:
    """Translates general user phrases into verifiable technical dimensions per category."""

    def translate(
        self,
        *,
        category: str,
        expressions: list[str],
        concrete_values: dict[str, object] | None = None,
    ) -> SpecTranslationReport:
        """Analyze natural-language needs without inventing unconfirmed numeric equivalences."""
        rules = _CATEGORY_RULES.get(category, ())
        concrete = concrete_values or {}
        report = SpecTranslationReport()

        for expr in expressions:
            cleaned = expr.strip()
            if not cleaned:
                continue
            report.preserved_original_needs.append(cleaned)
            norm_expr = _norm(cleaned)

            matched_rule = self._match_rule(norm_expr, rules)
            if matched_rule is None:
                # Preserve concrete technical terms (e.g. AMOLED, 5G, 256 GB, 12 GB RAM, OLED, IP68)
                if self._looks_concrete_for_query(norm_expr):
                    report.verifiable_query_terms.append(cleaned)
                continue

            has_concrete = self._has_concrete_value(matched_rule.dimension, norm_expr, concrete)
            if matched_rule.requires_concrete_value and not has_concrete:
                report.ambiguous_needs.append(matched_rule.dimension)
                if report.suggested_clarification is None:
                    report.suggested_clarification = matched_rule.clarification_prompt
                    report.suggested_options = list(matched_rule.clarification_options)
            else:
                report.translated_dimensions[matched_rule.dimension] = cleaned
                for tok in matched_rule.query_tokens:
                    if tok not in report.verifiable_query_terms:
                        report.verifiable_query_terms.append(tok)

        return report

    @staticmethod
    def _match_rule(norm_expr: str, rules: tuple[SpecMappingRule, ...]) -> SpecMappingRule | None:
        for rule in rules:
            if any(phrase in norm_expr for phrase in rule.trigger_phrases):
                return rule
        return None

    @staticmethod
    def _has_concrete_value(
        dimension: str,
        norm_expr: str,
        concrete: dict[str, object],
    ) -> bool:
        if dimension == "storage_gb":
            if concrete.get("storage_gb"):
                return True
            # Only treat as concrete if expression explicitly specifies GB/TB (and not RAM).
            return bool(
                re.search(r"\b(64|128|256|512)\s*gb\b|\b(1|2)\s*tb\b", norm_expr)
                and "ram" not in norm_expr
            )
        if dimension == "ram_gb":
            specs = concrete.get("technical_specs")
            if isinstance(specs, dict) and any("ram" in k.lower() for k in specs):
                return True
            return bool(re.search(r"\b(4|6|8|12|16|24)\s*gb\b.*ram|\bram.*\b(4|6|8|12|16|24)\s*gb\b", norm_expr))
        return True

    @staticmethod
    def _looks_concrete_for_query(norm_expr: str) -> bool:
        if any(
            vague in norm_expr
            for vague in (
                "mucho",
                "mucha",
                "gran ",
                "buen",
                "buena",
                "excelente",
                "rapido",
                "trabe",
                "barato",
                "economico",
            )
        ):
            # Only allow if it also contains a concrete spec keyword/number.
            return bool(
                re.search(
                    r"\b(amoled|oled|lcd|5g|4g|esim|nfc|ois|ip68|ip67|mah|hz|gb|tb|mp)\b",
                    norm_expr,
                )
            )
        return True
