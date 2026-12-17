"""Pydantic schemas internal to the phones module and Gemini structured outputs."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.shared.response_schema import QuestionType, SearchMode

ConstraintImportance = Literal["required", "preferred", "flexible"]

_CLEARABLE_SCALAR_FIELDS: tuple[str, ...] = (
    "brand",
    "model",
    "variant",
    "storage_gb",
    "ram_gb",
    "color",
    "condition",
    "max_budget",
    "currency",
    "budget_flexible",
)

_CLEARABLE_LIST_FIELDS: tuple[str, ...] = (
    "use_cases",
    "must_have_features",
    "nice_to_have_features",
    "priorities",
    "tradeoffs_accepted",
)


class TechnicalSpecEntry(BaseModel):
    """Key/value technical specification entry compatible with Gemini JSON schema."""

    key: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)


class ConstraintLevelEntry(BaseModel):
    """Importance classification for any preference field or feature."""

    field: str = Field(..., min_length=1)
    level: ConstraintImportance


class PhonePreferences(BaseModel):
    """Structured preferences preserved across all phone conversational branches."""

    brand: str | None = None
    model: str | None = None
    variant: str | None = None
    storage_gb: int | None = None
    ram_gb: int | None = None
    color: str | None = None
    condition: str | None = None
    max_budget: float | None = None
    currency: str | None = None
    budget_flexible: bool | None = None
    use_cases: list[str] = Field(default_factory=list)
    must_have_features: list[str] = Field(default_factory=list)
    nice_to_have_features: list[str] = Field(default_factory=list)
    priorities: list[str] = Field(default_factory=list)
    tradeoffs_accepted: list[str] = Field(default_factory=list)
    technical_specs: dict[str, str] = Field(default_factory=dict)
    constraint_levels: dict[str, ConstraintImportance] = Field(default_factory=dict)

    def importance_of(self, field_name: str, default: ConstraintImportance = "preferred") -> ConstraintImportance:
        """Return whether a preference field is required, preferred, or flexible."""
        return self.constraint_levels.get(field_name, default)

    def merge_extracted(self, extracted: "GeminiExtractedPhonePreferences") -> "PhonePreferences":
        """Apply additions, single-field replacements, removals, and importance updates cleanly."""
        data = self.model_dump()
        levels: dict[str, ConstraintImportance] = dict(self.constraint_levels)

        # 1. Clear discarded fields first so replacement values in the same turn still apply if given.
        for field_name in extracted.clear_fields:
            key = field_name.strip()
            if key in _CLEARABLE_SCALAR_FIELDS:
                data[key] = None
                levels.pop(key, None)
            elif key in _CLEARABLE_LIST_FIELDS:
                data[key] = []
            elif key == "technical_specs":
                data["technical_specs"] = {}

        # 1b. Prevent cross-model contamination: if the user switched to a genuinely different
        #     phone model, reset prior model-bound variant/color/storage unless explicitly re-stated.
        if (
            self.model
            and extracted.model
            and extracted.model.strip()
            and not _is_same_model_family(self.model, extracted.model)
        ):
            for bound_field in ("variant", "color", "storage_gb"):
                if getattr(extracted, bound_field) is None:
                    data[bound_field] = None
                    levels.pop(bound_field, None)

        # 2. Replace scalar preferences only when a new non-None value is supplied.
        for scalar_field in _CLEARABLE_SCALAR_FIELDS:
            new_val = getattr(extracted, scalar_field)
            if new_val is not None:
                if isinstance(new_val, str):
                    cleaned = new_val.strip()
                    if cleaned:
                        data[scalar_field] = cleaned
                else:
                    data[scalar_field] = new_val

        # 3. Merge/remove list preferences cleanly.
        data["use_cases"] = _merge_str_lists(
            data["use_cases"],
            extracted.use_cases,
            replace=False,
        )
        data["must_have_features"] = _merge_str_lists(
            data["must_have_features"],
            extracted.must_have_features,
            replace=extracted.replace_features,
            remove=extracted.remove_must_have_features,
        )
        data["nice_to_have_features"] = _merge_str_lists(
            data["nice_to_have_features"],
            extracted.nice_to_have_features,
            replace=extracted.replace_features,
            remove=extracted.remove_nice_to_have_features,
        )
        data["priorities"] = _merge_str_lists(
            data["priorities"],
            extracted.priorities,
            replace=extracted.replace_priorities,
            remove=extracted.remove_priorities,
        )
        data["tradeoffs_accepted"] = _merge_str_lists(
            data["tradeoffs_accepted"],
            extracted.tradeoffs_accepted,
            replace=False,
        )

        merged_specs = dict(data["technical_specs"])
        for entry in extracted.technical_specs:
            key = entry.key.strip()
            val = entry.value.strip()
            if key and val:
                merged_specs[key] = val
        data["technical_specs"] = merged_specs

        # 4. Update constraint importance levels (required / preferred / flexible).
        for entry in extracted.constraint_updates:
            field_key = entry.field.strip()
            if field_key:
                levels[field_key] = entry.level
                if entry.level == "flexible" and field_key in _CLEARABLE_SCALAR_FIELDS and getattr(extracted, field_key, None) is None and field_key in extracted.clear_fields:
                    data[field_key] = None

        data["constraint_levels"] = levels
        return PhonePreferences(**data)


def _is_same_model_family(previous_model: str, incoming_model: str) -> bool:
    """Return True if incoming_model is likely the same model or typo normalization."""
    prev_tokens = set(previous_model.lower().split())
    inc_tokens = set(incoming_model.lower().split())
    if not prev_tokens or not inc_tokens:
        return True
    overlap = len(prev_tokens.intersection(inc_tokens))
    return overlap >= max(1, min(len(prev_tokens), len(inc_tokens)) - 1)


def _merge_str_lists(
    existing: list[str],
    incoming: list[str],
    *,
    replace: bool,
    remove: list[str] | None = None,
) -> list[str]:
    remove_set = {r.strip().lower() for r in (remove or []) if r and r.strip()}
    base = [item for item in existing if item.strip().lower() not in remove_set]
    cleaned_incoming = [item.strip() for item in incoming if item and item.strip()]
    if replace:
        return list(dict.fromkeys(cleaned_incoming))
    merged: list[str] = list(base)
    seen = {item.lower() for item in base}
    for item in cleaned_incoming:
        if item.lower() not in seen:
            merged.append(item)
            seen.add(item.lower())
    return merged


class GeminiExtractedPhonePreferences(BaseModel):
    """Partial phone preference updates extracted by Gemini in a single turn."""

    brand: str | None = None
    model: str | None = None
    variant: str | None = None
    storage_gb: int | None = None
    ram_gb: int | None = None
    color: str | None = None
    condition: str | None = None
    max_budget: float | None = None
    currency: str | None = None
    budget_flexible: bool | None = None
    use_cases: list[str] = Field(default_factory=list)
    must_have_features: list[str] = Field(default_factory=list)
    nice_to_have_features: list[str] = Field(default_factory=list)
    priorities: list[str] = Field(default_factory=list)
    tradeoffs_accepted: list[str] = Field(default_factory=list)
    technical_specs: list[TechnicalSpecEntry] = Field(default_factory=list)
    clear_fields: list[str] = Field(default_factory=list)
    remove_must_have_features: list[str] = Field(default_factory=list)
    remove_nice_to_have_features: list[str] = Field(default_factory=list)
    remove_priorities: list[str] = Field(default_factory=list)
    constraint_updates: list[ConstraintLevelEntry] = Field(default_factory=list)
    replace_priorities: bool = False
    replace_features: bool = False


class GeminiSuggestedOption(BaseModel):
    """Dynamic option generated by Gemini for the current question."""

    id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    description: str | None = None


class BranchProgressFlags(BaseModel):
    """Structured progress indicators updated by the active conversational branch."""

    product_identified: bool = False
    variant_disambiguated: bool = False
    budget_captured: bool = False
    currency_confirmed: bool = False
    tradeoffs_explored: bool = False
    use_cases_understood: bool = False
    specs_mapped: bool = False
    mandatory_vs_optional_clarified: bool = False


class GeminiBranchOutput(BaseModel):
    """Structured JSON response contract expected from Gemini for a phone branch turn."""

    assistant_message: str = Field(..., min_length=1)
    current_question: str | None = None
    question_type: QuestionType = QuestionType.FREE_TEXT
    suggested_options: list[GeminiSuggestedOption] = Field(default_factory=list)
    extracted_preferences: GeminiExtractedPhonePreferences = Field(
        default_factory=GeminiExtractedPhonePreferences
    )
    progress: BranchProgressFlags = Field(default_factory=BranchProgressFlags)
    asked_topic: str | None = None
    is_asking_user: bool = False
    can_search_now: bool = False
    needs_more_info: bool = True
    needs_sufficiently_understood: bool = False
    user_has_no_more_preferences: bool = False
    needs_clarification: bool = False
    user_requested_search_now: bool = False
    requested_mode_switch: SearchMode | None = None


class GeminiModeDetectionOutput(BaseModel):
    """Structured output for identifying the user's phone search mode."""

    detected_mode: SearchMode
    confidence: Literal["high", "medium", "low"]
    clarification_message: str = Field(..., min_length=1)
    current_question: str | None = None
    suggested_options: list[GeminiSuggestedOption] = Field(default_factory=list)
    extracted_preferences: GeminiExtractedPhonePreferences = Field(
        default_factory=GeminiExtractedPhonePreferences
    )


class PhoneBranchState(BaseModel):
    """Persisted state across turns for the active phone branch."""

    active_mode: SearchMode = SearchMode.UNSPECIFIED
    turns_in_mode: int = 0
    asked_topics: list[str] = Field(default_factory=list)
    progress: dict[str, Any] = Field(default_factory=dict)
