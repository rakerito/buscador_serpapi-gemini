"""Common request and response contracts between API, coordinator, and modules."""

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

from app.shared.product_schema import ProductItem


class SearchMode(str, Enum):
    """Specialized conversational search branch."""

    UNSPECIFIED = "unspecified"
    EXACT_PRODUCT = "exact_product"
    MAX_BUDGET = "max_budget"
    FEATURE_BASED = "feature_based"


class ConversationStatus(str, Enum):
    """High-level state of the conversational session."""

    WELCOME = "welcome"
    AWAITING_CATEGORY = "awaiting_category"
    AWAITING_MODE = "awaiting_mode"
    COLLECTING_PREFERENCES = "collecting_preferences"
    READY_TO_SEARCH = "ready_to_search"
    UNSUPPORTED_CATEGORY = "unsupported_category"
    COMPLETED = "completed"


class QuestionType(str, Enum):
    """Type of interaction expected from the user."""

    NONE = "none"
    SINGLE_CHOICE = "single_choice"
    MULTIPLE_CHOICE = "multiple_choice"
    FREE_TEXT = "free_text"
    CONFIRMATION = "confirmation"


class SuggestedOption(BaseModel):
    """Interactive quick-reply option presented to the user."""

    id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    description: str | None = Field(default=None)
    search_mode: SearchMode | None = Field(default=None)


class ChatRequest(BaseModel):
    """Public HTTP request contract for the chat endpoint."""

    session_id: str | None = Field(default=None, description="Existing session ID, or None to create one.")
    message: str = Field(..., min_length=1, description="User message text.")
    category: str | None = Field(default=None, description="Optional explicit product category slug.")
    search_mode: SearchMode = Field(default=SearchMode.UNSPECIFIED)
    preferences: dict[str, Any] = Field(default_factory=dict)
    force_search: bool = Field(
        default=False,
        description="True when the user requests searching immediately with current preferences.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_blank_message(cls, value: str) -> str:
        """Reject whitespace-only user messages."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El mensaje no puede estar vacío.")
        return cleaned


class ModuleRequest(BaseModel):
    """Standardized request passed from the coordinator to any specialized module."""

    session_id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    user_message: str = Field(..., min_length=1)
    search_mode: SearchMode = Field(default=SearchMode.UNSPECIFIED)
    preferences: dict[str, Any] = Field(default_factory=dict)
    history: list[dict[str, str]] = Field(default_factory=list)
    branch_state: dict[str, Any] = Field(default_factory=dict)
    force_search: bool = Field(default=False)
    last_search_signature: str | None = Field(default=None)
    last_results: list[dict[str, Any]] = Field(default_factory=list)
    last_filters: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("user_message")
    @classmethod
    def validate_non_blank_user_message(cls, value: str) -> str:
        """Ensure module receives non-empty user message text."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("user_message no puede estar vacío.")
        return cleaned


class AgentResponse(BaseModel):
    """Unified response contract returned by specialized modules and the coordinator."""

    session_id: str = Field(..., min_length=1)
    category: str | None = Field(default=None)
    search_mode: SearchMode = Field(default=SearchMode.UNSPECIFIED)
    status: ConversationStatus
    message: str = Field(..., min_length=1)
    current_question: str | None = Field(default=None)
    question_type: QuestionType = Field(default=QuestionType.FREE_TEXT)
    suggested_options: list[SuggestedOption] = Field(default_factory=list)
    allow_free_text: bool = Field(default=True)
    can_search_now: bool = Field(default=False)
    needs_more_info: bool = Field(default=True)
    needs_clarification: bool = Field(default=False)
    results: list[ProductItem] = Field(default_factory=list)
    collected_preferences: dict[str, Any] = Field(default_factory=dict)
    branch_state: dict[str, Any] = Field(default_factory=dict)
    search_executed: bool = Field(default=False)
    search_query: str | None = Field(default=None)
    search_signature: str | None = Field(default=None)
    available_filters: list[dict[str, Any]] = Field(default_factory=list)
    match_status: Literal["exact", "partial", "none"] | None = Field(default=None)
    missing_criteria: list[str] = Field(default_factory=list)
    unverified_criteria: list[str] = Field(default_factory=list)
    used_external_fallback: bool = Field(default=False)
    preferred_results_count: int = Field(default=0, ge=0)
    external_results_count: int = Field(default=0, ge=0)

