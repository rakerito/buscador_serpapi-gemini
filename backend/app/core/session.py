"""In-memory session store preserving conversation history and structured state."""

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.shared.response_schema import SearchMode

MAX_HISTORY_TURNS = 24


class ConversationTurn(BaseModel):
    """Single conversational turn stored in session history."""

    role: Literal["user", "assistant"]
    content: str
    category: str | None = None
    search_mode: SearchMode = SearchMode.UNSPECIFIED
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SessionData(BaseModel):
    """Stores conversational history and structured context for an active session."""

    session_id: str
    active_category: str | None = None
    search_mode: SearchMode = SearchMode.UNSPECIFIED
    preferences: dict[str, Any] = Field(default_factory=dict)
    branch_state: dict[str, Any] = Field(default_factory=dict)
    last_search_signature: str | None = None
    last_search_query: str | None = None
    last_results: list[dict[str, Any]] = Field(default_factory=list)
    last_filters: list[dict[str, Any]] = Field(default_factory=list)
    history: list[ConversationTurn] = Field(default_factory=list)
    turn_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def append_turn(
        self,
        *,
        role: Literal["user", "assistant"],
        content: str,
        category: str | None = None,
        search_mode: SearchMode | None = None,
    ) -> None:
        """Append a turn to history while keeping memory bounded."""
        cleaned = content.strip()
        if not cleaned:
            return
        self.history.append(
            ConversationTurn(
                role=role,
                content=cleaned,
                category=category if category is not None else self.active_category,
                search_mode=search_mode if search_mode is not None else self.search_mode,
            )
        )
        if len(self.history) > MAX_HISTORY_TURNS:
            self.history = self.history[-MAX_HISTORY_TURNS:]

    def llm_history(self, limit: int = 16) -> list[dict[str, str]]:
        """Export recent conversation turns in role/content format for LLM context."""
        recent = self.history[-limit:] if limit > 0 else self.history
        return [{"role": turn.role, "content": turn.content} for turn in recent]


class SessionStore:
    """Simple thread-safe-friendly in-memory store for conversation sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionData] = {}

    def get_or_create(self, session_id: str | None = None) -> SessionData:
        """Fetch an existing session or initialize a new one."""
        normalized_id = (session_id or "").strip() or str(uuid4())
        if normalized_id not in self._sessions:
            self._sessions[normalized_id] = SessionData(session_id=normalized_id)
        return self._sessions[normalized_id]

    def get(self, session_id: str) -> SessionData | None:
        """Return session data if present."""
        return self._sessions.get(session_id)

    def save(self, session: SessionData) -> SessionData:
        """Persist updated session timestamp and context."""
        session.updated_at = datetime.now(timezone.utc)
        self._sessions[session.session_id] = session
        return session

    def clear(self) -> None:
        """Remove all stored sessions (useful for testing)."""
        self._sessions.clear()

