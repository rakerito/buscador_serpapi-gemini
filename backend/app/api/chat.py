"""Chat API endpoints delegating to the coordinator agent."""

from fastapi import APIRouter, Query, Request

from app.orchestrator.coordinator import CoordinatorAgent
from app.shared.response_schema import AgentResponse, ChatRequest

router = APIRouter(prefix="/api", tags=["chat"])


def _get_coordinator(request: Request) -> CoordinatorAgent:
    return request.app.state.coordinator


@router.get("/chat/welcome", response_model=AgentResponse)
def get_welcome(
    request: Request,
    session_id: str | None = Query(default=None),
) -> AgentResponse:
    """Return initial welcome message and initialize a chat session."""
    coordinator = _get_coordinator(request)
    return coordinator.get_welcome(session_id=session_id)


@router.post("/chat", response_model=AgentResponse)
def post_chat(
    payload: ChatRequest,
    request: Request,
) -> AgentResponse:
    """Process a user chat message through the coordinator and return AgentResponse."""
    coordinator = _get_coordinator(request)
    return coordinator.process_message(payload)

