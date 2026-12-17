"""Tests for shared Pydantic request/response and product contracts."""

import pytest
from pydantic import ValidationError

from app.shared.product_schema import ProductItem
from app.shared.response_schema import (
    AgentResponse,
    ChatRequest,
    ConversationStatus,
    ModuleRequest,
    QuestionType,
    SearchMode,
    SuggestedOption,
)


def test_chat_request_strips_message_and_defaults_fields() -> None:
    req = ChatRequest(message="  Quiero un celular  ")
    assert req.message == "Quiero un celular"
    assert req.session_id is None
    assert req.search_mode == SearchMode.UNSPECIFIED
    assert req.preferences == {}
    assert req.force_search is False


def test_chat_request_rejects_empty_or_whitespace_message() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="")
    with pytest.raises(ValidationError):
        ChatRequest(message="   \n\t ")


def test_module_request_validates_required_fields() -> None:
    req = ModuleRequest(
        session_id="sess-123",
        category="phones",
        user_message="Busco un smartphone",
        search_mode=SearchMode.MAX_BUDGET,
        preferences={"max_budget": 8000},
        history=[{"role": "user", "content": "Hola"}],
        force_search=True,
    )
    assert req.category == "phones"
    assert req.search_mode == SearchMode.MAX_BUDGET
    assert req.preferences["max_budget"] == 8000
    assert req.history[0]["content"] == "Hola"
    assert req.force_search is True


def test_agent_response_and_product_item_contracts() -> None:
    item = ProductItem(
        id="prod-1",
        title="Producto genérico de prueba",
        category="computers",
        brand="MarcaDemo",
        price=15000.0,
        currency="MXN",
        attributes={"ram_gb": 16},
    )
    resp = AgentResponse(
        session_id="sess-123",
        category="computers",
        search_mode=SearchMode.FEATURE_BASED,
        status=ConversationStatus.READY_TO_SEARCH,
        message="Resultados listos",
        current_question=None,
        question_type=QuestionType.NONE,
        suggested_options=[
            SuggestedOption(
                id="opt-1",
                label="Ver más",
                value="Ver más",
                description="Detalle",
                search_mode=SearchMode.FEATURE_BASED,
            )
        ],
        allow_free_text=True,
        can_search_now=True,
        needs_more_info=False,
        needs_clarification=False,
        results=[item],
    )
    assert resp.search_mode == SearchMode.FEATURE_BASED
    assert resp.results[0].category == "computers"
    assert resp.results[0].attributes["ram_gb"] == 16
    assert resp.can_search_now is True
    assert resp.needs_clarification is False
