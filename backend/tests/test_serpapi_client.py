"""Tests for SerpApiShoppingService error handling, timeouts, and key protection."""

import httpx
import pytest

from app.core.config import Settings
from app.core.search_service import (
    SerpApiConfigurationError,
    SerpApiServiceError,
    SerpApiShoppingService,
)


def _make_settings(api_key: str = "secret_serp_key_123") -> Settings:
    return Settings(serpapi_api_key=api_key, serpapi_timeout_seconds=10)


def test_serpapi_missing_key_raises_configuration_error() -> None:
    service = SerpApiShoppingService(_make_settings(api_key=""))
    assert service.is_configured is False

    with pytest.raises(SerpApiConfigurationError):
        service.search_google_shopping(query="iPhone 16 Pro Max")


def test_serpapi_returns_valid_payload_and_empty_results() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["engine"] == "google_shopping"
        assert request.url.params["q"] == "iPhone 16 Pro Max"
        assert request.url.params["location"] == "Mexico"
        assert request.url.params["api_key"] == "secret_serp_key_123"
        return httpx.Response(200, json={"shopping_results": [], "filters": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = SerpApiShoppingService(_make_settings(), client=client)

    payload = service.search_google_shopping(query="iPhone 16 Pro Max")
    assert payload["shopping_results"] == []


@pytest.mark.parametrize("status_code", [401, 429, 500])
def test_serpapi_http_errors_do_not_expose_api_key(status_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "failed"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = SerpApiShoppingService(_make_settings(), client=client)

    with pytest.raises(SerpApiServiceError) as exc_info:
        service.search_google_shopping(query="Samsung S25 Ultra")
    assert "secret_serp_key_123" not in str(exc_info.value)


def test_serpapi_timeout_and_connection_errors_handled_cleanly() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_client = httpx.Client(transport=httpx.MockTransport(timeout_handler))
    timeout_service = SerpApiShoppingService(_make_settings(), client=timeout_client)
    with pytest.raises(SerpApiServiceError):
        timeout_service.search_google_shopping(query="Pixel 9")

    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dns fail", request=request)

    conn_client = httpx.Client(transport=httpx.MockTransport(conn_handler))
    conn_service = SerpApiShoppingService(_make_settings(), client=conn_client)
    with pytest.raises(SerpApiServiceError):
        conn_service.search_google_shopping(query="Pixel 9")


def test_serpapi_unexpected_non_json_payload_and_debug_sanitizer() -> None:
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    client = httpx.Client(transport=httpx.MockTransport(bad_json_handler))
    service = SerpApiShoppingService(_make_settings(), client=client)
    with pytest.raises(SerpApiServiceError):
        service.search_google_shopping(query="Xiaomi 14")

    sanitized = SerpApiShoppingService.sanitize_params_for_debug(
        {"q": "iPhone", "api_key": "secret_serp_key_123"}
    )
    assert sanitized["api_key"] == "***"
    assert sanitized["q"] == "iPhone"

