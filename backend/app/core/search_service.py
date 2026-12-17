"""Reusable SerpAPI Google Shopping client with TTL cache, safe retries, and diagnostics."""

import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlparse, urlunparse

import httpx

from app.core.config import Settings
from app.core.diagnostics import (
    SERPAPI_LOGGER,
    OperationType,
    SearchCycleTelemetry,
    SerpApiCallRecord,
)


class SerpApiConfigurationError(RuntimeError):
    """Raised when SerpAPI credentials are missing."""


class SerpApiServiceError(RuntimeError):
    """Raised when SerpAPI fails, times out, hits rate limits, or returns invalid data."""


class ShoppingSearchService(Protocol):
    """Category-agnostic shopping search protocol for clean test mocking."""

    @property
    def is_configured(self) -> bool:
        """Return True when SerpAPI credentials are configured."""

    def search_google_shopping(
        self,
        *,
        query: str,
        location: str | None = None,
        gl: str | None = None,
        hl: str | None = None,
        shoprs: str | None = None,
        session_id: str | None = None,
        origin: str = "search_strategy",
        operation_type: OperationType = "main_search",
        reason: str = "search",
        bypass_cache: bool = False,
        telemetry: SearchCycleTelemetry | None = None,
    ) -> dict[str, Any]:
        """Execute a Google Shopping search and return raw SerpAPI payload."""

    def fetch_product_detail(
        self,
        endpoint_url: str,
        *,
        session_id: str | None = None,
        origin: str = "enricher",
        reason: str = "finalist_enrichment",
        bypass_cache: bool = False,
        telemetry: SearchCycleTelemetry | None = None,
    ) -> dict[str, Any]:
        """Fetch enrichment details from a SerpAPI product/immersive endpoint URL."""


@dataclass
class _CacheEntry:
    payload: dict[str, Any]
    expires_at: float


class SerpApiShoppingService:
    """HTTP client over SerpAPI Google Shopping with TTL cache and bounded transient retries."""

    BASE_URL = "https://serpapi.com/search.json"
    _TRANSIENT_HTTP_CODES = frozenset({502, 503, 504})

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = settings.serpapi_api_key.strip()
        self._timeout = float(settings.serpapi_timeout_seconds)
        self._default_location = settings.serpapi_default_location.strip() or "Mexico"
        self._default_gl = settings.serpapi_default_gl.strip() or "mx"
        self._default_hl = settings.serpapi_default_hl.strip() or "es"
        self._cache_ttl = float(settings.serpapi_cache_ttl_seconds)
        self._cache_max = int(settings.serpapi_cache_max_entries)
        self._max_retries = int(settings.serpapi_max_retries)
        self._client = client

        self._lock = Lock()
        self._call_counter = 0
        self._cache: OrderedDict[str, _CacheEntry] = OrderedDict()

    @property
    def is_configured(self) -> bool:
        """Return True when a non-empty SERPAPI_API_KEY is available."""
        return bool(self._api_key)

    @property
    def total_real_calls(self) -> int:
        """Return cumulative real SerpAPI HTTP calls performed by this client instance."""
        with self._lock:
            return self._call_counter

    def clear_cache(self) -> None:
        """Clear cached SerpAPI payloads."""
        with self._lock:
            self._cache.clear()

    def search_google_shopping(
        self,
        *,
        query: str,
        location: str | None = None,
        gl: str | None = None,
        hl: str | None = None,
        shoprs: str | None = None,
        session_id: str | None = None,
        origin: str = "search_strategy",
        operation_type: OperationType = "main_search",
        reason: str = "search",
        bypass_cache: bool = False,
        telemetry: SearchCycleTelemetry | None = None,
    ) -> dict[str, Any]:
        """Query SerpAPI Google Shopping (using TTL cache unless bypass_cache=True)."""
        if not self._api_key:
            raise SerpApiConfigurationError(
                "El servicio de búsqueda SerpAPI no está configurado."
            )

        cleaned_query = query.strip()
        if not cleaned_query:
            raise SerpApiServiceError("La consulta de búsqueda no puede estar vacía.")

        resolved_location = (location or self._default_location).strip()
        resolved_gl = (gl or self._default_gl).strip()
        resolved_hl = (hl or self._default_hl).strip()
        resolved_shoprs = shoprs.strip() if shoprs and shoprs.strip() else ""

        cache_key = "|".join(
            [
                "google_shopping",
                cleaned_query.lower(),
                resolved_location.lower(),
                resolved_gl.lower(),
                resolved_hl.lower(),
                resolved_shoprs,
            ]
        )

        if not bypass_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                count = len(cached.get("shopping_results") or [])
                record = SerpApiCallRecord(
                    call_number=None,
                    session_id=session_id,
                    component=origin,
                    operation_type=operation_type,
                    query_or_endpoint=cleaned_query,
                    reason=f"cache_hit:{reason}",
                    elapsed_ms=0.0,
                    results_count=count,
                    status="cache_hit",
                    from_cache=True,
                )
                if telemetry is not None:
                    telemetry.record_call(record)
                SERPAPI_LOGGER.info(
                    "[session=%s] CACHE_HIT | origen=%s | tipo=%s | q=%r | shoprs=%s | resultados=%d | motivo=%s",
                    session_id or "-",
                    origin,
                    operation_type,
                    cleaned_query,
                    "si" if resolved_shoprs else "no",
                    count,
                    reason,
                )
                return cached

        params: dict[str, str] = {
            "engine": "google_shopping",
            "q": cleaned_query,
            "location": resolved_location,
            "gl": resolved_gl,
            "hl": resolved_hl,
            "api_key": self._api_key,
        }
        if resolved_shoprs:
            params["shoprs"] = resolved_shoprs

        payload = self._execute_with_bounded_retry(
            url=self.BASE_URL,
            params=params,
            session_id=session_id,
            origin=origin,
            operation_type=operation_type,
            descriptor=f"{cleaned_query}" + (f" [shoprs={resolved_shoprs[:12]}...]" if resolved_shoprs else ""),
            reason=reason,
            telemetry=telemetry,
            result_counter=lambda data: len(data.get("shopping_results") or []),
        )

        if not isinstance(payload, dict):
            raise SerpApiServiceError("Respuesta inesperada del proveedor de búsqueda.")
        if payload.get("error"):
            raise SerpApiServiceError(
                "El proveedor de búsqueda devolvió un error en la consulta."
            )

        self._put_cached(cache_key, payload)
        return payload

    def fetch_product_detail(
        self,
        endpoint_url: str,
        *,
        session_id: str | None = None,
        origin: str = "enricher",
        reason: str = "finalist_enrichment",
        bypass_cache: bool = False,
        telemetry: SearchCycleTelemetry | None = None,
    ) -> dict[str, Any]:
        """Fetch optional finalist enrichment from serpapi_product_api / immersive URL."""
        if not self._api_key:
            raise SerpApiConfigurationError(
                "El servicio de búsqueda SerpAPI no está configurado."
            )

        parsed = urlparse(endpoint_url.strip())
        if parsed.scheme != "https" or parsed.netloc != "serpapi.com":
            raise SerpApiServiceError("URL de enriquecimiento no permitida.")

        query_pairs = dict(parse_qsl(parsed.query))
        query_pairs.pop("api_key", None)
        cache_key = "detail|" + parsed.path + "|" + "&".join(
            f"{k}={query_pairs[k]}" for k in sorted(query_pairs) if k != "immersive_product_page_token"
        )
        # Keep token hash if immersive_product_page_token is the only differentiator
        if "immersive_product_page_token" in query_pairs:
            cache_key += f"|tok={hash(query_pairs['immersive_product_page_token'])}"

        descriptor = (
            f"{query_pairs.get('engine', 'detail')}:{query_pairs.get('product_id', 'immersive')}"
        )

        if not bypass_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                record = SerpApiCallRecord(
                    call_number=None,
                    session_id=session_id,
                    component=origin,
                    operation_type="enrichment",
                    query_or_endpoint=descriptor,
                    reason=f"cache_hit:{reason}",
                    elapsed_ms=0.0,
                    results_count=1,
                    status="cache_hit",
                    from_cache=True,
                )
                if telemetry is not None:
                    telemetry.record_call(record)
                SERPAPI_LOGGER.info(
                    "[session=%s] CACHE_HIT | origen=%s | tipo=enrichment | target=%s | motivo=%s",
                    session_id or "-",
                    origin,
                    descriptor,
                    reason,
                )
                return cached

        request_params = dict(query_pairs)
        request_params["api_key"] = self._api_key
        safe_base = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))

        payload = self._execute_with_bounded_retry(
            url=safe_base,
            params=request_params,
            session_id=session_id,
            origin=origin,
            operation_type="enrichment",
            descriptor=descriptor,
            reason=reason,
            telemetry=telemetry,
            result_counter=lambda data: 1 if isinstance(data, dict) and data.get("product_results") else 0,
        )

        if not isinstance(payload, dict):
            raise SerpApiServiceError("Respuesta inesperada al enriquecer producto.")
        if payload.get("error"):
            raise SerpApiServiceError("No fue posible enriquecer la ficha del producto.")

        self._put_cached(cache_key, payload)
        return payload

    def _execute_with_bounded_retry(
        self,
        *,
        url: str,
        params: dict[str, str],
        session_id: str | None,
        origin: str,
        operation_type: OperationType,
        descriptor: str,
        reason: str,
        telemetry: SearchCycleTelemetry | None,
        result_counter: Any,
    ) -> Any:
        """Perform HTTP GET with at most `self._max_retries` on strictly transient errors."""
        last_exc: Exception | None = None
        retry_reason: str | None = None

        for attempt in range(self._max_retries + 1):
            is_retry = attempt > 0
            call_num = self._next_call_number()
            started = time.perf_counter()

            try:
                response = self._http_get(url, params=params)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
            except httpx.TimeoutException as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status="timeout",
                    telemetry=telemetry,
                )
                last_exc = SerpApiServiceError(
                    "La consulta de búsqueda excedió el tiempo máximo de espera."
                )
                if attempt < self._max_retries:
                    retry_reason = "timeout"
                    continue
                raise last_exc from exc
            except httpx.RequestError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status="connection_error",
                    telemetry=telemetry,
                )
                last_exc = SerpApiServiceError(
                    "No fue posible conectar con el servicio de búsqueda."
                )
                if attempt < self._max_retries:
                    retry_reason = "connection_error"
                    continue
                raise last_exc from exc

            code = response.status_code
            if code in self._TRANSIENT_HTTP_CODES:
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status=f"http_{code}",
                    telemetry=telemetry,
                )
                last_exc = SerpApiServiceError(
                    f"El servicio de búsqueda respondió con estado HTTP {code}."
                )
                if attempt < self._max_retries:
                    retry_reason = f"http_{code}"
                    continue
                raise last_exc

            if code == 429:
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status="rate_limited_429",
                    telemetry=telemetry,
                )
                raise SerpApiServiceError(
                    "Se alcanzó temporalmente el límite de solicitudes del buscador."
                )

            if code in (401, 403):
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status=f"auth_error_{code}",
                    telemetry=telemetry,
                )
                raise SerpApiServiceError(
                    "No fue posible autenticar la solicitud de búsqueda en el servidor."
                )

            if code >= 400:
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status=f"http_{code}",
                    telemetry=telemetry,
                )
                raise SerpApiServiceError(
                    f"El servicio de búsqueda respondió con estado HTTP {code}."
                )

            try:
                payload = response.json()
            except ValueError as exc:
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status="invalid_json",
                    telemetry=telemetry,
                )
                raise SerpApiServiceError(
                    "El servicio de búsqueda devolvió una respuesta no válida."
                ) from exc

            if isinstance(payload, dict) and payload.get("error"):
                self._record_and_log(
                    call_number=call_num,
                    session_id=session_id,
                    origin=origin,
                    operation_type=operation_type,
                    descriptor=descriptor,
                    reason=reason,
                    is_retry=is_retry,
                    retry_reason=retry_reason,
                    elapsed_ms=elapsed_ms,
                    results_count=0,
                    status="api_error_payload",
                    telemetry=telemetry,
                )
                raise SerpApiServiceError(
                    "El proveedor de búsqueda devolvió un error en la consulta."
                )

            count = result_counter(payload) if isinstance(payload, dict) else 0
            self._record_and_log(
                call_number=call_num,
                session_id=session_id,
                origin=origin,
                operation_type=operation_type,
                descriptor=descriptor,
                reason=reason,
                is_retry=is_retry,
                retry_reason=retry_reason,
                elapsed_ms=elapsed_ms,
                results_count=count,
                status="ok",
                telemetry=telemetry,
            )
            return payload

        raise last_exc or SerpApiServiceError("Error desconocido en SerpAPI.")

    def _http_get(self, url: str, *, params: dict[str, str]) -> httpx.Response:
        if self._client is not None:
            return self._client.get(url, params=params, timeout=self._timeout)
        with httpx.Client(timeout=self._timeout) as client:
            return client.get(url, params=params)

    def _next_call_number(self) -> int:
        with self._lock:
            self._call_counter += 1
            return self._call_counter

    def _get_cached(self, key: str) -> dict[str, Any] | None:
        if self._cache_ttl <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            if entry.expires_at <= now:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return entry.payload

    def _put_cached(self, key: str, payload: dict[str, Any]) -> None:
        if self._cache_ttl <= 0:
            return
        expires_at = time.monotonic() + self._cache_ttl
        with self._lock:
            self._cache[key] = _CacheEntry(payload=payload, expires_at=expires_at)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)

    @staticmethod
    def _record_and_log(
        *,
        call_number: int,
        session_id: str | None,
        origin: str,
        operation_type: OperationType,
        descriptor: str,
        reason: str,
        is_retry: bool,
        retry_reason: str | None,
        elapsed_ms: float,
        results_count: int,
        status: str,
        telemetry: SearchCycleTelemetry | None,
    ) -> None:
        record = SerpApiCallRecord(
            call_number=call_number,
            session_id=session_id,
            component=origin,
            operation_type=operation_type,
            query_or_endpoint=descriptor,
            reason=reason,
            is_retry=is_retry,
            retry_reason=retry_reason,
            elapsed_ms=elapsed_ms,
            results_count=results_count,
            status=status,
            from_cache=False,
        )
        if telemetry is not None:
            telemetry.record_call(record)

        log_fn = SERPAPI_LOGGER.info if status == "ok" else SERPAPI_LOGGER.warning
        log_fn(
            "[session=%s] SERPAPI_CALL #%d | origen=%s | tipo=%s | query=%r | motivo=%s | "
            "reintento=%s | tiempo_ms=%.1f | resultados=%d | estado=%s",
            session_id or "-",
            call_number,
            origin,
            operation_type,
            descriptor,
            reason,
            f"si ({retry_reason})" if is_retry else "no",
            elapsed_ms,
            results_count,
            status,
        )

    @staticmethod
    def sanitize_params_for_debug(params: dict[str, Any]) -> dict[str, Any]:
        """Strip api_key before any internal inspection or logging."""
        return {
            key: ("***" if "key" in key.lower() else val)
            for key, val in params.items()
        }
