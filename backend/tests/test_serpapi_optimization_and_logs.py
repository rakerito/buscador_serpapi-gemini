"""Tests for SerpAPI caching, deduplication, refinement/enrichment gating, retries, and logging."""

import logging

import httpx

from app.core.config import Settings
from app.core.diagnostics import SearchCycleTelemetry, configure_logging
from app.core.search_service import SerpApiServiceError, SerpApiShoppingService
from app.core.session import SessionStore
from app.modules.phones import PhonesModuleAgent
from app.modules.phones.schemas import (
    GeminiBranchOutput,
    GeminiExtractedPhonePreferences,
    GeminiModeDetectionOutput,
    PhonePreferences,
)
from app.modules.phones.search.enricher import PhoneFinalistEnricher
from app.modules.phones.search.normalizer import SerpApiPhoneNormalizer
from app.modules.phones.search.strategy import PhoneSearchStrategy
from app.orchestrator.conversation_flow import ConversationFlow
from app.orchestrator.coordinator import CoordinatorAgent
from app.orchestrator.module_router import ModuleRouter
from app.orchestrator.product_classifier import ProductClassifier
from app.shared.response_schema import ChatRequest, SearchMode
from tests.conftest import FakeLLMService, RecordedLLMCall


def test_serpapi_ttl_cache_reuses_equivalent_search_and_detail_without_extra_credits(
    caplog,
) -> None:
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if request.url.params.get("engine") == "google_shopping_product":
            return httpx.Response(200, json={"product_results": {"title": "Phone"}})
        return httpx.Response(
            200,
            json={
                "shopping_results": [
                    {
                        "position": 1,
                        "title": "Samsung Galaxy A55 5G 256 GB Nuevo",
                        "product_id": "a55",
                        "source": "Liverpool",
                        "price": "$8,499.00",
                        "extracted_price": 8499.0,
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        serpapi_api_key="test_secret_key",
        serpapi_cache_ttl_seconds=600,
        serpapi_max_retries=1,
    )
    service = SerpApiShoppingService(settings, client=client)

    with caplog.at_level(logging.INFO, logger="mxcomp"):
        t1 = SearchCycleTelemetry(session_id="sess-cache-1")
        p1 = service.search_google_shopping(
            query="Samsung Galaxy A55 5G 256GB",
            session_id="sess-cache-1",
            telemetry=t1,
        )
        t2 = SearchCycleTelemetry(session_id="sess-cache-2")
        p2 = service.search_google_shopping(
            query="  samsung galaxy a55 5g 256gb ",
            session_id="sess-cache-2",
            telemetry=t2,
        )

    assert http_calls == 1
    assert service.total_real_calls == 1
    assert p1 == p2
    assert t1.total_real_calls == 1
    assert t1.total_cache_hits == 0
    assert t2.total_real_calls == 0
    assert t2.total_cache_hits == 1
    assert "CACHE_HIT" in caplog.text
    assert "test_secret_key" not in caplog.text


def test_retries_are_bounded_for_transient_errors_and_disabled_for_401_429() -> None:
    # 1. Transient 503 retries once (max_retries=1) -> succeeds on attempt 2 (2 HTTP calls total).
    attempts_503 = 0

    def handler_503(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        if attempts_503 == 1:
            return httpx.Response(503, json={"error": "upstream busy"})
        return httpx.Response(200, json={"shopping_results": []})

    svc_503 = SerpApiShoppingService(
        Settings(serpapi_api_key="k", serpapi_max_retries=1, serpapi_cache_ttl_seconds=0),
        client=httpx.Client(transport=httpx.MockTransport(handler_503)),
    )
    tel_503 = SearchCycleTelemetry(session_id="s-503")
    res = svc_503.search_google_shopping(query="Pixel 9", telemetry=tel_503)
    assert res["shopping_results"] == []
    assert attempts_503 == 2
    assert tel_503.total_real_calls == 2
    assert tel_503.retries_count == 1

    # 2. 429 rate limit must NOT retry (only 1 HTTP call).
    attempts_429 = 0

    def handler_429(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_429
        attempts_429 += 1
        return httpx.Response(429, json={"error": "rate limit"})

    svc_429 = SerpApiShoppingService(
        Settings(serpapi_api_key="k", serpapi_max_retries=2, serpapi_cache_ttl_seconds=0),
        client=httpx.Client(transport=httpx.MockTransport(handler_429)),
    )
    try:
        svc_429.search_google_shopping(query="Pixel 9")
        assert False, "Expected SerpApiServiceError"
    except SerpApiServiceError:
        pass
    assert attempts_429 == 1


def test_single_source_preferred_offer_with_all_requested_info_skips_enrichment_and_refinements(
    caplog,
) -> None:
    """Before optimization, single-source offers still triggered 2 enrichment calls because
    direct_store_url was None. Now, complete single-source preferred offers consume 1 credit total."""
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={
                "filters": [
                    {"type": "Tiendas", "options": [{"text": "Liverpool", "shoprs": "TOK_LIV"}]},
                    {"type": "Estado", "options": [{"text": "Nuevo", "shoprs": "TOK_NEW"}]},
                ],
                "shopping_results": [
                    {
                        "position": 1,
                        "title": "Apple iPhone 16 Pro Max 256GB Titanio Negro Nuevo",
                        "product_id": "ip16pm-1",
                        "source": "Liverpool",
                        "multiple_sources": False,
                        "product_link": "https://www.google.com/search?ibp=oshop&q=ip16pm",
                        "serpapi_product_api": "https://serpapi.com/search.json?engine=google_shopping_product&product_id=ip16pm-1",
                        "price": "$28,999.00",
                        "extracted_price": 28999.0,
                    },
                    {
                        "position": 2,
                        "title": "Apple iPhone 16 Pro Max 256GB Titanio Negro Nuevo",
                        "product_id": "ip16pm-2",
                        "source": "Amazon MX",
                        "multiple_sources": False,
                        "product_link": "https://www.google.com/search?ibp=oshop&q=ip16pm2",
                        "serpapi_product_api": "https://serpapi.com/search.json?engine=google_shopping_product&product_id=ip16pm-2",
                        "price": "$29,499.00",
                        "extracted_price": 29499.0,
                    },
                ],
            },
        )

    service = SerpApiShoppingService(
        Settings(serpapi_api_key="k", serpapi_cache_ttl_seconds=600),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    strategy = PhoneSearchStrategy(search_service=service)
    prefs = PhonePreferences(
        brand="Apple",
        model="iPhone 16 Pro Max",
        storage_gb=256,
        color="titanio negro",
        condition="nuevo",
    )

    with caplog.at_level(logging.INFO, logger="mxcomp"):
        outcome = strategy.search(prefs, mode=SearchMode.EXACT_PRODUCT, session_id="sess-opt")

    assert http_calls == 1
    assert outcome.real_serpapi_calls == 1
    assert outcome.match_status == "exact"
    assert len(outcome.results) == 2
    assert "llamadas_reales=1 (principal=1, refinamiento=0, enriquecimiento=0, reintentos=0)" in caplog.text


def test_enricher_deduplicates_same_endpoint_and_skips_when_already_complete() -> None:
    detail_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal detail_calls
        detail_calls += 1
        return httpx.Response(200, json={"product_results": {"title": "Phone", "stores": []}})

    service = SerpApiShoppingService(
        Settings(serpapi_api_key="k", serpapi_cache_ttl_seconds=0),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    normalizer = SerpApiPhoneNormalizer()
    c1 = normalizer.normalize_item(
        {
            "position": 1,
            "title": "Phone X 256GB",
            "product_id": "same-pid",
            "source": "Amazon MX",
            "multiple_sources": True,
            "serpapi_product_api": "https://serpapi.com/search.json?engine=google_shopping_product&product_id=same-pid",
            "price": "$10,000.00",
            "extracted_price": 10000.0,
        }
    )
    c2 = normalizer.normalize_item(
        {
            "position": 2,
            "title": "Phone X 256GB",
            "product_id": "same-pid",
            "source": "Mercado Libre",
            "multiple_sources": True,
            "serpapi_product_api": "https://serpapi.com/search.json?engine=google_shopping_product&product_id=same-pid",
            "price": "$10,200.00",
            "extracted_price": 10200.0,
        }
    )
    assert c1 is not None and c2 is not None

    enricher = PhoneFinalistEnricher(search_service=service)
    enricher.enrich_finalists([c1, c2], PhonePreferences(storage_gb=256), session_id="s-dedup")
    # Shared endpoint/product_id is enriched only ONCE instead of twice.
    assert detail_calls == 1


def test_conversation_without_criteria_change_avoids_serpapi_and_logs_dedup(caplog) -> None:
    configure_logging("INFO")
    http_calls = 0

    def serp_http(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        q = request.url.params.get("q", "")
        cap = "512GB" if "512" in q else "256GB"
        return httpx.Response(
            200,
            json={
                "shopping_results": [
                    {
                        "position": 1,
                        "title": f"Samsung Galaxy S25 Ultra {cap} Nuevo",
                        "product_id": f"s25u-{cap}",
                        "source": "Liverpool",
                        "multiple_sources": False,
                        "price": "$26,999.00",
                        "extracted_price": 26999.0,
                    }
                ]
            },
        )

    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Samsung",
                    model="Galaxy S25 Ultra",
                    storage_gb=256,
                    condition="nuevo",
                ),
            )
        msg = call.user_prompt.split("Mensaje nuevo del usuario:")[-1].lower()
        if "512" in msg:
            return GeminiBranchOutput(
                assistant_message="Cambiando a 512 GB.",
                extracted_preferences=GeminiExtractedPhonePreferences(storage_gb=512),
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        if "incluye" in msg:
            return GeminiBranchOutput(
                assistant_message="La oferta mostrada corresponde al Samsung Galaxy S25 Ultra 256GB Nuevo en Liverpool.",
                is_asking_user=False,
                can_search_now=True,
                needs_more_info=False,
                needs_sufficiently_understood=True,
            )
        return GeminiBranchOutput(
            assistant_message="Buscando Samsung Galaxy S25 Ultra 256 GB nuevo.",
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Samsung",
                model="Galaxy S25 Ultra",
                storage_gb=256,
                condition="nuevo",
            ),
            user_has_no_more_preferences=True,
            is_asking_user=False,
            can_search_now=True,
            needs_more_info=False,
            needs_sufficiently_understood=True,
        )

    service = SerpApiShoppingService(
        Settings(serpapi_api_key="k", serpapi_cache_ttl_seconds=600),
        client=httpx.Client(transport=httpx.MockTransport(serp_http)),
    )
    llm = FakeLLMService(llm_handler)
    coordinator = CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(
            modules=[PhonesModuleAgent(llm_service=llm, search_service=service)]
        ),
        flow=ConversationFlow(llm_service=llm),
    )

    with caplog.at_level(logging.INFO, logger="mxcomp"):
        # Turn 1: auto search -> 1 SerpAPI call
        r1 = coordinator.process_message(
            ChatRequest(message="Samsung Galaxy S25 Ultra 256 GB nuevo sin más preferencias")
        )
        assert r1.search_executed is True
        assert http_calls == 1

        # Turn 2: conversational question without criteria change -> 0 new SerpAPI calls!
        r2 = coordinator.process_message(
            ChatRequest(session_id=r1.session_id, message="¿Qué incluye?")
        )
        assert r2.search_executed is False
        assert http_calls == 1

        # Turn 3: meaningful criteria change (512 GB) -> new search (total 2 calls)
        r3 = coordinator.process_message(
            ChatRequest(session_id=r1.session_id, message="Mejor de 512 GB")
        )
        assert r3.search_executed is True
        assert http_calls == 2

    assert "evitadas_dedup=1" in caplog.text
    assert "RESUMEN_CONSUMO" in caplog.text


def test_normalizer_cleans_commercial_name_and_mines_extensions_and_snippet() -> None:
    normalizer = SerpApiPhoneNormalizer()

    c1 = normalizer.normalize_item(
        {
            "position": 1,
            "title": "Celular Samsung Galaxy A55 5G 256GB 8GB RAM Titanio Negro Nuevo Desbloqueado Envío Gratis",
            "product_id": "a55-clean",
            "source": "Liverpool",
            "price": "$7,999.00",
            "extracted_price": 7999.0,
        }
    )
    assert c1 is not None
    assert c1.product.commercial_name == "Samsung Galaxy A55 5G"
    assert "Envío Gratis" in c1.product.title
    assert c1.product.storage_gb == 256
    assert c1.product.technical_specs["ram"] == "8 GB"
    assert c1.product.technical_specs["storage"] == "256 GB"
    assert c1.product.condition == "new"

    c2 = normalizer.normalize_item(
        {
            "position": 2,
            "title": "Xiaomi Redmi Note 14 Pro 5G Smartphone MSI",
            "extensions": ["8/256GB", "AMOLED 120 Hz", "Nuevo"],
            "snippet": "Procesador Snapdragon 7s Gen 3 batería 5110 mAh cámara 200 MP Android 14",
            "product_id": "rn14p",
            "source": "Amazon MX",
            "price": "$7,499.00",
            "extracted_price": 7499.0,
        }
    )
    assert c2 is not None
    assert c2.product.commercial_name == "Xiaomi Redmi Note 14 Pro 5G"
    assert c2.product.storage_gb == 256
    assert c2.product.condition == "new"
    assert c2.product.technical_specs["ram"] == "8 GB"
    assert c2.product.technical_specs["battery"] == "5110 mAh"
    assert c2.product.technical_specs["camera"] == "200 MP"
    assert "AMOLED" in c2.product.technical_specs["display"]
    assert "Snapdragon" in c2.product.technical_specs["processor"]


def test_enricher_evaluates_finalists_individually_and_preserves_google_shopping_url() -> None:
    detail_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("engine") == "google_immersive_product":
            page_tok = request.url.params.get("page_token", "")
            detail_calls.append(page_tok)
            return httpx.Response(
                200,
                json={
                    "product_results": {
                        "title": "Samsung Galaxy A55 5G 256 GB",
                        "about_the_product": {
                            "features": [
                                {"title": "Procesador", "value": "Exynos 1480"},
                                {"title": "Batería", "value": "5000 mAh"},
                            ]
                        },
                        "stores": [
                            {
                                "name": "doto.com.mx",
                                "link": "https://doto.com.mx/galaxy-a55-256gb",
                                "details_and_offers": ["En stock", "Nuevo"],
                            }
                        ],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "shopping_results": [
                    # Finalist 1: complete via extensions (single-source preferred, immersive only) -> NO enrichment call!
                    {
                        "position": 1,
                        "title": "Samsung Galaxy A55 5G",
                        "extensions": ["256 GB", "Nuevo"],
                        "product_id": "a55-complete",
                        "source": "Liverpool",
                        "multiple_sources": False,
                        "product_link": "https://www.google.com/search?ibp=oshop&q=a55-1",
                        "serpapi_immersive_product_api": "https://serpapi.com/search.json?engine=google_immersive_product&page_token=TOK_1",
                        "price": "$7,999.00",
                        "extracted_price": 7999.0,
                    },
                    # Finalist 2: missing storage_gb -> ONLY Finalist 2 gets enriched!
                    {
                        "position": 2,
                        "title": "Samsung Galaxy A55 5G",
                        "product_id": "a55-missing-storage",
                        "source": "doto.com.mx",
                        "multiple_sources": False,
                        "product_link": "https://www.google.com/search?ibp=oshop&q=a55-2",
                        "serpapi_immersive_product_api": "https://serpapi.com/search.json?engine=google_immersive_product&page_token=TOK_2",
                        "price": "$7,299.00",
                        "extracted_price": 7299.0,
                    },
                ]
            },
        )

    service = SerpApiShoppingService(
        Settings(serpapi_api_key="k", serpapi_cache_ttl_seconds=600),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    strategy = PhoneSearchStrategy(search_service=service)
    prefs = PhonePreferences(
        brand="Samsung",
        model="Galaxy A55 5G",
        storage_gb=256,
        color="Azul",
        condition="nuevo",
        use_cases=["gaming"],
        constraint_levels={"color": "preferred"},
    )

    outcome = strategy.search(prefs, mode=SearchMode.EXACT_PRODUCT, session_id="sess-ind")

    assert detail_calls == ["TOK_2"]
    assert outcome.real_serpapi_calls == 2  # 1 main + 1 enrichment (not 2!)
    assert len(outcome.results) == 2

    enriched_second = next(r for r in outcome.results if r.original_product_id == "a55-missing-storage")
    assert enriched_second.storage_gb == 256
    assert enriched_second.google_shopping_url == "https://www.google.com/search?ibp=oshop&q=a55-2"
    assert enriched_second.direct_store_url == "https://doto.com.mx/galaxy-a55-256gb"
    assert enriched_second.technical_specs["processor"] == "Exynos 1480"
    assert enriched_second.summary is not None
    assert "Exynos 1480" in enriched_second.summary


def test_contextual_summary_prioritizes_specs_by_user_use_case() -> None:
    normalizer = SerpApiPhoneNormalizer()
    cand = normalizer.normalize_item(
        {
            "position": 1,
            "title": "Smartphone Pro Max 256GB 12GB RAM Snapdragon 8 Gen 3 AMOLED 5000 mAh 50 MP",
            "product_id": "ctx-1",
            "source": "Amazon MX",
            "price": "$18,999.00",
            "extracted_price": 18999.0,
        }
    )
    assert cand is not None

    gaming_summary = PhoneSearchStrategy._build_contextual_summary(
        cand.product,
        PhonePreferences(use_cases=["jugar videojuegos"]),
    )
    photo_summary = PhoneSearchStrategy._build_contextual_summary(
        cand.product,
        PhonePreferences(use_cases=["tomar fotografias"]),
    )
    assert gaming_summary is not None and photo_summary is not None
    assert gaming_summary.startswith("Proc.")
    assert photo_summary.startswith("Cámara")
