"""Tests for centralized preferred provider classification, two-tier ranking, and fallback."""

import pytest

from app.core.session import SessionStore
from app.modules.phones import PhonesModuleAgent
from app.modules.phones.schemas import (
    GeminiBranchOutput,
    GeminiExtractedPhonePreferences,
    GeminiModeDetectionOutput,
    PhonePreferences,
)
from app.modules.phones.search.normalizer import SerpApiPhoneNormalizer
from app.modules.phones.search.ranker import PhoneOfferRanker
from app.modules.phones.search.strategy import PhoneSearchStrategy
from app.modules.phones.search.validator import PhoneOfferValidator
from app.orchestrator.conversation_flow import ConversationFlow
from app.orchestrator.coordinator import CoordinatorAgent
from app.orchestrator.module_router import ModuleRouter
from app.orchestrator.product_classifier import ProductClassifier
from app.shared.providers import (
    DEFAULT_PREFERRED_PROVIDERS,
    ProviderClassifier,
    ProviderConfig,
)
from app.shared.response_schema import ChatRequest, SearchMode
from tests.conftest import FakeLLMService, FakeShoppingSearchService, RecordedLLMCall


@pytest.mark.parametrize(
    ("source", "direct_url", "expected_id"),
    [
        ("PCH Connect", None, "pch_connect"),
        ("Exel del Norte", None, "exel_del_norte"),
        ("Amazon MX", None, "amazon"),
        ("mercadolibre.com.mx", None, "mercado_libre"),
        ("Cyberpuerta", None, "cyberpuerta"),
        ("Abasteo", None, "abasteo"),
        ("Walmart México", None, "walmart"),
        ("Bodega Aurrera México", None, "bodega_aurrera"),
        ("Aurrera", None, "bodega_aurrera"),
        ("Elektra", None, "elektra"),
        ("Liverpool", None, "liverpool"),
        ("Sanborns", None, "sanborns"),
        ("Sears México", None, "sears"),
        ("Sam's Club", None, "sams_club"),
        ("El Palacio de Hierro", None, "palacio_de_hierro"),
        ("Intercompras", None, "intercompras"),
        ("PCel", None, "pcel"),
        ("MiPC", None, "mipc"),
        ("Rematech", None, "rematech"),
        (None, "https://www.cyberpuerta.mx/producto/123", "cyberpuerta"),
        (None, "https://www.elpalaciodehierro.com/celular/123", "palacio_de_hierro"),
    ],
)
def test_all_18_preferred_providers_identified_by_name_or_domain(
    source: str | None,
    direct_url: str | None,
    expected_id: str,
) -> None:
    classifier = ProviderClassifier()
    result = classifier.classify(source=source, direct_store_url=direct_url)

    assert result.provider_tier == "preferred"
    assert result.provider_id == expected_id


def test_ambiguous_strings_and_product_titles_do_not_misclassify_as_preferred() -> None:
    classifier = ProviderClassifier()
    normalizer = SerpApiPhoneNormalizer(provider_classifier=classifier)

    # Ambiguous external store names containing substrings of aliases must stay 'external'.
    for ext_source in ("Dispatch Tech", "MicroTienda", "SearchPhone", "CelExpress", "Coppel"):
        res = classifier.classify(source=ext_source)
        assert res.provider_tier == "external"
        assert res.provider_id is None

    # Unknown / missing source stays 'unverified', never 'preferred' — even if title mentions Amazon/Liverpool!
    cand = normalizer.normalize_item(
        {
            "position": 1,
            "title": "Smartphone Galaxy S25 Ultra Edición Amazon Liverpool Walmart",
            "product_id": "title-trap",
            "source": None,
            "price": "$24,000.00",
            "extracted_price": 24000.0,
        }
    )
    assert cand is not None
    assert cand.product.provider_tier == "unverified"
    assert cand.product.provider_id is None

    # Disabling a provider cleanly removes it from preferred tier without touching search logic.
    custom_cfg = tuple(
        ProviderConfig(**{**p.model_dump(), "enabled": False})
        if p.id == "elektra"
        else p
        for p in DEFAULT_PREFERRED_PROVIDERS
    )
    custom_classifier = ProviderClassifier(providers=custom_cfg)
    assert custom_classifier.classify(source="Elektra").provider_tier == "external"


def test_amazon_and_mercado_libre_distinguish_platform_and_seller() -> None:
    classifier = ProviderClassifier()

    amz_seller = classifier.classify(
        source="Amazon MX - TechStoreMX",
        shipper_name="Amazon México",
    )
    assert amz_seller.provider_tier == "preferred"
    assert amz_seller.provider_id == "amazon"
    assert amz_seller.platform_name == "Amazon"
    assert amz_seller.seller_name == "TechStoreMX"
    assert amz_seller.shipper_name == "Amazon México"
    assert amz_seller.is_marketplace is True

    ml_seller = classifier.classify(source="Mercado Libre - CelularOficial")
    assert ml_seller.provider_tier == "preferred"
    assert ml_seller.provider_id == "mercado_libre"
    assert ml_seller.platform_name == "Mercado Libre"
    assert ml_seller.seller_name == "CelularOficial"

    ebay_seller = classifier.classify(source="eBay - carol_1959")
    assert ebay_seller.provider_tier == "external"
    assert ebay_seller.platform_name == "eBay"
    assert ebay_seller.seller_name == "carol_1959"


def test_ranker_prioritizes_preferred_over_slightly_cheaper_external_and_keeps_mandatory_rules() -> None:
    payload = {
        "shopping_results": [
            # External store slightly cheaper ($25,900)
            {
                "position": 1,
                "title": "Samsung Galaxy S25 Ultra 256 GB Nuevo",
                "product_id": "ext-1",
                "source": "Tienda Externa Barata",
                "price": "$25,900.00",
                "extracted_price": 25900.0,
                "rating": 4.9,
            },
            # Preferred provider ($26,999) — both valid exact matches -> preferred MUST rank first!
            {
                "position": 2,
                "title": "Samsung Galaxy S25 Ultra 256 GB Nuevo",
                "product_id": "pref-liverpool",
                "source": "Liverpool",
                "price": "$26,999.00",
                "extracted_price": 26999.0,
                "rating": 4.7,
            },
        ]
    }
    normalizer = SerpApiPhoneNormalizer()
    validator = PhoneOfferValidator()
    ranker = PhoneOfferRanker()
    prefs = PhonePreferences(
        brand="Samsung",
        model="Galaxy S25 Ultra",
        storage_gb=256,
        condition="nuevo",
    )

    candidates, _ = normalizer.normalize_search_response(payload)
    validated = validator.validate_and_deduplicate(candidates, prefs)
    selection = ranker.rank_and_select(
        candidates=validated,
        preferences=prefs,
        mode=SearchMode.EXACT_PRODUCT,
        max_results=2,
    )

    assert len(selection.selected) == 2
    assert selection.selected[0].product.provider_tier == "preferred"
    assert selection.selected[0].product.provider_name == "Liverpool"
    assert selection.selected[1].product.provider_tier == "external"
    assert selection.preferred_count == 1
    assert selection.external_count == 1
    assert selection.used_external_fallback is True

    # Conversely, a preferred offer that FAILS a mandatory requirement must NEVER beat a valid external offer!
    payload_mandatory = {
        "shopping_results": [
            # Preferred but USED while user requires NEW
            {
                "position": 1,
                "title": "Samsung Galaxy S25 Ultra 256 GB (Usado)",
                "product_id": "pref-used",
                "source": "mercadolibre.com.mx",
                "second_hand_condition": "de segunda mano",
                "price": "$19,000.00",
                "extracted_price": 19000.0,
            },
            # External but NEW and exact match
            {
                "position": 2,
                "title": "Samsung Galaxy S25 Ultra 256 GB Nuevo",
                "product_id": "ext-new",
                "source": "doto.com.mx",
                "price": "$26,500.00",
                "extracted_price": 26500.0,
            },
        ]
    }
    cands2, _ = normalizer.normalize_search_response(payload_mandatory)
    val2 = validator.validate_and_deduplicate(cands2, prefs)
    sel2 = ranker.rank_and_select(
        candidates=val2,
        preferences=prefs,
        mode=SearchMode.EXACT_PRODUCT,
        max_results=2,
    )
    assert len(sel2.selected) == 1
    assert sel2.selected[0].product.original_product_id == "ext-new"
    assert sel2.selected[0].product.provider_tier == "external"


def test_strategy_uses_preferred_store_filter_fallback_only_when_needed_and_agent_reports_external_transparently() -> None:
    calls: list[dict[str, str | None]] = []

    class TwoStepSearchService:
        is_configured = True

        def search_google_shopping(
            self,
            *,
            query: str,
            location: str | None = None,
            gl: str | None = None,
            hl: str | None = None,
            shoprs: str | None = None,
            **kwargs,
        ):
            _ = (location, gl, hl, kwargs)
            calls.append({"query": query, "shoprs": shoprs})
            if shoprs == "SHOPRS_LIVERPOOL":
                return {
                    "shopping_results": [
                        {
                            "position": 1,
                            "title": "Samsung Galaxy A55 5G 256 GB Nuevo",
                            "product_id": "liv-a55",
                            "source": "Liverpool",
                            "price": "$8,499.00",
                            "extracted_price": 8499.0,
                        }
                    ]
                }
            # Initial query returned only external store + Tiendas filter listing Liverpool
            return {
                "filters": [
                    {
                        "type": "Tiendas",
                        "options": [
                            {"text": "Liverpool", "shoprs": "SHOPRS_LIVERPOOL"},
                            {"text": "Coppel", "shoprs": "SHOPRS_COPPEL"},
                        ],
                    }
                ],
                "shopping_results": [
                    {
                        "position": 1,
                        "title": "Samsung Galaxy A55 5G 256 GB Nuevo",
                        "product_id": "ext-a55",
                        "source": "Telcel Tienda en Línea",
                        "price": "$8,299.00",
                        "extracted_price": 8299.0,
                    }
                ],
            }

        def fetch_product_detail(self, endpoint_url: str, **kwargs):
            _ = (endpoint_url, kwargs)
            return {}

    strategy = PhoneSearchStrategy(search_service=TwoStepSearchService())
    outcome = strategy.search(
        PhonePreferences(
            brand="Samsung",
            model="Galaxy A55 5G",
            storage_gb=256,
            condition="nuevo",
        ),
        mode=SearchMode.EXACT_PRODUCT,
    )

    assert len(calls) == 2
    assert calls[1]["shoprs"] == "SHOPRS_LIVERPOOL"
    assert outcome.results[0].provider_tier == "preferred"
    assert outcome.results[0].provider_name == "Liverpool"
    assert outcome.results[1].provider_tier == "external"
    assert outcome.used_external_fallback is True
    assert outcome.preferred_results_count == 1
    assert outcome.external_results_count == 1

    # Full coordinator check confirming transparent external fallback notice in exact match
    def llm_handler(call: RecordedLLMCall):
        if call.response_schema is GeminiModeDetectionOutput:
            return GeminiModeDetectionOutput(
                detected_mode=SearchMode.EXACT_PRODUCT,
                confidence="high",
                clarification_message="Ok",
                extracted_preferences=GeminiExtractedPhonePreferences(
                    brand="Samsung",
                    model="Galaxy A55 5G",
                    storage_gb=256,
                    condition="nuevo",
                ),
            )
        return GeminiBranchOutput(
            assistant_message="Encontré opciones para el Samsung Galaxy A55 5G de 256 GB nuevo.",
            extracted_preferences=GeminiExtractedPhonePreferences(
                brand="Samsung",
                model="Galaxy A55 5G",
                storage_gb=256,
                condition="nuevo",
            ),
            user_has_no_more_preferences=True,
            is_asking_user=False,
            can_search_now=True,
            needs_more_info=False,
            needs_sufficiently_understood=True,
        )

    llm = FakeLLMService(llm_handler)
    coordinator = CoordinatorAgent(
        session_store=SessionStore(),
        classifier=ProductClassifier(llm_service=llm),
        router=ModuleRouter(
            modules=[
                PhonesModuleAgent(
                    llm_service=llm,
                    search_service=FakeShoppingSearchService(
                        lambda q, l: {
                            "shopping_results": [
                                {
                                    "position": 1,
                                    "title": "Samsung Galaxy A55 5G 256 GB Nuevo",
                                    "product_id": "ext-only",
                                    "source": "Telcel Tienda en Línea",
                                    "price": "$8,299.00",
                                    "extracted_price": 8299.0,
                                }
                            ]
                        }
                    ),
                )
            ]
        ),
        flow=ConversationFlow(llm_service=llm),
    )

    resp = coordinator.process_message(
        ChatRequest(message="Samsung Galaxy A55 5G 256 GB nuevo sin más preferencias")
    )
    assert resp.search_executed is True
    assert resp.used_external_fallback is True
    assert resp.preferred_results_count == 0
    assert resp.external_results_count == 1
    assert "tiendas externas" in resp.message.lower()
