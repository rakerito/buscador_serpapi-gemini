"""Tests for ranking, variant differentiation, selective enrichment, and search pipeline."""

from app.core.search_service import SerpApiServiceError
from app.modules.phones.schemas import PhonePreferences
from app.modules.phones.search.normalizer import SerpApiPhoneNormalizer
from app.modules.phones.search.ranker import PhoneOfferRanker
from app.modules.phones.search.strategy import PhoneSearchStrategy
from app.modules.phones.search.validator import PhoneOfferValidator
from app.shared.response_schema import SearchMode
from tests.conftest import FakeShoppingSearchService


def test_exact_product_ranker_distinguishes_variants_and_generations() -> None:
    payload = {
        "shopping_results": [
            {
                "position": 1,
                "title": "Apple iPhone 15 Pro Max 256 GB",
                "product_id": "gen15",
                "source": "Elektra",
                "price": "$23,699.00",
                "extracted_price": 23699.0,
            },
            {
                "position": 2,
                "title": "Apple iPhone 16 Pro 256 GB",
                "product_id": "p16",
                "source": "XMKT Store",
                "price": "$25,999.00",
                "extracted_price": 25999.0,
            },
            {
                "position": 3,
                "title": "Apple iPhone 16 Pro Max 256 GB",
                "product_id": "pm16-256",
                "source": "Walmart México",
                "price": "$28,999.00",
                "extracted_price": 28999.0,
                "rating": 4.8,
                "reviews": 1200,
            },
            {
                "position": 4,
                "title": "Apple iPhone 16 Pro Max 512 GB",
                "product_id": "pm16-512",
                "source": "Liverpool",
                "price": "$32,999.00",
                "extracted_price": 32999.0,
            },
        ]
    }
    normalizer = SerpApiPhoneNormalizer()
    validator = PhoneOfferValidator()
    ranker = PhoneOfferRanker()

    candidates, _ = normalizer.normalize_search_response(payload)
    validated = validator.validate_and_deduplicate(candidates, PhonePreferences())

    selection = ranker.rank_and_select(
        candidates=validated,
        preferences=PhonePreferences(brand="Apple", model="iPhone 16 Pro Max", storage_gb=256),
        mode=SearchMode.EXACT_PRODUCT,
    )

    assert selection.exact_match_found is True
    assert len(selection.selected) == 1  # Only 1 exact 256 GB match; never pads with 512 GB or 15 Pro Max!
    assert selection.selected[0].product.original_product_id == "pm16-256"


def test_max_budget_never_recommends_above_ceiling_and_balances_priorities() -> None:
    payload = {
        "shopping_results": [
            {
                "position": 1,
                "title": "Teléfono Básico 64 GB",
                "product_id": "basic1",
                "price": "$2,499.00",
                "extracted_price": 2499.0,
                "rating": 3.8,
            },
            {
                "position": 2,
                "title": "Xiaomi Redmi Note 14 Pro 256 GB Cámara 200MP",
                "product_id": "redmi14p",
                "source": "Amazon México",
                "price": "$7,899.00",
                "extracted_price": 7899.0,
                "rating": 4.7,
                "reviews": 450,
            },
            {
                "position": 3,
                "title": "Samsung Galaxy S25 Ultra 256 GB",
                "product_id": "s25u",
                "source": "Samsung",
                "price": "$27,999.00",
                "extracted_price": 27999.0,
            },
        ]
    }
    normalizer = SerpApiPhoneNormalizer()
    validator = PhoneOfferValidator()
    ranker = PhoneOfferRanker()
    prefs = PhonePreferences(max_budget=8000, currency="MXN", priorities=["cámara"])

    candidates, _ = normalizer.normalize_search_response(payload)
    validated = validator.validate_and_deduplicate(candidates, prefs)
    selection = ranker.rank_and_select(
        candidates=validated,
        preferences=prefs,
        mode=SearchMode.MAX_BUDGET,
    )

    assert len(selection.selected) == 2
    assert all((c.product.price or 0) <= 8000 for c in selection.selected)
    # Better camera-aligned option ranks #1 over cheapest basic option.
    assert selection.selected[0].product.original_product_id == "redmi14p"

    # When all products exceed a tight ceiling, return 0 results honestly.
    tight_selection = ranker.rank_and_select(
        candidates=validated,
        preferences=PhonePreferences(max_budget=1500, currency="MXN"),
        mode=SearchMode.MAX_BUDGET,
    )
    assert tight_selection.selected == []
    assert tight_selection.all_exceed_budget is True


def test_feature_based_enforces_mandatory_requirements() -> None:
    payload = {
        "shopping_results": [
            {
                "position": 1,
                "title": "Moto G24 4G 128 GB",
                "product_id": "g24",
                "price": "$2,999.00",
                "extracted_price": 2999.0,
                "rating": 4.9,
            },
            {
                "position": 2,
                "title": "Samsung Galaxy A55 5G 256 GB AMOLED",
                "product_id": "a55",
                "source": "Mercado Libre",
                "price": "$7,499.00",
                "extracted_price": 7499.0,
                "rating": 4.6,
            },
        ]
    }
    normalizer = SerpApiPhoneNormalizer()
    validator = PhoneOfferValidator()
    ranker = PhoneOfferRanker()
    prefs = PhonePreferences(must_have_features=["5G", "256 GB"], use_cases=["gaming"])

    candidates, _ = normalizer.normalize_search_response(payload)
    validated = validator.validate_and_deduplicate(candidates, prefs)
    selection = ranker.rank_and_select(
        candidates=validated,
        preferences=prefs,
        mode=SearchMode.FEATURE_BASED,
    )

    assert len(selection.selected) == 1
    assert selection.selected[0].product.original_product_id == "a55"


def test_strategy_enriches_finalists_selectively_and_tolerates_enrichment_error() -> None:
    fake_search = FakeShoppingSearchService(
        search_handler=lambda q, loc: {
            "shopping_results": [
                {
                    "position": 1,
                    "title": "Samsung Galaxy S25 Ultra 256 GB",
                    "product_id": "s25u-256",
                    "product_link": "https://www.google.com/search?ibp=oshop&q=s25",
                    "serpapi_product_api": "https://serpapi.com/search.json?engine=google_shopping_product&product_id=s25u-256",
                    "multiple_sources": True,
                    "source": "mercadolibre.com.mx",
                    "price": "$26,999.00",
                    "extracted_price": 26999.0,
                }
            ]
        },
        detail_handler=lambda url: (_ for _ in ()).throw(
            SerpApiServiceError("Enrichment timeout")
        ),
    )

    strategy = PhoneSearchStrategy(search_service=fake_search)
    outcome = strategy.search(
        PhonePreferences(brand="Samsung", model="Galaxy S25 Ultra", storage_gb=256),
        mode=SearchMode.EXACT_PRODUCT,
    )

    assert len(fake_search.search_calls) == 1
    assert len(fake_search.detail_calls) == 1
    assert len(outcome.results) == 1
    assert outcome.results[0].link_type == "google_shopping"


def test_ranker_distinguishes_exact_vs_partial_color_and_honors_priority_order() -> None:
    payload = {
        "shopping_results": [
            # Cheaper & higher rated, but wrong color (Titanio Desierto) & multiple_sources
            {
                "position": 1,
                "title": "Apple iPhone 16 Pro Max 256GB Titanio Desierto Nuevo",
                "product_id": "desierto-1",
                "source": "Coppel",
                "multiple_sources": True,
                "price": "$25,999.00",
                "extracted_price": 25999.0,
                "rating": 5.0,
                "reviews": 5000,
            },
            # Unverified color (no color in title)
            {
                "position": 2,
                "title": "Apple iPhone 16 Pro Max 256GB Nuevo",
                "product_id": "unverified-1",
                "source": "Amazon MX",
                "price": "$27,500.00",
                "extracted_price": 27500.0,
            },
            # Exact match with swapped color words ("Blanco Titanio")
            {
                "position": 3,
                "title": "Apple iPhone 16 Pro Max Blanco Titanio 256 GB Nuevo",
                "product_id": "blanco-1",
                "source": "MacStore",
                "price": "$28,999.00",
                "extracted_price": 28999.0,
                "rating": 4.7,
                "reviews": 200,
            },
        ]
    }
    normalizer = SerpApiPhoneNormalizer()
    validator = PhoneOfferValidator()
    ranker = PhoneOfferRanker()

    candidates, _ = normalizer.normalize_search_response(payload)
    validated = validator.validate_and_deduplicate(candidates, PhonePreferences())

    # Exact match beats cheaper/higher-rated wrong-color and unverified-color offers!
    exact_sel = ranker.rank_and_select(
        candidates=validated,
        preferences=PhonePreferences(
            brand="Apple",
            model="iPhone 16 Pro Max",
            storage_gb=256,
            color="titanio blanco",
            condition="nuevo",
        ),
        mode=SearchMode.EXACT_PRODUCT,
    )
    assert exact_sel.match_status == "exact"
    assert len(exact_sel.selected) == 1
    assert exact_sel.selected[0].product.original_product_id == "blanco-1"
    assert exact_sel.selected[0].product.color == "Titanio Blanco"
    assert exact_sel.selected[0].product.match_type == "exact"

    # When only wrong-color & unverified-color exist and color is 'required',
    # wrong-color is excluded and unverified-color is returned strictly as 'partial'.
    no_exact_candidates = [c for c in validated if c.product.original_product_id != "blanco-1"]
    partial_sel = ranker.rank_and_select(
        candidates=no_exact_candidates,
        preferences=PhonePreferences(
            brand="Apple",
            model="iPhone 16 Pro Max",
            storage_gb=256,
            color="titanio blanco",
            condition="nuevo",
            constraint_levels={"color": "required", "condition": "required"},
        ),
        mode=SearchMode.EXACT_PRODUCT,
    )
    assert partial_sel.match_status == "partial"
    assert len(partial_sel.selected) == 1
    assert partial_sel.selected[0].product.original_product_id == "unverified-1"
    assert partial_sel.selected[0].product.match_type == "partial"
    assert len(partial_sel.selected[0].product.unverified_criteria) >= 1


def test_strategy_uses_shoprs_new_filter_when_initial_results_lack_new_condition() -> None:
    calls: list[dict[str, str | None]] = []

    class FilterAwareSearchService:
        is_configured = True

        def search_google_shopping(self, *, query: str, location: str | None = None, gl: str | None = None, hl: str | None = None, shoprs: str | None = None, **kwargs):
            _ = (location, gl, hl, kwargs)
            calls.append({"query": query, "shoprs": shoprs})
            if shoprs == "TOKEN_NUEVO":
                return {
                    "shopping_results": [
                        {
                            "position": 1,
                            "title": "Apple iPhone 16 Pro Max 256GB Titanio Blanco Nuevo",
                            "product_id": "new-1",
                            "source": "MacStore",
                            "price": "$28,999.00",
                            "extracted_price": 28999.0,
                        }
                    ]
                }
            return {
                "filters": [
                    {
                        "input_type": "link_with_icon",
                        "options": [{"text": "Nuevo", "shoprs": "TOKEN_NUEVO"}],
                    }
                ],
                "shopping_results": [
                    {
                        "position": 1,
                        "title": "Apple iPhone 16 Pro Max 256GB Titanio Blanco (Reacondicionado)",
                        "product_id": "refurb-1",
                        "second_hand_condition": "reacondicionado",
                        "source": "doto.com.mx",
                        "price": "$19,499.00",
                        "extracted_price": 19499.0,
                    }
                ],
            }

        def fetch_product_detail(self, endpoint_url: str, **kwargs):
            _ = (endpoint_url, kwargs)
            return {}

    strategy = PhoneSearchStrategy(search_service=FilterAwareSearchService())
    outcome = strategy.search(
        PhonePreferences(
            brand="Apple",
            model="iPhone 16 Pro Max",
            storage_gb=256,
            color="titanio blanco",
            condition="nuevo",
            constraint_levels={"condition": "required"},
        ),
        mode=SearchMode.EXACT_PRODUCT,
    )

    assert len(calls) == 2
    assert calls[1]["shoprs"] == "TOKEN_NUEVO"
    assert outcome.match_status == "exact"
    assert len(outcome.results) == 1
    assert outcome.results[0].condition == "new"

