"""Tests for SerpAPI Google Shopping normalization and offer validation."""

from app.modules.phones.schemas import PhonePreferences
from app.modules.phones.search.normalizer import SerpApiPhoneNormalizer
from app.modules.phones.search.validator import PhoneOfferValidator


def _sample_real_like_payload() -> dict:
    return {
        "filters": [
            {
                "type": "Capacidad de almacenamiento",
                "options": [{"text": "256 GB"}, {"text": "512 GB"}],
            },
            {
                "type": "Tiendas",
                "options": [{"text": "Mercado Libre"}, {"text": "Walmart México"}],
            },
        ],
        "shopping_results": [
            {
                "position": 1,
                "title": "Apple iPhone 16 Pro Max (256 GB)",
                "product_id": "10276627783348288995",
                "product_link": "https://www.google.com/search?ibp=oshop&q=iPhone+16+Pro+Max",
                "serpapi_product_api": "https://serpapi.com/search.json?engine=google_shopping_product&product_id=10276627783348288995",
                "source": "Walmart México",
                "source_icon": "https://serpapi.com/images/walmart.png",
                "multiple_sources": False,
                "price": "$24,199.00 ahora",
                "extracted_price": 24199.0,
                "installment": {"price": "$2,016.58/mes", "extracted_price": 2016.58, "period": 12},
                "rating": 4.6,
                "reviews": 60000,
                "thumbnail": "https://encrypted-tbn0.gstatic.com/img1.jpg",
                "thumbnails": ["https://encrypted-tbn0.gstatic.com/img1.jpg", "https://encrypted-tbn0.gstatic.com/img2.jpg"],
            },
            # Duplicate of position 1 (same product_id, storage, seller, price)
            {
                "position": 2,
                "title": "Apple iPhone 16 Pro Max (256 GB)",
                "product_id": "10276627783348288995",
                "product_link": "https://www.google.com/search?ibp=oshop&q=iPhone+16+Pro+Max",
                "source": "Walmart México",
                "price": "$24,199.00 ahora",
                "extracted_price": 24199.0,
            },
            # Used + multiple_sources grouped listing
            {
                "position": 3,
                "title": "Apple iPhone 16 Pro Max (512 Gb) - Titanio Natural (Usado)",
                "product_id": "3438857720344219674",
                "product_link": "https://www.google.com/search?ibp=oshop&q=iPhone+16+Pro+Max+512",
                "source": "mercadolibre.com.mx",
                "multiple_sources": True,
                "second_hand_condition": "de segunda mano",
                "price": "$23,000.00",
                "extracted_price": 23000.0,
            },
            # Suspicious extreme price
            {
                "position": 4,
                "title": "Apple iPhone 16 Pro Max 256 GB",
                "product_id": "9999999999",
                "product_link": "https://www.google.com/search?ibp=oshop&q=outlier",
                "source": "Tienda Rara",
                "price": "MXN 299,887.50",
                "extracted_price": 299887.50,
            },
            # Accessory mixed in shopping results
            {
                "position": 5,
                "title": "For iPhone 16 pro max case anti-Spy tempered glass phone cover",
                "product_id": "295520219209426905",
                "source": "eBay - buyerspy",
                "price": "$309.08",
                "extracted_price": 309.08,
                "alternative_price": {"price": "USD 15", "extracted_price": 15, "currency": "USD"},
            },
            # Missing price & missing image & price mismatch item
            {
                "position": 6,
                "title": "Apple iPhone 16 Pro Max 1 TB",
                "product_id": "777777",
                "price": "$25,000.00",
                "extracted_price": 250.0,
            },
            {
                "position": 7,
                "title": "Apple iPhone 16 Pro Max",
                "product_id": "888888",
            },
        ],
    }


def test_normalizer_preserves_raw_data_separates_filters_and_handles_missing_fields() -> None:
    normalizer = SerpApiPhoneNormalizer()
    candidates, filters = normalizer.normalize_search_response(_sample_real_like_payload())

    assert len(candidates) == 7
    assert len(filters) == 2
    assert filters[0].filter_type == "Capacidad de almacenamiento"
    # Filter options (e.g. 512 GB) must NEVER be copied onto items without storage in title.
    no_storage_item = candidates[6].product
    assert no_storage_item.storage_gb is None
    assert no_storage_item.image_url is None
    assert no_storage_item.rating is None
    assert no_storage_item.price is None
    assert no_storage_item.condition == "unknown"  # Never inferred as new!

    first = candidates[0]
    assert first.raw_data["position"] == 1
    assert first.product.brand == "Apple"
    assert first.product.storage_gb == 256
    assert first.product.link_type == "google_shopping"
    assert first.product.direct_store_url is None
    assert first.product.rating == 4.6
    assert first.product.reviews == 60000
    assert len(first.product.additional_images) == 1

    used = candidates[2].product
    assert used.condition == "used"
    assert used.condition_raw == "de segunda mano"
    assert used.multiple_sources is True
    assert "multiple_sources_grouped" in used.quality_flags

    mismatch = candidates[5]
    assert mismatch.price_text_mismatch is True
    assert "price_text_mismatch" in mismatch.product.quality_flags


def test_validator_excludes_accessories_deduplicates_and_flags_suspicious_prices() -> None:
    normalizer = SerpApiPhoneNormalizer()
    validator = PhoneOfferValidator()
    candidates, _ = normalizer.normalize_search_response(_sample_real_like_payload())

    validated = validator.validate_and_deduplicate(candidates, PhonePreferences())
    titles = [c.product.title for c in validated]

    # Accessory excluded
    assert not any("case" in t.lower() for t in titles)
    # Duplicate position 2 collapsed
    assert titles.count("Apple iPhone 16 Pro Max (256 GB)") == 1
    # Suspicious prices flagged
    outlier = next(c for c in validated if c.product.original_product_id == "9999999999")
    assert outlier.product.is_suspicious_price is True
    mismatch = next(c for c in validated if c.product.original_product_id == "777777")
    assert mismatch.product.is_suspicious_price is True
    missing_price = next(c for c in validated if c.product.original_product_id == "888888")
    assert missing_price.product.is_suspicious_price is True

    # Condition filter respects explicit 'nuevo' preference
    only_new = validator.validate_and_deduplicate(
        candidates, PhonePreferences(condition="nuevo")
    )
    assert all(c.product.condition != "used" for c in only_new)

