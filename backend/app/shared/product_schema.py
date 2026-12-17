"""Category-agnostic normalized product representation contract."""

from typing import Any, Literal
from pydantic import BaseModel, Field

from app.shared.providers import ProviderTier

ProductCondition = Literal["new", "used", "refurbished", "unknown"]
LinkType = Literal["google_shopping", "direct_store", "unknown"]
AvailabilityStatus = Literal["found_in_google_shopping", "confirmed", "unknown"]
MatchType = Literal["exact", "partial", "none"]


class ProductItem(BaseModel):
    """Normalized product recommendation contract reusable across categories."""

    id: str = Field(..., min_length=1, description="Unique product offer identifier.")
    title: str = Field(..., min_length=1, description="Display title of the product.")
    commercial_name: str | None = Field(
        default=None,
        description="Clean normalized commercial product name without promotional clutter.",
    )
    category: str = Field(..., min_length=1, description="Product category slug.")
    brand: str | None = Field(default=None, description="Verified brand if present.")
    model: str | None = Field(default=None, description="Verified model if present.")
    variant: str | None = Field(default=None, description="Verified commercial variant.")
    storage_gb: int | None = Field(default=None, ge=1, description="Verified storage in GB.")
    color: str | None = Field(default=None, description="Verified color if explicitly stated.")

    price: float | None = Field(default=None, ge=0, description="Normalized numeric price.")
    original_price_text: str | None = Field(
        default=None,
        description="Original price text returned by the source.",
    )
    currency: str | None = Field(
        default=None,
        description="Currency code only when explicitly identifiable (e.g. MXN, USD).",
    )
    alternative_price: dict[str, Any] | None = Field(
        default=None,
        description="Optional alternative currency/price info from source.",
    )
    installment: dict[str, Any] | None = Field(
        default=None,
        description="Optional installment info from source.",
    )

    source: str | None = Field(default=None, description="Store or source label.")
    source_icon: str | None = Field(default=None, description="Store icon URL if provided.")
    multiple_sources: bool = Field(
        default=False,
        description="True when Google Shopping groups multiple sellers under one listing.",
    )
    provider_tier: ProviderTier = Field(
        default="unverified",
        description="Preferred, external, or unverified provider classification.",
    )
    provider_id: str | None = Field(default=None, description="Canonical preferred provider ID.")
    provider_name: str | None = Field(default=None, description="Resolved store or provider display name.")
    platform_name: str | None = Field(default=None, description="Marketplace platform name when distinct from seller.")
    seller_name: str | None = Field(default=None, description="Individual seller name when identifiable.")
    shipper_name: str | None = Field(default=None, description="Fulfillment/shipping entity when explicitly known.")

    url: str | None = Field(default=None, description="Primary product link.")
    link_type: LinkType = Field(
        default="unknown",
        description="Distinguishes Google Shopping listings from verified direct store URLs.",
    )
    google_shopping_url: str | None = Field(
        default=None,
        description="Original Google Shopping URL preserved when available.",
    )
    direct_store_url: str | None = Field(
        default=None,
        description="Verified direct merchant URL when obtained from enrichment.",
    )

    image_url: str | None = Field(default=None, description="Main product thumbnail URL.")
    additional_images: list[str] = Field(default_factory=list)

    rating: float | None = Field(default=None, ge=0, le=5)
    reviews: int | None = Field(default=None, ge=0)

    condition: ProductCondition = Field(default="unknown")
    condition_raw: str | None = Field(default=None)
    availability_status: AvailabilityStatus = Field(default="unknown")

    original_product_id: str | None = Field(default=None)
    original_position: int | None = Field(default=None, ge=1)

    is_suspicious_price: bool = Field(default=False)
    suspicious_price_reason: str | None = Field(default=None)
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    quality_flags: list[str] = Field(default_factory=list)

    verified_specs: list[str] = Field(
        default_factory=list,
        description="Specifications confirmed directly from product data (never from general filters).",
    )
    match_type: MatchType = Field(
        default="exact",
        description="Distinguishes exact matches from partial alternatives.",
    )
    matched_criteria: list[str] = Field(
        default_factory=list,
        description="Requested criteria verifiably satisfied by this offer.",
    )
    missing_criteria: list[str] = Field(
        default_factory=list,
        description="Requested criteria explicitly not matched or conflicting.",
    )
    unverified_criteria: list[str] = Field(
        default_factory=list,
        description="Requested criteria that could not be verified from listing data.",
    )
    justification: str | None = Field(
        default=None,
        description="Brief verifiable justification for why this product was selected.",
    )
    summary: str | None = Field(default=None, description="Short product summary.")
    technical_specs: dict[str, str] = Field(
        default_factory=dict,
        description="Structured verified technical specs (e.g., ram, storage, processor, display, camera, battery, os, connectivity).",
    )
    attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Category-specific key/value attributes.",
    )
