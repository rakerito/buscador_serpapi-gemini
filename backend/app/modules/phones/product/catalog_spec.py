"""Declarative attribute specification for smartphone products (Stage 1)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PhoneCatalogSpec:
    """Describes relevant smartphone attributes without storing mock inventory."""

    category: str = "phones"
    supported_attributes: tuple[str, ...] = (
        "brand",
        "model",
        "budget",
        "storage_gb",
        "ram_gb",
        "camera_priority",
        "battery_priority",
        "usage_profile",
    )

