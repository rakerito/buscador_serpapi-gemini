"""Centralized preferred provider registry and strict offer-source classification."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

ProviderTier = Literal["preferred", "external", "unverified"]


def _normalize_provider_text(text: str) -> str:
    """Lowercase, strip accents, and normalize separators for safe token matching."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_like = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.]+", " ", ascii_like)).strip()


class ProviderConfig(BaseModel):
    """Configuration entry for a single preferred commercial provider."""

    id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    priority_rank: int = Field(..., ge=1)
    enabled: bool = Field(default=True)
    is_marketplace: bool = Field(default=False)
    aliases: tuple[str, ...] = Field(default_factory=tuple)
    domains: tuple[str, ...] = Field(default_factory=tuple)


# Single centralized source of truth for the 18 preferred providers.
# Providers can be added, edited, reordered, or disabled here without touching search or ranking logic.
DEFAULT_PREFERRED_PROVIDERS: tuple[ProviderConfig, ...] = (
    ProviderConfig(
        id="pch_connect",
        display_name="PCH Connect",
        priority_rank=1,
        aliases=("pch connect", "pch mayoreo", "pchmayoreo", "pch"),
        domains=("pchconnect.mx", "pchmayoreo.com", "pch.com.mx"),
    ),
    ProviderConfig(
        id="exel_del_norte",
        display_name="Exel del Norte",
        priority_rank=2,
        aliases=("exel del norte", "exel", "exel norte"),
        domains=("exel.com.mx", "exeldelnorte.com"),
    ),
    ProviderConfig(
        id="amazon",
        display_name="Amazon",
        priority_rank=3,
        is_marketplace=True,
        aliases=("amazon", "amazon mx", "amazon mexico", "amazon.com.mx", "amazon.com"),
        domains=("amazon.com.mx", "amazon.com"),
    ),
    ProviderConfig(
        id="mercado_libre",
        display_name="Mercado Libre",
        priority_rank=4,
        is_marketplace=True,
        aliases=(
            "mercado libre",
            "mercadolibre",
            "mercado libre mexico",
            "mercadolibre.com.mx",
        ),
        domains=("mercadolibre.com.mx", "mercadolibre.com"),
    ),
    ProviderConfig(
        id="cyberpuerta",
        display_name="Cyberpuerta",
        priority_rank=5,
        aliases=("cyberpuerta", "cyberpuerta.mx"),
        domains=("cyberpuerta.mx",),
    ),
    ProviderConfig(
        id="abasteo",
        display_name="Abasteo",
        priority_rank=6,
        aliases=("abasteo", "abasteo.mx"),
        domains=("abasteo.mx",),
    ),
    ProviderConfig(
        id="walmart",
        display_name="Walmart",
        priority_rank=7,
        aliases=("walmart", "walmart mexico", "walmart mx", "walmart.com.mx"),
        domains=("walmart.com.mx",),
    ),
    ProviderConfig(
        id="bodega_aurrera",
        display_name="Bodega Aurrera",
        priority_rank=8,
        aliases=("bodega aurrera", "bodega aurrera mexico", "aurrera", "bodegaaurrera"),
        domains=("bodegaaurrera.com.mx", "despensa.bodegaaurrera.com.mx"),
    ),
    ProviderConfig(
        id="elektra",
        display_name="Elektra",
        priority_rank=9,
        aliases=("elektra", "elektra mexico", "elektra.mx", "tienda elektra"),
        domains=("elektra.mx", "elektra.com.mx"),
    ),
    ProviderConfig(
        id="liverpool",
        display_name="Liverpool",
        priority_rank=10,
        aliases=("liverpool", "liverpool mexico", "liverpool.com.mx"),
        domains=("liverpool.com.mx",),
    ),
    ProviderConfig(
        id="sanborns",
        display_name="Sanborns",
        priority_rank=11,
        aliases=("sanborns", "sanborns.com.mx"),
        domains=("sanborns.com.mx",),
    ),
    ProviderConfig(
        id="sears",
        display_name="Sears",
        priority_rank=12,
        aliases=("sears", "sears mexico", "sears.com.mx"),
        domains=("sears.com.mx",),
    ),
    ProviderConfig(
        id="sams_club",
        display_name="Sam's Club",
        priority_rank=13,
        aliases=("sams club", "sam s club", "sams", "sam s"),
        domains=("sams.com.mx",),
    ),
    ProviderConfig(
        id="palacio_de_hierro",
        display_name="El Palacio de Hierro",
        priority_rank=14,
        aliases=("el palacio de hierro", "palacio de hierro"),
        domains=("elpalaciodehierro.com",),
    ),
    ProviderConfig(
        id="intercompras",
        display_name="Intercompras",
        priority_rank=15,
        aliases=("intercompras", "intercompras.com"),
        domains=("intercompras.com",),
    ),
    ProviderConfig(
        id="pcel",
        display_name="PCel",
        priority_rank=16,
        aliases=("pcel", "pcel.com"),
        domains=("pcel.com",),
    ),
    ProviderConfig(
        id="mipc",
        display_name="MiPC",
        priority_rank=17,
        aliases=("mipc", "mi pc", "mipc comunicaciones", "mipc.com.mx"),
        domains=("mipc.com.mx",),
    ),
    ProviderConfig(
        id="rematech",
        display_name="Rematech",
        priority_rank=18,
        aliases=("rematech", "rematech.mx"),
        domains=("rematech.mx",),
    ),
)

_KNOWN_EXTERNAL_MARKETPLACES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("eBay", ("ebay", "ebay.com")),
    ("AliExpress", ("aliexpress", "aliexpress.com")),
    ("Temu", ("temu", "temu.com")),
    ("Linio", ("linio", "linio.com.mx")),
)

_UNVERIFIED_SOURCE_LABELS: frozenset[str] = frozenset(
    {
        "",
        "desconocido",
        "tienda desconocida",
        "unknown",
        "varios vendedores",
        "multiples vendedores",
        "multiples tiendas",
        "multiple stores",
    }
)


@dataclass(frozen=True)
class ProviderClassification:
    """Verified classification of an offer's store, marketplace platform, and seller."""

    provider_tier: ProviderTier
    provider_id: str | None = None
    provider_name: str | None = None
    platform_name: str | None = None
    seller_name: str | None = None
    shipper_name: str | None = None
    is_marketplace: bool = False
    priority_rank: int | None = None


class ProviderClassifier:
    """Classifies offers using ONLY verifiable source, store domain, and seller metadata."""

    def __init__(
        self,
        providers: tuple[ProviderConfig, ...] = DEFAULT_PREFERRED_PROVIDERS,
    ) -> None:
        self._providers = tuple(p for p in providers if p.enabled)

    @property
    def preferred_providers(self) -> tuple[ProviderConfig, ...]:
        """Return currently enabled preferred providers."""
        return self._providers

    def classify(
        self,
        *,
        source: str | None = None,
        direct_store_url: str | None = None,
        seller_name: str | None = None,
        shipper_name: str | None = None,
    ) -> ProviderClassification:
        """Identify preferred vs external vs unverified provider without reading product titles."""
        clean_source = source.strip() if isinstance(source, str) and source.strip() else None
        clean_seller = (
            seller_name.strip() if isinstance(seller_name, str) and seller_name.strip() else None
        )
        clean_shipper = (
            shipper_name.strip() if isinstance(shipper_name, str) and shipper_name.strip() else None
        )
        url_host = self._extract_host(direct_store_url)

        parsed_platform, parsed_seller = self._split_marketplace_source(clean_source)
        effective_seller = clean_seller or parsed_seller

        # 1. Try matching a direct verified store URL host first (never Google Shopping URLs).
        if url_host and "google." not in url_host:
            matched_by_domain = self._match_by_domain(url_host)
            if matched_by_domain is not None:
                return self._build_preferred_result(
                    provider=matched_by_domain,
                    seller_name=effective_seller,
                    shipper_name=clean_shipper,
                )

        # 2. Check source string (or parsed platform prefix like 'Amazon MX - Vendedor').
        if clean_source:
            norm_source = _normalize_provider_text(clean_source)
            if norm_source in _UNVERIFIED_SOURCE_LABELS:
                return ProviderClassification(
                    provider_tier="unverified",
                    provider_name="Proveedor no verificado",
                    seller_name=effective_seller,
                    shipper_name=clean_shipper,
                )

            candidate_text = parsed_platform or clean_source
            matched_by_name = self._match_by_name_or_domain(candidate_text)
            if matched_by_name is not None:
                return self._build_preferred_result(
                    provider=matched_by_name,
                    seller_name=effective_seller,
                    shipper_name=clean_shipper,
                )

            # Check known external marketplaces (e.g. 'eBay - buyerspy')
            ext_platform = self._match_external_marketplace(candidate_text)
            if ext_platform is not None:
                return ProviderClassification(
                    provider_tier="external",
                    provider_name=ext_platform,
                    platform_name=ext_platform,
                    seller_name=effective_seller,
                    shipper_name=clean_shipper,
                    is_marketplace=True,
                )

            # Identifiable non-preferred external store
            return ProviderClassification(
                provider_tier="external",
                provider_name=clean_source,
                platform_name=parsed_platform,
                seller_name=effective_seller,
                shipper_name=clean_shipper,
                is_marketplace=bool(parsed_platform),
            )

        # 3. Direct non-Google URL from an external store when `source` was omitted
        if url_host and "google." not in url_host:
            return ProviderClassification(
                provider_tier="external",
                provider_name=url_host,
                seller_name=effective_seller,
                shipper_name=clean_shipper,
            )

        return ProviderClassification(
            provider_tier="unverified",
            provider_name="Proveedor no verificado",
            seller_name=effective_seller,
            shipper_name=clean_shipper,
        )

    def match_filter_label(self, filter_label: str) -> ProviderConfig | None:
        """Identify if a Google Shopping 'Tiendas' filter option matches an enabled preferred provider."""
        return self._match_by_name_or_domain(filter_label)

    def _build_preferred_result(
        self,
        *,
        provider: ProviderConfig,
        seller_name: str | None,
        shipper_name: str | None,
    ) -> ProviderClassification:
        if provider.is_marketplace:
            # Keep marketplace platform distinct from third-party seller on that platform.
            distinct_seller = (
                seller_name
                if seller_name
                and _normalize_provider_text(seller_name)
                != _normalize_provider_text(provider.display_name)
                else None
            )
            return ProviderClassification(
                provider_tier="preferred",
                provider_id=provider.id,
                provider_name=provider.display_name,
                platform_name=provider.display_name,
                seller_name=distinct_seller,
                shipper_name=shipper_name,
                is_marketplace=True,
                priority_rank=provider.priority_rank,
            )
        return ProviderClassification(
            provider_tier="preferred",
            provider_id=provider.id,
            provider_name=provider.display_name,
            platform_name=None,
            seller_name=seller_name or provider.display_name,
            shipper_name=shipper_name,
            is_marketplace=False,
            priority_rank=provider.priority_rank,
        )

    def _match_by_domain(self, host: str) -> ProviderConfig | None:
        clean_host = host.lower().removeprefix("www.")
        for provider in self._providers:
            for domain in provider.domains:
                d = domain.lower()
                if clean_host == d or clean_host.endswith(f".{d}"):
                    return provider
        return None

    def _match_by_name_or_domain(self, raw_text: str) -> ProviderConfig | None:
        norm = _normalize_provider_text(raw_text)
        if not norm:
            return None

        # Exact domain match inside source string (e.g. 'mercadolibre.com.mx')
        for provider in self._providers:
            for domain in provider.domains:
                d = domain.lower()
                if norm == d or norm.endswith(f".{d}") or f" {d} " in f" {norm} ":
                    return provider

        # Token-safe alias matching (longest alias first to avoid ambiguity)
        candidates: list[tuple[int, ProviderConfig]] = []
        padded = f" {norm} "
        for provider in self._providers:
            for alias in provider.aliases:
                norm_alias = _normalize_provider_text(alias)
                if not norm_alias:
                    continue
                if norm == norm_alias or f" {norm_alias} " in padded:
                    candidates.append((len(norm_alias), provider))

        if candidates:
            candidates.sort(key=lambda pair: pair[0], reverse=True)
            return candidates[0][1]
        return None

    @staticmethod
    def _split_marketplace_source(source: str | None) -> tuple[str | None, str | None]:
        """Split 'Platform - IndividualSeller' labels emitted by Google Shopping."""
        if not source or " - " not in source:
            return None, None
        left, right = source.split(" - ", 1)
        left_clean = left.strip()
        right_clean = right.strip()
        if not left_clean or not right_clean:
            return None, None
        return left_clean, right_clean

    @staticmethod
    def _match_external_marketplace(raw_text: str) -> str | None:
        norm = _normalize_provider_text(raw_text)
        padded = f" {norm} "
        for label, aliases in _KNOWN_EXTERNAL_MARKETPLACES:
            for alias in aliases:
                if norm == alias or f" {alias} " in padded:
                    return label
        return None

    @staticmethod
    def _extract_host(url: str | None) -> str | None:
        if not url or not isinstance(url, str):
            return None
        parsed = urlparse(url.strip())
        return parsed.netloc.lower() if parsed.netloc else None
