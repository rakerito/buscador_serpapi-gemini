"""Normalization layer separating raw SerpAPI Google Shopping payloads from MXcomp models."""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from app.shared.product_schema import (
    AvailabilityStatus,
    LinkType,
    ProductCondition,
    ProductItem,
)
from app.shared.providers import ProviderClassifier

_KNOWN_BRANDS: tuple[str, ...] = (
    "Apple",
    "Samsung",
    "Xiaomi",
    "Redmi",
    "POCO",
    "Motorola",
    "Google",
    "Honor",
    "OPPO",
    "Realme",
    "OnePlus",
    "Huawei",
    "Nothing",
    "Vivo",
    "Sony",
    "ZTE",
    "Infinix",
    "Tecno",
)

# Canonical commercial color expressions (matched token-wise or phrase-wise without inventing).
_KNOWN_COLOR_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Titanio Blanco", ("titanio blanco", "blanco titanio", "white titanium")),
    ("Titanio Negro", ("titanio negro", "negro titanio", "black titanium")),
    ("Titanio Natural", ("titanio natural", "natural titanium")),
    ("Titanio Desierto", ("titanio desierto", "titanio del desierto", "desert titanium")),
    ("Titanio Azul", ("titanio azul", "azul titanio", "blue titanium")),
    ("Titanio Gris", ("titanio gris", "gris titanio", "gray titanium", "grey titanium")),
    ("Azul Ultramar", ("azul ultramar", "ultramarine")),
    ("Negro", ("negro", "black", "medianoche", "midnight", "obsidian", "obsidiana", "grafito", "graphite")),
    ("Blanco", ("blanco", "white", "estelar", "starlight", "perla", "pearl")),
    ("Azul", ("azul", "blue", "celeste", "navy")),
    ("Verde", ("verde", "green", "menta", "mint", "oliva", "salvia")),
    ("Rosa", ("rosa", "pink", "rose")),
    ("Morado", ("morado", "purple", "violeta", "violet", "lavanda", "lila")),
    ("Dorado", ("dorado", "gold", "oro")),
    ("Plata", ("plata", "silver", "plateado")),
    ("Gris", ("gris", "gray", "grey")),
    ("Rojo", ("rojo", "red")),
    ("Naranja", ("naranja", "orange")),
    ("Amarillo", ("amarillo", "yellow")),
    ("Beige", ("beige", "crema", "arena")),
)

_STORAGE_PATTERN = re.compile(
    r"\b(32|64|128|256|512)\s*g(?:b)?\b(?!\s*(?:de\s*)?ram\b)|\b(1|2)\s*t(?:b)?\b",
    re.IGNORECASE,
)
_SLASH_MEM_STORAGE_PATTERN = re.compile(
    r"\b(4|6|8|12|16|24)\s*(?:gb)?\s*[+/]\s*(64|128|256|512)\s*g(?:b)?\b",
    re.IGNORECASE,
)
_RAM_PATTERN = re.compile(
    r"\b(4|6|8|12|16|24)\s*gb\s*(?:de\s*)?ram\b",
    re.IGNORECASE,
)
_PRICE_NUMBER_PATTERN = re.compile(r"(\d[\d,\s]*(?:\.\d+)?)")
_PROMO_NOISE_PHRASES: tuple[str, ...] = (
    r"\benv[ií]o\s+gratis\b",
    r"\bmeses\s+sin\s+intereses\b",
    r"\bmsi\b",
    r"\bcon\s+env[ií]o\b",
    r"\bgarant[ií]a(?:\s+de\s+\d+\s*(?:a[nñ]os?|mes(?:es)?))?\b",
    r"\bopen\s*box\b",
    r"\bcaja\s+(?:abierta|sellada)\b",
    r"\breacondicionado\b",
    r"\brefurbished\b",
    r"\brenewed\b",
    r"\bseminuevo\b",
    r"\bsegunda\s+mano\b",
    r"\busado\b",
    r"\bsellado\b",
    r"\bnuevo\b",
    r"\boriginal\b",
    r"\bdesbloqueado\b",
    r"\bliberado\b",
    r"\bdual\s+sim\b",
    r"\be-?sim\b",
    r"\bversi[oó]n\s+global\b",
    r"\brom\s+global\b",
    r"\btelcel\b",
    r"\bmovistar\b",
    r"\bat&t\b",
    r"\baltan\b",
    r"\bgrado\s+[abc]\+?\b",
    r"\bsmartphone\b",
    r"\btel[eé]fono\s+celular\b",
    r"\bcelular\b",
    r"\btel[eé]fono\b",
    r"\bamoled\b",
    r"\boled\b",
    r"\bpoled\b",
)


def normalize_text(text: str) -> str:
    """Lowercase text and strip diacritics for consistent comparisons."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


@dataclass
class FilterOptionGroup:
    """Structured Google Shopping filter metadata (never mixed with product specs)."""

    filter_type: str
    options: list[str] = field(default_factory=list)
    option_shoprs: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.filter_type, "options": list(self.options)}


@dataclass
class NormalizedPhoneCandidate:
    """Internal candidate holding normalized ProductItem alongside raw SerpAPI audit data."""

    product: ProductItem
    raw_data: dict[str, Any]
    serpapi_product_api: str | None = None
    serpapi_immersive_product_api: str | None = None
    is_accessory: bool = False
    price_text_mismatch: bool = False
    provider_priority_rank: int | None = None


class SerpApiPhoneNormalizer:
    """Converts raw SerpAPI Google Shopping responses into clean MXcomp models."""

    def __init__(self, provider_classifier: ProviderClassifier | None = None) -> None:
        self._provider_classifier = provider_classifier or ProviderClassifier()

    def normalize_search_response(
        self,
        payload: dict[str, Any],
    ) -> tuple[list[NormalizedPhoneCandidate], list[FilterOptionGroup]]:
        """Normalize `shopping_results` and `filters` separately without data loss."""
        raw_results = payload.get("shopping_results") or []
        candidates: list[NormalizedPhoneCandidate] = []
        for idx, raw_item in enumerate(raw_results):
            if not isinstance(raw_item, dict):
                continue
            candidate = self.normalize_item(raw_item, fallback_position=idx + 1)
            if candidate is not None:
                candidates.append(candidate)

        filters = self.normalize_filters(payload.get("filters") or [])
        return candidates, filters

    def normalize_item(
        self,
        raw_item: dict[str, Any],
        *,
        fallback_position: int = 1,
    ) -> NormalizedPhoneCandidate | None:
        """Transform a single SerpAPI shopping result into NormalizedPhoneCandidate."""
        title = str(raw_item.get("title") or "").strip()
        if not title:
            return None

        position_raw = raw_item.get("position")
        position = position_raw if isinstance(position_raw, int) and position_raw >= 1 else fallback_position
        product_id = str(raw_item.get("product_id") or "").strip() or None

        original_price_text = (
            str(raw_item["price"]).strip() if raw_item.get("price") is not None else None
        )
        numeric_price, currency, price_mismatch = self._parse_price_fields(
            price_text=original_price_text,
            extracted_price=raw_item.get("extracted_price"),
        )

        extra_parts: list[str] = []
        raw_extensions = raw_item.get("extensions")
        if isinstance(raw_extensions, list):
            extra_parts.extend(
                str(ext).strip() for ext in raw_extensions if isinstance(ext, str) and ext.strip()
            )
        for text_key in ("snippet", "description", "tag", "badge"):
            val = raw_item.get(text_key)
            if isinstance(val, str) and val.strip():
                extra_parts.append(val.strip())
        enriched_context = " · ".join([title, *extra_parts])

        brand = self._extract_brand(enriched_context)
        storage_gb = self._extract_storage_gb(title) or self._extract_storage_gb(enriched_context)
        color = self._extract_color(title) or self._extract_color(enriched_context)
        variant = self._extract_variant(title=enriched_context, storage_gb=storage_gb)
        model = self._extract_model(title=title, brand=brand)
        commercial_name = self.clean_commercial_name(title=title, brand=brand)

        condition, condition_raw = self._extract_condition(
            second_hand_condition=raw_item.get("second_hand_condition")
            or raw_item.get("tag")
            or raw_item.get("badge"),
            title=enriched_context,
        )

        product_link = (
            str(raw_item["product_link"]).strip()
            if raw_item.get("product_link")
            else None
        )
        link_type = self._classify_link_type(product_link)
        google_shopping_url = product_link if link_type == "google_shopping" else None

        thumbnail = (
            str(raw_item["thumbnail"]).strip()
            if raw_item.get("thumbnail")
            else None
        )
        raw_thumbs = raw_item.get("thumbnails")
        additional_images = (
            [str(u).strip() for u in raw_thumbs if isinstance(u, str) and u.strip() and u != thumbnail]
            if isinstance(raw_thumbs, list)
            else []
        )

        source = str(raw_item["source"]).strip() if raw_item.get("source") else None
        source_icon = (
            str(raw_item["source_icon"]).strip()
            if raw_item.get("source_icon")
            else None
        )
        multiple_sources = bool(raw_item.get("multiple_sources", False))

        raw_seller = (
            str(raw_item.get("seller") or raw_item.get("merchant") or "").strip() or None
        )
        raw_shipper = (
            str(raw_item["shipped_by"]).strip()
            if isinstance(raw_item.get("shipped_by"), str) and raw_item.get("shipped_by").strip()
            else None
        )
        provider_info = self._provider_classifier.classify(
            source=source,
            direct_store_url=None,
            seller_name=raw_seller,
            shipper_name=raw_shipper,
        )

        rating = self._parse_rating(raw_item.get("rating"))
        reviews = self._parse_reviews(raw_item.get("reviews"))

        technical_specs = self.extract_technical_specs(
            text=enriched_context,
            storage_gb=storage_gb,
            color=color,
        )
        verified_specs = self._extract_verified_specs(
            title=enriched_context,
            storage_gb=storage_gb,
            color=color,
        )
        quality_flags: list[str] = []
        if multiple_sources:
            quality_flags.append("multiple_sources_grouped")
        if price_mismatch:
            quality_flags.append("price_text_mismatch")
        if numeric_price is None:
            quality_flags.append("missing_numeric_price")
        if source is None:
            quality_flags.append("unknown_seller")

        availability: AvailabilityStatus = (
            "found_in_google_shopping" if product_link else "unknown"
        )

        offer_id = (
            f"{product_id}-{position}"
            if product_id
            else f"pos-{position}-{abs(hash(title)) % 100000}"
        )

        product = ProductItem(
            id=offer_id,
            title=title,
            commercial_name=commercial_name,
            category="phones",
            brand=brand,
            model=model,
            variant=variant,
            storage_gb=storage_gb,
            color=color,
            price=numeric_price,
            original_price_text=original_price_text,
            currency=currency,
            alternative_price=(
                dict(raw_item["alternative_price"])
                if isinstance(raw_item.get("alternative_price"), dict)
                else None
            ),
            installment=(
                dict(raw_item["installment"])
                if isinstance(raw_item.get("installment"), dict)
                else None
            ),
            source=source,
            source_icon=source_icon,
            multiple_sources=multiple_sources,
            provider_tier=provider_info.provider_tier,
            provider_id=provider_info.provider_id,
            provider_name=provider_info.provider_name,
            platform_name=provider_info.platform_name,
            seller_name=provider_info.seller_name,
            shipper_name=provider_info.shipper_name,
            url=product_link,
            link_type=link_type,
            google_shopping_url=google_shopping_url,
            direct_store_url=None,
            image_url=thumbnail,
            additional_images=additional_images[:4],
            rating=rating,
            reviews=reviews,
            condition=condition,
            condition_raw=condition_raw,
            availability_status=availability,
            original_product_id=product_id,
            original_position=position,
            quality_flags=quality_flags,
            verified_specs=verified_specs,
            technical_specs=technical_specs,
            attributes={
                "source": source,
                "multiple_sources": multiple_sources,
                "color": color,
                "has_enrichment_endpoint": bool(
                    raw_item.get("serpapi_product_api")
                    or raw_item.get("serpapi_immersive_product_api")
                ),
            },
        )

        return NormalizedPhoneCandidate(
            product=product,
            raw_data=dict(raw_item),
            serpapi_product_api=(
                str(raw_item["serpapi_product_api"]).strip()
                if raw_item.get("serpapi_product_api")
                else None
            ),
            serpapi_immersive_product_api=(
                str(raw_item["serpapi_immersive_product_api"]).strip()
                if raw_item.get("serpapi_immersive_product_api")
                else None
            ),
            price_text_mismatch=price_mismatch,
            provider_priority_rank=provider_info.priority_rank,
        )

    def normalize_filters(self, raw_filters: list[Any]) -> list[FilterOptionGroup]:
        """Extract informative filter facets (and shoprs tokens) without attributing to items."""
        groups: list[FilterOptionGroup] = []
        for entry in raw_filters:
            if not isinstance(entry, dict):
                continue
            raw_type = entry.get("type")
            filter_type = (
                raw_type.strip()
                if isinstance(raw_type, str) and raw_type.strip()
                else "Opciones rápidas"
            )
            raw_options = entry.get("options") or []
            option_labels: list[str] = []
            option_shoprs: dict[str, str] = {}
            for opt in raw_options:
                if not isinstance(opt, dict):
                    continue
                text = opt.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                label = text.strip()
                option_labels.append(label)
                shoprs_val = opt.get("shoprs")
                if isinstance(shoprs_val, str) and shoprs_val.strip():
                    option_shoprs[normalize_text(label)] = shoprs_val.strip()
            if option_labels:
                groups.append(
                    FilterOptionGroup(
                        filter_type=filter_type,
                        options=option_labels[:8],
                        option_shoprs=option_shoprs,
                    )
                )
        return groups

    @staticmethod
    def extract_color(text: str) -> str | None:
        """Public helper to detect an explicitly stated color in a title or spec string."""
        return SerpApiPhoneNormalizer._extract_color(text)

    @staticmethod
    def _extract_color(title: str) -> str | None:
        norm = f" {re.sub(r'[^a-z0-9]+', ' ', normalize_text(title))} "
        for canonical, aliases in _KNOWN_COLOR_PATTERNS:
            for alias in aliases:
                if f" {alias} " in norm:
                    return canonical
        return None

    @staticmethod
    def _parse_price_fields(
        *,
        price_text: str | None,
        extracted_price: Any,
    ) -> tuple[float | None, str | None, bool]:
        currency: str | None = None
        parsed_from_text: float | None = None

        if price_text:
            upper_text = price_text.upper()
            if "MXN" in upper_text:
                currency = "MXN"
            elif "USD" in upper_text or "US$" in upper_text:
                currency = "USD"
            elif "EUR" in upper_text or "€" in price_text:
                currency = "EUR"

            match = _PRICE_NUMBER_PATTERN.search(price_text)
            if match:
                raw_num = match.group(1).replace(",", "").replace(" ", "")
                try:
                    val = float(raw_num)
                    if val > 0:
                        parsed_from_text = val
                except ValueError:
                    parsed_from_text = None

        extracted_num: float | None = None
        if isinstance(extracted_price, (int, float)) and not isinstance(extracted_price, bool):
            if float(extracted_price) > 0:
                extracted_num = float(extracted_price)

        mismatch = False
        if extracted_num is not None and parsed_from_text is not None:
            larger = max(extracted_num, parsed_from_text)
            if larger > 0 and abs(extracted_num - parsed_from_text) / larger > 0.05:
                mismatch = True

        numeric = extracted_num if extracted_num is not None else parsed_from_text
        return numeric, currency, mismatch

    @staticmethod
    def _extract_brand(title: str) -> str | None:
        norm = normalize_text(title)
        if "iphone" in norm and "apple" not in norm:
            return "Apple"
        if "galaxy" in norm and "samsung" not in norm:
            return "Samsung"
        if ("redmi" in norm or "poco" in norm) and "xiaomi" not in norm:
            return "Xiaomi"
        for brand in _KNOWN_BRANDS:
            if normalize_text(brand) in norm:
                return brand
        return None

    @staticmethod
    def extract_storage_gb(text: str) -> int | None:
        """Public helper to extract internal storage in GB without confusing RAM."""
        return SerpApiPhoneNormalizer._extract_storage_gb(text)

    @staticmethod
    def _extract_storage_gb(title: str) -> int | None:
        slash_match = _SLASH_MEM_STORAGE_PATTERN.search(title)
        if slash_match and slash_match.group(2):
            return int(slash_match.group(2))
        match = _STORAGE_PATTERN.search(title)
        if not match:
            return None
        if match.group(1):
            return int(match.group(1))
        if match.group(2):
            return int(match.group(2)) * 1024
        return None

    @staticmethod
    def clean_commercial_name(*, title: str, brand: str | None = None) -> str:
        """Return a clean commercial phone name stripping promos, condition, storage, RAM and colors."""
        cleaned = title.strip()
        if not cleaned:
            return ""
        # Remove bracketed/parenthetical noise (storage/color/condition tags inside parentheses).
        cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
        cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
        # Split off promotional tails after pipes/em-dashes/bullets only if left side still carries model.
        for sep in (" | ", " · ", " — "):
            if sep in cleaned:
                left = cleaned.split(sep, 1)[0].strip()
                if len(left.split()) >= 2:
                    cleaned = left
        cleaned = _SLASH_MEM_STORAGE_PATTERN.sub(" ", cleaned)
        cleaned = _RAM_PATTERN.sub(" ", cleaned)
        cleaned = _STORAGE_PATTERN.sub(" ", cleaned)
        for pattern in _PROMO_NOISE_PHRASES:
            cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)

        # Strip explicit commercial color words/phrases carefully without harming short model names.
        for _, aliases in _KNOWN_COLOR_PATTERNS:
            for alias in sorted(aliases, key=len, reverse=True):
                candidate = re.sub(rf"\b{re.escape(alias)}\b", " ", cleaned, flags=re.IGNORECASE)
                candidate = re.sub(r"\s+", " ", candidate).strip(" -·|,/+:")
                if len(candidate.split()) >= 2:
                    cleaned = candidate

        cleaned = re.sub(r"\b(?:de|con|en|para|color|rom)\b\s*$", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" -·|,/+:")

        if not cleaned or len(cleaned.split()) < 2:
            cleaned = re.sub(r"\s+", " ", title).strip(" -·|,")
        elif brand and normalize_text(brand) not in normalize_text(cleaned):
            # Keep brand prefix when title omitted it (e.g., "iPhone 16 Pro Max" -> "Apple iPhone 16 Pro Max" if helpful? Actually keep concise)
            pass
        return cleaned

    @staticmethod
    def _extract_variant(*, title: str, storage_gb: int | None) -> str | None:
        parts: list[str] = []
        norm = normalize_text(title)
        for token in ("pro max", "ultra", "plus", "pro", "fe", "5g", "4g", "lite", "mini"):
            if re.search(rf"\b{re.escape(token)}\b", norm):
                parts.append(token.upper() if token in ("5g", "4g", "fe") else token.title())
        if storage_gb:
            parts.append(f"{storage_gb // 1024} TB" if storage_gb >= 1024 and storage_gb % 1024 == 0 else f"{storage_gb} GB")
        if not parts:
            return None
        return " · ".join(dict.fromkeys(parts))

    @staticmethod
    def _extract_model(*, title: str, brand: str | None) -> str | None:
        cleaned = SerpApiPhoneNormalizer.clean_commercial_name(title=title, brand=brand)
        if brand and normalize_text(cleaned).startswith(normalize_text(brand)):
            stripped = cleaned[len(brand):].strip(" -·|,")
            if stripped:
                cleaned = stripped
        return cleaned[:80] if cleaned else None

    @staticmethod
    def extract_condition(
        *,
        second_hand_condition: Any = None,
        title: str = "",
    ) -> tuple[ProductCondition, str | None]:
        """Public helper to detect explicitly stated product condition."""
        return SerpApiPhoneNormalizer._extract_condition(
            second_hand_condition=second_hand_condition,
            title=title,
        )

    @staticmethod
    def _extract_condition(
        *,
        second_hand_condition: Any,
        title: str,
    ) -> tuple[ProductCondition, str | None]:
        raw_cond = (
            str(second_hand_condition).strip()
            if isinstance(second_hand_condition, str) and second_hand_condition.strip()
            else None
        )
        combined = normalize_text(f"{raw_cond or ''} {title}")

        if any(tok in combined for tok in ("reacondicionado", "refurbished", "renewed")):
            return "refurbished", raw_cond
        if any(tok in combined for tok in ("segunda mano", "second hand", "usado", "used", "seminuevo")):
            return "used", raw_cond
        if any(tok in combined for tok in ("nuevo", "sellado", "new")):
            return "new", raw_cond
        return "unknown", raw_cond

    @staticmethod
    def _classify_link_type(url: str | None) -> LinkType:
        if not url:
            return "unknown"
        host = urlparse(url).netloc.lower()
        if "google." in host:
            return "google_shopping"
        if host:
            return "direct_store"
        return "unknown"

    @staticmethod
    def _parse_rating(value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            val = float(value)
            if 0.0 <= val <= 5.0:
                return round(val, 2)
        return None

    @staticmethod
    def _parse_reviews(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        if isinstance(value, float) and value >= 0:
            return int(value)
        return None

    @staticmethod
    def extract_technical_specs(
        *,
        text: str,
        storage_gb: int | None = None,
        color: str | None = None,
    ) -> dict[str, str]:
        """Extract strictly verifiable technical specs from listing text without inventing values."""
        specs: dict[str, str] = {}
        norm = normalize_text(text)

        if storage_gb:
            specs["storage"] = (
                f"{storage_gb // 1024} TB"
                if storage_gb >= 1024 and storage_gb % 1024 == 0
                else f"{storage_gb} GB"
            )

        slash_match = _SLASH_MEM_STORAGE_PATTERN.search(text)
        ram_match = _RAM_PATTERN.search(text)
        if ram_match:
            specs["ram"] = f"{ram_match.group(1)} GB"
        elif slash_match:
            specs["ram"] = f"{slash_match.group(1)} GB"

        proc_match = re.search(
            r"\b((?:snapdragon|mediatek\s+dimensity|dimensity|exynos|apple\s+a\d+(?:\s+pro)?|a1[4-9](?:\s+pro)?(?:\s+bionic)?|tensor\s+g\d+|helio\s+[a-z0-9]+|kirin\s+[a-z0-9]+|unisoc\s+[a-z0-9]+)[a-z0-9\s\+\-]{0,20})",
            text,
            re.IGNORECASE,
        )
        if proc_match:
            proc_val = re.sub(r"\s+", " ", proc_match.group(1)).strip(" -·|,")
            if proc_val:
                specs["processor"] = proc_val

        display_parts: list[str] = []
        size_match = re.search(r"\b(\d(?:\.\d{1,2})?)\s*(?:\"|pulgadas?)\b", norm)
        if size_match:
            display_parts.append(f'{size_match.group(1)}"')
        for disp_tok in ("super retina xdr", "dynamic amoled 2x", "dynamic amoled", "amoled", "poled", "ltpo oled", "oled", "ips lcd", "lcd"):
            if re.search(rf"\b{re.escape(disp_tok)}\b", norm):
                display_parts.append(disp_tok.upper() if len(disp_tok) <= 6 else disp_tok.title())
                break
        hz_match = re.search(r"\b(90|120|144|165)\s*hz\b", norm)
        if hz_match:
            display_parts.append(f"{hz_match.group(1)} Hz")
        if display_parts:
            specs["display"] = " ".join(dict.fromkeys(display_parts))

        cam_match = re.search(r"\b(\d{2,3}\s*mp(?:\s*\+\s*\d{1,3}\s*mp)*)\b", text, re.IGNORECASE)
        if cam_match:
            specs["camera"] = re.sub(r"\s+", " ", cam_match.group(1)).upper()

        bat_match = re.search(r"\b(\d{4,5}\s*mah)\b", text, re.IGNORECASE)
        if bat_match:
            specs["battery"] = re.sub(r"\s+", " ", bat_match.group(1)).replace("mah", "mAh").replace("MAH", "mAh")

        os_match = re.search(r"\b((?:android|ios|hyperos|miui|one\s*ui)\s*\d{1,2}(?:\.\d+)?)\b", text, re.IGNORECASE)
        if os_match:
            specs["os"] = re.sub(r"\s+", " ", os_match.group(1)).strip()

        conn_parts: list[str] = []
        for label, tok in (
            ("5G", "5g"),
            ("4G LTE", "4g"),
            ("Dual SIM", "dual sim"),
            ("eSIM", "esim"),
            ("NFC", "nfc"),
            ("Wi-Fi 7", "wi-fi 7"),
            ("Wi-Fi 6", "wi-fi 6"),
        ):
            if re.search(rf"\b{re.escape(tok)}\b", norm):
                conn_parts.append(label)
        if conn_parts:
            specs["connectivity"] = " · ".join(dict.fromkeys(conn_parts))

        if color:
            specs["color"] = color

        return specs

    @staticmethod
    def _extract_verified_specs(
        *,
        title: str,
        storage_gb: int | None,
        color: str | None = None,
    ) -> list[str]:
        specs: list[str] = []
        norm = normalize_text(title)
        if storage_gb:
            specs.append(f"{storage_gb // 1024} TB" if storage_gb >= 1024 and storage_gb % 1024 == 0 else f"{storage_gb} GB")
        if color:
            specs.append(color)
        ram_match = _RAM_PATTERN.search(norm) or _SLASH_MEM_STORAGE_PATTERN.search(title)
        if ram_match:
            specs.append(f"{ram_match.group(1)} GB RAM")
        for label, token in (
            ("5G", "5g"),
            ("AMOLED", "amoled"),
            ("OLED", "oled"),
            ("Dual SIM", "dual sim"),
            ("eSIM", "esim"),
            ("Desbloqueado", "desbloqueado"),
        ):
            if re.search(rf"\b{re.escape(token)}\b", norm):
                specs.append(label)
        return list(dict.fromkeys(specs))
