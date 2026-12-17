"""Configurable price-tier orientation reusable across commercial categories."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PriceTierDefinition:
    """Represents a price segment for a category and currency."""

    name: str
    label: str
    min_price: float
    max_price: float | None
    expected_quality_rank: int


# Orientative smartphone market tiers in MXN; isolated from conversational logic
# so ranges can be tuned or loaded from configuration without altering branch code.
DEFAULT_PHONE_TIERS_MXN: tuple[PriceTierDefinition, ...] = (
    PriceTierDefinition(
        name="entry",
        label="Gama de entrada",
        min_price=0.0,
        max_price=4500.0,
        expected_quality_rank=1,
    ),
    PriceTierDefinition(
        name="mid",
        label="Gama media",
        min_price=4500.0,
        max_price=9500.0,
        expected_quality_rank=2,
    ),
    PriceTierDefinition(
        name="upper_mid",
        label="Gama media-alta",
        min_price=9500.0,
        max_price=16500.0,
        expected_quality_rank=3,
    ),
    PriceTierDefinition(
        name="flagship",
        label="Gama alta",
        min_price=16500.0,
        max_price=None,
        expected_quality_rank=4,
    ),
)


class PriceTierEvaluator:
    """Evaluates how well a product's price tier aligns with user budget and needs."""

    def __init__(
        self,
        tiers_by_category_currency: dict[tuple[str, str], tuple[PriceTierDefinition, ...]]
        | None = None,
    ) -> None:
        self._tiers = tiers_by_category_currency or {
            ("phones", "MXN"): DEFAULT_PHONE_TIERS_MXN,
        }

    def get_tiers(self, *, category: str, currency: str | None) -> tuple[PriceTierDefinition, ...]:
        resolved_currency = (currency or "MXN").upper()
        return self._tiers.get((category, resolved_currency), ())

    def classify_price(
        self,
        *,
        category: str,
        price: float | None,
        currency: str | None,
    ) -> PriceTierDefinition | None:
        if price is None or price <= 0:
            return None
        tiers = self.get_tiers(category=category, currency=currency)
        for tier in tiers:
            upper_ok = tier.max_price is None or price < tier.max_price
            if price >= tier.min_price and upper_ok:
                return tier
        return tiers[-1] if tiers else None

    def expected_tier_for_budget(
        self,
        *,
        category: str,
        max_budget: float | None,
        currency: str | None,
        needs_high_performance: bool = False,
    ) -> PriceTierDefinition | None:
        """Identify expected product tier without treating max_budget as an exact target."""
        if max_budget is None or max_budget <= 0:
            return None
        tiers = self.get_tiers(category=category, currency=currency)
        if not tiers:
            return None
        # Evaluate slightly below ceiling (~85%) to avoid assuming user must spend 100% of ceiling,
        # while nudging upward if needs explicitly call for demanding performance/specs.
        anchor = max_budget * (0.95 if needs_high_performance else 0.85)
        return self.classify_price(category=category, price=anchor, currency=currency)

    def adequacy_score(
        self,
        *,
        category: str,
        product_price: float | None,
        product_currency: str | None,
        max_budget: float | None,
        budget_currency: str | None,
        needs_high_performance: bool = False,
    ) -> tuple[float, str | None]:
        """Return a soft tier adequacy score (higher is better aligned, never a hard ban)."""
        if max_budget is None or product_price is None or product_price <= 0:
            return 0.5, None

        effective_curr = (product_currency or budget_currency or "MXN").upper()
        expected = self.expected_tier_for_budget(
            category=category,
            max_budget=max_budget,
            currency=budget_currency or effective_curr,
            needs_high_performance=needs_high_performance,
        )
        actual = self.classify_price(
            category=category,
            price=product_price,
            currency=effective_curr,
        )
        if expected is None or actual is None:
            return 0.5, None

        tier_diff = expected.expected_quality_rank - actual.expected_quality_rank
        if tier_diff == 0:
            return 2.0, f"Acorde a {actual.label.lower()}"
        if tier_diff == 1:
            # One tier below (e.g. mid-range when budget reaches upper-mid) can still be solid value.
            return 1.2, f"{actual.label} con buen margen de ahorro"
        if tier_diff >= 2:
            # Entry-level phone when user has a $15,000+ MXN upper-mid/flagship budget -> soft penalty.
            return 0.15, f"{actual.label} por debajo de la gama esperada para tu presupuesto"
        # Actual tier is higher than anchor (e.g., flagship discount under $16,500 ceiling!) -> great deal!
        return 2.2, f"Oferta de {actual.label.lower()} dentro de tu presupuesto"
