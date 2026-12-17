"""Structured Python logging and per-cycle SerpAPI consumption telemetry."""

import logging
from dataclasses import dataclass, field
from typing import Literal

OperationType = Literal["main_search", "refinement", "enrichment"]

CONVERSATION_LOGGER = logging.getLogger("mxcomp.conversation")
SEARCH_LOGGER = logging.getLogger("mxcomp.search")
SERPAPI_LOGGER = logging.getLogger("mxcomp.serpapi")


def configure_logging(level_name: str = "INFO") -> None:
    """Configure clean terminal diagnostic logging without touching root secrets."""
    resolved = getattr(logging, level_name.strip().upper(), logging.INFO)
    mxcomp_logger = logging.getLogger("mxcomp")
    mxcomp_logger.setLevel(resolved)

    if not mxcomp_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        mxcomp_logger.addHandler(handler)
    else:
        for handler in mxcomp_logger.handlers:
            handler.setLevel(resolved)

    # Keep propagation enabled only when root has no StreamHandler (so pytest caplog works
    # without duplicating terminal output under uvicorn/scripts).
    root_has_stream = any(
        type(h) is logging.StreamHandler for h in logging.getLogger().handlers
    )
    mxcomp_logger.propagate = not root_has_stream


@dataclass
class SerpApiCallRecord:
    """Audit record for a single real HTTP call or cache hit."""

    call_number: int | None
    session_id: str | None
    component: str
    operation_type: OperationType
    query_or_endpoint: str
    reason: str
    is_retry: bool = False
    retry_reason: str | None = None
    elapsed_ms: float = 0.0
    results_count: int = 0
    status: str = "ok"
    from_cache: bool = False


@dataclass
class SearchCycleTelemetry:
    """Collects exact SerpAPI credit usage and internal processing stats for one search cycle."""

    session_id: str
    real_calls: list[SerpApiCallRecord] = field(default_factory=list)
    cache_hits: list[SerpApiCallRecord] = field(default_factory=list)
    dedup_skipped: int = 0
    retries_count: int = 0

    raw_received: int = 0
    excluded_accessories: int = 0
    suspicious_prices: int = 0
    duplicates_collapsed: int = 0
    valid_candidates: int = 0
    preferred_candidates: int = 0
    external_candidates: int = 0
    enrichment_selected: list[str] = field(default_factory=list)
    enrichment_reasons: list[str] = field(default_factory=list)
    final_presented: int = 0

    def record_call(self, entry: SerpApiCallRecord) -> None:
        if entry.from_cache:
            self.cache_hits.append(entry)
            return
        self.real_calls.append(entry)
        if entry.is_retry:
            self.retries_count += 1

    @property
    def total_real_calls(self) -> int:
        return len(self.real_calls)

    @property
    def main_search_calls(self) -> int:
        return sum(1 for c in self.real_calls if c.operation_type == "main_search" and not c.is_retry)

    @property
    def refinement_calls(self) -> int:
        return sum(1 for c in self.real_calls if c.operation_type == "refinement" and not c.is_retry)

    @property
    def enrichment_calls(self) -> int:
        return sum(1 for c in self.real_calls if c.operation_type == "enrichment" and not c.is_retry)

    @property
    def total_cache_hits(self) -> int:
        return len(self.cache_hits)

    def emit_summary(self) -> None:
        """Log structured processing breakdown and exact SerpAPI credit consumption summary."""
        SEARCH_LOGGER.info(
            "[session=%s] PROCESAMIENTO | recibidos=%d | accesorios_excluidos=%d | "
            "precios_sospechosos=%d | duplicados_colapsados=%d | validos=%d "
            "(preferentes=%d, externos=%d) | enriquecidos=%d (%s) | finales=%d",
            self.session_id,
            self.raw_received,
            self.excluded_accessories,
            self.suspicious_prices,
            self.duplicates_collapsed,
            self.valid_candidates,
            self.preferred_candidates,
            self.external_candidates,
            len(self.enrichment_selected),
            "; ".join(self.enrichment_reasons) if self.enrichment_reasons else "ninguno",
            self.final_presented,
        )
        SERPAPI_LOGGER.info(
            "[session=%s] RESUMEN_CONSUMO | llamadas_reales=%d "
            "(principal=%d, refinamiento=%d, enriquecimiento=%d, reintentos=%d) | "
            "cache_reutilizada=%d | evitadas_dedup=%d | productos_recibidos=%d | finales=%d",
            self.session_id,
            self.total_real_calls,
            self.main_search_calls,
            self.refinement_calls,
            self.enrichment_calls,
            self.retries_count,
            self.total_cache_hits,
            self.dedup_skipped,
            self.raw_received,
            self.final_presented,
        )
