import { useRef, useState } from "react";
import type { MatchType, ProductItem } from "../types/chat";
import {
  formatProductPrice,
  getStoreDisplay,
  ProductSpecModal,
} from "./ProductSpecModal";

interface ProductResultsZoneProps {
  results: ProductItem[];
  searchExecuted?: boolean;
  matchStatus?: MatchType | null;
}

export function ProductResultsZone({
  results,
  searchExecuted = false,
  matchStatus = null,
}: ProductResultsZoneProps) {
  const [selectedProduct, setSelectedProduct] = useState<ProductItem | null>(null);
  const [activeIndex, setActiveIndex] = useState(0);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);
  const didDragRef = useRef(false);

  if (results.length === 0) {
    if (!searchExecuted) {
      return null;
    }
    return (
      <section className="results-zone" aria-label="Sin resultados de productos">
        <div className="results-empty-note">
          No se encontraron opciones confiables que cumplan todos tus requisitos. Puedes
          ajustar tus preferencias en el chat o volver a usar «Ya hacer búsqueda».
        </div>
      </section>
    );
  }

  const isSingle = results.length === 1;
  const headerText =
    matchStatus === "partial"
      ? isSingle
        ? "Alternativa parcial encontrada"
        : `${results.length} alternativas parciales encontradas`
      : isSingle
        ? "Mejor opción encontrada"
        : `Las ${results.length} mejores opciones encontradas`;

  const scrollToSlide = (targetIndex: number) => {
    const track = trackRef.current;
    if (!track) {
      return;
    }
    const clamped = Math.max(0, Math.min(results.length - 1, targetIndex));
    const slide = track.children.item(clamped) as HTMLElement | null;
    if (slide) {
      slide.scrollIntoView({ behavior: "smooth", inline: "start", block: "nearest" });
    }
    setActiveIndex(clamped);
  };

  const handleTrackScroll = () => {
    const track = trackRef.current;
    if (!track || results.length <= 1) {
      return;
    }
    const children = Array.from(track.children) as HTMLElement[];
    if (children.length === 0) {
      return;
    }
    let bestIndex = 0;
    let bestDist = Infinity;
    const trackLeft = track.scrollLeft;
    children.forEach((child, index) => {
      const dist = Math.abs(child.offsetLeft - trackLeft);
      if (dist < bestDist) {
        bestDist = dist;
        bestIndex = index;
      }
    });
    setActiveIndex(bestIndex);
  };

  return (
    <section className="results-zone" aria-label="Resultados de productos">
      <div className="results-header-bar">
        <span className="results-header">{headerText}</span>
        {!isSingle ? (
          <div className="carousel-controls" aria-label="Navegación del carrusel">
            <button
              type="button"
              className="carousel-arrow-btn"
              aria-label="Producto anterior"
              disabled={activeIndex === 0}
              onClick={() => scrollToSlide(activeIndex - 1)}
            >
              ‹
            </button>
            <span className="carousel-counter">
              {activeIndex + 1}/{results.length}
            </span>
            <button
              type="button"
              className="carousel-arrow-btn"
              aria-label="Siguiente producto"
              disabled={activeIndex >= results.length - 1}
              onClick={() => scrollToSlide(activeIndex + 1)}
            >
              ›
            </button>
          </div>
        ) : null}
      </div>

      <div
        ref={trackRef}
        className={`results-carousel-track${isSingle ? " results-carousel-single" : ""}`}
        onScroll={handleTrackScroll}
      >
        {results.map((item) => {
          const priceDisplay = formatProductPrice(item);
          const storeDisplay = getStoreDisplay(item);
          const displayName = item.commercial_name || item.title;
          const isPartial = item.match_type === "partial";
          const missingItems = item.missing_criteria ?? [];
          const unverifiedItems = item.unverified_criteria ?? [];

          return (
            <button
              key={item.id}
              type="button"
              className={`product-card-summary${isSingle ? " product-card-single" : ""}`}
              onPointerDown={(e) => {
                dragStartRef.current = { x: e.clientX, y: e.clientY };
                didDragRef.current = false;
              }}
              onPointerMove={(e) => {
                if (!dragStartRef.current) {
                  return;
                }
                const dx = Math.abs(e.clientX - dragStartRef.current.x);
                const dy = Math.abs(e.clientY - dragStartRef.current.y);
                if (dx > 8 || dy > 8) {
                  didDragRef.current = true;
                }
              }}
              onClick={() => {
                if (didDragRef.current) {
                  didDragRef.current = false;
                  return;
                }
                setSelectedProduct(item);
              }}
            >
              <div className="product-card-top">
                {item.image_url ? (
                  <img
                    src={item.image_url}
                    alt={displayName}
                    className="product-card-thumb"
                    loading="lazy"
                  />
                ) : (
                  <div className="product-card-thumb product-card-thumb-empty" aria-hidden="true">
                    📱
                  </div>
                )}

                <div className="product-card-headline">
                  <span
                    className={`product-match-badge ${
                      isPartial ? "match-partial" : "match-exact"
                    }`}
                  >
                    {isPartial ? "Coincidencia parcial" : "Coincidencia exacta"}
                  </span>
                  <h3 className="product-card-name">{displayName}</h3>
                </div>
              </div>

              {item.summary ? (
                <p className="product-card-summary-text">{item.summary}</p>
              ) : null}

              <div className="product-card-commerce">
                {priceDisplay ? (
                  <span className="product-card-price">{priceDisplay}</span>
                ) : (
                  <span className="product-price-warning">Precio por confirmar</span>
                )}
                <span className="product-card-provider">{storeDisplay}</span>
              </div>

              {missingItems.length > 0 || unverifiedItems.length > 0 ? (
                <div className="product-card-gaps">
                  {missingItems.length > 0 ? (
                    <p className="product-gap-mismatch">
                      <strong>No cumple:</strong> {missingItems.join(" · ")}
                    </p>
                  ) : null}
                  {unverifiedItems.length > 0 ? (
                    <p className="product-gap-unverified">
                      <strong>Sin verificar:</strong> {unverifiedItems.join(" · ")}
                    </p>
                  ) : null}
                </div>
              ) : null}

              <div className="product-card-footer">
                <span className="product-card-open-hint">Ver ficha técnica →</span>
              </div>
            </button>
          );
        })}
      </div>

      {!isSingle ? (
        <div className="carousel-dots" aria-hidden="true">
          {results.map((item, idx) => (
            <button
              key={item.id}
              type="button"
              tabIndex={-1}
              className={`carousel-dot${idx === activeIndex ? " active" : ""}`}
              onClick={() => scrollToSlide(idx)}
            />
          ))}
        </div>
      ) : null}

      <ProductSpecModal
        product={selectedProduct}
        onClose={() => setSelectedProduct(null)}
      />
    </section>
  );
}
