import { useEffect } from "react";
import type {
  AvailabilityStatus,
  ProductCondition,
  ProductItem,
  ProviderTier,
} from "../types/chat";

interface ProductSpecModalProps {
  product: ProductItem | null;
  onClose: () => void;
}

const CONDITION_LABELS: Record<ProductCondition, string> = {
  new: "Nuevo",
  used: "Usado",
  refurbished: "Reacondicionado",
  unknown: "No confirmada",
};

const PROVIDER_RELIABILITY_LABELS: Record<ProviderTier, string> = {
  preferred: "Proveedor preferente en MXcomp",
  external: "Tienda externa (fuera del catálogo preferente)",
  unverified: "Proveedor no verificado (identidad comercial sin confirmar)",
};

const AVAILABILITY_LABELS: Record<AvailabilityStatus, string> = {
  confirmed: "En stock reportado por vendedor",
  found_in_google_shopping: "Publicado en Google Shopping (sujeto a tienda)",
  unknown: "Disponibilidad no confirmada",
};

export function formatProductPrice(item: ProductItem): string | null {
  if (item.is_suspicious_price) {
    return null;
  }
  if (item.original_price_text) {
    return item.original_price_text;
  }
  if (item.price !== null && item.price !== undefined) {
    const formatted = item.price.toLocaleString("es-MX", {
      minimumFractionDigits: 0,
      maximumFractionDigits: 2,
    });
    return item.currency ? `${item.currency} $${formatted}` : `$${formatted}`;
  }
  return null;
}

export function getStoreDisplay(item: ProductItem): string {
  return item.platform_name || item.provider_name || item.source || "Tienda no identificada";
}

export function ProductSpecModal({ product, onClose }: ProductSpecModalProps) {
  useEffect(() => {
    if (!product) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [product, onClose]);

  if (!product) {
    return null;
  }

  const priceDisplay = formatProductPrice(product);
  const storeDisplay = getStoreDisplay(product);
  const condition: ProductCondition = product.condition ?? "unknown";
  const conditionLabel = CONDITION_LABELS[condition];
  const providerTier: ProviderTier = product.provider_tier ?? "unverified";
  const isPartial = product.match_type === "partial";
  const specs = product.technical_specs ?? {};

  const distinctSeller =
    product.seller_name &&
    product.seller_name.toLowerCase() !== storeDisplay.toLowerCase()
      ? product.seller_name
      : null;

  const storageText =
    specs.storage ||
    (product.storage_gb
      ? product.storage_gb >= 1024 && product.storage_gb % 1024 === 0
        ? `${product.storage_gb / 1024} TB`
        : `${product.storage_gb} GB`
      : null);

  const googleShoppingUrl =
    product.google_shopping_url ||
    (product.link_type === "google_shopping" ? product.url : null);
  const directStoreUrl =
    product.direct_store_url ||
    (product.link_type === "direct_store" ? product.url : null);

  const specRows: Array<{ label: string; value: string | null | undefined }> = [
    { label: "RAM", value: specs.ram },
    { label: "Almacenamiento", value: storageText },
    { label: "Procesador", value: specs.processor },
    { label: "Pantalla", value: specs.display },
    { label: "Cámaras", value: specs.camera },
    { label: "Batería", value: specs.battery },
    { label: "Sistema operativo", value: specs.os },
    { label: "Conectividad", value: specs.connectivity },
    { label: "Color", value: specs.color || product.color },
  ];

  const extraSpecs = (product.verified_specs ?? []).filter((entry) => {
    const lower = entry.toLowerCase();
    return ![
      storageText?.toLowerCase(),
      (specs.color || product.color)?.toLowerCase(),
      specs.ram ? `${specs.ram.toLowerCase()} ram` : undefined,
    ]
      .filter(Boolean)
      .includes(lower);
  });

  const installmentText =
    product.installment && typeof product.installment.extracted_price === "number"
      ? `${product.installment.months ?? ""} meses de $${product.installment.extracted_price}`.trim()
      : null;

  return (
    <div
      className="spec-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        className="spec-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="spec-modal-title"
      >
        <div className="spec-modal-topbar">
          <span className="spec-modal-eyebrow">Ficha técnica</span>
          <button
            type="button"
            className="spec-modal-close"
            aria-label="Cerrar ficha técnica"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        <div className="spec-modal-scroll">
          <div className="spec-modal-hero">
            {product.image_url ? (
              <img
                src={product.image_url}
                alt={product.commercial_name || product.title}
                className="spec-modal-image"
              />
            ) : null}
            <div className="spec-modal-hero-info">
              <span
                className={`product-match-badge ${
                  isPartial ? "match-partial" : "match-exact"
                }`}
              >
                {isPartial ? "Coincidencia parcial" : "Coincidencia exacta"}
              </span>
              <h2 id="spec-modal-title" className="spec-modal-title">
                {product.commercial_name || product.title}
              </h2>
              {priceDisplay ? (
                <p className="spec-modal-price">{priceDisplay}</p>
              ) : (
                <p className="product-price-warning">
                  {product.suspicious_price_reason || "Precio pendiente de verificación"}
                </p>
              )}
              {installmentText ? (
                <p className="spec-modal-submeta">{installmentText}</p>
              ) : null}
            </div>
          </div>

          <section className="spec-section">
            <h3 className="spec-section-title">Identificación comercial</h3>
            <dl className="spec-dl">
              <div className="spec-dl-row">
                <dt>Nombre completo</dt>
                <dd>{product.title}</dd>
              </div>
              <div className="spec-dl-row">
                <dt>Marca</dt>
                <dd>{product.brand || "No disponible"}</dd>
              </div>
              <div className="spec-dl-row">
                <dt>Modelo</dt>
                <dd>{product.model || "No disponible"}</dd>
              </div>
              <div className="spec-dl-row">
                <dt>Variante</dt>
                <dd>{product.variant || "No disponible"}</dd>
              </div>
              <div className="spec-dl-row">
                <dt>Condición</dt>
                <dd>
                  <span className={`spec-inline-pill condition-${condition}`}>
                    {conditionLabel}
                  </span>
                  {product.condition_raw ? ` (${product.condition_raw})` : ""}
                </dd>
              </div>
            </dl>
          </section>

          <section className="spec-section">
            <h3 className="spec-section-title">Especificaciones técnicas</h3>
            <dl className="spec-dl">
              {specRows.map((row) => (
                <div key={row.label} className="spec-dl-row">
                  <dt>{row.label}</dt>
                  <dd className={row.value ? "spec-val-confirmed" : "spec-val-missing"}>
                    {row.value || "No verificada en la ficha"}
                  </dd>
                </div>
              ))}
            </dl>
            {extraSpecs.length > 0 ? (
              <div className="spec-extra-block">
                <span className="spec-extra-label">Otras características disponibles:</span>
                <div className="spec-chips-wrap">
                  {extraSpecs.map((spec) => (
                    <span key={spec} className="product-spec-chip">
                      {spec}
                    </span>
                  ))}
                </div>
              </div>
            ) : null}
          </section>

          <section className="spec-section">
            <h3 className="spec-section-title">Coincidencia con lo solicitado</h3>
            {product.matched_criteria && product.matched_criteria.length > 0 ? (
              <div className="spec-eval-block">
                <span className="spec-eval-label eval-ok">Cumple</span>
                <ul className="spec-eval-list">
                  {product.matched_criteria.map((c) => (
                    <li key={c}>{c}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {product.missing_criteria && product.missing_criteria.length > 0 ? (
              <div className="spec-eval-block">
                <span className="spec-eval-label eval-gap">No cumple</span>
                <ul className="spec-eval-list">
                  {product.missing_criteria.map((c) => (
                    <li key={c}>{c}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {product.unverified_criteria && product.unverified_criteria.length > 0 ? (
              <div className="spec-eval-block">
                <span className="spec-eval-label eval-unverified">No pudo verificarse</span>
                <ul className="spec-eval-list">
                  {product.unverified_criteria.map((c) => (
                    <li key={c}>{c}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </section>

          <section className="spec-section">
            <h3 className="spec-section-title">Proveedor y oferta comercial</h3>
            <dl className="spec-dl">
              <div className="spec-dl-row">
                <dt>Tienda / Proveedor</dt>
                <dd>{storeDisplay}</dd>
              </div>
              {distinctSeller ? (
                <div className="spec-dl-row">
                  <dt>Vendedor</dt>
                  <dd>{distinctSeller}</dd>
                </div>
              ) : null}
              {product.shipper_name ? (
                <div className="spec-dl-row">
                  <dt>Envío</dt>
                  <dd>{product.shipper_name}</dd>
                </div>
              ) : null}
              <div className="spec-dl-row">
                <dt>Confiabilidad</dt>
                <dd>
                  <span className={`spec-inline-pill provider-${providerTier}`}>
                    {PROVIDER_RELIABILITY_LABELS[providerTier]}
                  </span>
                  {product.multiple_sources
                    ? " · Publicación agrupada con múltiples vendedores."
                    : ""}
                </dd>
              </div>
              <div className="spec-dl-row">
                <dt>Disponibilidad</dt>
                <dd>
                  {AVAILABILITY_LABELS[product.availability_status ?? "unknown"]}
                </dd>
              </div>
              {product.rating !== null && product.rating !== undefined ? (
                <div className="spec-dl-row">
                  <dt>Valoración</dt>
                  <dd>
                    ★ {product.rating.toFixed(1)}
                    {product.reviews !== null && product.reviews !== undefined
                      ? ` (${product.reviews.toLocaleString("es-MX")} reseñas)`
                      : ""}
                  </dd>
                </div>
              ) : null}
            </dl>
          </section>

          <section className="spec-section spec-links-section">
            <h3 className="spec-section-title">Enlaces</h3>
            <div className="spec-links-row">
              {directStoreUrl ? (
                <a
                  href={directStoreUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="spec-link-primary"
                >
                  Ir directo a la tienda
                </a>
              ) : (
                <span className="spec-link-unavailable">
                  Enlace directo a la tienda no disponible
                </span>
              )}
              {googleShoppingUrl ? (
                <a
                  href={googleShoppingUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="spec-link-secondary"
                >
                  Ver en Google Shopping
                </a>
              ) : null}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
