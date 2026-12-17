export function Header() {
  return (
    <header className="app-header">
      <div className="user-greeting">
        <div className="user-avatar" aria-hidden="true" />
        <div className="greeting-text">
          <span className="greeting-hello">Hola,</span>
          <span className="greeting-name">Luis Enrique</span>
        </div>
      </div>

      <div className="header-actions" aria-label="Accesos de tienda">
        <button
          type="button"
          className="header-icon-btn"
          disabled
          aria-disabled="true"
          title="Notificaciones disponibles en próximas etapas"
          aria-label="Notificaciones (próximamente)"
        >
          <svg
            width="23"
            height="23"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" />
            <path d="M13.73 21a2 2 0 0 1-3.46 0" />
          </svg>
        </button>

        <button
          type="button"
          className="header-icon-btn"
          disabled
          aria-disabled="true"
          title="Carrito disponible en próximas etapas"
          aria-label="Carrito (próximamente)"
        >
          <svg
            width="23"
            height="23"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <circle cx="9" cy="20" r="1.5" />
            <circle cx="17" cy="20" r="1.5" />
            <path d="M2 3h3l2.4 12.2a1 1 0 0 0 1 .8h9.8a1 1 0 0 0 1-.8L21 7H6" />
          </svg>
        </button>

        <button
          type="button"
          className="header-icon-btn"
          disabled
          aria-disabled="true"
          title="Menú disponible en próximas etapas"
          aria-label="Menú (próximamente)"
        >
          <svg
            width="24"
            height="24"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
          >
            <line x1="3" y1="6" x2="21" y2="6" />
            <line x1="3" y1="12" x2="21" y2="12" />
            <line x1="3" y1="18" x2="21" y2="18" />
          </svg>
        </button>
      </div>
    </header>
  );
}

