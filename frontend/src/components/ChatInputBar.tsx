import { FormEvent, useState } from "react";

interface ChatInputBarProps {
  isLoading: boolean;
  hasUserMessages: boolean;
  onSend: (text: string) => void;
  onResetChat: () => void;
}

export function ChatInputBar({
  isLoading,
  hasUserMessages,
  onSend,
  onResetChat,
}: ChatInputBarProps) {
  const [inputValue, setInputValue] = useState("");
  const trimmed = inputValue.trim();

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!trimmed || isLoading) {
      return;
    }
    onSend(trimmed);
    setInputValue("");
  };

  const handleClearOrReset = () => {
    if (inputValue.length > 0) {
      setInputValue("");
      return;
    }
    if (hasUserMessages && !isLoading) {
      onResetChat();
    }
  };

  const clearButtonDisabled = isLoading || (inputValue.length === 0 && !hasUserMessages);

  return (
    <form className="chat-input-wrapper" onSubmit={handleSubmit}>
      <div className="chat-input-pill">
        <button
          type="button"
          className="clear-btn"
          onClick={handleClearOrReset}
          disabled={clearButtonDisabled}
          title={
            inputValue.length > 0
              ? "Limpiar mensaje"
              : hasUserMessages
                ? "Reiniciar conversación"
                : "Limpiar"
          }
          aria-label={
            inputValue.length > 0 ? "Limpiar mensaje" : "Reiniciar conversación"
          }
        >
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.4"
            strokeLinecap="round"
          >
            <line x1="18" y1="6" x2="6" y2="18" />
            <line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        </button>

        <input
          type="text"
          className="chat-text-input"
          value={inputValue}
          onChange={(e) => setInputValue(e.target.value)}
          placeholder="Escribe tu respuesta aquí..."
          aria-label="Escribe tu respuesta aquí"
          disabled={isLoading}
        />

        <div className="input-right-actions">
          <button
            type="button"
            className="input-media-btn"
            disabled
            aria-disabled="true"
            title="Búsqueda por imagen disponible en próximas etapas"
            aria-label="Cámara (próximamente)"
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
              <circle cx="12" cy="13" r="4" />
            </svg>
          </button>

          <button
            type="button"
            className="input-media-btn"
            disabled
            aria-disabled="true"
            title="Entrada por voz disponible en próximas etapas"
            aria-label="Micrófono (próximamente)"
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
              <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
              <line x1="12" y1="19" x2="12" y2="23" />
              <line x1="8" y1="23" x2="16" y2="23" />
            </svg>
          </button>

          <button
            type="submit"
            className="send-btn"
            disabled={!trimmed || isLoading}
            aria-label="Enviar mensaje"
            title="Enviar mensaje"
          >
            <svg
              width="17"
              height="17"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <line x1="22" y1="2" x2="11" y2="13" />
              <polygon points="22 2 15 22 11 13 2 9 22 2" />
            </svg>
          </button>
        </div>
      </div>
    </form>
  );
}

