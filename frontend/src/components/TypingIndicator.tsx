export function TypingIndicator() {
  return (
    <div className="message-row message-row-assistant" role="status" aria-live="polite">
      <div className="bubble bubble-assistant typing-bubble">
        <div className="typing-dots" aria-hidden="true">
          <span className="typing-dot" />
          <span className="typing-dot" />
          <span className="typing-dot" />
        </div>
        <span className="typing-label">Alonso está escribiendo...</span>
      </div>
    </div>
  );
}

