import type { ChatMessage, SuggestedOption } from "../types/chat";
import { ProductResultsZone } from "./ProductResultsZone";
import { SuggestedOptions } from "./SuggestedOptions";

interface ChatBubbleProps {
  message: ChatMessage;
  isLatestAssistant: boolean;
  isLoading: boolean;
  onSelectOption: (option: SuggestedOption) => void;
}

export function ChatBubble({
  message,
  isLatestAssistant,
  isLoading,
  onSelectOption,
}: ChatBubbleProps) {
  if (message.sender === "user") {
    return (
      <div className="message-row message-row-user">
        <div className="bubble bubble-user">
          <p className="bubble-paragraph">{message.text}</p>
        </div>
      </div>
    );
  }

  const paragraphs = message.text
    .split(/\n\n+/)
    .map((part) => part.trim())
    .filter(Boolean);

  const showInteractiveOptions =
    isLatestAssistant &&
    Array.isArray(message.suggestedOptions) &&
    message.suggestedOptions.length > 0;

  return (
    <div className="message-row message-row-assistant">
      <div
        className={`bubble bubble-assistant${message.isError ? " bubble-error" : ""}`}
      >
        <div className="bubble-text-content">
          {paragraphs.map((paragraph, index) => (
            <p key={index} className="bubble-paragraph">
              {paragraph}
            </p>
          ))}
        </div>

        {showInteractiveOptions ? (
          <>
            <SuggestedOptions
              options={message.suggestedOptions ?? []}
              disabled={isLoading}
              onSelect={onSelectOption}
            />
            {message.showHelperNote ? (
              <p className="bubble-helper-note">
                Puedes elegir una opción o escribir otra respuesta en el chat.
              </p>
            ) : null}
          </>
        ) : null}

        {(message.results && message.results.length > 0) || message.searchExecuted ? (
          <ProductResultsZone
            results={message.results ?? []}
            searchExecuted={message.searchExecuted}
            matchStatus={message.matchStatus}
          />
        ) : null}
      </div>
    </div>
  );
}
