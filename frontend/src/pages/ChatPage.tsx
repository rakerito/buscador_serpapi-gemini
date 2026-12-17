import { useEffect, useRef } from "react";
import { ChatBubble } from "../components/ChatBubble";
import { ChatInputBar } from "../components/ChatInputBar";
import { Header } from "../components/Header";
import { TipBanner } from "../components/TipBanner";
import { TypingIndicator } from "../components/TypingIndicator";
import { useChat } from "../hooks/useChat";
import type { SuggestedOption } from "../types/chat";

export function ChatPage() {
  const {
    messages,
    activeCategory,
    isLoading,
    hasUserMessages,
    sendMessage,
    requestEarlySearch,
    resetChat,
  } = useChat();
  const scrollBottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (messages.length > 1 || isLoading) {
      scrollBottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, isLoading]);

  const handleSelectOption = (option: SuggestedOption) => {
    void sendMessage(option.value, {
      searchMode: option.search_mode ?? undefined,
    });
  };

  let lastAssistantIndex = -1;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].sender === "assistant") {
      lastAssistantIndex = i;
      break;
    }
  }

  return (
    <div className="app-viewport">
      <div className="chat-shell">
        <Header />

        <main className="chat-stream" aria-label="Conversación con Alonso">
          <TipBanner />
          {messages.map((message, index) => (
            <ChatBubble
              key={message.id}
              message={message}
              isLatestAssistant={index === lastAssistantIndex}
              isLoading={isLoading}
              onSelectOption={handleSelectOption}
            />
          ))}

          {isLoading ? <TypingIndicator /> : null}
          <div ref={scrollBottomRef} />
        </main>

        {activeCategory === "phones" ? (
          <div className="manual-search-bar">
            <button
              type="button"
              className="manual-search-btn"
              disabled={isLoading}
              onClick={requestEarlySearch}
            >
              Ya hacer búsqueda
            </button>
          </div>
        ) : null}

        <ChatInputBar
          isLoading={isLoading}
          hasUserMessages={hasUserMessages}
          onSend={(text) => {
            void sendMessage(text);
          }}
          onResetChat={resetChat}
        />
      </div>
    </div>
  );
}
