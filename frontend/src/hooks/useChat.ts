import { useCallback, useEffect, useState } from "react";
import { fetchWelcomeMessage, sendChatMessage } from "../services/chatApi";
import type {
  AgentResponse,
  ChatMessage,
  ProductItem,
  SearchMode,
} from "../types/chat";

function mapAgentResponseToMessage(response: AgentResponse, prefix: string): ChatMessage {
  return {
    id: `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    sender: "assistant",
    text: response.message,
    status: response.status,
    searchMode: response.search_mode,
    currentQuestion: response.current_question ?? null,
    suggestedOptions: response.suggested_options,
    results: response.results,
    searchExecuted: Boolean(response.search_executed),
    searchQuery: response.search_query ?? null,
    matchStatus: response.match_status ?? null,
    showHelperNote:
      response.suggested_options.length > 0 && response.allow_free_text,
    canSearchNow: response.can_search_now,
  };
}

interface SendMessageOptions {
  searchMode?: SearchMode;
  forceSearch?: boolean;
}

export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [activeCategory, setActiveCategory] = useState<string | null>(null);
  const [searchMode, setSearchMode] = useState<SearchMode>("unspecified");
  const [latestResults, setLatestResults] = useState<ProductItem[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  const loadWelcome = useCallback(async (signal?: AbortSignal) => {
    setIsLoading(true);
    try {
      const response = await fetchWelcomeMessage(null, signal);
      if (signal?.aborted) {
        return;
      }
      setSessionId(response.session_id);
      setActiveCategory(response.category);
      setSearchMode(response.search_mode);
      setLatestResults(response.results);
      setMessages([mapAgentResponseToMessage(response, "welcome")]);
    } catch (err) {
      if (signal?.aborted) {
        return;
      }
      const errorText =
        err instanceof Error
          ? `No pude conectarme con el servidor (${err.message}). Verifica que el backend esté activo.`
          : "No pude iniciar la conversación con el servidor.";
      setMessages([
        {
          id: `welcome-error-${Date.now()}`,
          sender: "assistant",
          text: errorText,
          isError: true,
        },
      ]);
    } finally {
      if (!signal?.aborted) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadWelcome(controller.signal);
    return () => {
      controller.abort();
    };
  }, [loadWelcome]);

  const sendMessage = useCallback(
    async (rawText: string, options?: SendMessageOptions) => {
      const text = rawText.trim();
      if (!text || isLoading) {
        return;
      }

      const userMessage: ChatMessage = {
        id: `user-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        sender: "user",
        text,
      };

      setMessages((prev) => [...prev, userMessage]);
      setIsLoading(true);

      try {
        const response = await sendChatMessage({
          session_id: sessionId,
          message: text,
          search_mode: options?.searchMode,
          force_search: options?.forceSearch,
        });

        setSessionId(response.session_id);
        setActiveCategory(response.category);
        setSearchMode(response.search_mode);
        setLatestResults(response.results);

        setMessages((prev) => [
          ...prev,
          mapAgentResponseToMessage(response, "assistant"),
        ]);
      } catch (err) {
        const errorText =
          err instanceof Error
            ? `No pude conectarme con el servidor (${err.message}). Verifica que el backend esté activo.`
            : "Ocurrió un error al comunicarnos con el servidor.";

        setMessages((prev) => [
          ...prev,
          {
            id: `error-${Date.now()}`,
            sender: "assistant",
            text: errorText,
            isError: true,
          },
        ]);
      } finally {
        setIsLoading(false);
      }
    },
    [isLoading, sessionId]
  );

  const requestEarlySearch = useCallback(() => {
    if (isLoading || activeCategory !== "phones") {
      return;
    }
    void sendMessage("Ya hacer búsqueda", {
      forceSearch: true,
    });
  }, [activeCategory, isLoading, sendMessage]);

  const resetChat = useCallback(() => {
    if (isLoading) {
      return;
    }
    setSessionId(null);
    setActiveCategory(null);
    setSearchMode("unspecified");
    setLatestResults([]);
    setMessages([]);
    void loadWelcome();
  }, [isLoading, loadWelcome]);

  return {
    messages,
    sessionId,
    activeCategory,
    searchMode,
    latestResults,
    isLoading,
    hasUserMessages: messages.some((m) => m.sender === "user"),
    sendMessage,
    requestEarlySearch,
    resetChat,
  };
}
