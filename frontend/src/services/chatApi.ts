import type { AgentResponse, ChatRequestPayload } from "../types/chat";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, "") || "http://127.0.0.1:8000";

async function parseErrorDetail(response: Response): Promise<string> {
  let detail = `Error del servidor (${response.status})`;
  try {
    const errorBody = (await response.json()) as { detail?: string };
    if (typeof errorBody.detail === "string" && errorBody.detail.trim()) {
      detail = errorBody.detail;
    }
  } catch {
    // Keep default status message when response body is not JSON.
  }
  return detail;
}

export async function fetchWelcomeMessage(
  sessionId?: string | null,
  signal?: AbortSignal
): Promise<AgentResponse> {
  const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const response = await fetch(`${API_BASE_URL}/api/chat/welcome${query}`, {
    method: "GET",
    signal,
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }

  return (await response.json()) as AgentResponse;
}

export async function sendChatMessage(
  payload: ChatRequestPayload
): Promise<AgentResponse> {
  const response = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }

  return (await response.json()) as AgentResponse;
}
