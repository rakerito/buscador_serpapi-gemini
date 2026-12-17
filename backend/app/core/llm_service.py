"""Shared Gemini LLM service using the official google-genai SDK."""

import time
from typing import Any, Protocol, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.core.config import Settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class GeminiConfigurationError(RuntimeError):
    """Raised when Gemini credentials or configuration are missing."""


class GeminiServiceError(RuntimeError):
    """Raised when a Gemini API call fails, times out, or returns invalid data."""


class LLMService(Protocol):
    """Protocol for structured generation so modules can be tested with mocks."""

    @property
    def is_configured(self) -> bool:
        """Return True when the underlying LLM client is ready to accept requests."""

    def generate_structured(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[SchemaT],
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.4,
    ) -> SchemaT:
        """Generate a validated Pydantic response from system instructions and context."""


class GeminiService:
    """Single shared wrapper over google.genai.Client reused by all modules."""

    def __init__(self, settings: Settings) -> None:
        self._model = settings.gemini_model.strip() or "gemini-2.5-flash"
        self._api_key = settings.gemini_api_key.strip()
        self._timeout_ms = settings.gemini_timeout_seconds * 1000
        self._client: genai.Client | None = None

        if self._api_key:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=self._timeout_ms),
            )

    @property
    def is_configured(self) -> bool:
        """Return True if a non-empty Gemini API key initialized the client."""
        return self._client is not None

    @property
    def model_name(self) -> str:
        """Return configured Gemini model identifier."""
        return self._model

    def generate_structured(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[SchemaT],
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.4,
    ) -> SchemaT:
        """Invoke Gemini and validate its JSON output against `response_schema`."""
        if self._client is None:
            raise GeminiConfigurationError(
                "El servicio de Gemini no está configurado con una API key válida."
            )

        contents = self._build_contents(history=history or [], user_prompt=user_prompt)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                return self._parse_response(response=response, response_schema=response_schema)
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                last_error = exc
                if status_code in (429, 500, 503) and attempt == 0:
                    time.sleep(0.6)
                    continue
                # Never echo raw headers or API keys in error messages.
                raise GeminiServiceError(
                    f"Error de comunicación con Gemini (código {status_code or 'desconocido'})."
                ) from exc
            except TimeoutError as exc:
                raise GeminiServiceError(
                    "La solicitud a Gemini excedió el tiempo máximo de espera."
                ) from exc
            except GeminiServiceError:
                raise
            except Exception as exc:
                raise GeminiServiceError(
                    "No fue posible obtener una respuesta válida del modelo de lenguaje."
                ) from exc

        raise GeminiServiceError(
            f"Error de comunicación con Gemini tras reintento ({getattr(last_error, 'code', 'desconocido')})."
        )

    @staticmethod
    def _build_contents(
        *,
        history: list[dict[str, str]],
        user_prompt: str,
    ) -> list[types.Content]:
        """Convert session turns and current prompt into google-genai Content items."""
        contents: list[types.Content] = []
        for turn in history:
            role = "model" if turn.get("role") == "assistant" else "user"
            text = (turn.get("content") or "").strip()
            if not text:
                continue
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=text)],
                )
            )
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_prompt)],
            )
        )
        return contents

    @staticmethod
    def _parse_response(
        *,
        response: Any,
        response_schema: type[SchemaT],
    ) -> SchemaT:
        """Extract and validate structured JSON output from Gemini response."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed
        if isinstance(parsed, dict):
            try:
                return response_schema.model_validate(parsed)
            except ValidationError as exc:
                raise GeminiServiceError(
                    "La respuesta estructurada de Gemini no cumple con el esquema esperado."
                ) from exc

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise GeminiServiceError("Gemini devolvió una respuesta vacía.")

        try:
            return response_schema.model_validate_json(raw_text)
        except ValidationError as exc:
            raise GeminiServiceError(
                "Gemini devolvió un JSON que no cumple con el contrato esperado."
            ) from exc

