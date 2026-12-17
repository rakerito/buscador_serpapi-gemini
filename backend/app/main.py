"""FastAPI application entry point and dependency wiring."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.core.config import Settings, get_settings
from app.core.diagnostics import configure_logging
from app.core.llm_service import GeminiService, LLMService
from app.core.search_service import SerpApiShoppingService, ShoppingSearchService
from app.core.session import SessionStore
from app.modules.phones import PhonesModuleAgent
from app.orchestrator.conversation_flow import ConversationFlow
from app.orchestrator.coordinator import CoordinatorAgent
from app.orchestrator.module_router import ModuleRouter
from app.orchestrator.product_classifier import ProductClassifier


def build_coordinator(
    settings: Settings | None = None,
    llm_service: LLMService | None = None,
    search_service: ShoppingSearchService | None = None,
) -> CoordinatorAgent:
    """Wire shared Gemini and SerpAPI services, stores, classifier, router, and modules."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)
    shared_llm: LLMService = llm_service or GeminiService(resolved_settings)
    shared_search: ShoppingSearchService = search_service or SerpApiShoppingService(
        resolved_settings
    )

    session_store = SessionStore()
    classifier = ProductClassifier(llm_service=shared_llm)
    router = ModuleRouter(
        modules=[
            PhonesModuleAgent(
                llm_service=shared_llm,
                search_service=shared_search,
                default_location=resolved_settings.serpapi_default_location,
            ),
        ]
    )
    flow = ConversationFlow(llm_service=shared_llm)
    return CoordinatorAgent(
        session_store=session_store,
        classifier=classifier,
        router=router,
        flow=flow,
    )


def create_app(
    settings: Settings | None = None,
    llm_service: LLMService | None = None,
    search_service: ShoppingSearchService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = resolved_settings
    app.state.coordinator = build_coordinator(
        settings=resolved_settings,
        llm_service=llm_service,
        search_service=search_service,
    )
    app.include_router(chat_router)

    @app.get("/health", tags=["system"])
    def health_check() -> dict[str, object]:
        """Verify backend availability and list active specialized modules."""
        return {
            "status": "ok",
            "app": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "environment": resolved_settings.environment,
            "active_modules": app.state.coordinator.active_categories(),
        }

    return app


app = create_app()
