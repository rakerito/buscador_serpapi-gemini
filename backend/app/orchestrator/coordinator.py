"""Central coordinator agent that orchestrates classification, routing, and context."""

from app.core.session import SessionStore
from app.orchestrator.conversation_flow import ConversationFlow
from app.orchestrator.module_router import ModuleRouter
from app.orchestrator.product_classifier import ProductClassifier
from app.shared.response_schema import (
    AgentResponse,
    ChatRequest,
    ModuleRequest,
    SearchMode,
)


class CoordinatorAgent:
    """Central entry point for all conversational shopping requests."""

    def __init__(
        self,
        session_store: SessionStore,
        classifier: ProductClassifier,
        router: ModuleRouter,
        flow: ConversationFlow | None = None,
    ) -> None:
        self._session_store = session_store
        self._classifier = classifier
        self._router = router
        self._flow = flow or ConversationFlow()

    def active_categories(self) -> list[str]:
        """Return category slugs currently handled by registered modules."""
        return self._router.registered_categories()

    def get_welcome(self, session_id: str | None = None) -> AgentResponse:
        """Create or retrieve a session and return the initial welcome payload."""
        session = self._session_store.get_or_create(session_id)
        response = self._flow.build_welcome_response(
            session_id=session.session_id,
            history=session.llm_history(),
        )
        if not session.history:
            session.append_turn(
                role="assistant",
                content=response.message,
                category=None,
                search_mode=SearchMode.UNSPECIFIED,
            )
        self._session_store.save(session)
        return response

    def process_message(self, chat_request: ChatRequest) -> AgentResponse:
        """Classify the user's intent, validate scope, and route to the right module."""
        session = self._session_store.get_or_create(chat_request.session_id)
        prior_history = session.llm_history()

        classification = self._classifier.classify(
            user_message=chat_request.message,
            explicit_category=chat_request.category,
            session_category=session.active_category,
            history=prior_history,
        )

        if not classification.category:
            response = self._flow.build_unclassified_response(
                session_id=session.session_id,
                user_message=chat_request.message,
                history=prior_history,
            )
            session.append_turn(role="user", content=chat_request.message)
            session.append_turn(role="assistant", content=response.message)
            session.turn_count += 1
            self._session_store.save(session)
            return response

        module = self._router.resolve(classification.category)
        if module is None:
            session.active_category = None
            session.search_mode = SearchMode.UNSPECIFIED
            session.preferences = {}
            session.branch_state = {}
            session.last_search_signature = None
            session.last_search_query = None
            session.last_results = []
            session.last_filters = []
            response = self._flow.build_unimplemented_category_response(
                session_id=session.session_id,
                user_message=chat_request.message,
                category=classification.category,
                display_name=classification.display_name,
                is_allowed_category=classification.is_allowed_category,
                active_categories=self.active_categories(),
                history=prior_history,
            )
            session.append_turn(
                role="user",
                content=chat_request.message,
                category=classification.category,
            )
            session.append_turn(
                role="assistant",
                content=response.message,
                category=classification.category,
            )
            session.turn_count += 1
            self._session_store.save(session)
            return response

        if session.active_category != classification.category:
            session.preferences = {}
            session.branch_state = {}
            session.search_mode = SearchMode.UNSPECIFIED
            session.last_search_signature = None
            session.last_search_query = None
            session.last_results = []
            session.last_filters = []

        session.active_category = classification.category
        if chat_request.search_mode != SearchMode.UNSPECIFIED:
            session.search_mode = chat_request.search_mode
        if chat_request.preferences:
            session.preferences.update(chat_request.preferences)

        module_request = ModuleRequest(
            session_id=session.session_id,
            category=classification.category,
            user_message=chat_request.message,
            search_mode=session.search_mode,
            preferences=dict(session.preferences),
            history=prior_history,
            branch_state=dict(session.branch_state),
            force_search=chat_request.force_search,
            last_search_signature=session.last_search_signature,
            last_results=list(session.last_results),
            last_filters=list(session.last_filters),
        )

        response = module.handle(module_request)

        session.search_mode = response.search_mode
        session.preferences = dict(response.collected_preferences)
        session.branch_state = dict(response.branch_state)
        if response.search_executed:
            session.last_search_signature = response.search_signature
            session.last_search_query = response.search_query
            session.last_results = [item.model_dump() for item in response.results]
            session.last_filters = list(response.available_filters)
        elif (
            response.search_signature is not None
            and session.last_search_signature is not None
            and response.search_signature != session.last_search_signature
        ):
            # Criteria changed after a prior search -> invalidate stale cached results immediately.
            session.last_search_signature = None
            session.last_search_query = None
            session.last_results = []
            session.last_filters = []
        session.turn_count += 1
        session.append_turn(
            role="user",
            content=chat_request.message,
            category=classification.category,
            search_mode=response.search_mode,
        )
        session.append_turn(
            role="assistant",
            content=response.message,
            category=classification.category,
            search_mode=response.search_mode,
        )
        self._session_store.save(session)
        return response
