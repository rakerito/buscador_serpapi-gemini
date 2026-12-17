"""Base contract that every specialized product module must implement."""

from abc import ABC, abstractmethod

from app.shared.response_schema import AgentResponse, ModuleRequest


class ProductModuleAgent(ABC):
    """Abstract interface for category-specific shopping advisor modules."""

    @property
    @abstractmethod
    def category(self) -> str:
        """Canonical category slug handled by this module (e.g., 'phones')."""

    @abstractmethod
    def handle(self, request: ModuleRequest) -> AgentResponse:
        """Process a standardized module request and return an AgentResponse."""

