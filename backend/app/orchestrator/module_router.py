"""Registry and router for specialized product modules."""

from app.modules.base import ProductModuleAgent


class ModuleRouter:
    """Routes requests to registered category modules without coupling them."""

    def __init__(self, modules: list[ProductModuleAgent] | None = None) -> None:
        self._modules: dict[str, ProductModuleAgent] = {}
        for module in modules or []:
            self.register(module)

    def register(self, module: ProductModuleAgent) -> None:
        """Register a specialized module by its canonical category slug."""
        self._modules[module.category] = module

    def resolve(self, category: str | None) -> ProductModuleAgent | None:
        """Return the registered module for a category, or None if not implemented."""
        if not category:
            return None
        return self._modules.get(category)

    def registered_categories(self) -> list[str]:
        """List all currently active module categories."""
        return sorted(self._modules.keys())

