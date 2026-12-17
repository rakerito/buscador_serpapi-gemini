"""Phone conversation package: mode detection and specialized branch strategies."""

from app.modules.phones.conversation.base_branch import PhoneConversationBranch
from app.modules.phones.conversation.exact_product_branch import ExactProductBranch
from app.modules.phones.conversation.feature_based_branch import FeatureBasedBranch
from app.modules.phones.conversation.max_budget_branch import MaxBudgetBranch
from app.modules.phones.conversation.mode_detector import PhoneModeDetector

__all__ = [
    "ExactProductBranch",
    "FeatureBasedBranch",
    "MaxBudgetBranch",
    "PhoneConversationBranch",
    "PhoneModeDetector",
]
