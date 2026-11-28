"""Register all SQLAlchemy tables in every entry point using this package."""

from .account import Account
from .challenge import ChallengeCandidate, ChallengeRound
from .dataset import Dataset
from .review import Review
from .run import Run

__all__ = ['Account', 'ChallengeCandidate', 'ChallengeRound', 'Dataset', 'Review', 'Run']
