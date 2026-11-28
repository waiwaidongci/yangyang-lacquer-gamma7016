from sqlalchemy import JSON, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class ChallengeRound(Base):
    __tablename__ = 'challenge_rounds'

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str] = mapped_column(String(140))
    dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'), index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    sealed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    settings: Mapped[dict] = mapped_column(JSON)
    # The frozen split, incumbent predictions and cluster map. Retrying a seal
    # reuses this snapshot, so candidates and holdout orders never change.
    frozen: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class ChallengeCandidate(Base):
    __tablename__ = 'challenge_candidates'

    id: Mapped[int] = mapped_column(primary_key=True)
    round_id: Mapped[int] = mapped_column(ForeignKey('challenge_rounds.id'), index=True)
    label: Mapped[str] = mapped_column(String(140))
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    alpha: Mapped[float]
    status: Mapped[str] = mapped_column(String(16), index=True)
    # Evaluation payload (predictions, per-order errors and differences) stays
    # hidden from API responses until the round is sealed.
    evaluation: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
