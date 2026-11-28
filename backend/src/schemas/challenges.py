from pydantic import BaseModel, ConfigDict, Field

from src.constants.workflow import CandidateStatus, ChallengeStatus


class ChallengeCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    dataset_id: int = Field(gt=0)
    settings: dict[str, float | int] = Field(default_factory=dict, max_length=20)


class CandidateCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    alpha: float = Field(gt=0, le=10)


class CandidateInfo(BaseModel):
    id: int
    label: str
    alpha: float
    status: CandidateStatus
    created_at: str
    # Error details only appear after the round is sealed; before that None.
    mean_improvement: float | None = None
    candidate_mae: float | None = None
    adjusted_probability: float | None = None
    raw_probability: float | None = None
    error: str | None = None


class ChallengeInfo(BaseModel):
    id: int
    label: str
    dataset_id: int
    created_at: str
    sealed_at: str | None
    status: ChallengeStatus
    settings: dict
    holdout_size: int
    cluster_count: int
    incumbent_alpha: float
    incumbent_mae: float | None
    candidates: list[CandidateInfo]
    result: dict | None = None
    error: str | None = None
