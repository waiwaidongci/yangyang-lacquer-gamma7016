from enum import StrEnum


class Role(StrEnum):
    ADMIN = 'admin'
    ANALYST = 'analyst'
    VIEWER = 'viewer'


class RunStatus(StrEnum):
    COMPLETED = 'completed'
    FAILED = 'failed'


class Decision(StrEnum):
    APPROVED = 'approved'
    REJECTED = 'rejected'


class ChallengeStatus(StrEnum):
    OPEN = 'open'
    SEALING = 'sealing'
    SEALED = 'sealed'


class CandidateStatus(StrEnum):
    PENDING = 'pending'
    READY = 'ready'
    FAILED = 'failed'
