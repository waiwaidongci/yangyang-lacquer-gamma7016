"""Challenge rounds: frozen holdout, blinded candidates, sealing tournament."""

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException
from sqlalchemy import select

from src.constants.workflow import CandidateStatus, ChallengeStatus, Role
from src.domain.challenge import (
    DEFAULT_ALPHA_LEVEL,
    DEFAULT_FLIP_DRAWS,
    FrozenRound,
    TournamentConfig,
    evaluate_candidate,
    freeze_round,
    run_tournament,
)
from src.models.challenge import ChallengeCandidate, ChallengeRound
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp

_SETTING_RULES = {
    'holdout_percent': (10, 40, 25),
    'incumbent_alpha': (0.001, 1, 0.01),
    'alpha_level': (0.01, 0.5, DEFAULT_ALPHA_LEVEL),
    'flip_draws': (64, 100_000, DEFAULT_FLIP_DRAWS),
    'seal_wait_seconds': (1, 3600, 600),
    'random_seed': (1, 2_147_483_647, 18344),
}
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()
_POLL_INTERVAL_SECONDS = 0.05


def _worker_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix='candidate')
        return _executor


def validate_settings(settings: dict) -> dict:
    if settings.keys() - _SETTING_RULES.keys():
        raise ValueError('存在挑战赛未定义的运行参数')
    checked = {}
    for key, (low, high, default) in _SETTING_RULES.items():
        raw = settings.get(key, default)
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            raise ValueError(f'挑战赛参数 {key} 必须是有限数字')
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'挑战赛参数 {key} 须处于 {low:g} 至 {high:g} 之间')
        if key in ('holdout_percent', 'flip_draws', 'seal_wait_seconds', 'random_seed'):
            if value != int(value):
                raise ValueError(f'挑战赛参数 {key} 必须是整数')
            value = int(value)
        checked[key] = value
    return checked


def _to_frozen(payload: dict) -> FrozenRound:
    return FrozenRound(
        holdout=payload['holdout'],
        train=payload['train'],
        excluded=payload['excluded'],
        planned=payload['planned'],
        incumbent_alpha=payload['incumbent_alpha'],
        incumbent_predictions=payload['incumbent_predictions'],
        holdout_batches=payload['holdout_batches'],
        cluster_index=payload['cluster_index'],
        cluster_sizes=payload['cluster_sizes'],
    )


def create_round(session, payload, actor) -> dict:
    settings = validate_settings(payload.settings)
    dataset = get_dataset(session, payload.dataset_id)
    created_at = utc_stamp()
    # The holdout batch and incumbent fit are frozen before any candidate enters.
    frozen = freeze_round(dataset.rows, settings['holdout_percent'], settings['incumbent_alpha'])
    round_row = ChallengeRound(
        label=payload.label, dataset_id=dataset.id, created_by=actor.id, created_at=created_at,
        status=ChallengeStatus.OPEN, settings=settings, frozen=frozen.__dict__, result=None, error=None,
    )
    session.add(round_row)
    session.commit()
    session.refresh(round_row)
    return serialize_round(round_row, [])


def _evaluate_job(round_id: int, candidate_id: int) -> None:
    # Each background job opens its own session; the request session is closed.
    from src.config.database import Session

    with Session() as session:
        candidate = session.get(ChallengeCandidate, candidate_id)
        round_row = session.get(ChallengeRound, round_id)
        if candidate is None or candidate.status != CandidateStatus.PENDING:
            return
        try:
            evaluation = evaluate_candidate(_to_frozen(round_row.frozen), candidate.alpha)
            candidate.evaluation = evaluation
            candidate.status = CandidateStatus.READY
            candidate.error = None
        except ValueError as error:
            candidate.status = CandidateStatus.FAILED
            candidate.error = str(error)
        except Exception:  # pragma: no cover - defensive worker guard
            import logging
            logging.getLogger(__name__).exception('候选评估失败')
            candidate.status = CandidateStatus.FAILED
            candidate.error = '候选评估遇到内部错误，请检查台账后重新报名。'
        session.commit()


def enroll_candidate(session, round_id: int, payload, actor) -> dict:
    round_row = session.get(ChallengeRound, round_id)
    if round_row is None:
        raise LookupError('找不到挑战赛轮次')
    if round_row.status != ChallengeStatus.OPEN:
        raise HTTPException(409, '封榜进行中或已封榜，不能再报名候选')
    existing = session.scalar(select(ChallengeCandidate).where(
        ChallengeCandidate.round_id == round_id, ChallengeCandidate.alpha == payload.alpha))
    if existing is not None:
        raise HTTPException(409, f'该轮已存在 alpha={payload.alpha} 的候选，同一留出集不重复报名')
    candidate = ChallengeCandidate(
        round_id=round_id, label=payload.label, created_by=actor.id, created_at=utc_stamp(),
        alpha=payload.alpha, status=CandidateStatus.PENDING, evaluation=None, error=None,
    )
    session.add(candidate)
    session.commit()
    session.refresh(candidate)
    _worker_executor().submit(_evaluate_job, round_id, candidate.id)
    session.refresh(round_row)
    return serialize_round(round_row, _candidates(session, round_row))


def _candidates(session, round_row: ChallengeRound) -> list[ChallengeCandidate]:
    return list(session.scalars(select(ChallengeCandidate)
                                .where(ChallengeCandidate.round_id == round_row.id)
                                .order_by(ChallengeCandidate.id)))


def _has_pending(session, round_id: int) -> bool:
    session.rollback()
    pending = session.scalar(select(ChallengeCandidate.id).where(
        ChallengeCandidate.round_id == round_id,
        ChallengeCandidate.status == CandidateStatus.PENDING).limit(1))
    return pending is not None


def _wait_until_idle(session, round_row: ChallengeRound, timeout: int) -> None:
    """Block until every accepted candidate leaves pending, honoring the timeout."""
    deadline = time.monotonic() + timeout
    while _has_pending(session, round_row.id):
        if time.monotonic() >= deadline:
            raise HTTPException(409, '已收下的候选仍未完成评估，请稍后重试封榜；重试不会更换候选或留出样本。')
        time.sleep(_POLL_INTERVAL_SECONDS)


def seal_round(session, round_id: int, actor) -> dict:
    round_row = session.get(ChallengeRound, round_id)
    if round_row is None:
        raise LookupError('找不到挑战赛轮次')

    # Sealing and enrollment run concurrently: once sealing starts, enrollment
    # is blocked by the non-open status. Retries reuse this same round record.
    if round_row.status == ChallengeStatus.SEALED:
        return serialize_round(round_row, _candidates(session, round_row))

    candidates = _candidates(session, round_row)
    if round_row.status == ChallengeStatus.OPEN:
        round_row.status = ChallengeStatus.SEALING
        round_row.error = None
        session.commit()
        session.refresh(round_row)
    elif round_row.status != ChallengeStatus.SEALING:  # pragma: no cover - guarded by enum
        raise HTTPException(409, '轮次状态不允许封榜')

    try:
        _wait_until_idle(session, round_row, round_row.settings['seal_wait_seconds'])
        candidates = _candidates(session, round_row)
        ready = [candidate for candidate in candidates if candidate.status == CandidateStatus.READY]
        if not ready:
            raise ValueError('没有完成评估的候选，按规则照旧使用现用模型。')
        config = TournamentConfig(
            alpha_level=round_row.settings['alpha_level'],
            flip_draws=round_row.settings['flip_draws'],
            random_seed=round_row.settings['random_seed'],
        )
        tournament = run_tournament(
            _to_frozen(round_row.frozen),
            [candidate.evaluation for candidate in ready],
            [candidate.id for candidate in ready],
            config,
        )
        round_row.result = _result_payload(round_row, candidates, tournament)
        round_row.status = ChallengeStatus.SEALED
        round_row.error = None
        round_row.sealed_at = utc_stamp()
        session.commit()
    except HTTPException:
        # Timeout waiting for in-flight evaluations: reopen without changing
        # candidates or the frozen holdout, then let the client retry.
        round_row.status = ChallengeStatus.OPEN
        session.commit()
        raise
    except ValueError as error:
        # A failed seal keeps the same candidates and holdout; the client retries.
        round_row.status = ChallengeStatus.OPEN
        round_row.error = str(error)
        session.commit()
        raise HTTPException(409, str(error))
    session.refresh(round_row)
    return serialize_round(round_row, _candidates(session, round_row))


def _result_payload(round_row: ChallengeRound, candidates: list[ChallengeCandidate], tournament) -> dict:
    by_id = {candidate.id: candidate for candidate in candidates}
    candidate_rows = []
    for stat in tournament.candidates:
        candidate = by_id[stat.candidate_id]
        candidate_rows.append({
            'candidate_id': stat.candidate_id,
            'label': candidate.label,
            'alpha': stat.alpha,
            'candidate_mae_hours': round(stat.candidate_mae, 6),
            'observed_mean_improvement_hours': round(stat.observed_improvement, 6),
            'raw_chance_probability': round(stat.raw_probability, 6),
            'max_t_adjusted_probability': round(stat.adjusted_probability, 6),
            'qualifies': (
                stat.candidate_id == tournament.winner_id
                and stat.adjusted_probability <= tournament.alpha_level
            ),
        })
    holdout = round_row.frozen['holdout']
    winner = by_id.get(tournament.winner_id) if tournament.winner_id is not None else None
    return {
        'decision': 'incumbent_retained' if tournament.incumbent_retained else 'candidate_approved',
        'winner_candidate_id': tournament.winner_id,
        'winner_label': winner.label if winner else None,
        'reason': tournament.reason,
        'incumbent_alpha': round_row.frozen['incumbent_alpha'],
        'incumbent_mae_hours': round(tournament.incumbent_mae, 6),
        'alpha_level': tournament.alpha_level,
        'cluster_count': tournament.cluster_count,
        'cluster_sizes': tournament.cluster_sizes,
        'flip_configurations': tournament.flip_configurations,
        'exhaustive_flips': tournament.exhaustive,
        'random_seed': tournament.random_seed,
        'candidate_table': candidate_rows,
        'holdout_orders': [
            {
                'id': row['id'],
                'work_date': row['work_date'],
                'prep_batch': row['prep_batch'],
                'dry_hours': row['dry_hours'],
                'incumbent_hours': prediction,
            }
            for row, prediction in zip(holdout, round_row.frozen['incumbent_predictions'], strict=True)
        ],
    }


def _candidate_view(candidate: ChallengeCandidate, sealed: bool) -> dict:
    view = {
        'id': candidate.id,
        'label': candidate.label,
        'alpha': candidate.alpha,
        'status': candidate.status,
        'created_at': candidate.created_at,
        'mean_improvement': None,
        'candidate_mae': None,
        'adjusted_probability': None,
        'raw_probability': None,
        'error': candidate.error,
    }
    # Per-candidate errors and improvements stay blinded until the seal.
    if sealed and candidate.status == CandidateStatus.READY and candidate.evaluation is not None:
        view['mean_improvement'] = candidate.evaluation['mean_improvement']
        view['candidate_mae'] = candidate.evaluation['candidate_mae']
    return view


def serialize_round(round_row: ChallengeRound, candidates: list[ChallengeCandidate]) -> dict:
    sealed = round_row.status == ChallengeStatus.SEALED
    probability_by_id = {}
    if sealed and round_row.result:
        probability_by_id = {
            row['candidate_id']: (row['raw_chance_probability'], row['max_t_adjusted_probability'])
            for row in round_row.result['candidate_table']
        }
    candidate_views = []
    for candidate in candidates:
        view = _candidate_view(candidate, sealed)
        if candidate.id in probability_by_id:
            raw, adjusted = probability_by_id[candidate.id]
            view['raw_probability'] = raw
            view['adjusted_probability'] = adjusted
        candidate_views.append(view)
    incumbent_mae = round_row.result['incumbent_mae_hours'] if sealed and round_row.result else None
    return {
        'id': round_row.id,
        'label': round_row.label,
        'dataset_id': round_row.dataset_id,
        'created_at': round_row.created_at,
        'sealed_at': round_row.sealed_at,
        'status': round_row.status,
        'settings': round_row.settings,
        'holdout_size': len(round_row.frozen['holdout']),
        'cluster_count': len(round_row.frozen['holdout_batches']),
        'incumbent_alpha': round_row.frozen['incumbent_alpha'],
        'incumbent_mae': incumbent_mae,
        'candidates': candidate_views,
        'result': round_row.result if sealed else None,
        'error': round_row.error,
    }


def list_rounds(session, actor):
    statement = select(ChallengeRound).order_by(ChallengeRound.id.desc()).limit(100)
    if actor.role == Role.VIEWER:
        statement = statement.where(ChallengeRound.status == ChallengeStatus.SEALED)
    rows = list(session.scalars(statement))
    return [serialize_round(row, _candidates(session, row)) for row in rows]


def get_round(session, round_id: int, actor) -> dict:
    round_row = session.get(ChallengeRound, round_id)
    if round_row is None:
        raise LookupError('找不到挑战赛轮次')
    if actor.role == Role.VIEWER and round_row.status != ChallengeStatus.SEALED:
        raise LookupError('读者仅可查看已封榜的挑战赛')
    return serialize_round(round_row, _candidates(session, round_row))
