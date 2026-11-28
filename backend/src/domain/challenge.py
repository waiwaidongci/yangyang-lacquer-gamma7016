"""Model replacement tournament for lacquer drying-time estimates.

A challenge round freezes one fixed batch of touch-up work orders as the holdout
set. Candidates compete against the incumbent Gamma model on absolute error.
Candidate errors are never disclosed before the round is sealed.

Sign-flip protocol (cluster level, one prep batch = one cluster):

* per holdout order ``i`` define ``d_i(c) = |y_i - incumbent_i| - |y_i - candidate_i(c)``,
  so a positive difference means the candidate is better than the incumbent;
* every difference belonging to the same prep batch is multiplied by one shared
  sign, i.e. a whole jar is flipped together, never order by order;
* for each flip configuration record ``T_c = mean_i d_i(c)`` for every candidate
  and keep the largest across candidates, ``M = max_c T_c``;
* the multiplicity-adjusted probability for candidate ``c`` of reaching its
  observed mean improvement by chance is the share of flip configurations whose
  ``M`` reaches the observed ``T_c``. Using the per-flip maximum across all
  candidates applies a Westfall-Young style max-T adjustment to the family of
  candidates.

Only the candidate with the largest observed mean improvement whose probability
is no greater than the configured significance level can be approved. A tie at
the top or no qualifying candidate keeps the incumbent model.
"""

from dataclasses import dataclass, field

import numpy as np

from .model import chronological_split, fit_gamma
from .records import Row

# Sign flips are enumerated exactly when the number of clusters stays cheap.
MAX_EXHAUSTIVE_CLUSTERS = 16
DEFAULT_FLIP_DRAWS = 4096
DEFAULT_ALPHA_LEVEL = 0.05
# Observed improvements within this gap are treated as tied at the top.
IMPROVEMENT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class FrozenRound:
    """The immutable split and incumbent predictions of one challenge round."""

    holdout: list[Row]
    train: list[Row]
    excluded: list[Row]
    planned: list[Row]
    incumbent_alpha: float
    incumbent_predictions: list[float]
    holdout_batches: list[str]
    cluster_index: list[int]
    cluster_sizes: list[int]

    @property
    def holdout_size(self) -> int:
        return len(self.holdout)


def freeze_round(rows: list[Row], holdout_percent: float, incumbent_alpha: float) -> FrozenRound:
    """Create the fixed holdout batch and fit the incumbent once.

    Retrying a seal never calls this function again: the returned object is
    persisted with the round and keeps both the candidates and the holdout
    sample stable for every retry.
    """
    split = chronological_split(rows, holdout_percent)
    incumbent = fit_gamma(split.train, incumbent_alpha)
    predictions = incumbent.predict(split.holdout)
    batches = sorted({row["prep_batch"] for row in split.holdout})
    batch_position = {batch: index for index, batch in enumerate(batches)}
    cluster_index = [batch_position[row["prep_batch"]] for row in split.holdout]
    cluster_sizes = [0] * len(batches)
    for index in cluster_index:
        cluster_sizes[index] += 1
    return FrozenRound(
        holdout=split.holdout,
        train=split.train,
        excluded=split.excluded,
        planned=split.planned,
        incumbent_alpha=incumbent_alpha,
        incumbent_predictions=predictions,
        holdout_batches=batches,
        cluster_index=cluster_index,
        cluster_sizes=cluster_sizes,
    )


def evaluate_candidate(frozen: FrozenRound, candidate_alpha: float) -> dict:
    """Fit one candidate Gamma model on the frozen training records only.

    Holdout outcomes enter this function solely through the final error
    comparison; no candidate fitting step reads them.
    """
    fitted = fit_gamma(frozen.train, candidate_alpha)
    predictions = fitted.predict(frozen.holdout)
    actual = np.asarray([row["dry_hours"] for row in frozen.holdout], dtype=float)
    incumbent_error = np.abs(actual - np.asarray(frozen.incumbent_predictions, dtype=float))
    candidate_error = np.abs(actual - np.asarray(predictions, dtype=float))
    differences = incumbent_error - candidate_error
    return {
        "alpha": float(candidate_alpha),
        "predictions": [float(value) for value in predictions],
        "incumbent_errors": [float(value) for value in incumbent_error],
        "candidate_errors": [float(value) for value in candidate_error],
        "differences": [float(value) for value in differences],
        "candidate_mae": float(candidate_error.mean()),
        "incumbent_mae": float(incumbent_error.mean()),
        "mean_improvement": float(differences.mean()),
    }


def _flip_signs(cluster_count: int, draws: int, seed: int) -> np.ndarray:
    """Deterministic sign configurations, always including the observed one."""
    if cluster_count <= MAX_EXHAUSTIVE_CLUSTERS:
        configurations = 1 << cluster_count
        signs = np.ones((configurations, cluster_count), dtype=np.int8)
        for configuration in range(configurations):
            for cluster in range(cluster_count):
                if configuration & (1 << cluster):
                    signs[configuration, cluster] = -1
        return signs
    rng = np.random.default_rng(seed)
    sampled = rng.choice(np.array([-1, 1], dtype=np.int8), size=(draws - 1, cluster_count))
    return np.vstack((np.ones((1, cluster_count), dtype=np.int8), sampled))


@dataclass(frozen=True)
class TournamentConfig:
    alpha_level: float = DEFAULT_ALPHA_LEVEL
    flip_draws: int = DEFAULT_FLIP_DRAWS
    random_seed: int = 18344


@dataclass(frozen=True)
class CandidateStat:
    candidate_id: int
    alpha: float
    observed_improvement: float
    candidate_mae: float
    raw_probability: float
    adjusted_probability: float


@dataclass(frozen=True)
class TournamentResult:
    winner_id: int | None
    incumbent_retained: bool
    reason: str
    candidates: list[CandidateStat] = field(default_factory=list)
    cluster_count: int = 0
    cluster_sizes: list[int] = field(default_factory=list)
    flip_configurations: int = 0
    exhaustive: bool = True
    alpha_level: float = DEFAULT_ALPHA_LEVEL
    random_seed: int = 18344
    incumbent_mae: float = 0.0


def run_tournament(frozen: FrozenRound, evaluations: list[dict], candidate_ids: list[int],
                   config: TournamentConfig) -> TournamentResult:
    """Apply the cluster sign-flip max-T protocol and decide the replacement."""
    if len(evaluations) != len(candidate_ids) or not evaluations:
        raise ValueError("封榜须至少有一个已完成评估的候选。")
    cluster_count = len(frozen.holdout_batches)
    cluster_index = np.asarray(frozen.cluster_index, dtype=int)
    difference_matrix = np.asarray([evaluation["differences"] for evaluation in evaluations], dtype=float)
    observed = difference_matrix.mean(axis=1)

    signs = _flip_signs(cluster_count, config.flip_draws, config.random_seed)
    # Multiplying each order by its cluster sign flips every jar as one unit.
    order_signs = signs[:, cluster_index]
    flipped_means = (order_signs[:, np.newaxis, :] * difference_matrix[np.newaxis, :, :]).mean(axis=2)
    family_maximum = flipped_means.max(axis=1)
    configurations = signs.shape[0]

    stats = []
    for position, (candidate_id, evaluation) in enumerate(zip(candidate_ids, evaluations, strict=True)):
        threshold = observed[position]
        adjusted = float(np.count_nonzero(family_maximum >= threshold - IMPROVEMENT_TOLERANCE) / configurations)
        raw = float(np.count_nonzero(flipped_means[:, position] >= threshold - IMPROVEMENT_TOLERANCE) / configurations)
        stats.append(CandidateStat(
            candidate_id=candidate_id,
            alpha=float(evaluation["alpha"]),
            observed_improvement=float(observed[position]),
            candidate_mae=float(evaluation["candidate_mae"]),
            raw_probability=raw,
            adjusted_probability=adjusted,
        ))

    best = max(stats, key=lambda stat: stat.observed_improvement)
    tied = [
        stat for stat in stats
        if abs(stat.observed_improvement - best.observed_improvement) <= IMPROVEMENT_TOLERANCE
    ]
    incumbent_mae = float(np.mean(np.asarray(evaluations[0]["incumbent_errors"])))

    if best.observed_improvement <= IMPROVEMENT_TOLERANCE:
        winner, retained, reason = None, True, "没有候选的留出平均绝对误差优于现用模型，照旧使用现用模型。"
    elif len(tied) > 1:
        winner, retained, reason = None, True, "改善最多的候选出现并列，按规则不批准替换，照旧使用现用模型。"
    elif best.adjusted_probability > config.alpha_level:
        winner, retained, reason = (
            None, True,
            f"改善最多候选的碰巧达到概率 {best.adjusted_probability:.4f} 高于阈值 {config.alpha_level:g}，照旧使用现用模型。",
        )
    else:
        winner, retained, reason = (
            best.candidate_id, False,
            f"候选 {best.candidate_id} 平均改善 {best.observed_improvement:.4f} 小时且概率达标，批准替换现用模型。",
        )

    return TournamentResult(
        winner_id=winner,
        incumbent_retained=retained,
        reason=reason,
        candidates=stats,
        cluster_count=cluster_count,
        cluster_sizes=list(frozen.cluster_sizes),
        flip_configurations=configurations,
        exhaustive=cluster_count <= MAX_EXHAUSTIVE_CLUSTERS,
        alpha_level=config.alpha_level,
        random_seed=config.random_seed,
        incumbent_mae=incumbent_mae,
    )
