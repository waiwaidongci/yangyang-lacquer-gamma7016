"""Domain-level tests for the frozen-holdout sign-flip tournament."""

import numpy as np
import pytest

from src.domain.challenge import (
    MAX_EXHAUSTIVE_CLUSTERS,
    FrozenRound,
    TournamentConfig,
    evaluate_candidate,
    freeze_round,
    run_tournament,
)
from src.domain.fixtures import demo_rows


def _synthetic_frozen(cluster_sizes):
    batches = [f"Q-{i}" for i in range(len(cluster_sizes))]
    cluster_index = [i for i, size in enumerate(cluster_sizes) for _ in range(size)]
    orders = [
        {"id": f"K-{i}", "work_date": "2026-11-20", "prep_batch": batches[cluster],
         "record_type": "history", "film_um": 50.0, "temperature_c": 22.0, "humidity_pct": 55.0,
         "planned_hours": 12.0, "dry_hours": 10.0}
        for i, cluster in enumerate(cluster_index)
    ]
    return FrozenRound(
        holdout=orders, train=[], excluded=[], planned=[],
        incumbent_alpha=0.01, incumbent_predictions=[12.0] * len(orders),
        holdout_batches=batches, cluster_index=cluster_index, cluster_sizes=list(cluster_sizes),
    )


def _evaluation(differences, alpha=0.1):
    differences = [float(v) for v in differences]
    incumbent_errors = [1.0] * len(differences)
    candidate_errors = [1.0 - d for d in differences]
    return {
        "alpha": alpha,
        "predictions": [0.0] * len(differences),
        "incumbent_errors": incumbent_errors,
        "candidate_errors": candidate_errors,
        "differences": differences,
        "candidate_mae": float(np.mean(candidate_errors)),
        "incumbent_mae": 1.0,
        "mean_improvement": float(np.mean(differences)),
    }


def test_freeze_round_matches_chronological_split_and_is_deterministic():
    rows = demo_rows()
    first = freeze_round(rows, 25.0, 0.01)
    second = freeze_round(rows, 25.0, 0.01)
    assert len(first.holdout) == 30 and len(first.train) == 87 and len(first.excluded) == 3
    # Each prep batch maps to exactly one cluster and every order is covered.
    assert len(first.holdout_batches) == 10
    assert sorted(first.cluster_sizes) == [3] * 10
    clustered = {row["prep_batch"] for row in first.holdout}
    assert len(clustered) == 10
    for row, index in zip(first.holdout, first.cluster_index, strict=True):
        assert first.holdout_batches[index] == row["prep_batch"]
    # Re-freezing (a brand new round) reproduces the same incumbent predictions.
    assert first.incumbent_predictions == pytest.approx(second.incumbent_predictions)


def test_candidate_fits_never_read_held_out_outcomes():
    rows = demo_rows()
    frozen = freeze_round(rows, 25.0, 0.01)
    baseline = evaluate_candidate(frozen, 0.1)
    tampered = [dict(row) for row in frozen.holdout]
    for row in tampered:
        row["dry_hours"] = row["dry_hours"] * 3.0 + 7.0
    altered = FrozenRound(**{**frozen.__dict__, "holdout": tampered})
    # Fitting uses only the frozen training records, so predictions are unchanged;
    # only the error comparison moves when held-out outcomes move.
    assert evaluate_candidate(altered, 0.1)["predictions"] == pytest.approx(baseline["predictions"])
    assert evaluate_candidate(altered, 0.1)["candidate_mae"] != pytest.approx(baseline["candidate_mae"])


def test_sign_flips_keep_each_prep_batch_on_one_shared_sign():
    frozen = _synthetic_frozen([2, 1])
    differences = [0.4, -0.2, 0.8]
    result = run_tournament(frozen, [_evaluation(differences)], [11], TournamentConfig())
    # Manual enumeration of the four cluster sign configurations.
    configs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    index = frozen.cluster_index
    flipped_means = []
    for s0, s1 in configs:
        signs = [s0, s0, s1]
        assert signs[index[0]] == signs[index[1]]  # the two Q-0 orders flip together
        flipped_means.append(sum(s * d for s, d in zip(signs, differences)) / 3)
    observed = sum(differences) / 3
    expected = sum(1 for value in flipped_means if value >= observed - 1e-12) / 4
    stat = result.candidates[0]
    assert stat.raw_probability == pytest.approx(expected)
    assert stat.adjusted_probability == pytest.approx(expected)
    assert result.flip_configurations == 4 and result.exhaustive is True


def test_max_t_adjusted_probability_never_below_raw_probability():
    frozen = _synthetic_frozen([2, 2, 2])
    first = _evaluation([0.3, -0.1, 0.2, 0.4, -0.5, 0.1], alpha=0.05)
    second = _evaluation([-0.2, 0.5, 0.1, -0.3, 0.2, 0.6], alpha=0.2)
    result = run_tournament(frozen, [first, second], [1, 2], TournamentConfig())
    for stat in result.candidates:
        assert stat.adjusted_probability >= stat.raw_probability


def test_tied_best_candidate_keeps_incumbent():
    frozen = _synthetic_frozen([2, 2])
    shared = [0.3, 0.1, -0.2, 0.4]
    result = run_tournament(
        frozen, [_evaluation(shared, alpha=0.1), _evaluation(shared, alpha=0.2)], [1, 2],
        TournamentConfig(),
    )
    assert result.winner_id is None and result.incumbent_retained is True
    assert "并列" in result.reason


def test_no_candidate_beating_incumbent_keeps_incumbent():
    frozen = _synthetic_frozen([2, 2])
    result = run_tournament(
        frozen, [_evaluation([-0.3, -0.1, -0.2, -0.4])], [1], TournamentConfig(),
    )
    assert result.winner_id is None and result.incumbent_retained is True


def test_significant_improvement_is_approved_but_weak_one_is_not():
    frozen = _synthetic_frozen([2] * 10)
    strong = run_tournament(frozen, [_evaluation([1.0] * 20)], [1], TournamentConfig(alpha_level=0.05))
    # Only the all-plus configuration can reach the observed maximum: 1/1024.
    assert strong.winner_id == 1 and strong.incumbent_retained is False
    assert strong.candidates[0].adjusted_probability == pytest.approx(1 / 1024)

    # A small positive mean over noisy cluster sums is easy to reproduce by flips.
    cluster_values = [0.3] * 9 + [-2.0]
    weak_differences = [value for value in cluster_values for _ in range(2)]
    weak = run_tournament(frozen, [_evaluation(weak_differences)], [2], TournamentConfig(alpha_level=0.05))
    assert weak.winner_id is None and weak.incumbent_retained is True
    assert weak.candidates[0].adjusted_probability > 0.05
    assert weak.candidates[0].observed_improvement > 0


def test_monte_carlo_path_is_seed_reproducible_and_includes_observed_config():
    sizes = [1] * (MAX_EXHAUSTIVE_CLUSTERS + 1)
    frozen = _synthetic_frozen(sizes)
    evaluation = _evaluation([((-1) ** i) * 0.1 for i in range(len(sizes))])
    config = TournamentConfig(flip_draws=256, random_seed=18344)
    first = run_tournament(frozen, [evaluation], [1], config)
    second = run_tournament(frozen, [evaluation], [1], config)
    other = run_tournament(frozen, [evaluation], [1], TournamentConfig(flip_draws=256, random_seed=42))
    assert first.exhaustive is False and first.flip_configurations == 256
    assert first.candidates[0].adjusted_probability == second.candidates[0].adjusted_probability
    assert 0.0 < first.candidates[0].adjusted_probability <= 1.0
    assert other.random_seed == 42


def test_demo_tournament_retains_incumbent_when_significance_is_missing():
    frozen = freeze_round(demo_rows(), 25.0, 0.01)
    evaluations = [evaluate_candidate(frozen, alpha) for alpha in (0.001, 0.1, 1.0)]
    result = run_tournament(frozen, evaluations, [1, 2, 3], TournamentConfig())
    best = max(result.candidates, key=lambda stat: stat.observed_improvement)
    assert best.alpha == 0.1 and best.observed_improvement > 0
    assert result.winner_id is None and result.incumbent_retained is True
    assert best.adjusted_probability > result.alpha_level


def test_tournament_rejects_empty_candidate_set():
    frozen = _synthetic_frozen([2, 2])
    with pytest.raises(ValueError):
        run_tournament(frozen, [], [], TournamentConfig())
