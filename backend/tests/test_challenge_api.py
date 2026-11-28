"""HTTP and service tests for the model-replacement challenge workflow."""

import pytest
from sqlalchemy import select

from src.constants.workflow import CandidateStatus, ChallengeStatus, Role
from src.models.challenge import ChallengeCandidate, ChallengeRound
from tests.conftest import enroll, sealed_round, wait_for_status


def test_viewer_can_only_read_sealed_rounds(client, headers, open_round):
    round_id = open_round['id']
    blocked = client.get(f'/api/challenges/{round_id}', headers=headers(Role.VIEWER))
    assert blocked.status_code == 404
    before = {row['id'] for row in client.get('/api/challenges', headers=headers(Role.VIEWER)).json()}
    assert round_id not in before

    enroll(client, headers(Role.ANALYST), round_id, 0.1)
    sealed_round(client, headers, open_round)
    visible = client.get(f'/api/challenges/{round_id}', headers=headers(Role.VIEWER))
    assert visible.status_code == 200 and visible.json()['status'] == ChallengeStatus.SEALED
    after = {row['id'] for row in client.get('/api/challenges', headers=headers(Role.VIEWER)).json()}
    assert round_id in after and all(isinstance(identifier, int) for identifier in after)


def test_candidate_errors_are_blinded_until_seal(client, headers, open_round, session):
    round_id = open_round['id']
    payload = enroll(client, headers(Role.ANALYST), round_id, 0.1)
    candidate = payload['candidates'][0]
    assert candidate['status'] == CandidateStatus.PENDING
    assert candidate['mean_improvement'] is None and candidate['candidate_mae'] is None
    assert candidate['adjusted_probability'] is None and candidate['raw_probability'] is None

    wait_for_status(client, headers(Role.ANALYST), round_id)
    payload = client.get(f'/api/challenges/{round_id}', headers=headers(Role.ANALYST)).json()
    candidate = payload['candidates'][0]
    assert candidate['status'] == CandidateStatus.READY
    # Even after evaluation finishes, pre-seal responses keep errors hidden.
    assert candidate['mean_improvement'] is None and candidate['candidate_mae'] is None
    assert payload['result'] is None

    sealed = sealed_round(client, headers, open_round)
    revealed = sealed['candidates'][0]
    assert revealed['mean_improvement'] is not None and revealed['candidate_mae'] is not None
    assert revealed['adjusted_probability'] is not None and revealed['raw_probability'] is not None
    assert sealed['result']['incumbent_mae_hours'] > 0
    # Stored evaluation exists internally but is never serialized while open.


def test_duplicate_alpha_and_writer_permissions_are_enforced(client, headers, open_round):
    round_id = open_round['id']
    enroll(client, headers(Role.ANALYST), round_id, 0.1)
    duplicate = client.post(
        f'/api/challenges/{round_id}/candidates',
        headers=headers(Role.ANALYST), json={'label': '重复', 'alpha': 0.1},
    )
    assert duplicate.status_code == 409
    forbidden = client.post(
        f'/api/challenges/{round_id}/candidates',
        headers=headers(Role.VIEWER), json={'label': '读者', 'alpha': 0.2},
    )
    assert forbidden.status_code == 403


def test_sealing_waits_for_inflight_evaluations_and_blocks_new_enrollment(client, headers, open_round):
    round_id = open_round['id']
    for alpha in (0.001, 0.01, 0.1):
        enroll(client, headers(Role.ANALYST), round_id, alpha)
    # Seal immediately while background jobs may still be pending.
    response = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ADMIN))
    assert response.status_code == 200
    sealed = response.json()
    assert sealed['status'] == ChallengeStatus.SEALED
    assert len(sealed['candidates']) == 3

    late = client.post(
        f'/api/challenges/{round_id}/candidates',
        headers=headers(Role.ANALYST), json={'label': '封榜后报名', 'alpha': 0.5},
    )
    assert late.status_code == 409
    # Re-sealing is idempotent and does not change the roster.
    again = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ADMIN)).json()
    assert again['status'] == ChallengeStatus.SEALED and len(again['candidates']) == 3


def test_retry_seal_keeps_candidates_holdout_and_incumbent_predictions(client, headers, open_round, session):
    round_id = open_round['id']
    enroll(client, headers(Role.ANALYST), round_id, 0.1)
    wait_for_status(client, headers(Role.ANALYST), round_id)

    before = session.get(ChallengeRound, round_id)
    frozen_before = dict(before.frozen)
    candidate_ids_before = {row.id for row in session.scalars(
        select(ChallengeCandidate).where(ChallengeCandidate.round_id == round_id))}

    # A tournament that retains the incumbent still seals successfully.
    sealed = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ADMIN)).json()
    assert sealed['status'] == ChallengeStatus.SEALED
    after = session.get(ChallengeRound, round_id)
    assert after.frozen == frozen_before
    assert after.frozen['incumbent_predictions'] == frozen_before['incumbent_predictions']
    assert {row.id for row in session.scalars(
        select(ChallengeCandidate).where(ChallengeCandidate.round_id == round_id))} == candidate_ids_before


def test_failed_candidate_does_not_block_tournament(client, headers, open_round, monkeypatch):
    round_id = open_round['id']
    enroll(client, headers(Role.ANALYST), round_id, 0.1)
    wait_for_status(client, headers(Role.ANALYST), round_id)

    # Force one later candidate to fail fitting; the round still seals on ready ones.
    from src.services import challenges as service

    def broken(_frozen, _alpha):
        raise ValueError('模拟拟合未收敛')

    monkeypatch.setattr(service, 'evaluate_candidate', broken)
    response = client.post(
        f'/api/challenges/{round_id}/candidates',
        headers=headers(Role.ANALYST), json={'label': '坏候选', 'alpha': 0.99},
    )
    assert response.status_code == 201
    wait_for_status(client, headers(Role.ANALYST), round_id,
                    expected=(CandidateStatus.READY, CandidateStatus.FAILED))
    sealed = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ADMIN)).json()
    assert sealed['status'] == ChallengeStatus.SEALED
    statuses = {candidate['alpha']: candidate['status'] for candidate in sealed['candidates']}
    assert statuses[0.99] == CandidateStatus.FAILED
    assert all(candidate['error'] for candidate in sealed['candidates']
               if candidate['alpha'] == 0.99)
    assert len(sealed['result']['candidate_table']) == 1


def test_seal_without_any_candidate_returns_conflict_and_round_stays_reusable(client, headers, open_round):
    round_id = open_round['id']
    response = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ADMIN))
    assert response.status_code == 409 and '现用模型' in response.json()['detail']
    payload = client.get(f'/api/challenges/{round_id}', headers=headers(Role.ANALYST)).json()
    assert payload['status'] == ChallengeStatus.OPEN
    # After the failed seal, enrolling and sealing again works on the same frozen round.
    enroll(client, headers(Role.ANALYST), round_id, 0.1)
    sealed = sealed_round(client, headers, open_round)
    assert sealed['status'] == ChallengeStatus.SEALED


def test_seal_timeout_keeps_round_open_and_frozen(client, headers, dataset, monkeypatch):
    # A round whose worker never finishes must time out without touching the freeze.
    create = client.post(
        '/api/challenges', headers=headers(Role.ANALYST),
        json={'label': '超时轮次', 'dataset_id': dataset.id, 'settings': {'seal_wait_seconds': 1}},
    )
    round_id = create.json()['id']
    frozen_before = client.get(f'/api/challenges/{round_id}', headers=headers(Role.ANALYST)).json()

    from src.services import challenges as service

    def slow(_frozen, _alpha):
        import time as _time
        _time.sleep(2)
        return evaluate_original(_frozen, _alpha)

    evaluate_original = service.evaluate_candidate
    monkeypatch.setattr(service, 'evaluate_candidate', slow)
    enroll(client, headers(Role.ANALYST), round_id, 0.1)
    response = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ADMIN))
    assert response.status_code == 409 and '重试不会更换候选' in response.json()['detail']
    payload = client.get(f'/api/challenges/{round_id}', headers=headers(Role.ANALYST)).json()
    assert payload['status'] == ChallengeStatus.OPEN
    assert payload['holdout_size'] == frozen_before['holdout_size']
    assert payload['incumbent_alpha'] == frozen_before['incumbent_alpha']
    assert len(payload['candidates']) == 1
    monkeypatch.undo()


def test_only_admin_can_seal_and_only_sealed_round_can_export(client, headers, open_round):
    round_id = open_round['id']
    enroll(client, headers(Role.ANALYST), round_id, 0.1)
    forbidden = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ANALYST))
    assert forbidden.status_code == 403
    early = client.get(f'/api/challenges/{round_id}/export/champion', headers=headers(Role.ADMIN))
    assert early.status_code == 409

    sealed = sealed_round(client, headers, open_round)
    export = client.get(f'/api/challenges/{round_id}/export/champion', headers=headers(Role.VIEWER))
    assert export.status_code == 200
    assert export.headers['content-type'].startswith('text/csv')
    body = export.text
    assert '同罐翻号 max-T 校正概率' in body and '是否获批' in body
    for row in sealed['result']['candidate_table']:
        assert str(row['candidate_id']) in body


def test_strong_candidate_is_approved_and_marked_in_export(client, headers, open_round, monkeypatch):
    round_id = open_round['id']

    from src.services import challenges as service

    def strong_candidate(frozen, _alpha):
        # Every jar improves by a large constant: only the all-plus flip can tie it.
        differences = [0.5] * frozen.holdout_size
        incumbent_errors = [1.0] * frozen.holdout_size
        candidate_errors = [0.5] * frozen.holdout_size
        return {
            'alpha': 0.02,
            'predictions': list(frozen.incumbent_predictions),
            'incumbent_errors': incumbent_errors,
            'candidate_errors': candidate_errors,
            'differences': differences,
            'candidate_mae': 0.5,
            'incumbent_mae': 1.0,
            'mean_improvement': 0.5,
        }

    monkeypatch.setattr(service, 'evaluate_candidate', strong_candidate)
    enroll(client, headers(Role.ANALYST), round_id, 0.02, label='强信号候选')
    sealed = sealed_round(client, headers, open_round)
    assert sealed['result']['decision'] == 'candidate_approved'
    row = sealed['result']['candidate_table'][0]
    assert row['qualifies'] is True
    assert row['max_t_adjusted_probability'] == pytest.approx(1 / (2 ** sealed['cluster_count']), abs=1e-6)

    export = client.get(f'/api/challenges/{round_id}/export/champion', headers=headers(Role.ADMIN))
    assert '是' in export.text and '强信号候选' in export.text


def test_round_creation_validates_settings(client, headers, dataset):
    bad = client.post(
        '/api/challenges', headers=headers(Role.ANALYST),
        json={'label': '坏参数', 'dataset_id': dataset.id, 'settings': {'holdout_percent': 9}},
    )
    assert bad.status_code in (400, 422)
    unknown = client.post(
        '/api/challenges', headers=headers(Role.ANALYST),
        json={'label': '未知参数', 'dataset_id': dataset.id, 'settings': {'unknown': 1}},
    )
    assert unknown.status_code in (400, 422)
    good = client.post(
        '/api/challenges', headers=headers(Role.ANALYST),
        json={'label': '自定义轮次', 'dataset_id': dataset.id,
              'settings': {'holdout_percent': 30, 'alpha_level': 0.1, 'random_seed': 7}},
    )
    assert good.status_code == 201
    assert good.json()['holdout_size'] > 0
