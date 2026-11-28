import os
import tempfile

import pytest

# Point the app at an isolated SQLite file before any src.config import.
_DB_HANDLE, _DB_PATH = tempfile.mkstemp(prefix='challenge-test-', suffix='.db')
os.close(_DB_HANDLE)
os.environ['DATABASE_URL'] = f'sqlite:///{_DB_PATH}'
os.environ['JWT_SECRET'] = 'challenge-test-secret'
os.environ['SEED_DEMO'] = 'false'

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import select  # noqa: E402

from src.config.database import Base, Session, engine  # noqa: E402
from src.constants.workflow import CandidateStatus, ChallengeStatus, Role  # noqa: E402
from src.domain.fixtures import demo_rows  # noqa: E402
from src.main import app  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.models.dataset import Dataset  # noqa: E402
from src.services.catalog import add_dataset  # noqa: E402
from src.utils.security import hash_password, token_for  # noqa: E402

PASSWORDS = {
    Role.ADMIN: 'Demo-2611!',
    Role.ANALYST: 'Demo-2611!',
    Role.VIEWER: 'Demo-2611!',
}


@pytest.fixture(scope='session')
def client():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def session():
    with Session() as db:
        yield db


@pytest.fixture()
def accounts(session):
    created = {}
    for role in Role:
        email = f'{role.value}-challenge@test.local'
        account = session.scalar(select(Account).where(Account.email == email))
        if account is None:
            account = Account(email=email, role=role, password_hash=hash_password(PASSWORDS[role]))
            session.add(account)
            session.flush()
        created[role] = account
    session.commit()
    return created


@pytest.fixture()
def headers(accounts):
    def make(role):
        return {'Authorization': f'Bearer {token_for(accounts[role].id)}'}
    return make


@pytest.fixture()
def dataset(session, accounts, request):
    # A fresh dataset per test keeps rounds from bleeding across test cases.
    name = f"挑战演示台账-{request.node.name}.csv"
    existing = session.scalar(select(Dataset).where(Dataset.name == name))
    if existing is None:
        existing = add_dataset(session, name, demo_rows(), accounts[Role.ADMIN].id)
        session.commit()
    return existing


@pytest.fixture()
def open_round(client, headers, dataset):
    response = client.post(
        '/api/challenges',
        headers=headers(Role.ANALYST),
        json={'label': '十一月换型轮次', 'dataset_id': dataset.id,
              'settings': {'seal_wait_seconds': 30}},
    )
    assert response.status_code == 201, response.text
    return response.json()


def wait_for_status(client, auth_headers, round_id, expected=(CandidateStatus.READY, CandidateStatus.FAILED),
                    timeout_polls=200):
    """Poll until every candidate of a round leaves the pending state."""
    import time
    for _ in range(timeout_polls):
        payload = client.get(f'/api/challenges/{round_id}', headers=auth_headers).json()
        if all(candidate['status'] in expected for candidate in payload['candidates']):
            return payload
        time.sleep(0.05)
    raise AssertionError('候选评估未在限定时间内完成')


def enroll(client, auth_headers, round_id, alpha, label=None):
    response = client.post(
        f'/api/challenges/{round_id}/candidates',
        headers=auth_headers,
        json={'label': label or f'alpha-{alpha}', 'alpha': alpha},
    )
    assert response.status_code == 201, response.text
    return response.json()


def sealed_round(client, headers, open_round):
    round_id = open_round['id']
    wait_for_status(client, headers(Role.ANALYST), round_id)
    response = client.post(f'/api/challenges/{round_id}/seal', headers=headers(Role.ADMIN))
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['status'] == ChallengeStatus.SEALED
    return payload


# Re-exported for test modules.
__all__ = [
    'client', 'session', 'accounts', 'headers', 'dataset', 'open_round',
    'wait_for_status', 'enroll', 'sealed_round',
]
