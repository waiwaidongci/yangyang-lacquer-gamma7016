from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.schemas.challenges import CandidateCreate, ChallengeCreate, ChallengeInfo
from src.services import challenges
from src.utils.csv_files import write_rows

router = APIRouter(prefix='/challenges')

_CHAMPION_COLUMNS = {
    'candidate_id': '候选编号',
    'label': '候选名称',
    'alpha': 'Gamma 正则系数',
    'candidate_mae_hours': '候选平均绝对误差（小时）',
    'observed_mean_improvement_hours': '实测平均改善量（小时）',
    'raw_chance_probability': '单候选碰巧达到概率',
    'max_t_adjusted_probability': '同罐翻号 max-T 校正概率',
    'qualifies': '是否获批',
}


@router.get('', response_model=list[ChallengeInfo])
def list_all(session: Db, actor: Actor):
    return challenges.list_rounds(session, actor)


@router.post('', response_model=ChallengeInfo, status_code=201)
def create(payload: ChallengeCreate, session: Db, actor: Writer):
    return challenges.create_round(session, payload, actor)


@router.get('/{round_id}', response_model=ChallengeInfo)
def detail(round_id: int, session: Db, actor: Actor):
    return challenges.get_round(session, round_id, actor)


@router.post('/{round_id}/candidates', response_model=ChallengeInfo, status_code=201)
def enroll(round_id: int, payload: CandidateCreate, session: Db, actor: Writer):
    return challenges.enroll_candidate(session, round_id, payload, actor)


@router.post('/{round_id}/seal', response_model=ChallengeInfo)
def seal(round_id: int, session: Db, actor: Admin):
    return challenges.seal_round(session, round_id, actor)


@router.get('/{round_id}/export/champion')
def export_champion(round_id: int, session: Db, actor: Actor):
    detail_payload = challenges.get_round(session, round_id, actor)
    if detail_payload['status'] != 'sealed':
        raise HTTPException(409, '封榜并完成判定后才可下载获批模型清单')
    rows = [
        {
            '候选编号': row['candidate_id'],
            '候选名称': row['label'],
            'Gamma 正则系数': row['alpha'],
            '候选平均绝对误差（小时）': row['candidate_mae_hours'],
            '实测平均改善量（小时）': row['observed_mean_improvement_hours'],
            '单候选碰巧达到概率': row['raw_chance_probability'],
            '同罐翻号 max-T 校正概率': row['max_t_adjusted_probability'],
            '是否获批': '是' if row['qualifies'] else '否',
        }
        for row in detail_payload['result']['candidate_table']
    ]
    columns = list(_CHAMPION_COLUMNS.values())
    return Response(
        write_rows(columns, rows),
        media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="challenge-{round_id}-champion.csv"'},
    )
