from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from etl.jobs.prediction_updates.cfp_resume import DEFAULT_WEIGHTS, frozen_power_inputs, resume_scores
from etl.jobs.prediction_updates import update_season_predictions_full as job
from etl.analysis.evaluate_cfp_resume import historical_field
from etl.analysis.replay_cfp_resume import select_many


def field_inputs(n=16):
    return dict(ranked_fbs=list(range(n)),conference_champion_row=np.zeros(n,dtype=bool),
                conferences=['FBS Independents']*n,team_names=[f'Team {i:02d}' for i in range(n)],
                ranking_scores=np.arange(n,0,-1,dtype=float),regular_season_losses=np.zeros(n,dtype=int))


def test_four_loss_at_large_excluded_but_champion_keeps_bid():
    args=field_inputs()
    args['regular_season_losses'][:2]=4
    args['conferences'][0]='SEC'
    args['conference_champion_row'][0]=True
    selected,automatic,large=job._select_cfp_field(**args)
    assert 0 in automatic and 0 in selected
    assert 1 not in selected
    assert len(selected)==len(set(selected))==12
    assert set(automatic).isdisjoint(large)
    assert all(args['regular_season_losses'][i]<4 for i in large)


def test_four_loss_notre_dame_cannot_use_top_12_guarantee():
    args=field_inputs()
    args['team_names'][0]='Notre Dame'
    args['regular_season_losses'][0]=4
    selected,automatic,_=job._select_cfp_field(**args)
    assert 0 not in selected and 0 not in automatic


def test_not_enough_eligible_teams_fails_instead_of_filling_vacancies():
    args=field_inputs()
    args['regular_season_losses'][:5]=4
    with pytest.raises(RuntimeError,match='12 unique eligible'):
        job._select_cfp_field(**args)


def test_resume_monotonicity_and_three_loss_penalty():
    score=lambda wins,losses,q=0,bad=0: resume_scores(wins,losses,.5,q,bad,.5)
    assert score(10,2)>score(9,3)>score(8,4)
    assert score(10,2,1)>=score(10,2,0)
    assert score(9,3,0,1)<=score(9,3,0,0)
    assert score(10,3)==pytest.approx(score(10,2)-DEFAULT_WEIGHTS.third_loss)


def test_frozen_power_handles_missing_ratings_ties_and_fcs():
    names=['A','B','Unknown','FCS']
    power,quality,weak=frozen_power_inputs(names,np.array([1,1,1,0],dtype=bool),
                                         {'A':{'power_score':75},'B':{'power_score':75}})
    assert power.tolist()==[.5,.5,.5,0]
    assert not quality[2] and not quality[3]
    assert not weak[2] and weak[3]
    assert np.isfinite(power).all()


def test_better_rated_opponents_earn_quality_win_credit():
    names=[str(i) for i in range(100)]
    power,quality,weak=frozen_power_inputs(names,np.ones(100,dtype=bool),
                                         {t:{'power_score':i} for i,t in enumerate(names)})
    assert quality.sum()==25 and weak.sum()==50
    assert quality[-1] and not quality[0]
    assert power[-1]==1 and power[0]==0


def test_historical_rules_do_not_apply_2026_power_champion_guarantees():
    order=[str(i) for i in range(25)]
    champions={'1','3','5','10','12','20'}
    field,automatic=historical_field(order,champions,2024,dict.fromkeys(order,0),enforce_eligibility=True)
    assert automatic==['1','3','5','10','12']
    assert '20' not in automatic
    assert historical_field(order,champions,2023,{},enforce_eligibility=False)==(order[:4],[])


def test_vectorized_replay_matches_production_with_ineligible_and_auto_teams():
    rng=np.random.default_rng(9)
    n=40
    names=['Notre Dame']+[f'Team {i:02d}' for i in range(n-1)]
    conferences=['FBS Independents']*n
    conferences[2:4]=['SEC']*2
    conferences[5:7]=['American Athletic','Mountain West']
    losses=rng.integers(0,5,size=(30,n))
    champions=np.zeros((30,n),dtype=bool)
    champions[:,[2,5,6]]=True
    scores=rng.random((30,n))
    data=dict(team_names=names,conferences=conferences,fbs_indices=np.arange(n),
              losses=losses,conference_champion=champions)
    selected,large,auto=select_many(data,scores)
    for sim in range(len(scores)):
        order=sorted(range(n),key=lambda i:(-scores[sim,i],names[i]))
        a,b,c=job._select_cfp_field(ranked_fbs=order,conference_champion_row=champions[sim],
                                   conferences=conferences,team_names=names,ranking_scores=scores[sim],
                                   regular_season_losses=losses[sim])
        assert set(a)==set(np.flatnonzero(selected[sim]))
        assert set(b)==set(np.flatnonzero(auto[sim]))
        assert set(c)==set(np.flatnonzero(large[sim]))


def _tiny_title_games():
    return pd.DataFrame([
        dict(week=1,gamedate=date(2026,9,1),seasontype='regular',hometeam='A',awayteam='B',
             homeconference='SEC',awayconference='SEC',homeclassification='fbs',awayclassification='fbs',
             homepoints=20,awaypoints=10,conferencegame=True,homewinprob=1.,notes=''),
        # Real title rows can have conferencegame=False in the source.
        dict(week=15,gamedate=date(2026,12,5),seasontype='regular',hometeam='A',awayteam='B',
             homeconference='SEC',awayconference='SEC',homeclassification='fbs',awayclassification='fbs',
             homepoints=10,awaypoints=20,conferencegame=False,homewinprob=0.,notes='SEC Championship'),
    ])


def test_completed_title_counted_once_and_does_not_add_regular_season_loss():
    captured=[]
    with patch.object(job,'_select_cfp_field',return_value=([],[],[])):
        result=job.build_season_prediction_records(_tiny_title_games(),ranking_projection={},
            ranking_model_version='test',season=2026,run_date=date(2026,12,6),run_type='manual',
            simulations=5,notes=None,rng=np.random.default_rng(3),diagnostics=captured.append)
    data=captured[0]
    a=data['team_names'].index('A');b=data['team_names'].index('B')
    assert np.all(data['losses'][:,a]==0)
    assert np.all(data['losses'][:,b]==1)
    assert np.all(data['conference_champion'][:,b])
    by_team={r['team']:r for r in result}
    assert by_team['A']['projected_wins']==1 and by_team['A']['projected_losses']==1
    assert by_team['B']['projected_wins']==1 and by_team['B']['projected_losses']==1


def test_selection_independent_of_projected_win_baseline_and_deterministic():
    games=_tiny_title_games().iloc[:1].copy()
    runs=[]
    # Deliberately change both projected-win fields without changing any result
    # or the frozen opponent ratings. CFP membership scores must not change.
    for projected in (1.,11.,11.):
        samples=[]
        lookup={t:dict(power_score=50,projected_wins=projected,projected_conference_wins=projected,
                       projected_end_cfp_score=50) for t in ['A','B']}
        with patch.object(job,'_select_cfp_field',return_value=([],[],[])):
            records=job.build_season_prediction_records(games,ranking_projection=lookup,
                ranking_model_version='test',season=2026,run_date=date(2026,10,1),run_type='manual',
                simulations=10,notes=None,rng=np.random.default_rng(2),diagnostics=samples.append)
        feature={k:samples[0][k] for k in ('wins','losses','schedule_power','quality_wins','bad_losses','power')}
        runs.append((resume_scores(**feature),records))
    assert np.array_equal(runs[0][0],runs[1][0])
    assert runs[1][1]==runs[2][1]
