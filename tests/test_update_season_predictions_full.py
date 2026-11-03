from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from etl.jobs.prediction_updates import update_season_predictions_full as job


def select_field(teams, conferences, champions):
    return job._select_cfp_field(
        ranked_fbs=list(range(len(teams))),
        conference_champion_row=np.array([team in champions for team in teams]),
        conferences=conferences,
        team_names=teams,
        ranking_scores=np.arange(len(teams), 0, -1, dtype=float),
        regular_season_losses=np.zeros(len(teams)),
    )


@pytest.mark.parametrize('conference', sorted(job.CFP_GROUP_AUTO_CONFERENCES))
def test_group_auto_bid_requires_championship(conference):
    teams = ['Highly ranked runner-up'] + [f'At large {i}' for i in range(12)] + ['Champion']
    conferences = [conference] + ['FBS Independents'] * 12 + [conference]
    seeded, automatic, at_large = select_field(teams, conferences, {'Champion'})
    assert automatic == [13]
    assert 13 in seeded
    assert 0 in at_large  # A runner-up can still qualify on ranking.
    assert len(seeded) == len(set(seeded)) == 12
    assert set(automatic).isdisjoint(at_large)


def test_group_auto_bid_uses_highest_ranked_champion_across_conferences():
    teams = ['Runner-up', 'AAC champion', 'MW champion'] + [f'Team {i}' for i in range(12)]
    conferences = ['Sun Belt', 'American Athletic', 'Mountain West'] + ['FBS Independents'] * 12
    _, automatic, _ = select_field(teams, conferences, {'AAC champion', 'MW champion'})
    assert automatic == [1]


def test_no_group_champion_does_not_create_group_auto_bid():
    teams = [f'Team {i}' for i in range(14)]
    seeded, automatic, at_large = select_field(teams, ['Sun Belt'] * 14, set())
    assert automatic == []
    assert seeded == at_large == list(range(12))


@pytest.mark.parametrize('rank', [1, 12, 13])
def test_notre_dame_top_12_guarantee(rank):
    teams = [f'Team {i}' for i in range(14)]
    teams[rank - 1] = 'Notre Dame'
    seeded, automatic, _ = select_field(teams, ['FBS Independents'] * 14, set())
    assert ((rank - 1) in seeded) == (rank <= 12)
    assert ((rank - 1) in automatic) == (rank <= 12)


def test_title_win_does_not_change_regular_season_resume():
    games = pd.DataFrame([
        dict(week=1, gamedate=date(2026, 9, 1), seasontype='regular',
             hometeam='ACC winner', awayteam='ACC runner-up',
             homeconference='ACC', awayconference='ACC',
             homeclassification='fbs', awayclassification='fbs', conferencegame=True,
             homepoints=35, awaypoints=7, homewinprob=1.0),
        dict(week=1, gamedate=date(2026, 9, 1), seasontype='regular',
             hometeam='Notre Dame', awayteam='FCS opponent',
             homeconference='FBS Independents', awayconference='FCS',
             homeclassification='fbs', awayclassification='fcs', conferencegame=False,
             homepoints=35, awaypoints=7, homewinprob=1.0),
    ])
    lookup = {
        team: dict(projected_end_cfp_score=50.0, projected_wins=wins,
                   projected_conference_wins=conference_wins)
        for team, wins, conference_wins in [
            ('ACC winner', 1.0, 1.0), ('ACC runner-up', 0.0, 0.0),
            ('Notre Dame', 1.0, 0.0), ('FCS opponent', 0.0, 0.0),
        ]
    }
    scores = {}

    def capture(**kwargs):
        scores.update(zip(kwargs['team_names'], kwargs['ranking_scores']))
        return [], [], []

    with patch.object(job, '_select_cfp_field', side_effect=capture), patch.object(
        job, 'simulate_conference_championship_game', return_value='ACC winner'
    ):
        records = job.build_season_prediction_records(
            games, ranking_projection=lookup, ranking_model_version='test',
            season=2026, run_date=date(2026, 10, 1), run_type='manual',
            simulations=1, notes=None, rng=np.random.default_rng(42),
        )
    from etl.jobs.prediction_updates.cfp_resume import DEFAULT_WEIGHTS
    # The only difference is the frozen opponent schedule power (.5 vs FCS 0).
    assert scores['ACC winner'] - scores['Notre Dame'] == pytest.approx(DEFAULT_WEIGHTS.schedule * .5)
    by_team = {r['team']: r for r in records}
    assert by_team['ACC winner']['projected_wins'] == 2.0
    assert by_team['Notre Dame']['projected_wins'] == 1.0
