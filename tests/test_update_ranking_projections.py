import unittest
from datetime import date

import pandas as pd

from etl.jobs.prediction_updates import update_ranking_projections as job  # noqa: E402


class RankingProjectionTests(unittest.TestCase):
    def test_game_snapshot_uses_predictions_for_same_day_games(self):
        game_data = pd.DataFrame(
            [
                {
                    "gameid": "prior-final",
                    "season": 2026,
                    "week": 1,
                    "gamedate": date(2026, 9, 3),
                    "seasontype": "regular",
                    "conferencegame": False,
                    "hometeam": "Alpha",
                    "awayteam": "Beta",
                    "homeclassification": "fbs",
                    "awayclassification": "fbs",
                    "homeconference": "A",
                    "awayconference": "B",
                    "homepoints": 31,
                    "awaypoints": 17,
                },
                {
                    "gameid": "same-day-final",
                    "season": 2026,
                    "week": 1,
                    "gamedate": date(2026, 9, 4),
                    "seasontype": "regular",
                    "conferencegame": False,
                    "hometeam": "Gamma",
                    "awayteam": "Delta",
                    "homeclassification": "fbs",
                    "awayclassification": "fbs",
                    "homeconference": "C",
                    "awayconference": "D",
                    "homepoints": 28,
                    "awaypoints": 24,
                },
            ]
        )
        predictions = pd.DataFrame(
            [
                {
                    "gameid": "same-day-final",
                    "homewinprob": 0.73,
                },
            ]
        )

        snapshot = job.build_game_snapshot(
            game_data=game_data,
            predictions=predictions,
            run_date=date(2026, 9, 4),
        )

        by_game = snapshot.set_index("gameid")
        self.assertTrue(bool(by_game.loc["prior-final", "completed_before_run"]))
        self.assertEqual(by_game.loc["prior-final", "effective_homewinprob"], 1.0)
        self.assertFalse(bool(by_game.loc["same-day-final", "completed_before_run"]))
        self.assertEqual(by_game.loc["same-day-final", "effective_homewinprob"], 0.73)
        self.assertTrue(pd.isna(by_game.loc["same-day-final", "homepoints"]))
        self.assertTrue(pd.isna(by_game.loc["same-day-final", "awaypoints"]))

    def test_game_snapshot_requires_predictions_for_games_not_completed_before_run(self):
        game_data = pd.DataFrame(
            [
                {
                    "gameid": "same-day-unplayed",
                    "season": 2026,
                    "week": 1,
                    "gamedate": date(2026, 9, 4),
                    "seasontype": "regular",
                    "conferencegame": False,
                    "hometeam": "Alpha",
                    "awayteam": "Beta",
                    "homeclassification": "fbs",
                    "awayclassification": "fbs",
                    "homeconference": "A",
                    "awayconference": "B",
                    "homepoints": None,
                    "awaypoints": None,
                },
            ]
        )
        predictions = pd.DataFrame(columns=["gameid", "homewinprob"])

        with self.assertRaisesRegex(RuntimeError, "same-day-unplayed"):
            job.build_game_snapshot(
                game_data=game_data,
                predictions=predictions,
                run_date=date(2026, 9, 4),
            )


if __name__ == "__main__":
    unittest.main()


def _projection_fixture(*, future=False):
    games = pd.DataFrame([
        dict(gameid='conference', week=1, gamedate=date(2026, 9, 1),
             seasontype='regular', hometeam='Conference winner', awayteam='Conference loser',
             homeconference='ACC', awayconference='ACC', homeclassification='fbs',
             awayclassification='fbs', conferencegame=True, homepoints=35, awaypoints=7,
             homewinprob=1.0),
        dict(gameid='fcs', week=1, gamedate=date(2026, 9, 1),
             seasontype='regular', hometeam='Notre Dame', awayteam='FCS opponent',
             homeconference='FBS Independents', awayconference='FCS', homeclassification='fbs',
             awayclassification='fcs', conferencegame=False, homepoints=35, awaypoints=7,
             homewinprob=1.0),
    ])
    if future:
        games.loc[1, ['homepoints', 'awaypoints']] = None
        games.loc[1, 'gamedate'] = date(2026, 11, 1)
        games.loc[1, 'homewinprob'] = 0.75
    snapshot = job.build_game_snapshot(
        game_data=games.drop(columns='homewinprob'),
        predictions=games[['gameid', 'homewinprob']], run_date=date(2026, 10, 1),
    )
    return dict(
        season=2026, run_date=date(2026, 10, 1), run_type='manual', model_version='test',
        game_prediction_run_id='test', games=snapshot, rankings=pd.DataFrame(),
        advanced=pd.DataFrame(), recruiting=pd.DataFrame(), talent=pd.DataFrame(),
        returning=pd.DataFrame(), notes=None, poll_through_week=None,
    )


def test_completed_fcs_game_counts_in_ranking_resume():
    records = job.build_ranking_projection_records(**_projection_fixture())
    by_team = {r['team']: r for r in records}
    assert 'FCS opponent' not in by_team
    assert by_team['Notre Dame']['current_wins'] == 1.0
    assert by_team['Notre Dame']['current_losses'] == 0.0
    assert by_team['Notre Dame']['projected_wins'] == 1.0
    assert by_team['Notre Dame']['strength_of_schedule'] is not None


def test_unplayed_fcs_game_counts_in_expected_wins():
    records = job.build_ranking_projection_records(**_projection_fixture(future=True))
    nd = next(r for r in records if r['team'] == 'Notre Dame')
    assert nd['current_wins'] == 0.0
    assert nd['projected_wins'] == 0.75
    assert nd['projected_losses'] == 0.25


def test_independent_is_not_penalized_for_absent_conference_schedule():
    from unittest.mock import patch

    # Give perfect nonconference resume components full marks. The independent's
    # conference-win component remains zero because it cannot earn those wins.
    def percentile(values, teams, **kwargs):
        return {team: 100.0 if values.get(team) else 0.0 for team in teams}

    with patch.object(job, '_percentile_scores', side_effect=percentile):
        records = job.build_ranking_projection_records(**_projection_fixture())
    by_team = {r['team']: r for r in records}
    assert by_team['Notre Dame']['projected_conference_wins'] == 0.0
    assert by_team['Notre Dame']['projected_resume_score'] == 100.0
    assert by_team['Conference winner']['projected_resume_score'] == 100.0
