import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from etl.jobs.prediction_updates import ridge_game_predictions, update_game_predictions_full


class RidgeGameSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame([{
            "id": 123, "season": 2027, "week": 1, "gamedate": date(2027, 9, 4),
            "hometeam": "Home", "awayteam": "Away", "homepoints": None, "awaypoints": None,
            "homeclassification": "fbs", "awayclassification": "fbs",
        }])
        self.forecasts = pd.DataFrame([{
            "game_id": "123", "predicted_home_margin": 7.0, "homewinprob": 0.71,
        }])

    def test_snapshot_retains_database_columns_with_null_total(self):
        records = ridge_game_predictions.ridge_records(self.games, self.forecasts)
        self.assertEqual(set(records[0]), set(update_game_predictions_full.DETAIL_HASH_COLUMNS))
        self.assertEqual(records[0]["home_team"], "Home")
        self.assertEqual(records[0]["homespread"], -7.0)
        self.assertEqual(records[0]["awayspread"], 7.0)
        self.assertAlmostEqual(records[0]["awaywinprob"], 0.29)
        self.assertIsNone(records[0]["totalpred"])
        self.assertEqual(records[0]["model_version"], "BG.2027.Ridge")

    def test_missing_fbs_forecast_fails_before_snapshot(self):
        with self.assertRaisesRegex(ValueError, "123"):
            ridge_game_predictions.ridge_records(self.games, self.forecasts.iloc[:0])

    def test_current_job_writes_ridge_records_under_the_exact_version(self):
        job = update_game_predictions_full
        with patch.object(ridge_game_predictions, "run_ridge", return_value=self.forecasts) as run,              patch.object(job, "create_run") as create,              patch.object(job, "get_latest_successful_run", return_value=None),              patch.object(job, "write_changed_snapshot") as write:
            _, count, status = job.process_prediction_snapshot(
                None, df=self.games, current_season=2027,
                run_date=date(2027, 9, 1), run_type="nightly", etl_run_id="test",
                notes=None, pg_dsn="test connection",
            )
        self.assertEqual((count, status), (1, "success"))
        self.assertEqual(create.call_args.kwargs["model_version"], "BG.2027.Ridge")
        self.assertIsNone(write.call_args.kwargs["records"][0]["totalpred"])
        run.assert_called_once_with("test connection", 2027, date(2027, 9, 1))

    def test_fcs_row_uses_legacy_tag_and_null_total(self):
        job = update_game_predictions_full
        fcs = self.games.assign(awayclassification="fcs")
        old_scores = fcs.assign(
            homespread=-25.0, awayspread=25.0, homewinprob=0.94, awaywinprob=0.06,
            totalpred=50.0, prediction_type=job.FCS_PREDICTION_TYPE,
            use_spread_line=False, use_total_line=False,
        )
        with patch.object(job, "train_models_as_of", return_value=({}, fcs)),              patch.object(job, "score_current_season", return_value=old_scores),              patch.object(ridge_game_predictions, "run_ridge") as run:
            records = job._snapshot_records(fcs, 2027, "nightly", date(2027, 9, 1), None, "ridge", None)
        self.assertIsNone(records[0]["totalpred"])
        self.assertNotEqual(records[0]["model_version"], "BG.2027.Ridge")
        self.assertEqual(records[0]["homewinprob"], 0.94)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
