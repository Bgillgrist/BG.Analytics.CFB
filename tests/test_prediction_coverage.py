from datetime import date

import pandas as pd

from etl.jobs.prediction_updates.ensure_prediction_coverage import missing_games


def test_coverage_distinguishes_historical_backfills_from_latest_live_rows():
    today = date(2026, 12, 13)
    prior = date(2021, 9, 4)
    future = date(2027, 9, 4)
    names = ["past", "fcs", "upcoming", "old-upcoming", "undated"]
    dates = [prior, prior, future, future, None]
    schedule = pd.DataFrame({
        "gameid": names, "gamedate": dates, "feature_day": dates,
        "is_fcs": [False, True, False, False, False],
        "completed": [True, True, False, False, False],
        "homepoints": [21, 10, None, None, None], "awaypoints": [7, 3, None, None, None],
    })
    existing = pd.DataFrame([
        ("past", "manual", False, "BG.2027.Ridge"),
        ("fcs", "backfill", False, "old_fcs"),
        ("upcoming", "manual", True, "BG.2027.Ridge"),
        ("old-upcoming", "manual", False, "BG.2027.Ridge"),
    ], columns=["gameid", "run_type", "latest", "model_version"])
    _, _, historical, live = missing_games(schedule, existing, today)
    assert historical["gameid"].tolist() == ["past"]
    assert live["gameid"].tolist() == ["old-upcoming"]
