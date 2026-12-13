"""Fill missing historical predictions and refresh live coverage for scheduled games."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import psycopg

from etl.common_config import load_config
from etl.jobs.prediction_updates import ridge_game_predictions as ridge
from etl.jobs.prediction_updates import update_game_predictions as legacy
from etl.jobs.prediction_updates import update_game_predictions_full as snapshots


SCHEDULE_SQL = """
SELECT id::text AS gameid, season, CAST(startdate AS date) AS gamedate,
       (startdate AT TIME ZONE 'America/New_York')::date AS feature_day,
       (lower(homeclassification) = 'fcs' OR lower(awayclassification) = 'fcs') AS is_fcs,
       completed IS TRUE AS completed, starttimetbd IS TRUE AS time_tbd,
       homepoints, awaypoints
FROM public.game_data
WHERE season >= 2021 AND week IS NOT NULL
  AND ((lower(homeclassification) = 'fbs' AND lower(awayclassification) IN ('fbs', 'fcs'))
    OR (lower(awayclassification) = 'fbs' AND lower(homeclassification) = 'fcs'))
  AND NOT (lower(btrim(coalesce(notes, ''))) ~ '^(game )?cancel(l)?ed([ .:-]|$)')
ORDER BY season, startdate, id
"""

COVERAGE_SQL = """
WITH latest AS (
    SELECT DISTINCT ON (season) game_prediction_run_id
    FROM public.game_prediction_runs
    WHERE season >= 2021 AND status = 'success' AND run_type IN ('manual', 'nightly')
    ORDER BY season, created_at DESC
)
SELECT p.gameid, p.season, r.run_type, (l.game_prediction_run_id IS NOT NULL) AS latest,
       p.model_version, r.model_version AS run_model
FROM public.game_predictions_full p
JOIN public.game_prediction_runs r USING (game_prediction_run_id)
LEFT JOIN latest l USING (game_prediction_run_id)
WHERE p.season >= 2021 AND r.status = 'success'
  AND p.homespread IS NOT NULL AND p.awayspread IS NOT NULL
  AND p.homewinprob BETWEEN 0 AND 1 AND p.awaywinprob BETWEEN 0 AND 1
  AND p.totalpred IS NULL AND r.model_version = %s
"""


def missing_games(schedule, existing, today):
    known = schedule["gamedate"].notna()
    result = (
        schedule["homepoints"].ge(0) & schedule["awaypoints"].ge(0)
        & schedule["homepoints"].ne(schedule["awaypoints"])
    )
    history = schedule[known & schedule["completed"] & result & schedule["feature_day"].lt(today)]
    future = schedule[known & ~schedule["completed"] & schedule["gamedate"].ge(today)]
    history_ok = existing["run_type"].eq("backfill")
    live_ok = existing["latest"] & existing["run_type"].isin(("manual", "nightly"))

    def uncovered(games, mask):
        fbs = set(existing.loc[mask & existing["model_version"].eq(ridge.MODEL_VERSION), "gameid"])
        fcs = set(existing.loc[mask & existing["model_version"].ne(ridge.MODEL_VERSION), "gameid"])
        covered = ((~games["is_fcs"] & games["gameid"].isin(fbs))
                   | (games["is_fcs"] & games["gameid"].isin(fcs)))
        return games[~covered]

    historical_gap = uncovered(history, history_ok)
    live_gap = uncovered(future, live_ok)
    return history, future, historical_gap, live_gap


def historical_fcs_records(modeling, games, season):
    """Apply the legacy no-market FCS models trained on earlier seasons only."""
    modeled = legacy.prepare_modeling_dataframe(modeling)
    historical = modeled[
        modeled["season"].lt(season)
        & modeled["prediction_type"].eq(legacy.FCS_PREDICTION_TYPE)
        & modeled["fbs_margin_target"].notna()
    ]
    current = modeled[modeled["id"].astype(str).isin(games["gameid"])].copy()
    features = legacy.FCS_BASE_FEATURES
    win = legacy._fit_classifier(historical, features, "fbs_win_target", "historical FCS win")
    margin = legacy._fit_regressor(historical, features, "fbs_margin_target", "historical FCS margin")
    fbs_probability = legacy._predict_probability(win, current, features)
    fbs_margin = margin.predict(current[features])
    fbs_home = current["fbs_is_home"].astype(bool)
    current["homewinprob"] = np.where(fbs_home, fbs_probability, 1 - fbs_probability)
    current["awaywinprob"] = 1 - current["homewinprob"]
    current["homespread"] = np.where(fbs_home, -fbs_margin, fbs_margin)
    current["awayspread"] = -current["homespread"]
    current["totalpred"] = None
    current["use_spread_line"] = False
    current["use_total_line"] = False
    return legacy.prediction_records(current)


def publish_history(conn, cfg, modeling, missing, today):
    if missing.empty:
        return
    records = []
    fbs = missing[~missing["is_fcs"]]
    if not fbs.empty:
        raw = ridge.run_ridge(cfg.pg_dsn, int(fbs["season"].max()), today, history=True)
        targets = modeling[modeling["id"].astype(str).isin(fbs["gameid"])]
        records.extend(ridge.ridge_records(targets, raw))
    for season, fcs in missing[missing["is_fcs"]].groupby("season", sort=True):
        records.extend(historical_fcs_records(modeling, fcs, int(season)))
    by_id = {r["gameid"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != set(missing["gameid"]):
        raise ValueError("Backfill scoring did not return one prediction for every eligible game.")
    for (season, day), group in missing.groupby(["season", "feature_day"], sort=True):
        snapshots.publish_prediction_snapshot(
            conn, records=[by_id[k] for k in group["gameid"]], current_season=int(season),
            run_date=day, run_type="backfill", etl_run_id=cfg.run_id,
            notes="BG coverage backfill. Historical reconstruction as of the start of the Eastern game day.",
            model_version=ridge.MODEL_VERSION,
        )


def publish_future(conn, cfg, modeling, scheduled, missing, today):
    for season in sorted(missing["season"].unique()):
        target_ids = set(scheduled.loc[scheduled["season"].eq(season), "gameid"])
        prior = modeling["season"].lt(season)
        # Keep completed current-season rows for the legacy FCS training mask.
        # The snapshot's live filter removes those completed before the run date.
        current_context = modeling["season"].eq(season) & pd.to_datetime(
            modeling["gamedate"]
        ).dt.date.lt(today) & modeling[["homepoints", "awaypoints"]].notna().all(axis=1)
        targets = modeling[prior | current_context | modeling["id"].astype(str).isin(target_ids)]
        snapshots.process_prediction_snapshot(
            conn, df=targets, current_season=int(season), run_date=today,
            run_type="manual", etl_run_id=cfg.run_id, notes="Scheduled game coverage refresh",
            pg_dsn=cfg.pg_dsn,
        )


def main():
    cfg = load_config()
    today = datetime.now(ZoneInfo("America/New_York")).date()
    with psycopg.connect(cfg.pg_dsn) as conn:
        conn.execute("SELECT pg_advisory_lock(2027012021)")
        snapshots.ensure_full_prediction_tables(conn)
        schedule = pd.read_sql(SCHEDULE_SQL, conn)
        existing = pd.read_sql(COVERAGE_SQL, conn, params=(ridge.MODEL_VERSION,))
        history, future, past_gap, live_gap = missing_games(schedule, existing, today)
        print(f"Coverage before: historical {len(history)-len(past_gap)}/{len(history)}; "
              f"future {len(future)-len(live_gap)}/{len(future)}.")
        if not past_gap.empty or not live_gap.empty:
            modeling = legacy.build_modeling_table(conn, max_season=int(schedule["season"].max()))
            publish_history(conn, cfg, modeling, past_gap, today)
            publish_future(conn, cfg, modeling, future, live_gap, today)
        existing = pd.read_sql(COVERAGE_SQL, conn, params=(ridge.MODEL_VERSION,))
        history, future, past_gap, live_gap = missing_games(schedule, existing, today)
        for label, population, gap in (("Backfill", history, past_gap), ("Upcoming", future, live_gap)):
            for season, games in population.groupby("season", sort=True):
                by_season = gap["season"].eq(season).sum()
                print(f"{label} {season}: {len(games)-by_season}/{len(games)} covered.")
        unknown = schedule[schedule["gamedate"].isna() & ~schedule["completed"]]
        print(f"Unplayed schedule records without a date: {len(unknown)}.")
        if not past_gap.empty or not live_gap.empty:
            raise RuntimeError(f"Missing predictions: {len(past_gap)} historical, {len(live_gap)} upcoming.")


if __name__ == "__main__":
    main()
