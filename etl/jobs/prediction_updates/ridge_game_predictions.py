"""Run the 60-feature FBS spread model and adapt its output to the snapshot schema."""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from psycopg.conninfo import conninfo_to_dict

MODEL_VERSION = "BG.2027.Ridge"
MODEL_DIR = Path(__file__).resolve().with_name("ridge_2027")
CACHE = Path(os.getenv("BG_RIDGE_CACHE_DIR", ".ridge-cfbd-cache")).resolve()


def run_ridge(dsn: str, season: int, as_of: date, *, history: bool = False) -> pd.DataFrame:
    pg_options = conninfo_to_dict(dsn)
    env = os.environ.copy()
    for key in ("host", "port", "dbname", "user", "password", "sslmode", "channel_binding"):
        if key in pg_options:
            name = {"dbname": "PGDATABASE", "channel_binding": "PGCHANNELBINDING"}.get(
                key, f"PG{key.upper()}"
            )
            env[name] = str(pg_options[key])
    with tempfile.TemporaryDirectory(prefix="bg-ridge-") as workspace:
        result = Path(workspace) / "ridge.csv"
        args = ["Rscript", "run.R", str(season), as_of.isoformat(), str(result), str(CACHE)]
        if history:
            args.append("history")
        subprocess.run(
            args,
            cwd=MODEL_DIR,
            env=env,
            check=True,
        )
        return pd.read_csv(result, dtype={"game_id": str})


def ridge_records(games: pd.DataFrame, forecasts: pd.DataFrame) -> list[dict]:
    games = games.copy()
    games["gameid"] = games["id"].astype(str)
    scored = games.merge(
        forecasts.rename(columns={"game_id": "gameid"}),
        on="gameid",
        how="left",
        validate="one_to_one",
    )
    values = scored[["predicted_home_margin", "homewinprob"]]
    valid = np.isfinite(values).all(axis=1) & scored["homewinprob"].between(0, 1)
    if not valid.all():
        ids = ", ".join(scored.loc[~valid, "gameid"].head(8))
        raise ValueError(f"Missing or invalid {MODEL_VERSION} forecasts for games: {ids}")
    scored["homespread"] = -scored["predicted_home_margin"]
    scored["awayspread"] = scored["predicted_home_margin"]
    scored["awaywinprob"] = 1.0 - scored["homewinprob"]
    scored["totalpred"] = None
    scored["model_version"] = MODEL_VERSION
    scored["prediction_type"] = "FBS"
    scored = scored.rename(columns={"hometeam": "home_team", "awayteam": "away_team"})
    scored = scored[[
        "gameid", "season", "week", "home_team", "away_team", "homepoints", "awaypoints",
        "homespread", "awayspread", "totalpred", "homewinprob", "awaywinprob",
        "model_version", "prediction_type",
    ]]
    return scored.astype(object).where(pd.notna(scored), None).to_dict(orient="records")
