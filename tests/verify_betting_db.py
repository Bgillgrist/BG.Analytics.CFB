"""Opt-in integration check against configured Neon, with unconditional rollback.

Run from the analytics repository. No test rows or schema changes are committed.
"""
import uuid
from importlib.resources import files

import pandas as pd

from etl.common_config import load_config
from cfb_betting import models, store
from cfb_betting.domain import last_pregame, normalize_quotes, settle
from cfb_betting.features import build_features, frame_hash, quote_inputs

def main():
    config=load_config()
    conn=store.connect(store.Config(config.pg_dsn))
    try:
        conn.execute(files("cfb_betting").joinpath("schema.sql").read_text())
        print("Additive schema validated in rollback transaction",flush=True)
        games,ratings,stats=store.load_inputs(conn,2025)
        print(f"Loaded {len(games)} games, {len(ratings)} ratings, {len(stats)} advanced-stat rows",flush=True)
        cutoff=pd.Timestamp("2025-09-01T00:00Z")
        frame=build_features(games,ratings,stats,cutoff)
        targets=frame.loc[frame.season.eq(2025) & frame.homeclassification.eq("fbs") & frame.awayclassification.eq("fbs") & frame.kickoff.gt(cutoff)].head(2)
        payload=store.load_historical_quotes(conn,targets.game_id.tolist())
        quotes=normalize_quotes(payload,targets.game_id)
        targets=quote_inputs(targets,quotes)
        models.PARAMS=dict(models.PARAMS,n_estimators=8)
        bundle,metrics=models.train_bundle(frame,cutoff,print,
            cache_get=lambda key:store.cache_get(conn,key),cache_put=lambda key,data:store.cache_put(conn,key,data))
        predictions=models.score_quotes(bundle,targets,quotes)
        assert len(predictions)>0
        digest=frame_hash(frame)
        model_id=store.save_model(conn,2025,"research",bundle,metrics,digest)
        run_id=str(uuid.uuid4())
        completed=store.save_snapshot(conn,run_id=run_id,season=2025,source="research",action="backtest",
            as_of=cutoff,model_id=model_id,games=targets,quotes=quotes,predictions=predictions,data_hash=digest)
        loaded=conn.execute("SELECT artifact FROM public.betting_model_bundles WHERE model_id=%s",(model_id,)).fetchone()["artifact"]
        pd.testing.assert_frame_equal(predictions,models.score_quotes(loaded,targets,quotes))
        scopes=pd.DataFrame([dict(run_id=run_id,game_id=g,source="research",status="success",as_of=cutoff,completed_at=completed) for g in targets.game_id])
        saved=predictions.assign(run_id=run_id)
        outcomes=settle(last_pregame(scopes,saved,targets,"research"))
        assert not outcomes.empty
        store.audit_outcomes(conn)
        print(f"Validated JSON artifact round-trip, {len(predictions)} classifications, {len(outcomes)} unique graded forecasts, outcome audit",flush=True)
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('cfb_betting:integration',0))")
        with store.connect(store.Config(config.pg_dsn)) as other:
            assert not other.execute("SELECT pg_try_advisory_xact_lock(hashtextextended('cfb_betting:integration',0)) AS locked").fetchone()["locked"]
        print("Verified overlapping transaction is rejected",flush=True)
    finally:
        conn.rollback()
        conn.close()
        print("Rolled back all integration changes",flush=True)

if __name__=="__main__":
    main()
