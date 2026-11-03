import json
import numpy as np
import pandas as pd
import pytest

from cfb_betting.domain import normalize_quotes
from cfb_betting.features import build_features, feature_columns, quote_inputs, training_rows
from cfb_betting import models


def game(identifier, day, season=2026, **values):
    return dict(game_id=str(identifier),season=season,week=1,season_type="regular",kickoff=day,
                starttimetbd=False,completed=values.pop("completed",True),neutralsite=False,
                home_team="A",away_team="B",home_conference="SEC",away_conference="ACC",
                homeclassification="fbs",awayclassification="fbs",homepoints=21,awaypoints=14,
                home_talent=500,away_talent=400,avg_spread=-3,**values)


def test_feature_cutoffs_exclude_same_day_future_ratings_and_stats():
    games = pd.DataFrame([game(1,"2025-09-01T18:00Z",2025),game(2,"2026-09-01T18:00Z"),
        game(3,"2026-09-10T18:00Z"),game(4,"2026-09-20T18:00Z",completed=False)])
    ratings=pd.DataFrame([dict(season=2026,team=team,pull_date=day,rating=value)
        for team in ["A","B"] for day,value in [("2026-08-31",10),("2026-09-10",999),("2026-09-19",2000)]])
    stats=pd.DataFrame([dict(game_id=str(i),season=2025 if i==1 else 2026,team="A",offense_ppa=value)
                       for i,value in [(1,.1),(2,.2),(3,999)]])
    frame=build_features(games,ratings,stats,"2026-09-10T20:00Z").set_index("game_id")
    assert frame.loc["4","home_teamrankings_rating"] == 10
    assert frame.loc["4","home_season_offense_ppa"] == .2
    assert frame.loc["4","home_prior_offense_ppa"] == .1
    assert frame.loc["4","home_season_games"] == 1
    assert frame.loc["3","home_season_offense_ppa"] == .2
    assert set(training_rows(frame.reset_index(),"2026-09-10T20:00Z").game_id) == {"1","2"}
    only_target=build_features(games,ratings,stats,"2026-09-10T20:00Z",target_ids=["4"]).set_index("game_id")
    pd.testing.assert_frame_equal(frame.loc[["4"]],only_target)


def test_quote_refresh_clears_old_input_when_quote_disappears():
    frame=pd.DataFrame([dict(game_id="1",avg_spread=-4),dict(game_id="2",avg_spread=-7)])
    quotes=normalize_quotes([dict(id=1,lines=[dict(provider="A",spread=-10)])],[1,2])
    updated=quote_inputs(frame,quotes)
    assert updated.iloc[0].avg_spread == -10
    assert pd.isna(updated.iloc[1].avg_spread)


@pytest.fixture
def small_training_frame():
    rng=np.random.default_rng(42)
    rows=[]
    for season in range(2020,2026):
        for i in range(35):
            row=game(f"{season}{i:02}",f"{season}-09-{1+i%25:02}T18:00Z",season)
            for column in feature_columns("spread_advanced"):
                row[column]=rng.normal()
            row["margin_target"]=float(rng.choice([-14,-7,-3,3,7,14]))
            row["win_target"]=float(row["margin_target"]>0)
            row["kickoff"]=pd.Timestamp(row["kickoff"])
            row["feature_cutoff"]=pd.Timestamp(f"{season}-08-31")
            row["home_rating_date"]=row["away_rating_date"]=f"{season}-08-31"
            rows.append(row)
    return pd.DataFrame(rows)


def test_real_xgboost_artifacts_calibration_cache_and_refresh(small_training_frame,monkeypatch):
    # The legacy prediction test installs a fake xgboost module during collection.
    # This integration test deliberately exercises the installed implementation.
    import sys
    if "xgboost" in sys.modules and not getattr(sys.modules["xgboost"], "__file__", None):
        monkeypatch.delitem(sys.modules, "xgboost")
    monkeypatch.setattr(models,"PARAMS",dict(models.PARAMS,n_estimators=8))
    monkeypatch.setattr(models,"MIN_TRAIN",30)
    monkeypatch.setattr(models,"MIN_CALIBRATION",20)
    calibration_seasons=[]
    original_calibrator=models.fit_calibrator
    def checked_calibrator(oof):
        calibration_seasons.append(sorted(oof.season.unique().tolist()))
        return original_calibrator(oof)
    monkeypatch.setattr(models,"fit_calibrator",checked_calibrator)
    cache={}
    bundle,metrics=models.train_bundle(small_training_frame,"2026-01-01",cache_get=cache.get,cache_put=cache.__setitem__)
    assert len(bundle["models"]) == 4
    assert set(metrics) == set(bundle["models"])
    assert all(value["evaluation_seasons"] == [2023,2024,2025] for value in metrics.values())
    assert len(cache) == 16
    # Each evaluated year only sees earlier OOF targets; production calibration
    # may then use every completed holdout. This repeats for all four variants.
    assert calibration_seasons == [[2022],[2022,2023],[2022,2023,2024],[2022,2023,2024,2025]] * 4
    bundle=json.loads(json.dumps(bundle))
    target=small_training_frame.tail(1).copy()
    game_id=target.iloc[0].game_id
    quotes=normalize_quotes([dict(id=game_id,lines=[dict(provider="A",spread=-3,homeMoneyline=-120,awayMoneyline=110)])],[game_id])
    target=quote_inputs(target,quotes)
    scored=models.score_quotes(bundle,target,quotes)
    assert len(scored) == 16
    assert scored.probability.between(0,1).all()
    updated=quotes.copy()
    updated.loc[updated.market.eq("spread") & updated.side.eq("home"),"handicap"]=-14
    updated.loc[updated.market.eq("spread") & updated.side.eq("away"),"handicap"]=14
    rescored=models.score_quotes(bundle,quote_inputs(target,updated),updated)
    aware=rescored.loc[rescored.model.eq("spread")]
    assert all(row["avg_spread"] == -14 for row in aware.feature_inputs)
    assert not any("avg_spread" in row for row in rescored.loc[rescored.model.eq("teamrankings"),"feature_inputs"])
    assert not scored.loc[scored.market.eq("spread"),"probability"].equals(rescored.loc[rescored.market.eq("spread"),"probability"])


def test_future_game_targets_cannot_change_training(small_training_frame):
    before=training_rows(small_training_frame,"2024-09-10T12:00Z")
    poisoned=small_training_frame.copy()
    poisoned.loc[poisoned.kickoff.ge(pd.Timestamp("2024-09-10T00:00Z")),"margin_target"] = 99999
    after=training_rows(poisoned,"2024-09-10T12:00Z")
    pd.testing.assert_frame_equal(before,after)
