import numpy as np
import pandas as pd
import pytest

from cfb_betting.domain import (classify_quote, decimal_odds, last_pregame, normalize_quotes,
                               performance, recommendations, settle, spread_probabilities, tier)


@pytest.mark.parametrize("edge,expected", [(-1,"No edge"),(0,"No edge"),(.01,"Slight"),
    (1.999,"Slight"),(2,"Moderate"),(4.999,"Moderate"),(5,"Strong"),(9.999,"Strong"),(10,"Very strong"),
    (np.nan,"Unavailable")])
def test_classification_boundaries(edge, expected):
    assert tier(edge) == expected


def test_odds_and_conditional_cover_edge():
    assert decimal_odds(150) == 2.5
    assert decimal_odds(-400) == 1.25
    for invalid in [None, 0, 99, -99, np.inf, "bad"]:
        assert np.isnan(decimal_odds(invalid))
    ml = classify_quote(.45, "moneyline", american=150)
    assert ml["edge_pp"] == pytest.approx(5)
    assert ml["expected_return"] == pytest.approx(.125)
    assert ml["classification"] == "Strong"
    spread = classify_quote(.522, "spread", push_probability=.1)
    assert spread["probability"] == pytest.approx(.58)
    assert spread["edge_pp"] == pytest.approx(8)
    assert spread["expected_return"] is None
    assert classify_quote(.75, "moneyline", american=-400)["classification"] == "No edge"


def test_integer_pushes_and_complementary_sides():
    win, push, loss = spread_probabilities(7, [-7, -1, 0, 1], -7)
    assert (win, push, loss) == pytest.approx((1/3,1/3,1/3))
    win, push, loss = spread_probabilities(7, [-1, 0, 1], -6.5)
    assert (win, push, loss) == pytest.approx((2/3,0,1/3))


def test_quotes_deduplicate_and_exclude_synthetic_or_invalid():
    line = dict(provider="Draft Kings", spread=-3, homeMoneyline=-120, awayMoneyline=110)
    quotes = normalize_quotes([dict(id=1, lines=[line,line,dict(line,provider="consensus")])], [1])
    assert len(quotes) == 4
    assert set(quotes.provider) == {"DraftKings"}
    assert quotes.loc[(quotes.side=="away") & (quotes.market=="spread"), "handicap"].iloc[0] == 3
    conflicting = normalize_quotes([dict(id=1,lines=[line,dict(line,spread=-4)])], [1])
    assert set(conflicting.market) == {"moneyline"}
    assert len(conflicting.attrs["quote_issues"]) == 1
    # The same ambiguous past/FCS game cannot poison an unrelated current scope.
    assert normalize_quotes([dict(id=1,lines=[line,dict(line,spread=-4)])], [2]).empty


def history_fixture():
    games = pd.DataFrame([dict(game_id="1", kickoff="2026-09-12T16:00Z",kickoff_known=True,
        homepoints=24, awaypoints=20, completed=True, season=2026, season_type="regular",week=2)])
    snapshots = pd.DataFrame([dict(run_id=run,game_id="1",source="live",status="success",as_of=time,completed_at=time)
        for run,time in [("early","2026-09-10T12:00Z"),("late","2026-09-12T15:00Z"),("post","2026-09-12T16:01Z")]])
    candidates = pd.DataFrame([dict(run_id=run,game_id="1",model="spread",market="spread",side="home",
        provider=book,handicap=line,american=None,edge_pp=edge,classification=tier(edge),probability=.5+edge/100,baseline=.5)
        for run,book,line,edge in [("early","A",-3,9),("late","A",-7,3),("late","B",-6.5,4),("post","A",-3,20)]])
    return snapshots,candidates,games


def test_history_uses_last_pregame_rating_and_line_once():
    snapshots,candidates,games = history_fixture()
    chosen = last_pregame(snapshots,candidates,games)
    assert len(chosen) == 1
    assert chosen.iloc[0].run_id == "late"
    assert chosen.iloc[0].provider == "B"
    assert chosen.iloc[0].classification == "Moderate"
    assert settle(chosen).iloc[0].result == "L"
    assert np.isnan(settle(chosen).iloc[0].units)
    assert chosen.iloc[0].snapshot_age_hours == 1


def test_missing_latest_quote_does_not_revive_older_quote():
    snapshots,candidates,games = history_fixture()
    assert last_pregame(snapshots,candidates.loc[candidates.run_id.ne("late")],games).empty


def test_last_pregame_orders_by_completion_and_keeps_changed_side_once():
    snapshots,candidates,games = history_fixture()
    snapshots.loc[snapshots.run_id.eq("early"),"completed_at"]="2026-09-12T15:30Z"
    candidates.loc[candidates.run_id.eq("early"),"side"]="away"
    candidates.loc[candidates.run_id.eq("early"),"handicap"]=3
    chosen=last_pregame(snapshots,candidates,games)
    assert len(chosen)==1 and chosen.iloc[0].side=="away"
    assert chosen.iloc[0].run_id=="early"
    assert settle(chosen).iloc[0].result=="L"


def test_better_offer_wins_probability_ties_and_away_push_is_correct():
    snapshots,candidates,games = history_fixture()
    candidates.loc[candidates.run_id.eq("late"),"edge_pp"]=4
    chosen=last_pregame(snapshots,candidates,games)
    assert chosen.iloc[0].provider=="B" and chosen.iloc[0].handicap==-6.5
    chosen["side"]="away"
    chosen["handicap"]=4
    assert settle(chosen).iloc[0].result=="Push"


def test_negative_moneyline_returns_and_pending_scores():
    base=dict(game_id="1",market="moneyline",side="away",handicap=None,
              american=-200,completed=True,homepoints=14,awaypoints=21)
    graded=settle(pd.DataFrame([base,dict(base,homepoints=24),dict(base,awaypoints=None)]))
    assert graded.result.tolist()==["W","L","Pending"]
    assert graded.units.iloc[0]==.5 and graded.units.iloc[1]==-1
    assert pd.isna(graded.units.iloc[2])


def test_completed_at_kickoff_or_unknown_kickoff_never_qualifies():
    snapshots,candidates,games = history_fixture()
    snapshots.loc[snapshots.run_id.eq("late"), "completed_at"] = "2026-09-12T16:00Z"
    assert last_pregame(snapshots,candidates,games).iloc[0].run_id == "early"
    games["kickoff_known"] = False
    assert last_pregame(snapshots,candidates,games).empty


def test_research_is_separate_and_reschedules_recheck_cutoff():
    snapshots,candidates,games = history_fixture()
    snapshots["source"] = "research"
    snapshots["completed_at"] = "2027-01-01T00:00Z"
    assert last_pregame(snapshots,candidates,games).empty
    assert last_pregame(snapshots,candidates,games,"research").iloc[0].run_id == "late"
    games["kickoff"] = "2026-09-11T00:00Z"
    assert last_pregame(snapshots,candidates,games,"research").iloc[0].run_id == "early"


def test_selection_and_settlement_are_deterministic_and_price_aware():
    base = dict(game_id="1",model="teamrankings",market="moneyline",side="home",edge_pp=5,
                probability=.6,baseline=.55,american=150,handicap=None,completed=True,homepoints=21,awaypoints=14,
                season=2026,season_type="regular",week=1,classification="Strong")
    rows = pd.DataFrame([dict(base,provider="B"),dict(base,provider="A")])
    chosen = recommendations(rows)
    assert chosen.iloc[0].provider == "A"
    outcomes = settle(chosen)
    assert outcomes.iloc[0].units == 1.5
    summary = performance(outcomes).iloc[0]
    assert summary.roi == 1.5 and summary.wins == 1
    assert 0 <= summary.rate_lower < summary.rate_upper <= 1
    cancelled = settle(pd.DataFrame([dict(base,provider="A",cancelled=True)]))
    assert cancelled.iloc[0].result == "Void" and cancelled.iloc[0].units == 0


def test_pooled_rate_not_average_of_weekly_rates():
    data=[]
    for index in range(10):
        data.append(dict(model="spread",market="spread",classification="Strong",result="W" if index < 2 else "L",
                         season=2026,season_type="regular",week=1 if index == 0 else 2,
                         probability=.6,baseline=.5,units=np.nan))
    assert performance(pd.DataFrame(data)).iloc[0].hit_rate == .2
