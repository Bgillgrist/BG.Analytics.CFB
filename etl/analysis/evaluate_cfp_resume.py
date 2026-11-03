"""Offline CFP score calibration. Reads local data; never connects to the DB.

Run: python -m etl.analysis.evaluate_cfp_resume --output outputs/cfp_resume
Development: 2015-23; selection: 2024; locked evaluation: 2025.
Only games before a poll's publication week and prior-season advanced statistics
are used. Unranked teams have censored ranks (26 or worse), not invented ranks.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from etl.jobs.prediction_updates.cfp_resume import ResumeWeights, frozen_power_inputs, ranked_indices, resume_scores
from etl.jobs.prediction_updates import update_ranking_projections as ranking


def candidate_weights():
    return [ResumeWeights(*values) for values in product(
        (0.5, 1.0, 1.5, 2.0), (0.0, 0.25, 0.5), (0.0, 0.5, 1.0),
        (1.0, 2.0, 3.0), (0.0, 0.25, 0.5),
    )]


def features_from_games(games, names, power, quality, weak):
    index = {team: i for i, team in enumerate(names)}
    wins, losses, qw, bl, sums, counts = [np.zeros(len(names)) for _ in range(6)]
    for row in games.itertuples():
        h, a = index[row.hometeam], index[row.awayteam]
        winner, loser = (h, a) if row.homepoints > row.awaypoints else (a, h)
        wins[winner] += 1
        losses[loser] += 1
        qw[winner] += quality[loser]
        bl[loser] += weak[winner]
        sums[h] += power[a]
        sums[a] += power[h]
        counts[[h, a]] += 1
    schedule = np.divide(sums, counts, out=np.zeros(len(names)), where=counts > 0)
    return dict(wins=wins, losses=losses, schedule_power=schedule,
                quality_wins=qw, bad_losses=bl, power=power)


def historical_field(order, champions, season, losses, *, enforce_eligibility):
    """Historical 4-team / 5-highest-champion 12-team rules, not 2026 rules."""
    if season < 2024:
        return order[:4], []
    autos = [t for t in order if t in champions][:5]
    rest = [t for t in order if t not in autos and (not enforce_eligibility or losses[t] < 4)]
    return autos + rest[:12-len(autos)], autos


def ranking_error(order, actual):
    positions = {team: i+1 for i, team in enumerate(order)}
    errors = [abs(positions[t] - rank) for t, rank in actual.items() if t in positions]
    # The true position of an unranked team is unknown, but putting it above
    # rank 26 has a measurable minimum error. Include that lower bound.
    errors += [26-i for i, t in enumerate(order[:25], 1) if t not in actual]
    return float(np.mean(errors))


def _old_snapshot_scores(games, names, fbs_names, support, polls, week):
    """Reconstruct v2's zero-remaining-games selection baseline at this cutoff.

    Historical game-prediction snapshots are not shipped with this dataset;
    this evaluates completed-resume ordering, not historical probability skill.
    """
    snapshot = games.copy()
    snapshot['effective_homewinprob'] = (snapshot.homepoints > snapshot.awaypoints).astype(float)
    snapshot['completed_before_run'] = True
    metrics = ranking.build_team_metrics(snapshot, names)
    scores = {}
    fields = [('current_win_pct','wp'), ('average_point_margin','margin'),
              ('strength_of_schedule','sos'), ('projected_wins','wins'),
              ('projected_conference_wins','conf')]
    pct = {alias: ranking._percentile_scores({t: metrics[t][key] for t in fbs_names}, fbs_names)
           for key, alias in fields}
    ap, previous = ranking.latest_poll_rankings(polls, poll_names=ranking.AP_POLL_NAMES, through_week=week-1)
    coaches, _ = ranking.latest_poll_rankings(polls, poll_names=ranking.COACHES_POLL_NAMES, through_week=week-1)
    cfp, _ = ranking.latest_poll_rankings(polls, poll_names=ranking.CFP_POLL_NAMES, through_week=week-1)
    for t in fbs_names:
        m = metrics[t]
        inertia = (ranking._poll_rank_to_score(ap.get(t))
                   + ranking._poll_rank_to_score(previous.get(t), unranked_score=18)
                   + ranking._poll_rank_to_score(coaches.get(t), unranked_score=18)
                   + ranking._poll_rank_to_score(cfp.get(t), unranked_score=18))/4
        resume = pct['wp'][t]*.38 + pct['margin'][t]*.22 + pct['sos'][t]*.30 + m['current_wins']*1.3 - m['current_losses']*3.5
        projected = pct['wp'][t]*.30 + pct['wins'][t]*.26 + pct['sos'][t]*.18 + 50*.12
        projected = projected + pct['conf'][t]*.14 if m['projected_conference_wins']+m['projected_conference_losses'] else projected/.86
        current = resume*.52 + support[t]['power_score']*.25 + pct['sos'][t]*.13 + inertia*.10
        base = projected*.50 + current*.25 + support[t]['power_score']*.13 + pct['sos'][t]*.07 + 50*.05
        scores[t] = base + m['projected_win_pct']*2 + (m['strength_of_schedule'] or .5)*1.5
    return scores


def build_history(data_dir):
    games = pd.read_csv(data_dir/'game_data.csv', low_memory=False)
    polls = pd.read_csv(data_dir/'rankings.csv')
    tables = [pd.read_csv(data_dir/name, low_memory=False) for name in (
        'team_advanced_season_stats.csv','team_recruiting_rankings.csv',
        'team_talent_composite.csv','team_returning_production.csv')]
    regular = games.seasontype.eq('regular') & games.homepoints.notna() & games.awaypoints.notna()
    fbs_game = games.homeclassification.eq('fbs') | games.awayclassification.eq('fbs')
    games = games[regular & fbs_game].copy()
    games['gamedate'] = pd.to_datetime(games.startdate, utc=True).dt.date
    committee = polls[polls['poll'].eq('Playoff Committee Rankings') & polls.season_type.eq('regular')]
    history = []
    for season in range(2015, 2026):
        season_games = games[games.season.eq(season)].copy()
        profiles = ranking.team_profiles(season_games)
        names = profiles.team.tolist()
        mask = profiles.classification.eq('fbs').to_numpy()
        fbs_names = profiles.loc[mask, 'team'].tolist()
        support = ranking.build_supporting_scores(
            teams=fbs_names, season=season,
            advanced=tables[0][tables[0].season < season],
            recruiting=tables[1][tables[1].year <= season],
            talent=tables[2][tables[2].year <= season],
            returning=tables[3][tables[3].season <= season],
        )
        power, quality, weak = frozen_power_inputs(names, mask, support)
        season_polls = committee[committee.season.eq(season)]
        weeks = sorted(w for w in season_polls.week.unique() if w >= 9)
        for week in weeks:
            past = season_games[season_games.week < week]
            if past.empty:
                continue
            title_mask = (past.notes.fillna('').str.contains('championship', case=False)
                          & past.homeconference.eq(past.awayconference)
                          & past.homeclassification.eq('fbs') & past.awayclassification.eq('fbs'))
            titles = past[title_mask]
            regular_games = past[~title_mask]
            features = features_from_games(regular_games, names, power, quality, weak)
            # Opponent quality uses only preseason-available profile inputs.
            actual = dict(zip(season_polls[season_polls.week.eq(week)].school,
                              season_polls[season_polls.week.eq(week)]['rank'].astype(int)))
            missing = set(actual)-set(fbs_names)
            if missing:
                raise ValueError(f'Missing ranked teams in {season} week {week}: {missing}')
            champions = {r.hometeam if r.homepoints > r.awaypoints else r.awayteam for r in titles.itertuples()}
            old = _old_snapshot_scores(regular_games, names, fbs_names, support, polls[polls.season.eq(season)], week)
            # Explicit title wins already have their own bonus in the old scorer.
            old = {t: score + (7.5 if t in champions else 0) for t, score in old.items()}
            history.append(dict(season=season, week=int(week), final=week==max(weeks),
                                names=names, indices=np.flatnonzero(mask).tolist(),
                                features=features, actual=actual, champions=champions,
                                old_order=sorted(fbs_names,key=lambda t:(-old[t],t))))
        print(f'Historical {season}: {len(weeks)} committee weeks', flush=True)
    return history


def evaluate(history, weights=None):
    errors, overlaps = [], []
    for h in history:
        if weights is None:
            order = h['old_order']
        else:
            scores = resume_scores(**h['features'], weights=weights)
            order = [h['names'][i] for i in ranked_indices(scores, h['indices'], h['names'])]
        errors.append(ranking_error(order,h['actual']))
        if h['final']:
            known_order = sorted(h['names'],key=lambda t:(h['actual'].get(t,999),t))
            losses = dict(zip(h['names'],h['features']['losses']))
            actual_field, actual_auto = historical_field(known_order,h['champions'],h['season'],losses,enforce_eligibility=False)
            predicted, predicted_auto = historical_field(order,h['champions'],h['season'],losses,enforce_eligibility=weights is not None)
            actual_large = set(actual_field)-set(actual_auto)
            predicted_large = set(predicted)-set(predicted_auto)
            overlaps.append(len(actual_large & predicted_large)/max(len(actual_large),1))
    return dict(rank_error=float(np.mean(errors)), at_large_agreement=float(np.mean(overlaps)), snapshots=len(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('Model Testing'))
    parser.add_argument('--output',type=Path,default=Path('outputs/cfp_resume'))
    args = parser.parse_args()
    history = build_history(args.data_dir)
    splits = {'development':[h for h in history if h['season']<=2023],
              'validation':[h for h in history if h['season']==2024],
              'holdout':[h for h in history if h['season']==2025]}
    candidates = []
    for w in candidate_weights():
        development = evaluate(splits['development'],w)
        validation = evaluate(splits['validation'],w)
        # No 2025 information enters candidate selection or tie breaking.
        candidates.append((validation['rank_error'], -validation['at_large_agreement'],
                           sum(v != 0 for v in asdict(w).values()), sum(asdict(w).values()),
                           tuple(asdict(w).values()), w, development, validation))
    best = min(candidates, key=lambda c:c[:5])
    weights = best[5]
    result = dict(weights=asdict(weights), candidate_count=len(candidates),
                  baseline={k:evaluate(v) for k,v in splits.items()},
                  candidate={k:evaluate(v,weights) for k,v in splits.items()},
                  limitations=[
                      'Historical opponent power is frozen from preseason-available profiles, not today\'s ratings.',
                      'Unranked committee positions are censored at 26; error includes lower bounds for false top-25 teams.',
                      'Historical baseline is a completed-games reconstruction of v2; archived probability snapshots are unavailable.',
                      'Historical evaluation measures committee ordering and final at-large field overlap, not Brier score or probability calibration.',
                  ])
    result['historical_gate_passed'] = all(
        result['candidate'][k]['rank_error'] <= result['baseline'][k]['rank_error']
        and result['candidate'][k]['at_large_agreement'] >= result['baseline'][k]['at_large_agreement']
        for k in ('validation','holdout'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
