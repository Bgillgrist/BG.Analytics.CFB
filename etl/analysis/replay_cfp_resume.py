"""Replay frozen JSON inputs without database writes or new game forecasts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from etl.analysis.evaluate_cfp_resume import candidate_weights
from etl.jobs.prediction_updates.cfp_resume import DEFAULT_WEIGHTS, resume_scores
from etl.jobs.prediction_updates import update_season_predictions_full as job


def select_many(data, scores):
    """Vectorized 2026 field selection; checked against production below."""
    idx = np.asarray(data['fbs_indices'])
    values = scores[:,idx]
    losses = data['losses'][:,idx]
    champions = data['conference_champion'][:,idx]
    conferences = np.array(data['conferences'],dtype=object)[idx]
    names = np.array(data['team_names'])[idx]
    order = np.argsort(-values,axis=1,kind='stable')
    ranks = np.argsort(order,axis=1,kind='stable') + 1
    automatic = np.zeros_like(champions)
    for conference in job.CFP_POWER_AUTO_CONFERENCES:
        automatic |= champions & (conferences==conference)
    group = np.isin(conferences,list(job.CFP_GROUP_AUTO_CONFERENCES)) & champions
    best = np.argmin(np.where(group,ranks,len(idx)+1),axis=1)
    automatic[np.arange(len(values)),best] |= group.any(axis=1)
    automatic |= (names==job.NOTRE_DAME) & (ranks<=12) & (losses<4)
    eligible = (losses<4) & ~automatic
    ordered_eligible = np.take_along_axis(eligible,order,axis=1)
    slots = 12-automatic.sum(axis=1)
    ordered_large = ordered_eligible & (ordered_eligible.cumsum(axis=1)<=slots[:,None])
    large = np.zeros_like(automatic)
    np.put_along_axis(large,order,ordered_large,axis=1)
    field = automatic | large
    if not np.all(field.sum(axis=1)==12):
        raise RuntimeError('Candidate cannot produce 12 eligible teams in every scenario.')
    return field,large,automatic


def implied(odds):
    return -odds/(-odds+100) if odds<0 else 100/(odds+100)


def market_prob(pair):
    yes,no=map(implied,pair)
    return yes/(yes+no)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--benchmarks',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('outputs/cfp_resume_replay'))
    args=parser.parse_args()
    raw=json.loads(args.snapshot.read_text())
    benchmarks=json.loads(args.benchmarks.read_text())
    calibration=json.loads(args.calibration.read_text())
    assert asdict(DEFAULT_WEIGHTS)==calibration['weights'], 'Production defaults must match the locked calibration.'
    samples=[]
    records=job.build_season_prediction_records(
        pd.DataFrame(raw['games']),ranking_projection=job._ranking_projection_lookup(pd.DataFrame(raw['ranking_projection'])),
        ranking_model_version=raw['model_version'],season=raw['season'],run_date=date.fromisoformat(raw['run_date']),
        run_type='manual',simulations=10000,notes='Offline resume evaluation',rng=np.random.default_rng(raw['season']),
        diagnostics=samples.append,
    )
    data=samples[0]
    idx=data['fbs_indices']
    names=[data['team_names'][i] for i in idx]
    new={r['team']:r for r in records}
    baseline={r['team']:r for r in raw['baseline_records']}
    feature_keys=('wins','losses','schedule_power','quality_wins','bad_losses','power')
    features={k:data[k] for k in feature_keys}
    field,large,automatic=select_many(data,resume_scores(**features))
    assert np.array_equal(field,data['playoff'][:,idx])
    assert np.array_equal(large,data['cfp_at_large'][:,idx])
    assert np.array_equal(automatic,data['cfp_auto_bid'][:,idx])
    for t in names:
        for key in ('projected_wins','projected_losses','conference_champion_prob','conference_championship_game_prob'):
            assert new[t][key]==baseline[t][key], f'Upstream outcomes changed: {t} {key}'
    assert np.all(large[data['losses'][:,idx]>=4]==False)
    assert abs(sum(r['cfp_bye_prob'] for r in records)-4)<1e-9
    def mae(probabilities, source):
        return 100*float(np.mean([abs(probabilities[t]-p) for t,p in source.items()]))
    espn={t:p/100 for t,p in benchmarks['espn'].items()}
    market={t:market_prob(p) for t,p in benchmarks['market'].items()}
    old_p={t:r['playoff_prob'] for t,r in baseline.items()}
    new_p={t:r['playoff_prob'] for t,r in new.items()}
    candidate_metrics=[]
    for weights in candidate_weights():
        candidate,at_large,_=select_many(data,resume_scores(**features,weights=weights))
        probabilities=dict(zip(names,candidate.mean(axis=0)))
        nine_three=(data['wins'][:,idx]==9)&(data['losses'][:,idx]==3)
        candidate_metrics.append(dict(weights=asdict(weights),espn_mae=mae(probabilities,espn),
                                      market_mae=mae(probabilities,market),
                                      nine_three_at_large_percent=100*float(at_large[nine_three].mean())))
    result=dict(model_version=records[0]['model_version'],simulations=10000,
                baseline_espn_mae=mae(old_p,espn),candidate_espn_mae=mae(new_p,espn),
                baseline_market_mae=mae(old_p,market),candidate_market_mae=mae(new_p,market),
                historical_gate_passed=calibration['historical_gate_passed'],weights=asdict(DEFAULT_WEIGHTS),
                candidate_sensitivity=candidate_metrics,records=records,conditional=[])
    for t in names:
        i=names.index(t)
        for w,l in sorted(set(zip(data['wins'][:,idx[i]].tolist(),data['losses'][:,idx[i]].tolist()))):
            mask=(data['wins'][:,idx[i]]==w)&(data['losses'][:,idx[i]]==l)
            result['conditional'].append(dict(team=t,wins=w,losses=l,scenarios=int(mask.sum()),
                                             playoff_percent=100*float(field[mask,i].mean()),
                                             at_large_percent=100*float(large[mask,i].mean()),
                                             auto_percent=100*float(automatic[mask,i].mean())))
    nine_three=(data['wins'][:,idx]==9)&(data['losses'][:,idx]==3)
    result['pooled_nine_three_at_large_percent']=100*float(large[nine_three].mean())
    result['benchmark_gate_passed']=(result['candidate_espn_mae']<=result['baseline_espn_mae']
                                      and result['candidate_market_mae']<=result['baseline_market_mae'])
    result['deployment_recommended'] = result['historical_gate_passed'] and result['benchmark_gate_passed']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    lines=['# CFP résumé model evaluation','',
           'Local candidate only; no database writes or deployment. The current replay uses the same 10,000 regular-season and conference-title outcomes as the earlier corrected baseline. All 324 weight combinations reuse these outcomes; ESPN and market errors do not choose the weights.','',
           f"Selected weights: `{result['weights']}`. Wins have weight 1. Each regular-season loss beyond two subtracts the third-loss weight; four-loss teams cannot qualify at large. Title losses are separate. Power inputs are frozen; unknown FBS ratings are neutral and FCS opponents have zero schedule power.",'',
           '## Historical checks','',
           '| Split | Baseline ranking error | Candidate ranking error | Baseline at-large agreement | Candidate at-large agreement |',
           '|---|---:|---:|---:|---:|']
    for split in ('development','validation','holdout'):
        b,c=calibration['baseline'][split],calibration['candidate'][split]
        lines.append(f"| {split} | {b['rank_error']:.2f} | {c['rank_error']:.2f} | {100*b['at_large_agreement']:.1f}% | {100*c['at_large_agreement']:.1f}% |")
    lines+=['']+['- '+x for x in calibration['limitations']]
    lines+=['','## Current benchmark checks','',
            'Benchmarks are the previously collected [ESPN October 30 table](https://www.espn.com/college-football/fpi) and [BetMGM October 26 prices](https://sports.betmgm.com/en/blog/odds-to-make-college-football-playoff-bm06/). Market probabilities remove margin within each make/miss pair. These are dated observations, not live consensus.','',
            f"Mean absolute percentage-point error versus ESPN (138 teams): {result['baseline_espn_mae']:.2f} → {result['candidate_espn_mae']:.2f}.",
            f"Mean absolute percentage-point error versus market (18 teams): {result['baseline_market_mae']:.2f} → {result['candidate_market_mae']:.2f}.",
            f"Pooled conditional 9–3 at-large selection: {result['pooled_nine_three_at_large_percent']:.2f}%. This is a diagnostic, not a fitted cap.",'',
            '## Before and after','', '| Team | Baseline CFP | Candidate CFP | ESPN | Market |','|---|---:|---:|---:|---:|']
    for t in sorted(names,key=lambda t:-new_p[t]):
        m=f'{100*market[t]:.1f}%' if t in market else '—'
        lines.append(f'| {t} | {100*old_p[t]:.2f}% | {100*new_p[t]:.2f}% | {100*espn[t]:.1f}% | {m} |')
    lines+=['','## Conditional selection rates','',
            'Regular-season finishes; selection includes subsequent title-game outcomes. Conditional rates based on fewer than 50 scenarios are omitted here but retained in JSON.','',
            '| Team | Record | Scenarios | CFP | At-large | Automatic |','|---|---:|---:|---:|---:|---:|']
    focus={'USC','Oregon','Indiana','Alabama','Georgia','Ole Miss','Wake Forest','Notre Dame'}
    for r in result['conditional']:
        if r['team'] in focus and r['scenarios']>=50:
            lines.append(f"| {r['team']} | {r['wins']}–{r['losses']} | {r['scenarios']} | {r['playoff_percent']:.1f}% | {r['at_large_percent']:.1f}% | {r['auto_percent']:.1f}% |")
    lines+=['','## Release assessment','',
            f"Historical gate: {result['historical_gate_passed']}. Current benchmark gate: {result['benchmark_gate_passed']}.",
            f"Deployment recommended: {result['deployment_recommended']}. Keep this as a local candidate if either gate fails.",
            'The score fixes four-loss at-large admission and improves several prominent teams, but the bounded score family can still overrate individual three-loss resumes and weak-schedule high-win teams. Review the complete conditional table and benchmark errors rather than only the pooled 9–3 rate.',
            'Even a passing rank/benchmark check does not establish historical probability calibration: archived as-of game forecasts and more 12-team seasons are needed. Preserve the historical holdout and do not retune on its results.','',
            'Reproduce with `python -m etl.analysis.evaluate_cfp_resume --output outputs/cfp_resume_calibration` and `python -m etl.analysis.replay_cfp_resume --snapshot outputs/cfp_resume_inputs.json --benchmarks outputs/cfp_resume_benchmarks.json --calibration outputs/cfp_resume_calibration.json`.']
    args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','conditional','candidate_sensitivity')},indent=2))
    print('Focus:',[(t,round(100*new_p[t],2)) for t in sorted(focus)])


if __name__=='__main__':
    main()
