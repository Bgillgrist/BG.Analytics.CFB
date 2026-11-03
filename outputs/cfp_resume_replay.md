# CFP résumé model evaluation

Local candidate only; no database writes or deployment. The current replay uses the same 10,000 regular-season and conference-title outcomes as the earlier corrected baseline. All 324 weight combinations reuse these outcomes; ESPN and market errors do not choose the weights.

Selected weights: `{'schedule': 2.0, 'quality_win': 0.5, 'bad_loss': 0.0, 'third_loss': 1.0, 'power': 0.5}`. Wins have weight 1. Each regular-season loss beyond two subtracts the third-loss weight; four-loss teams cannot qualify at large. Title losses are separate. Power inputs are frozen; unknown FBS ratings are neutral and FCS opponents have zero schedule power.

## Historical checks

| Split | Baseline ranking error | Candidate ranking error | Baseline at-large agreement | Candidate at-large agreement |
|---|---:|---:|---:|---:|
| development | 6.52 | 5.41 | 72.2% | 83.3% |
| validation | 6.80 | 4.10 | 71.4% | 85.7% |
| holdout | 7.35 | 4.93 | 57.1% | 85.7% |

- Historical opponent power is frozen from preseason-available profiles, not today's ratings.
- Unranked committee positions are censored at 26; error includes lower bounds for false top-25 teams.
- Historical baseline is a completed-games reconstruction of v2; archived probability snapshots are unavailable.
- Historical evaluation measures committee ordering and final at-large field overlap, not Brier score or probability calibration.

## Current benchmark checks

Benchmarks are the previously collected [ESPN October 30 table](https://www.espn.com/college-football/fpi) and [BetMGM October 26 prices](https://sports.betmgm.com/en/blog/odds-to-make-college-football-playoff-bm06/). Market probabilities remove margin within each make/miss pair. These are dated observations, not live consensus.

Mean absolute percentage-point error versus ESPN (138 teams): 2.76 → 3.13.
Mean absolute percentage-point error versus market (18 teams): 12.99 → 15.86.
Pooled conditional 9–3 at-large selection: 4.86%. This is a diagnostic, not a fitted cap.

## Before and after

| Team | Baseline CFP | Candidate CFP | ESPN | Market |
|---|---:|---:|---:|---:|
| Miami | 93.12% | 98.00% | 97.3% | 92.6% |
| Indiana | 52.10% | 91.00% | 88.4% | 88.7% |
| UCLA | 52.07% | 90.64% | 50.3% | 56.6% |
| Notre Dame | 85.40% | 87.74% | 82.7% | 83.3% |
| Ohio State | 93.78% | 87.12% | 91.3% | 85.2% |
| Georgia | 59.05% | 80.57% | 78.9% | 87.2% |
| Utah | 58.47% | 74.94% | 61.0% | 59.9% |
| Wake Forest | 21.39% | 59.00% | 41.9% | 31.8% |
| BYU | 52.94% | 50.28% | 49.4% | 41.4% |
| Texas | 61.35% | 45.22% | 57.9% | 52.2% |
| New Mexico | 17.06% | 44.38% | 20.3% | — |
| Liberty | 3.20% | 36.34% | 3.8% | — |
| Alabama | 34.86% | 35.99% | 62.9% | 71.8% |
| Texas Tech | 40.82% | 35.61% | 32.7% | 31.8% |
| UTSA | 23.21% | 35.32% | 16.8% | — |
| SMU | 30.12% | 27.79% | 16.1% | — |
| Kentucky | 45.54% | 24.61% | 52.2% | 31.8% |
| Arizona | 25.75% | 23.78% | 19.4% | — |
| Tennessee | 14.13% | 19.99% | 24.3% | 23.4% |
| Houston | 30.90% | 19.43% | 18.8% | — |
| LSU | 52.13% | 18.66% | 45.2% | 56.6% |
| Oregon | 23.46% | 17.20% | 1.9% | — |
| Ole Miss | 13.13% | 15.51% | 39.4% | 50.0% |
| Oklahoma State | 9.42% | 12.38% | 7.1% | — |
| Boise State | 37.09% | 11.79% | 51.7% | 46.8% |
| Florida | 22.37% | 8.28% | 17.7% | 23.4% |
| Iowa | 4.19% | 8.10% | 4.2% | — |
| James Madison | 1.40% | 4.79% | 0.1% | — |
| Wisconsin | 3.43% | 4.69% | 9.8% | — |
| Northwestern | 16.38% | 4.62% | 19.5% | — |
| North Dakota State | 0.05% | 3.06% | 0.1% | — |
| USC | 36.56% | 2.65% | 3.7% | — |
| North Texas | 3.78% | 2.60% | 2.5% | — |
| Nebraska | 2.98% | 2.36% | 8.2% | — |
| Missouri | 7.62% | 1.89% | 5.1% | — |
| Oklahoma | 14.30% | 1.79% | 3.9% | — |
| Louisville | 1.82% | 1.68% | 1.7% | — |
| Memphis | 3.54% | 1.61% | 0.6% | — |
| UCF | 1.50% | 1.50% | 0.5% | — |
| Virginia Tech | 0.64% | 1.10% | 0.2% | — |
| Army | 2.28% | 0.97% | 0.1% | — |
| South Carolina | 1.61% | 0.68% | 1.1% | — |
| Minnesota | 3.96% | 0.66% | 0.1% | — |
| Cincinnati | 6.46% | 0.59% | 0.5% | — |
| Jacksonville State | 0.39% | 0.42% | 0.0% | — |
| App State | 0.40% | 0.36% | 0.0% | — |
| Toledo | 0.19% | 0.35% | 0.0% | — |
| Louisiana Tech | 0.00% | 0.33% | 0.9% | — |
| Baylor | 2.74% | 0.22% | 0.2% | — |
| Illinois | 1.90% | 0.19% | 0.1% | — |
| Ohio | 0.69% | 0.17% | 0.0% | — |
| South Florida | 0.23% | 0.15% | 0.0% | — |
| Oregon State | 6.84% | 0.14% | 4.6% | — |
| Pittsburgh | 0.11% | 0.12% | 0.0% | — |
| Clemson | 0.11% | 0.10% | 0.1% | — |
| Duke | 1.34% | 0.10% | 0.3% | — |
| North Carolina | 5.43% | 0.09% | 0.1% | — |
| Arizona State | 0.24% | 0.08% | 0.0% | — |
| Iowa State | 0.25% | 0.03% | 0.0% | — |
| Michigan | 4.82% | 0.03% | 0.1% | — |
| Mississippi State | 0.13% | 0.03% | 0.7% | — |
| TCU | 0.71% | 0.03% | 0.0% | — |
| Virginia | 0.03% | 0.03% | 0.0% | — |
| Kansas State | 0.02% | 0.02% | 0.0% | — |
| Louisiana | 0.00% | 0.02% | 0.0% | — |
| NC State | 0.02% | 0.02% | 0.0% | — |
| West Virginia | 0.78% | 0.02% | 0.0% | — |
| Air Force | 0.23% | 0.01% | 0.0% | — |
| Kansas | 0.35% | 0.01% | 0.0% | — |
| Miami (OH) | 0.10% | 0.01% | 0.0% | — |
| Purdue | 0.22% | 0.01% | 0.0% | — |
| Akron | 0.00% | 0.00% | 0.0% | — |
| Arkansas | 0.00% | 0.00% | 0.0% | — |
| Arkansas State | 0.00% | 0.00% | 0.0% | — |
| Auburn | 0.17% | 0.00% | 1.8% | — |
| Ball State | 0.00% | 0.00% | 0.0% | — |
| Boston College | 0.11% | 0.00% | 0.0% | — |
| Bowling Green | 0.00% | 0.00% | 0.0% | — |
| Buffalo | 0.00% | 0.00% | 0.0% | — |
| California | 0.00% | 0.00% | 0.0% | — |
| Central Michigan | 0.00% | 0.00% | 0.0% | — |
| Charlotte | 0.00% | 0.00% | 0.0% | — |
| Coastal Carolina | 0.00% | 0.00% | 0.0% | — |
| Colorado | 0.00% | 0.00% | 0.0% | — |
| Colorado State | 0.00% | 0.00% | 0.0% | — |
| Delaware | 0.00% | 0.00% | 0.0% | — |
| East Carolina | 0.00% | 0.00% | 0.0% | — |
| Eastern Michigan | 0.00% | 0.00% | 0.0% | — |
| Florida Atlantic | 0.03% | 0.00% | 0.0% | — |
| Florida International | 0.00% | 0.00% | 0.0% | — |
| Florida State | 0.01% | 0.00% | 0.0% | — |
| Fresno State | 0.00% | 0.00% | 0.0% | — |
| Georgia Southern | 1.24% | 0.00% | 0.0% | — |
| Georgia State | 0.06% | 0.00% | 0.0% | — |
| Georgia Tech | 0.00% | 0.00% | 0.0% | — |
| Hawai'i | 0.00% | 0.00% | 0.0% | — |
| Kennesaw State | 0.00% | 0.00% | 0.0% | — |
| Kent State | 0.00% | 0.00% | 0.0% | — |
| Marshall | 0.00% | 0.00% | 0.0% | — |
| Maryland | 0.00% | 0.00% | 0.0% | — |
| Massachusetts | 0.00% | 0.00% | 0.0% | — |
| Michigan State | 0.00% | 0.00% | 0.0% | — |
| Middle Tennessee | 0.00% | 0.00% | 0.0% | — |
| Missouri State | 0.00% | 0.00% | 0.0% | — |
| Navy | 0.00% | 0.00% | 0.0% | — |
| Nevada | 0.02% | 0.00% | 0.0% | — |
| New Mexico State | 0.00% | 0.00% | 0.0% | — |
| Northern Illinois | 0.00% | 0.00% | 0.0% | — |
| Old Dominion | 0.00% | 0.00% | 0.0% | — |
| Penn State | 0.00% | 0.00% | 0.0% | — |
| Rice | 0.00% | 0.00% | 0.0% | — |
| Rutgers | 0.00% | 0.00% | 0.0% | — |
| Sacramento State | 0.00% | 0.00% | 0.0% | — |
| Sam Houston | 0.00% | 0.00% | 0.0% | — |
| San Diego State | 0.00% | 0.00% | 0.0% | — |
| San José State | 0.04% | 0.00% | 0.0% | — |
| South Alabama | 1.28% | 0.00% | 0.0% | — |
| Southern Miss | 0.00% | 0.00% | 0.0% | — |
| Stanford | 0.00% | 0.00% | 0.0% | — |
| Syracuse | 0.00% | 0.00% | 0.0% | — |
| Temple | 0.00% | 0.00% | 0.0% | — |
| Texas A&M | 0.86% | 0.00% | 0.0% | — |
| Texas State | 1.70% | 0.00% | 0.0% | — |
| Troy | 0.00% | 0.00% | 0.0% | — |
| Tulane | 0.07% | 0.00% | 0.0% | — |
| Tulsa | 0.00% | 0.00% | 0.0% | — |
| UAB | 0.04% | 0.00% | 0.0% | — |
| UConn | 0.00% | 0.00% | 0.0% | — |
| UL Monroe | 0.00% | 0.00% | 0.0% | — |
| UNLV | 0.61% | 0.00% | 0.0% | — |
| UTEP | 0.00% | 0.00% | 0.0% | — |
| Utah State | 0.03% | 0.00% | 0.0% | — |
| Vanderbilt | 0.00% | 0.00% | 0.0% | — |
| Washington | 0.08% | 0.00% | 0.0% | — |
| Washington State | 0.00% | 0.00% | 0.0% | — |
| Western Kentucky | 0.00% | 0.00% | 0.0% | — |
| Western Michigan | 0.00% | 0.00% | 0.0% | — |
| Wyoming | 0.02% | 0.00% | 0.0% | — |

## Conditional selection rates

Regular-season finishes; selection includes subsequent title-game outcomes. Conditional rates based on fewer than 50 scenarios are omitted here but retained in JSON.

| Team | Record | Scenarios | CFP | At-large | Automatic |
|---|---:|---:|---:|---:|---:|
| Alabama | 7–5 | 64 | 0.0% | 0.0% | 0.0% |
| Alabama | 8–4 | 972 | 0.0% | 0.0% | 0.0% |
| Alabama | 9–3 | 5424 | 1.6% | 0.1% | 1.5% |
| Alabama | 10–2 | 3539 | 99.2% | 66.9% | 32.3% |
| Georgia | 8–4 | 235 | 0.0% | 0.0% | 0.0% |
| Georgia | 9–3 | 1650 | 4.8% | 0.1% | 4.8% |
| Georgia | 10–2 | 4287 | 97.1% | 50.7% | 46.4% |
| Georgia | 11–1 | 3813 | 100.0% | 41.4% | 58.6% |
| Indiana | 8–4 | 113 | 0.0% | 0.0% | 0.0% |
| Indiana | 9–3 | 1031 | 24.0% | 23.8% | 0.2% |
| Indiana | 10–2 | 3960 | 100.0% | 90.0% | 10.0% |
| Indiana | 11–1 | 4893 | 100.0% | 60.0% | 40.0% |
| Notre Dame | 8–4 | 121 | 0.0% | 0.0% | 0.0% |
| Notre Dame | 9–3 | 1071 | 0.0% | 0.0% | 0.0% |
| Notre Dame | 10–2 | 4200 | 99.4% | 0.0% | 99.4% |
| Notre Dame | 11–1 | 4601 | 100.0% | 0.0% | 100.0% |
| Ole Miss | 6–6 | 102 | 0.0% | 0.0% | 0.0% |
| Ole Miss | 7–5 | 1009 | 0.0% | 0.0% | 0.0% |
| Ole Miss | 8–4 | 3615 | 0.1% | 0.0% | 0.1% |
| Ole Miss | 9–3 | 3974 | 6.3% | 3.3% | 2.9% |
| Ole Miss | 10–2 | 1300 | 100.0% | 60.5% | 39.5% |
| Oregon | 5–7 | 55 | 0.0% | 0.0% | 0.0% |
| Oregon | 6–6 | 547 | 0.0% | 0.0% | 0.0% |
| Oregon | 7–5 | 2515 | 0.0% | 0.0% | 0.0% |
| Oregon | 8–4 | 5146 | 0.1% | 0.0% | 0.1% |
| Oregon | 9–3 | 1736 | 98.9% | 89.2% | 9.7% |
| USC | 6–6 | 550 | 0.0% | 0.0% | 0.0% |
| USC | 7–5 | 3967 | 0.0% | 0.0% | 0.0% |
| USC | 8–4 | 3940 | 0.0% | 0.0% | 0.0% |
| USC | 9–3 | 1395 | 8.4% | 8.2% | 0.2% |
| USC | 10–2 | 148 | 100.0% | 77.7% | 22.3% |
| Wake Forest | 7–5 | 60 | 0.0% | 0.0% | 0.0% |
| Wake Forest | 8–4 | 636 | 0.2% | 0.0% | 0.2% |
| Wake Forest | 9–3 | 2588 | 3.9% | 0.0% | 3.9% |
| Wake Forest | 10–2 | 4405 | 79.2% | 55.8% | 23.3% |
| Wake Forest | 11–1 | 2311 | 100.0% | 57.0% | 43.0% |

## Release assessment

Historical gate: True. Current benchmark gate: False.
Deployment recommended: False. Keep this as a local candidate if either gate fails.
The score fixes four-loss at-large admission and improves several prominent teams, but the bounded score family can still overrate individual three-loss resumes and weak-schedule high-win teams. Review the complete conditional table and benchmark errors rather than only the pooled 9–3 rate.
Even a passing rank/benchmark check does not establish historical probability calibration: archived as-of game forecasts and more 12-team seasons are needed. Preserve the historical holdout and do not retune on its results.

Reproduce with `python -m etl.analysis.evaluate_cfp_resume --output outputs/cfp_resume_calibration` and `python -m etl.analysis.replay_cfp_resume --snapshot outputs/cfp_resume_inputs.json --benchmarks outputs/cfp_resume_benchmarks.json --calibration outputs/cfp_resume_calibration.json`.
