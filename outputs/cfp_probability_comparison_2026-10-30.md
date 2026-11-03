# CFP probability comparison — October 30, 2026

Uses the corrected local 10,000-simulation replay from the preceding CFP review, based on the latest snapshot read during that review (run_date October 31, 2026). These are not the unchanged stored dashboard probabilities. No new model edits or database writes were made for this comparison.

ESPN FPI: rendered table updated October 30, 2026, https://www.espn.com/college-football/fpi . All 138 teams matched. ESPN displayed percentages sum to 1200.2% because of rounding; the model sums to 1200%.

BetMGM: published October 26, 2026, https://sports.betmgm.com/en/blog/odds-to-make-college-football-playoff-bm06/ . Eighteen teams with paired Yes/No prices. This is a dated single-book benchmark, not a live market consensus.

Market probability removes the margin proportionally within each team: p_yes / (p_yes + p_no). American odds convert as -odds / (-odds + 100) for negative prices and 100 / (odds + 100) for positive prices. Teams can qualify together, so prices are not normalized across teams.

Gaps below are percentage points: model minus benchmark. Missing market quotes are unavailable, not zero. ESPN displayed 0.0% values are rounded, not proof of impossibility.

## Interpretation and selection-score diagnostics

The main shared disagreements are Indiana, Alabama, Georgia, and Ole Miss below both benchmarks. USC and Oregon are the largest model-over-ESPN gaps. These are model diagnostics, not evidence that the discrepancies represent profitable bets.

Several expected win totals are very close to ESPN despite large playoff differences: USC 7.67 versus ESPN 7.7; Alabama 9.37 versus 9.4; Georgia 10.60 versus 10.6; Ole Miss 8.60 versus 8.5. Both win figures include possible conference championship games. This suggests that the playoff selection score deserves a separate audit from game probabilities. It does not prove that every game-level forecast agrees.

A second 10,000-simulation replay with the same seed captured selection rates conditional on each team's regular-season finish. CFP selection still includes any subsequent conference championship result.

| Team | Regular-season finish | Simulations with this finish | Selected for CFP within these simulations |
|---|---:|---:|---:|
| USC | 8–4 | 3,940 | 53.6% |
| USC | 9–3 | 1,395 | 100.0% |
| Oregon | 9–3 | 1,736 | 99.9% |
| Indiana | 10–2 | 3,960 | 10.1% |
| Alabama | 9–3 | 5,424 | 1.5% |
| Georgia | 10–2 | 4,287 | 47.0% |
| Wake Forest | 11–1 | 2,311 | 43.7% |

These are the local model's conditional probabilities; ESPN's corresponding conditional probabilities were not available. Different schedules and title-game outcomes matter, but the pattern is a strong reason to inspect the ranking baseline and the reward for outperforming projected wins. The current selector adds 8.5 points per win above a team's own expected wins, rather than rebuilding a full absolute resume for each simulated season.

Notre Dame is now close to both benchmarks: local 85.4%, ESPN 82.7%, BetMGM margin-adjusted 83.3%. The previous 0% issue is not used in the comparison.

Priority for further review: (1) USC/Oregon selection scores; (2) Indiana/Georgia/Alabama/Ole Miss at-large selection; (3) Wake Forest's dependence on the ACC automatic bid; (4) Boise State's game and conference-title forecasts, where projected wins also differ (9.75 locally versus ESPN 11.0).

## Largest discrepancies

| Team | Corrected model | ESPN FPI | BetMGM margin-adjusted | Model − ESPN | Model − market |
|---|---:|---:|---:|---:|---:|
| Alabama | 34.9% | 62.9% | 71.8% | -28.0 | -37.0 |
| Ole Miss | 13.1% | 39.4% | 50.0% | -26.3 | -36.9 |
| Indiana | 52.1% | 88.4% | 88.7% | -36.3 | -36.6 |
| USC | 36.6% | 3.7% | — | +32.9 | — |
| Georgia | 59.1% | 78.9% | 87.2% | -19.9 | -28.2 |
| Oregon | 23.5% | 1.9% | — | +21.6 | — |
| Wake Forest | 21.4% | 41.9% | 31.8% | -20.5 | -10.4 |
| Boise State | 37.1% | 51.7% | 46.8% | -14.6 | -9.7 |
| SMU | 30.1% | 16.1% | — | +14.0 | — |
| Kentucky | 45.5% | 52.2% | 31.8% | -6.7 | +13.7 |
| Houston | 30.9% | 18.8% | — | +12.1 | — |
| BYU | 52.9% | 49.4% | 41.4% | +3.5 | +11.5 |
| Oklahoma | 14.3% | 3.9% | — | +10.4 | — |
| Tennessee | 14.1% | 24.3% | 23.4% | -10.2 | -9.2 |
| Texas | 61.4% | 57.9% | 52.2% | +3.5 | +9.2 |
| Texas Tech | 40.8% | 32.7% | 31.8% | +8.1 | +9.0 |
| Ohio State | 93.8% | 91.3% | 85.2% | +2.5 | +8.5 |
| LSU | 52.1% | 45.2% | 56.6% | +6.9 | -4.4 |
| UTSA | 23.2% | 16.8% | — | +6.4 | — |
| Wisconsin | 3.4% | 9.8% | — | -6.4 | — |

## All quoted betting markets

| Team | Make odds | Miss odds | Raw make implied | Margin-adjusted make | Corrected model | Gap (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Alabama | -300 | +240 | 75.0% | 71.8% | 34.9% | -37.0 |
| Ole Miss | -110 | -110 | 52.4% | 50.0% | 13.1% | -36.9 |
| Indiana | -1200 | +750 | 92.3% | 88.7% | 52.1% | -36.6 |
| Georgia | -1000 | +650 | 90.9% | 87.2% | 59.1% | -28.2 |
| Kentucky | +200 | -250 | 33.3% | 31.8% | 45.5% | +13.7 |
| BYU | +130 | -160 | 43.5% | 41.4% | 52.9% | +11.5 |
| Wake Forest | +200 | -250 | 33.3% | 31.8% | 21.4% | -10.4 |
| Boise State | +105 | -125 | 48.8% | 46.8% | 37.1% | -9.7 |
| Tennessee | +310 | -400 | 24.4% | 23.4% | 14.1% | -9.2 |
| Texas | -120 | +100 | 54.5% | 52.2% | 61.4% | +9.2 |
| Texas Tech | +200 | -250 | 33.3% | 31.8% | 40.8% | +9.0 |
| Ohio State | -800 | +550 | 88.9% | 85.2% | 93.8% | +8.5 |
| UCLA | -145 | +120 | 59.2% | 56.6% | 52.1% | -4.5 |
| LSU | -145 | +120 | 59.2% | 56.6% | 52.1% | -4.4 |
| Notre Dame | -650 | +475 | 86.7% | 83.3% | 85.4% | +2.1 |
| Utah | -165 | +140 | 62.3% | 59.9% | 58.5% | -1.4 |
| Florida | +310 | -400 | 24.4% | 23.4% | 22.4% | -1.0 |
| Miami | -3000 | +1200 | 96.8% | 92.6% | 93.1% | +0.5 |

## All teams versus ESPN FPI

| Team | Model CFP | ESPN CFP | Gap (pp) | Model projected wins, including conference title games | Model conference title |
|---|---:|---:|---:|---:|---:|
| Indiana | 52.10% | 88.4% | -36.30 | 10.60 | 23.54% |
| USC | 36.56% | 3.7% | +32.86 | 7.67 | 0.36% |
| Alabama | 34.86% | 62.9% | -28.04 | 9.37 | 12.26% |
| Ole Miss | 13.13% | 39.4% | -26.27 | 8.60 | 6.33% |
| Oregon | 23.46% | 1.9% | +21.56 | 7.81 | 1.72% |
| Wake Forest | 21.39% | 41.9% | -20.51 | 10.04 | 21.23% |
| Georgia | 59.05% | 78.9% | -19.85 | 10.60 | 43.05% |
| Boise State | 37.09% | 51.7% | -14.61 | 9.75 | 58.50% |
| SMU | 30.12% | 16.1% | +14.02 | 8.95 | 14.25% |
| Houston | 30.90% | 18.8% | +12.10 | 9.23 | 11.47% |
| Oklahoma | 14.30% | 3.9% | +10.40 | 6.59 | 1.48% |
| Tennessee | 14.13% | 24.3% | -10.17 | 8.80 | 6.33% |
| Texas Tech | 40.82% | 32.7% | +8.12 | 9.36 | 12.14% |
| LSU | 52.13% | 45.2% | +6.93 | 8.43 | 5.69% |
| Kentucky | 45.54% | 52.2% | -6.66 | 8.51 | 5.91% |
| UTSA | 23.21% | 16.8% | +6.41 | 10.41 | 50.63% |
| Wisconsin | 3.43% | 9.8% | -6.37 | 8.40 | 3.10% |
| Arizona | 25.75% | 19.4% | +6.35 | 8.89 | 9.49% |
| Cincinnati | 6.46% | 0.5% | +5.96 | 6.97 | 0.24% |
| North Carolina | 5.43% | 0.1% | +5.33 | 6.43 | 0.09% |
| Nebraska | 2.98% | 8.2% | -5.22 | 7.73 | 0.04% |
| Michigan | 4.82% | 0.1% | +4.72 | 6.31 | 0.00% |
| Florida | 22.37% | 17.7% | +4.67 | 8.22 | 5.61% |
| Miami | 93.12% | 97.3% | -4.18 | 11.66 | 62.11% |
| Minnesota | 3.96% | 0.1% | +3.86 | 6.29 | 0.12% |
| BYU | 52.94% | 49.4% | +3.54 | 9.59 | 17.51% |
| Texas | 61.35% | 57.9% | +3.45 | 9.11 | 12.37% |
| New Mexico | 17.06% | 20.3% | -3.24 | 10.93 | 59.33% |
| Northwestern | 16.38% | 19.5% | -3.12 | 8.12 | 0.36% |
| Memphis | 3.54% | 0.6% | +2.94 | 8.60 | 5.36% |
| Notre Dame | 85.40% | 82.7% | +2.70 | 10.33 | 0.00% |
| Baylor | 2.74% | 0.2% | +2.54 | 6.02 | 0.22% |
| Utah | 58.47% | 61.0% | -2.53 | 10.78 | 39.37% |
| Missouri | 7.62% | 5.1% | +2.52 | 7.39 | 0.83% |
| Ohio State | 93.78% | 91.3% | +2.48 | 10.40 | 36.63% |
| Oklahoma State | 9.42% | 7.1% | +2.32 | 8.18 | 7.87% |
| Oregon State | 6.84% | 4.6% | +2.24 | 7.89 | 32.42% |
| Army | 2.28% | 0.1% | +2.18 | 8.48 | 4.63% |
| Illinois | 1.90% | 0.1% | +1.80 | 5.94 | 0.00% |
| UCLA | 52.07% | 50.3% | +1.77 | 11.22 | 34.01% |
| Texas State | 1.70% | 0.0% | +1.70 | 6.04 | 6.64% |
| Auburn | 0.17% | 1.8% | -1.63 | 6.46 | 0.00% |
| James Madison | 1.40% | 0.1% | +1.30 | 9.81 | 35.88% |
| North Texas | 3.78% | 2.5% | +1.28 | 9.15 | 38.54% |
| South Alabama | 1.28% | 0.0% | +1.28 | 6.54 | 11.45% |
| Georgia Southern | 1.24% | 0.0% | +1.24 | 6.10 | 6.79% |
| Duke | 1.34% | 0.3% | +1.04 | 6.98 | 0.03% |
| UCF | 1.50% | 0.5% | +1.00 | 7.28 | 1.50% |
| Louisiana Tech | 0.00% | 0.9% | -0.90 | 8.48 | 0.00% |
| Texas A&M | 0.86% | 0.0% | +0.86 | 5.30 | 0.00% |
| West Virginia | 0.78% | 0.0% | +0.78 | 6.19 | 0.02% |
| TCU | 0.71% | 0.0% | +0.71 | 5.08 | 0.03% |
| Ohio | 0.69% | 0.0% | +0.69 | 8.86 | 33.59% |
| UNLV | 0.61% | 0.0% | +0.61 | 7.64 | 11.55% |
| Liberty | 3.20% | 3.8% | -0.60 | 11.10 | 61.89% |
| Mississippi State | 0.13% | 0.7% | -0.57 | 6.57 | 0.03% |
| South Carolina | 1.61% | 1.1% | +0.51 | 6.46 | 0.11% |
| Virginia Tech | 0.64% | 0.2% | +0.44 | 7.90 | 0.35% |
| App State | 0.40% | 0.0% | +0.40 | 8.13 | 15.79% |
| Jacksonville State | 0.39% | 0.0% | +0.39 | 9.10 | 34.97% |
| Kansas | 0.35% | 0.0% | +0.35 | 5.00 | 0.01% |
| Iowa State | 0.25% | 0.0% | +0.25 | 5.03 | 0.03% |
| Arizona State | 0.24% | 0.0% | +0.24 | 5.69 | 0.08% |
| Air Force | 0.23% | 0.0% | +0.23 | 7.37 | 1.52% |
| South Florida | 0.23% | 0.0% | +0.23 | 8.09 | 0.28% |
| Purdue | 0.22% | 0.0% | +0.22 | 4.68 | 0.01% |
| Toledo | 0.19% | 0.0% | +0.19 | 9.42 | 31.60% |
| Louisville | 1.82% | 1.7% | +0.12 | 7.19 | 1.68% |
| Boston College | 0.11% | 0.0% | +0.11 | 5.24 | 0.00% |
| Pittsburgh | 0.11% | 0.0% | +0.11 | 7.45 | 0.11% |
| Miami (OH) | 0.10% | 0.0% | +0.10 | 7.52 | 7.98% |
| Washington | 0.08% | 0.0% | +0.08 | 5.51 | 0.00% |
| Tulane | 0.07% | 0.0% | +0.07 | 5.75 | 0.36% |
| Georgia State | 0.06% | 0.0% | +0.06 | 6.68 | 0.91% |
| North Dakota State | 0.05% | 0.1% | -0.05 | 9.61 | 24.37% |
| San José State | 0.04% | 0.0% | +0.04 | 5.83 | 0.53% |
| UAB | 0.04% | 0.0% | +0.04 | 5.48 | 0.13% |
| Florida Atlantic | 0.03% | 0.0% | +0.03 | 6.34 | 0.05% |
| Utah State | 0.03% | 0.0% | +0.03 | 3.56 | 0.11% |
| Virginia | 0.03% | 0.0% | +0.03 | 5.86 | 0.03% |
| Kansas State | 0.02% | 0.0% | +0.02 | 6.30 | 0.02% |
| NC State | 0.02% | 0.0% | +0.02 | 5.51 | 0.02% |
| Nevada | 0.02% | 0.0% | +0.02 | 4.64 | 0.10% |
| Wyoming | 0.02% | 0.0% | +0.02 | 6.27 | 2.60% |
| Florida State | 0.01% | 0.0% | +0.01 | 5.62 | 0.00% |
| Clemson | 0.11% | 0.1% | +0.01 | 6.43 | 0.10% |
| Iowa | 4.19% | 4.2% | -0.01 | 7.80 | 0.11% |
| Akron | 0.00% | 0.0% | +0.00 | 2.12 | 0.00% |
| Arkansas | 0.00% | 0.0% | +0.00 | 3.97 | 0.00% |
| Arkansas State | 0.00% | 0.0% | +0.00 | 6.15 | 3.18% |
| Ball State | 0.00% | 0.0% | +0.00 | 4.37 | 0.06% |
| Bowling Green | 0.00% | 0.0% | +0.00 | 3.22 | 0.04% |
| Buffalo | 0.00% | 0.0% | +0.00 | 6.90 | 2.72% |
| California | 0.00% | 0.0% | +0.00 | 4.49 | 0.00% |
| Central Michigan | 0.00% | 0.0% | +0.00 | 5.43 | 0.00% |
| Charlotte | 0.00% | 0.0% | +0.00 | 1.89 | 0.00% |
| Coastal Carolina | 0.00% | 0.0% | +0.00 | 3.87 | 0.11% |
| Colorado | 0.00% | 0.0% | +0.00 | 3.41 | 0.00% |
| Colorado State | 0.00% | 0.0% | +0.00 | 4.06 | 0.04% |
| Delaware | 0.00% | 0.0% | +0.00 | 6.31 | 2.18% |
| East Carolina | 0.00% | 0.0% | +0.00 | 5.73 | 0.02% |
| Eastern Michigan | 0.00% | 0.0% | +0.00 | 5.35 | 0.19% |
| Florida International | 0.00% | 0.0% | +0.00 | 5.34 | 0.15% |
| Fresno State | 0.00% | 0.0% | +0.00 | 6.15 | 1.89% |
| Georgia Tech | 0.00% | 0.0% | +0.00 | 3.19 | 0.00% |
| Hawai'i | 0.00% | 0.0% | +0.00 | 4.35 | 0.00% |
| Kennesaw State | 0.00% | 0.0% | +0.00 | 4.14 | 0.04% |
| Kent State | 0.00% | 0.0% | +0.00 | 4.84 | 0.14% |
| Louisiana | 0.00% | 0.0% | +0.00 | 8.00 | 23.21% |
| Marshall | 0.00% | 0.0% | +0.00 | 6.16 | 0.05% |
| Maryland | 0.00% | 0.0% | +0.00 | 3.54 | 0.00% |
| Massachusetts | 0.00% | 0.0% | +0.00 | 6.08 | 0.00% |
| Michigan State | 0.00% | 0.0% | +0.00 | 3.47 | 0.00% |
| Middle Tennessee | 0.00% | 0.0% | +0.00 | 5.78 | 0.26% |
| Missouri State | 0.00% | 0.0% | +0.00 | 4.22 | 0.11% |
| Navy | 0.00% | 0.0% | +0.00 | 4.42 | 0.00% |
| New Mexico State | 0.00% | 0.0% | +0.00 | 4.39 | 0.16% |
| Northern Illinois | 0.00% | 0.0% | +0.00 | 0.97 | 0.00% |
| Old Dominion | 0.00% | 0.0% | +0.00 | 3.42 | 0.00% |
| Penn State | 0.00% | 0.0% | +0.00 | 6.43 | 0.00% |
| Rice | 0.00% | 0.0% | +0.00 | 1.96 | 0.00% |
| Rutgers | 0.00% | 0.0% | +0.00 | 3.07 | 0.00% |
| Sacramento State | 0.00% | 0.0% | +0.00 | 1.54 | 0.00% |
| Sam Houston | 0.00% | 0.0% | +0.00 | 2.15 | 0.00% |
| San Diego State | 0.00% | 0.0% | +0.00 | 4.18 | 0.40% |
| Southern Miss | 0.00% | 0.0% | +0.00 | 3.71 | 0.42% |
| Stanford | 0.00% | 0.0% | +0.00 | 4.75 | 0.00% |
| Syracuse | 0.00% | 0.0% | +0.00 | 4.59 | 0.00% |
| Temple | 0.00% | 0.0% | +0.00 | 4.28 | 0.00% |
| Troy | 0.00% | 0.0% | +0.00 | 5.61 | 2.13% |
| Tulsa | 0.00% | 0.0% | +0.00 | 6.38 | 0.00% |
| UConn | 0.00% | 0.0% | +0.00 | 6.69 | 0.00% |
| UL Monroe | 0.00% | 0.0% | +0.00 | 2.10 | 0.08% |
| UTEP | 0.00% | 0.0% | +0.00 | 2.30 | 0.00% |
| Vanderbilt | 0.00% | 0.0% | +0.00 | 3.54 | 0.00% |
| Washington State | 0.00% | 0.0% | +0.00 | 2.38 | 0.00% |
| Western Kentucky | 0.00% | 0.0% | +0.00 | 4.48 | 0.24% |
| Western Michigan | 0.00% | 0.0% | +0.00 | 8.49 | 23.68% |
