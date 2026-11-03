# Betting analysis engine

The versioned `bga-cfb-betting` package powers the dashboard's on-demand Betting
pages. Importing it performs no network access, training, migrations, or writes.

## Installation and operation

Install with `python -m pip install .` from this repository. Set
`PG_DSN` (or `NEON_DATABASE_URL`) and `CFBD_API_KEY` in the execution environment.
Do not put credentials in source control. The dashboard reads these values from
its own Streamlit secrets/environment; it does not require this repository on disk.

- `python -m cfb_betting init-db`: create additive `public.betting_*` tables.
- `python -m cfb_betting train --season 2026`: train/test all four variants,
  fetch odds, and save classifications.
- `python -m cfb_betting refresh --season 2026`: fetch odds and rescore using
  the latest successful live model bundle for that season.
- `python -m cfb_betting backtest --seasons 2023 2024 2025`: populate separate,
  resumable historical research. `--max-weeks 1` bounds an integration smoke run.

The dashboard's explicit Run analysis/Refresh odds controls initialize the additive
schema if needed. Ordinary page reads do not migrate or write. The database role
used for explicit runs needs CREATE/INSERT permissions on the betting tables.
Nothing schedules Betting analyses or automatically refreshes odds.

To distribute to the dashboard, build a wheel and commit it alongside the dashboard:

```sh
python -m build --wheel --no-isolation --outdir /path/to/BG.Analytics.CFB.Dash/vendor
```

Update the dashboard wheel requirement when changing the package version.
The wheel contains the exact shared source and schema; no adjacent checkout or
unpublished Git dependency is required. Bump model/feature/tier versions when their
meaning changes, so recorded historical estimates retain their original meaning.

## Model and time rules

The four variants use the established 500-tree, depth-3 XGBoost settings. Each has
a winner classifier and margin regressor. The baseline features are pregame
TeamRankings ratings, annual talent, and neutral-site status; the spread-aware
variants additionally use the mean available sportsbook home spread.

Advanced variants add season-to-date, last-five-current-season-game, and
previous-season game-level averages for offensive/defensive PPA, success rate,
explosiveness, passing/rushing PPA, and stuff rate, plus game counts. Missing values
remain missing. Same-day performances and same-date ratings are excluded because
the underlying source tables do not record exact publication/end timestamps.
A future matchup's features are capped at the analysis date.

Training excludes games on or after the analysis date in America/New_York.
All earlier available seasons can enter training. Validation uses expanding yearly
folds across at most the four latest seasons; the first warms calibration, and each
later fold is evaluated with a sigmoid calibrator fit only on earlier out-of-sample
predictions. Production fits all eligible completed games; final calibration and
margin residuals use out-of-sample predictions. Fold caches include data hashes,
hyperparameters, library versions, and model/feature versions.

Spread probabilities use rounded integer margin draws from the regressor plus
prior out-of-sample residuals. Final ties are removed; integer spreads can push.
Classification uses cover probability conditional on no push, compared with 50%.
This is a comparison baseline, not an assertion of a true 50% chance at every line.
Actual spread prices and spread ROI are not available.

Artifacts contain XGBoost JSON, scalar calibration parameters, residuals, feature
lists, data hashes, and runtime versions. No executable pickle is deserialized.

## Snapshot and history contract

Each complete CFBD collection saves available quotes and explicit game coverage,
including games with no usable quotes. An absent latest quote cannot revive an old
offer. Actual sportsbook providers qualify; synthetic consensus providers do not.
Provider aliases are normalized. Conflicting quotes from aliases exclude that
provider's entire game/market pair rather than choosing an ambiguous price; the
collection records these exclusions for inspection. Live collection normalization
is limited to eligible upcoming FBS-vs-FBS games.

One transaction writes the model, collection, classifications, and successful run.
A season/source advisory transaction lock works with Neon's pooled connections and
rejects overlapping runs. Failures roll back results and record a separate safe error
summary. Last successful results remain usable.

Live history first selects the latest successful run completed strictly before a
game's current kickoff. It then selects the best offer per side and the highest-edge
side per game/model/market. Ties use stable game/side/provider ordering. Historical
filters operate after selection. Predictions and quotes are never updated.

The existing game-refresh transaction appends changed outcomes to
`betting_outcome_audit` when the schema exists. History grades directly from current
final scores, with the audit showing changes. Explicit cancellation notes beginning
with “Canceled”, “Cancelled”, or “Game canceled/cancelled” produce voids. Other
unfinished/postponed games remain pending; a missing score is never a loss.

Moneyline ROI risks one unit per decided pick and uses its saved price. Pushes and
voids return the stake. Hit rates pool wins/decisions, with 95% Wilson intervals;
ROI uncertainty resamples season/week blocks. Different models remain separate.

## Historical research limitations

The 2023–2025 backtests refit models before each CFBD week's first game, then build
date-specific pregame features and one saved research classification per game date.
Matching completed weeks resume by input hash. Historical odds are the stored CFBD
quotes and have unknown collection timing; annual talent/source revisions are also
not timestamped. These simulations cannot establish an executable historical price.
They are never included in the forward saved-pregame record.

## Checks

Run `python -m pytest tests -q`. The model tests fit real small XGBoost models and
round-trip JSON artifacts. `python -m tests.verify_betting_db` is an opt-in Neon
integration check using existing local ETL configuration; it unconditionally rolls
back all DDL and test data. It verifies source queries, artifact persistence,
classification/settlement, and concurrent-run locking.

macOS needs OpenMP for XGBoost. Install libomp with the local package manager, or
use an existing compatible libomp directory through DYLD_LIBRARY_PATH. The local
scikit-learn wheel includes one at its `.dylibs` directory. Linux hosting needs
the standard libgomp runtime.
