# Rolling prospect model

This artifact evaluates players after each college season using only the
production available through that snapshot. Historical snapshots are trained
against separate draft, NFL-entry, fantasy starter-caliber, and upper-tail
elite-outcome probabilities, plus conditional NFL PPG/games.

Build or refresh it with:

```bash
python3 scripts/build_rolling_prospect_model.py
```

Outputs:

- `prospect_snapshots.parquet`: cumulative player snapshots for every college season.
- `rolling_predictions.parquet`: current-class predictions at each available stage.
- `rolling_2026_board.csv`: latest snapshot per current-class player.
- `rolling_metrics.json`: training counts, model metadata, and stage-specific
  out-of-time backtest metrics.

The recruiting columns are supported but remain missing for players without a
match in `data/recruiting/recruiting.csv`. This pipeline is independent from
the V5 board: it does not read, blend, or rank against V5 predictions. The
existing V5 board remains the default production pipeline; the web app exposes
this artifact as **Rolling snapshots** for side-by-side testing. The rolling
board uses support-based confidence, hierarchical shrinkage for sparse stages,
separate PPG and availability estimates, a draftability adjustment, and a
fantasy starter-caliber PPG hurdle. Starter probability is factorized into NFL
entry probability and starter probability conditional on entry. Elite outcome
probability uses the 95th percentile of completed position-native NFL PPG as a
separate upper-tail target. Three-year value is allocated by the observed conditional
NFL PPR share for each fit rather than a fixed annual split. Grades and tiers
are calibrated to current position cohorts (latest snapshots by position;
historical snapshots by position/stage).
Probability outputs use sigmoid calibration when the stage/position fit has
enough examples, and `rolling_metrics.json` includes entry/starter-caliber/PPR backtest
metrics, calibration gaps, feature missingness, and fallback coverage.

The snapshot feature set includes age, height, weight, team pass rate, team
opportunity per game, team FPI/EPA quality, transfer proxies from multi-team
and between-season team changes, roster-derived experience, production shares,
opponent context, and recruiting placeholders.
Athletic testing is not available in the local source tables and remains a
future addition.

Model stage is based on observed stat seasons; roster experience is kept as a
separate feature. When roster experience exceeds observed seasons, the score
is shrunk toward matching historical experience-gap cohorts so transfers and
partial local histories do not get treated as ordinary underclassmen.
