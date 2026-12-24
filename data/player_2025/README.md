# 2025 player-ingestion pilot

This directory is the first-season player ingestion target for the dynasty model.

## Build

From the repository root:

```bash
python3 scripts/ingest_player_2025.py
```

The command downloads the 2025 ESPN-derived SportsDataverse release assets into
`data/source/espn_cfb_2025/`, reads the advanced passing, rushing, and receiving
tables, resolves player names to the season roster, joins each player-game row to
its opponent, and joins the opponent to the end-of-year FPI table.

When the source cache already exists, rebuild without downloading:

```bash
python3 scripts/ingest_player_2025.py --skip-download
```

## Outputs

- `player_game_raw.parquet`: compact player-game rows. It includes raw counts,
  EPA/WPA-style source fields, opponent FPI context, identity flags, and the
  first-pass adjusted totals. It retains unresolved and non-fantasy-position
  rows for reconciliation and audit.
- `player_season_raw.parquet`: player-season-team-position raw aggregates.
- `player_season_adjusted.parquet`: the same compact grain with adjusted totals
  and neutral-opponent rates.
- `manifest.json`: source checksums, row counts, coverage flags, adjustment
  parameters, and position counts.

The durable model rows are season-level. PBP and participant files are retained
as rebuild inputs, but the current pilot uses the published advanced player
tables as its correctness baseline. A later compiler will aggregate the retained
PBP directly and compare its results against these rows.

The season outputs include only resolved players whose roster position is QB, RB,
WR, or TE. The raw player-game file is intentionally broader so source totals
can be reconciled without silently discarding rows.

## Adjustment definition

For each supported metric and source role, the pilot estimates a weighted linear
relationship between the player-game rate and opponent defensive efficiency from
the 2025 rows. It then neutralizes the rate to the weighted mean opponent:

```text
adjusted_rate = observed_rate - beta * (opponent_def_efficiency - mean_opponent_def_efficiency)
adjusted_total = adjusted_rate * opportunity_denominator
```

The denominator is attempts, carries, targets, or dropbacks as appropriate.
Completion, catch, touchdown, interception, and sack rates are bounded to
`[0, 1]` after neutralization; EPA and yardage adjustments are not clipped.
When opponent FPI is unavailable, the adjusted rate falls back to the observed
rate and `adjustment_no_strength` is set, rather than treating the contribution
as zero.
The output stores the raw total, adjusted total, opponent strength, beta, and
sample size. This is deliberately a transparent first pass; the planned final
version will use leave-one-game-out opponent ratings built from PBP defensive
allowances and shrinkage.

## Quality flags

- `identity_missing`: advanced-table name/team could not be resolved to a roster
  player.
- `identity_ambiguous`: more than one roster player matched the normalized
  team/name key.
- `position_unknown`: roster position was absent or not one of QB/RB/WR/TE.
- `opponent_fpi_missing`: the opponent was not present in the 2025 end-of-year
  FPI table.
- `adjustment_no_strength`: an adjusted metric had no opponent defensive-
  efficiency value and therefore uses the raw rate fallback for that game.

Unknown or unresolved rows are retained for auditability; they are not silently
converted to zero production.
