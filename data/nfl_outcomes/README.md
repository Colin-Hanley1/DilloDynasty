# NFL outcome layer

Build the 2014–2025 NFL identity and fantasy-production layer from the combined
college player-season table:

```bash
python3 scripts/ingest_nfl_outcomes.py \
  --linkage-overrides-path data/nfl_outcomes/linkage_overrides.csv
```

The build downloads and caches the nflverse player ID dimension, weekly roster
files, and weekly player stats under `data/source/nflverse/`. Re-run with
`--skip-download` to rebuild from those cached source files.

Reviewed identity corrections can be stored in
`data/nfl_outcomes/linkage_overrides.csv`. The ingestion step validates that
each override references a known NFL GSIS ID and applies it with the
`reviewed_exact_name_position_school` match method. Ambiguous or unresolved
players remain unmatched; they are not silently converted into reviewed links.

Outputs:

- `player_linkage.parquet`: one row per college ESPN player ID, with direct,
  roster-alternate, or reviewed NFL ESPN/GSIS IDs, match status, roster
  presence, game participation, and fantasy relevance flags.
- `nfl_player_season.parquet`: compact regular-season player outcomes by NFL
  season, including raw scoring components and non-/half-/full-PPR points.
- `nfl_player_career.parquet`: career totals across the configured window, with
  `career_window_status` identifying left- or right-censored careers.
- `manifest.json`: source URLs, checksums, configuration, and row counts.

The default end season is 2025 so the current 2026 season is not treated as a
complete outcome. Use `--include-postseason` only when postseason scoring is
intended to be part of the target.

The current cache contains rows for 2015–2025; the 2014 weekly source has no
linked rows in the compact output. The expanded window is used to make older
college classes available for walk-forward training.
