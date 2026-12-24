# Weekly Team FPI Data

This directory stores one compact Parquet file per college-football season from the SportsDataverse `cfb_fpi_weekly` release, which is derived from ESPN FPI data. These weekly files are retained as rebuild inputs; the model-facing artifact is `data/team_fpi_end_of_year.parquet`.

Fetch or refresh the data with:

```bash
python3 scripts/fetch_team_fpi_weekly.py --start-season 2010 --end-season 2026
```

The script writes `manifest.json` with the source URL, retrieval time, file size, SHA-256 checksum, and season-level status.

Build one final row per team-season with:

```bash
python3 scripts/build_team_fpi_end_of_year.py --start-season 2010 --end-season 2025
```

The end-of-year builder selects the latest valid, non-null snapshot by `run_date_time_key` for each team-season and excludes `snapshot_out_of_sequence` rows. It writes `data/team_fpi_end_of_year.parquet` and `data/team_fpi_end_of_year_manifest.json`.

The weekly rows include team FPI, FPI rank, offensive/defensive/special-teams/total efficiency, their ranks, season/week identifiers, and snapshot timing fields. The timing fields are important for leakage-safe historical evaluation:

- `run_date_time_key` is the intended as-of timestamp for a snapshot.
- `snapshot_out_of_sequence` identifies snapshots that cannot be treated as as-of-week ratings.
- `snapshot_is_contemporaneous` distinguishes live in-season snapshots from retrospective historical backfills.

For historical point-in-time backtests, exclude out-of-sequence rows and treat pre-2015 rows as retrospective rather than genuinely contemporaneous weekly ratings.

The source is compact enough to retain by season. Do not expand it into a play-level table.
