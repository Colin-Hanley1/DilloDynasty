# High-school recruiting data

Fetch and link recruiting classes into the model with:

```bash
python3 scripts/fetch_recruiting_data.py --start-year 2002 --end-year 2026
```

The default source is the public SportsDataverse `cfb_recruits` release. It
keeps one raw Parquet file per class under `raw/`, writes the linked model
input to `recruiting.csv`, and records coverage, checksums, and match methods
in `manifest.json`.

For the richer CollegeFootballData recruiting endpoint, provide a free API key:

```bash
CFBD_API_KEY=... python3 scripts/fetch_recruiting_data.py --source cfbd
```

The rolling model and V5 builder both consume `recruiting.csv` when it exists.
Recruiting is joined by direct ESPN/recruit ID first, then by exact name within
a nearby college-class window. Name-based matches are recorded in the
manifest and should be audited before treating them as authoritative.
