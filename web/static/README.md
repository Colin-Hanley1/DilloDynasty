# DynastyModel scouting lab

The local app uses the Python server for model/data assembly and the frontend
in `web/static/`. The public GitHub Pages build is generated with
`python3 scripts/build_public_site.py`; it copies that same frontend into
`dist/` and uses static-data mode, so it does not require a running Python API.

Edit `web/static/` for frontend changes. Do not hand-edit `dist/`; it is
generated output. The Pages workflow runs `scripts/check_public_bundle.py` after
the build so stale frontend files fail deployment instead of silently drifting.

Run from the repository root:

```bash
python3 web/app.py
```

Then open `http://127.0.0.1:8765`.

The default view is the V5 analytics board. It supports 2025 and 2026 classes,
board-only or all eligible pools, position/tier filters, search, and sorting by
board rank, risk-adjusted projection, active talent, ceiling, certainty, or
name. The dashboard summarizes signal mix, position distribution, and
uncertainty, while prospect dossiers expose the full year-by-year V5 payload,
final-season features, college timeline, and linked NFL output.

Use **Dynasty rankings** to combine the current live NFL board with a selected
prospect class. NFL values are built from a Bayesian game-level PPR posterior
smoothed with a typical age curve, while prospects are bridged onto the same
position-specific scale and discounted for entry risk. The view can include or exclude prospects,
switch the prospect capital overlay, filter by position, and rank assets by a
shared weighted future-PPR value (50% Year 1, 30% Year 2, 20% Year 3).

The Dynasty header reports the exact NFL season and week used by the active
artifact. Refresh the local nflverse weekly cache and rebuild the active model
when new games become available.

Use **Manager** to create a local whole-league workspace. The default file has
12 teams; rename teams, switch the active team, assign NFL players and
prospects from the shared asset universe, enter each team’s future picks, and
choose starter settings. The manager then produces:

Roster settings independently control standard flex slots (RB/WR/TE) and
superflex slots (QB/RB/WR/TE), so a league can use, for example, two flexes
and one superflex. Lineup coverage and trade suggestions use both counts.

- a power map for every team with phase, projected Y1/Y3 starters, coverage,
  age, and pick capital;
- active-team diagnosis, positional needs, targets, and action prompts;
- two-sided trade suggestions using both teams’ projected lineup changes and
  model value; and
- pick-specific rookie recommendations from the unrostered prospect pool.

The league state is automatically saved by the local server to
`dynasty_league.json` in the repository root and auto-loaded when the app
starts. Browser local storage remains a fallback. **Download JSON** creates a
portable copy, and **Load JSON** restores a file later or on another browser.
Picks can be entered as exact slots (for example `2027 R1.03`) or as early,
mid, or late ranges for each round. The underlying model artifacts remain
read-only. Pick values are intentionally a time-discounted round proxy until
league-specific valuation input is added, and the current trade engine is a
one-player-for-one-player starting point rather than a platform sync or
automated offer system.

Use **Player archive** for the historical explorer. It reads the compact
opponent-adjusted `data/player_2014_2026/player_season_adjusted.parquet` table,
keeps player identities linked across seasons and transfers, and supports
season, position, search, and production filters.

Clicking a historical player requests `/api/profile/{player_id}` and opens a
full-page dossier. When available, the same profile shows the NFL identity
match and every season row with non-/half-/full-PPR points from
`data/nfl_outcomes/`, without requiring a career to be complete.

Routes exposed by the local server:

- `/api/summary`
- `/api/model-summary?season=2026`
- `/api/prospects?season=2026&position=QB`
- `/api/prospect/2026/{player_id}`
- `/api/dynasty?season=2025&prospect_season=2026&include_prospects=true`
- `/api/manager?roster=nfl%3A...%2Cprospect%3A...&picks=2027%201st`
- `/api/league-state` (GET/POST the local `dynasty_league.json` state)
- `/api/league-manager` (POST a whole-league JSON payload)
- `/api/dynasty-player/{asset_id}?asset_type=nfl_player`
- `/api/players?season=ALL&position=WR`
- `/api/profile/{player_id}`
