# Optional market comparison snapshots

The dynasty board can compare the model against any source snapshot placed in this directory. These files are intentionally opt-in: market data is displayed as a comparison signal and is never blended into the core model automatically.

Expected files:

- `dynastyprocess.csv`
- `fantasypros.csv`
- `fantasycalc.csv`
- `dynastynerds.csv`

Refresh the public sources with:

```bash
python3 scripts/fetch_market_sources.py
```

The fetcher requests FantasyPros' public superflex dynasty consensus page, the
public FantasyCalc current-values endpoint for 12-team full-PPR superflex, and
scrapes Dynasty Nerds' public SuperFlex rankings page. It writes snapshots
atomically, so a failed refresh leaves the previous snapshot intact. Use
`--source fantasypros`, `--source fantasycalc`, or `--source dynastynerds` to
refresh one source.

The loader accepts source-native column names, but the most reliable shared schema is:

```text
athlete_name,position,team,market_rank,market_value,market_id,market_as_of,market_format
```

Source-specific aliases currently supported include DynastyProcess `player`, `pos`, `ecr_2qb`, `value_2qb`, and `fp_id`; FantasyPros `player_name`, `rank_ecr`, and `player_team_id`; and common FantasyCalc/Dynasty Nerds `name`, `rank`, and `value` fields.

The UI exposes each source independently. Missing files show as unavailable, and matching is performed on normalized player name plus position. The board reports source coverage, median market percentile, and the market-versus-model percentile gap.

FantasyCalc attribution: FantasyCalc values are sourced from
[FantasyCalc](https://fantasycalc.com/) and are shown as an optional market
comparison only. Use remains subject to FantasyCalc's current terms, including
the stated monthly-active-user threshold and required attribution.

Dynasty Nerds data is limited to the public rankings page. The scraper does
not sign in, bypass a paywall, or request app/premium-only rank sets.
