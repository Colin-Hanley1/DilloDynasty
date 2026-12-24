# Boarded player allowlist

Edit `data/boarded_players.csv` to control the Board view's `Boarded only`
filter. Each row can identify a player by `player_id` or by `athlete_name`.

- `prospect_season`: class year, such as `2026`; leave blank to match any class.
- `player_id`: preferred when available.
- `athlete_name`: fallback name match.
- `position`: optional for a name match; use `QB`, `RB`, `WR`, or `TE`.
- `notes`: optional personal context; it is not used by the model.

Example:

```csv
prospect_season,player_id,athlete_name,position,notes
2026,,Jeremiah Smith,WR,likely early pick
2026,123456,,QB,watch through bowl season
```

The file is read whenever the prospect board is requested, so save the CSV and
refresh the page to update the filter.
