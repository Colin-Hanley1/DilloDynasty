# Public GitHub Pages deployment

The local app is still available with:

```bash
python3 web/app.py
```

The public build is a read-only static export. `web/app.py` is the local model
and data service; `web/static/` is the single frontend source for both the
local app and GitHub Pages. The build copies that frontend, writes derived JSON
under `data/`, and switches the browser to client-side filtering and sorting:

```bash
python3 scripts/build_public_site.py --output dist --profile-limit 500
```

`dist/` is generated output, not a second frontend to edit. It contains the rolling board,
player profiles for the top 500 board ranks, a lightweight profile fallback for
the rest of the board, dynasty rows, archive rows, and the methodology page.
Raw parquet files and local league state are not copied into the public bundle.

## GitHub setup

1. Push the repository to GitHub.
2. In **Settings → Pages**, choose **GitHub Actions** as the source.
3. Push to `main` or run **Build and deploy public site** from the Actions tab.
4. Add a custom domain in Pages settings if desired.

The workflow in `.github/workflows/deploy-pages.yml` rebuilds the derived
bundle from `web/app.py` and `web/static/`, checks that the generated frontend
matches its source, and publishes it with the official Pages deployment actions. The
Manager workspace is intentionally hidden in the static build; it remains a
browser-local tool in the local app until a real user-data backend is added.

## Weekly NFL refresh

The Dynasty profile week log is built from the cached nflverse weekly stats
and roster files. Refresh the current season after the latest games are
published with:

```bash
python3 scripts/update_nfl_weekly.py --season 2026 --force
```

That command downloads the current `stats_player_week` and `roster_weekly`
files atomically, validates the season and latest week, rebuilds
`data/fantasy_model_active/nfl_weekly_trends.json`, rebuilds the live dynasty
board, and refreshes `dist/`. Omit `--force` to use the local cache. Use
`--no-public` when only the local app needs updating.

## Data-size note

The workflow expects the model inputs and artifacts to be present in the
repository when it runs. If the repository becomes too large for comfortable
GitHub use, split the modeling pipeline from the public site: run the model in
a private workspace, commit only the generated public `dist/data` exports, and
change the Pages workflow to deploy those exports without installing the model
dependencies.
