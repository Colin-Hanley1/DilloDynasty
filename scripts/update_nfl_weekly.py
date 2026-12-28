#!/usr/bin/env python3
"""Refresh current nflverse weekly data and rebuild the live dynasty outputs.

This is the repeatable weekly update path for the Dynasty tab. It refreshes
the season-level weekly stats and roster files, rebuilds the descriptive trend
artifact, rebuilds the live dynasty board, and optionally rebuilds ``dist/``.

Typical use after nflverse publishes the latest games::

    python3 scripts/update_nfl_weekly.py --season 2026 --force

The download is atomic: a failed request leaves the existing parquet file
untouched. The downstream artifacts are only rebuilt after both source files
pass a basic schema and season/week validation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WEEKLY_DIR = ROOT / "data" / "source" / "nflverse"
ACTIVE_OUTPUT_DIR = ROOT / "data" / "fantasy_model_active"
TREND_OUTPUT = ACTIVE_OUTPUT_DIR / "nfl_weekly_trends.json"
NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, help="NFL season to refresh; defaults to the latest local roster season.")
    parser.add_argument("--weekly-dir", type=Path, default=WEEKLY_DIR)
    parser.add_argument("--force", action="store_true", help="Replace existing season files with the upstream versions.")
    parser.add_argument("--no-model", action="store_true", help="Refresh source files and trends without rebuilding the dynasty board.")
    parser.add_argument("--no-public", action="store_true", help="Skip the GitHub Pages dist rebuild.")
    parser.add_argument("--profile-limit", type=int, default=500)
    return parser.parse_args()


def latest_local_season(weekly_dir: Path) -> int:
    seasons = []
    for path in weekly_dir.glob("roster_weekly_*.parquet"):
        try:
            seasons.append(int(path.stem.rsplit("_", 1)[-1]))
        except ValueError:
            continue
    if not seasons:
        raise FileNotFoundError(f"No local roster_weekly_*.parquet files found in {weekly_dir}")
    return max(seasons)


def download(url: str, destination: Path, force: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"Using cached {destination.relative_to(ROOT)}")
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "DilloDynasty/weekly-refresh"})
    try:
        print(f"Downloading {url}")
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_sources(weekly_dir: Path, season: int) -> dict[str, object]:
    stats_path = weekly_dir / f"stats_player_week_{season}.parquet"
    roster_path = weekly_dir / f"roster_weekly_{season}.parquet"
    stats = pd.read_parquet(stats_path, columns=["season", "week", "game_id", "season_type"])
    roster = pd.read_parquet(roster_path, columns=["season", "week", "game_type"])
    if stats.empty or roster.empty:
        raise ValueError(f"Empty weekly source file for {season}.")
    if int(pd.to_numeric(stats["season"], errors="coerce").dropna().max()) != season:
        raise ValueError(f"Stats source does not contain season {season}.")
    if int(pd.to_numeric(roster["season"], errors="coerce").dropna().max()) != season:
        raise ValueError(f"Roster source does not contain season {season}.")
    return {
        "stats_week": int(pd.to_numeric(stats["week"], errors="coerce").dropna().max()),
        "roster_week": int(pd.to_numeric(roster["week"], errors="coerce").dropna().max()),
        "stats_rows": int(len(stats)),
        "roster_rows": int(len(roster)),
    }


def run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    args = parse_args()
    weekly_dir = args.weekly_dir.resolve()
    season = int(args.season or latest_local_season(weekly_dir))
    stats_path = weekly_dir / f"stats_player_week_{season}.parquet"
    roster_path = weekly_dir / f"roster_weekly_{season}.parquet"

    download(
        f"{NFLVERSE_BASE}/stats_player/stats_player_week_{season}.parquet",
        stats_path,
        args.force,
    )
    download(
        f"{NFLVERSE_BASE}/weekly_rosters/roster_weekly_{season}.parquet",
        roster_path,
        args.force,
    )
    source_summary = validate_sources(weekly_dir, season)
    print(json.dumps({"season": season, **source_summary}, indent=2))

    run([
        sys.executable,
        str(ROOT / "scripts" / "build_nfl_weekly_trends.py"),
        "--weekly-dir", str(weekly_dir),
        "--output", str(TREND_OUTPUT),
        "--season", str(season),
    ])
    if not args.no_model:
        run([
            sys.executable,
            str(ROOT / "scripts" / "build_nfl_dynasty_model.py"),
            "--weekly-dir", str(weekly_dir),
            "--players-path", str(weekly_dir / "players.parquet"),
            "--linkage-path", str(ROOT / "data" / "nfl_outcomes" / "player_linkage.parquet"),
            "--output-dir", str(ACTIVE_OUTPUT_DIR),
            "--as-of-season", str(season),
        ])
    if not args.no_public:
        run([
            sys.executable,
            str(ROOT / "scripts" / "build_public_site.py"),
            "--output", str(ROOT / "dist"),
            "--profile-limit", str(args.profile_limit),
        ])

    manifest = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "season": season,
        "source_summary": source_summary,
        "trend_artifact": str(TREND_OUTPUT.relative_to(ROOT)),
        "dynasty_model_rebuilt": not args.no_model,
        "public_bundle_rebuilt": not args.no_public,
    }
    manifest_path = ACTIVE_OUTPUT_DIR / "nfl_weekly_update_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
