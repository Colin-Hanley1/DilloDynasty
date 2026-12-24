#!/usr/bin/env python3
"""Build compact player rows for a season range using the validated 2025 parser."""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PARSER_PATH = Path(__file__).with_name("ingest_player_2025.py")
DEFAULT_START = 2014
DEFAULT_END = 2025


def load_parser():
    spec = importlib.util.spec_from_file_location("player_season_parser", PARSER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load parser at {PARSER_PATH}")
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    return parser


def configure_parser(parser, season: int) -> None:
    parser.SEASON = season
    parser.SOURCES = {
        "pbp": f"{parser.SOURCE_BASE}/espn_cfb_pbp/play_by_play_{season}.parquet",
        "participants": f"{parser.SOURCE_BASE}/espn_cfb_play_participants/play_participants_{season}.parquet",
        "rosters": f"{parser.SOURCE_BASE}/espn_cfb_rosters/cfb_rosters_{season}.parquet",
        "schedules": f"{parser.SOURCE_BASE}/cfb_schedules/cfb_schedules_{season}.parquet",
        "player_box": f"{parser.SOURCE_BASE}/espn_cfb_player_box/player_box_{season}.parquet",
        "adv_passing": f"{parser.SOURCE_BASE}/espn_cfb_adv_passing/adv_passing_{season}.parquet",
        "adv_rushing": f"{parser.SOURCE_BASE}/espn_cfb_adv_rushing/adv_rushing_{season}.parquet",
        "adv_receiving": f"{parser.SOURCE_BASE}/espn_cfb_adv_receiving/adv_receiving_{season}.parquet",
    }


def cached_manifest(parser, source_dir: Path) -> dict[str, dict[str, object]]:
    missing = [
        name for name in parser.SOURCES
        if not (source_dir / f"{name}.parquet").exists()
        or (source_dir / f"{name}.parquet").stat().st_size == 0
    ]
    if missing:
        raise RuntimeError(
            f"{source_dir} is missing source files: {', '.join(missing)}"
        )
    return {
        name: {
            "url": url,
            "path": str(source_dir / f"{name}.parquet"),
            "size_bytes": (source_dir / f"{name}.parquet").stat().st_size,
            "sha256": parser.sha256_file(source_dir / f"{name}.parquet"),
        }
        for name, url in parser.SOURCES.items()
    }


def build_season(
    parser,
    season: int,
    fpi_path: Path,
    timeout: int,
    retries: int,
    skip_download: bool,
) -> dict[str, object]:
    configure_parser(parser, season)
    source_dir = ROOT / "data" / f"source/espn_cfb_{season}"
    output_dir = ROOT / "data" / f"player_{season}"
    source_dir.mkdir(parents=True, exist_ok=True)

    if skip_download:
        source_manifest = cached_manifest(parser, source_dir)
    else:
        source_manifest = parser.fetch_sources(source_dir, timeout, retries)

    roster = parser.load_roster(source_dir / "rosters.parquet")
    schedule = parser.load_schedule(source_dir / "schedules.parquet")
    tables = [
        parser.load_position_table(source_dir / "adv_passing.parquet", "QB", roster, schedule),
        parser.load_position_table(source_dir / "adv_rushing.parquet", "RB_RUSH", roster, schedule),
        parser.load_position_table(source_dir / "adv_receiving.parquet", "RECEIVING", roster, schedule),
    ]
    player_game = pd.concat(tables, ignore_index=True, sort=False)
    player_game = parser.add_fpi_context(player_game, fpi_path)
    player_game["opponent_fpi_missing"] = player_game["opponent_fpi"].isna()
    player_game.loc[
        player_game["position"].eq("RB") & player_game["position_source"].eq("RECEIVING"),
        "position_source",
    ] = "RB_RECEIVING"
    player_game, adjustment_parameters = parser.add_fpi_adjustments(player_game)
    player_game["position_unknown"] = ~player_game["position"].isin(["QB", "RB", "WR", "TE"])
    player_game["model_eligible"] = (
        player_game["player_id"].notna()
        & ~player_game["identity_missing"]
        & ~player_game["position_unknown"]
    )
    model_game = player_game[player_game["model_eligible"]].copy()
    player_season_raw = parser.aggregate_season(model_game, include_adjusted=False)
    player_season_adjusted = parser.aggregate_season(model_game, include_adjusted=True)
    for season_frame in (player_season_raw, player_season_adjusted):
        season_frame["adjustment_method"] = "fpi_neutralized_weighted_slope_v1"
        season_frame["strength_cutoff"] = f"{season}-season_end"
        season_frame["strength_source"] = "team_fpi_end_of_year"

    output_dir.mkdir(parents=True, exist_ok=True)
    player_game_path = output_dir / "player_game_raw.parquet"
    raw_path = output_dir / "player_season_raw.parquet"
    adjusted_path = output_dir / "player_season_adjusted.parquet"
    player_game.to_parquet(player_game_path, index=False, compression="zstd")
    player_season_raw.to_parquet(raw_path, index=False, compression="zstd")
    player_season_adjusted.to_parquet(adjusted_path, index=False, compression="zstd")

    manifest = {
        "dataset": f"player_{season}",
        "season": season,
        "source_manifest": source_manifest,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "player_game_rows": len(player_game),
        "model_eligible_player_game_rows": len(model_game),
        "player_season_rows": len(player_season_raw),
        "player_game_output": str(player_game_path),
        "player_season_raw_output": str(raw_path),
        "player_season_adjusted_output": str(adjusted_path),
        "fpi_path": str(fpi_path),
        "identity_missing_rows": int(player_game["identity_missing"].sum()),
        "identity_ambiguous_rows": int(player_game["identity_ambiguous"].sum()),
        "position_unknown_rows": int(player_game["position_unknown"].sum()),
        "opponent_fpi_missing_rows": int(player_game["opponent_fpi_missing"].sum()),
        "position_counts": player_game["position"].value_counts(dropna=False).to_dict(),
        "adjustment_parameters": adjustment_parameters,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return manifest


def combine_seasons(start_season: int, end_season: int) -> dict[str, object]:
    output_dir = ROOT / "data" / f"player_{start_season}_{end_season}"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_frames = []
    adjusted_frames = []
    manifests = []
    for season in range(start_season, end_season + 1):
        season_dir = ROOT / "data" / f"player_{season}"
        raw_frames.append(pd.read_parquet(season_dir / "player_season_raw.parquet"))
        adjusted_frames.append(pd.read_parquet(season_dir / "player_season_adjusted.parquet"))
        manifests.append(json.loads((season_dir / "manifest.json").read_text(encoding="utf-8")))

    raw = pd.concat(raw_frames, ignore_index=True, sort=False)
    adjusted = pd.concat(adjusted_frames, ignore_index=True, sort=False)
    raw_path = output_dir / "player_season_raw.parquet"
    adjusted_path = output_dir / "player_season_adjusted.parquet"
    raw.to_parquet(raw_path, index=False, compression="zstd")
    adjusted.to_parquet(adjusted_path, index=False, compression="zstd")
    manifest = {
        "dataset": f"player_{start_season}_{end_season}",
        "start_season": start_season,
        "end_season": end_season,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seasons": [m["season"] for m in manifests],
        "player_season_raw_rows": len(raw),
        "player_season_adjusted_rows": len(adjusted),
        "unique_players": int(adjusted["player_id"].nunique()),
        "position_counts": adjusted["position"].value_counts().to_dict(),
        "raw_output": str(raw_path),
        "adjusted_output": str(adjusted_path),
        "season_manifests": [str(ROOT / "data" / f"player_{m['season']}" / "manifest.json") for m in manifests],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-season", type=int, default=DEFAULT_START)
    parser.add_argument("--end-season", type=int, default=DEFAULT_END)
    parser.add_argument("--fpi-path", type=Path, default=ROOT / "data/team_fpi_end_of_year.parquet")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    if args.start_season > args.end_season:
        raise SystemExit("--start-season must be less than or equal to --end-season")
    if not args.fpi_path.exists():
        raise SystemExit(f"FPI file does not exist: {args.fpi_path}")

    parser_module = load_parser()
    manifests = []
    for season in range(args.start_season, args.end_season + 1):
        print(f"[{season}] downloading/processing", flush=True)
        manifest = build_season(
            parser_module,
            season,
            args.fpi_path,
            args.timeout,
            args.retries,
            args.skip_download,
        )
        manifests.append(manifest)
        print(
            f"[{season}] game_rows={manifest['player_game_rows']} "
            f"eligible={manifest['model_eligible_player_game_rows']} "
            f"season_rows={manifest['player_season_rows']}",
            flush=True,
        )
    combined = combine_seasons(args.start_season, args.end_season)
    print(json.dumps(combined, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
