#!/usr/bin/env python3
"""Build NFL identity links and compact fantasy outcomes for college players."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COLLEGE_PATH = ROOT / "data/player_2014_2025/player_season_adjusted.parquet"
DEFAULT_CACHE_DIR = ROOT / "data/source/nflverse"
DEFAULT_OUTPUT_DIR = ROOT / "data/nfl_outcomes"
DEFAULT_LINKAGE_OVERRIDES = DEFAULT_OUTPUT_DIR / "linkage_overrides.csv"
NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"

METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "completions": ("completions",),
    "pass_attempts": ("attempts", "pass_attempts"),
    "pass_yards": ("passing_yards", "pass_yards"),
    "pass_touchdowns": ("passing_tds", "pass_touchdowns"),
    "interceptions": ("passing_interceptions", "interceptions"),
    "rush_attempts": ("rushing_attempts", "rush_attempts"),
    "rush_yards": ("rushing_yards", "rush_yards"),
    "rush_touchdowns": ("rushing_tds", "rush_touchdowns"),
    "targets": ("targets",),
    "receptions": ("receptions",),
    "receiving_yards": ("receiving_yards", "rec_yards"),
    "receiving_touchdowns": ("receiving_tds", "receiving_touchdowns"),
    "passing_2pt_conversions": ("passing_2pt_conversions",),
    "rushing_2pt_conversions": ("rushing_2pt_conversions",),
    "receiving_2pt_conversions": ("receiving_2pt_conversions",),
    "special_teams_touchdowns": ("special_teams_tds",),
    "sack_fumbles_lost": ("sack_fumbles_lost",),
    "rushing_fumbles_lost": ("rushing_fumbles_lost",),
    "receiving_fumbles_lost": ("receiving_fumbles_lost",),
}

def normalize_id(values: pd.Series) -> pd.Series:
    """Normalize numeric and string IDs without converting them to floats."""

    normalized = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return normalized.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})


def normalize_text(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def first_nonempty(values: pd.Series) -> object:
    values = values.dropna().astype(str).str.strip()
    values = values[values.ne("") & values.ne("<NA>")]
    return values.iloc[0] if not values.empty else pd.NA


def unique_join(values: Iterable[object]) -> object:
    cleaned = sorted({str(value).strip() for value in values if pd.notna(value) and str(value).strip()})
    return "|".join(cleaned) if cleaned else pd.NA


def first_existing(frame: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    return next((column for column in candidates if column in frame.columns), None)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def source_record(url: str, path: Path) -> dict[str, object]:
    return {
        "url": url,
        "path": display_path(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def ensure_source(url: str, path: Path, skip_download: bool) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if skip_download:
            raise FileNotFoundError(f"Missing cached source with --skip-download: {path}")
        request = urllib.request.Request(url, headers={"User-Agent": "DynastyModel/0.1"})
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
    return source_record(url, path)


def build_college_aliases(roster_dir: Path) -> pd.DataFrame:
    """Collect legacy ESPN IDs that appear in the college roster cache."""

    roster_paths = sorted(roster_dir.glob("espn_cfb_*/rosters.parquet"))
    if not roster_paths:
        return pd.DataFrame(columns=["college_player_id", "college_espn_aliases"])

    frames = []
    for path in roster_paths:
        roster = pd.read_parquet(path, columns=["athlete_id", "alternate_ids_sdr"])
        roster["college_player_id"] = normalize_id(roster["athlete_id"])
        roster["_alternate_ids"] = roster["alternate_ids_sdr"].map(
            lambda value: [token for token in re.findall(r"\d+", str(value)) if len(token) >= 4]
            if pd.notna(value)
            else []
        )
        roster = roster.explode("_alternate_ids").dropna(subset=["college_player_id", "_alternate_ids"])
        roster["_alternate_ids"] = normalize_id(roster["_alternate_ids"])
        roster = roster[roster["_alternate_ids"].ne(roster["college_player_id"])]
        frames.append(roster[["college_player_id", "_alternate_ids"]])

    aliases = pd.concat(frames, ignore_index=True).drop_duplicates()
    aliases = (
        aliases.groupby("college_player_id", as_index=False)
        .agg(college_espn_aliases=("_alternate_ids", unique_join))
    )
    return aliases


def build_college_universe(path: Path, roster_dir: Path) -> pd.DataFrame:
    columns = ["season", "team_id", "player_id", "athlete_name", "position"]
    college = pd.read_parquet(path, columns=columns)
    college["college_player_id"] = normalize_id(college["player_id"])
    college["season"] = pd.to_numeric(college["season"], errors="coerce")
    college = college.dropna(subset=["college_player_id", "season"])
    college["team_id"] = normalize_id(college["team_id"])
    college["athlete_name"] = normalize_text(college["athlete_name"])
    college["position"] = normalize_text(college["position"])

    universe = (
        college.groupby("college_player_id", as_index=False)
        .agg(
            athlete_name=("athlete_name", first_nonempty),
            college_first_season=("season", "min"),
            college_last_season=("season", "max"),
            college_seasons=("season", "nunique"),
            college_teams=("team_id", "nunique"),
            college_positions=("position", unique_join),
        )
    )
    universe["college_first_season"] = universe["college_first_season"].astype(int)
    universe["college_last_season"] = universe["college_last_season"].astype(int)
    universe["college_seasons"] = universe["college_seasons"].astype(int)
    universe["college_teams"] = universe["college_teams"].astype(int)
    aliases = build_college_aliases(roster_dir)
    return universe.merge(aliases, on="college_player_id", how="left")


def build_linkage(
    college: pd.DataFrame,
    nfl_players_path: Path,
    overrides_path: Path | None = None,
) -> tuple[pd.DataFrame, set[str]]:
    nfl = pd.read_parquet(nfl_players_path)
    gsis_column = first_existing(nfl, ("gsis_id", "player_id"))
    espn_column = first_existing(nfl, ("espn_id",))
    if not gsis_column or not espn_column:
        raise ValueError("NFL players source must contain gsis_id and espn_id")

    nfl["nfl_gsis_id"] = normalize_id(nfl[gsis_column])
    nfl["nfl_espn_id"] = normalize_id(nfl[espn_column])
    nfl = nfl.dropna(subset=["nfl_gsis_id"])
    espn_counts = nfl.dropna(subset=["nfl_espn_id"]).groupby("nfl_espn_id")["nfl_gsis_id"].nunique()
    ambiguous_espn_ids = set(espn_counts[espn_counts > 1].index.astype(str))
    unique_nfl = nfl[nfl["nfl_espn_id"].notna() & ~nfl["nfl_espn_id"].isin(ambiguous_espn_ids)].copy()
    unique_nfl = unique_nfl.drop_duplicates("nfl_espn_id")

    fields = {
        "nfl_gsis_id": "nfl_gsis_id",
        "nfl_espn_id": "nfl_espn_id",
        "nfl_display_name": first_existing(unique_nfl, ("display_name", "football_name", "full_name")),
        "nfl_position": first_existing(unique_nfl, ("position", "position_group")),
        "nfl_college_name": first_existing(unique_nfl, ("college_name", "college")),
        "rookie_season": first_existing(unique_nfl, ("rookie_season",)),
        "last_season": first_existing(unique_nfl, ("last_season",)),
        "draft_year": first_existing(unique_nfl, ("draft_year",)),
        "draft_round": first_existing(unique_nfl, ("draft_round",)),
        "draft_pick": first_existing(unique_nfl, ("draft_pick", "draft_number")),
        "draft_team": first_existing(unique_nfl, ("draft_team",)),
        "pfr_id": first_existing(unique_nfl, ("pfr_id",)),
    }
    nfl_link = unique_nfl[[column for column in fields.values() if column]].copy()
    nfl_link = nfl_link.rename(columns={source: output for output, source in fields.items() if source})
    for output in fields:
        if output not in nfl_link.columns:
            nfl_link[output] = pd.NA
    override_nfl_link = nfl[[column for column in fields.values() if column]].copy()
    override_nfl_link = override_nfl_link.rename(columns={source: output for output, source in fields.items() if source})
    for output in fields:
        if output not in override_nfl_link.columns:
            override_nfl_link[output] = pd.NA
    override_nfl_link = override_nfl_link.drop_duplicates("nfl_gsis_id")
    direct_link = college[["college_player_id"]].merge(
        nfl_link,
        left_on="college_player_id",
        right_on="nfl_espn_id",
        how="left",
    )

    alias_rows = college[["college_player_id", "college_espn_aliases"]].dropna(subset=["college_espn_aliases"]).copy()
    alias_rows["nfl_espn_id"] = alias_rows["college_espn_aliases"].astype(str).str.split("|")
    alias_rows = alias_rows.explode("nfl_espn_id")
    alias_rows["nfl_espn_id"] = normalize_id(alias_rows["nfl_espn_id"])
    alias_matches = alias_rows.merge(nfl_link, on="nfl_espn_id", how="inner")
    alias_counts = alias_matches.groupby("college_player_id")["nfl_gsis_id"].nunique()
    valid_alias_players = set(alias_counts[alias_counts.eq(1)].index)
    alias_link = alias_matches[alias_matches["college_player_id"].isin(valid_alias_players)].drop_duplicates("college_player_id")
    alias_link = college[["college_player_id"]].merge(alias_link, on="college_player_id", how="left")

    override_link = college[["college_player_id"]].copy()
    override_link["nfl_gsis_id"] = pd.NA
    if overrides_path and overrides_path.exists():
        overrides = pd.read_csv(overrides_path, dtype="string")
        required = {"college_player_id", "nfl_gsis_id"}
        missing = required - set(overrides.columns)
        if missing:
            raise ValueError(f"Linkage overrides missing required columns: {sorted(missing)}")
        if "review_status" in overrides.columns:
            accepted = overrides["review_status"].fillna("accepted").isin(
                ["accepted", "reviewed", "auto_accepted"]
            )
            overrides = overrides[accepted].copy()
        overrides["college_player_id"] = normalize_id(overrides["college_player_id"])
        overrides["nfl_gsis_id"] = normalize_id(overrides["nfl_gsis_id"])
        overrides = overrides.dropna(subset=["college_player_id", "nfl_gsis_id"])
        if overrides["college_player_id"].duplicated().any():
            raise ValueError("Linkage overrides contain duplicate college_player_id values")
        if overrides["nfl_gsis_id"].duplicated().any():
            raise ValueError("Linkage overrides contain duplicate nfl_gsis_id values")
        unknown_gsis = set(overrides["nfl_gsis_id"]) - set(override_nfl_link["nfl_gsis_id"].dropna())
        if unknown_gsis:
            raise ValueError(f"Linkage overrides reference unknown NFL IDs: {sorted(unknown_gsis)}")
        override_link = override_link.drop(columns=["nfl_gsis_id"]).merge(
            overrides[["college_player_id", "nfl_gsis_id"]], on="college_player_id", how="left"
        )
        override_link = override_link.merge(
            override_nfl_link, on="nfl_gsis_id", how="left", validate="many_to_one"
        )

    linkage = college.copy()
    for field in fields:
        linkage[field] = direct_link[field]
        missing_direct = direct_link["nfl_gsis_id"].isna()
        linkage.loc[missing_direct, field] = alias_link.loc[missing_direct, field].to_numpy()

    direct = direct_link["nfl_gsis_id"].notna()
    alternate = ~direct & alias_link["nfl_gsis_id"].notna()
    reviewed = override_link["nfl_gsis_id"].notna()
    if reviewed.any():
        for field in fields:
            linkage.loc[reviewed, field] = override_link.loc[reviewed, field].to_numpy()
    alias_conflict = alias_counts[alias_counts.gt(1)].index
    alias_ambiguous = college["college_espn_aliases"].fillna("").astype(str).map(
        lambda aliases: any(alias in ambiguous_espn_ids for alias in aliases.split("|") if alias)
    )
    ambiguous_direct = ~direct & ~alternate & ~reviewed & college["college_player_id"].isin(ambiguous_espn_ids)
    ambiguous_alternate = ~direct & ~alternate & ~reviewed & (
        college["college_player_id"].isin(alias_conflict) | alias_ambiguous
    )
    linkage["match_method"] = np.select(
        [direct, alternate, reviewed, ambiguous_direct, ambiguous_alternate],
        [
            "direct_espn_id", "alternate_espn_id", "reviewed_exact_name_position_school",
            "ambiguous_espn_id", "ambiguous_alternate_espn_id",
        ],
        default="unmatched",
    )
    linkage["match_confidence"] = np.select(
        [direct, alternate, reviewed],
        [1.0, 0.99, 0.97],
        default=np.nan,
    )
    linkage["review_status"] = np.select(
        [direct | alternate, reviewed, ambiguous_direct | ambiguous_alternate],
        ["auto_accepted", "reviewed", "needs_review"],
        default="unmatched",
    )
    linkage["nfl_roster_seen"] = False
    linkage["nfl_stats_seen"] = False
    linkage["nfl_game_played"] = False
    linkage["fantasy_relevant"] = False
    return linkage, ambiguous_espn_ids


def load_roster_summary(
    path: Path,
    matched_gsis: set[str],
    season: int,
    include_postseason: bool,
) -> pd.DataFrame:
    roster = pd.read_parquet(path)
    id_column = first_existing(roster, ("gsis_id", "player_id"))
    season_column = first_existing(roster, ("season",))
    if not id_column or not season_column:
        raise ValueError(f"Roster source is missing an ID or season column: {path}")
    roster["nfl_gsis_id"] = normalize_id(roster[id_column])
    roster["nfl_season"] = pd.to_numeric(roster[season_column], errors="coerce")
    roster = roster[roster["nfl_season"].eq(season) & roster["nfl_gsis_id"].isin(matched_gsis)].copy()
    game_type = first_existing(roster, ("game_type", "season_type"))
    if game_type and not include_postseason:
        roster = roster[roster[game_type].astype("string").str.upper().isin({"REG", "REGULAR"})]
    if roster.empty:
        return pd.DataFrame(columns=["nfl_gsis_id", "nfl_season", "nfl_roster_seen"])

    week_column = first_existing(roster, ("week", "roster_week"))
    team_column = first_existing(roster, ("team", "team_abbreviation", "team_id"))
    status_column = first_existing(roster, ("status", "status_description_abbr"))
    roster["_week"] = normalize_text(roster[week_column]) if week_column else pd.Series(range(len(roster)), index=roster.index, dtype="string")
    roster["_team"] = normalize_text(roster[team_column]) if team_column else pd.Series(pd.NA, index=roster.index, dtype="string")
    roster["_status"] = normalize_text(roster[status_column]) if status_column else pd.Series(pd.NA, index=roster.index, dtype="string")
    roster = roster.drop_duplicates(["nfl_gsis_id", "nfl_season", "_week", "_team"])
    summary = (
        roster.groupby(["nfl_gsis_id", "nfl_season"], as_index=False)
        .agg(
            roster_weeks=("_week", "nunique"),
            roster_teams=("_team", unique_join),
            roster_statuses=("_status", unique_join),
        )
    )
    summary["nfl_roster_seen"] = True
    return summary


def _resolve_stat_metrics(stats: pd.DataFrame) -> pd.DataFrame:
    for output, aliases in METRIC_ALIASES.items():
        source = first_existing(stats, aliases)
        if source:
            stats[output] = pd.to_numeric(stats[source], errors="coerce").fillna(0.0)
        else:
            stats[output] = 0.0
    return stats


def calculate_fantasy_points(stats: pd.DataFrame) -> pd.DataFrame:
    passing = (
        stats["pass_yards"] * 0.04
        + stats["pass_touchdowns"] * 4
        - stats["interceptions"] * 2
    )
    skill = (
        stats["rush_yards"] * 0.1
        + stats["rush_touchdowns"] * 6
        + stats["receiving_yards"] * 0.1
        + stats["receiving_touchdowns"] * 6
        + stats["special_teams_touchdowns"] * 6
        + (
            stats["passing_2pt_conversions"]
            + stats["rushing_2pt_conversions"]
            + stats["receiving_2pt_conversions"]
        ) * 2
        - (
            stats["sack_fumbles_lost"]
            + stats["rushing_fumbles_lost"]
            + stats["receiving_fumbles_lost"]
        ) * 2
    )
    non_ppr = passing + skill
    stats["fantasy_points_non_ppr"] = non_ppr
    stats["fantasy_points_half_ppr"] = non_ppr + stats["receptions"] * 0.5
    stats["fantasy_points_full_ppr"] = non_ppr + stats["receptions"]
    return stats


def load_stats_summary(
    path: Path,
    matched_gsis: set[str],
    season: int,
    include_postseason: bool,
) -> pd.DataFrame:
    stats = pd.read_parquet(path)
    id_column = first_existing(stats, ("player_id", "gsis_id", "player_gsis_id"))
    season_column = first_existing(stats, ("season",))
    if not id_column or not season_column:
        raise ValueError(f"Stats source is missing an ID or season column: {path}")
    stats["nfl_gsis_id"] = normalize_id(stats[id_column])
    stats["nfl_season"] = pd.to_numeric(stats[season_column], errors="coerce")
    stats = stats[stats["nfl_season"].eq(season) & stats["nfl_gsis_id"].isin(matched_gsis)].copy()
    season_type = first_existing(stats, ("season_type",))
    if season_type and not include_postseason:
        stats = stats[stats[season_type].astype("string").str.upper().eq("REG")]
    if stats.empty:
        return pd.DataFrame(columns=["nfl_gsis_id", "nfl_season", "nfl_stats_seen"])

    stats = _resolve_stat_metrics(stats)
    stats = calculate_fantasy_points(stats)
    week_column = first_existing(stats, ("week",))
    team_column = first_existing(stats, ("team", "team_abbreviation"))
    position_column = first_existing(stats, ("position", "position_group"))
    game_column = first_existing(stats, ("game_id",))
    stats["_week"] = normalize_text(stats[week_column]) if week_column else pd.Series(range(len(stats)), index=stats.index, dtype="string")
    stats["_team"] = normalize_text(stats[team_column]) if team_column else pd.Series(pd.NA, index=stats.index, dtype="string")
    stats["_position"] = normalize_text(stats[position_column]) if position_column else pd.Series(pd.NA, index=stats.index, dtype="string")
    if game_column and stats[game_column].notna().any():
        stats["_game"] = normalize_text(stats[game_column])
    else:
        stats["_game"] = stats["nfl_season"].astype("string") + ":" + stats["_week"] + ":" + stats["_team"].fillna("UNKNOWN")
    stats["_row"] = 1
    stats["_offensive_opportunity"] = (
        stats["pass_attempts"] + stats["rush_attempts"] + stats["targets"] + stats["receptions"]
    ).gt(0)

    sum_columns = list(METRIC_ALIASES) + [
        "fantasy_points_non_ppr",
        "fantasy_points_half_ppr",
        "fantasy_points_full_ppr",
    ]
    aggregation: dict[str, tuple[str, str | callable]] = {
        "stats_rows": ("_row", "sum"),
        "stat_weeks": ("_week", "nunique"),
        "games_played_est": ("_game", "nunique"),
        "nfl_teams": ("_team", unique_join),
        "nfl_position": ("_position", first_nonempty),
        "offensive_opportunity": ("_offensive_opportunity", "max"),
    }
    aggregation.update({column: (column, "sum") for column in sum_columns})
    summary = stats.groupby(["nfl_gsis_id", "nfl_season"], as_index=False).agg(**aggregation)
    summary["nfl_stats_seen"] = True
    summary["nfl_game_played"] = summary["games_played_est"].gt(0)
    summary["fantasy_relevant"] = summary["offensive_opportunity"].astype(bool)
    return summary


def combine_season_rows(roster: pd.DataFrame, stats: pd.DataFrame, linkage: pd.DataFrame) -> pd.DataFrame:
    keys = ["nfl_gsis_id", "nfl_season"]
    season = roster.merge(stats, on=keys, how="outer", suffixes=("", "_stats"))
    for column in ("nfl_roster_seen", "nfl_stats_seen", "nfl_game_played", "fantasy_relevant", "offensive_opportunity"):
        if column not in season:
            season[column] = False
        season[column] = season[column].astype("boolean").fillna(False).astype(bool)
    numeric_columns = [
        "roster_weeks", "stat_weeks", "games_played_est", "stats_rows", *METRIC_ALIASES,
        "fantasy_points_non_ppr", "fantasy_points_half_ppr", "fantasy_points_full_ppr",
    ]
    for column in numeric_columns:
        if column not in season:
            season[column] = 0.0
        season[column] = pd.to_numeric(season[column], errors="coerce").fillna(0.0)
    for column in ("roster_teams", "roster_statuses", "nfl_teams", "nfl_position"):
        if column not in season:
            season[column] = pd.NA
    season["nfl_season"] = season["nfl_season"].astype(int)
    season["row_scope"] = "all_teams"
    identity = linkage[
        [
            "college_player_id", "athlete_name", "nfl_gsis_id", "nfl_display_name", "nfl_position",
            "rookie_season", "last_season", "draft_year", "draft_round", "draft_pick", "draft_team",
        ]
    ].dropna(subset=["nfl_gsis_id"]).drop_duplicates("nfl_gsis_id")
    season = season.merge(identity, on="nfl_gsis_id", how="left", suffixes=("", "_identity"))
    if "nfl_position_identity" in season.columns:
        season["nfl_position"] = season["nfl_position"].fillna(season["nfl_position_identity"])
    season["nfl_roster_seen"] = season["nfl_roster_seen"] | season["roster_weeks"].gt(0)
    season["nfl_stats_seen"] = season["nfl_stats_seen"] | season["stats_rows"].gt(0)
    season["nfl_game_played"] = season["nfl_game_played"] | season["games_played_est"].gt(0)
    season["fantasy_relevant"] = season["fantasy_relevant"] | season["offensive_opportunity"]
    return season.sort_values(["college_player_id", "nfl_season"]).reset_index(drop=True)


def build_career_rows(season: pd.DataFrame, start_season: int, end_season: int) -> pd.DataFrame:
    if season.empty:
        return season.copy()
    group_keys = ["college_player_id", "nfl_gsis_id"]
    sum_columns = [
        "roster_weeks", "stat_weeks", "games_played_est", "stats_rows", *METRIC_ALIASES,
        "fantasy_points_non_ppr", "fantasy_points_half_ppr", "fantasy_points_full_ppr",
    ]
    career = season.groupby(group_keys, as_index=False)[sum_columns].sum()
    metadata = (
        season.sort_values("nfl_season")
        .groupby(group_keys, as_index=False)
        .agg(
            athlete_name=("athlete_name", first_nonempty),
            nfl_display_name=("nfl_display_name", first_nonempty),
            nfl_position=("nfl_position", first_nonempty),
            nfl_position_from_stats=("nfl_position", first_nonempty),
            rookie_season=("rookie_season", first_nonempty),
            last_season=("last_season", first_nonempty),
            draft_year=("draft_year", first_nonempty),
            draft_round=("draft_round", first_nonempty),
            draft_pick=("draft_pick", first_nonempty),
            draft_team=("draft_team", first_nonempty),
            nfl_teams=("nfl_teams", unique_join),
            first_observed_nfl_season=("nfl_season", "min"),
            last_observed_nfl_season=("nfl_season", "max"),
            observed_nfl_seasons=("nfl_season", "nunique"),
            roster_seasons=("nfl_roster_seen", "sum"),
            stats_seasons=("nfl_stats_seen", "sum"),
            nfl_roster_seen=("nfl_roster_seen", "max"),
            nfl_stats_seen=("nfl_stats_seen", "max"),
            nfl_game_played=("nfl_game_played", "max"),
            fantasy_relevant=("fantasy_relevant", "max"),
        )
    )
    career = career.merge(metadata, on=group_keys, how="left")
    career["rookie_season"] = pd.to_numeric(career["rookie_season"], errors="coerce")
    career["last_season"] = pd.to_numeric(career["last_season"], errors="coerce")
    career["career_window_status"] = np.select(
        [
            career["rookie_season"].lt(start_season),
            career["last_season"].gt(end_season),
            career["rookie_season"].isna() | career["last_season"].isna(),
        ],
        ["left_censored_before_window", "right_censored_after_window", "unknown"],
        default="complete_within_window",
    )
    career["career_complete_within_window"] = career["career_window_status"].eq("complete_within_window")
    career["row_scope"] = "career"
    return career.sort_values(["college_player_id", "nfl_gsis_id"]).reset_index(drop=True)


def build_manifest(
    output_dir: Path,
    college_path: Path,
    source_records: list[dict[str, object]],
    linkage: pd.DataFrame,
    season: pd.DataFrame,
    career: pd.DataFrame,
    start_season: int,
    end_season: int,
    include_postseason: bool,
) -> dict[str, object]:
    return {
        "dataset": "nfl_outcomes",
        "college_source": display_path(college_path),
        "nfl_start_season": start_season,
        "nfl_end_season": end_season,
        "season_scope": "REG+POST" if include_postseason else "REG",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_records": source_records,
        "counts": {
            "college_players": int(len(linkage)),
            "direct_espn_matches": int(linkage["match_method"].eq("direct_espn_id").sum()),
            "alternate_espn_matches": int(linkage["match_method"].eq("alternate_espn_id").sum()),
            "ambiguous_espn_ids": int(linkage["match_method"].eq("ambiguous_espn_id").sum()),
            "ambiguous_alternate_espn_ids": int(linkage["match_method"].eq("ambiguous_alternate_espn_id").sum()),
            "reviewed_exact_name_position_school_matches": int(
                linkage["match_method"].eq("reviewed_exact_name_position_school").sum()
            ),
            "unmatched_college_players": int(linkage["match_method"].eq("unmatched").sum()),
            "linked_nfl_season_rows": int(len(season)),
            "linked_nfl_career_rows": int(len(career)),
            "nfl_game_played_players": int(linkage["nfl_game_played"].sum()),
            "fantasy_relevant_players": int(linkage["fantasy_relevant"].sum()),
        },
        "outputs": {
            "player_linkage": display_path(output_dir / "player_linkage.parquet"),
            "nfl_player_season": display_path(output_dir / "nfl_player_season.parquet"),
            "nfl_player_career": display_path(output_dir / "nfl_player_career.parquet"),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--college-path", type=Path, default=DEFAULT_COLLEGE_PATH)
    parser.add_argument("--college-roster-dir", type=Path, default=ROOT / "data/source")
    parser.add_argument("--nfl-start-season", type=int, default=2018)
    parser.add_argument("--nfl-end-season", type=int, default=2025)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--linkage-overrides-path", type=Path, default=DEFAULT_LINKAGE_OVERRIDES)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--include-postseason", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.college_path = args.college_path.resolve()
    args.college_roster_dir = args.college_roster_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.nfl_start_season > args.nfl_end_season:
        raise ValueError("--nfl-start-season must be <= --nfl-end-season")
    if not args.college_path.exists():
        raise FileNotFoundError(f"College source not found: {args.college_path}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_records = []
    players_url = f"{NFLVERSE_BASE}/players/players.parquet"
    players_path = args.cache_dir / "players.parquet"
    source_records.append(ensure_source(players_url, players_path, args.skip_download))
    college = build_college_universe(args.college_path, args.college_roster_dir)
    linkage, _ = build_linkage(college, players_path, args.linkage_overrides_path.resolve())
    matched_gsis = set(linkage["nfl_gsis_id"].dropna().astype(str))

    roster_summaries = []
    stats_summaries = []
    for season in range(args.nfl_start_season, args.nfl_end_season + 1):
        roster_url = f"{NFLVERSE_BASE}/weekly_rosters/roster_weekly_{season}.parquet"
        roster_path = args.cache_dir / f"roster_weekly_{season}.parquet"
        source_records.append(ensure_source(roster_url, roster_path, args.skip_download))
        roster_summaries.append(load_roster_summary(roster_path, matched_gsis, season, args.include_postseason))

        stats_url = f"{NFLVERSE_BASE}/stats_player/stats_player_week_{season}.parquet"
        stats_path = args.cache_dir / f"stats_player_week_{season}.parquet"
        source_records.append(ensure_source(stats_url, stats_path, args.skip_download))
        stats_summaries.append(load_stats_summary(stats_path, matched_gsis, season, args.include_postseason))

    roster = pd.concat(roster_summaries, ignore_index=True) if roster_summaries else pd.DataFrame()
    stats = pd.concat(stats_summaries, ignore_index=True) if stats_summaries else pd.DataFrame()
    season_rows = combine_season_rows(roster, stats, linkage)
    career_rows = build_career_rows(season_rows, args.nfl_start_season, args.nfl_end_season)

    # Backfill player-level flags from the compact rows without widening every season row.
    flags = (
        season_rows.groupby("college_player_id", as_index=False)
        .agg(
            nfl_roster_seen=("nfl_roster_seen", "max"),
            nfl_stats_seen=("nfl_stats_seen", "max"),
            nfl_game_played=("nfl_game_played", "max"),
            fantasy_relevant=("fantasy_relevant", "max"),
        )
    )
    linkage = linkage.drop(columns=["nfl_roster_seen", "nfl_stats_seen", "nfl_game_played", "fantasy_relevant"])
    linkage = linkage.merge(flags, on="college_player_id", how="left")
    for column in ("nfl_roster_seen", "nfl_stats_seen", "nfl_game_played", "fantasy_relevant"):
        linkage[column] = linkage[column].astype("boolean").fillna(False).astype(bool)

    linkage.to_parquet(args.output_dir / "player_linkage.parquet", index=False)
    season_rows.to_parquet(args.output_dir / "nfl_player_season.parquet", index=False)
    career_rows.to_parquet(args.output_dir / "nfl_player_career.parquet", index=False)
    manifest = build_manifest(
        args.output_dir,
        args.college_path,
        source_records,
        linkage,
        season_rows,
        career_rows,
        args.nfl_start_season,
        args.nfl_end_season,
        args.include_postseason,
    )
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
