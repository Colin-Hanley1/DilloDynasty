#!/usr/bin/env python3
"""Ingest 2025 college football player-game and player-season rows.

The pilot uses ESPN-derived advanced player tables as a correctness baseline.
The source PBP and participant files are downloaded alongside them so the
custom PBP compiler can be validated against the same season later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SEASON = 2025
SOURCE_BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
DEFAULT_SOURCE_DIR = Path("data/source/espn_cfb_2025")
DEFAULT_OUTPUT_DIR = Path("data/player_2025")
DEFAULT_FPI_PATH = Path("data/team_fpi_end_of_year.parquet")

SOURCES = {
    "pbp": f"{SOURCE_BASE}/espn_cfb_pbp/play_by_play_{SEASON}.parquet",
    "participants": f"{SOURCE_BASE}/espn_cfb_play_participants/play_participants_{SEASON}.parquet",
    "rosters": f"{SOURCE_BASE}/espn_cfb_rosters/cfb_rosters_{SEASON}.parquet",
    "schedules": f"{SOURCE_BASE}/cfb_schedules/cfb_schedules_{SEASON}.parquet",
    "player_box": f"{SOURCE_BASE}/espn_cfb_player_box/player_box_{SEASON}.parquet",
    "adv_passing": f"{SOURCE_BASE}/espn_cfb_adv_passing/adv_passing_{SEASON}.parquet",
    "adv_rushing": f"{SOURCE_BASE}/espn_cfb_adv_rushing/adv_rushing_{SEASON}.parquet",
    "adv_receiving": f"{SOURCE_BASE}/espn_cfb_adv_receiving/adv_receiving_{SEASON}.parquet",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_sources(source_dir: Path, timeout: int, retries: int) -> dict[str, dict[str, object]]:
    source_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, object]] = {}

    for name, url in SOURCES.items():
        destination = source_dir / f"{name}.parquet"
        if not destination.exists() or destination.stat().st_size == 0:
            temporary = destination.with_suffix(".parquet.part")
            last_error = "unknown error"
            for attempt in range(1, retries + 1):
                command = [
                    "curl", "-L", "--fail", "--silent", "--show-error",
                    "--max-time", str(timeout), "-A", "DynastyModel/0.1",
                    "-o", str(temporary), url,
                ]
                result = subprocess.run(command, capture_output=True, text=True, check=False)
                if result.returncode == 0:
                    temporary.replace(destination)
                    break
                last_error = result.stderr.strip() or f"curl exit {result.returncode}"
                temporary.unlink(missing_ok=True)
                if attempt == retries:
                    raise RuntimeError(f"failed to fetch {name}: {last_error}")

        manifest[name] = {
            "url": url,
            "path": str(destination),
            "size_bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        }
        if destination.stat().st_size == 0:
            raise RuntimeError(f"fetched empty source file for {name}")
    return manifest


def first_existing(frame: pd.DataFrame, names: list[str]) -> str | None:
    return next((name for name in names if name in frame.columns), None)


def as_id(series: pd.Series) -> pd.Series:
    return series.astype("string").str.replace(r"\.0$", "", regex=True)


def name_key(value: object) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"[^a-z0-9 ]", "", str(value).casefold())
    text = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_position(value: object) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    position = str(value).upper().strip()
    aliases = {
        "QUARTERBACK": "QB",
        "QB": "QB",
        "RUNNING BACK": "RB",
        "RUNNINGBACK": "RB",
        "HALFBACK": "RB",
        "TAILBACK": "RB",
        "HB": "RB",
        "RB": "RB",
        "FULLBACK": "RB",
        "FB": "RB",
        "WIDE RECEIVER": "WR",
        "WIDERECEIVER": "WR",
        "WR": "WR",
        "TIGHT END": "TE",
        "TIGHTEND": "TE",
        "TE": "TE",
    }
    return aliases.get(position, position if position in {"QB", "RB", "WR", "TE"} else "UNKNOWN")


def load_roster(path: Path) -> pd.DataFrame:
    roster = pd.read_parquet(path)
    athlete_id = first_existing(roster, ["athlete_id", "player_id"])
    team_id = first_existing(roster, ["team_id", "teamId"])
    name = first_existing(roster, ["athlete_display_name", "athlete_name", "full_name", "display_name"])
    position = first_existing(
        roster,
        ["position_abbreviation", "position", "position_name", "position_display_name"],
    )
    if not all((athlete_id, team_id, name)):
        raise ValueError(f"roster schema missing identity columns: {list(roster.columns)}")

    columns = [athlete_id, team_id, name] + ([position] if position else [])
    result = roster[columns].copy()
    result.columns = ["player_id", "team_id", "athlete_name"] + (["position_raw"] if position else [])
    result["player_id"] = as_id(result["player_id"])
    result["team_id"] = as_id(result["team_id"])
    result["name_key"] = result["athlete_name"].map(name_key)
    if position:
        result["position_raw"] = result["position_raw"].astype("string").str.upper()
        result["position"] = result["position_raw"].map(normalize_position)
    else:
        # Some older roster artifacts omit the resolved position. Keep the
        # identity row and surface UNKNOWN in the quality report rather than
        # silently dropping receiver production.
        result["position_raw"] = pd.NA
        result["position"] = "UNKNOWN"
    result = result[result["player_id"].notna() & result["team_id"].notna() & result["name_key"].ne("")]
    result["identity_candidates"] = result.groupby(["team_id", "name_key"])["player_id"].transform("nunique")
    return result.drop_duplicates(["team_id", "name_key", "player_id"])


def load_schedule(path: Path) -> pd.DataFrame:
    schedule = pd.read_parquet(path)
    game_id = first_existing(schedule, ["game_id", "id"])
    home_id = first_existing(schedule, ["home_team_id", "home_id", "homeTeamId"])
    away_id = first_existing(schedule, ["away_team_id", "away_id", "awayTeamId"])
    if not all((game_id, home_id, away_id)):
        raise ValueError(f"schedule schema missing game/team columns: {list(schedule.columns)}")

    result = schedule[[game_id, home_id, away_id]].copy()
    result.columns = ["game_id", "home_team_id", "away_team_id"]
    result["game_id"] = as_id(result["game_id"])
    result["home_team_id"] = as_id(result["home_team_id"])
    result["away_team_id"] = as_id(result["away_team_id"])
    return result


def attach_game_context(frame: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["game_id"] = as_id(frame["game_id"])
    frame["team_id"] = as_id(frame["team_id"])
    frame = frame.merge(schedule, on="game_id", how="left", validate="many_to_one")
    frame["opponent_id"] = frame["home_team_id"].where(
        frame["team_id"].eq(frame["away_team_id"]), frame["away_team_id"]
    )
    return frame.drop(columns=["home_team_id", "away_team_id"])


def resolve_players(frame: pd.DataFrame, roster: pd.DataFrame, name_column: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["name_key"] = frame[name_column].map(name_key)
    lookup = roster[["team_id", "name_key", "player_id", "athlete_name", "position", "identity_candidates"]]
    # A name/team collision must not multiply the advanced-table row. Prefer a
    # recognized fantasy position when one candidate is usable, but preserve
    # the ambiguity flag so downstream users can exclude or review it.
    lookup = (
        lookup.assign(_position_priority=lookup["position"].isin(["QB", "RB", "WR", "TE"]).astype(int))
        .sort_values(["team_id", "name_key", "_position_priority", "player_id"], ascending=[True, True, False, True])
        .drop_duplicates(["team_id", "name_key"], keep="first")
        .drop(columns="_position_priority")
    )
    frame = frame.merge(lookup, on=["team_id", "name_key"], how="left", suffixes=("", "_roster"))
    frame["identity_missing"] = frame["player_id"].isna()
    frame["identity_ambiguous"] = frame["identity_candidates"].fillna(0).gt(1)
    return frame.drop(columns=["name_key", "identity_candidates"])


def load_position_table(path: Path, role: str, roster: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    source = pd.read_parquet(path)
    name_column = {
        "QB": "passer_player_name",
        "RB_RUSH": "rusher_player_name",
        "RECEIVING": "receiver_player_name",
    }[role]
    if name_column not in source.columns:
        raise ValueError(f"{path} missing {name_column}; columns: {list(source.columns)}")
    if "team_id" not in source.columns:
        # The advanced tables carry both a numeric ESPN team ID and a display
        # name. Always prefer the ID for joins; using pos_team would make every
        # roster and FPI join fail while still producing plausible-looking rows.
        for candidate in ("pos_team_id", "pos_team"):
            if candidate in source.columns:
                source = source.rename(columns={candidate: "team_id"})
                break
    if "team_id" not in source.columns:
        raise ValueError(f"{path} missing pos_team/team_id; columns: {list(source.columns)}")
    source = source[source[name_column].notna() & source[name_column].ne("TEAM")].copy()
    source = attach_game_context(source, schedule)
    source = resolve_players(source, roster, name_column)
    source["season"] = SEASON
    source["position_source"] = role
    source["position"] = source["position"].fillna("UNKNOWN")

    rename = {
        "QB": {
            "Att": "pass_attempts", "Comp": "completions", "Yds": "pass_yards",
            "Pass_TD": "pass_touchdowns", "Int": "interceptions", "Sck": "sacks",
            "EPA": "pass_epa_total", "EPA_per_Play": "pass_epa_per_play",
            "WPA": "pass_wpa", "SR": "pass_success_rate",
            "qbr_epa": "qbr_epa", "sack_epa": "sack_epa",
            "pass_epa": "pass_epa_component", "rush_epa": "rush_epa_component",
            "pen_epa": "pen_epa", "spread": "spread", "exp_qbr": "expected_qbr",
        },
        "RB_RUSH": {
            "Car": "rush_attempts", "Yds": "rush_yards", "Rush_TD": "rush_touchdowns",
            "YPC": "rush_yards_per_carry", "EPA": "rush_epa_total",
            "EPA_per_Play": "rush_epa_per_play", "WPA": "rush_wpa", "SR": "rush_success_rate",
            "Fum": "rush_fumbles", "Fum_Lost": "rush_fumbles_lost",
        },
        "RECEIVING": {
            "Tar": "targets", "Rec": "receptions", "Yds": "receiving_yards",
            "YPT": "yards_per_target", "Rec_TD": "receiving_touchdowns", "EPA": "receiving_epa_total",
            "EPA_per_Play": "receiving_epa_per_play",
            "WPA": "receiving_wpa", "SR": "receiving_success_rate",
            "Fum": "receiving_fumbles", "Fum_Lost": "receiving_fumbles_lost",
        },
    }[role]
    keep = [
        "game_id", "season", "week", "team_id", "opponent_id", "player_id", "athlete_name",
        "position", "position_source", "identity_missing", "identity_ambiguous",
    ]
    for old, new in rename.items():
        if old in source.columns:
            source = source.rename(columns={old: new})
            keep.append(new)
    result = source[[column for column in keep if column in source.columns]].copy()
    for column in result.columns:
        if column not in {"game_id", "season", "week", "team_id", "opponent_id", "player_id", "athlete_name", "position", "position_source", "identity_missing", "identity_ambiguous"}:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    if {"pass_attempts", "sacks"}.issubset(result.columns):
        result["dropbacks"] = result["pass_attempts"].fillna(0) + result["sacks"].fillna(0)
    return result


def add_fpi_context(frame: pd.DataFrame, fpi_path: Path) -> pd.DataFrame:
    fpi = pd.read_parquet(fpi_path)
    fpi["team_id"] = as_id(fpi["team_id"])
    columns = [
        "season", "team_id", "fpi", "rank", "defefficiency", "defefficiencyrank",
        "totefficiency", "totefficiencyrank",
    ]
    fpi = fpi[[column for column in columns if column in fpi.columns]].rename(
        columns={
            "team_id": "opponent_id", "fpi": "opponent_fpi", "rank": "opponent_fpi_rank",
            "defefficiency": "opponent_def_efficiency",
            "defefficiencyrank": "opponent_def_efficiency_rank",
            "totefficiency": "opponent_total_efficiency",
            "totefficiencyrank": "opponent_total_efficiency_rank",
        }
    )
    if fpi.duplicated(["season", "opponent_id"]).any():
        raise ValueError("FPI table must contain at most one row per season/opponent_id")
    return frame.merge(fpi, on=["season", "opponent_id"], how="left", validate="many_to_one")


# Metric-specific neutralization. The slope is estimated from 2025 player-game
# rows for each source role, weighted by the metric denominator. The output is
# intentionally conservative and auditable; it is a first-pass contextual
# adjustment, not a final hierarchical opponent model.
ADJUSTMENT_SPECS = {
    "pass_yards": ("pass_yards", "pass_attempts", "pass_yards_adj_total"),
    "pass_epa": ("pass_epa_total", "pass_attempts", "pass_epa_adj_total"),
    "completions": ("completions", "pass_attempts", "completions_adj_total"),
    "pass_touchdowns": ("pass_touchdowns", "pass_attempts", "pass_touchdowns_adj_total"),
    "interceptions": ("interceptions", "pass_attempts", "interceptions_adj_total"),
    "sacks": ("sacks", "dropbacks", "sacks_adj_total"),
    "rush_yards": ("rush_yards", "rush_attempts", "rush_yards_adj_total"),
    "rush_epa": ("rush_epa_total", "rush_attempts", "rush_epa_adj_total"),
    "rush_touchdowns": ("rush_touchdowns", "rush_attempts", "rush_touchdowns_adj_total"),
    "receiving_yards": ("receiving_yards", "targets", "receiving_yards_adj_total"),
    "receiving_epa": ("receiving_epa_total", "targets", "receiving_epa_adj_total"),
    "receptions": ("receptions", "targets", "receptions_adj_total"),
    "receiving_touchdowns": ("receiving_touchdowns", "targets", "receiving_touchdowns_adj_total"),
}

ADJUSTMENT_RATE_BOUNDS = {
    "completions": (0.0, 1.0),
    "pass_touchdowns": (0.0, 1.0),
    "interceptions": (0.0, 1.0),
    "sacks": (0.0, 1.0),
    "rush_touchdowns": (0.0, 1.0),
    "receptions": (0.0, 1.0),
    "receiving_touchdowns": (0.0, 1.0),
}


def weighted_slope(x: pd.Series, y: pd.Series, weights: pd.Series) -> tuple[float, float, int]:
    valid = x.notna() & y.notna() & weights.notna() & weights.gt(0)
    if valid.sum() < 3:
        return 0.0, float(x[valid].mean()) if valid.any() else float("nan"), int(valid.sum())
    x_valid = x[valid].astype(float)
    y_valid = y[valid].astype(float)
    w_valid = weights[valid].astype(float)
    x_mean = float(np.average(x_valid, weights=w_valid))
    y_mean = float(np.average(y_valid, weights=w_valid))
    denominator = float(np.sum(w_valid * (x_valid - x_mean) ** 2))
    if denominator == 0:
        return 0.0, x_mean, int(valid.sum())
    slope = float(np.sum(w_valid * (x_valid - x_mean) * (y_valid - y_mean)) / denominator)
    return slope, x_mean, int(valid.sum())


def add_fpi_adjustments(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    frame = frame.copy()
    parameters: dict[str, dict[str, object]] = {}
    frame["adjustment_method"] = "fpi_neutralized_weighted_slope_v1"
    frame["strength_cutoff"] = f"{SEASON}-season_end"
    frame["strength_source"] = "team_fpi_end_of_year"
    if "opponent_def_efficiency" not in frame.columns:
        frame["adjustment_no_strength"] = True
        return frame, parameters

    frame["adjustment_no_strength"] = frame["opponent_def_efficiency"].isna()
    for metric, (numerator, denominator, adjusted_total) in ADJUSTMENT_SPECS.items():
        if not {numerator, denominator}.issubset(frame.columns):
            continue
        rate = frame[numerator].astype(float) / frame[denominator].replace(0, np.nan).astype(float)
        betas = pd.Series(0.0, index=frame.index)
        neutral_means = pd.Series(np.nan, index=frame.index)
        sample_sizes = pd.Series(0, index=frame.index, dtype="int64")
        role_values = frame["position_source"].fillna("UNKNOWN").unique()
        role_parameters: dict[str, dict[str, object]] = {}
        for role in role_values:
            mask = frame["position_source"].fillna("UNKNOWN").eq(role)
            slope, x_mean, n = weighted_slope(
                frame.loc[mask, "opponent_def_efficiency"],
                rate.loc[mask],
                frame.loc[mask, denominator],
            )
            betas.loc[mask] = slope
            neutral_means.loc[mask] = x_mean
            sample_sizes.loc[mask] = n
            role_parameters[str(role)] = {"beta": slope, "opponent_def_mean": x_mean, "n_rows": n}
        frame[f"{metric}_rate"] = rate
        adjusted_rate = rate - betas * (frame["opponent_def_efficiency"] - neutral_means)
        # FPI coverage is FBS-scoped. When an opponent has no strength value,
        # retain the observed rate as a neutral fallback rather than allowing
        # season aggregation to turn the adjusted total into zero.
        adjusted_rate = adjusted_rate.where(frame["opponent_def_efficiency"].notna(), rate)
        if metric in ADJUSTMENT_RATE_BOUNDS:
            lower, upper = ADJUSTMENT_RATE_BOUNDS[metric]
            adjusted_rate = adjusted_rate.clip(lower=lower, upper=upper)
        frame[f"{metric}_adj_rate"] = adjusted_rate
        frame[adjusted_total] = frame[f"{metric}_adj_rate"] * frame[denominator].astype(float)
        frame[f"{metric}_adjustment_beta"] = betas
        frame[f"{metric}_adjustment_n"] = sample_sizes
        parameters[metric] = {"numerator": numerator, "denominator": denominator, "roles": role_parameters}
    return frame, parameters


SUM_COLUMNS = {
    "pass_attempts", "completions", "pass_yards", "pass_touchdowns", "interceptions", "sacks",
    "dropbacks", "pass_epa_total", "pass_wpa", "qbr_epa", "sack_epa", "pass_epa_component", "rush_epa_component", "pen_epa",
    "rush_attempts", "rush_yards", "rush_touchdowns", "rush_epa_total", "rush_fumbles", "rush_fumbles_lost", "rush_wpa",
    "targets", "receptions", "receiving_yards", "receiving_touchdowns", "receiving_epa_total", "receiving_wpa",
    "receiving_fumbles", "receiving_fumbles_lost",
}


def derive_rates(result: pd.DataFrame) -> pd.DataFrame:
    result = result.copy()

    def divide(numerator: str, denominator: str, output: str) -> None:
        if numerator in result.columns and denominator in result.columns:
            denominator_values = result[denominator].astype(float).replace(0, np.nan)
            result[output] = result[numerator].astype(float) / denominator_values

    divide("completions", "pass_attempts", "completion_rate")
    divide("pass_yards", "pass_attempts", "yards_per_attempt")
    divide("pass_touchdowns", "pass_attempts", "pass_touchdown_rate")
    divide("interceptions", "pass_attempts", "interception_rate")
    divide("sacks", "dropbacks", "sack_rate")
    divide("rush_yards", "rush_attempts", "yards_per_carry")
    divide("rush_touchdowns", "rush_attempts", "rush_touchdown_rate")
    divide("receiving_yards", "targets", "yards_per_target")
    divide("receptions", "targets", "catch_rate")
    divide("receiving_touchdowns", "targets", "receiving_touchdown_rate")
    divide("pass_yards_adj_total", "pass_attempts", "yards_per_attempt_adj")
    divide("pass_epa_adj_total", "pass_attempts", "pass_epa_per_attempt_adj")
    divide("completions_adj_total", "pass_attempts", "completion_rate_adj")
    divide("rush_yards_adj_total", "rush_attempts", "yards_per_carry_adj")
    divide("rush_epa_adj_total", "rush_attempts", "rush_epa_per_carry_adj")
    divide("receiving_yards_adj_total", "targets", "yards_per_target_adj")
    divide("receiving_epa_adj_total", "targets", "receiving_epa_per_target_adj")
    divide("receptions_adj_total", "targets", "catch_rate_adj")
    return result


def aggregate_season(frame: pd.DataFrame, include_adjusted: bool = False) -> pd.DataFrame:
    group_columns = ["season", "team_id", "player_id", "athlete_name", "position"]
    groupby = frame.groupby(group_columns, dropna=False)

    # The source tables can contain multiple role rows for the same player-game
    # (for example a receiver with a rush or pass attempt).  Strength coverage
    # must count unique player-games, not role rows, or multi-role players get
    # over-counted and their opponent means receive duplicate-game weighting.
    context = (
        frame.groupby(group_columns + ["game_id"], dropna=False)
        .agg(
            opponent_fpi=("opponent_fpi", "first"),
            opponent_def_efficiency=("opponent_def_efficiency", "first"),
            opponent_fpi_missing=("opponent_fpi_missing", "max"),
            adjustment_no_strength=("adjustment_no_strength", "max"),
        )
        .reset_index()
    )
    context["_opponent_game_with_fpi"] = context["opponent_fpi"].notna().astype(int)
    context_summary = (
        context.groupby(group_columns, dropna=False)
        .agg(
            opponent_games_with_fpi=("_opponent_game_with_fpi", "sum"),
            opponent_fpi_mean=("opponent_fpi", "mean"),
            opponent_def_efficiency_mean=("opponent_def_efficiency", "mean"),
            opponent_fpi_missing=("opponent_fpi_missing", "mean"),
            adjustment_no_strength=("adjustment_no_strength", "mean"),
        )
        .reset_index()
    )
    aggregation: dict[str, tuple[str, str | object]] = {
        "games": ("game_id", "nunique"),
        "identity_missing": ("identity_missing", "max"),
        "identity_ambiguous": ("identity_ambiguous", "max"),
    }
    for flag in ("opponent_fpi_missing", "position_unknown", "adjustment_no_strength"):
        if flag in frame.columns and flag not in {"opponent_fpi_missing", "adjustment_no_strength"}:
            aggregation[flag] = (flag, "max")
    for column in sorted(SUM_COLUMNS):
        if column in frame.columns:
            aggregation[column] = (column, "sum")
    for column in frame.columns:
        if include_adjusted and column.endswith("_adj_total") and column not in aggregation:
            aggregation[column] = (column, "sum")
        elif not column.endswith("_adj_rate") and "_adjustment_" not in column and column.endswith("_rate") and column not in aggregation:
            aggregation[column] = (column, "mean")
        elif column in {"pass_success_rate", "rush_success_rate", "receiving_success_rate", "expected_qbr", "spread"}:
            aggregation[column] = (column, "mean")
    result = groupby.agg(**aggregation).reset_index()
    result = result.merge(context_summary, on=group_columns, how="left", validate="one_to_one")
    return derive_rates(result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fpi-path", type=Path, default=DEFAULT_FPI_PATH)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    args.source_dir.mkdir(parents=True, exist_ok=True)
    source_manifest = {}
    if not args.skip_download:
        source_manifest = fetch_sources(args.source_dir, args.timeout, args.retries)
    else:
        missing = [
            name for name in SOURCES
            if not (args.source_dir / f"{name}.parquet").exists()
            or (args.source_dir / f"{name}.parquet").stat().st_size == 0
        ]
        if missing:
            raise SystemExit(
                "--skip-download requested, but source cache is missing: "
                + ", ".join(missing)
                + ". Run without --skip-download when network access is available."
            )
        source_manifest = {
            name: {"path": str(args.source_dir / f"{name}.parquet"), "sha256": sha256_file(args.source_dir / f"{name}.parquet")}
            for name in SOURCES
        }

    roster = load_roster(args.source_dir / "rosters.parquet")
    schedule = load_schedule(args.source_dir / "schedules.parquet")
    tables = [
        load_position_table(args.source_dir / "adv_passing.parquet", "QB", roster, schedule),
        load_position_table(args.source_dir / "adv_rushing.parquet", "RB_RUSH", roster, schedule),
        load_position_table(args.source_dir / "adv_receiving.parquet", "RECEIVING", roster, schedule),
    ]
    player_game = pd.concat(tables, ignore_index=True, sort=False)
    player_game = add_fpi_context(player_game, args.fpi_path)
    player_game["opponent_fpi_missing"] = player_game["opponent_fpi"].isna()

    # Receiving rows are split into RB/WR/TE after roster identity resolution.
    player_game.loc[player_game["position"].eq("RB") & player_game["position_source"].eq("RECEIVING"), "position_source"] = "RB_RECEIVING"
    player_game, adjustment_parameters = add_fpi_adjustments(player_game)
    player_game["position_unknown"] = ~player_game["position"].isin(["QB", "RB", "WR", "TE"])
    player_game["model_eligible"] = (
        player_game["player_id"].notna()
        & ~player_game["identity_missing"]
        & ~player_game["position_unknown"]
    )
    # Preserve every source row in player_game_raw for reconciliation, but do
    # not let unresolved names or non-fantasy positions enter model-facing
    # player-season aggregates.
    model_game = player_game[player_game["model_eligible"]].copy()
    player_season_raw = aggregate_season(model_game, include_adjusted=False)
    player_season_adjusted = aggregate_season(model_game, include_adjusted=True)
    for season_frame in (player_season_raw, player_season_adjusted):
        season_frame["adjustment_method"] = "fpi_neutralized_weighted_slope_v1"
        season_frame["strength_cutoff"] = f"{SEASON}-season_end"
        season_frame["strength_source"] = "team_fpi_end_of_year"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    player_game_path = args.output_dir / "player_game_raw.parquet"
    season_raw_path = args.output_dir / "player_season_raw.parquet"
    season_adjusted_path = args.output_dir / "player_season_adjusted.parquet"
    player_game.to_parquet(player_game_path, index=False, compression="zstd")
    player_season_raw.to_parquet(season_raw_path, index=False, compression="zstd")
    player_season_adjusted.to_parquet(season_adjusted_path, index=False, compression="zstd")
    manifest = {
        "dataset": "player_2025",
        "season": SEASON,
        "source_manifest": source_manifest,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "player_game_rows": len(player_game),
        "player_season_rows": len(player_season_raw),
        "model_eligible_player_game_rows": len(model_game),
        "player_game_output": str(player_game_path),
        "player_season_raw_output": str(season_raw_path),
        "player_season_adjusted_output": str(season_adjusted_path),
        "fpi_path": str(args.fpi_path),
        "identity_missing_rows": int(player_game["identity_missing"].sum()),
        "identity_ambiguous_rows": int(player_game["identity_ambiguous"].sum()),
        "position_unknown_rows": int(player_game["position_unknown"].sum()),
        "opponent_fpi_missing_rows": int(player_game["opponent_fpi_missing"].sum()),
        "position_counts": player_game["position"].value_counts(dropna=False).to_dict(),
        "adjustment_parameters": adjustment_parameters,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
