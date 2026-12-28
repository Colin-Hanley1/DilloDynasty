#!/usr/bin/env python3
"""Build a leakage-safe rolling college-to-NFL prospect model.

Each player contributes one snapshot after every college season.  Historical
snapshots are trained against the player's eventual draft/NFL outcome, while
the current score class is projected without using future college seasons.

This is deliberately a parallel artifact to V5.  It lets us test the rolling
architecture without changing the existing board until the snapshot model has
earned that promotion through backtesting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ("QB", "RB", "WR", "TE")
HORIZONS = (1, 2, 3)
USEFUL_PPG_THRESHOLDS = {"QB": 15.0, "RB": 10.0, "WR": 9.0, "TE": 8.0}
ELITE_PPG_PERCENTILE = 0.95
STAGE_PRIOR_ROWS = 60.0
DRAFTABILITY_SAMPLE_GAMES = 4.0
DRAFTABILITY_SAMPLE_CONFIDENCE_MIN = 0.55
DRAFTABLE_SCORE_THRESHOLD = 0.55
WATCH_SCORE_THRESHOLD = 0.35

COLLEGE_SUM_FIELDS = [
    "games", "completions", "pass_attempts", "pass_yards", "pass_touchdowns", "interceptions",
    "rush_attempts", "rush_yards", "rush_touchdowns", "targets", "receptions",
    "receiving_yards", "receiving_touchdowns", "pass_yards_adj_total",
    "pass_touchdowns_adj_total", "interceptions_adj_total", "rush_yards_adj_total",
    "rush_touchdowns_adj_total", "receiving_yards_adj_total", "receiving_touchdowns_adj_total",
    "pass_epa_adj_total", "rush_epa_adj_total", "receiving_epa_adj_total",
    "opponent_fpi_mean", "opponent_def_efficiency_mean", "opponent_games_with_fpi",
    "opponent_fpi_missing", "adjustment_no_strength",
]

FEATURE_COLUMNS = [
    "college_year", "model_stage", "seasons_completed", "snapshot_age_est", "current_games",
    "roster_experience_years", "experience_gap",
    "age_at_snapshot", "age_missing", "age_minus_22", "height_in", "weight_lbs",
    "career_games", "last_two_games", "current_opportunity", "career_opportunity",
    "current_role_volume", "current_role_volume_per_game", "current_role_yard_share",
    "current_team_count", "current_transfer_flag", "career_transfer_seasons",
    "current_opportunity_per_game", "career_opportunity_per_game", "current_fp_per_game",
    "career_fp_per_game", "last_two_fp_per_game", "current_fp_share", "career_fp_share",
    "current_pass_yard_share", "career_pass_yard_share", "current_rush_yard_share",
    "career_rush_yard_share", "current_receiving_yard_share", "career_receiving_yard_share",
    "current_team_opportunity_share", "career_team_opportunity_share", "current_adj_epa_per_opportunity",
    "career_adj_epa_per_opportunity", "current_yards_per_opportunity", "career_yards_per_opportunity",
    "current_completion_rate", "current_catch_rate", "current_yards_per_attempt",
    "current_yards_per_carry", "current_yards_per_target", "career_yards_per_attempt",
    "career_yards_per_carry", "career_yards_per_target", "production_trend", "share_trend",
    "team_pass_rate", "team_opportunity_per_game",
    "team_fpi", "team_epa_offense", "team_epa_defense", "team_fpi_missing",
    "opponent_fpi_current", "opponent_def_efficiency_current", "opponent_coverage_current",
    "recruiting_composite", "recruiting_stars", "recruiting_national_rank", "recruiting_missing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--college-path", type=Path, default=ROOT / "data/player_2014_2026/player_season_adjusted.parquet")
    parser.add_argument("--linkage-path", type=Path, default=ROOT / "data/nfl_outcomes/player_linkage.parquet")
    parser.add_argument("--nfl-season-path", type=Path, default=ROOT / "data/nfl_outcomes/nfl_player_season.parquet")
    parser.add_argument("--recruiting-path", type=Path, default=ROOT / "data/recruiting/recruiting.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/fantasy_model_rolling")
    parser.add_argument("--score-season", type=int, default=2026)
    parser.add_argument("--min-training-season", type=int, default=2014)
    parser.add_argument("--outcome-max-season", type=int, default=2026)
    parser.add_argument("--skip-backtest", action="store_true", help="Reuse the existing backtest while refreshing current predictions.")
    return parser.parse_args()


def _numeric(frame: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").fillna(default)


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def load_recruiting(path: Path) -> pd.DataFrame:
    columns = ["player_id", "recruiting_composite", "recruiting_stars", "recruiting_national_rank"]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path)
    if "player_id" not in frame.columns:
        return pd.DataFrame(columns=columns)
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    frame["player_id"] = frame["player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[columns].drop_duplicates("player_id")


def load_roster_features() -> pd.DataFrame:
    """Load season-level physical features from the locally cached CFB rosters."""
    paths = sorted((ROOT / "data" / "source").glob("espn_cfb_*/rosters.parquet"))
    frames = []
    for path in paths:
        try:
            roster = pd.read_parquet(
                path,
                columns=[
                    "season", "athlete_id", "height", "weight", "age",
                    "experience_years", "experience_display_value",
                ],
            )
        except (FileNotFoundError, ValueError):
            continue
        roster = roster.rename(columns={
            "athlete_id": "player_id", "height": "height_in", "weight": "weight_lbs",
            "age": "age_at_snapshot", "experience_years": "roster_experience_years",
            "experience_display_value": "roster_experience_display_value",
        })
        roster["player_id"] = roster["player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        roster["season"] = pd.to_numeric(roster["season"], errors="coerce")
        for column in ["height_in", "weight_lbs", "age_at_snapshot", "roster_experience_years"]:
            roster[column] = pd.to_numeric(roster[column], errors="coerce")
        frames.append(roster[[
            "player_id", "season", "height_in", "weight_lbs", "age_at_snapshot",
            "roster_experience_years", "roster_experience_display_value",
        ]])
    if not frames:
        return pd.DataFrame(columns=[
            "player_id", "season", "height_in", "weight_lbs", "age_at_snapshot",
            "roster_experience_years", "roster_experience_display_value",
        ])
    roster = pd.concat(frames, ignore_index=True)
    return roster.groupby(["player_id", "season"], as_index=False).agg({
        "height_in": "median", "weight_lbs": "median", "age_at_snapshot": "median",
        "roster_experience_years": "median", "roster_experience_display_value": "last",
    })


def load_team_fpi() -> pd.DataFrame:
    """Load end-of-season team quality available at a post-season snapshot."""
    path = ROOT / "data" / "team_fpi_end_of_year.parquet"
    columns = ["season", "team_id", "fpi", "epaoffense", "epadefense"]
    if not path.exists():
        return pd.DataFrame(columns=["season", "team_id", "team_fpi", "team_epa_offense", "team_epa_defense"])
    frame = pd.read_parquet(path, columns=columns).copy()
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["team_id"] = frame["team_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    for column in columns[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.rename(columns={
        "fpi": "team_fpi",
        "epaoffense": "team_epa_offense",
        "epadefense": "team_epa_defense",
    })
    return frame.drop_duplicates(["season", "team_id"])[
        ["season", "team_id", "team_fpi", "team_epa_offense", "team_epa_defense"]
    ]


def load_play_features() -> pd.DataFrame:
    """Aggregate play-level explosive events by player and season.

    The rolling board exposes these as scouting metrics rather than model
    features. Rates are position-native: explosive passes / pass attempts for
    QBs, explosive rushes / rush attempts for RBs, and explosive receptions /
    targets for WRs and TEs.
    """
    paths = sorted((ROOT / "data" / "source").glob("espn_cfb_*/pbp.parquet"))
    columns = [
        "season", "pass_attempt", "rush", "target", "completion",
        "EPA_explosive_pass", "EPA_explosive_rush",
        "passer_player_id", "rusher_player_id", "receiver_player_id",
    ]
    frames = []
    for path in paths:
        try:
            pbp = pd.read_parquet(path, columns=columns).copy()
        except (FileNotFoundError, ValueError):
            continue
        pbp["season"] = pd.to_numeric(pbp["season"], errors="coerce")
        pbp = pbp[pbp["season"].notna()].copy()
        for column in ["pass_attempt", "rush", "target", "completion", "EPA_explosive_pass", "EPA_explosive_rush"]:
            pbp[column] = pbp[column].eq(True)
        for column in ["passer_player_id", "rusher_player_id", "receiver_player_id"]:
            pbp[column] = pbp[column].astype(str).str.replace(r"\.0$", "", regex=True)
            pbp.loc[pbp[column].eq("nan"), column] = ""

        role_frames = []
        passer = pbp[pbp["pass_attempt"] & pbp["passer_player_id"].ne("")].copy()
        if not passer.empty:
            role_frames.append(
                passer.groupby(["passer_player_id", "season"], as_index=False).agg(
                    pass_play_count=("pass_attempt", "sum"),
                    pass_explosive_count=("EPA_explosive_pass", "sum"),
                ).rename(columns={"passer_player_id": "player_id"})
            )
        rusher = pbp[pbp["rush"] & pbp["rusher_player_id"].ne("")].copy()
        if not rusher.empty:
            role_frames.append(
                rusher.groupby(["rusher_player_id", "season"], as_index=False).agg(
                    rush_play_count=("rush", "sum"),
                    rush_explosive_count=("EPA_explosive_rush", "sum"),
                ).rename(columns={"rusher_player_id": "player_id"})
            )
        receiver = pbp[pbp["target"] & pbp["receiver_player_id"].ne("")].copy()
        if not receiver.empty:
            receiver["explosive_reception"] = (
                receiver["completion"] & receiver["EPA_explosive_pass"]
            ).astype(int)
            role_frames.append(
                receiver.groupby(["receiver_player_id", "season"], as_index=False).agg(
                    target_play_count=("target", "sum"),
                    reception_explosive_count=("explosive_reception", "sum"),
                ).rename(columns={"receiver_player_id": "player_id"})
            )
        if role_frames:
            merged = role_frames[0]
            for role_frame in role_frames[1:]:
                merged = merged.merge(role_frame, on=["player_id", "season"], how="outer")
            frames.append(merged)
    if not frames:
        return pd.DataFrame(columns=[
            "player_id", "season", "pass_play_count", "pass_explosive_count",
            "rush_play_count", "rush_explosive_count", "target_play_count",
            "reception_explosive_count",
        ])
    out = pd.concat(frames, ignore_index=True)
    value_columns = [
        "pass_play_count", "pass_explosive_count", "rush_play_count", "rush_explosive_count",
        "target_play_count", "reception_explosive_count",
    ]
    for column in value_columns:
        if column not in out.columns:
            out[column] = 0.0
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0)
    return out.groupby(["player_id", "season"], as_index=False)[value_columns].sum()


def build_player_seasons(college_path: Path) -> pd.DataFrame:
    college = pd.read_parquet(college_path).copy()
    college["player_id"] = college["player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    college["season"] = pd.to_numeric(college["season"], errors="coerce")
    college = college[college["season"].notna()].copy()
    college["position"] = college["position"].astype(str).str.upper().str.strip()
    college = college[college["position"].isin(POSITIONS)].copy()
    for column in COLLEGE_SUM_FIELDS:
        college[column] = _numeric(college, column)

    keys = ["player_id", "athlete_name", "season", "team_id", "position"]
    player_team = college.groupby(keys, as_index=False)[COLLEGE_SUM_FIELDS].sum()
    team = player_team.groupby(["season", "team_id"], as_index=False)[COLLEGE_SUM_FIELDS].sum()
    team = team.rename(columns={column: f"team_{column}" for column in COLLEGE_SUM_FIELDS})
    player_team = player_team.merge(team, on=["season", "team_id"], how="left")

    # Team FPI is available after the season and is therefore safe for a
    # post-season snapshot. Keep an explicit missingness flag because the
    # locally cached team table does not cover every historical team.
    team_quality = load_team_fpi()
    player_team["team_id_key"] = player_team["team_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    team_quality["team_id_key"] = team_quality["team_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    player_team = player_team.merge(
        team_quality.drop(columns=["team_id"]),
        on=["season", "team_id_key"],
        how="left",
    )
    player_team["team_fpi_missing"] = player_team["team_fpi"].isna().astype(float)
    season_teams = (
        player_team.groupby(["player_id", "season"], as_index=False)["team_id_key"]
        .agg(lambda values: "|".join(sorted({value for value in values.astype(str) if value != "nan"})))
        .rename(columns={"team_id_key": "current_team_ids"})
    )

    player_team["opportunity"] = (
        player_team["pass_attempts"] + player_team["rush_attempts"] + player_team["targets"]
    )
    player_team["team_opportunity"] = (
        player_team["team_pass_attempts"] + player_team["team_rush_attempts"] + player_team["team_targets"]
    )
    player_team["pass_yard_share"] = _safe_div(player_team["pass_yards"], player_team["team_pass_yards"])
    player_team["rush_yard_share"] = _safe_div(player_team["rush_yards"], player_team["team_rush_yards"])
    player_team["receiving_yard_share"] = _safe_div(player_team["receiving_yards"], player_team["team_receiving_yards"])
    player_team["team_opportunity_share"] = _safe_div(player_team["opportunity"], player_team["team_opportunity"])

    player_team["pass_yards_use"] = player_team["pass_yards_adj_total"].where(
        player_team["pass_yards_adj_total"].ne(0), player_team["pass_yards"]
    )
    player_team["rush_yards_use"] = player_team["rush_yards_adj_total"].where(
        player_team["rush_yards_adj_total"].ne(0), player_team["rush_yards"]
    )
    player_team["receiving_yards_use"] = player_team["receiving_yards_adj_total"].where(
        player_team["receiving_yards_adj_total"].ne(0), player_team["receiving_yards"]
    )
    player_team["pass_td_use"] = player_team["pass_touchdowns_adj_total"].where(
        player_team["pass_touchdowns_adj_total"].ne(0), player_team["pass_touchdowns"]
    )
    player_team["rush_td_use"] = player_team["rush_touchdowns_adj_total"].where(
        player_team["rush_touchdowns_adj_total"].ne(0), player_team["rush_touchdowns"]
    )
    player_team["receiving_td_use"] = player_team["receiving_touchdowns_adj_total"].where(
        player_team["receiving_touchdowns_adj_total"].ne(0), player_team["receiving_touchdowns"]
    )
    player_team["fp_proxy"] = (
        player_team["pass_yards_use"] * 0.04
        + player_team["pass_td_use"] * 4.0
        - player_team["interceptions"] * 2.0
        + player_team["rush_yards_use"] * 0.1
        + player_team["rush_td_use"] * 6.0
        + player_team["receiving_yards_use"] * 0.1
        + player_team["receiving_td_use"] * 6.0
        + player_team["receptions"]
    )
    player_team["adj_epa"] = (
        player_team["pass_epa_adj_total"]
        + player_team["rush_epa_adj_total"]
        + player_team["receiving_epa_adj_total"]
    )

    context_fields = [
        "opponent_fpi_mean", "opponent_def_efficiency_mean", "opponent_games_with_fpi",
        "opponent_fpi_missing", "adjustment_no_strength", "team_fpi", "team_epa_offense",
        "team_epa_defense", "team_fpi_missing",
    ]
    sum_columns = [
        column for column in [
            *COLLEGE_SUM_FIELDS, "opportunity", "team_opportunity", "pass_yard_share", "rush_yard_share",
            "receiving_yard_share", "team_opportunity_share", "fp_proxy", "adj_epa",
            "team_pass_attempts", "team_pass_yards", "team_rush_attempts", "team_rush_yards",
            "team_targets", "team_receiving_yards", "team_games",
            "pass_yards_use", "rush_yards_use", "receiving_yards_use", "pass_td_use", "rush_td_use",
            "receiving_td_use",
        ] if column in player_team.columns and column not in context_fields
    ]
    player = player_team.groupby(["player_id", "athlete_name", "season", "position"], as_index=False)[sum_columns].sum()
    context_agg = {
        "opponent_fpi_mean": "mean",
        "opponent_def_efficiency_mean": "mean",
        "opponent_games_with_fpi": "sum",
        "opponent_fpi_missing": "mean",
        "adjustment_no_strength": "mean",
        "team_fpi": "mean",
        "team_epa_offense": "mean",
        "team_epa_defense": "mean",
        "team_fpi_missing": "mean",
    }
    context = player_team.groupby(["player_id", "athlete_name", "season", "position"], as_index=False).agg(context_agg)
    player = player.merge(context, on=["player_id", "athlete_name", "season", "position"], how="left")
    team_counts = (
        player_team.groupby(["player_id", "season"], as_index=False)["team_id"]
        .nunique()
        .rename(columns={"team_id": "current_team_count"})
    )
    player = player.merge(team_counts, on=["player_id", "season"], how="left")
    player = player.merge(season_teams, on=["player_id", "season"], how="left")
    play_features = load_play_features()
    if not play_features.empty:
        play_features["player_id"] = play_features["player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        player["player_id"] = player["player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        player = player.merge(play_features, on=["player_id", "season"], how="left")
    for column in [
        "pass_play_count", "pass_explosive_count", "rush_play_count", "rush_explosive_count",
        "target_play_count", "reception_explosive_count",
    ]:
        player[column] = pd.to_numeric(player.get(column, 0.0), errors="coerce").fillna(0.0)
    player["current_team_count"] = pd.to_numeric(player["current_team_count"], errors="coerce").fillna(1.0)
    player = player.merge(load_roster_features(), on=["player_id", "season"], how="left")
    player["team_pass_rate"] = _safe_div(
        player["team_pass_attempts"], player["team_pass_attempts"] + player["team_rush_attempts"]
    )
    player["team_opportunity_per_game"] = _safe_div(player["team_opportunity"], player["team_games"])
    player["current_games"] = player["games"]
    player["current_opportunity"] = player["opportunity"]
    player["current_fp_per_game"] = _safe_div(player["fp_proxy"], player["games"])
    player["current_adj_epa_per_opportunity"] = _safe_div(player["adj_epa"], player["opportunity"])
    player["current_yards_per_opportunity"] = _safe_div(
        player["pass_yards_use"] + player["rush_yards_use"] + player["receiving_yards_use"], player["opportunity"]
    )
    # Use the position-native volume as the evidence denominator.  A QB who
    # appears in eight games but throws 44 passes is not a full-sample QB;
    # games alone cannot distinguish a starter from a spot-duty backup.
    player["current_role_volume"] = np.select(
        [player["position"].eq("QB"), player["position"].eq("RB")],
        [player["pass_attempts"], player["rush_attempts"]],
        default=player["targets"],
    )
    player["current_role_volume_per_game"] = _safe_div(player["current_role_volume"], player["games"])
    player["current_pass_epa_per_play"] = _safe_div(player["pass_epa_adj_total"], player["pass_attempts"])
    player["current_rush_epa_per_play"] = _safe_div(player["rush_epa_adj_total"], player["rush_attempts"])
    player["current_receiving_epa_per_play"] = _safe_div(player["receiving_epa_adj_total"], player["targets"])
    player["current_position_epa_per_play"] = np.select(
        [player["position"].eq("QB"), player["position"].eq("RB")],
        [player["current_pass_epa_per_play"], player["current_rush_epa_per_play"]],
        default=player["current_receiving_epa_per_play"],
    )
    player["current_explosive_plays"] = np.select(
        [player["position"].eq("QB"), player["position"].eq("RB")],
        [player["pass_explosive_count"], player["rush_explosive_count"]],
        default=player["reception_explosive_count"],
    )
    player["current_explosive_denominator"] = np.select(
        [player["position"].eq("QB"), player["position"].eq("RB")],
        [player["pass_play_count"], player["rush_play_count"]],
        default=player["target_play_count"],
    )
    player["current_explosive_rate"] = _safe_div(
        player["current_explosive_plays"], player["current_explosive_denominator"]
    )
    player["current_pass_yard_share"] = _safe_div(player["pass_yards"], player["team_pass_yards"])
    player["current_rush_yard_share"] = _safe_div(player["rush_yards"], player["team_rush_yards"])
    player["current_receiving_yard_share"] = _safe_div(player["receiving_yards"], player["team_receiving_yards"])
    player["current_role_yard_share"] = np.select(
        [player["position"].eq("QB"), player["position"].eq("RB")],
        [player["current_pass_yard_share"], player["current_rush_yard_share"]],
        default=player["current_receiving_yard_share"],
    )
    player["current_team_opportunity_share"] = _safe_div(player["opportunity"], player["team_opportunity"])
    player["opponent_fpi_current"] = player["opponent_fpi_mean"]
    player["opponent_def_efficiency_current"] = player["opponent_def_efficiency_mean"]
    player["opponent_coverage_current"] = 1.0 - _safe_div(player["opponent_fpi_missing"], player["games"])
    player = player.sort_values(["player_id", "season"]).reset_index(drop=True)
    return player


def build_snapshots(player: pd.DataFrame, linkage: pd.DataFrame, recruiting: pd.DataFrame) -> pd.DataFrame:
    frame = player.copy()
    frame["seasons_completed"] = frame.groupby("player_id").cumcount() + 1
    roster_year = pd.to_numeric(frame.get("roster_experience_years"), errors="coerce") if "roster_experience_years" in frame else pd.Series(np.nan, index=frame.index)
    frame["model_stage"] = frame["seasons_completed"].astype(int)
    frame["college_year"] = roster_year.where(roster_year.notna(), frame["model_stage"]).round().clip(lower=1).astype(int)
    frame["experience_gap"] = frame["college_year"] - frame["model_stage"]
    if "current_team_count" not in frame:
        frame["current_team_count"] = 1.0
    frame["current_team_count"] = pd.to_numeric(frame["current_team_count"], errors="coerce").fillna(1.0)
    current_teams = frame.get("current_team_ids", pd.Series("", index=frame.index)).fillna("").astype(str)
    prior_teams = current_teams.groupby(frame["player_id"]).shift(1).fillna("")
    frame["current_transfer_flag"] = (
        frame["current_team_count"].gt(1.0)
        | (prior_teams.ne("") & current_teams.ne("") & prior_teams.ne(current_teams))
    ).astype(float)
    frame["career_transfer_seasons"] = frame.groupby("player_id")["current_transfer_flag"].cumsum()
    frame["snapshot_age_est"] = 18.5 + frame["college_year"] - 1.0
    for column in ["height_in", "weight_lbs", "age_at_snapshot"]:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["age_missing"] = frame["age_at_snapshot"].isna().astype(float)
    frame["age_at_snapshot"] = frame["age_at_snapshot"].fillna(frame["snapshot_age_est"])
    frame["age_minus_22"] = frame["age_at_snapshot"] - 22.0

    for column in [
        "games", "opportunity", "fp_proxy", "adj_epa", "pass_attempts", "pass_yards_use", "pass_td_use",
        "interceptions", "rush_attempts", "rush_yards_use", "rush_td_use", "targets", "receptions",
        "receiving_yards_use", "receiving_td_use", "team_opportunity", "team_pass_yards", "team_rush_yards",
        "team_receiving_yards", "team_opportunity_share", "pass_yard_share", "rush_yard_share",
        "receiving_yard_share", "current_fp_per_game", "current_adj_epa_per_opportunity",
        "current_yards_per_opportunity", "opponent_fpi_current", "opponent_def_efficiency_current",
        "opponent_coverage_current",
    ]:
        if column not in frame.columns:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        frame[f"career_{column}"] = frame.groupby("player_id")[column].cumsum()
        frame[f"last_two_{column}"] = (
            frame.groupby("player_id")[column].rolling(2, min_periods=1).sum().reset_index(level=0, drop=True).to_numpy()
        )

    frame["career_games"] = frame["career_games"]
    frame["career_opportunity"] = frame["career_opportunity"]
    frame["last_two_games"] = frame["last_two_games"]
    frame["career_fp_per_game"] = _safe_div(frame["career_fp_proxy"], frame["career_games"])
    frame["last_two_fp_per_game"] = _safe_div(frame["last_two_fp_proxy"], frame["last_two_games"])
    frame["career_opportunity_per_game"] = _safe_div(frame["career_opportunity"], frame["career_games"])
    frame["current_opportunity_per_game"] = _safe_div(frame["current_opportunity"], frame["current_games"])
    frame["career_adj_epa_per_opportunity"] = _safe_div(frame["career_adj_epa"], frame["career_opportunity"])
    frame["career_yards_per_opportunity"] = _safe_div(
        frame["career_pass_yards_use"] + frame["career_rush_yards_use"] + frame["career_receiving_yards_use"],
        frame["career_opportunity"],
    )
    frame["current_fp_share"] = _safe_div(frame["fp_proxy"], frame["career_fp_proxy"])
    frame["career_fp_share"] = _safe_div(frame["career_fp_proxy"], frame["career_games"])
    frame["career_pass_yard_share"] = _safe_div(frame["career_pass_yard_share"], frame["seasons_completed"])
    frame["career_rush_yard_share"] = _safe_div(frame["career_rush_yard_share"], frame["seasons_completed"])
    frame["career_receiving_yard_share"] = _safe_div(frame["career_receiving_yard_share"], frame["seasons_completed"])
    frame["career_team_opportunity_share"] = _safe_div(frame["career_team_opportunity_share"], frame["seasons_completed"])
    previous_fp_per_game = frame.groupby("player_id")["current_fp_per_game"].shift(1)
    frame["production_trend"] = (
        frame["current_fp_per_game"] - previous_fp_per_game
    ).fillna(0.0)
    frame["share_trend"] = frame["current_team_opportunity_share"] - frame["career_team_opportunity_share"]
    frame["current_completion_rate"] = _safe_div(frame["completions"], frame["pass_attempts"])
    frame["current_catch_rate"] = _safe_div(frame["receptions"], frame["targets"])
    frame["current_yards_per_attempt"] = _safe_div(frame["pass_yards_use"], frame["pass_attempts"])
    frame["current_yards_per_carry"] = _safe_div(frame["rush_yards_use"], frame["rush_attempts"])
    frame["current_yards_per_target"] = _safe_div(frame["receiving_yards_use"], frame["targets"])
    frame["career_yards_per_attempt"] = _safe_div(frame["career_pass_yards_use"], frame["career_pass_attempts"])
    frame["career_yards_per_carry"] = _safe_div(frame["career_rush_yards_use"], frame["career_rush_attempts"])
    frame["career_yards_per_target"] = _safe_div(frame["career_receiving_yards_use"], frame["career_targets"])

    link = linkage.copy()
    link["player_id"] = link["college_player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    link["drafted"] = pd.to_numeric(link["draft_year"], errors="coerce").notna()
    link["link_entry"] = (
        link["nfl_game_played"].fillna(False).astype(bool)
        | link["nfl_stats_seen"].fillna(False).astype(bool)
        | link["nfl_roster_seen"].fillna(False).astype(bool)
    )
    link_columns = ["player_id", "drafted", "link_entry", "draft_year", "draft_round", "draft_pick", "rookie_season", "college_last_season"]
    link = link[link_columns].drop_duplicates("player_id")
    frame = frame.merge(link, on="player_id", how="left")
    frame["class_season"] = pd.to_numeric(frame["college_last_season"], errors="coerce").fillna(frame.groupby("player_id")["season"].transform("max"))
    frame["drafted"] = frame["drafted"].fillna(False).astype(bool)
    frame["link_entry"] = frame["link_entry"].fillna(False).astype(bool)

    frame = frame.merge(recruiting, on="player_id", how="left")
    frame["recruiting_missing"] = frame["recruiting_composite"].isna().astype(float)
    for column in ["recruiting_composite", "recruiting_stars", "recruiting_national_rank"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["recruiting_national_rank"] = frame["recruiting_national_rank"].replace(0, np.nan)
    return frame


def attach_outcomes(snapshots: pd.DataFrame, nfl_path: Path, outcome_max_season: int) -> pd.DataFrame:
    nfl = pd.read_parquet(nfl_path).copy()
    nfl["player_id"] = nfl["college_player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    nfl["nfl_season"] = pd.to_numeric(nfl["nfl_season"], errors="coerce")
    nfl["rookie_season"] = pd.to_numeric(nfl["rookie_season"], errors="coerce")
    for column in ["fantasy_points_full_ppr", "games_played_est"]:
        nfl[column] = pd.to_numeric(nfl[column], errors="coerce").fillna(0.0)
    nfl = nfl[nfl["nfl_season"].le(outcome_max_season)].copy()
    nfl["years_from_rookie"] = nfl["nfl_season"] - nfl["rookie_season"] + 1.0
    outcomes = []
    for player_id, rows in nfl.groupby("player_id"):
        rookie = rows["rookie_season"].dropna().min() if rows["rookie_season"].notna().any() else np.nan
        record = {"player_id": player_id, "outcome_rookie_season": rookie}
        for horizon in HORIZONS:
            subset = rows[rows["years_from_rookie"].eq(horizon)]
            points = float(subset["fantasy_points_full_ppr"].sum()) if not subset.empty else 0.0
            games = float(subset["games_played_est"].sum()) if not subset.empty else 0.0
            record[f"nfl_points_y{horizon}"] = points
            record[f"nfl_games_y{horizon}"] = games
            record[f"nfl_ppg_y{horizon}"] = points / games if games else 0.0
        record["future_3yr_ppr"] = sum(record[f"nfl_points_y{h}"] for h in HORIZONS)
        record["future_3yr_games"] = sum(record[f"nfl_games_y{h}"] for h in HORIZONS)
        record["future_3yr_ppg"] = (
            record["future_3yr_ppr"] / record["future_3yr_games"] if record["future_3yr_games"] else 0.0
        )
        record["nfl_entry_y1"] = bool(pd.notna(rookie) and record["nfl_games_y1"] > 0)
        record["nfl_entry_3yr"] = bool(pd.notna(rookie) and record["future_3yr_games"] > 0)
        record["future_3yr_complete"] = bool(pd.notna(rookie) and rookie + 2 <= outcome_max_season)
        outcomes.append(record)
    outcome_frame = pd.DataFrame(outcomes)
    return snapshots.merge(outcome_frame, on="player_id", how="left")


def make_model(kind: str) -> Pipeline:
    if kind == "classifier":
        estimator = HistGradientBoostingClassifier(
            max_iter=140, learning_rate=0.045, max_leaf_nodes=8, l2_regularization=3.0,
            min_samples_leaf=25, random_state=7,
        )
    else:
        estimator = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=160, learning_rate=0.045, max_leaf_nodes=8,
            l2_regularization=5.0, min_samples_leaf=25, random_state=7,
        )
    return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("model", estimator)])


def fit_classifier(features: pd.DataFrame, target: pd.Series) -> Pipeline | CalibratedClassifierCV:
    """Fit a probability model with conservative within-cohort calibration."""
    target = pd.Series(target).astype(int)
    model: Pipeline | CalibratedClassifierCV = make_model("classifier")
    counts = target.value_counts()
    if len(target) >= 100 and len(counts) == 2 and int(counts.min()) >= 12:
        model = CalibratedClassifierCV(
            estimator=model,
            method="sigmoid",
            cv=3,
            n_jobs=-1,
        )
    model.fit(features, target)
    return model


def usable_features(frame: pd.DataFrame) -> list[str]:
    """Avoid asking the imputer to learn from columns absent in this fit pool."""
    return [column for column in FEATURE_COLUMNS if column in frame.columns and frame[column].notna().any()]


def elite_ppg_threshold(position: str, entrants: pd.DataFrame) -> float:
    """Return a position-native upper-tail PPG threshold for the elite outcome."""
    values = pd.to_numeric(entrants.get("future_3yr_ppg"), errors="coerce").dropna()
    if values.empty:
        return float(USEFUL_PPG_THRESHOLDS[position])
    return float(max(USEFUL_PPG_THRESHOLDS[position], values.quantile(ELITE_PPG_PERCENTILE)))


def percentile(value: pd.Series, reference: pd.Series) -> pd.Series:
    if not isinstance(value, pd.Series):
        value = pd.Series(value)
    ref = pd.to_numeric(reference, errors="coerce").dropna().sort_values().to_numpy()
    if not len(ref):
        return pd.Series(50.0, index=value.index)
    values = pd.to_numeric(value, errors="coerce").fillna(0.0).to_numpy()
    return pd.Series(np.searchsorted(ref, values, side="right") / len(ref) * 100.0, index=value.index)


def learn_annual_weights(frame: pd.DataFrame) -> np.ndarray:
    """Allocate three-year value using the observed conditional NFL PPR mix."""
    points = []
    for horizon in HORIZONS:
        if f"nfl_points_y{horizon}" in frame:
            points.append(pd.to_numeric(frame[f"nfl_points_y{horizon}"], errors="coerce").fillna(0.0).sum())
        else:
            points.append(0.0)
    points = np.array(points, dtype=float)
    total = points.sum()
    return points / total if total > 0.0 else np.full(len(HORIZONS), 1.0 / len(HORIZONS))


def fit_position(position: str, train: pd.DataFrame, score: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    train = train[train["position"].eq(position)].copy()
    score = score[score["position"].eq(position)].copy()
    if train.empty or score.empty:
        return pd.DataFrame(), {"position": position, "training_rows": int(len(train)), "score_rows": int(len(score))}
    x_train = train[FEATURE_COLUMNS]
    x_score = score[FEATURE_COLUMNS]
    known_draft = train["drafted"].notna()
    draft_model = fit_classifier(x_train.loc[known_draft], train.loc[known_draft, "drafted"])
    p_drafted = draft_model.predict_proba(x_score)[:, 1]

    known_entry = train["nfl_entry_3yr"].notna()
    entry_model = fit_classifier(x_train.loc[known_entry], train.loc[known_entry, "nfl_entry_3yr"])
    p_entry_3yr = entry_model.predict_proba(x_score)[:, 1]
    y1_entry_model = fit_classifier(x_train.loc[known_entry], train.loc[known_entry, "nfl_entry_y1"])
    p_entry_y1 = y1_entry_model.predict_proba(x_score)[:, 1]

    conditional = train[train["future_3yr_complete"].eq(True) & train["nfl_entry_3yr"].eq(True)].copy()
    if len(conditional) < 40:
        conditional = train[train["future_3yr_complete"].eq(True)].copy()
    value_model = make_model("regressor")
    value_model.fit(conditional[FEATURE_COLUMNS], np.log1p(conditional["future_3yr_ppr"].clip(lower=0.0)))
    conditional_value = pd.Series(np.expm1(value_model.predict(x_score)).clip(0.0), index=score.index)
    expected_value = p_entry_3yr * conditional_value

    ceiling_model = make_model("regressor")
    ceiling_model.set_params(model__loss="quantile", model__quantile=0.75)
    ceiling_model.fit(conditional[FEATURE_COLUMNS], np.log1p(conditional["future_3yr_ppr"].clip(lower=0.0)))
    ceiling_value = pd.Series(np.expm1(ceiling_model.predict(x_score)).clip(0.0), index=score.index)
    annual_weights = learn_annual_weights(conditional)

    out = score.copy()
    out["probability_hgb_drafted"] = p_drafted
    out["probability_hgb_hurdle_entry_y1"] = p_entry_y1
    out["probability_hgb_hurdle_entry_3yr"] = p_entry_3yr
    out["probability_profile_adjusted_entry_y1"] = p_entry_y1
    out["predicted_snapshot_conditional_3yr"] = conditional_value
    out["predicted_snapshot_expected_3yr"] = expected_value
    out["predicted_snapshot_ceiling_3yr"] = ceiling_value
    out["primary_board_score_3yr"] = expected_value
    out["risk_adjusted_score_3yr"] = expected_value
    out["predicted_confidence_adjusted_3yr"] = expected_value
    out["fantasy_grade_active"] = percentile(conditional_value, conditional["future_3yr_ppr"])
    out["fantasy_grade_absolute"] = percentile(expected_value, train["future_3yr_ppr"])
    out["fantasy_grade_risk_adjusted"] = out["fantasy_grade_absolute"]
    out["fantasy_grade_confidence_adjusted"] = out["fantasy_grade_absolute"]
    out["fantasy_grade_ceiling"] = percentile(ceiling_value, conditional["future_3yr_ppr"])
    out["predicted_hgb_hurdle_3yr"] = expected_value
    out["annual_weight_y1"] = annual_weights[0]
    out["annual_weight_y2"] = annual_weights[1]
    out["annual_weight_y3"] = annual_weights[2]
    out["predicted_hgb_hurdle_y1"] = expected_value * annual_weights[0]
    out["predicted_hgb_hurdle_y2"] = expected_value * annual_weights[1]
    out["predicted_hgb_hurdle_y3"] = expected_value * annual_weights[2]
    out["predicted_hgb_active_3yr"] = conditional_value
    out["predicted_hgb_active_y1"] = conditional_value * annual_weights[0]
    out["predicted_hgb_active_y2"] = conditional_value * annual_weights[1]
    out["predicted_hgb_active_y3"] = conditional_value * annual_weights[2]
    out["prediction_disagreement_3yr"] = np.abs(conditional_value - expected_value)
    out["prediction_disagreement_pct"] = out["prediction_disagreement_3yr"].div(conditional_value.clip(1.0))
    out["profile_support_n"] = len(conditional)
    out["profile_cluster"] = out["position"].astype(str) + "_stage_" + out["college_year"].astype(str)
    out["role_archetype"] = "rolling_snapshot"
    out["primary_board_model"] = "rolling_snapshot_hgb_hurdle"
    out["board_signal"] = np.select(
        [out["fantasy_grade_risk_adjusted"].ge(85), out["fantasy_grade_risk_adjusted"].ge(70), out["probability_hgb_drafted"].ge(0.35)],
        ["Strong rolling signal", "Positive rolling signal", "Draftability watch"],
        default="Developing / watch",
    )
    out["board_tier"] = np.select(
        [out["fantasy_grade_risk_adjusted"].ge(85), out["fantasy_grade_risk_adjusted"].ge(70), out["fantasy_grade_risk_adjusted"].ge(50)],
        ["Tier 1", "Tier 2", "Tier 3"], default="Monitor",
    )
    out["uncertainty_band"] = np.select(
        [out["college_year"].eq(1), out["college_year"].eq(2), out["profile_support_n"].ge(100)],
        ["Very high", "High", "Moderate"], default="High",
    )
    rank_groups = [out["position"], out["college_year"]]
    out["board_rank"] = out["primary_board_score_3yr"].groupby(rank_groups).rank(method="first", ascending=False)
    out["active_rank"] = out["predicted_snapshot_conditional_3yr"].groupby(rank_groups).rank(method="first", ascending=False)
    out["class_season"] = out["class_season"].astype(int)
    return out, {
        "position": position,
        "training_rows": int(len(train)),
        "conditional_rows": int(len(conditional)),
        "score_rows": int(len(score)),
        "annual_weights": {f"y{h}": float(annual_weights[h - 1]) for h in HORIZONS},
    }


def fit_stage_position(
    position: str,
    stage: int,
    train: pd.DataFrame,
    score: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit one position/stage model with an explicit entry/value decomposition."""
    train = train[train["position"].eq(position)].copy()
    score = score[score["position"].eq(position) & score["model_stage"].eq(stage)].copy()
    if train.empty or score.empty:
        return pd.DataFrame(), {"position": position, "stage": stage, "training_rows": 0, "score_rows": int(len(score))}

    train["useful_3yr"] = train["future_3yr_ppg"].ge(USEFUL_PPG_THRESHOLDS[position]).astype(int)
    entrant_outcomes = train[train["nfl_entry_3yr"].eq(True) & train["future_3yr_complete"].eq(True)].copy()
    elite_threshold = elite_ppg_threshold(position, entrant_outcomes)
    train["elite_3yr"] = train["future_3yr_ppg"].ge(elite_threshold).astype(int)
    stage_rows = train[train["model_stage"].eq(stage)].copy()
    stage_rows["useful_3yr"] = stage_rows["future_3yr_ppg"].ge(USEFUL_PPG_THRESHOLDS[position]).astype(int)
    stage_rows["elite_3yr"] = stage_rows["future_3yr_ppg"].ge(elite_threshold).astype(int)
    stage_observed_rows = len(stage_rows)
    fallback = stage_observed_rows < STAGE_PRIOR_ROWS
    stage_train = stage_rows.copy() if not fallback else train.copy()
    stage_train["useful_3yr"] = stage_train["future_3yr_ppg"].ge(USEFUL_PPG_THRESHOLDS[position]).astype(int)
    stage_train["elite_3yr"] = stage_train["future_3yr_ppg"].ge(elite_threshold).astype(int)
    stage_shrinkage_weight = (
        stage_observed_rows / (stage_observed_rows + STAGE_PRIOR_ROWS)
        if fallback
        else 1.0
    )
    x_train = stage_train[FEATURE_COLUMNS]
    model_columns = usable_features(stage_train)
    x_train = stage_train[model_columns]
    x_score = score[model_columns]

    def probability(target: str) -> np.ndarray:
        values = stage_train[target].astype(int)
        if values.nunique() < 2:
            return np.full(len(score), float(values.mean()), dtype=float)
        model = fit_classifier(x_train, values)
        return model.predict_proba(x_score)[:, 1]

    p_drafted = probability("drafted")
    p_entry_y1 = probability("nfl_entry_y1")
    p_entry_3yr = probability("nfl_entry_3yr")
    p_direct_useful = probability("useful_3yr")

    # Model fantasy-starter and elite outcomes conditional on reaching the
    # NFL. This prevents the outcome probability from using one classifier to
    # blend league entry and on-field performance into a single cohort-heavy
    # number.
    starter_train = stage_train[
        stage_train["nfl_entry_3yr"].eq(True) & stage_train["future_3yr_complete"].eq(True)
    ].copy()
    starter_model_fallback = False
    if len(starter_train) < 30 or starter_train["useful_3yr"].nunique() < 2:
        starter_train = entrant_outcomes.copy()
        starter_model_fallback = True

    def conditional_probability(target: str, fallback: np.ndarray) -> np.ndarray:
        if starter_train.empty or target not in starter_train or starter_train[target].nunique() < 2:
            return fallback.copy()
        columns = usable_features(starter_train)
        model = fit_classifier(starter_train[columns], starter_train[target])
        return model.predict_proba(score[columns])[:, 1]

    p_starter_if_entry = conditional_probability("useful_3yr", p_direct_useful)
    p_elite_if_entry = conditional_probability("elite_3yr", p_direct_useful)

    if fallback:
        shrink_reference = stage_rows if not stage_rows.empty else train

        def empirical_rate(target: str) -> float:
            values = pd.to_numeric(shrink_reference[target], errors="coerce").dropna()
            return float(values.mean()) if not values.empty else 0.0

        p_drafted = stage_shrinkage_weight * p_drafted + (1.0 - stage_shrinkage_weight) * empirical_rate("drafted")
        p_entry_y1 = stage_shrinkage_weight * p_entry_y1 + (1.0 - stage_shrinkage_weight) * empirical_rate("nfl_entry_y1")
        p_entry_3yr = stage_shrinkage_weight * p_entry_3yr + (1.0 - stage_shrinkage_weight) * empirical_rate("nfl_entry_3yr")
        p_direct_useful = stage_shrinkage_weight * p_direct_useful + (1.0 - stage_shrinkage_weight) * empirical_rate("useful_3yr")

    conditional = stage_train[stage_train["nfl_entry_3yr"].eq(True) & stage_train["future_3yr_complete"].eq(True)].copy()
    if len(conditional) < 30:
        conditional = stage_train[stage_train["future_3yr_complete"].eq(True)].copy()
    if conditional.empty:
        conditional = stage_train.copy()

    ppg_model = make_model("regressor")
    model_columns = usable_features(conditional)
    x_score = score[model_columns]
    ppg_model.fit(conditional[model_columns], np.log1p(conditional["future_3yr_ppg"].clip(lower=0.0)))
    conditional_ppg = pd.Series(np.expm1(ppg_model.predict(x_score)).clip(0.0), index=score.index)

    games_model = make_model("regressor")
    games_model.fit(conditional[model_columns], np.log1p(conditional["future_3yr_games"].clip(lower=0.0)))
    conditional_games = pd.Series(np.expm1(games_model.predict(x_score)).clip(1.0, 60.0), index=score.index)

    ceiling_model = make_model("regressor")
    ceiling_model.set_params(model__loss="quantile", model__quantile=0.75)
    ceiling_model.fit(conditional[model_columns], np.log1p(conditional["future_3yr_ppg"].clip(lower=0.0)))
    ceiling_ppg = pd.Series(np.expm1(ceiling_model.predict(x_score)).clip(0.0), index=score.index)

    if fallback:
        stage_ppg_reference = pd.to_numeric(stage_rows["future_3yr_ppg"], errors="coerce").dropna()
        stage_games_reference = pd.to_numeric(stage_rows["future_3yr_games"], errors="coerce").dropna()
        ppg_prior = float(stage_ppg_reference.mean()) if not stage_ppg_reference.empty else float(conditional["future_3yr_ppg"].mean())
        games_prior = float(stage_games_reference.mean()) if not stage_games_reference.empty else float(conditional["future_3yr_games"].mean())
        conditional_ppg = stage_shrinkage_weight * conditional_ppg + (1.0 - stage_shrinkage_weight) * ppg_prior
        conditional_games = stage_shrinkage_weight * conditional_games + (1.0 - stage_shrinkage_weight) * games_prior

    # Position-native volume is the evidence denominator.  In particular, a
    # QB's games played can be high even when he only handled a few snaps in
    # each game.  Keep this separate from the model's games feature so the
    # confidence adjustment cannot mistake spot duty for a starter sample.
    train_role_volume = pd.to_numeric(stage_train["current_role_volume"], errors="coerce").fillna(0.0)
    score_role_volume = pd.to_numeric(score["current_role_volume"], errors="coerce").fillna(0.0)
    train_role_share = pd.to_numeric(stage_train["current_role_yard_share"], errors="coerce").fillna(0.0)
    score_role_share = pd.to_numeric(score["current_role_yard_share"], errors="coerce").fillna(0.0)
    typical_role_volume = max(float(train_role_volume[train_role_volume.gt(0.0)].median()), 1.0)

    # A roster can say a player is a senior even when the local stat table
    # only contains three observed seasons (common for FCS-to-FBS transfers).
    # Calibrate that coverage gap against historical rows with the same
    # position, observed stage, gap, and (for QBs) starter-level usage.  The
    # old gap-only reference let a low-volume QB borrow the outcome rate of
    # older full-time starters.
    experience_gap_weight = np.ones(len(score), dtype=float)
    experience_gap_rows = np.zeros(len(score), dtype=int)
    experience_gap_applied = np.zeros(len(score), dtype=bool)
    if "experience_gap" in score and "experience_gap" in stage_rows:
        score_gaps = pd.to_numeric(score["experience_gap"], errors="coerce").to_numpy()
        train_gaps = pd.to_numeric(stage_rows["experience_gap"], errors="coerce")
        stage_role_volume = pd.to_numeric(stage_rows["current_role_volume"], errors="coerce").fillna(0.0)
        stage_role_share = pd.to_numeric(stage_rows["current_role_yard_share"], errors="coerce").fillna(0.0)
        stage_role_volume_array = stage_role_volume.to_numpy()
        stage_role_share_array = stage_role_share.to_numpy()
        score_role_volume_array = score_role_volume.to_numpy()
        score_role_share_array = score_role_share.to_numpy()
        qb_gap_volume_floor = max(100.0, typical_role_volume * 0.50)
        for gap in pd.Series(score_gaps).dropna().unique():
            positions = np.flatnonzero(score_gaps == gap)
            reference = stage_rows[train_gaps.eq(gap)]
            if position == "QB":
                # A QB must have both meaningful volume and a meaningful share
                # of team passing before the coverage-gap prior is allowed to
                # influence his forecast.  Otherwise this is a low-evidence
                # developmental sample, not a comparable older starter.
                eligible = (
                    (score_role_volume_array[positions] >= qb_gap_volume_floor)
                    & (score_role_share_array[positions] >= 0.50)
                )
                positions = positions[eligible]
                reference = reference[
                    (stage_role_volume_array[train_gaps.eq(gap).to_numpy()] >= qb_gap_volume_floor)
                    & (stage_role_share_array[train_gaps.eq(gap).to_numpy()] >= 0.50)
                ]
            if len(positions) == 0:
                continue
            if len(reference) < 30:
                continue
            conditional_reference = reference[
                reference["nfl_entry_3yr"].eq(True) & reference["future_3yr_complete"].eq(True)
            ]
            if len(conditional_reference) < 15:
                conditional_reference = reference[reference["future_3yr_complete"].eq(True)]
            if conditional_reference.empty:
                continue
            if float(gap) <= 0.0:
                continue
            gap_weight = STAGE_PRIOR_ROWS / (len(reference) + STAGE_PRIOR_ROWS)
            experience_gap_weight[positions] = gap_weight
            experience_gap_rows[positions] = len(reference)

            def reference_rate(target: str) -> float:
                values = pd.to_numeric(reference[target], errors="coerce").dropna()
                return float(values.mean()) if not values.empty else 0.0

            def conditional_reference_rate(target: str) -> float:
                values = pd.to_numeric(conditional_reference[target], errors="coerce").dropna()
                return float(values.mean()) if not values.empty else 0.0

            p_drafted[positions] = gap_weight * p_drafted[positions] + (1.0 - gap_weight) * reference_rate("drafted")
            p_entry_y1[positions] = gap_weight * p_entry_y1[positions] + (1.0 - gap_weight) * reference_rate("nfl_entry_y1")
            p_entry_3yr[positions] = gap_weight * p_entry_3yr[positions] + (1.0 - gap_weight) * reference_rate("nfl_entry_3yr")
            p_direct_useful[positions] = gap_weight * p_direct_useful[positions] + (1.0 - gap_weight) * reference_rate("useful_3yr")
            p_starter_if_entry[positions] = gap_weight * p_starter_if_entry[positions] + (1.0 - gap_weight) * conditional_reference_rate("useful_3yr")
            p_elite_if_entry[positions] = gap_weight * p_elite_if_entry[positions] + (1.0 - gap_weight) * conditional_reference_rate("elite_3yr")
            ppg_reference = float(pd.to_numeric(conditional_reference["future_3yr_ppg"], errors="coerce").mean())
            games_reference = float(pd.to_numeric(conditional_reference["future_3yr_games"], errors="coerce").mean())
            conditional_ppg.iloc[positions] = gap_weight * conditional_ppg.iloc[positions] + (1.0 - gap_weight) * ppg_reference
            conditional_games.iloc[positions] = gap_weight * conditional_games.iloc[positions] + (1.0 - gap_weight) * games_reference
            experience_gap_applied[positions] = True

    p_starter_if_entry = np.clip(p_starter_if_entry, 0.0, 1.0)
    p_elite_if_entry = np.minimum(np.clip(p_elite_if_entry, 0.0, 1.0), p_starter_if_entry)
    p_starter = np.clip(p_entry_3yr * p_starter_if_entry, 0.0, 1.0)
    p_elite = np.clip(p_entry_3yr * p_elite_if_entry, 0.0, 1.0)
    raw_expected = p_entry_3yr * conditional_ppg * conditional_games
    draft_adjusted = raw_expected * (0.75 + 0.25 * p_drafted)
    support_confidence = np.sqrt(stage_observed_rows / (stage_observed_rows + STAGE_PRIOR_ROWS)) if stage_observed_rows else 0.0
    # Scale evidence by position-native volume.  This is the critical QB fix:
    # 44 pass attempts should not receive the same evidence credit as a full
    # season just because the player appeared in eight games.
    sample_confidence = pd.Series(
        np.sqrt(score_role_volume.clip(lower=1.0) / typical_role_volume).clip(0.35, 1.0),
        index=score.index,
    )
    confidence = support_confidence * sample_confidence
    # Draftability ranking should reflect the draft classifier and the amount
    # of current player evidence. Do not multiply by stage support here: that
    # is a fit-reliability adjustment, not evidence that one player is more
    # draftable than another. Otherwise a supported sophomore can outrank a
    # better-probability junior solely because the stage pool is larger.
    draftability_score = np.clip(p_drafted * sample_confidence.to_numpy(), 0.0, 1.0)
    developmental_sample = sample_confidence.lt(DRAFTABILITY_SAMPLE_CONFIDENCE_MIN)
    draftability_status = np.select(
        [
            developmental_sample,
            draftability_score >= DRAFTABLE_SCORE_THRESHOLD,
            draftability_score >= WATCH_SCORE_THRESHOLD,
        ],
        ["Developmental sample", "Draftable signal", "Watch / developing"],
        default="Low draftability signal",
    )
    annual_weights = learn_annual_weights(conditional)
    # The ordinary confidence factor keeps upside visible, but it is not
    # enough on its own when a tiny sample produces an unusually large prior-
    # driven projection. Apply a second, explicit developmental discount to
    # the primary board score only; the draftability score remains available
    # as the upside signal.
    low_evidence_board_penalty = pd.Series(
        np.where(developmental_sample, sample_confidence, 1.0),
        index=score.index,
    )
    risk_adjusted = draft_adjusted * confidence * low_evidence_board_penalty

    out = score.copy()
    out["probability_hgb_drafted"] = p_drafted
    out["probability_hgb_hurdle_entry_y1"] = p_entry_y1
    out["probability_hgb_hurdle_entry_3yr"] = p_entry_3yr
    out["probability_profile_adjusted_entry_y1"] = p_entry_y1
    out["probability_hgb_direct_useful_y3"] = p_direct_useful
    out["probability_hgb_starter_y3"] = p_starter
    out["probability_hgb_starter_if_entry_y3"] = p_starter_if_entry
    out["probability_hgb_elite_y3"] = p_elite
    out["probability_hgb_elite_if_entry_y3"] = p_elite_if_entry
    # Keep the legacy field as a compatibility alias for the factorized
    # fantasy-starter outcome. New consumers should use probability_hgb_starter_y3.
    out["probability_hgb_useful_y3"] = p_starter
    out["probability_hgb_hurdle_useful_y3"] = p_starter
    out["probability_hgb_useful_if_active_y1"] = np.clip(p_starter_if_entry, 0.0, 1.0)
    out["starter_ppg_threshold"] = float(USEFUL_PPG_THRESHOLDS[position])
    out["elite_ppg_threshold"] = float(elite_threshold)
    out["starter_model_fallback"] = starter_model_fallback
    out["predicted_snapshot_conditional_ppg_3yr"] = conditional_ppg
    out["predicted_snapshot_expected_ppg_3yr"] = p_entry_3yr * conditional_ppg
    out["predicted_snapshot_conditional_games_3yr"] = conditional_games
    out["predicted_snapshot_conditional_3yr"] = conditional_ppg * conditional_games
    out["predicted_snapshot_expected_3yr"] = raw_expected
    out["predicted_snapshot_draft_adjusted_3yr"] = draft_adjusted
    out["predicted_snapshot_ceiling_ppg_3yr"] = ceiling_ppg
    out["predicted_snapshot_ceiling_3yr"] = p_entry_3yr * ceiling_ppg * conditional_games
    out["rolling_raw_score_3yr"] = raw_expected
    out["confidence_factor"] = confidence
    out["draftability_score"] = draftability_score
    out["draftability_sample_confidence"] = sample_confidence
    out["draftability_sample_confidence_min"] = DRAFTABILITY_SAMPLE_CONFIDENCE_MIN
    out["low_evidence_board_penalty"] = low_evidence_board_penalty
    out["draftability_status"] = draftability_status
    out["draftability_sample_games_min"] = DRAFTABILITY_SAMPLE_GAMES
    out["draftability_sample_volume"] = score_role_volume
    out["draftability_reference_volume"] = typical_role_volume
    out["stage_shrinkage_weight"] = stage_shrinkage_weight
    out["stage_observed_rows"] = stage_observed_rows
    out["experience_gap_shrinkage_weight"] = experience_gap_weight
    out["experience_gap_reference_rows"] = experience_gap_rows
    out["experience_gap_calibration_applied"] = experience_gap_applied
    out["primary_board_score_3yr"] = risk_adjusted
    out["risk_adjusted_score_3yr"] = risk_adjusted
    out["predicted_confidence_adjusted_3yr"] = risk_adjusted
    out["fantasy_grade_active"] = percentile(conditional_ppg, conditional["future_3yr_ppg"])
    out["fantasy_grade_absolute"] = percentile(risk_adjusted, stage_train["future_3yr_ppr"])
    out["fantasy_grade_risk_adjusted"] = out["fantasy_grade_absolute"]
    out["fantasy_grade_confidence_adjusted"] = out["fantasy_grade_absolute"]
    out["fantasy_grade_ceiling"] = percentile(ceiling_ppg, conditional["future_3yr_ppg"])
    out["predicted_hgb_hurdle_3yr"] = risk_adjusted
    out["annual_weight_y1"] = annual_weights[0]
    out["annual_weight_y2"] = annual_weights[1]
    out["annual_weight_y3"] = annual_weights[2]
    out["predicted_hgb_hurdle_y1"] = risk_adjusted * annual_weights[0]
    out["predicted_hgb_hurdle_y2"] = risk_adjusted * annual_weights[1]
    out["predicted_hgb_hurdle_y3"] = risk_adjusted * annual_weights[2]
    out["predicted_hgb_active_3yr"] = conditional_ppg * conditional_games
    out["predicted_hgb_active_y1"] = out["predicted_hgb_active_3yr"] * annual_weights[0]
    out["predicted_hgb_active_y2"] = out["predicted_hgb_active_3yr"] * annual_weights[1]
    out["predicted_hgb_active_y3"] = out["predicted_hgb_active_3yr"] * annual_weights[2]
    out["prediction_disagreement_3yr"] = np.abs(conditional_ppg * conditional_games - raw_expected)
    out["prediction_disagreement_pct"] = out["prediction_disagreement_3yr"].div((conditional_ppg * conditional_games).clip(1.0))
    out["profile_support_n"] = len(stage_train)
    out["profile_outcome_n"] = len(conditional)
    out["profile_cluster"] = out["position"].astype(str) + "_stage_" + out["college_year"].astype(str)
    out["role_archetype"] = "stage_specific_snapshot"
    out["primary_board_model"] = "stage_specific_hgb_ppg_hurdle"
    out["board_signal"] = np.select(
        [out["fantasy_grade_risk_adjusted"].ge(85), out["fantasy_grade_risk_adjusted"].ge(70), out["probability_hgb_drafted"].ge(0.35)],
        ["Strong stage signal", "Positive stage signal", "Draftability watch"],
        default="Developing / watch",
    )
    out["board_tier"] = np.select(
        [out["fantasy_grade_risk_adjusted"].ge(85), out["fantasy_grade_risk_adjusted"].ge(70), out["fantasy_grade_risk_adjusted"].ge(50)],
        ["Tier 1", "Tier 2", "Tier 3"], default="Monitor",
    )
    out["uncertainty_band"] = np.select(
        [stage == 1, stage == 2, confidence.ge(0.75)],
        ["Very high", "High", "Moderate"], default="High",
    )
    out["stage_model_fallback"] = fallback
    out["board_rank"] = out["primary_board_score_3yr"].rank(method="first", ascending=False)
    out["active_rank"] = out["predicted_snapshot_conditional_3yr"].rank(method="first", ascending=False)
    out["class_season"] = out["class_season"].astype(int)
    return out, {
        "position": position,
        "stage": stage,
        "training_rows": int(len(stage_train)),
        "conditional_rows": int(len(conditional)),
        "score_rows": int(len(score)),
        "fallback_to_position_pool": fallback,
        "stage_observed_rows": int(stage_observed_rows),
        "stage_shrinkage_weight": float(stage_shrinkage_weight),
        "starter_model_fallback": bool(starter_model_fallback),
        "starter_rows": int(len(starter_train)),
        "elite_ppg_threshold": float(elite_threshold),
        "annual_weights": {f"y{h}": float(annual_weights[h - 1]) for h in HORIZONS},
    }


def apply_cohort_calibration(board: pd.DataFrame) -> pd.DataFrame:
    """Put board grades and tiers on a transparent within-cohort percentile scale."""
    out = board.copy()
    latest_season = out.groupby("player_id")["season"].transform("max")
    latest = out["season"].eq(latest_season)
    out["grade_cohort"] = np.where(
        latest,
        out["position"].astype(str) + "_latest",
        out["position"].astype(str) + "_stage_" + out["college_year"].astype(int).astype(str),
    )
    score = pd.to_numeric(out["primary_board_score_3yr"], errors="coerce").fillna(0.0)
    grade = score.groupby(out["grade_cohort"], sort=False).rank(method="average", pct=True).mul(100.0)
    out["fantasy_grade_cohort"] = grade.round(1)
    out["fantasy_grade_absolute"] = out["fantasy_grade_cohort"]
    out["fantasy_grade_risk_adjusted"] = out["fantasy_grade_cohort"]
    out["fantasy_grade_confidence_adjusted"] = out["fantasy_grade_cohort"]
    out["grade_reference"] = "current position cohort percentile; latest=latest-by-player, historical=position-stage"
    out["board_tier"] = np.select(
        [grade.ge(99.0), grade.ge(90.0), grade.ge(75.0)],
        ["Tier 1", "Tier 2", "Tier 3"],
        default="Monitor",
    )
    out["board_signal"] = np.select(
        [out["board_tier"].eq("Tier 1"), out["board_tier"].eq("Tier 2"), out["board_tier"].eq("Tier 3")],
        ["Strong cohort signal", "Positive cohort signal", "Developing / watch"],
        default="Monitor",
    )
    out["board_rank"] = score.groupby(out["grade_cohort"], sort=False).rank(method="first", ascending=False)
    active_score = pd.to_numeric(out["predicted_snapshot_conditional_3yr"], errors="coerce").fillna(0.0)
    out["active_rank"] = active_score.groupby(out["grade_cohort"], sort=False).rank(method="first", ascending=False)
    return out


def backtest(final_snapshots: pd.DataFrame, outcome_max_season: int) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    complete = final_snapshots[final_snapshots["future_3yr_complete"].eq(True)].copy()
    classes = sorted(complete["class_season"].dropna().astype(int).unique())
    min_backtest_class = max(classes, default=0) - 3
    for held_out in [value for value in classes if value >= min_backtest_class]:
        train = complete[complete["class_season"].lt(held_out)]
        test = complete[complete["class_season"].eq(held_out)]
        if len(train) < 100 or len(test) < 10:
            continue
        for position in POSITIONS:
            train_pos = train[train["position"].eq(position)]
            test_pos = test[test["position"].eq(position)]
            if len(train_pos) < 30 or len(test_pos) < 5:
                continue
            model = make_model("regressor")
            model.fit(train_pos[FEATURE_COLUMNS], np.log1p(train_pos["future_3yr_ppr"].clip(lower=0.0)))
            predicted = np.expm1(model.predict(test_pos[FEATURE_COLUMNS])).clip(0.0)
            actual = test_pos["future_3yr_ppr"].to_numpy()
            corr = pd.Series(predicted).corr(pd.Series(actual), method="spearman")
            results.append({
                "held_out_class": int(held_out), "position": position, "rows": int(len(test_pos)),
                "spearman": None if pd.isna(corr) else float(corr),
                "mae": float(mean_absolute_error(actual, predicted)),
            })
    return results


def stage_backtest(snapshots: pd.DataFrame, score_season: int, outcome_max_season: int) -> list[dict[str, object]]:
    """Replay the exact stage-specific model on historical graduating classes.

    Every held-out class is scored using only classes that graduated before it.
    The test row is restricted to the same college stage as the model, so the
    backtest answers the fantasy starter-caliber question: did the model know what a player was
    after year 1, year 2, year 3, or year 4?
    """
    complete = snapshots[
        snapshots["future_3yr_complete"].eq(True)
        & snapshots["class_season"].lt(score_season)
    ].copy()
    classes = sorted(complete["class_season"].dropna().astype(int).unique())
    # Use several recent graduating classes so a single unusual class does not
    # dominate the go/no-go decision. Classes without a complete three-year
    # outcome are excluded above.
    held_out_classes = classes[-5:]
    results: list[dict[str, object]] = []
    for held_out in held_out_classes:
        train = complete[complete["class_season"].lt(held_out)].copy()
        test = complete[complete["class_season"].eq(held_out)].copy()
        if len(train) < 100 or len(test) < 10:
            continue
        for position in POSITIONS:
            for stage in sorted(test["model_stage"].dropna().astype(int).unique()):
                test_stage = test[test["model_stage"].eq(stage) & test["position"].eq(position)].copy()
                if len(test_stage) < 5:
                    continue
                predicted, fit_meta = fit_stage_position(position, stage, train, test_stage)
                if predicted.empty:
                    continue
                actual_ppg = test_stage["future_3yr_ppg"].astype(float).to_numpy()
                predicted_ppg = predicted["predicted_snapshot_expected_ppg_3yr"].astype(float).to_numpy()
                actual_ppr = test_stage["future_3yr_ppr"].astype(float).to_numpy()
                predicted_ppr = predicted["predicted_snapshot_expected_3yr"].astype(float).to_numpy()
                actual_drafted = test_stage["drafted"].astype(int).to_numpy()
                predicted_drafted = predicted["probability_hgb_drafted"].astype(float).to_numpy()
                actual_entry_y1 = test_stage["nfl_entry_y1"].astype(int).to_numpy()
                predicted_entry_y1 = predicted["probability_hgb_hurdle_entry_y1"].astype(float).to_numpy()
                actual_entry_3yr = test_stage["nfl_entry_3yr"].astype(int).to_numpy()
                predicted_entry_3yr = predicted["probability_hgb_hurdle_entry_3yr"].astype(float).to_numpy()
                useful_threshold = USEFUL_PPG_THRESHOLDS[position]
                actual_useful = test_stage["future_3yr_ppg"].ge(useful_threshold).astype(int).to_numpy()
                predicted_useful = predicted["probability_hgb_useful_y3"].astype(float).to_numpy()
                predicted_direct_useful = predicted["probability_hgb_direct_useful_y3"].astype(float).to_numpy()
                elite_threshold = float(predicted["elite_ppg_threshold"].iloc[0])
                actual_elite = test_stage["future_3yr_ppg"].ge(elite_threshold).astype(int).to_numpy()
                predicted_elite = predicted["probability_hgb_elite_y3"].astype(float).to_numpy()
                entry_mask = test_stage["nfl_entry_3yr"].astype(bool).to_numpy()
                ppg_corr = np.nan
                if len(np.unique(predicted_ppg)) > 1 and len(np.unique(actual_ppg)) > 1:
                    ppg_corr = pd.Series(predicted_ppg).corr(pd.Series(actual_ppg), method="spearman")
                ppr_corr = np.nan
                if len(np.unique(predicted_ppr)) > 1 and len(np.unique(actual_ppr)) > 1:
                    ppr_corr = pd.Series(predicted_ppr).corr(pd.Series(actual_ppr), method="spearman")
                auc = np.nan
                if len(np.unique(actual_drafted)) == 2:
                    auc = roc_auc_score(actual_drafted, predicted_drafted)
                entry_y1_auc = roc_auc_score(actual_entry_y1, predicted_entry_y1) if len(np.unique(actual_entry_y1)) == 2 else np.nan
                entry_3yr_auc = roc_auc_score(actual_entry_3yr, predicted_entry_3yr) if len(np.unique(actual_entry_3yr)) == 2 else np.nan
                useful_auc = roc_auc_score(actual_useful, predicted_useful) if len(np.unique(actual_useful)) == 2 else np.nan
                direct_useful_auc = roc_auc_score(actual_useful, predicted_direct_useful) if len(np.unique(actual_useful)) == 2 else np.nan
                elite_auc = roc_auc_score(actual_elite, predicted_elite) if len(np.unique(actual_elite)) == 2 else np.nan
                starter_if_entry_auc = np.nan
                starter_if_entry_brier = np.nan
                elite_if_entry_auc = np.nan
                elite_if_entry_brier = np.nan
                if entry_mask.sum() >= 5:
                    actual_starter_if_entry = actual_useful[entry_mask]
                    predicted_starter_if_entry = predicted["probability_hgb_starter_if_entry_y3"].astype(float).to_numpy()[entry_mask]
                    actual_elite_if_entry = actual_elite[entry_mask]
                    predicted_elite_if_entry = predicted["probability_hgb_elite_if_entry_y3"].astype(float).to_numpy()[entry_mask]
                    if len(np.unique(actual_starter_if_entry)) == 2:
                        starter_if_entry_auc = roc_auc_score(actual_starter_if_entry, predicted_starter_if_entry)
                    starter_if_entry_brier = brier_score_loss(actual_starter_if_entry, predicted_starter_if_entry)
                    if len(np.unique(actual_elite_if_entry)) == 2:
                        elite_if_entry_auc = roc_auc_score(actual_elite_if_entry, predicted_elite_if_entry)
                    elite_if_entry_brier = brier_score_loss(actual_elite_if_entry, predicted_elite_if_entry)
                results.append({
                    "held_out_class": int(held_out),
                    "position": position,
                    "stage": int(stage),
                    "rows": int(len(test_stage)),
                    "spearman_expected_ppg": None if pd.isna(ppg_corr) else float(ppg_corr),
                    "mae_expected_ppg": float(mean_absolute_error(actual_ppg, predicted_ppg)),
                    "spearman_expected_ppr": None if pd.isna(ppr_corr) else float(ppr_corr),
                    "mae_expected_ppr": float(mean_absolute_error(actual_ppr, predicted_ppr)),
                    "draft_auc": None if pd.isna(auc) else float(auc),
                    "draft_brier": float(brier_score_loss(actual_drafted, predicted_drafted)),
                    "entry_y1_auc": None if pd.isna(entry_y1_auc) else float(entry_y1_auc),
                    "entry_y1_brier": float(brier_score_loss(actual_entry_y1, predicted_entry_y1)),
                    "entry_3yr_auc": None if pd.isna(entry_3yr_auc) else float(entry_3yr_auc),
                    "entry_3yr_brier": float(brier_score_loss(actual_entry_3yr, predicted_entry_3yr)),
                    "useful_y3_auc": None if pd.isna(useful_auc) else float(useful_auc),
                    "useful_y3_brier": float(brier_score_loss(actual_useful, predicted_useful)),
                    "direct_useful_y3_auc": None if pd.isna(direct_useful_auc) else float(direct_useful_auc),
                    "direct_useful_y3_brier": float(brier_score_loss(actual_useful, predicted_direct_useful)),
                    "elite_y3_auc": None if pd.isna(elite_auc) else float(elite_auc),
                    "elite_y3_brier": float(brier_score_loss(actual_elite, predicted_elite)),
                    "starter_if_entry_auc": None if pd.isna(starter_if_entry_auc) else float(starter_if_entry_auc),
                    "starter_if_entry_brier": None if pd.isna(starter_if_entry_brier) else float(starter_if_entry_brier),
                    "elite_if_entry_auc": None if pd.isna(elite_if_entry_auc) else float(elite_if_entry_auc),
                    "elite_if_entry_brier": None if pd.isna(elite_if_entry_brier) else float(elite_if_entry_brier),
                    "draft_actual_rate": float(actual_drafted.mean()),
                    "draft_predicted_rate": float(predicted_drafted.mean()),
                    "entry_y1_actual_rate": float(actual_entry_y1.mean()),
                    "entry_y1_predicted_rate": float(predicted_entry_y1.mean()),
                    "entry_3yr_actual_rate": float(actual_entry_3yr.mean()),
                    "entry_3yr_predicted_rate": float(predicted_entry_3yr.mean()),
                    "useful_y3_actual_rate": float(actual_useful.mean()),
                    "useful_y3_predicted_rate": float(predicted_useful.mean()),
                    "elite_y3_actual_rate": float(actual_elite.mean()),
                    "elite_y3_predicted_rate": float(predicted_elite.mean()),
                    "training_rows": int(fit_meta.get("training_rows", 0)),
                    "fallback_to_position_pool": bool(fit_meta.get("fallback_to_position_pool", False)),
                })
    return results


def summarize_backtest(results: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate cell-level metrics without allowing large cells to dominate silently."""
    if not results:
        return {"cells": 0, "classes": [], "weighted_metrics": {}, "calibration": {}}
    frame = pd.DataFrame(results)
    weights = pd.to_numeric(frame["rows"], errors="coerce").fillna(0.0)

    def weighted_mean(column: str) -> float | None:
        if column not in frame:
            return None
        values = pd.to_numeric(frame[column], errors="coerce")
        mask = values.notna() & weights.gt(0)
        if not mask.any():
            return None
        return float(np.average(values[mask], weights=weights[mask]))

    calibration: dict[str, object] = {}
    for name in ["draft", "entry_y1", "entry_3yr", "useful_y3"]:
        actual = weighted_mean(f"{name}_actual_rate")
        predicted = weighted_mean(f"{name}_predicted_rate")
        calibration[name] = {
            "actual_rate": actual,
            "predicted_rate": predicted,
            "absolute_gap": None if actual is None or predicted is None else abs(predicted - actual),
        }
    return {
        "cells": int(len(frame)),
        "classes": sorted(frame["held_out_class"].dropna().astype(int).unique().tolist()),
        "weighted_metrics": {
            column: weighted_mean(column)
            for column in [
                "spearman_expected_ppg", "mae_expected_ppg", "spearman_expected_ppr", "mae_expected_ppr",
                "draft_auc", "draft_brier", "entry_y1_auc", "entry_y1_brier", "entry_3yr_auc",
                "entry_3yr_brier", "useful_y3_auc", "useful_y3_brier", "direct_useful_y3_auc",
                "direct_useful_y3_brier", "elite_y3_auc", "elite_y3_brier", "starter_if_entry_auc",
                "starter_if_entry_brier", "elite_if_entry_auc", "elite_if_entry_brier",
            ]
        },
        "calibration": calibration,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recruiting = load_recruiting(args.recruiting_path)
    player = build_player_seasons(args.college_path)
    linkage = pd.read_parquet(args.linkage_path)
    snapshots = build_snapshots(player, linkage, recruiting)
    snapshots = attach_outcomes(snapshots, args.nfl_season_path, args.outcome_max_season)
    snapshots = snapshots[snapshots["season"].ge(args.min_training_season)].copy()
    snapshots["current_score_row"] = snapshots["season"].eq(args.score_season)
    snapshots["future_3yr_complete"] = snapshots["future_3yr_complete"].fillna(False).astype(bool)
    snapshots["nfl_entry_y1"] = snapshots["nfl_entry_y1"].fillna(False).astype(bool)
    snapshots["nfl_entry_3yr"] = snapshots["nfl_entry_3yr"].fillna(False).astype(bool)
    snapshots["drafted"] = snapshots["drafted"].fillna(False).astype(bool)

    # Training uses completed historical outcomes and only classes before the
    # scored season. This keeps current-class scoring forward-looking.
    training = snapshots[
        snapshots["class_season"].lt(args.score_season)
        & snapshots["future_3yr_complete"]
    ].copy()
    # Score every historical snapshot belonging to the current class. The UI
    # can then select latest, freshman, sophomore, junior, or senior views.
    score = snapshots[snapshots["class_season"].eq(args.score_season)].copy()
    predictions = []
    position_metrics = []
    for position in POSITIONS:
        for stage in sorted(score["model_stage"].dropna().astype(int).unique()):
            output, metric = fit_stage_position(position, stage, training, score)
            if not output.empty:
                predictions.append(output)
            position_metrics.append(metric)
    if not predictions:
        raise RuntimeError("No rolling predictions were produced.")
    board = pd.concat(predictions, ignore_index=True)
    board = apply_cohort_calibration(board)
    board["board_eligible"] = True
    board["current_prospect_eligible"] = True
    board["final_position"] = board["position"]
    board["final_season"] = board["season"]
    board["prediction_set"] = "rolling_current_snapshot"
    board["experience_display_value"] = board["college_year"].map({1: "Freshman", 2: "Sophomore", 3: "Junior", 4: "Senior"}).fillna("College")
    board["college_seasons"] = board["seasons_completed"]
    board["is_snapshot_model"] = True
    board["snapshot_label"] = "through " + board["season"].astype(int).astype(str)

    latest_board = (
        board.sort_values(["player_id", "season"])
        .groupby("player_id", as_index=False)
        .tail(1)
        .sort_values(["position", "board_rank"])
    )
    previous_metrics_path = args.output_dir / "rolling_metrics.json"
    previous_metrics = {}
    if args.skip_backtest and previous_metrics_path.exists():
        try:
            previous_metrics = json.loads(previous_metrics_path.read_text())
        except (OSError, json.JSONDecodeError):
            previous_metrics = {}
    backtest = previous_metrics.get("backtest", []) if args.skip_backtest else stage_backtest(snapshots, args.score_season, args.outcome_max_season)
    metrics = {
        "model_version": "rolling_snapshot_stage_specific_ppg_hurdle_v8_qb_evidence_calibrated",
        "score_season": args.score_season,
        "training_rows": int(len(training)),
        "score_rows": int(len(score)),
        "board_rows": int(len(board)),
        "snapshot_rows": int(len(snapshots)),
        "recruiting_file_used": bool(not recruiting.empty),
        "v5_dependency": False,
        "fallback_rows": int(board["stage_model_fallback"].sum()),
        "fallback_rate": float(board["stage_model_fallback"].mean()),
        "score_feature_missingness": {
            column: float(score[column].isna().mean())
            for column in FEATURE_COLUMNS
            if column in score
        },
        "probability_calibration": "sigmoid 3-fold calibration when each fit has at least 100 rows and 12 examples per class; raw HGB otherwise",
        "annual_allocation": "conditional historical NFL PPR share by position/stage; no fixed 42/34/24 split",
        "stage_shrinkage": f"fallback stage fits shrink toward observed stage rates/means with an empirical prior of {int(STAGE_PRIOR_ROWS)} rows",
        "experience_gap_shrinkage": f"players with roster experience beyond observed stat seasons are calibrated to matching historical position/stage/gap cohorts with an empirical prior of {int(STAGE_PRIOR_ROWS)} rows",
        "confidence_rule": "support-based confidence from observed stage rows plus position-native volume reliability; QB volume is pass attempts, RB volume is rush attempts, and WR/TE volume is targets; developmental samples receive an additional board-only evidence discount",
        "draftability_rule": "sample-adjusted draft probability = probability_hgb_drafted × position-native volume reliability; QBs use pass attempts, RBs use rush attempts, and WR/TE use targets; low-volume samples below the confidence floor are labeled developmental",
        "draftability_thresholds": {
            "draftable_signal": DRAFTABLE_SCORE_THRESHOLD,
            "watch_developing": WATCH_SCORE_THRESHOLD,
            "minimum_sample_confidence": DRAFTABILITY_SAMPLE_CONFIDENCE_MIN,
            "legacy_minimum_sample_games": DRAFTABILITY_SAMPLE_GAMES,
        },
        "grade_calibration": {
            "reference": "current position cohort percentile; latest=latest-by-player, historical=position-stage",
            "tier_thresholds": {"Tier 1": 99.0, "Tier 2": 90.0, "Tier 3": 75.0},
            "latest_tier_counts": latest_board["board_tier"].value_counts().to_dict(),
        },
        "training_rule": "completed three-year outcomes from classes before score season; separate observed-stat-stage fits with position-native sample reliability, QB starter-evidence-gated experience-gap calibration, plus draft, year-one entry, three-year entry, fantasy starter-caliber PPG conditional on NFL entry, position-specific elite upper-tail PPG, conditional-PPG, and games components",
        "starter_outcome_rule": "probability of NFL entry multiplied by probability of reaching the position-specific fantasy starter PPG threshold conditional on NFL entry",
        "elite_outcome_rule": f"probability of NFL entry multiplied by probability of reaching the {int(ELITE_PPG_PERCENTILE * 100)}th percentile position-specific NFL PPG threshold conditional on NFL entry",
        "feature_columns": FEATURE_COLUMNS,
        "position_metrics": position_metrics,
        "backtest": backtest,
        "backtest_summary": summarize_backtest(backtest),
        "backtest_reused": bool(args.skip_backtest and previous_metrics),
    }
    snapshots.to_parquet(args.output_dir / "prospect_snapshots.parquet", index=False, compression="zstd")
    board.to_parquet(args.output_dir / "rolling_predictions.parquet", index=False, compression="zstd")
    latest_board.to_csv(args.output_dir / f"rolling_{args.score_season}_board.csv", index=False)
    (args.output_dir / "rolling_metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    print(json.dumps({
        "snapshots": len(snapshots), "training_rows": len(training), "score_rows": len(score),
        "board_rows": len(board), "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
