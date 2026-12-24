#!/usr/bin/env python3
"""Build the V4 pre-draft fantasy model.

V4 keeps the current model's transparent, pre-draft contract but improves the
structure in four ways:

* horizon-specific training cohorts, so recent classes can train Year 1/2
  outcomes before their Year 3 outcomes are observable;
* opportunity/efficiency decomposition, so total fantasy points are not the
  only learned signal;
* age, size, trajectory, career-volume, and team-context features from the
  local college data; and
* compact game-level distribution features, so consistency and ceiling are
  learned without retaining raw PBP in the model artifacts;
* a robust log-space model consensus, so one unstable component cannot dominate
  the board through an arithmetic outlier; and
* walk-forward validation, which better approximates what a draft-day model
  would have known at the time.

The script writes V4 artifacts alongside the existing V2/V3 artifacts so the
older model remains available for comparison and audit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fantasy_model_v2 import (  # noqa: E402
    DISAGREEMENT_PENALTIES,
    HORIZONS,
    MODEL_NAMES,
    MODEL_BLEND_WEIGHTS,
    POSITIONS,
    ROLE_STAT_FIELDS,
    USEFUL_THRESHOLDS,
    add_historical_calibration,
    apply_experience_shrinkage,
    apply_position_shrinkage,
    apply_role_support_shrinkage,
    assign_role_archetype,
    build_role_features,
    evaluate_prediction,
    empirical_percentile,
    fit_binary_probability,
    make_models,
    mark_prospect_eligibility,
    spearman,
)
from build_fantasy_production_model import (  # noqa: E402
    DEFAULT_COLLEGE_PATH,
    DEFAULT_LINKAGE_PATH,
    DEFAULT_NFL_SEASON_PATH,
    aggregate_college,
    build_targets,
)


MODEL_VERSION = "fantasy_production_v4_profile_augmented_horizon_aware_opportunity_efficiency_walk_forward_hgb_primary_uncertainty_board"
BOARD_GRADE_MIN = 50.0
ROLE_SUPPORT_PRIOR_STRENGTH = 20.0
SHRINKAGE_PRIOR_STRENGTH = 40.0
PRIMARY_BOARD_MODEL = "hgb_hurdle"

COMMON_FEATURES = [
    "college_seasons", "college_teams", "college_games_total", "college_games_per_season",
    "final_season", "final_games", "final_teams", "final_games_per_team",
    "career_college_fp_full_ppr_per_game", "final_college_fp_full_ppr_per_game",
    "final_fp_full_ppr_per_game_change", "peak_college_fp_full_ppr_per_game",
    "last_two_college_fp_full_ppr_per_game", "final_vs_peak_college_fp_per_game",
    "final_opponent_fpi_mean", "final_opponent_def_efficiency_mean", "final_strength_coverage",
    "final_adjustment_no_strength_rate", "height_in", "weight_lbs", "age_at_final",
    "roster_experience_years_final", "final_team_pass_rate", "final_team_opportunity",
    "final_player_opportunity_per_game", "final_team_pass_attempts", "final_team_rush_attempts",
    "final_team_targets",
    "final_college_fp_game_median_adj", "final_college_fp_game_p75_adj",
    "final_college_fp_game_max_adj", "final_college_fp_game_std_adj",
    "final_college_fp_game_cv_adj", "final_college_fp_positive_game_rate_adj",
    "final_college_fp_10_plus_game_rate_adj", "final_usage_5_plus_game_rate",
    "final_usage_10_plus_game_rate", "final_usage_15_plus_game_rate",
    "final_game_opportunity_p75", "final_game_opportunity_max",
    "final_late_season_fp_change_adj", "final_late_season_usage_change",
]
CAREER_FEATURES = [
    "career_pass_attempts", "career_pass_yards", "career_pass_touchdowns", "career_interceptions",
    "career_rush_attempts", "career_rush_yards", "career_rush_touchdowns", "career_targets",
    "career_receptions", "career_receiving_yards", "career_receiving_touchdowns",
]
ROLE_FEATURES = [
    "final_pass_attempt_share", "final_rush_attempt_share", "final_target_share",
    "final_reception_share", "final_receiving_yard_share", "final_rush_yard_share",
    "final_team_opportunity_share", "final_rush_role_share", "final_receive_role_share",
]
POSITION_FEATURES = {
    "QB": COMMON_FEATURES + CAREER_FEATURES + ROLE_FEATURES + [
        "final_pass_attempts", "final_pass_yards", "final_pass_touchdowns", "final_interceptions",
        "final_pass_yards_per_attempt_adj", "final_pass_epa_per_attempt_adj", "final_completion_rate",
        "final_rush_attempts", "final_rush_yards", "final_rush_touchdowns",
        "final_rush_yards_per_carry_adj", "final_rush_epa_per_carry_adj",
    ],
    "RB": COMMON_FEATURES + CAREER_FEATURES + ROLE_FEATURES + [
        "final_rush_attempts", "final_rush_yards", "final_rush_touchdowns",
        "final_rush_yards_per_carry_adj", "final_rush_epa_per_carry_adj",
        "final_targets", "final_receptions", "final_receiving_yards", "final_receiving_touchdowns",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj", "final_catch_rate",
    ],
    "WR": COMMON_FEATURES + CAREER_FEATURES + ROLE_FEATURES + [
        "final_targets", "final_receptions", "final_receiving_yards", "final_receiving_touchdowns",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj", "final_catch_rate",
        "final_targets_per_game", "final_receptions_per_game", "final_receiving_yards_per_game",
    ],
    "TE": COMMON_FEATURES + CAREER_FEATURES + ROLE_FEATURES + [
        "final_targets", "final_receptions", "final_receiving_yards", "final_receiving_touchdowns",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj", "final_catch_rate",
        "final_targets_per_game", "final_receptions_per_game", "final_receiving_yards_per_game",
        "final_receiving_touchdowns_per_game", "final_college_fp_full_ppr_per_game",
    ],
}

# Profile features are deliberately separate from the full prediction contract.
# They describe body/role/usage archetypes without using NFL outcomes. The
# profile model is fit inside each walk-forward split, so cluster assignments
# cannot learn from the held-out class.
PROFILE_CLUSTER_COUNTS = {"QB": 4, "RB": 5, "WR": 6, "TE": 3}
PROFILE_FEATURES = {
    "QB": [
        "height_in", "weight_lbs", "age_at_final", "final_games",
        "final_pass_attempts", "final_pass_attempts_per_game", "final_pass_yards_per_attempt_adj",
        "final_pass_epa_per_attempt_adj", "final_completion_rate", "final_rush_attempts_per_game",
        "final_rush_yards_per_carry_adj", "final_rush_role_share", "final_team_opportunity_share",
    ],
    "RB": [
        "height_in", "weight_lbs", "age_at_final", "final_games",
        "final_rush_attempts_per_game", "final_targets_per_game", "final_rush_yards_per_carry_adj",
        "final_rush_epa_per_carry_adj", "final_catch_rate", "final_rush_role_share",
        "final_receive_role_share", "final_team_opportunity_share",
    ],
    "WR": [
        "height_in", "weight_lbs", "age_at_final", "final_games",
        "final_targets_per_game", "final_receptions_per_game", "final_receiving_yards_per_game",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj",
        "final_catch_rate", "final_target_share", "final_team_opportunity_share", "final_rush_role_share",
    ],
    "TE": [
        "height_in", "weight_lbs", "age_at_final", "final_games",
        "final_targets_per_game", "final_receptions_per_game", "final_receiving_yards_per_game",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj",
        "final_catch_rate", "final_target_share", "final_team_opportunity_share", "final_rush_role_share",
    ],
}


def normalize_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def build_trajectory_features(college: pd.DataFrame) -> pd.DataFrame:
    """Add peak and recent-trend features without looking beyond the final season."""
    frame = college.copy()
    frame["player_id"] = normalize_ids(frame["player_id"])
    numeric_columns = [
        "games", "pass_yards", "pass_touchdowns", "interceptions", "rush_yards",
        "rush_touchdowns", "receptions", "receiving_yards", "receiving_touchdowns",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    season = frame.groupby(["player_id", "season"], as_index=False)[numeric_columns].sum()
    season["college_full_ppr"] = (
        season["pass_yards"] * 0.04
        + season["pass_touchdowns"] * 4
        - season["interceptions"] * 2
        + season["rush_yards"] * 0.1
        + season["rush_touchdowns"] * 6
        + season["receptions"]
        + season["receiving_yards"] * 0.1
        + season["receiving_touchdowns"] * 6
    )
    season["college_full_ppr_per_game"] = season["college_full_ppr"].div(season["games"].replace(0, np.nan))
    records: list[dict[str, object]] = []
    for player_id, rows in season.sort_values("season").groupby("player_id", sort=False):
        rates = rows["college_full_ppr_per_game"].dropna()
        final_rate = float(rates.iloc[-1]) if len(rates) else np.nan
        records.append({
            "player_id": player_id,
            "peak_college_fp_full_ppr_per_game": float(rates.max()) if len(rates) else np.nan,
            "last_two_college_fp_full_ppr_per_game": float(rates.tail(2).mean()) if len(rates) else np.nan,
            "final_vs_peak_college_fp_per_game": final_rate - float(rates.max()) if len(rates) else np.nan,
        })
    return pd.DataFrame(records)


def build_team_context_features(college: pd.DataFrame) -> pd.DataFrame:
    """Build final-season team environment and player opportunity features."""
    frame = college.copy()
    frame["player_id"] = normalize_ids(frame["player_id"])
    fields = ["games", *ROLE_STAT_FIELDS]
    for column in fields:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    player_team = frame.groupby(["player_id", "season", "team_id"], as_index=False)[fields].sum()
    team = frame.groupby(["season", "team_id"], as_index=False)[fields].sum()
    team = team.rename(columns={column: f"team_{column}" for column in fields})
    player_team = player_team.merge(team, on=["season", "team_id"], how="left")
    player_team["player_opportunity"] = (
        player_team["pass_attempts"] + player_team["rush_attempts"] + player_team["targets"]
    )
    player_team["team_opportunity"] = (
        player_team["team_pass_attempts"] + player_team["team_rush_attempts"] + player_team["team_targets"]
    )

    records: list[dict[str, object]] = []
    for player_id, rows in player_team.sort_values("season").groupby("player_id", sort=False):
        final_season = rows["season"].max()
        rows = rows[rows["season"].eq(final_season)]
        games = max(float(rows["games"].sum()), 1.0)
        team_pass = float(rows["team_pass_attempts"].sum())
        team_rush = float(rows["team_rush_attempts"].sum())
        team_targets = float(rows["team_targets"].sum())
        records.append({
            "player_id": player_id,
            "final_team_pass_attempts": team_pass,
            "final_team_rush_attempts": team_rush,
            "final_team_targets": team_targets,
            "final_team_opportunity": team_pass + team_rush + team_targets,
            "final_team_pass_rate": team_pass / max(team_pass + team_rush, 1.0),
            "final_player_opportunity_per_game": float(rows["player_opportunity"].sum()) / games,
        })
    return pd.DataFrame(records)


def build_game_distribution_features(college: pd.DataFrame) -> pd.DataFrame:
    """Summarize final-season game distributions from local player-game data.

    The model does not need raw PBP at scoring time. These summaries retain
    information that season totals erase: a player's typical game, ceiling,
    volatility, meaningful-usage frequency, and late-season trajectory. The
    season bounds come from the supplied college table, which prevents a
    2025-class build from accidentally reading 2026 games for a player.
    """
    college_seasons = pd.to_numeric(college["season"], errors="coerce")
    min_season = int(college_seasons.min())
    max_season = int(college_seasons.max())
    columns = [
        "game_id", "season", "week", "player_id", "position",
        "pass_attempts", "pass_yards_adj_total", "pass_touchdowns_adj_total",
        "interceptions_adj_total", "rush_attempts", "rush_yards_adj_total",
        "rush_touchdowns_adj_total", "targets", "receptions",
        "receiving_yards_adj_total", "receiving_touchdowns_adj_total",
        "rush_fumbles_lost", "receiving_fumbles_lost",
    ]
    frames: list[pd.DataFrame] = []
    for path in sorted((ROOT / "data").glob("player_*/player_game_raw.parquet")):
        try:
            game = pd.read_parquet(path, columns=columns)
        except Exception:
            continue
        game["season"] = pd.to_numeric(game["season"], errors="coerce")
        game = game[game["season"].between(min_season, max_season)].copy()
        if game.empty:
            continue
        game["player_id"] = normalize_ids(game["player_id"])
        game = game[game["player_id"].notna() & game["position"].isin(POSITIONS)].copy()
        if not game.empty:
            frames.append(game)
    if not frames:
        return pd.DataFrame(columns=["player_id", "final_season"])

    game = pd.concat(frames, ignore_index=True)
    numeric_columns = [
        column for column in columns
        if column not in {"game_id", "season", "week", "player_id", "position"}
    ]
    for column in numeric_columns:
        game[column] = pd.to_numeric(game[column], errors="coerce").fillna(0.0)
    game["week"] = pd.to_numeric(game["week"], errors="coerce")
    game["game_id"] = game["game_id"].astype("string")
    game["game_opportunity"] = game["pass_attempts"] + game["rush_attempts"] + game["targets"]
    game["game_fp_full_ppr_adj"] = (
        game["pass_yards_adj_total"] / 25.0
        + game["pass_touchdowns_adj_total"] * 4.0
        - game["interceptions_adj_total"] * 2.0
        + game["rush_yards_adj_total"] / 10.0
        + game["rush_touchdowns_adj_total"] * 6.0
        + game["receptions"]
        + game["receiving_yards_adj_total"] / 10.0
        + game["receiving_touchdowns_adj_total"] * 6.0
        - (game["rush_fumbles_lost"] + game["receiving_fumbles_lost"]) * 2.0
    )

    records: list[dict[str, object]] = []
    grouped = game.sort_values(["player_id", "season", "week"]).groupby(
        ["player_id", "season"], sort=False
    )
    for (player_id, season), rows in grouped:
        # Collapse any unusual multi-position rows to one observation per game.
        rows = rows.groupby("game_id", as_index=False).agg(
            week=("week", "min"),
            game_opportunity=("game_opportunity", "sum"),
            game_fp_full_ppr_adj=("game_fp_full_ppr_adj", "sum"),
        ).sort_values("week")
        if rows.empty:
            continue
        fp = rows["game_fp_full_ppr_adj"]
        opportunity = rows["game_opportunity"]
        mean_fp = float(fp.mean())
        first = rows.head(min(4, len(rows)))
        last = rows.tail(min(4, len(rows)))
        records.append({
            "player_id": player_id,
            "final_season": int(season),
            "final_college_fp_game_median_adj": float(fp.median()),
            "final_college_fp_game_p75_adj": float(fp.quantile(0.75)),
            "final_college_fp_game_max_adj": float(fp.max()),
            "final_college_fp_game_std_adj": float(fp.std(ddof=0)),
            "final_college_fp_game_cv_adj": float(fp.std(ddof=0) / max(abs(mean_fp), 1.0)),
            "final_college_fp_positive_game_rate_adj": float(fp.gt(0).mean()),
            "final_college_fp_10_plus_game_rate_adj": float(fp.ge(10).mean()),
            "final_usage_5_plus_game_rate": float(opportunity.ge(5).mean()),
            "final_usage_10_plus_game_rate": float(opportunity.ge(10).mean()),
            "final_usage_15_plus_game_rate": float(opportunity.ge(15).mean()),
            "final_game_opportunity_p75": float(opportunity.quantile(0.75)),
            "final_game_opportunity_max": float(opportunity.max()),
            "final_late_season_fp_change_adj": float(last["game_fp_full_ppr_adj"].mean() - first["game_fp_full_ppr_adj"].mean()),
            "final_late_season_usage_change": float(last["game_opportunity"].mean() - first["game_opportunity"].mean()),
        })
    return pd.DataFrame(records)


def build_roster_features() -> pd.DataFrame:
    """Load physical and age context from the local ESPN roster snapshots."""
    frames: list[pd.DataFrame] = []
    paths = sorted((ROOT / "data" / "source").glob("espn_cfb_*/rosters.parquet"))
    columns = [
        "season", "athlete_id", "height", "weight", "date_of_birth",
        "experience_years", "experience_display_value",
    ]
    for path in paths:
        try:
            roster = pd.read_parquet(path, columns=columns)
        except Exception:
            continue
        roster["player_id"] = normalize_ids(roster["athlete_id"])
        roster["season"] = pd.to_numeric(roster["season"], errors="coerce")
        roster["height_in"] = pd.to_numeric(roster["height"], errors="coerce")
        roster["weight_lbs"] = pd.to_numeric(roster["weight"], errors="coerce")
        roster["dob"] = pd.to_datetime(roster["date_of_birth"], errors="coerce", utc=True)
        roster["roster_experience_years_final"] = pd.to_numeric(roster["experience_years"], errors="coerce")
        roster = roster[[
            "player_id", "season", "height_in", "weight_lbs", "dob",
            "roster_experience_years_final", "experience_display_value",
        ]]
        frames.append(roster)
    if not frames:
        return pd.DataFrame(columns=["player_id", "final_season", "height_in", "weight_lbs", "age_at_final", "roster_experience_years_final", "experience_display_value"])
    roster = pd.concat(frames, ignore_index=True).drop_duplicates(["player_id", "season"])
    roster["age_at_final"] = (
        pd.to_datetime(roster["season"].astype("Int64").astype(str) + "-08-01", errors="coerce", utc=True)
        - roster["dob"]
    ).dt.days.div(365.25)
    return roster.rename(columns={"season": "final_season"})


def attach_profile_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    position: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit a position-specific pre-draft profile model on the training split.

    The profile layer is intentionally unsupervised. It uses robustly scaled
    body, role, workload, and efficiency features to create profile-distance
    inputs for the supervised models. Outcome summaries are calculated only
    from the training rows and are emitted for inspection, not used as model
    inputs. This keeps profile descriptions useful without leaking held-out
    NFL outcomes into the prediction features.
    """
    train = train.copy()
    test = test.copy()
    requested = PROFILE_FEATURES[position]
    columns = [column for column in requested if column in train.columns]
    feature_columns = [f"profile_distance_{index}" for index in range(PROFILE_CLUSTER_COUNTS[position])]

    def add_unclustered(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        for column in feature_columns:
            frame[column] = 0.0
        frame["profile_cluster_id"] = -1
        frame["profile_cluster"] = f"{position}_unclustered"
        frame["profile_min_distance"] = np.nan
        frame["profile_support_n"] = float(len(train))
        frame["profile_outcome_n"] = 0.0
        frame["profile_3yr_mean"] = np.nan
        frame["profile_nfl_entry_y1"] = np.nan
        frame["profile_useful_y3"] = np.nan
        frame["profile_ood_flag"] = True
        return frame

    if len(columns) < 2 or len(train) < 12:
        return add_unclustered(train), add_unclustered(test), {
            "cluster_count": 0,
            "feature_columns": feature_columns,
            "source_columns": columns,
        }

    def matrix(frame: pd.DataFrame) -> pd.DataFrame:
        values = frame[columns].copy()
        for column in columns:
            values[column] = pd.to_numeric(values[column], errors="coerce")
        return values.replace([np.inf, -np.inf], np.nan)

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = RobustScaler()
    train_matrix = scaler.fit_transform(imputer.fit_transform(matrix(train)))
    test_matrix = scaler.transform(imputer.transform(matrix(test)))
    requested_clusters = PROFILE_CLUSTER_COUNTS[position]
    unique_rows = max(int(np.unique(train_matrix, axis=0).shape[0]), 1)
    cluster_count = min(requested_clusters, max(2, len(train) // 20), unique_rows)
    if cluster_count < 2:
        return add_unclustered(train), add_unclustered(test), {
            "cluster_count": 0,
            "feature_columns": feature_columns,
            "source_columns": columns,
        }

    clusterer = KMeans(n_clusters=cluster_count, n_init=25, random_state=7)
    train_labels = clusterer.fit_predict(train_matrix)
    test_labels = clusterer.predict(test_matrix)
    train_distances = clusterer.transform(train_matrix)
    test_distances = clusterer.transform(test_matrix)
    feature_columns = [f"profile_distance_{index}" for index in range(cluster_count)]

    training_complete = train.get(
        "horizon_complete_y3", pd.Series(True, index=train.index, dtype=bool)
    ).astype(bool)
    observed = train.loc[training_complete].copy()
    observed_labels = pd.Series(train_labels, index=train.index).loc[training_complete]
    observed["_profile_label"] = observed_labels.to_numpy()
    observed["_profile_3yr"] = sum(
        pd.to_numeric(observed[f"fantasy_points_full_ppr_y{horizon}"], errors="coerce").fillna(0.0)
        for horizon in HORIZONS
        if f"fantasy_points_full_ppr_y{horizon}" in observed
    )
    observed["_profile_entry_y1"] = observed.get(
        "nfl_entry_y1", pd.Series(False, index=observed.index)
    ).astype(float)
    observed["_profile_useful_y3"] = observed.get(
        "fantasy_useful_y3", pd.Series(False, index=observed.index)
    ).astype(float)
    profile_stats = observed.groupby("_profile_label").agg(
        profile_outcome_n=("_profile_3yr", "size"),
        profile_3yr_mean=("_profile_3yr", "mean"),
        profile_nfl_entry_y1=("_profile_entry_y1", "mean"),
        profile_useful_y3=("_profile_useful_y3", "mean"),
    )

    train_min_distance = train_distances.min(axis=1)
    ood_cutoff = float(np.quantile(train_min_distance, 0.95)) if len(train_min_distance) else np.inf

    def annotate(frame: pd.DataFrame, labels: np.ndarray, distances: np.ndarray) -> pd.DataFrame:
        frame = frame.copy()
        for index, column in enumerate(feature_columns):
            frame[column] = distances[:, index]
        labels_series = pd.Series(labels, index=frame.index)
        frame["profile_cluster_id"] = labels_series.astype(int)
        frame["profile_cluster"] = labels_series.map(lambda value: f"{position}_profile_{int(value) + 1}")
        frame["profile_min_distance"] = distances.min(axis=1)
        support = pd.Series(train_labels).value_counts()
        frame["profile_support_n"] = labels_series.map(support).fillna(0).astype(float)
        frame["profile_outcome_n"] = labels_series.map(profile_stats["profile_outcome_n"]).fillna(0.0)
        frame["profile_3yr_mean"] = labels_series.map(profile_stats["profile_3yr_mean"])
        frame["profile_nfl_entry_y1"] = labels_series.map(profile_stats["profile_nfl_entry_y1"])
        frame["profile_useful_y3"] = labels_series.map(profile_stats["profile_useful_y3"])
        frame["profile_ood_flag"] = frame["profile_min_distance"].gt(ood_cutoff)
        return frame

    return annotate(train, train_labels, train_distances), annotate(test, test_labels, test_distances), {
        "cluster_count": cluster_count,
        "feature_columns": feature_columns,
        "source_columns": columns,
        "ood_cutoff": ood_cutoff,
        "cluster_support": {str(int(index)): int(value) for index, value in pd.Series(train_labels).value_counts().items()},
    }


def fit_log_rate(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str,
    model_name: str,
    feature_columns: list[str],
    train_mask: pd.Series | None = None,
) -> np.ndarray:
    """Fit a shrunken log-rate model for games or fantasy points per game."""
    subset = train if train_mask is None else train.loc[train_mask]
    target = pd.to_numeric(subset[target_column], errors="coerce").fillna(0.0).clip(lower=0.0)
    if len(subset) < 20:
        return np.repeat(float(target.mean()) if len(target) else 0.0, len(test))
    _, regressor = make_models(model_name)
    regressor.fit(subset[feature_columns], np.log1p(target))
    predicted_log = regressor.predict(test[feature_columns])
    prior_log = float(np.log1p(target).mean())
    shrink = len(subset) / (len(subset) + SHRINKAGE_PRIOR_STRENGTH)
    predicted_log = shrink * predicted_log + (1.0 - shrink) * prior_log
    cap = max(float(target.quantile(0.99) * 1.10), 1.0)
    return np.clip(np.expm1(np.clip(predicted_log, 0.0, np.log1p(cap))), 0.0, cap)


def fit_v4_hurdle(
    train: pd.DataFrame,
    test: pd.DataFrame,
    position: str,
    model_name: str,
    feature_columns: list[str],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Fit entry, opportunity, efficiency, and useful-player components."""
    predictions: dict[int, np.ndarray] = {}
    entry_probabilities: dict[int, np.ndarray] = {}
    useful_probabilities: dict[int, np.ndarray] = {}
    games_predictions: dict[int, np.ndarray] = {}
    ppg_predictions: dict[int, np.ndarray] = {}
    cumulative_entry = np.ones(len(test))

    for horizon in HORIZONS:
        horizon_train = train[train[f"horizon_complete_y{horizon}"].astype(bool)].copy()
        if len(horizon_train) < 30:
            horizon_train = train.copy()
        parent_mask = None if horizon == 1 else horizon_train[f"nfl_entry_y{horizon - 1}"].astype(bool)
        conditional_entry = fit_binary_probability(
            horizon_train, test, f"nfl_entry_y{horizon}", model_name, feature_columns, parent_mask
        )
        cumulative_entry = cumulative_entry * conditional_entry
        entry_probabilities[horizon] = cumulative_entry.copy()

        opportunity_mask = horizon_train[f"nfl_entry_y{horizon}"].astype(bool)
        if parent_mask is not None:
            opportunity_mask &= parent_mask
        games = fit_log_rate(
            horizon_train, test, f"games_played_est_y{horizon}", model_name, feature_columns, opportunity_mask
        )
        ppg = fit_log_rate(
            horizon_train, test, f"fantasy_points_full_ppr_per_game_y{horizon}", model_name, feature_columns, opportunity_mask
        )
        games_predictions[horizon] = games
        ppg_predictions[horizon] = ppg
        predictions[horizon] = np.clip(cumulative_entry * games * ppg, 0.0, None)
        useful_probabilities[horizon] = fit_binary_probability(
            horizon_train, test, f"fantasy_useful_y{horizon}", model_name, feature_columns
        )
    return predictions, entry_probabilities, useful_probabilities, games_predictions, ppg_predictions


def output_meta(test: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "player_id", "athlete_name", "final_position", "class_season", "final_season",
        "first_college_season", "college_seasons", "college_teams", "match_method", "has_nfl_identity",
        "prospect_eligible", "current_prospect_eligible", "draft_eligible_by_college_timeline",
        "draft_eligibility_source", "experience_years", "experience_display_value", "role_archetype",
        "target_window_complete",
    ]
    optional = [
        "height_in", "weight_lbs", "age_at_final", "roster_experience_years_final",
        "role_support_n", "role_shrink_factor", "history_shrink_factor", "position_shrink_factor",
        "role_ood_flag", "shallow_history_flag",
        "profile_cluster_id", "profile_cluster", "profile_min_distance", "profile_support_n",
        "profile_outcome_n", "profile_3yr_mean", "profile_nfl_entry_y1", "profile_useful_y3",
        "profile_ood_flag",
        "final_college_fp_game_median_adj", "final_college_fp_game_p75_adj",
        "final_college_fp_game_max_adj", "final_college_fp_game_cv_adj",
        "final_college_fp_positive_game_rate_adj", "final_usage_10_plus_game_rate",
        "final_late_season_fp_change_adj", "final_late_season_usage_change",
    ]
    result = test[[column for column in columns if column in test.columns]].copy()
    for column in optional:
        if column in test.columns:
            result[column] = test.loc[result.index, column]
        elif column in {"role_ood_flag", "shallow_history_flag", "profile_ood_flag"}:
            result[column] = pd.Series(pd.NA, index=result.index, dtype="boolean")
        elif column == "profile_cluster":
            result[column] = pd.Series(pd.NA, index=result.index, dtype="string")
        else:
            result[column] = np.nan
    return result


def score_split_v4(
    train: pd.DataFrame,
    test: pd.DataFrame,
    prediction_set: str,
    held_out_class: int,
    train_classes: list[int],
    feature_map: dict[str, list[str]],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    output = output_meta(test)
    output["prediction_set"] = prediction_set
    output["held_out_class"] = held_out_class
    output["train_classes"] = ",".join(str(value) for value in train_classes)
    metrics: list[dict[str, object]] = []

    for position in POSITIONS:
        train_position = train[train["final_position"].eq(position)].copy()
        test_position = test[test["final_position"].eq(position)].copy()
        if len(train_position) < 30 or test_position.empty:
            continue
        train_position, test_position, profile_info = attach_profile_features(
            train_position, test_position, position
        )
        features = [
            column for column in (*feature_map[position], *profile_info["feature_columns"])
            if column in train_position.columns
        ]
        row_mask = output["final_position"].eq(position)
        for column in (
            "profile_cluster_id", "profile_cluster", "profile_min_distance", "profile_support_n",
            "profile_outcome_n", "profile_3yr_mean", "profile_nfl_entry_y1", "profile_useful_y3",
            "profile_ood_flag",
        ):
            if column in test_position.columns:
                output.loc[row_mask, column] = test_position[column].to_numpy()
        fitted = {
            model_name: fit_v4_hurdle(train_position, test_position, position, model_name, features)
            for model_name in MODEL_NAMES
        }
        for horizon in HORIZONS:
            train_horizon = train_position[train_position[f"horizon_complete_y{horizon}"]].copy()
            if len(train_horizon) < 30:
                train_horizon = train_position
            adjusted: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for model_name in MODEL_NAMES:
                predictions, probabilities, useful_probabilities, games_predictions, ppg_predictions = fitted[model_name]
                predicted, probability, useful_probability, support, shrink, role_ood = apply_role_support_shrinkage(
                    train_horizon, test_position, position, horizon,
                    predictions[horizon], probabilities[horizon], useful_probabilities[horizon],
                )
                predicted, probability, useful_probability, history_shrink, shallow_history = apply_experience_shrinkage(
                    train_horizon, test_position, horizon, predicted, probability, useful_probability,
                )
                predicted, probability, useful_probability, position_shrink = apply_position_shrinkage(
                    train_horizon, position, horizon, predicted, probability, useful_probability,
                )
                adjusted[model_name] = (predicted, probability, useful_probability)
                output.loc[row_mask, "role_archetype"] = test_position["role_archetype"].to_numpy()
                output.loc[row_mask, "role_support_n"] = support.to_numpy()
                output.loc[row_mask, "role_shrink_factor"] = shrink.to_numpy()
                output.loc[row_mask, "role_ood_flag"] = role_ood.to_numpy()
                output.loc[row_mask, "history_shrink_factor"] = history_shrink.to_numpy()
                output.loc[row_mask, "position_shrink_factor"] = position_shrink
                output.loc[row_mask, "shallow_history_flag"] = shallow_history.to_numpy()
                output.loc[row_mask, f"predicted_{model_name}_y{horizon}"] = predicted
                output.loc[row_mask, f"probability_{model_name}_entry_y{horizon}"] = probability
                output.loc[row_mask, f"probability_{model_name}_useful_y{horizon}"] = useful_probability
                output.loc[row_mask, f"predicted_{model_name}_games_y{horizon}"] = games_predictions[horizon]
                output.loc[row_mask, f"predicted_{model_name}_ppg_y{horizon}"] = ppg_predictions[horizon]
                complete_mask = test_position[f"horizon_complete_y{horizon}"].astype(bool).to_numpy()
                if complete_mask.any():
                    metric = evaluate_prediction(
                        test_position.loc[complete_mask], np.asarray(predicted)[complete_mask],
                        np.asarray(probability)[complete_mask], np.asarray(useful_probability)[complete_mask],
                        f"fantasy_points_full_ppr_y{horizon}", model_name, position, horizon, held_out_class,
                    )
                    metric["n_train"] = int(len(train_horizon))
                    metric["profile_cluster_count"] = int(profile_info["cluster_count"])
                    metrics.append(metric)

            ridge_pred, ridge_probability, ridge_useful = adjusted["ridge_hurdle"]
            hgb_pred, hgb_probability, hgb_useful = adjusted["hgb_hurdle"]
            ridge_weight, hgb_weight = MODEL_BLEND_WEIGHTS[position]
            # Fantasy points are heavy-tailed. An arithmetic blend lets a
            # single Ridge extrapolation overwhelm a conservative HGB fit;
            # blend in log space so both models have influence and extreme
            # disagreement is naturally compressed.
            raw_pred = np.expm1(
                ridge_weight * np.log1p(np.clip(ridge_pred, 0.0, None))
                + hgb_weight * np.log1p(np.clip(hgb_pred, 0.0, None))
            )
            raw_probability = ridge_weight * ridge_probability + hgb_weight * hgb_probability
            raw_useful = ridge_weight * ridge_useful + hgb_weight * hgb_useful
            penalty = DISAGREEMENT_PENALTIES[position]
            disagreement_ratio = np.abs(ridge_pred - hgb_pred).div(
                np.abs(ridge_pred) + np.abs(hgb_pred) + 1.0
            ) if isinstance(ridge_pred, pd.Series) else (
                np.abs(ridge_pred - hgb_pred)
                / (np.abs(ridge_pred) + np.abs(hgb_pred) + 1.0)
            )
            blend_pred = np.clip(raw_pred / (1.0 + penalty * disagreement_ratio), 0.0, None)
            blend_probability = np.clip(raw_probability - penalty * np.abs(ridge_probability - hgb_probability), 0.0, 1.0)
            blend_useful = np.clip(raw_useful - penalty * np.abs(ridge_useful - hgb_useful), 0.0, 1.0)
            output.loc[row_mask, f"predicted_blend_hurdle_y{horizon}"] = blend_pred
            output.loc[row_mask, f"probability_blend_hurdle_entry_y{horizon}"] = blend_probability
            output.loc[row_mask, f"probability_blend_hurdle_useful_y{horizon}"] = blend_useful
            complete_mask = test_position[f"horizon_complete_y{horizon}"].astype(bool).to_numpy()
            if complete_mask.any():
                metric = evaluate_prediction(
                    test_position.loc[complete_mask], np.asarray(blend_pred)[complete_mask],
                    np.asarray(blend_probability)[complete_mask], np.asarray(blend_useful)[complete_mask],
                    f"fantasy_points_full_ppr_y{horizon}", "blend_hurdle", position, horizon, held_out_class,
                )
                metric["n_train"] = int(len(train_horizon))
                metric["profile_cluster_count"] = int(profile_info["cluster_count"])
                metrics.append(metric)

    for model_name in (*MODEL_NAMES, "blend_hurdle"):
        total = [f"predicted_{model_name}_y{horizon}" for horizon in HORIZONS]
        output[f"predicted_{model_name}_3yr"] = output[total].sum(axis=1, min_count=1)
        output[f"fantasy_grade_{model_name}"] = (
            output.groupby("final_position")[f"predicted_{model_name}_3yr"].rank(pct=True) * 100.0
        ).round(1)
    output["prediction_disagreement_3yr"] = (
        output["predicted_ridge_hurdle_3yr"] - output["predicted_hgb_hurdle_3yr"]
    ).abs()
    output["primary_board_model"] = PRIMARY_BOARD_MODEL
    output["primary_board_score_3yr"] = output[f"predicted_{PRIMARY_BOARD_MODEL}_3yr"]
    output["prediction_disagreement_pct"] = output["prediction_disagreement_3yr"].div(
        output[f"predicted_{PRIMARY_BOARD_MODEL}_3yr"].abs() + 1.0
    ).fillna(0.0)
    return output, metrics


def assign_board_quality_v4(output: pd.DataFrame) -> pd.DataFrame:
    output = output.copy()
    disagreement = pd.to_numeric(output["prediction_disagreement_pct"], errors="coerce").fillna(np.inf)
    output["uncertainty_band"] = np.select(
        [disagreement.le(0.50), disagreement.le(1.00), disagreement.le(2.00)],
        ["Low", "Moderate", "High"],
        default="Very high",
    )
    primary_grade = pd.to_numeric(output["fantasy_grade_confidence_adjusted"], errors="coerce").fillna(0.0)
    ridge_grade = pd.to_numeric(output["fantasy_grade_ridge_hurdle"], errors="coerce").fillna(0.0)
    output["board_signal"] = np.select(
        [
            primary_grade.ge(75.0) & disagreement.le(0.75),
            ridge_grade.ge(85.0) & disagreement.gt(0.75),
            primary_grade.ge(65.0),
        ],
        ["High-confidence", "High-ceiling / volatile", "Strong primary"],
        default="Developing / watch",
    )
    output["board_eligible"] = (
        output["prediction_set"].eq("current_class")
        & output["current_prospect_eligible"].astype(bool)
        & output["fantasy_grade_confidence_adjusted"].ge(BOARD_GRADE_MIN)
    )
    output["board_tier"] = np.select(
        [output["fantasy_grade_confidence_adjusted"].ge(85.0), output["fantasy_grade_confidence_adjusted"].ge(75.0), output["fantasy_grade_confidence_adjusted"].ge(BOARD_GRADE_MIN)],
        ["Tier 1", "Tier 2", "Tier 3"],
        default="Monitor",
    )
    output["board_rank"] = np.nan
    board = output["board_eligible"]
    output.loc[board, "board_rank"] = output.loc[board].groupby("final_position")["predicted_confidence_adjusted_3yr"].rank(method="first", ascending=False)
    return output


def apply_confidence_adjustment(
    output: pd.DataFrame,
    base_model: str = PRIMARY_BOARD_MODEL,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Use the primary model for ranking and Ridge/HGB disagreement as uncertainty."""
    output = output.copy()
    base_column = f"predicted_{base_model}_3yr"
    if base_column not in output.columns:
        raise ValueError(f"Unknown confidence base model: {base_model}")
    penalties: dict[str, float] = {}
    historical = output[
        output["prediction_set"].eq("loso")
        & output["observed_full_ppr_3yr"].notna()
        & output[base_column].notna()
        & output["prediction_disagreement_3yr"].notna()
    ]
    for position in POSITIONS:
        subset = historical[historical["final_position"].eq(position)]
        best_penalty = 0.10
        best_score = -np.inf
        for penalty in np.arange(0.0, 0.31, 0.05):
            candidate = subset[base_column] - penalty * subset["prediction_disagreement_3yr"]
            fold_scores = []
            for _, fold in subset.assign(_score=candidate).groupby("held_out_class"):
                value = spearman(fold["observed_full_ppr_3yr"], fold["_score"])
                if value is not None:
                    fold_scores.append(value)
            score = float(np.mean(fold_scores)) if fold_scores else -np.inf
            if score > best_score:
                best_score = score
                best_penalty = float(penalty)
        penalties[position] = best_penalty

    output["confidence_penalty"] = output["final_position"].map(penalties).fillna(0.10)
    output["predicted_confidence_adjusted_3yr"] = np.clip(
        output[base_column]
        - output["confidence_penalty"] * output["prediction_disagreement_3yr"],
        0.0,
        None,
    )
    output["prediction_confidence_factor"] = output["predicted_confidence_adjusted_3yr"].div(
        output[base_column].replace(0, np.nan)
    ).clip(0.0, 1.0)
    output["fantasy_grade_confidence_adjusted"] = np.nan
    for position in POSITIONS:
        historical_reference = output[
            output["prediction_set"].eq("loso")
            & output["final_position"].eq(position)
            & output["predicted_confidence_adjusted_3yr"].notna()
        ]["predicted_confidence_adjusted_3yr"]
        current_mask = output["prediction_set"].eq("current_class") & output["final_position"].eq(position)
        output.loc[current_mask, "fantasy_grade_confidence_adjusted"] = empirical_percentile(
            output.loc[current_mask, "predicted_confidence_adjusted_3yr"].to_numpy(),
            historical_reference,
        )
    output["fantasy_grade_confidence_adjusted"] = output["fantasy_grade_confidence_adjusted"].round(1)
    return output, penalties


def prepare_frame(args: argparse.Namespace) -> pd.DataFrame:
    college = pd.read_parquet(args.college_path)
    linkage = pd.read_parquet(args.linkage_path)
    nfl_season = pd.read_parquet(args.nfl_season_path)
    features = aggregate_college(college)
    role = build_role_features(college).merge(build_team_context_features(college), on="player_id", how="left")
    trajectory = build_trajectory_features(college)
    game_distribution = build_game_distribution_features(college)
    roster = build_roster_features()
    targets = build_targets(linkage, nfl_season, args.outcome_min_season, args.outcome_max_season)
    frame = (
        features.merge(role, on="player_id", how="left")
        .merge(trajectory, on="player_id", how="left")
        .merge(game_distribution, on=["player_id", "final_season"], how="left")
        .merge(targets, on="player_id", how="left")
    )
    roster = roster[roster["final_season"].between(frame["first_college_season"].min(), frame["final_season"].max(), inclusive="both")]
    frame = frame.merge(roster, on=["player_id", "final_season"], how="left")
    # ESPN's biographical fields are sparse in some snapshots. Fill missing
    # physical/experience fields from the latest roster season observed no
    # later than the player's final college season, avoiding future leakage.
    lookup = frame[["player_id", "final_season"]].rename(columns={"final_season": "frame_final_season"}).merge(
        roster, on="player_id", how="left"
    )
    lookup = lookup[lookup["final_season"].le(lookup["frame_final_season"])]
    if not lookup.empty:
        fallback = (
            lookup.sort_values(["player_id", "frame_final_season", "final_season"])
            .groupby(["player_id", "frame_final_season"], as_index=False)
            .last()
        )
        fallback = fallback.rename(columns={
            "height_in": "height_in_fallback", "weight_lbs": "weight_lbs_fallback",
            "age_at_final": "age_at_final_fallback",
            "roster_experience_years_final": "roster_experience_years_final_fallback",
            "experience_display_value": "experience_display_value_fallback",
        })
        frame = frame.merge(fallback[[
            "player_id", "frame_final_season", "height_in_fallback", "weight_lbs_fallback",
            "age_at_final_fallback", "roster_experience_years_final_fallback", "experience_display_value_fallback",
        ]], left_on=["player_id", "final_season"], right_on=["player_id", "frame_final_season"], how="left")
        for column in ("height_in", "weight_lbs", "age_at_final", "roster_experience_years_final", "experience_display_value"):
            fallback_column = f"{column}_fallback"
            frame[column] = frame[column].fillna(frame[fallback_column])
            frame = frame.drop(columns=[fallback_column])
        frame = frame.drop(columns=["frame_final_season"])

    frame["has_nfl_identity"] = frame["has_nfl_identity"].where(frame["has_nfl_identity"].notna(), False).astype(bool)
    frame["match_method"] = frame["match_method"].fillna("unmatched")
    frame["rookie_season"] = pd.to_numeric(frame["rookie_season"], errors="coerce")
    frame["first_college_season"] = pd.to_numeric(frame["first_college_season"], errors="coerce")
    frame["experience_years"] = pd.to_numeric(frame["roster_experience_years_final"], errors="coerce")
    frame["experience_display_value"] = frame["experience_display_value"].fillna(pd.NA)
    frame = assign_role_archetype(frame)
    frame = mark_prospect_eligibility(frame)

    expected_draft_year = args.score_class + 1
    frame["draft_eligible_by_college_timeline"] = (
        frame["college_seasons"].ge(3) | frame["first_college_season"].le(args.score_class - 2)
    )
    frame["draft_eligibility_source"] = np.select(
        [
            frame["draft_year"].eq(expected_draft_year),
            frame["experience_years"].ge(args.min_current_experience_years),
            frame["draft_eligible_by_college_timeline"],
        ],
        ["draft_record", "roster_experience", "college_timeline"],
        default="not_eligible",
    )
    frame["current_prospect_eligible"] = (
        frame["class_season"].eq(args.score_class)
        & frame["prospect_eligible"]
        & (
            frame["experience_years"].ge(args.min_current_experience_years)
            | frame["draft_year"].eq(expected_draft_year)
            | frame["draft_eligible_by_college_timeline"]
        )
    )

    frame["target_window_complete"] = (
        frame["rookie_season"].isna()
        | frame["rookie_season"].between(args.outcome_min_season, args.outcome_max_season - 2)
    )
    for horizon in HORIZONS:
        frame[f"horizon_complete_y{horizon}"] = (
            frame["rookie_season"].isna()
            | (frame["rookie_season"] + horizon - 1).le(args.outcome_max_season)
        )
        points = pd.to_numeric(frame[f"fantasy_points_full_ppr_y{horizon}"], errors="coerce").fillna(0.0).clip(lower=0)
        games = pd.to_numeric(frame[f"games_played_est_y{horizon}"], errors="coerce").fillna(0.0)
        frame[f"nfl_entry_y{horizon}"] = games.gt(0)
        frame[f"fantasy_positive_y{horizon}"] = points.gt(0)
        frame[f"fantasy_useful_y{horizon}"] = points.ge(frame["final_position"].map(USEFUL_THRESHOLDS).fillna(np.inf))
        frame[f"fantasy_points_full_ppr_per_game_y{horizon}"] = points.div(games.replace(0, np.nan)).fillna(0.0)
        for column in ("nfl_opportunity_count", "pass_attempts", "rush_attempts", "targets"):
            target = f"{column}_y{horizon}"
            if target not in frame:
                frame[target] = 0.0
            frame[target] = pd.to_numeric(frame[target], errors="coerce").fillna(0.0)
    frame["model_training_row"] = (
        frame["class_season"].between(args.train_min_class, args.train_max_class)
        & frame["final_position"].isin(POSITIONS)
        & frame["prospect_eligible"]
        & frame["horizon_complete_y3"]
    )
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--college-path", type=Path, default=ROOT / "data/player_2014_2026/player_season_adjusted.parquet")
    parser.add_argument("--linkage-path", type=Path, default=DEFAULT_LINKAGE_PATH)
    parser.add_argument("--nfl-season-path", type=Path, default=DEFAULT_NFL_SEASON_PATH)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/fantasy_model_2026")
    parser.add_argument("--train-min-class", type=int, default=2014)
    parser.add_argument(
        "--train-max-class", type=int, default=None,
        help="Latest class to include; defaults to the latest class with at least Year 1 outcomes observed.",
    )
    parser.add_argument("--score-class", type=int, default=2026)
    parser.add_argument("--outcome-min-season", type=int, default=2014)
    parser.add_argument("--outcome-max-season", type=int, default=2025)
    parser.add_argument("--min-current-experience-years", type=float, default=3.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_max_class is None:
        args.train_max_class = min(args.score_class - 1, args.outcome_max_season - 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = prepare_frame(args)
    feature_map = {
        position: [column for column in dict.fromkeys(POSITION_FEATURES[position]) if column in frame.columns]
        for position in POSITIONS
    }

    predictions: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []
    validation_classes = list(range(args.train_min_class + 1, args.train_max_class + 1))
    for held_out_class in validation_classes:
        train_classes = list(range(args.train_min_class, held_out_class))
        train = frame[
            frame["class_season"].isin(train_classes)
            & frame["prospect_eligible"]
            & frame["final_position"].isin(POSITIONS)
        ].copy()
        test = frame[
            frame["class_season"].eq(held_out_class)
            & frame["prospect_eligible"]
            & frame["final_position"].isin(POSITIONS)
        ].copy()
        if train.empty or test.empty:
            continue
        prediction, fold_metrics = score_split_v4(train, test, "loso", held_out_class, train_classes, feature_map)
        predictions.append(prediction)
        metrics.extend(fold_metrics)

    current_train = frame[
        frame["class_season"].between(args.train_min_class, args.train_max_class)
        & frame["prospect_eligible"]
        & frame["final_position"].isin(POSITIONS)
    ].copy()
    current_test = frame[
        frame["class_season"].eq(args.score_class)
        & frame["prospect_eligible"]
        & frame["final_position"].isin(POSITIONS)
    ].copy()
    current_prediction, _ = score_split_v4(
        current_train, current_test, "current_class", args.score_class,
        sorted(current_train["class_season"].unique().tolist()), feature_map,
    )
    predictions.append(current_prediction)
    output = pd.concat(predictions, ignore_index=True)
    output, calibration_rows = add_historical_calibration(
        output, frame, base_model=PRIMARY_BOARD_MODEL
    )
    output, confidence_penalties = apply_confidence_adjustment(
        output, base_model=PRIMARY_BOARD_MODEL
    )
    output = assign_board_quality_v4(output)
    output = output.sort_values(
        ["prediction_set", "class_season", "final_position", f"predicted_{PRIMARY_BOARD_MODEL}_3yr"],
        ascending=[True, True, True, False],
    )

    output.to_parquet(args.output_dir / "fantasy_v4_predictions.parquet", index=False, compression="zstd")
    outcome_columns = [
        "player_id", "athlete_name", "final_position", "class_season", "final_season", "first_college_season",
        "college_seasons", "college_teams", "match_method", "has_nfl_identity", "prospect_eligible",
        "current_prospect_eligible", "draft_eligible_by_college_timeline", "draft_eligibility_source",
        "experience_years", "experience_display_value", "role_archetype", "target_window_complete", "model_training_row",
    ]
    outcome_columns += [column for column in POSITION_FEATURES["WR"] + CAREER_FEATURES if column in frame.columns and column not in outcome_columns]
    for horizon in HORIZONS:
        outcome_columns += [
            f"fantasy_points_full_ppr_y{horizon}", f"games_played_est_y{horizon}", f"nfl_entry_y{horizon}",
            f"fantasy_useful_y{horizon}", f"fantasy_points_full_ppr_per_game_y{horizon}",
            f"nfl_opportunity_count_y{horizon}", f"pass_attempts_y{horizon}", f"rush_attempts_y{horizon}", f"targets_y{horizon}",
        ]
    frame[frame["prospect_eligible"]][list(dict.fromkeys(outcome_columns))].to_parquet(
        args.output_dir / "fantasy_v4_outcome_targets.parquet", index=False, compression="zstd"
    )

    current_board = output[output["board_eligible"]].copy()
    board_columns = [column for column in [
        "player_id", "athlete_name", "final_position", "class_season", "final_season", "first_college_season",
        "college_seasons", "college_teams", "experience_display_value", "experience_years",
        "current_prospect_eligible", "draft_eligible_by_college_timeline", "draft_eligibility_source",
        "board_eligible", "board_rank", "board_tier", "role_archetype", "role_support_n", "role_shrink_factor",
        "role_ood_flag", "history_shrink_factor", "shallow_history_flag", "position_shrink_factor",
        "profile_cluster_id", "profile_cluster", "profile_min_distance", "profile_support_n",
        "profile_outcome_n", "profile_3yr_mean", "profile_nfl_entry_y1", "profile_useful_y3", "profile_ood_flag",
        "predicted_ridge_hurdle_3yr", "predicted_hgb_hurdle_3yr", "predicted_blend_hurdle_3yr",
        "primary_board_model", "primary_board_score_3yr",
        "board_signal", "uncertainty_band",
        "predicted_calibrated_hurdle_3yr", "predicted_confidence_adjusted_3yr", "confidence_penalty",
        "fantasy_grade_absolute", "fantasy_grade_confidence_adjusted", "fantasy_grade_outcome_reference",
        "probability_ridge_hurdle_entry_y1", "probability_hgb_hurdle_entry_y1", "probability_blend_hurdle_entry_y1",
        "prediction_disagreement_3yr", "prediction_disagreement_pct", "fantasy_grade_ridge_hurdle",
        "fantasy_grade_hgb_hurdle", "fantasy_grade_blend_hurdle", "has_nfl_identity", "height_in", "weight_lbs", "age_at_final",
        "final_college_fp_game_median_adj", "final_college_fp_game_p75_adj",
        "final_college_fp_game_max_adj", "final_college_fp_game_cv_adj",
        "final_college_fp_positive_game_rate_adj", "final_usage_10_plus_game_rate",
        "final_late_season_fp_change_adj", "final_late_season_usage_change",
    ] if column in current_board.columns]
    current_board.sort_values(["final_position", "board_tier", "board_rank"], ascending=[True, True, True])[board_columns].to_csv(
        args.output_dir / f"fantasy_v4_{args.score_class}_board.csv", index=False
    )

    metrics_frame = pd.DataFrame(metrics)
    summary = (
        metrics_frame.groupby(["model", "position", "horizon"])[
            ["spearman", "mae", "mae_mean_baseline", "top_decile_overlap", "entry_brier", "useful_brier"]
        ].mean(numeric_only=True).reset_index().round(4).to_dict(orient="records")
        if not metrics_frame.empty else []
    )
    payload = {
        "model_version": MODEL_VERSION,
        "validation_protocol": "walk_forward",
        "training_classes": [args.train_min_class, args.train_max_class],
        "score_class": args.score_class,
        "primary_board_model": PRIMARY_BOARD_MODEL,
        "candidate_rows": int(frame["prospect_eligible"].sum()),
        "training_rows": int(frame["model_training_row"].sum()),
        "historical_prediction_rows": int((output["prediction_set"] == "loso").sum()),
        "current_prediction_rows": int((output["prediction_set"] == "current_class").sum()),
        "current_board_rows": int(len(current_board)),
        "current_board_rows_by_position": current_board["final_position"].value_counts().to_dict(),
        "board_grade_min": BOARD_GRADE_MIN,
        "profile_model": "position_specific_kmeans_on_pre_draft_body_role_usage_efficiency_features",
        "profile_cluster_counts": PROFILE_CLUSTER_COUNTS,
        "profile_feature_contract": PROFILE_FEATURES,
        "calibration": calibration_rows,
        "confidence_penalties": confidence_penalties,
        "model_blend_weights": MODEL_BLEND_WEIGHTS,
        "disagreement_penalties": DISAGREEMENT_PENALTIES,
        "useful_thresholds_full_ppr": USEFUL_THRESHOLDS,
        "metrics": metrics,
        "summary": summary,
    }
    (args.output_dir / "fantasy_v4_metrics.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps({
        "predictions": str(args.output_dir / "fantasy_v4_predictions.parquet"),
        "board": str(args.output_dir / f"fantasy_v4_{args.score_class}_board.csv"),
        "candidate_rows": int(frame["prospect_eligible"].sum()),
        "training_rows": int(frame["model_training_row"].sum()),
        "historical_prediction_rows": int((output["prediction_set"] == "loso").sum()),
        "current_prediction_rows": int((output["prediction_set"] == "current_class").sum()),
        "current_board_rows": int(len(current_board)),
    }, indent=2))


if __name__ == "__main__":
    main()
