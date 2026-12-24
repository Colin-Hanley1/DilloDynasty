#!/usr/bin/env python3
"""Build year-specific fantasy targets and compare LOSO hurdle baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from build_fantasy_production_model import (
    DEFAULT_COLLEGE_PATH,
    DEFAULT_LINKAGE_PATH,
    DEFAULT_NFL_SEASON_PATH,
    DEFAULT_OUTPUT_DIR,
    FEATURE_COLUMNS,
    POSITIONS,
    SCORING_FORMATS,
    aggregate_college,
    build_targets,
    mark_prospect_eligibility,
)


HORIZONS = (1, 2, 3)
MODEL_NAMES = ("ridge_hurdle", "hgb_hurdle")
USEFUL_THRESHOLDS = {"QB": 150.0, "RB": 100.0, "WR": 100.0, "TE": 75.0}
ROLE_STAT_FIELDS = (
    "pass_attempts", "rush_attempts", "targets", "receptions",
    "pass_yards", "rush_yards", "receiving_yards",
)
COMMON_MODEL_FEATURES = [
    "college_seasons", "college_teams", "college_games_total", "college_games_per_season",
    "final_season", "final_games", "final_teams", "final_games_per_team",
    "career_college_fp_full_ppr_per_game", "final_college_fp_full_ppr_per_game",
    "final_fp_full_ppr_per_game_change", "final_opponent_fpi_mean",
    "final_opponent_def_efficiency_mean", "final_strength_coverage",
    "final_adjustment_no_strength_rate",
]
ROLE_MODEL_FEATURES = [
    "final_pass_attempt_share", "final_rush_attempt_share", "final_target_share",
    "final_reception_share", "final_receiving_yard_share", "final_rush_yard_share",
    "final_team_opportunity_share", "final_rush_role_share", "final_receive_role_share",
]
POSITION_MODEL_FEATURES = {
    "QB": COMMON_MODEL_FEATURES + ROLE_MODEL_FEATURES + [
        "final_pass_attempts", "final_pass_yards", "final_pass_touchdowns", "final_interceptions",
        "final_pass_yards_per_attempt_adj", "final_pass_epa_per_attempt_adj", "final_completion_rate",
        "final_rush_attempts", "final_rush_yards", "final_rush_touchdowns",
        "final_rush_yards_per_carry_adj", "final_rush_epa_per_carry_adj",
    ],
    "RB": COMMON_MODEL_FEATURES + ROLE_MODEL_FEATURES + [
        "final_rush_attempts", "final_rush_yards", "final_rush_touchdowns",
        "final_rush_yards_per_carry_adj", "final_rush_epa_per_carry_adj",
        "final_targets", "final_receptions", "final_receiving_yards", "final_receiving_touchdowns",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj", "final_catch_rate",
    ],
    "WR": COMMON_MODEL_FEATURES + ROLE_MODEL_FEATURES + [
        "final_targets", "final_receptions", "final_receiving_yards", "final_receiving_touchdowns",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj", "final_catch_rate",
    ],
    "TE": COMMON_MODEL_FEATURES + ROLE_MODEL_FEATURES + [
        "final_targets", "final_receptions", "final_receiving_yards", "final_receiving_touchdowns",
        "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj", "final_catch_rate",
        "final_targets_per_game", "final_receptions_per_game", "final_receiving_yards_per_game",
        "final_receiving_touchdowns_per_game", "final_college_fp_full_ppr_per_game",
    ],
}
MODEL_FEATURE_COLUMNS = sorted({column for columns in POSITION_MODEL_FEATURES.values() for column in columns})
SHRINKAGE_PRIOR_STRENGTH = 40.0
ROLE_SUPPORT_PRIOR_STRENGTH = 20.0
EXPERIENCE_SHRINK_FACTORS = {1: 0.35, 2: 0.70, 3: 0.90}
POSITION_PRIOR_STRENGTH = {"TE": 80.0}
MODEL_BLEND_WEIGHTS = {
    "QB": (0.50, 0.50),
    "RB": (0.50, 0.50),
    "WR": (0.50, 0.50),
    # Historical TE LOSO performance favors HGB, while retaining a Ridge
    # contribution prevents a single tree fit from defining the board.
    "TE": (0.40, 0.60),
}
DISAGREEMENT_PENALTIES = {
    "QB": 0.10,
    "RB": 0.10,
    "WR": 0.10,
    # TE has the smallest outcome sample and the largest model instability.
    "TE": 0.30,
}
ABSOLUTE_GRADE_BOARD_MIN = 50.0


def build_role_features(college: pd.DataFrame) -> pd.DataFrame:
    """Build player/team-relative usage features without using NFL information."""
    frame = college.copy()
    frame["player_id"] = frame["player_id"].astype("string").str.replace(r"\.0$", "", regex=True)
    for field in ROLE_STAT_FIELDS:
        frame[field] = pd.to_numeric(frame[field], errors="coerce").fillna(0.0)

    player_team = frame.groupby(["player_id", "season", "team_id"], as_index=False)[list(ROLE_STAT_FIELDS)].sum()
    team = frame.groupby(["season", "team_id"], as_index=False)[list(ROLE_STAT_FIELDS)].sum()
    team = team.rename(columns={field: f"team_{field}" for field in ROLE_STAT_FIELDS})
    player_team = player_team.merge(team, on=["season", "team_id"], how="left")
    for field in ROLE_STAT_FIELDS:
        player_team[f"{field}_share"] = player_team[field].div(
            player_team[f"team_{field}"].replace(0, np.nan)
        )
    player_team["player_opportunity"] = (
        player_team["pass_attempts"] + player_team["rush_attempts"] + player_team["targets"]
    )
    player_team["team_opportunity"] = (
        player_team["team_pass_attempts"]
        + player_team["team_rush_attempts"]
        + player_team["team_targets"]
    )
    player_team["team_opportunity_share"] = player_team["player_opportunity"].div(
        player_team["team_opportunity"].replace(0, np.nan)
    )
    player_team["rush_role_share"] = player_team["rush_attempts"].div(
        (player_team["rush_attempts"] + player_team["targets"]).replace(0, np.nan)
    )
    player_team["receive_role_share"] = player_team["targets"].div(
        (player_team["rush_attempts"] + player_team["targets"]).replace(0, np.nan)
    )

    records = []
    share_columns = [
        ("pass_attempt_share", "pass_attempts_share"),
        ("rush_attempt_share", "rush_attempts_share"),
        ("target_share", "targets_share"),
        ("reception_share", "receptions_share"),
        ("receiving_yard_share", "receiving_yards_share"),
        ("rush_yard_share", "rush_yards_share"),
        ("team_opportunity_share", "team_opportunity_share"),
        ("rush_role_share", "rush_role_share"),
        ("receive_role_share", "receive_role_share"),
    ]
    for player_id, rows in player_team.groupby("player_id", sort=False):
        final_season = rows["season"].max()
        rows = rows[rows["season"].eq(final_season)].copy()
        weights = rows["player_opportunity"].clip(lower=1.0)
        record = {"player_id": player_id}
        for output_name, column in share_columns:
            values = pd.to_numeric(rows[column], errors="coerce")
            valid = values.notna()
            record[f"final_{output_name}"] = float(
                np.average(values[valid], weights=weights[valid]) if valid.any() else np.nan
            )
        records.append(record)
    return pd.DataFrame(records)


def assign_role_archetype(frame: pd.DataFrame) -> pd.DataFrame:
    """Label rare cross-position usage patterns for support-aware shrinkage."""
    frame = frame.copy()
    frame["role_archetype"] = "position_standard"
    hybrid = (
        frame["final_position"].isin(["WR", "TE"])
        & frame["final_rush_role_share"].ge(0.25)
    )
    frame.loc[hybrid, "role_archetype"] = "hybrid_skill"
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--college-path", type=Path, default=DEFAULT_COLLEGE_PATH)
    parser.add_argument("--linkage-path", type=Path, default=DEFAULT_LINKAGE_PATH)
    parser.add_argument("--nfl-season-path", type=Path, default=DEFAULT_NFL_SEASON_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-min-class", type=int, default=2017)
    parser.add_argument("--train-max-class", type=int, default=2022)
    parser.add_argument("--score-class", type=int, default=2025)
    parser.add_argument("--outcome-min-season", type=int, default=2018)
    parser.add_argument("--outcome-max-season", type=int, default=2025)
    parser.add_argument("--current-roster-path", type=Path, default=None)
    parser.add_argument(
        "--min-current-experience-years", type=float, default=3.0,
        help="Roster-experience fallback for current-board eligibility; college timeline eligibility is also checked.",
    )
    return parser.parse_args()


def prepare_frame(args: argparse.Namespace) -> pd.DataFrame:
    college = pd.read_parquet(args.college_path)
    linkage = pd.read_parquet(args.linkage_path)
    nfl_season = pd.read_parquet(args.nfl_season_path)
    features = aggregate_college(college)
    role_features = build_role_features(college)
    targets = build_targets(linkage, nfl_season, args.outcome_min_season, args.outcome_max_season)
    frame = features.merge(role_features, on="player_id", how="left").merge(targets, on="player_id", how="left")
    for score in SCORING_FORMATS:
        for horizon in HORIZONS:
            column = f"fantasy_points_{score}_y{horizon}"
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    for horizon in HORIZONS:
        for column in ("games_played_est", "offensive_opportunity"):
            target_column = f"{column}_y{horizon}"
            frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce").fillna(0.0)
    frame["has_nfl_identity"] = frame["has_nfl_identity"].where(frame["has_nfl_identity"].notna(), False).astype(bool)
    frame["match_method"] = frame["match_method"].fillna("unmatched")
    frame["rookie_season"] = pd.to_numeric(frame["rookie_season"], errors="coerce")
    frame["first_college_season"] = pd.to_numeric(frame["first_college_season"], errors="coerce")
    frame = assign_role_archetype(frame)
    frame = mark_prospect_eligibility(frame)
    roster_path = args.current_roster_path or (
        Path(__file__).resolve().parents[1] / f"data/source/espn_cfb_{args.score_class}/rosters.parquet"
    )
    frame["experience_years"] = np.nan
    frame["experience_display_value"] = pd.NA
    if roster_path.exists():
        roster = pd.read_parquet(
            roster_path,
            columns=["athlete_id", "experience_years", "experience_display_value"],
        ).copy()
        roster["player_id"] = roster["athlete_id"].astype("string").str.replace(r"\.0$", "", regex=True)
        roster["experience_years"] = pd.to_numeric(roster["experience_years"], errors="coerce")
        roster = roster[["player_id", "experience_years", "experience_display_value"]].drop_duplicates("player_id")
        frame = frame.drop(columns=["experience_years", "experience_display_value"], errors="ignore").merge(
            roster, on="player_id", how="left"
        )
    expected_draft_year = args.score_class + 1
    frame["draft_eligible_by_college_timeline"] = (
        frame["college_seasons"].ge(3)
        | frame["first_college_season"].le(args.score_class - 2)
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
    frame["model_training_row"] = (
        frame["class_season"].between(args.train_min_class, args.train_max_class)
        & frame["final_position"].isin(POSITIONS)
        & frame["prospect_eligible"]
        & frame["target_window_complete"]
    )
    for horizon in HORIZONS:
        points = frame[f"fantasy_points_full_ppr_y{horizon}"].clip(lower=0)
        games = frame[f"games_played_est_y{horizon}"]
        frame[f"nfl_entry_y{horizon}"] = games.gt(0)
        frame[f"fantasy_positive_y{horizon}"] = points.gt(0)
        frame[f"fantasy_useful_y{horizon}"] = points.ge(
            frame["final_position"].map(USEFUL_THRESHOLDS).fillna(np.inf)
        )
        frame[f"fantasy_points_full_ppr_per_game_y{horizon}"] = points.div(games.replace(0, np.nan)).fillna(0.0)
    return frame


def make_ridge_classifier() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=0.25, max_iter=2000)),
    ])


def make_ridge_regressor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ])


def make_hgb_classifier() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.05, max_leaf_nodes=8,
            l2_regularization=5.0, random_state=7,
        )),
    ])


def make_hgb_regressor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=120, learning_rate=0.05, max_leaf_nodes=8,
            l2_regularization=5.0, random_state=7,
        )),
    ])


def make_models(model_name: str) -> tuple[Pipeline, Pipeline]:
    if model_name == "ridge_hurdle":
        return make_ridge_classifier(), make_ridge_regressor()
    return make_hgb_classifier(), make_hgb_regressor()


def fit_binary_probability(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str,
    model_name: str,
    feature_columns: list[str],
    train_mask: pd.Series | None = None,
) -> np.ndarray:
    subset = train if train_mask is None else train.loc[train_mask]
    positive = subset[target_column].fillna(False).astype(bool)
    classifier, _ = make_models(model_name)
    if positive.nunique() == 2 and positive.sum() >= 8 and (~positive).sum() >= 8:
        classifier.fit(subset[feature_columns], positive.astype(int))
        return classifier.predict_proba(test[feature_columns])[:, 1]
    return np.repeat(float(positive.mean()) if len(positive) else 0.0, len(test))


def fit_conditional_production(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str,
    model_name: str,
    feature_columns: list[str],
) -> np.ndarray:
    target = pd.to_numeric(train[target_column], errors="coerce").fillna(0.0).clip(lower=0)
    positive = target.gt(0)
    positive_train = train.loc[positive]
    positive_target = target.loc[positive]
    if not len(positive_target):
        return np.zeros(len(test))

    prior_log = float(np.log1p(positive_target).mean())
    if len(positive_train) < 20:
        conditional_log = np.repeat(prior_log, len(test))
    else:
        _, regressor = make_models(model_name)
        regressor.fit(positive_train[feature_columns], np.log1p(positive_target))
        model_log = regressor.predict(test[feature_columns])
        shrink = len(positive_train) / (len(positive_train) + SHRINKAGE_PRIOR_STRENGTH)
        conditional_log = shrink * model_log + (1.0 - shrink) * prior_log

    cap = max(float(positive_target.quantile(0.99) * 1.05), 1.0)
    return np.clip(np.expm1(np.clip(conditional_log, 0.0, np.log1p(cap))), 0.0, cap)


def fit_hurdle(
    train: pd.DataFrame,
    test: pd.DataFrame,
    position: str,
    model_name: str,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Fit sequential entry, conditional production, and useful-player models."""
    feature_columns = POSITION_MODEL_FEATURES[position]
    predictions: dict[int, np.ndarray] = {}
    entry_probabilities: dict[int, np.ndarray] = {}
    useful_probabilities: dict[int, np.ndarray] = {}
    cumulative_entry = np.ones(len(test))

    for horizon in HORIZONS:
        parent_mask = None if horizon == 1 else train[f"nfl_entry_y{horizon - 1}"].astype(bool)
        conditional_entry = fit_binary_probability(
            train, test, f"nfl_entry_y{horizon}", model_name, feature_columns, parent_mask
        )
        cumulative_entry = cumulative_entry * conditional_entry
        entry_probabilities[horizon] = cumulative_entry.copy()
        conditional_production = fit_conditional_production(
            train, test, f"fantasy_points_full_ppr_y{horizon}", model_name, feature_columns
        )
        predictions[horizon] = np.clip(cumulative_entry * conditional_production, 0.0, None)
        useful_probabilities[horizon] = fit_binary_probability(
            train, test, f"fantasy_useful_y{horizon}", model_name, feature_columns
        )
    return predictions, entry_probabilities, useful_probabilities


def apply_role_support_shrinkage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    position: str,
    horizon: int,
    predicted: np.ndarray,
    entry_probability: np.ndarray,
    useful_probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, pd.Series, pd.Series]:
    """Shrink predictions for role groups with little historical support."""
    role_counts = train["role_archetype"].value_counts()
    support = test["role_archetype"].map(role_counts).fillna(0).astype(float)
    shrink = support.div(support + ROLE_SUPPORT_PRIOR_STRENGTH)
    role_ood = support.lt(ROLE_SUPPORT_PRIOR_STRENGTH)

    target = pd.to_numeric(train[f"fantasy_points_full_ppr_y{horizon}"], errors="coerce").fillna(0.0)
    entry = train[f"nfl_entry_y{horizon}"].astype(float)
    useful = train[f"fantasy_useful_y{horizon}"].astype(float)
    prior_points = float(target.mean())
    prior_entry = float(entry.mean())
    prior_useful = float(useful.mean())
    adjusted_prediction = prior_points + shrink.to_numpy() * (predicted - prior_points)
    adjusted_entry = prior_entry + shrink.to_numpy() * (entry_probability - prior_entry)
    adjusted_useful = prior_useful + shrink.to_numpy() * (useful_probability - prior_useful)
    return (
        np.clip(adjusted_prediction, 0.0, None),
        np.clip(adjusted_entry, 0.0, 1.0),
        np.clip(adjusted_useful, 0.0, 1.0),
        support,
        shrink,
        role_ood,
    )


def apply_experience_shrinkage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    predicted: np.ndarray,
    entry_probability: np.ndarray,
    useful_probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """Pull shallow college samples toward their experience-group prior."""
    seasons = pd.to_numeric(test["college_seasons"], errors="coerce").fillna(1).clip(lower=1).astype(int)
    train_seasons = pd.to_numeric(train["college_seasons"], errors="coerce").fillna(1).clip(lower=1).astype(int)
    factor = seasons.map(lambda value: EXPERIENCE_SHRINK_FACTORS.get(value, 0.97)).astype(float)
    target = pd.to_numeric(train[f"fantasy_points_full_ppr_y{horizon}"], errors="coerce").fillna(0.0)
    entry = train[f"nfl_entry_y{horizon}"].astype(float)
    useful = train[f"fantasy_useful_y{horizon}"].astype(float)
    overall_points = float(target.mean())
    overall_entry = float(entry.mean())
    overall_useful = float(useful.mean())
    point_priors = target.groupby(train_seasons).mean()
    entry_priors = entry.groupby(train_seasons).mean()
    useful_priors = useful.groupby(train_seasons).mean()
    prior_points = seasons.map(point_priors).fillna(overall_points).to_numpy()
    prior_entry = seasons.map(entry_priors).fillna(overall_entry).to_numpy()
    prior_useful = seasons.map(useful_priors).fillna(overall_useful).to_numpy()
    adjusted_prediction = prior_points + factor.to_numpy() * (predicted - prior_points)
    adjusted_entry = prior_entry + factor.to_numpy() * (entry_probability - prior_entry)
    adjusted_useful = prior_useful + factor.to_numpy() * (useful_probability - prior_useful)
    return (
        np.clip(adjusted_prediction, 0.0, None),
        np.clip(adjusted_entry, 0.0, 1.0),
        np.clip(adjusted_useful, 0.0, 1.0),
        factor,
        seasons.eq(1),
    )


def apply_position_shrinkage(
    train: pd.DataFrame,
    position: str,
    horizon: int,
    predicted: np.ndarray,
    entry_probability: np.ndarray,
    useful_probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Apply a stronger sample-size prior to the small TE outcome sample."""
    prior_strength = POSITION_PRIOR_STRENGTH.get(position)
    if prior_strength is None:
        return predicted, entry_probability, useful_probability, 1.0

    target = pd.to_numeric(train[f"fantasy_points_full_ppr_y{horizon}"], errors="coerce").fillna(0.0)
    entry = train[f"nfl_entry_y{horizon}"].astype(float)
    useful = train[f"fantasy_useful_y{horizon}"].astype(float)
    factor = len(train) / (len(train) + prior_strength)
    adjusted_prediction = target.mean() + factor * (predicted - target.mean())
    adjusted_entry = entry.mean() + factor * (entry_probability - entry.mean())
    adjusted_useful = useful.mean() + factor * (useful_probability - useful.mean())
    return (
        np.clip(adjusted_prediction, 0.0, None),
        np.clip(adjusted_entry, 0.0, 1.0),
        np.clip(adjusted_useful, 0.0, 1.0),
        float(factor),
    )


def spearman(actual: pd.Series, predicted: pd.Series) -> float | None:
    if actual.nunique(dropna=True) <= 1 or predicted.nunique(dropna=True) <= 1:
        return None
    value = actual.corr(predicted, method="spearman")
    return None if pd.isna(value) else float(value)


def top_overlap(actual: pd.Series, predicted: pd.Series) -> float | None:
    if len(actual) < 10 or actual.nunique() <= 1:
        return None
    k = max(5, int(np.ceil(len(actual) * 0.10)))
    return float(len(set(actual.nlargest(k).index) & set(predicted.nlargest(k).index)) / k)


def evaluate_prediction(
    test: pd.DataFrame,
    predicted: np.ndarray,
    probability: np.ndarray,
    useful_probability: np.ndarray,
    target_column: str,
    model_name: str,
    position: str,
    horizon: int,
    held_out_class: int,
) -> dict[str, object]:
    actual = pd.to_numeric(test[target_column], errors="coerce").fillna(0.0).clip(lower=0)
    prediction = pd.Series(predicted, index=test.index)
    probability_series = pd.Series(probability, index=test.index)
    baseline = float(actual.mean())
    return {
        "model": model_name,
        "position": position,
        "horizon": horizon,
        "held_out_class": held_out_class,
        "n_train": None,
        "n_test": int(len(test)),
        "spearman": spearman(actual, prediction),
        "mae": float(np.mean(np.abs(actual.to_numpy() - predicted))),
        "mae_mean_baseline": float(np.mean(np.abs(actual.to_numpy() - baseline))),
        "top_decile_overlap": top_overlap(actual, prediction),
        "entry_brier": float(np.mean((probability_series.to_numpy() - actual.gt(0).astype(float).to_numpy()) ** 2)),
        "useful_brier": float(np.mean(
            (useful_probability - test[f"fantasy_useful_y{horizon}"].astype(float).to_numpy()) ** 2
        )),
        "actual_positive_rate": float(actual.gt(0).mean()),
        "predicted_positive_rate": float(probability.mean()),
        "actual_useful_rate": float(test[f"fantasy_useful_y{horizon}"].mean()),
        "predicted_useful_rate": float(useful_probability.mean()),
    }


def score_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    prediction_set: str,
    held_out_class: int,
    train_classes: list[int],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    meta = [
        "player_id", "athlete_name", "final_position", "class_season", "final_season",
        "first_college_season", "college_seasons", "college_teams", "match_method", "has_nfl_identity",
        "prospect_eligible", "current_prospect_eligible", "draft_eligible_by_college_timeline",
        "draft_eligibility_source", "experience_years",
        "experience_display_value", "role_archetype", "target_window_complete",
    ]
    output = test[meta].copy()
    output["prediction_set"] = prediction_set
    output["held_out_class"] = held_out_class
    output["train_classes"] = ",".join(str(value) for value in train_classes)
    for column in ("role_support_n", "role_shrink_factor", "history_shrink_factor", "position_shrink_factor"):
        output[column] = np.nan
    for column in ("role_ood_flag", "shallow_history_flag"):
        output[column] = pd.Series(pd.NA, index=output.index, dtype="boolean")
    metrics: list[dict[str, object]] = []

    for position in POSITIONS:
        train_position = train[train["final_position"].eq(position)]
        test_position = test[test["final_position"].eq(position)]
        if len(train_position) < 30 or test_position.empty:
            continue
        row_mask = output["final_position"].eq(position)
        fitted_results = {
            model_name: fit_hurdle(train_position, test_position, position, model_name)
            for model_name in MODEL_NAMES
        }
        for horizon in HORIZONS:
            target_column = f"fantasy_points_full_ppr_y{horizon}"
            adjusted_results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for model_name in MODEL_NAMES:
                predictions, probabilities, useful_probabilities = fitted_results[model_name]
                predicted, probability, useful_probability, support, shrink, role_ood = apply_role_support_shrinkage(
                    train_position,
                    test_position,
                    position,
                    horizon,
                    predictions[horizon],
                    probabilities[horizon],
                    useful_probabilities[horizon],
                )
                predicted, probability, useful_probability, history_shrink, shallow_history = apply_experience_shrinkage(
                    train_position,
                    test_position,
                    horizon,
                    predicted,
                    probability,
                    useful_probability,
                )
                predicted, probability, useful_probability, position_shrink = apply_position_shrinkage(
                    train_position,
                    position,
                    horizon,
                    predicted,
                    probability,
                    useful_probability,
                )
                adjusted_results[model_name] = (predicted, probability, useful_probability)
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
                metric = evaluate_prediction(
                    test_position, predicted, probability, useful_probability, target_column,
                    model_name, position, horizon, held_out_class,
                )
                metric["n_train"] = int(len(train_position))
                metrics.append(metric)

            ridge_pred, ridge_probability, ridge_useful = adjusted_results["ridge_hurdle"]
            hgb_pred, hgb_probability, hgb_useful = adjusted_results["hgb_hurdle"]
            ridge_weight, hgb_weight = MODEL_BLEND_WEIGHTS[position]
            raw_blend_pred = ridge_weight * ridge_pred + hgb_weight * hgb_pred
            raw_blend_probability = ridge_weight * ridge_probability + hgb_weight * hgb_probability
            raw_blend_useful = ridge_weight * ridge_useful + hgb_weight * hgb_useful
            disagreement_penalty = DISAGREEMENT_PENALTIES[position]
            blend_pred = np.clip(
                raw_blend_pred - disagreement_penalty * np.abs(ridge_pred - hgb_pred),
                0.0,
                None,
            )
            blend_probability = np.clip(
                raw_blend_probability - disagreement_penalty * np.abs(ridge_probability - hgb_probability),
                0.0,
                1.0,
            )
            blend_useful = np.clip(
                raw_blend_useful - disagreement_penalty * np.abs(ridge_useful - hgb_useful),
                0.0,
                1.0,
            )
            output.loc[row_mask, f"predicted_blend_hurdle_y{horizon}"] = blend_pred
            output.loc[row_mask, f"probability_blend_hurdle_entry_y{horizon}"] = blend_probability
            output.loc[row_mask, f"probability_blend_hurdle_useful_y{horizon}"] = blend_useful
            metric = evaluate_prediction(
                test_position, blend_pred, blend_probability, blend_useful, target_column,
                "blend_hurdle", position, horizon, held_out_class,
            )
            metric["n_train"] = int(len(train_position))
            metrics.append(metric)

    for model_name in (*MODEL_NAMES, "blend_hurdle"):
        total_columns = [f"predicted_{model_name}_y{horizon}" for horizon in HORIZONS]
        output[f"predicted_{model_name}_3yr"] = output[total_columns].sum(axis=1, min_count=1)
        output[f"fantasy_grade_{model_name}"] = (
            output.groupby("final_position")[f"predicted_{model_name}_3yr"].rank(pct=True) * 100.0
        ).round(1)
    output["prediction_disagreement_3yr"] = (
        output["predicted_ridge_hurdle_3yr"] - output["predicted_hgb_hurdle_3yr"]
    ).abs()
    output["prediction_disagreement_pct"] = output["prediction_disagreement_3yr"].div(
        output["predicted_blend_hurdle_3yr"].replace(0, np.nan)
    ).fillna(0.0)
    return output, metrics


def empirical_percentile(values: np.ndarray, reference: pd.Series) -> np.ndarray:
    """Map values to a fixed historical reference distribution."""
    reference_values = np.sort(pd.to_numeric(reference, errors="coerce").dropna().to_numpy())
    if not len(reference_values):
        return np.repeat(np.nan, len(values))
    ranks = np.searchsorted(reference_values, values, side="right")
    return np.clip(ranks / len(reference_values) * 100.0, 0.0, 100.0)


def add_historical_calibration(
    output: pd.DataFrame,
    frame: pd.DataFrame,
    base_model: str = "blend_hurdle",
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Calibrate a selected model score against held-out historical production."""
    output = output.copy()
    base_column = f"predicted_{base_model}_3yr"
    if base_column not in output.columns:
        raise ValueError(f"Unknown calibration model: {base_model}")
    target_columns = [f"fantasy_points_full_ppr_y{horizon}" for horizon in HORIZONS]
    actual_lookup = frame.set_index("player_id")[target_columns].sum(axis=1)
    output["observed_full_ppr_3yr"] = np.nan
    complete = output.get(
        "target_window_complete", pd.Series(True, index=output.index, dtype=bool)
    ).astype(bool)
    historical_mask = output["prediction_set"].eq("loso") & complete
    output.loc[historical_mask, "observed_full_ppr_3yr"] = output.loc[
        historical_mask, "player_id"
    ].map(actual_lookup)
    output["predicted_calibrated_hurdle_3yr"] = np.nan
    output["fantasy_grade_absolute"] = np.nan
    output["fantasy_grade_outcome_reference"] = np.nan
    output["calibration_reference_n"] = np.nan
    calibration_rows: list[dict[str, object]] = []

    for position in POSITIONS:
        historical = output[
            historical_mask
            & output["final_position"].eq(position)
            & output["observed_full_ppr_3yr"].notna()
            & output[base_column].notna()
        ].copy()
        current_mask = (
            output["prediction_set"].eq("current_class")
            & output["final_position"].eq(position)
            & output[base_column].notna()
        )
        if len(historical) < 20 or historical[base_column].nunique() < 3:
            expected = np.repeat(float(historical["observed_full_ppr_3yr"].mean()), int(current_mask.sum()))
            method = "position_mean_fallback"
        else:
            # A lightly regularized one-dimensional calibration preserves
            # ordering and avoids the flat step functions that isotonic
            # regression produces for the small TE sample.
            calibrator = Ridge(alpha=100.0)
            calibrator.fit(
                historical[[base_column]],
                historical["observed_full_ppr_3yr"],
            )
            expected = calibrator.predict(
                output.loc[current_mask, [base_column]]
            )
            cap = max(float(historical["observed_full_ppr_3yr"].quantile(0.99) * 1.05), 1.0)
            expected = np.clip(expected, 0.0, cap)
            method = "held_out_ridge_calibration"

        output.loc[current_mask, "predicted_calibrated_hurdle_3yr"] = expected
        # The board grade is referenced to the historical out-of-fold score
        # distribution, not the current class. This prevents a weak/small
        # position group from automatically producing 90–100 grades.
        output.loc[current_mask, "fantasy_grade_absolute"] = empirical_percentile(
            output.loc[current_mask, base_column].to_numpy(),
            historical[base_column],
        )
        output.loc[current_mask, "fantasy_grade_outcome_reference"] = empirical_percentile(
            expected,
            historical["observed_full_ppr_3yr"],
        )
        output.loc[current_mask, "calibration_reference_n"] = len(historical)
        calibration_rows.append({
            "position": position,
            "method": method,
            "base_model": base_model,
            "reference_n": int(len(historical)),
            "reference_actual_mean_3yr": float(historical["observed_full_ppr_3yr"].mean()) if len(historical) else None,
            "reference_actual_median_3yr": float(historical["observed_full_ppr_3yr"].median()) if len(historical) else None,
        })

    output["fantasy_grade_absolute"] = output["fantasy_grade_absolute"].round(1)
    output["fantasy_grade_outcome_reference"] = output["fantasy_grade_outcome_reference"].round(1)
    return output, calibration_rows


def assign_board_quality(output: pd.DataFrame) -> pd.DataFrame:
    """Create a quality-filtered board without forcing a fixed count per position."""
    output = output.copy()
    output["board_eligible"] = (
        output["prediction_set"].eq("current_class")
        & output["current_prospect_eligible"].astype(bool)
        & output["fantasy_grade_absolute"].ge(ABSOLUTE_GRADE_BOARD_MIN)
    )
    output["board_tier"] = np.select(
        [
            output["fantasy_grade_absolute"].ge(80.0),
            output["fantasy_grade_absolute"].ge(65.0),
            output["fantasy_grade_absolute"].ge(ABSOLUTE_GRADE_BOARD_MIN),
        ],
        ["Tier 1", "Tier 2", "Tier 3"],
        default="Monitor",
    )
    board_mask = output["board_eligible"]
    output["board_rank"] = np.nan
    output.loc[board_mask, "board_rank"] = (
        output.loc[board_mask]
        .groupby("final_position")["predicted_blend_hurdle_3yr"]
        .rank(method="first", ascending=False)
    )
    return output


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = prepare_frame(args)

    outcome_columns = [
        "player_id", "athlete_name", "final_position", "class_season", "final_season",
        "first_college_season", "college_seasons", "college_teams", "match_method", "has_nfl_identity",
        "prospect_eligible", "current_prospect_eligible", "draft_eligible_by_college_timeline",
        "draft_eligibility_source", "experience_years",
        "experience_display_value", "role_archetype", "target_window_complete", "model_training_row",
    ]
    outcome_columns += [column for column in MODEL_FEATURE_COLUMNS if column not in outcome_columns]
    for horizon in HORIZONS:
        outcome_columns += [
            f"fantasy_points_full_ppr_y{horizon}", f"games_played_est_y{horizon}",
            f"offensive_opportunity_y{horizon}", f"nfl_entry_y{horizon}",
            f"fantasy_positive_y{horizon}", f"fantasy_useful_y{horizon}",
            f"fantasy_points_full_ppr_per_game_y{horizon}",
        ]
    frame[frame["prospect_eligible"]][outcome_columns].to_parquet(
        args.output_dir / "fantasy_outcome_targets.parquet", index=False, compression="zstd"
    )

    predictions: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []
    classes = list(range(args.train_min_class, args.train_max_class + 1))
    for held_out_class in classes:
        train_classes = [value for value in classes if value != held_out_class]
        train = frame[frame["model_training_row"] & frame["class_season"].isin(train_classes)].copy()
        test = frame[
            frame["class_season"].eq(held_out_class)
            & frame["prospect_eligible"]
            & frame["target_window_complete"]
        ].copy()
        prediction, fold_metrics = score_split(train, test, "loso", held_out_class, train_classes)
        predictions.append(prediction)
        metrics.extend(fold_metrics)

    current_train = frame[frame["model_training_row"]].copy()
    current_test = frame[
        frame["class_season"].eq(args.score_class)
        & frame["prospect_eligible"]
    ].copy()
    current_prediction, _ = score_split(
        current_train, current_test, "current_class", args.score_class,
        sorted(current_train["class_season"].unique().tolist()),
    )
    current_board_mask = current_prediction["current_prospect_eligible"].astype(bool)
    for model_name in (*MODEL_NAMES, "blend_hurdle"):
        grade_column = f"fantasy_grade_{model_name}"
        current_prediction.loc[~current_board_mask, grade_column] = np.nan
        current_prediction.loc[current_board_mask, grade_column] = (
            current_prediction.loc[current_board_mask]
            .groupby("final_position")[f"predicted_{model_name}_3yr"]
            .rank(pct=True)
            .mul(100.0)
            .round(1)
        )
    predictions.append(current_prediction)
    output = pd.concat(predictions, ignore_index=True)
    output, calibration_rows = add_historical_calibration(output, frame)
    output = assign_board_quality(output)
    output = output.sort_values(
        ["prediction_set", "class_season", "final_position", "predicted_blend_hurdle_3yr"],
        ascending=[True, True, True, False],
    )
    output.to_parquet(args.output_dir / "fantasy_v2_loso_predictions.parquet", index=False, compression="zstd")

    current_board = output[output["board_eligible"]].copy()
    board_columns = [
        "player_id", "athlete_name", "final_position", "class_season", "final_season", "first_college_season",
        "college_seasons", "college_teams", "experience_display_value", "experience_years",
        "current_prospect_eligible", "draft_eligible_by_college_timeline", "draft_eligibility_source",
        "board_eligible", "board_rank", "board_tier",
        "role_archetype", "role_support_n", "role_shrink_factor", "role_ood_flag",
        "history_shrink_factor", "shallow_history_flag", "position_shrink_factor",
        "predicted_ridge_hurdle_3yr", "predicted_hgb_hurdle_3yr", "predicted_blend_hurdle_3yr",
        "predicted_calibrated_hurdle_3yr", "fantasy_grade_absolute", "fantasy_grade_outcome_reference",
        "probability_ridge_hurdle_entry_y1", "probability_hgb_hurdle_entry_y1",
        "probability_blend_hurdle_entry_y1", "prediction_disagreement_3yr",
        "fantasy_grade_ridge_hurdle", "fantasy_grade_hgb_hurdle", "fantasy_grade_blend_hurdle",
        "has_nfl_identity",
    ]
    current_board.sort_values(
        ["final_position", "board_tier", "fantasy_grade_absolute", "predicted_blend_hurdle_3yr"],
        ascending=[True, True, False, False],
    )[board_columns].to_csv(args.output_dir / f"fantasy_v2_{args.score_class}_board.csv", index=False)

    metrics_frame = pd.DataFrame(metrics)
    summary_frame = (
        metrics_frame.groupby(["model", "position", "horizon"])[
            ["spearman", "mae", "mae_mean_baseline", "top_decile_overlap", "entry_brier", "useful_brier"]
        ].mean(numeric_only=True).reset_index()
        if not metrics_frame.empty else pd.DataFrame()
    )
    payload = {
        "model_version": "fantasy_production_v3_1_pre_draft_calibrated_consensus_te_shrunk",
        "training_classes": [args.train_min_class, args.train_max_class],
        "score_class": args.score_class,
        "primary_board_model": "calibrated_consensus_hurdle",
        "candidate_rows": int(frame["prospect_eligible"].sum()),
        "training_rows": int(frame["model_training_row"].sum()),
        "historical_prediction_rows": int((output["prediction_set"] == "loso").sum()),
        "current_prediction_rows": int((output["prediction_set"] == "current_class").sum()),
        "current_board_rows": int(len(current_board)),
        "current_board_rows_by_position": current_board["final_position"].value_counts().to_dict(),
        "absolute_grade_board_min": ABSOLUTE_GRADE_BOARD_MIN,
        "calibration": calibration_rows,
        "model_blend_weights": MODEL_BLEND_WEIGHTS,
        "disagreement_penalties": DISAGREEMENT_PENALTIES,
        "position_prior_strength": POSITION_PRIOR_STRENGTH,
        "useful_thresholds_full_ppr": USEFUL_THRESHOLDS,
        "metrics": metrics,
        "summary": summary_frame.round(4).to_dict(orient="records"),
    }
    (args.output_dir / "fantasy_v2_loso_metrics.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps({
        "outcome_targets": str(args.output_dir / "fantasy_outcome_targets.parquet"),
        "predictions": str(args.output_dir / "fantasy_v2_loso_predictions.parquet"),
        "candidate_rows": int(frame["prospect_eligible"].sum()),
        "training_rows": int(frame["model_training_row"].sum()),
        "historical_prediction_rows": int((output["prediction_set"] == "loso").sum()),
        "current_prediction_rows": int((output["prediction_set"] == "current_class").sum()),
        "current_board_rows": int(len(current_board)),
        "metric_rows": len(metrics),
    }, indent=2))


if __name__ == "__main__":
    main()
