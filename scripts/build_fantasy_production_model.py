#!/usr/bin/env python3
"""Build a transparent, position-specific collegiate-to-NFL fantasy model.

The first version deliberately stays pre-draft. It uses only compact collegiate
player-season features and predicts early NFL fantasy production from the
linked outcome layer. Non-, half-, and full-PPR models are fit in parallel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COLLEGE_PATH = ROOT / "data/player_2014_2025/player_season_adjusted.parquet"
DEFAULT_LINKAGE_PATH = ROOT / "data/nfl_outcomes/player_linkage.parquet"
DEFAULT_NFL_SEASON_PATH = ROOT / "data/nfl_outcomes/nfl_player_season.parquet"
DEFAULT_OUTPUT_DIR = ROOT / "data/fantasy_model"

POSITIONS = ("QB", "RB", "WR", "TE")
SCORING_FORMATS = ("non_ppr", "half_ppr", "full_ppr")
PROSPECT_MIN_GAMES = 6
PROSPECT_THRESHOLDS = {
    "QB": ("final_pass_attempts", 200, "final_rush_attempts", 60),
    "RB": ("final_rush_attempts", 100, "final_targets", 30),
    "WR": ("final_targets", 60, "final_receptions", 40),
    "TE": ("final_targets", 40, "final_receptions", 30),
}
# Protect multi-year players from disappearing when a shortened or injured
# final season falls just below the single-season screen. These cumulative
# floors expand the candidate universe; model quality is still determined by
# the feature set and board grade downstream.
CAREER_PROSPECT_THRESHOLDS = {
    "QB": (("career_pass_attempts", 450), ("career_rush_attempts", 150)),
    "RB": (("career_rush_attempts", 220), ("career_targets", 80)),
    "WR": (("career_targets", 140), ("career_receptions", 90)),
    "TE": (("career_targets", 100), ("career_receptions", 65)),
}

COUNT_FIELDS = (
    "games", "completions", "pass_attempts", "pass_yards", "pass_touchdowns",
    "interceptions", "rush_attempts", "rush_yards", "rush_touchdowns",
    "targets", "receptions", "receiving_yards", "receiving_touchdowns",
    "sacks", "rush_fumbles_lost", "receiving_fumbles_lost",
)
ADJUSTED_TOTAL_FIELDS = (
    "pass_yards_adj_total", "pass_epa_adj_total", "pass_touchdowns_adj_total",
    "rush_yards_adj_total", "rush_epa_adj_total", "rush_touchdowns_adj_total",
    "receiving_yards_adj_total", "receiving_epa_adj_total", "receiving_touchdowns_adj_total",
)

FEATURE_COLUMNS = [
    "college_seasons", "college_teams", "college_games_total", "college_games_per_season",
    "final_season", "final_games", "final_teams", "final_games_per_team",
    "final_pass_attempts", "final_pass_yards", "final_pass_touchdowns", "final_interceptions",
    "final_rush_attempts", "final_rush_yards", "final_rush_touchdowns",
    "final_targets", "final_receptions", "final_receiving_yards", "final_receiving_touchdowns",
    "final_pass_yards_adj_total", "final_pass_epa_adj_total", "final_pass_touchdowns_adj_total",
    "final_rush_yards_adj_total", "final_rush_epa_adj_total", "final_rush_touchdowns_adj_total",
    "final_receiving_yards_adj_total", "final_receiving_epa_adj_total", "final_receiving_touchdowns_adj_total",
    "final_college_fp_non_ppr", "final_college_fp_half_ppr", "final_college_fp_full_ppr",
    "final_college_fp_full_ppr_per_game", "career_college_fp_full_ppr_per_game",
    "final_pass_yards_per_attempt_adj", "final_pass_epa_per_attempt_adj",
    "final_rush_yards_per_carry_adj", "final_rush_epa_per_carry_adj",
    "final_receiving_yards_per_target_adj", "final_receiving_epa_per_target_adj",
    "final_completion_rate", "final_catch_rate", "final_opponent_fpi_mean",
    "final_opponent_def_efficiency_mean", "final_strength_coverage",
    "final_adjustment_no_strength_rate", "final_fp_full_ppr_per_game_change",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--college-path", type=Path, default=DEFAULT_COLLEGE_PATH)
    parser.add_argument("--linkage-path", type=Path, default=DEFAULT_LINKAGE_PATH)
    parser.add_argument("--nfl-season-path", type=Path, default=DEFAULT_NFL_SEASON_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-min-class", type=int, default=2017)
    parser.add_argument("--train-max-class", type=int, default=2022)
    parser.add_argument("--outcome-min-season", type=int, default=2018)
    parser.add_argument("--outcome-max-season", type=int, default=2025)
    return parser.parse_args()


def normalize_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.replace(r"\.0$", "", regex=True)


def numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        else:
            frame[column] = 0.0
    return frame


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.replace(0, np.nan))


def college_fantasy(frame: pd.DataFrame) -> pd.DataFrame:
    base = (
        frame["pass_yards"] / 25.0
        + frame["pass_touchdowns"] * 4.0
        - frame["interceptions"] * 2.0
        + frame["rush_yards"] / 10.0
        + frame["rush_touchdowns"] * 6.0
        + frame["receiving_yards"] / 10.0
        + frame["receiving_touchdowns"] * 6.0
        - (frame["rush_fumbles_lost"] + frame["receiving_fumbles_lost"]) * 2.0
    )
    frame["college_fp_non_ppr"] = base
    frame["college_fp_half_ppr"] = base + frame["receptions"] * 0.5
    frame["college_fp_full_ppr"] = base + frame["receptions"]
    return frame


def weighted_mean(frame: pd.DataFrame, value: str, weight: str) -> float:
    values = pd.to_numeric(frame[value], errors="coerce")
    weights = pd.to_numeric(frame[weight], errors="coerce").fillna(0.0)
    mask = values.notna() & weights.gt(0)
    if mask.any():
        return float(np.average(values[mask], weights=weights[mask]))
    if values.notna().any():
        return float(values.mean())
    return np.nan


def aggregate_college(college: pd.DataFrame) -> pd.DataFrame:
    college = college.copy()
    college["player_id"] = normalize_ids(college["player_id"])
    college = college[college["position"].isin(POSITIONS)].copy()
    numeric_fields = list(COUNT_FIELDS) + list(ADJUSTED_TOTAL_FIELDS) + [
        "opponent_games_with_fpi", "opponent_fpi_mean", "opponent_def_efficiency_mean",
        "opponent_fpi_missing", "adjustment_no_strength",
    ]
    college = numeric(college, numeric_fields)
    college = college_fantasy(college)

    # First aggregate transfers and multiple rows at the player/season/position grain.
    sum_fields = list(COUNT_FIELDS) + list(ADJUSTED_TOTAL_FIELDS) + [
        "opponent_games_with_fpi", "college_fp_non_ppr", "college_fp_half_ppr", "college_fp_full_ppr",
    ]
    grouped = college.groupby(["player_id", "season", "position"], as_index=False)[sum_fields].sum()
    metadata = college.groupby(["player_id", "season", "position"], as_index=False).agg(
        athlete_name=("athlete_name", "first"),
        teams=("team_id", "nunique"),
        opponent_fpi_mean=("opponent_fpi_mean", "mean"),
        opponent_def_efficiency_mean=("opponent_def_efficiency_mean", "mean"),
        opponent_fpi_missing=("opponent_fpi_missing", "mean"),
        adjustment_no_strength=("adjustment_no_strength", "mean"),
    )
    grouped = grouped.merge(metadata, on=["player_id", "season", "position"], how="left")
    grouped["opportunity"] = grouped["pass_attempts"] + grouped["rush_attempts"] + grouped["targets"]
    grouped["opportunity"] = grouped["opportunity"].where(grouped["opportunity"].gt(0), grouped["games"])

    # Collapse position rows for the player's season while retaining the position
    # with the largest opportunity as the model-facing position.
    final_position_rows = grouped.sort_values(
        ["player_id", "season", "opportunity", "games", "position"],
        ascending=[True, True, False, False, True],
    ).drop_duplicates(["player_id", "season"])[["player_id", "season", "position"]]
    season_sum = grouped.groupby(["player_id", "season"], as_index=False)[sum_fields].sum()
    season_sum["teams"] = grouped.groupby(["player_id", "season"])["teams"].sum().to_numpy()
    season_sum = season_sum.merge(final_position_rows, on=["player_id", "season"], how="left")
    season_sum["athlete_name"] = college.groupby(["player_id", "season"])["athlete_name"].first().to_numpy()
    season_sum["opponent_fpi_mean"] = grouped.groupby(["player_id", "season"], group_keys=False).apply(
        lambda rows: weighted_mean(rows, "opponent_fpi_mean", "opponent_games_with_fpi"),
        include_groups=False,
    ).to_numpy()
    season_sum["opponent_def_efficiency_mean"] = grouped.groupby(["player_id", "season"], group_keys=False).apply(
        lambda rows: weighted_mean(rows, "opponent_def_efficiency_mean", "opponent_games_with_fpi"),
        include_groups=False,
    ).to_numpy()
    season_sum["opponent_fpi_missing"] = grouped.groupby(["player_id", "season"])["opponent_fpi_missing"].mean().to_numpy()
    season_sum["adjustment_no_strength"] = grouped.groupby(["player_id", "season"])["adjustment_no_strength"].mean().to_numpy()
    season_sum = season_sum.sort_values(["player_id", "season"]).reset_index(drop=True)

    # Derived per-season rates are calculated after transfer aggregation, so a
    # player is not penalized for changing teams midseason.
    season_sum["college_fp_non_ppr_per_game"] = safe_ratio(season_sum["college_fp_non_ppr"], season_sum["games"])
    season_sum["college_fp_half_ppr_per_game"] = safe_ratio(season_sum["college_fp_half_ppr"], season_sum["games"])
    season_sum["college_fp_full_ppr_per_game"] = safe_ratio(season_sum["college_fp_full_ppr"], season_sum["games"])

    players = []
    for player_id, rows in season_sum.groupby("player_id", sort=False):
        rows = rows.sort_values("season")
        final = rows.iloc[-1]
        previous = rows.iloc[-2] if len(rows) > 1 else None
        career = rows[list(COUNT_FIELDS) + list(ADJUSTED_TOTAL_FIELDS) + [
            "college_fp_non_ppr", "college_fp_half_ppr", "college_fp_full_ppr", "teams",
        ]].sum(numeric_only=True)

        record: dict[str, object] = {
            "player_id": player_id,
            "athlete_name": final["athlete_name"],
            "final_position": final["position"],
            "class_season": int(final["season"]),
            "first_college_season": int(rows["season"].min()),
            "college_seasons": int(rows["season"].nunique()),
            "college_teams": int(career["teams"]),
            "college_games_total": float(career["games"]),
            "college_games_per_season": float(career["games"] / max(len(rows), 1)),
            "final_season": int(final["season"]),
            "final_games": float(final["games"]),
            "final_teams": float(final["teams"]),
            "final_games_per_team": float(final["games"] / max(final["teams"], 1)),
            "career_college_fp_full_ppr_per_game": float(career["college_fp_full_ppr"] / max(career["games"], 1)),
            "final_fp_full_ppr_per_game_change": np.nan if previous is None else float(
                final["college_fp_full_ppr_per_game"] - previous["college_fp_full_ppr_per_game"]
            ),
            "final_opponent_fpi_mean": final["opponent_fpi_mean"],
            "final_opponent_def_efficiency_mean": final["opponent_def_efficiency_mean"],
            "final_strength_coverage": np.clip(safe_ratio(
                pd.Series([final["opponent_games_with_fpi"]]), pd.Series([final["games"]])
            ).iloc[0], 0.0, 1.0),
            "final_adjustment_no_strength_rate": final["adjustment_no_strength"],
        }
        for field in COUNT_FIELDS:
            record[f"career_{field}"] = float(career[field])
        for field in COUNT_FIELDS + ADJUSTED_TOTAL_FIELDS:
            record[f"final_{field}"] = float(final[field])
        for field in ("college_fp_non_ppr", "college_fp_half_ppr", "college_fp_full_ppr"):
            record[f"final_{field}"] = float(final[field])
        record["final_college_fp_full_ppr_per_game"] = float(final["college_fp_full_ppr_per_game"])

        final_games = max(float(final["games"]), 1.0)
        for field in (
            "pass_attempts", "rush_attempts", "targets", "receptions",
            "receiving_yards", "receiving_touchdowns",
        ):
            record[f"final_{field}_per_game"] = float(final[field] / final_games)

        final_pass_attempts = max(float(final["pass_attempts"]), 0.0)
        final_rush_attempts = max(float(final["rush_attempts"]), 0.0)
        final_targets = max(float(final["targets"]), 0.0)
        record["final_pass_yards_per_attempt_adj"] = float(final["pass_yards_adj_total"] / final_pass_attempts) if final_pass_attempts else np.nan
        record["final_pass_epa_per_attempt_adj"] = float(final["pass_epa_adj_total"] / final_pass_attempts) if final_pass_attempts else np.nan
        record["final_rush_yards_per_carry_adj"] = float(final["rush_yards_adj_total"] / final_rush_attempts) if final_rush_attempts else np.nan
        record["final_rush_epa_per_carry_adj"] = float(final["rush_epa_adj_total"] / final_rush_attempts) if final_rush_attempts else np.nan
        record["final_receiving_yards_per_target_adj"] = float(final["receiving_yards_adj_total"] / final_targets) if final_targets else np.nan
        record["final_receiving_epa_per_target_adj"] = float(final["receiving_epa_adj_total"] / final_targets) if final_targets else np.nan
        record["final_completion_rate"] = float(final["completions"] / final_pass_attempts) if final_pass_attempts else np.nan
        record["final_catch_rate"] = float(final["receptions"] / final_targets) if final_targets else np.nan
        players.append(record)

    result = pd.DataFrame(players)
    result["player_id"] = normalize_ids(result["player_id"])
    return result


def build_targets(
    linkage: pd.DataFrame,
    nfl_season: pd.DataFrame,
    outcome_min_season: int,
    outcome_max_season: int,
) -> pd.DataFrame:
    linkage = linkage.copy()
    linkage["college_player_id"] = normalize_ids(linkage["college_player_id"])
    matched = linkage[linkage["match_method"].isin([
        "direct_espn_id", "alternate_espn_id", "reviewed_exact_name_position_school",
    ])].copy()
    matched = matched.rename(columns={"college_player_id": "player_id"})
    matched = matched[[
        "player_id", "match_method", "nfl_position", "rookie_season", "draft_year", "draft_round", "draft_pick",
    ]].drop_duplicates("player_id")

    nfl = nfl_season.copy()
    nfl["college_player_id"] = normalize_ids(nfl["college_player_id"])
    nfl["nfl_season"] = pd.to_numeric(nfl["nfl_season"], errors="coerce")
    nfl["rookie_season"] = pd.to_numeric(nfl["rookie_season"], errors="coerce")
    nfl = nfl[nfl["nfl_season"].between(outcome_min_season, outcome_max_season)].copy()
    nfl["year_index"] = nfl["nfl_season"] - nfl["rookie_season"] + 1
    nfl = nfl[nfl["year_index"].between(1, 3)].copy()
    nfl["year_index"] = nfl["year_index"].astype(int)
    nfl = nfl[nfl["college_player_id"].notna()]
    # Keep opportunity components separate from fantasy points. The existing
    # `offensive_opportunity` flag is useful for entry detection, but it cannot
    # distinguish a 2-touch player from a 400-opportunity player.
    for column in ("pass_attempts", "rush_attempts", "targets"):
        if column not in nfl.columns:
            nfl[column] = 0.0
        nfl[column] = pd.to_numeric(nfl[column], errors="coerce").fillna(0.0)
    nfl["nfl_opportunity_count"] = nfl["pass_attempts"] + nfl["rush_attempts"] + nfl["targets"]

    targets = nfl.groupby(["college_player_id", "year_index"], as_index=False)[[
        "fantasy_points_non_ppr", "fantasy_points_half_ppr", "fantasy_points_full_ppr",
        "games_played_est", "offensive_opportunity", "nfl_opportunity_count",
        "pass_attempts", "rush_attempts", "targets",
    ]].sum().rename(columns={"college_player_id": "player_id"})
    targets = targets.pivot(index="player_id", columns="year_index")
    targets.columns = [f"{field}_y{year}" for field, year in targets.columns]
    targets = targets.reset_index()

    target_columns = [
        f"fantasy_points_{score}_y{year}"
        for score in SCORING_FORMATS
        for year in range(1, 4)
    ] + [
        f"games_played_est_y{year}" for year in range(1, 4)
    ] + [
        f"offensive_opportunity_y{year}" for year in range(1, 4)
    ] + [
        f"nfl_opportunity_count_y{year}" for year in range(1, 4)
        for _ in (0,)
    ] + [
        f"pass_attempts_y{year}" for year in range(1, 4)
    ] + [
        f"rush_attempts_y{year}" for year in range(1, 4)
    ] + [
        f"targets_y{year}" for year in range(1, 4)
    ]
    for column in target_columns:
        if column not in targets.columns:
            targets[column] = 0.0
    targets[target_columns] = targets[target_columns].fillna(0.0)

    result = matched.merge(targets, on="player_id", how="outer")
    result["has_nfl_identity"] = result["match_method"].notna()
    result["match_method"] = result["match_method"].fillna("unmatched")
    result["rookie_season"] = pd.to_numeric(result["rookie_season"], errors="coerce")
    return result


def mark_prospect_eligibility(frame: pd.DataFrame) -> pd.DataFrame:
    """Mark a practical ranking universe without deleting late-season falloffs."""
    frame = frame.copy()
    games = frame["final_games"].ge(PROSPECT_MIN_GAMES)
    final_thresholds = []
    career_thresholds = []
    for position, (primary_field, primary_minimum, secondary_field, secondary_minimum) in PROSPECT_THRESHOLDS.items():
        final_thresholds.append(
            frame["final_position"].eq(position)
            & (frame[primary_field].ge(primary_minimum) | frame[secondary_field].ge(secondary_minimum))
        )
        career_primary, career_secondary = CAREER_PROSPECT_THRESHOLDS[position]
        career_thresholds.append(
            frame["final_position"].eq(position)
            & frame["college_seasons"].ge(2)
            & (frame[career_primary[0]].ge(career_primary[1]) | frame[career_secondary[0]].ge(career_secondary[1]))
        )
    frame["prospect_eligible"] = games & (
        np.logical_or.reduce(final_thresholds) | np.logical_or.reduce(career_thresholds)
    )
    return frame


def make_model(alpha: float = 10.0) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("quantile", QuantileTransformer(n_quantiles=100, output_distribution="normal", random_state=7)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def make_classifier() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=0.25, max_iter=2000)),
    ])


def spearman(actual: pd.Series, predicted: pd.Series) -> float | None:
    if actual.nunique(dropna=True) <= 1 or predicted.nunique(dropna=True) <= 1:
        return None
    value = actual.corr(predicted, method="spearman")
    return None if pd.isna(value) else float(value)


def predict_production(model: Pipeline, features: pd.DataFrame, training_target: pd.Series) -> np.ndarray:
    log_prediction = model.predict(features)
    # Keep extrapolation within the observed upper-tail range. The model is
    # intended to rank prospects, not invent a new fantasy scoring scale.
    cap = max(float(training_target.quantile(0.99) * 1.1), 1.0)
    return np.clip(np.expm1(np.clip(log_prediction, 0.0, np.log1p(cap))), 0.0, cap)


def target_total(frame: pd.DataFrame, score: str) -> pd.Series:
    return frame[[f"fantasy_points_{score}_y{year}" for year in range(1, 4)]].sum(axis=1).clip(lower=0)


def fit_two_stage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    score: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit calibrated opportunity and conditional-production components."""
    train = train[train["prospect_eligible"]].copy()
    target = target_total(train, score)
    positive = target.gt(0)

    if len(train) < 30:
        return np.zeros(len(test)), np.repeat(float(positive.mean()) if len(train) else 0.0, len(test))

    if positive.nunique() == 2 and positive.sum() >= 5 and (~positive).sum() >= 5:
        classifier = make_classifier()
        classifier.fit(train[feature_columns], positive.astype(int))
        probability = classifier.predict_proba(test[feature_columns])[:, 1]
    else:
        probability = np.repeat(float(positive.mean()), len(test))

    conditional_train = train.loc[positive]
    conditional_target = target.loc[positive]
    if len(conditional_train) >= 20:
        regression = make_model()
        regression.fit(conditional_train[feature_columns], np.log1p(conditional_target))
        conditional_prediction = predict_production(regression, test[feature_columns], conditional_target)
    else:
        conditional_prediction = np.repeat(float(conditional_target.mean()) if len(conditional_target) else 0.0, len(test))
    return np.clip(probability * conditional_prediction, 0.0, None), probability


def evaluate_fold(
    frame: pd.DataFrame,
    feature_columns: list[str],
    position: str,
    score: str,
    train_max_class: int,
    test_class: int,
) -> dict[str, object] | None:
    subset = frame[frame["final_position"].eq(position)].copy()
    train = subset[subset["model_training_row"] & subset["class_season"].between(2017, train_max_class)]
    test = subset[subset["class_season"].eq(test_class)]
    if len(train) < 30 or len(test) < 10:
        return None
    total = target_total(train, score)
    test_total = target_total(test, score)
    predicted, _ = fit_two_stage(train, test, feature_columns, score)
    baseline_value = float(total[train["prospect_eligible"]].mean())
    return {
        "position": position,
        "scoring": score,
        "train_through_class": train_max_class,
        "test_class": test_class,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "positive_rate_train": float((total[train["prospect_eligible"]] > 0).mean()),
        "spearman_model": spearman(test_total, pd.Series(predicted, index=test.index)),
        "mae_model": float(np.mean(np.abs(test_total.to_numpy() - predicted))),
        "mae_mean_baseline": float(np.mean(np.abs(test_total.to_numpy() - baseline_value))),
        "mean_target_train": baseline_value,
        "mean_target_test": float(test_total.mean()),
    }


def fit_and_score(
    frame: pd.DataFrame,
    feature_columns: list[str],
    train_min_class: int,
    train_max_class: int,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    output = frame.copy()
    metrics: list[dict[str, object]] = []
    train_frame = frame[
        frame["model_training_row"]
        & frame["class_season"].between(train_min_class, train_max_class)
    ].copy()

    for position in POSITIONS:
        position_train = train_frame[train_frame["final_position"].eq(position)]
        position_score = output["final_position"].eq(position)
        for score in SCORING_FORMATS:
            target = f"fantasy_points_{score}"
            target_columns = [f"{target}_y{year}" for year in range(1, 4)]
            if len(position_train) >= 30:
                predicted, probability = fit_two_stage(
                    position_train,
                    output.loc[position_score],
                    feature_columns,
                    score,
                )
                output.loc[position_score, f"predicted_{score}_3yr"] = predicted
                output.loc[position_score, f"probability_{score}_positive"] = probability

            for test_class in range(train_min_class + 1, train_max_class + 1):
                fold = evaluate_fold(frame, feature_columns, position, score, test_class - 1, test_class)
                if fold:
                    metrics.append(fold)

    for score in SCORING_FORMATS:
        prediction = f"predicted_{score}_3yr"
        grade = f"fantasy_grade_{score}"
        output[grade] = output.groupby("final_position")[prediction].rank(pct=True, method="average") * 100.0
        output[grade] = output[grade].round(1)
        output[f"fantasy_tier_{score}"] = pd.cut(
            output[grade],
            bins=[-np.inf, 40, 60, 75, 90, np.inf],
            labels=["Fringe", "Developmental", "Fantasy Starter", "Strong", "Elite"],
        ).astype("string")
    return output, metrics


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    college = pd.read_parquet(args.college_path)
    linkage = pd.read_parquet(args.linkage_path)
    nfl_season = pd.read_parquet(args.nfl_season_path)

    features = aggregate_college(college)
    targets = build_targets(linkage, nfl_season, args.outcome_min_season, args.outcome_max_season)
    frame = features.merge(targets, on="player_id", how="left")
    for score in SCORING_FORMATS:
        for year in range(1, 4):
            column = f"fantasy_points_{score}_y{year}"
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["has_nfl_identity"] = frame["has_nfl_identity"].where(frame["has_nfl_identity"].notna(), False).astype(bool)
    frame["match_method"] = frame["match_method"].fillna("unmatched")
    frame["rookie_season"] = pd.to_numeric(frame["rookie_season"], errors="coerce")
    frame = mark_prospect_eligibility(frame)

    # A three-season target is observable through the last stored NFL season
    # when the linked rookie entered between 2018 and outcome_max_season - 2.
    frame["target_window_complete"] = (
        frame["rookie_season"].isna()
        | frame["rookie_season"].between(args.outcome_min_season, args.outcome_max_season - 2)
    )
    training_mask = (
        frame["class_season"].between(args.train_min_class, args.train_max_class)
        & frame["final_position"].isin(POSITIONS)
        & frame["target_window_complete"]
    )
    frame["model_training_row"] = training_mask
    frame["model_version"] = "fantasy_production_v1_ridge_log1p"

    frame, metrics = fit_and_score(frame, FEATURE_COLUMNS, args.train_min_class, args.train_max_class)
    frame = frame.sort_values(["final_position", "fantasy_grade_full_ppr", "athlete_name"], ascending=[True, False, True])

    output_columns = [
        "player_id", "athlete_name", "final_position", "class_season", "college_seasons", "college_teams",
        "final_season", "match_method", "has_nfl_identity", "rookie_season", "draft_year", "draft_round", "draft_pick",
        "model_training_row", "target_window_complete", "model_version",
        "prospect_eligible",
    ] + FEATURE_COLUMNS
    output_columns += [
        f"fantasy_points_{score}_y{year}" for score in SCORING_FORMATS for year in range(1, 4)
    ] + [
        f"predicted_{score}_3yr" for score in SCORING_FORMATS
    ] + [
        f"probability_{score}_positive" for score in SCORING_FORMATS
    ] + [
        f"fantasy_grade_{score}" for score in SCORING_FORMATS
    ] + [
        f"fantasy_tier_{score}" for score in SCORING_FORMATS
    ]
    output_columns = list(dict.fromkeys(column for column in output_columns if column in frame.columns))
    frame[output_columns].to_parquet(args.output_dir / "fantasy_production_predictions.parquet", index=False, compression="zstd")

    metrics_payload = {
        "model_version": "fantasy_production_v1_ridge_log1p",
        "description": "Position-specific pre-draft models predicting total NFL fantasy points across seasons 1-3.",
        "scoring_formats": list(SCORING_FORMATS),
        "positions": list(POSITIONS),
        "feature_columns": FEATURE_COLUMNS,
        "train_classes": [args.train_min_class, args.train_max_class],
        "outcome_window": [args.outcome_min_season, args.outcome_max_season],
        "training_rows": int(training_mask.sum()),
        "training_rows_by_position": frame.loc[training_mask, "final_position"].value_counts().to_dict(),
        "candidate_rows": int(len(frame)),
        "candidate_rows_by_class": frame["class_season"].value_counts().sort_index().to_dict(),
        "linked_candidates": int(frame["has_nfl_identity"].sum()),
        "metrics": metrics,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, default=str) + "\n")

    summary = {
        "output": str(args.output_dir / "fantasy_production_predictions.parquet"),
        "candidate_rows": len(frame),
        "training_rows": int(training_mask.sum()),
        "metrics": len(metrics),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
