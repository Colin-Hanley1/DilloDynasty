#!/usr/bin/env python3
"""Run leave-one-college-season-out fantasy prospect evaluation and rankings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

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
    fit_two_stage,
    mark_prospect_eligibility,
    spearman,
)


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
    return parser.parse_args()


def prepare_frame(args: argparse.Namespace) -> pd.DataFrame:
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
    frame["target_window_complete"] = (
        frame["rookie_season"].isna()
        | frame["rookie_season"].between(args.outcome_min_season, args.outcome_max_season - 2)
    )
    frame["model_training_row"] = (
        frame["class_season"].between(args.train_min_class, args.train_max_class)
        & frame["final_position"].isin(POSITIONS)
        & frame["target_window_complete"]
    )
    return frame


def target_total(frame: pd.DataFrame, score: str) -> pd.Series:
    return frame[[f"fantasy_points_{score}_y{year}" for year in range(1, 4)]].sum(axis=1).clip(lower=0)


def fit_position(
    train: pd.DataFrame,
    test: pd.DataFrame,
    score: str,
) -> tuple[np.ndarray, np.ndarray]:
    return fit_two_stage(train, test, FEATURE_COLUMNS, score)


def top_overlap(actual: pd.Series, predicted: pd.Series) -> float | None:
    if len(actual) < 10 or actual.nunique() <= 1:
        return None
    k = max(5, int(np.ceil(len(actual) * 0.10)))
    actual_top = set(actual.nlargest(k).index)
    predicted_top = set(predicted.nlargest(k).index)
    return float(len(actual_top & predicted_top) / k)


def evaluate_fold(
    test: pd.DataFrame,
    score: str,
    predicted: np.ndarray,
    held_out_class: int,
    train_classes: list[int],
) -> dict[str, object]:
    actual = target_total(test, score)
    predicted_series = pd.Series(predicted, index=test.index)
    baseline = float(actual.mean())
    return {
        "held_out_class": held_out_class,
        "train_classes": train_classes,
        "position": str(test["final_position"].iloc[0]),
        "scoring": score,
        "n_test": int(len(test)),
        "positive_rate": float((actual > 0).mean()),
        "spearman": spearman(actual, predicted_series),
        "mae_model": float(np.mean(np.abs(actual.to_numpy() - predicted))),
        "mae_mean_baseline": float(np.mean(np.abs(actual.to_numpy() - baseline))),
        "top_decile_overlap": top_overlap(actual, predicted_series),
    }


def score_split(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    prediction_set: str,
    held_out_class: int,
    train_classes: list[int],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    output = test[[
        "player_id", "athlete_name", "final_position", "class_season", "college_seasons", "college_teams",
        "final_season", "match_method", "has_nfl_identity", "model_training_row", "target_window_complete",
        "prospect_eligible",
    ] + [f"fantasy_points_{score}_y{year}" for score in SCORING_FORMATS for year in range(1, 4)]].copy()
    output["prediction_set"] = prediction_set
    output["held_out_class"] = held_out_class
    output["train_classes"] = ",".join(str(value) for value in train_classes)
    metrics: list[dict[str, object]] = []

    for position in POSITIONS:
        train_position = train[train["final_position"].eq(position)]
        test_position = test[test["final_position"].eq(position)]
        if len(train_position) < 30 or len(test_position) == 0:
            continue
        row_mask = output["final_position"].eq(position)
        for score in SCORING_FORMATS:
            predicted, probability = fit_position(train_position, test_position, score)
            output.loc[row_mask, f"predicted_{score}_3yr"] = predicted
            output.loc[row_mask, f"probability_{score}_positive"] = probability
            metrics.append(evaluate_fold(test_position, score, predicted, held_out_class, train_classes))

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
    frame = prepare_frame(args)
    historical_predictions: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []

    for held_out_class in range(args.train_min_class, args.train_max_class + 1):
        train_classes = [value for value in range(args.train_min_class, args.train_max_class + 1) if value != held_out_class]
        train = frame[frame["model_training_row"] & frame["class_season"].isin(train_classes)].copy()
        test = frame[
            frame["class_season"].eq(held_out_class)
            & frame["final_position"].isin(POSITIONS)
            & frame["target_window_complete"]
            & frame["prospect_eligible"]
        ].copy()
        prediction, fold_metrics = score_split(frame, train, test, "loso", held_out_class, train_classes)
        historical_predictions.append(prediction)
        metrics.extend(fold_metrics)

    current_train = frame[frame["model_training_row"]].copy()
    current_test = frame[
        frame["class_season"].eq(args.score_class)
        & frame["final_position"].isin(POSITIONS)
        & frame["prospect_eligible"]
    ].copy()
    current_prediction, _ = score_split(
        frame,
        current_train,
        current_test,
        "current_class",
        args.score_class,
        sorted(current_train["class_season"].unique().tolist()),
    )
    predictions = pd.concat(historical_predictions + [current_prediction], ignore_index=True)
    predictions = predictions.sort_values(
        ["prediction_set", "class_season", "final_position", "fantasy_grade_full_ppr", "athlete_name"],
        ascending=[True, True, True, False, True],
    )
    predictions.to_parquet(args.output_dir / "fantasy_production_loso_predictions.parquet", index=False, compression="zstd")
    board_columns = [
        "athlete_name", "final_position", "class_season", "final_season", "college_seasons", "college_teams",
        "predicted_full_ppr_3yr", "probability_full_ppr_positive", "fantasy_grade_full_ppr", "fantasy_tier_full_ppr",
        "predicted_half_ppr_3yr", "predicted_non_ppr_3yr", "has_nfl_identity",
    ]
    board = predictions[predictions["prediction_set"].eq("current_class")].copy()
    board = board.sort_values(["final_position", "predicted_full_ppr_3yr"], ascending=[True, False])
    board.groupby("final_position", group_keys=False).head(25)[board_columns].to_csv(
        args.output_dir / f"fantasy_production_{args.score_class}_board.csv", index=False
    )

    metrics_frame = pd.DataFrame(metrics)
    payload = {
        "model_version": "fantasy_production_v1_loso",
        "definition": "Leave one final-college-season/class out, train on all other eligible classes, and predict the held-out class.",
        "training_classes": [args.train_min_class, args.train_max_class],
        "score_class": args.score_class,
        "outcome_window": [args.outcome_min_season, args.outcome_max_season],
        "candidate_rows": int(len(frame)),
        "historical_prediction_rows": int((predictions["prediction_set"] == "loso").sum()),
        "current_prediction_rows": int((predictions["prediction_set"] == "current_class").sum()),
        "metrics": metrics,
        "full_ppr_summary": (
            metrics_frame[metrics_frame["scoring"].eq("full_ppr")]
            .groupby("position")[["spearman", "mae_model", "mae_mean_baseline", "top_decile_overlap"]]
            .mean(numeric_only=True)
            .round(4)
            .to_dict(orient="index")
            if not metrics_frame.empty else {}
        ),
    }
    (args.output_dir / "fantasy_production_loso_metrics.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")

    print(json.dumps({
        "output": str(args.output_dir / "fantasy_production_loso_predictions.parquet"),
        "historical_rows": int((predictions["prediction_set"] == "loso").sum()),
        "current_class_rows": int((predictions["prediction_set"] == "current_class").sum()),
        "validation_metrics": len(metrics),
    }, indent=2))


if __name__ == "__main__":
    main()
