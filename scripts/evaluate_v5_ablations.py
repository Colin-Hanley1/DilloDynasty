#!/usr/bin/env python3
"""Compare V5 feature families with a lightweight walk-forward HGB ablation."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_fantasy_model_v5 as v5  # noqa: E402
from build_fantasy_model_v4 import prepare_frame  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--college-path", type=Path, default=ROOT / "data/player_2014_2026/player_season_adjusted.parquet")
    parser.add_argument("--linkage-path", type=Path, default=ROOT / "data/nfl_outcomes/player_linkage.parquet")
    parser.add_argument("--nfl-season-path", type=Path, default=ROOT / "data/nfl_outcomes/nfl_player_season.parquet")
    parser.add_argument("--outcome-min-season", type=int, default=2014)
    parser.add_argument("--outcome-max-season", type=int, default=2025)
    parser.add_argument("--train-min-class", type=int, default=2014)
    parser.add_argument("--train-max-class", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=ROOT / "data/fantasy_model_2026_v5/fantasy_v5_ablation_metrics.json")
    return parser.parse_args()


def feature_map(frame: pd.DataFrame, include_market: bool) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for position in v5.POSITIONS:
        columns = list(v5.POSITION_FEATURES[position])
        if include_market:
            columns.extend(v5.MARKET_SHARE_FEATURES)
        result[position] = [column for column in dict.fromkeys(columns) if column in frame.columns]
    return result


def score_variant(
    train: pd.DataFrame,
    test: pd.DataFrame,
    name: str,
    features: dict[str, list[str]],
    include_age: bool,
    include_profile_prior: bool,
    exclude_age_replaced_production: bool,
    held_out_class: int,
    train_classes: list[int],
) -> list[dict[str, object]]:
    metrics: list[dict[str, object]] = []
    for position in v5.POSITIONS:
        train_position = train[train["final_position"].eq(position)].copy()
        test_position = test[test["final_position"].eq(position)].copy()
        if len(train_position) < 30 or test_position.empty:
            continue

        train_position, test_position, profile_info = v5.attach_profile_features(
            train_position, test_position, position
        )
        if include_profile_prior:
            train_position, test_position, prior_info = v5.attach_profile_outcome_priors(
                train_position, test_position
            )
        else:
            prior_info = {"feature_columns": []}
        if include_age:
            train_position, test_position, age_info = v5.attach_age_adjusted_features(
                train_position, test_position
            )
        else:
            age_info = {"feature_columns": []}

        excluded = v5.AGE_REPLACED_PRODUCTION_FEATURES if exclude_age_replaced_production else set()
        feature_columns = [
            column for column in (
                *features[position],
                *profile_info["feature_columns"],
                *prior_info["feature_columns"],
                *age_info["feature_columns"],
            )
            if column in train_position.columns and column not in excluded
        ]
        fitted = v5.fit_v4_hurdle(
            train_position, test_position, position, "hgb_hurdle", feature_columns
        )
        predictions, probabilities, useful_probabilities, _, _ = fitted
        for horizon in v5.HORIZONS:
            horizon_train = train_position[train_position[f"horizon_complete_y{horizon}"].astype(bool)].copy()
            if len(horizon_train) < 30:
                horizon_train = train_position
            predicted, probability, useful_probability, _, _, _ = v5.apply_role_support_shrinkage(
                horizon_train,
                test_position,
                position,
                horizon,
                predictions[horizon],
                probabilities[horizon],
                useful_probabilities[horizon],
            )
            predicted, probability, useful_probability, _, _ = v5.apply_experience_shrinkage(
                horizon_train,
                test_position,
                horizon,
                predicted,
                probability,
                useful_probability,
            )
            predicted, probability, useful_probability, _ = v5.apply_position_shrinkage(
                horizon_train,
                position,
                horizon,
                predicted,
                probability,
                useful_probability,
            )
            complete_mask = test_position[f"horizon_complete_y{horizon}"].astype(bool).to_numpy()
            if not complete_mask.any():
                continue
            metric = v5.evaluate_prediction(
                test_position.loc[complete_mask],
                np.asarray(predicted)[complete_mask],
                np.asarray(probability)[complete_mask],
                np.asarray(useful_probability)[complete_mask],
                f"fantasy_points_full_ppr_y{horizon}",
                "hgb_hurdle",
                position,
                horizon,
                held_out_class,
            )
            metric["variant"] = name
            metric["n_train"] = int(len(horizon_train))
            metric["feature_count"] = int(len(feature_columns))
            metric["train_classes"] = ",".join(str(value) for value in train_classes)
            metrics.append(metric)
    return metrics


def main() -> None:
    args = parse_args()
    if args.train_max_class is None:
        args.train_max_class = min(args.outcome_max_season - 1, 2025)
    build_args = argparse.Namespace(
        college_path=args.college_path,
        linkage_path=args.linkage_path,
        nfl_season_path=args.nfl_season_path,
        outcome_min_season=args.outcome_min_season,
        outcome_max_season=args.outcome_max_season,
        score_class=args.train_max_class + 1,
        train_min_class=args.train_min_class,
        train_max_class=args.train_max_class,
        min_current_experience_years=3.0,
    )
    frame = v5.add_market_share_features(
        v5.add_age_trajectory_features(prepare_frame(build_args), args.college_path),
        args.college_path,
    )
    eligible = frame[frame["prospect_eligible"] & frame["final_position"].isin(v5.POSITIONS)].copy()
    variants = {
        "v4_control": dict(include_market=False, include_age=False, include_profile_prior=False, exclude_age_replaced_production=False),
        "age_added": dict(include_market=False, include_age=True, include_profile_prior=False, exclude_age_replaced_production=False),
        "market_added": dict(include_market=True, include_age=False, include_profile_prior=False, exclude_age_replaced_production=False),
        "profile_prior_added": dict(include_market=False, include_age=False, include_profile_prior=True, exclude_age_replaced_production=False),
        "full_v5": dict(include_market=True, include_age=True, include_profile_prior=True, exclude_age_replaced_production=True),
    }
    all_metrics: list[dict[str, object]] = []
    for held_out_class in range(args.train_min_class + 1, args.train_max_class + 1):
        train_classes = list(range(args.train_min_class, held_out_class))
        train = eligible[eligible["class_season"].isin(train_classes)].copy()
        test = eligible[eligible["class_season"].eq(held_out_class)].copy()
        if train.empty or test.empty:
            continue
        print(f"fold {held_out_class}: train={len(train)} test={len(test)}", flush=True)
        for name, settings in variants.items():
            print(f"  {name}", flush=True)
            all_metrics.extend(
                score_variant(
                    train,
                    test,
                    name,
                    feature_map(frame, settings["include_market"]),
                    held_out_class=held_out_class,
                    train_classes=train_classes,
                    **{key: value for key, value in settings.items() if key != "include_market"},
                )
            )

    metrics_frame = pd.DataFrame(all_metrics)
    summary = (
        metrics_frame.groupby(["variant", "position", "horizon"], as_index=False)[
            ["spearman", "mae", "mae_mean_baseline", "top_decile_overlap", "entry_brier", "useful_brier", "feature_count"]
        ].mean(numeric_only=True).round(4)
        if not metrics_frame.empty else pd.DataFrame()
    )
    payload = {
        "description": "Walk-forward HGB feature-family ablation; raw hurdle metrics only.",
        "training_classes": [args.train_min_class, args.train_max_class],
        "score_class": args.train_max_class + 1,
        "metrics": all_metrics,
        "summary": summary.to_dict(orient="records"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(summary.to_string(index=False))
    print(json.dumps({"output": str(args.output), "metric_rows": len(all_metrics)}, indent=2))


if __name__ == "__main__":
    main()
