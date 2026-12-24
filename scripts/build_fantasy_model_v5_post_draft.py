#!/usr/bin/env python3
"""Build the post-draft capital overlay on top of V5 pre-draft predictions.

The pre-draft V5 model remains the foundation. This layer adds actual draft
capital only after it is known and learns how capital updates Year 1-3 fantasy
production and useful-player probability. Historical folds use held-out V5
predictions, so the capital overlay cannot see the held-out class's outcomes
through the pre-draft features.

An optional capital file can score a current class after the draft (or with a
carefully labeled external proxy such as a mock draft). Required columns are
``player_id`` and either ``draft_pick`` for drafted players or ``drafted``
for explicitly marked undrafted players. ``draft_round`` is optional when a
pick is supplied and is inferred from the pick when absent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ("QB", "RB", "WR", "TE")
HORIZONS = (1, 2, 3)
MAX_DRAFT_PICK = 262.0
MODEL_VERSION = "fantasy_post_draft_v1_hgb_capital_overlay_walk_forward"
POST_DRAFT_OVERLAY_WEIGHT = 0.75
POST_DRAFT_MAX_MULTIPLIER = 2.5
POST_DRAFT_ABSOLUTE_BONUS_CAP = 10.0

PRE_DRAFT_FEATURES = [
    "predicted_hgb_hurdle_3yr",
    "predicted_profile_adjusted_3yr",
    "predicted_draft_adjusted_3yr",
    "predicted_hgb_active_3yr",
    "predicted_hgb_ceiling_3yr",
    "probability_hgb_hurdle_entry_y1",
    "probability_profile_adjusted_entry_y1",
    "probability_draft_adjusted_entry_y1",
    "probability_hgb_drafted",
    "ceiling_spread_pct",
    "prediction_disagreement_pct",
    "age_adjusted_early_fp_rate",
    "age_adjusted_final_fp_rate",
    "age_adjusted_peak_fp_rate",
    "final_target_share",
    "final_receiving_yard_share",
    "final_rush_yard_share",
    "final_pass_yard_share",
]
CAPITAL_FEATURES = [
    "drafted_capital_flag",
    "draft_round_model",
    "draft_pick_model",
    "draft_capital_score",
    "draft_capital_score_sq",
    "draft_pick_log",
]
MODEL_FEATURES = PRE_DRAFT_FEATURES + CAPITAL_FEATURES


def json_default(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def normalize_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def infer_round(pick: pd.Series) -> pd.Series:
    pick = pd.to_numeric(pick, errors="coerce")
    return pd.cut(
        pick,
        bins=[0, 32, 64, 100, 140, 180, 220, MAX_DRAFT_PICK + 1],
        labels=[1, 2, 3, 4, 5, 6, 7],
        right=True,
    ).astype(float)


def load_capital_input(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=["player_id", "drafted", "draft_round", "draft_pick"])
    frame = read_table(path).copy()
    rename = {
        "pick": "draft_pick",
        "selection": "draft_pick",
        "draft_selection": "draft_pick",
        "round": "draft_round",
        "is_drafted": "drafted",
    }
    frame = frame.rename(columns={key: value for key, value in rename.items() if key in frame.columns})
    if "player_id" not in frame.columns:
        raise ValueError("Capital input must contain player_id")
    frame["player_id"] = normalize_ids(frame["player_id"])
    if "draft_pick" not in frame.columns:
        frame["draft_pick"] = np.nan
    if "draft_round" not in frame.columns:
        frame["draft_round"] = np.nan
    if "drafted" not in frame.columns:
        frame["drafted"] = pd.to_numeric(frame["draft_pick"], errors="coerce").notna()
    else:
        frame["drafted"] = frame["drafted"].astype("string").str.lower().isin({"true", "1", "yes", "y"})
    return frame[["player_id", "drafted", "draft_round", "draft_pick"]].drop_duplicates("player_id", keep="last")


def attach_capital_features(
    frame: pd.DataFrame,
    capital_input: pd.DataFrame,
    historical: bool,
) -> pd.DataFrame:
    frame = frame.copy()
    frame["player_id"] = normalize_ids(frame["player_id"])
    for column in ("draft_year", "draft_round", "draft_pick"):
        if column not in frame.columns:
            frame[column] = np.nan

    if not capital_input.empty:
        frame = frame.merge(
            capital_input.rename(columns={
                "drafted": "input_drafted",
                "draft_round": "input_draft_round",
                "draft_pick": "input_draft_pick",
            }),
            on="player_id",
            how="left",
        )
        frame["drafted"] = frame["input_drafted"].where(
            frame["input_drafted"].notna(), frame["draft_pick"].notna()
        )
        frame["draft_round"] = frame["input_draft_round"].where(
            frame["input_draft_round"].notna(), frame["draft_round"]
        )
        frame["draft_pick"] = frame["input_draft_pick"].where(
            frame["input_draft_pick"].notna(), frame["draft_pick"]
        )
    else:
        frame["drafted"] = frame["draft_pick"].notna()

    frame["drafted"] = frame["drafted"].fillna(False).astype(bool)
    frame["draft_round"] = pd.to_numeric(frame["draft_round"], errors="coerce")
    frame["draft_pick"] = pd.to_numeric(frame["draft_pick"], errors="coerce")
    frame["draft_round"] = frame["draft_round"].where(
        frame["draft_round"].notna(), infer_round(frame["draft_pick"])
    )

    # Historical players with an NFL identity but no draft record are the
    # observed UDFA route. Unresolved identities are excluded from training.
    if historical:
        has_identity = frame.get("has_nfl_identity", pd.Series(False, index=frame.index)).astype(bool)
        frame["draft_status_known"] = frame["draft_pick"].notna() | (
            has_identity & frame["draft_pick"].isna()
        )
    else:
        frame["draft_status_known"] = frame["input_drafted"].notna() if "input_drafted" in frame else frame["draft_pick"].notna()

    # Undrafted players get an explicit zero-capital route rather than a
    # missing value. This lets the post-draft model learn drafted vs UDFA.
    frame["drafted_capital_flag"] = frame["drafted"].astype(float)
    frame["draft_round_model"] = frame["draft_round"].fillna(8.0).clip(lower=1.0, upper=8.0)
    frame["draft_pick_model"] = frame["draft_pick"].fillna(MAX_DRAFT_PICK + 1).clip(
        lower=1.0, upper=MAX_DRAFT_PICK + 1
    )
    frame["draft_capital_score"] = np.where(
        frame["drafted"],
        (MAX_DRAFT_PICK + 1.0 - frame["draft_pick_model"]) / MAX_DRAFT_PICK,
        0.0,
    )
    frame["draft_capital_score_sq"] = frame["draft_capital_score"] ** 2
    frame["draft_pick_log"] = np.log1p(frame["draft_pick_model"])
    return frame.drop(
        columns=["input_drafted", "input_draft_round", "input_draft_pick"],
        errors="ignore",
    )


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in MODEL_FEATURES if column in frame.columns]


def fit_post_draft_regressor(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    features: list[str],
) -> np.ndarray:
    fit_train = train[train[target].notna()].copy()
    target_values = pd.to_numeric(fit_train[target], errors="coerce").clip(lower=0.0)
    if len(fit_train) < 30 or target_values.nunique() < 3:
        return np.repeat(float(target_values.mean()) if len(target_values) else 0.0, len(test))
    # The capital overlay is deliberately low variance: preserve the
    # horizon-specific V5 forecast and learn a smooth residual adjustment from
    # draft capital. A flexible HGB regressor over all college features tended
    # to relearn the pre-draft model and hurt WR calibration.
    capital_features = [column for column in features if column in {
        "drafted_capital_flag", "draft_capital_score", "draft_capital_score_sq"
    }]
    horizon_feature = next(
        (column for column in features if column.startswith("predicted_draft_adjusted_hurdle_y")
         and column.endswith(target.rsplit("_y", 1)[-1])),
        None,
    )
    overlay_features = [column for column in [horizon_feature, *capital_features] if column]
    if len(overlay_features) < 2:
        overlay_features = features
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=20.0)),
    ])
    model.fit(fit_train[overlay_features], np.log1p(target_values))
    predicted = np.expm1(model.predict(test[overlay_features]))
    cap = max(float(target_values.quantile(0.99) * 1.10), 1.0)
    return np.clip(predicted, 0.0, cap)


def fit_post_draft_probability(train: pd.DataFrame, test: pd.DataFrame, target: str, features: list[str]) -> np.ndarray:
    target_values = train[target].fillna(False).astype(bool)
    if target_values.nunique() < 2 or target_values.sum() < 8 or (~target_values).sum() < 8:
        return np.repeat(float(target_values.mean()) if len(target_values) else 0.0, len(test))
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_leaf_nodes=8,
            l2_regularization=5.0, min_samples_leaf=15, random_state=37,
        )),
    ])
    model.fit(train[features], target_values.astype(int))
    return np.clip(model.predict_proba(test[features])[:, 1], 0.0, 1.0)


def spearman(actual: pd.Series, predicted: pd.Series) -> float | None:
    if len(actual) < 3 or actual.nunique() < 2 or predicted.nunique() < 2:
        return None
    value = actual.rank().corr(predicted.rank())
    return float(value) if pd.notna(value) else None


def score_fold(train: pd.DataFrame, test: pd.DataFrame, held_out_class: int) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    key_columns = ["player_id", "final_position", "class_season"]
    capital_columns = [
        "drafted", "draft_status_known", "drafted_capital_flag", "draft_round_model",
        "draft_pick_model", "draft_capital_score", "draft_capital_score_sq", "draft_pick_log",
        "draft_round", "draft_pick",
    ]
    output = test[key_columns + [column for column in capital_columns if column in test.columns]].copy()
    output["post_draft_available"] = False
    metrics: list[dict[str, object]] = []

    for position in POSITIONS:
        train_pos = train[train["final_position"].eq(position) & train["draft_status_known"]].copy()
        test_pos = test[test["final_position"].eq(position) & test["draft_status_known"]].copy()
        if len(train_pos) < 30 or test_pos.empty:
            continue
        features = feature_columns(train_pos)
        if len(features) < 4:
            continue
        row_mask = output["final_position"].eq(position) & output["player_id"].isin(test_pos["player_id"])
        output.loc[row_mask, "post_draft_available"] = True

        useful_probability = fit_post_draft_probability(
            train_pos, test_pos, "fantasy_useful_y3", features
        )
        output.loc[row_mask, "probability_post_draft_useful_y3"] = useful_probability
        for horizon in HORIZONS:
            complete = test_pos[f"horizon_complete_y{horizon}"].astype(bool)
            train_horizon = train_pos[train_pos[f"horizon_complete_y{horizon}"].astype(bool)].copy()
            if len(train_horizon) < 30:
                train_horizon = train_pos
            target = f"fantasy_points_full_ppr_y{horizon}"
            regression_features = [
                *features,
                f"predicted_draft_adjusted_hurdle_y{horizon}",
            ]
            raw_predicted = fit_post_draft_regressor(train_horizon, test_pos, target, regression_features)
            pre_prediction = pd.to_numeric(
                test_pos[f"predicted_draft_adjusted_hurdle_y{horizon}"], errors="coerce"
            ).fillna(0.0).clip(lower=0.0).to_numpy()
            capped_raw = np.minimum(
                raw_predicted,
                pre_prediction * POST_DRAFT_MAX_MULTIPLIER + POST_DRAFT_ABSOLUTE_BONUS_CAP,
            )
            predicted = (
                (1.0 - POST_DRAFT_OVERLAY_WEIGHT) * pre_prediction
                + POST_DRAFT_OVERLAY_WEIGHT * capped_raw
            )
            output.loc[row_mask, f"predicted_post_draft_raw_y{horizon}"] = raw_predicted
            output.loc[row_mask, f"predicted_post_draft_y{horizon}"] = predicted
            complete = complete & test_pos[target].notna() & test_pos[
                f"predicted_draft_adjusted_hurdle_y{horizon}"
            ].notna()
            if complete.any():
                actual = pd.to_numeric(test_pos.loc[complete, target], errors="coerce").clip(lower=0.0)
                predicted_complete = pd.Series(predicted, index=test_pos.index).loc[complete]
                pre = pd.to_numeric(test_pos.loc[complete, "predicted_draft_adjusted_hurdle_y" + str(horizon)], errors="coerce")
                metrics.append({
                    "model": "post_draft_capital_overlay",
                    "position": position,
                    "horizon": horizon,
                    "held_out_class": held_out_class,
                    "n_train": int(len(train_horizon)),
                    "n_test": int(len(actual)),
                    "drafted_rate": float(test_pos.loc[complete, "drafted"].mean()),
                    "post_draft_spearman": spearman(actual, predicted_complete),
                    "pre_draft_spearman": spearman(actual, pre),
                    "post_draft_mae": float(np.mean(np.abs(actual.to_numpy() - predicted_complete.to_numpy()))),
                    "pre_draft_mae": float(np.mean(np.abs(actual.to_numpy() - pre.to_numpy()))),
                    "entry_brier": None,
                    "useful_brier": None,
                })
        entry_probability = fit_post_draft_probability(train_pos, test_pos, "nfl_entry_y1", features)
        output.loc[row_mask, "probability_post_draft_entry_y1"] = entry_probability

    return output, metrics


def add_post_draft_fields(base: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    output = base.copy()
    key = ["player_id", "final_position", "class_season"]
    fields = [column for column in scored.columns if column not in key]
    output = output.merge(scored[key + fields], on=key, how="left", suffixes=("", "_post"))
    for column in fields:
        post_column = f"{column}_post"
        if post_column in output.columns:
            output[column] = output[post_column].where(output[post_column].notna(), output.get(column))
            output = output.drop(columns=[post_column])
    output["post_draft_status"] = np.select(
        [output.get("post_draft_available", pd.Series(False, index=output.index)).fillna(False)],
        ["capital_available"],
        default="pre_draft_only",
    )
    output["predicted_post_draft_3yr"] = output[
        [f"predicted_post_draft_y{horizon}" for horizon in HORIZONS]
    ].sum(axis=1, min_count=1)
    output["post_draft_multiplier"] = output["predicted_post_draft_3yr"].div(
        pd.to_numeric(output.get("predicted_draft_adjusted_3yr"), errors="coerce").replace(0.0, np.nan)
    )
    return output


def add_post_draft_grades(output: pd.DataFrame) -> pd.DataFrame:
    output = output.copy()
    output["fantasy_grade_post_draft"] = np.nan
    for position in POSITIONS:
        historical = output[
            output["prediction_set"].eq("loso")
            & output["final_position"].eq(position)
            & output["predicted_post_draft_3yr"].notna()
        ]["predicted_post_draft_3yr"]
        current = output[
            output["prediction_set"].eq("current_class")
            & output["final_position"].eq(position)
            & output["post_draft_available"].fillna(False)
        ]
        if current.empty:
            continue
        ranks = current["predicted_post_draft_3yr"].rank(pct=True) * 100.0
        if not historical.empty:
            # Use the historical post-draft distribution as the reference
            # distribution, avoiding a current-class-only grade scale.
            values = current["predicted_post_draft_3yr"].to_numpy()
            hist = historical.to_numpy()
            percentile = np.searchsorted(np.sort(hist), values, side="right") / len(hist) * 100.0
            output.loc[current.index, "fantasy_grade_post_draft"] = percentile
        else:
            output.loc[current.index, "fantasy_grade_post_draft"] = ranks.to_numpy()
    output["fantasy_grade_post_draft"] = output["fantasy_grade_post_draft"].round(1)
    output["post_draft_board_score_3yr"] = output["predicted_post_draft_3yr"]
    output["post_draft_primary_board_model"] = "post_draft_capital_overlay"
    output["post_draft_board_eligible"] = (
        output["prediction_set"].eq("current_class")
        & output.get("current_prospect_eligible", pd.Series(False, index=output.index)).astype(bool)
        & output["post_draft_available"].fillna(False)
        & output["fantasy_grade_post_draft"].ge(50.0)
    )
    output["post_draft_rank"] = np.nan
    board = output["post_draft_board_eligible"]
    output.loc[board, "post_draft_rank"] = output.loc[board].groupby("final_position")[
        "post_draft_board_score_3yr"
    ].rank(method="first", ascending=False)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/fantasy_model_2026_v5")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--score-class", type=int, default=2026)
    parser.add_argument("--draft-capital-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.input_dir / "fantasy_v5_predictions.parquet"
    target_path = args.input_dir / "fantasy_v5_outcome_targets.parquet"
    metrics_path = args.input_dir / "fantasy_v5_metrics.json"
    predictions = pd.read_parquet(prediction_path)
    targets = pd.read_parquet(target_path)
    target_columns = [
        "player_id", "final_position", "draft_year", "draft_round", "draft_pick", "has_nfl_identity",
        "nfl_entry_y1", "fantasy_useful_y3", "horizon_complete_y1", "horizon_complete_y2", "horizon_complete_y3",
        "fantasy_points_full_ppr_y1", "fantasy_points_full_ppr_y2", "fantasy_points_full_ppr_y3",
    ]
    target_columns = [column for column in target_columns if column in targets.columns]
    merged = predictions.merge(
        targets[target_columns], on=["player_id", "final_position"], how="left", suffixes=("", "_target")
    )
    for column in target_columns:
        if column in {"player_id", "final_position"}:
            continue
        target_column = f"{column}_target"
        if target_column in merged.columns:
            if column not in merged.columns:
                merged[column] = merged[target_column]
            else:
                merged[column] = merged[column].where(merged[column].notna(), merged[target_column])
            merged = merged.drop(columns=[target_column])

    capital_input = load_capital_input(args.draft_capital_path)
    historical = attach_capital_features(
        merged[merged["prediction_set"].eq("loso")].copy(), capital_input.iloc[0:0], historical=True
    )
    current = attach_capital_features(
        merged[merged["prediction_set"].eq("current_class")].copy(), capital_input, historical=False
    )
    historical = historical[historical["draft_status_known"].astype(bool)].copy()
    current = current.copy()

    predictions_by_class: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    validation_classes = sorted(pd.to_numeric(historical["class_season"], errors="coerce").dropna().astype(int).unique())
    for held_out_class in validation_classes:
        train = historical[historical["class_season"].lt(held_out_class)].copy()
        test = historical[historical["class_season"].eq(held_out_class)].copy()
        if train.empty or test.empty:
            continue
        scored, metrics = score_fold(train, test, held_out_class)
        predictions_by_class.append(scored)
        metric_rows.extend(metrics)

    current_scored = pd.DataFrame(columns=["player_id", "final_position", "class_season"])
    if not current.empty and current["draft_status_known"].astype(bool).any():
        current_scored, _ = score_fold(historical, current, args.score_class)

    scored = pd.concat(predictions_by_class + ([current_scored] if not current_scored.empty else []), ignore_index=True)
    output = add_post_draft_grades(add_post_draft_fields(merged, scored))
    output["post_draft_model_version"] = MODEL_VERSION
    output.to_parquet(output_dir / "fantasy_v5_post_draft_predictions.parquet", index=False, compression="zstd")

    current_board = output[output["post_draft_board_eligible"]].copy()
    current_board["board_rank"] = current_board["post_draft_rank"]
    current_board["primary_board_model"] = "post_draft_capital_overlay"
    current_board["primary_board_score_3yr"] = current_board["predicted_post_draft_3yr"]
    current_board["risk_adjusted_score_3yr"] = current_board["predicted_post_draft_3yr"]
    current_board["fantasy_grade_risk_adjusted"] = current_board["fantasy_grade_post_draft"]
    board_columns = [
        column for column in [
            "player_id", "athlete_name", "final_position", "class_season", "post_draft_status",
            "draft_year", "draft_round", "draft_pick", "draft_capital_score",
            "board_rank", "board_tier", "board_signal", "uncertainty_band", "primary_board_model",
            "primary_board_score_3yr", "risk_adjusted_score_3yr", "fantasy_grade_risk_adjusted",
            "fantasy_grade_active", "fantasy_grade_absolute", "fantasy_grade_ceiling",
            "post_draft_rank", "fantasy_grade_post_draft", "predicted_post_draft_3yr",
            "predicted_post_draft_y1", "predicted_post_draft_y2", "predicted_post_draft_y3",
            "post_draft_multiplier", "probability_post_draft_entry_y1", "probability_post_draft_useful_y3",
            "predicted_draft_adjusted_3yr", "fantasy_grade_draft_adjusted",
        ] if column in current_board.columns
    ]
    current_board.sort_values(["final_position", "post_draft_rank"], ascending=[True, True])[board_columns].to_csv(
        output_dir / f"fantasy_v5_{args.score_class}_post_draft_board.csv", index=False
    )

    base_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    base_metrics.update({
        "model_version": MODEL_VERSION,
        "primary_board_model": "post_draft_capital_overlay",
        "post_draft_model_version": MODEL_VERSION,
        "post_draft_feature_contract": {
            "pre_draft_features": PRE_DRAFT_FEATURES,
            "capital_features": CAPITAL_FEATURES,
            "capital_input": str(args.draft_capital_path) if args.draft_capital_path else None,
        },
        "post_draft_overlay_weight": POST_DRAFT_OVERLAY_WEIGHT,
        "post_draft_max_multiplier": POST_DRAFT_MAX_MULTIPLIER,
        "post_draft_absolute_bonus_cap": POST_DRAFT_ABSOLUTE_BONUS_CAP,
        "post_draft_training_rows": int(len(historical)),
        "post_draft_current_rows": int(current["draft_status_known"].sum()) if not current.empty else 0,
        "post_draft_board_rows": int(len(current_board)),
        "post_draft_metrics": metric_rows,
        "post_draft_summary": (
            pd.DataFrame(metric_rows).groupby(["position", "horizon"])[
                ["post_draft_spearman", "pre_draft_spearman", "post_draft_mae", "pre_draft_mae"]
            ].mean(numeric_only=True).reset_index().round(4).to_dict(orient="records")
            if metric_rows else []
        ),
    })
    (output_dir / "fantasy_v5_post_draft_metrics.json").write_text(
        json.dumps(base_metrics, indent=2, default=json_default)
    )
    print(json.dumps({
        "predictions": str(output_dir / "fantasy_v5_post_draft_predictions.parquet"),
        "board": str(output_dir / f"fantasy_v5_{args.score_class}_post_draft_board.csv"),
        "post_draft_training_rows": int(len(historical)),
        "post_draft_current_rows": int(current["draft_status_known"].sum()) if not current.empty else 0,
        "post_draft_board_rows": int(len(current_board)),
        "metric_rows": len(metric_rows),
    }, indent=2, default=json_default))


if __name__ == "__main__":
    main()
