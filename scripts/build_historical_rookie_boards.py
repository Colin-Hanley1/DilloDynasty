#!/usr/bin/env python3
"""Build leakage-safe historical rookie boards from rolling snapshots.

Each historical class is scored with models trained only on earlier classes.
The board includes every drafted player, undrafted players who entered the NFL,
and a small model-selected UDFA watch list. NFL outcomes are retained as
display-only labels and never enter the ranking score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "fantasy_model_rolling" / "prospect_snapshots.parquet"
DEFAULT_OUTPUT = ROOT / "data" / "fantasy_model_rolling" / "historical_rookie_boards.json"
CAPITAL_OVERLAY_WEIGHT = 0.75
CAPITAL_MAX_MULTIPLIER = 2.5
CAPITAL_MIN_MULTIPLIER = 0.35
MAX_DRAFT_PICK = 262.0

import sys

sys.path.insert(0, str(ROOT / "scripts"))

from build_rolling_prospect_model import POSITIONS, fit_stage_position  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-class", type=int, default=2015)
    parser.add_argument("--max-class", type=int, default=2025)
    parser.add_argument("--udfa-per-position", type=int, default=8)
    return parser.parse_args()


def clean_value(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def final_class_rows(snapshots: pd.DataFrame) -> pd.DataFrame:
    frame = snapshots.copy()
    frame["class_season"] = pd.to_numeric(frame["class_season"], errors="coerce")
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame = frame.sort_values(["player_id", "class_season", "season"])
    return frame.groupby(["player_id", "class_season"], as_index=False).tail(1).copy()


def score_class(snapshots: pd.DataFrame, class_rows: pd.DataFrame, class_season: int) -> pd.DataFrame:
    training = snapshots[
        snapshots["class_season"].lt(class_season)
        & snapshots["future_3yr_complete"].eq(True)
    ].copy()
    if len(training) < 100:
        return pd.DataFrame()
    score = class_rows[class_rows["class_season"].eq(class_season)].copy()
    predictions = []
    for position in POSITIONS:
        stages = sorted(score.loc[score["position"].eq(position), "model_stage"].dropna().astype(int).unique())
        for stage in stages:
            output, _ = fit_stage_position(position, stage, training, score)
            if not output.empty:
                predictions.append(output)
    if not predictions:
        return pd.DataFrame()
    return pd.concat(predictions, ignore_index=True)


def capital_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    pre_score = pd.to_numeric(frame.get("primary_board_score_3yr"), errors="coerce").fillna(0.0).clip(lower=0.0)
    pre_entry = pd.to_numeric(frame.get("probability_hgb_hurdle_entry_3yr"), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    drafted = frame.get("drafted", pd.Series(False, index=frame.index)).map(lambda value: bool(value)).astype(float)
    draft_pick = pd.to_numeric(frame.get("draft_pick"), errors="coerce")
    draft_round = pd.to_numeric(frame.get("draft_round"), errors="coerce")
    pick_model = draft_pick.fillna(MAX_DRAFT_PICK + 1.0).clip(1.0, MAX_DRAFT_PICK + 1.0)
    round_model = draft_round.fillna(8.0).clip(1.0, 8.0)
    capital_score = np.where(drafted.eq(1.0), (MAX_DRAFT_PICK + 1.0 - pick_model) / MAX_DRAFT_PICK, 0.0)
    out["pre_score_log"] = np.log1p(pre_score)
    out["pre_entry"] = pre_entry
    out["drafted_capital_flag"] = drafted
    out["draft_round_model"] = round_model
    out["draft_capital_score"] = capital_score
    out["draft_capital_score_sq"] = np.square(capital_score)
    out["draft_pick_log"] = np.log1p(pick_model)
    return out


def fit_capital_overlay(training_predictions: pd.DataFrame, score: pd.DataFrame) -> pd.DataFrame:
    out = score.copy()
    out["capital_model_available"] = False
    out["capital_model_training_rows"] = 0
    out["capital_adjusted_score"] = pd.to_numeric(out["primary_board_score_3yr"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["capital_adjustment"] = 0.0
    out["capital_adjusted_entry_3yr"] = pd.to_numeric(out["probability_hgb_hurdle_entry_3yr"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    if training_predictions.empty:
        return out
    for position in POSITIONS:
        train = training_predictions[
            training_predictions["position"].eq(position)
            & training_predictions.get("future_3yr_complete", pd.Series(False, index=training_predictions.index)).astype(bool)
        ].copy()
        test = out[out["position"].eq(position)].copy()
        if len(train) < 40 or test.empty:
            continue
        train_base = pd.to_numeric(train["primary_board_score_3yr"], errors="coerce").fillna(0.0).clip(lower=0.0)
        target = pd.to_numeric(train["future_3yr_ppr"], errors="coerce")
        valid = target.notna() & train_base.notna()
        train = train.loc[valid].copy()
        train_base = train_base.loc[valid]
        target = target.loc[valid].clip(lower=0.0)
        if len(train) < 40:
            continue
        features = list(capital_features(train).columns)
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                max_iter=180, learning_rate=0.045, max_leaf_nodes=7, l2_regularization=2.0,
                random_state=41,
            )),
        ])
        residual = np.log1p(target.to_numpy()) - np.log1p(train_base.to_numpy())
        model.fit(capital_features(train)[features], residual)
        test_base = pd.to_numeric(test["primary_board_score_3yr"], errors="coerce").fillna(0.0).clip(lower=0.0)
        residual_prediction = model.predict(capital_features(test)[features])
        raw_adjusted = np.expm1(np.log1p(test_base.to_numpy()) + CAPITAL_OVERLAY_WEIGHT * residual_prediction).clip(0.0)
        adjusted = np.clip(
            raw_adjusted,
            test_base.to_numpy() * CAPITAL_MIN_MULTIPLIER,
            test_base.to_numpy() * CAPITAL_MAX_MULTIPLIER,
        )
        row_index = test.index
        out.loc[row_index, "capital_adjusted_score"] = adjusted
        out.loc[row_index, "capital_adjustment"] = adjusted - test_base.to_numpy()
        out.loc[row_index, "capital_model_available"] = True
        out.loc[row_index, "capital_model_training_rows"] = len(train)

        train_entry = train["nfl_entry_3yr"].astype(bool)
        if train_entry.nunique() >= 2 and train_entry.sum() >= 8 and (~train_entry).sum() >= 8:
            entry_model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingClassifier(
                    max_iter=140, learning_rate=0.05, max_leaf_nodes=7, l2_regularization=2.0,
                    random_state=41,
                )),
            ])
            entry_model.fit(capital_features(train)[features], train_entry.astype(int))
            out.loc[row_index, "capital_adjusted_entry_3yr"] = entry_model.predict_proba(capital_features(test)[features])[:, 1]
    out["capital_adjusted_score"] = pd.to_numeric(out["capital_adjusted_score"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["capital_adjustment"] = pd.to_numeric(
        out.get("capital_adjustment", pd.Series(0.0, index=out.index)), errors="coerce"
    ).fillna(0.0)
    return out


def select_rows(predictions: pd.DataFrame, udfa_per_position: int) -> pd.DataFrame:
    out = predictions.copy()
    out["drafted"] = out["drafted"].fillna(False).astype(bool)
    out["nfl_entry_y1"] = out["nfl_entry_y1"].fillna(False).astype(bool)
    out["nfl_entry_3yr"] = out["nfl_entry_3yr"].fillna(False).astype(bool)
    out["_undrafted_model_rank"] = (
        out.loc[~out["drafted"]]
        .groupby("position")["primary_board_score_3yr"]
        .rank(method="first", ascending=False)
    )
    actual_nfl = (~out["drafted"]) & (out["nfl_entry_y1"] | out["nfl_entry_3yr"])
    model_udfa = (~out["drafted"]) & out["_undrafted_model_rank"].le(udfa_per_position)
    out["historical_inclusion"] = np.select(
        [out["drafted"], actual_nfl, model_udfa],
        ["Drafted", "Notable UDFA · NFL entrant", "UDFA model watch"],
        default="Excluded",
    )
    out = out[out["historical_inclusion"].ne("Excluded")].copy()
    out = out.sort_values("primary_board_score_3yr", ascending=False, na_position="last")
    out["board_rank"] = np.arange(1, len(out) + 1)
    out["position_rank"] = out.groupby("position")["primary_board_score_3yr"].rank(method="first", ascending=False)
    if len(out) > 1:
        out["historical_grade"] = (100.0 * (1.0 - (out["board_rank"] - 1) / (len(out) - 1))).round(1)
    else:
        out["historical_grade"] = 100.0
    out["historical_board"] = True
    out["historical_rank_driver"] = "walk-forward pre-draft rolling snapshot score"
    out["capital_board_rank"] = out["capital_adjusted_score"].rank(method="first", ascending=False)
    if len(out) > 1:
        out["capital_adjusted_grade"] = (100.0 * (1.0 - (out["capital_board_rank"] - 1) / (len(out) - 1))).round(1)
    else:
        out["capital_adjusted_grade"] = 100.0
    return out


def output_row(row: pd.Series) -> dict[str, object]:
    fields = [
        "player_id", "athlete_name", "school", "position", "class_season", "season", "college_year",
        "model_stage", "experience_display_value", "height_in", "weight_lbs", "headshot_url", "headshot_alt",
        "board_rank", "position_rank", "historical_grade", "primary_board_score_3yr", "risk_adjusted_score_3yr",
        "probability_hgb_drafted", "draftability_score", "probability_hgb_hurdle_entry_y1",
        "probability_hgb_hurdle_entry_3yr", "predicted_snapshot_expected_ppg_3yr", "predicted_snapshot_expected_3yr",
        "predicted_snapshot_conditional_3yr", "predicted_snapshot_ceiling_3yr", "confidence_factor",
        "capital_model_available", "capital_model_training_rows", "capital_adjusted_score", "capital_adjustment",
        "capital_adjusted_entry_3yr", "capital_board_rank", "capital_adjusted_grade",
        "drafted", "draft_year", "draft_round", "draft_pick", "rookie_season", "historical_inclusion",
        "nfl_entry_y1", "nfl_entry_3yr", "nfl_games_y1", "nfl_ppg_y1", "nfl_points_y1", "future_3yr_complete", "future_3yr_games",
        "future_3yr_ppg", "future_3yr_ppr", "current_games", "current_fp_per_game", "current_opportunity_per_game",
        "current_opportunity", "current_team_opportunity_share", "current_position_epa_per_play", "current_explosive_rate",
        "current_yards_per_attempt", "current_yards_per_carry", "current_yards_per_target", "current_yards_per_opportunity",
        "current_pass_yard_share", "current_rush_yard_share", "current_receiving_yard_share", "team_fpi", "team_epa_offense",
        "recruiting_stars", "recruiting_composite", "recruiting_national_rank", "age_at_snapshot", "date_of_birth",
    ]
    return {field: clean_value(row.get(field)) for field in fields}


def build(args: argparse.Namespace) -> dict[str, object]:
    snapshots = pd.read_parquet(args.input)
    snapshots["class_season"] = pd.to_numeric(snapshots["class_season"], errors="coerce")
    snapshots["season"] = pd.to_numeric(snapshots["season"], errors="coerce")
    final_rows = final_class_rows(snapshots)
    available = sorted(
        int(value)
        for value in final_rows["class_season"].dropna().unique()
        if args.min_class <= int(value) <= args.max_class
    )
    classes = []
    all_rows = []
    scored_history = []
    for class_season in available:
        predictions = score_class(snapshots, final_rows, class_season)
        if predictions.empty:
            continue
        predictions = fit_capital_overlay(pd.concat(scored_history, ignore_index=True) if scored_history else pd.DataFrame(), predictions)
        scored_history.append(predictions)
        selected = select_rows(predictions, args.udfa_per_position)
        rows = [output_row(row) for _, row in selected.iterrows()]
        classes.append({
            "class_season": class_season,
            "row_count": len(rows),
            "drafted_count": int(selected["drafted"].sum()),
            "notable_udfa_count": int((~selected["drafted"]).sum()),
            "training_class_max": class_season - 1,
        })
        all_rows.extend(rows)
        print(json.dumps({"class_season": class_season, "rows": len(rows)}), flush=True)
    payload = {
        "model_version": "historical_rookie_walk_forward_capital_overlay_v1",
        "ranking_rule": "Fit each class using completed outcomes from earlier classes only; rank by pre-draft rolling snapshot score.",
        "undrafted_rule": f"Include undrafted NFL entrants plus the top {args.udfa_per_position} model UDFA candidates per position.",
        "capital_model_rule": "Post-draft overlay learns the residual between pre-draft score and three-year PPR from actual draft capital; it is trained only on earlier completed classes.",
        "classes": classes,
        "rows": all_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "classes": len(classes), "rows": len(all_rows)}, indent=2))
    return payload


if __name__ == "__main__":
    build(parse_args())
