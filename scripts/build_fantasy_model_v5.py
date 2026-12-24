#!/usr/bin/env python3
"""Build the V5 expected-value and ceiling fantasy model.

V5 is intentionally separate from V4. It keeps the pre-draft feature contract
and walk-forward validation, but removes Ridge blending from the primary score.
It emits two distinct production views:

* an HGB hurdle expected-value score; and
* an HGB conditional-productive score plus quantile ceiling score for
  separating talent/opportunity from the probability of reaching the NFL.

The board grade, ceiling grade, and uncertainty band are kept separate so a
player can be both a high-confidence prospect and a high-ceiling prospect
without forcing those ideas into one label.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fantasy_model_v2 import (  # noqa: E402
    HORIZONS,
    POSITIONS,
    USEFUL_THRESHOLDS,
    add_historical_calibration,
    apply_experience_shrinkage,
    apply_position_shrinkage,
    apply_role_support_shrinkage,
    evaluate_prediction,
    fit_conditional_production,
    empirical_percentile,
    fit_binary_probability,
    spearman,
)
from build_fantasy_model_v4 import (  # noqa: E402
    POSITION_FEATURES,
    attach_profile_features,
    fit_v4_hurdle,
    normalize_ids,
    output_meta,
    prepare_frame,
)


MODEL_VERSION = "fantasy_production_v5_hgb_expected_quantile_ceiling_walk_forward_conservative_draftability_gate"
BOARD_GRADE_MIN = 50.0
CEILING_QUANTILE = 0.75
QUANTILE_CONFIG = {
    "loss": "quantile",
    "quantile": CEILING_QUANTILE,
    "max_iter": 160,
    "learning_rate": 0.05,
    "max_leaf_nodes": 8,
    "l2_regularization": 5.0,
    "min_samples_leaf": 20,
}
AGE_TRAJECTORY_COLUMNS = [
    "model_age_at_final", "age_at_final_imputed_flag", "first_college_age_est",
    "peak_college_age_est", "early_college_fp_per_game", "college_fp_rate_slope",
    "age_minus_22", "age_x_final_fp_rate", "age_x_peak_fp_rate",
    "age_adjusted_early_fp_rate",
    "age_adjusted_final_fp_rate", "age_adjusted_peak_fp_rate",
    "age_adjusted_last_two_fp_rate",
]
AGE_REPLACED_PRODUCTION_FEATURES = {
    "early_college_fp_per_game",
    "age_x_final_fp_rate",
    "age_x_peak_fp_rate",
    "final_college_fp_full_ppr_per_game",
    "peak_college_fp_full_ppr_per_game",
    "last_two_college_fp_full_ppr_per_game",
    "final_vs_peak_college_fp_per_game",
}
PROFILE_PRIOR_FEATURES = [
    "profile_prior_entry_y1", "profile_prior_useful_y3",
    "profile_prior_3yr_mean", "profile_prior_support_n",
]
PROFILE_PRIOR_STRENGTH = 20.0
PROFILE_PRIOR_WEIGHT = 0.50
DRAFTABILITY_WEIGHT = 0.70
MARKET_SHARE_FEATURES = [
    "final_pass_attempt_share", "final_rush_attempt_share", "final_target_share",
    "final_reception_share", "final_receiving_yard_share", "final_rush_yard_share",
    "final_team_opportunity_share", "final_rush_role_share", "final_receive_role_share",
    "final_pass_yard_share", "final_pass_touchdown_share", "final_rush_touchdown_share",
    "final_receiving_touchdown_share", "final_team_pass_yards", "final_team_pass_touchdowns",
    "final_team_rush_yards", "final_team_rush_touchdowns", "final_team_receiving_yards",
    "final_team_receiving_touchdowns", "career_pass_yard_share", "career_pass_touchdown_share",
    "career_rush_yard_share", "career_rush_touchdown_share", "career_receiving_yard_share",
    "career_receiving_touchdown_share", "last_two_pass_yard_share", "last_two_pass_touchdown_share",
    "last_two_rush_yard_share", "last_two_rush_touchdown_share", "last_two_receiving_yard_share",
    "last_two_receiving_touchdown_share", "final_pass_yard_share_change", "final_receiving_yard_share_change",
]


def build_market_share_features(college: pd.DataFrame) -> pd.DataFrame:
    """Build player market share and team-volume context through final season."""
    frame = college.copy()
    frame["player_id"] = normalize_ids(frame["player_id"])
    stat_columns = [
        "games", "pass_attempts", "pass_yards", "pass_touchdowns", "rush_attempts",
        "rush_yards", "rush_touchdowns", "targets", "receptions", "receiving_yards",
        "receiving_touchdowns",
    ]
    for column in stat_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    player_team = frame.groupby(["player_id", "season", "team_id"], as_index=False)[stat_columns].sum()
    team = frame.groupby(["season", "team_id"], as_index=False)[stat_columns].sum()
    team = team.rename(columns={column: f"team_{column}" for column in stat_columns})
    player_team = player_team.merge(team, on=["season", "team_id"], how="left")
    share_pairs = {
        "pass_yard_share": ("pass_yards", "team_pass_yards"),
        "pass_touchdown_share": ("pass_touchdowns", "team_pass_touchdowns"),
        "rush_yard_share": ("rush_yards", "team_rush_yards"),
        "rush_touchdown_share": ("rush_touchdowns", "team_rush_touchdowns"),
        "receiving_yard_share": ("receiving_yards", "team_receiving_yards"),
        "receiving_touchdown_share": ("receiving_touchdowns", "team_receiving_touchdowns"),
    }
    for output_name, (player_column, team_column) in share_pairs.items():
        player_team[output_name] = player_team[player_column].div(
            player_team[team_column].replace(0.0, np.nan)
        )

    records: list[dict[str, object]] = []
    for player_id, rows in player_team.sort_values("season").groupby("player_id", sort=False):
        final_season = rows["season"].max()
        final_rows = rows[rows["season"].eq(final_season)].copy()
        last_two_rows = rows[rows["season"].ge(final_season - 1)].copy()
        weights = rows["pass_attempts"] + rows["rush_attempts"] + rows["targets"]
        final_weights = weights.loc[final_rows.index].clip(lower=1.0)
        last_two_weights = weights.loc[last_two_rows.index].clip(lower=1.0)
        record: dict[str, object] = {"player_id": player_id}
        for output_name, (player_column, _) in share_pairs.items():
            values = pd.to_numeric(rows[output_name], errors="coerce")
            final_values = pd.to_numeric(final_rows[output_name], errors="coerce")
            last_two_values = pd.to_numeric(last_two_rows[output_name], errors="coerce")
            valid = values.notna()
            final_valid = final_values.notna()
            last_two_valid = last_two_values.notna()
            record[f"career_{output_name}"] = float(
                np.average(values[valid], weights=weights.loc[values.index][valid]) if valid.any() else np.nan
            )
            record[f"final_{output_name}"] = float(
                np.average(final_values[final_valid], weights=final_weights.loc[final_values.index][final_valid])
                if final_valid.any() else np.nan
            )
            record[f"last_two_{output_name}"] = float(
                np.average(last_two_values[last_two_valid], weights=last_two_weights.loc[last_two_values.index][last_two_valid])
                if last_two_valid.any() else np.nan
            )
        for source_column, output_name in (
            ("team_pass_yards", "final_team_pass_yards"),
            ("team_pass_touchdowns", "final_team_pass_touchdowns"),
            ("team_rush_yards", "final_team_rush_yards"),
            ("team_rush_touchdowns", "final_team_rush_touchdowns"),
            ("team_receiving_yards", "final_team_receiving_yards"),
            ("team_receiving_touchdowns", "final_team_receiving_touchdowns"),
        ):
            record[output_name] = float(final_rows[source_column].sum())
        record["final_pass_yard_share_change"] = (
            record.get("final_pass_yard_share", np.nan) - record.get("career_pass_yard_share", np.nan)
        )
        record["final_receiving_yard_share_change"] = (
            record.get("final_receiving_yard_share", np.nan) - record.get("career_receiving_yard_share", np.nan)
        )
        records.append(record)
    return pd.DataFrame(records)


def add_market_share_features(frame: pd.DataFrame, college_path: Path) -> pd.DataFrame:
    market_share = build_market_share_features(pd.read_parquet(college_path))
    overlap = [column for column in market_share.columns if column != "player_id" and column in frame.columns]
    market_share = market_share.drop(columns=overlap)
    return frame.merge(market_share, on="player_id", how="left")


def add_recruiting_features(frame: pd.DataFrame, recruiting_path: Path) -> pd.DataFrame:
    """Attach pre-college recruiting context without changing row grain."""
    columns = ["recruiting_composite", "recruiting_stars", "recruiting_national_rank"]
    if not recruiting_path.exists():
        output = frame.copy()
        for column in columns:
            output[column] = np.nan
        output["recruiting_missing"] = 1.0
        return output
    recruiting = pd.read_csv(recruiting_path)
    if "player_id" not in recruiting.columns:
        output = frame.copy()
        for column in columns:
            output[column] = np.nan
        output["recruiting_missing"] = 1.0
        return output
    recruiting["player_id"] = normalize_ids(recruiting["player_id"])
    for column in columns:
        if column not in recruiting.columns:
            recruiting[column] = np.nan
        recruiting[column] = pd.to_numeric(recruiting[column], errors="coerce")
    recruiting = recruiting[["player_id", *columns]].drop_duplicates("player_id")
    output = frame.drop(
        columns=[column for column in columns + ["recruiting_missing"] if column in frame],
        errors="ignore",
    )
    output = output.merge(recruiting, on="player_id", how="left")
    output["recruiting_missing"] = output["recruiting_composite"].isna().astype(float)
    return output


def attach_profile_outcome_priors(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Attach leakage-safe empirical profile outcome priors.

    Profile outcome rates are useful as a hierarchical prior, but using the
    ordinary cluster summaries on training rows would leak each row's own NFL
    outcome into its features. Training rows therefore receive leave-one-out
    summaries; held-out rows receive summaries calculated from the full
    training split only.
    """
    train = train.copy()
    test = test.copy()
    complete = train.get(
        "horizon_complete_y3", pd.Series(True, index=train.index, dtype=bool)
    ).astype(bool)
    cluster = pd.to_numeric(train.get("profile_cluster_id"), errors="coerce")
    valid = complete & cluster.notna()
    entry = train.get("nfl_entry_y1", pd.Series(False, index=train.index)).astype(float)
    useful = train.get("fantasy_useful_y3", pd.Series(False, index=train.index)).astype(float)
    total = sum(
        pd.to_numeric(train.get(f"fantasy_points_full_ppr_y{horizon}"), errors="coerce").fillna(0.0)
        for horizon in HORIZONS
    )
    if valid.any():
        global_entry = float(entry.loc[valid].mean())
        global_useful = float(useful.loc[valid].mean())
        global_total = float(total.loc[valid].mean())
        grouped = pd.DataFrame({
            "cluster": cluster.loc[valid],
            "n": 1.0,
            "entry_sum": entry.loc[valid],
            "useful_sum": useful.loc[valid],
            "total_sum": total.loc[valid],
        }).groupby("cluster").sum()
    else:
        global_entry, global_useful, global_total = 0.0, 0.0, 0.0
        grouped = pd.DataFrame(columns=["n", "entry_sum", "useful_sum", "total_sum"])

    def annotate(frame: pd.DataFrame, leave_one_out: bool) -> pd.DataFrame:
        frame = frame.copy()
        frame_cluster = pd.to_numeric(frame.get("profile_cluster_id"), errors="coerce")
        n = frame_cluster.map(grouped["n"]).fillna(0.0)
        entry_sum = frame_cluster.map(grouped["entry_sum"]).fillna(0.0)
        useful_sum = frame_cluster.map(grouped["useful_sum"]).fillna(0.0)
        total_sum = frame_cluster.map(grouped["total_sum"]).fillna(0.0)
        if leave_one_out:
            self_complete = complete.reindex(frame.index, fill_value=False) & frame_cluster.notna()
            n = n - self_complete.astype(float)
            entry_sum = entry_sum - entry.reindex(frame.index, fill_value=0.0) * self_complete
            useful_sum = useful_sum - useful.reindex(frame.index, fill_value=0.0) * self_complete
            total_sum = total_sum - total.reindex(frame.index, fill_value=0.0) * self_complete
        denominator = n + PROFILE_PRIOR_STRENGTH
        frame["profile_prior_entry_y1"] = (
            (entry_sum + global_entry * PROFILE_PRIOR_STRENGTH) / denominator
        ).where(denominator.gt(0), global_entry)
        frame["profile_prior_useful_y3"] = (
            (useful_sum + global_useful * PROFILE_PRIOR_STRENGTH) / denominator
        ).where(denominator.gt(0), global_useful)
        frame["profile_prior_3yr_mean"] = (
            (total_sum + global_total * PROFILE_PRIOR_STRENGTH) / denominator
        ).where(denominator.gt(0), global_total)
        frame["profile_prior_support_n"] = n.clip(lower=0.0)
        return frame

    return annotate(train, True), annotate(test, False), {
        "feature_columns": PROFILE_PRIOR_FEATURES,
        "global_entry": global_entry,
        "global_useful": global_useful,
        "global_total": global_total,
    }


def build_age_trajectory_features(college: pd.DataFrame) -> pd.DataFrame:
    """Create age/trajectory features from college-only season rows."""
    frame = college.copy()
    frame["player_id"] = normalize_ids(frame["player_id"])
    numeric = [
        "games", "pass_yards", "pass_touchdowns", "interceptions", "rush_yards",
        "rush_touchdowns", "receptions", "receiving_yards", "receiving_touchdowns",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    season = frame.groupby(["player_id", "season"], as_index=False)[numeric].sum()
    season["college_fp"] = (
        season["pass_yards"] * 0.04
        + season["pass_touchdowns"] * 4.0
        - season["interceptions"] * 2.0
        + season["rush_yards"] * 0.1
        + season["rush_touchdowns"] * 6.0
        + season["receptions"]
        + season["receiving_yards"] * 0.1
        + season["receiving_touchdowns"] * 6.0
    )
    season["fp_per_game"] = season["college_fp"].div(season["games"].replace(0, np.nan))
    records: list[dict[str, object]] = []
    for player_id, rows in season.sort_values("season").groupby("player_id", sort=False):
        rows = rows.reset_index(drop=True)
        rates = rows["fp_per_game"].dropna()
        if rates.empty:
            records.append({"player_id": player_id})
            continue
        x = np.arange(len(rates), dtype=float)
        slope = float(np.polyfit(x, rates.to_numpy(), 1)[0]) if len(rates) >= 2 else 0.0
        peak_index = int(rates.to_numpy().argmax())
        records.append({
            "player_id": player_id,
            "early_college_fp_per_game": float(rates.head(2).mean()),
            "college_fp_rate_slope": slope,
            "peak_college_season_age_index": peak_index,
            "peak_college_season": int(rows.loc[peak_index, "season"]),
        })
    return pd.DataFrame(records)


def add_age_trajectory_features(frame: pd.DataFrame, college_path: Path) -> pd.DataFrame:
    output = frame.copy()
    trajectory = build_age_trajectory_features(pd.read_parquet(college_path))
    output = output.merge(trajectory, on="player_id", how="left")
    final_season = pd.to_numeric(output["final_season"], errors="coerce")
    first_season = pd.to_numeric(output["first_college_season"], errors="coerce")
    observed_age = pd.to_numeric(output["age_at_final"], errors="coerce")
    estimated_age = 18.5 + (final_season - first_season)
    model_age = observed_age.fillna(estimated_age).clip(lower=18.0, upper=27.0)
    output["model_age_at_final"] = model_age
    output["age_at_final_imputed_flag"] = observed_age.isna()
    output["first_college_age_est"] = model_age - (final_season - first_season)
    peak_season = (
        pd.to_numeric(output["peak_college_season"], errors="coerce")
        if "peak_college_season" in output
        else pd.Series(np.nan, index=output.index)
    )
    output["peak_college_age_est"] = model_age - (final_season - peak_season)
    output["age_minus_22"] = model_age - 22.0
    final_rate = pd.to_numeric(output["final_college_fp_full_ppr_per_game"], errors="coerce")
    peak_rate = pd.to_numeric(output["peak_college_fp_full_ppr_per_game"], errors="coerce")
    output["age_x_final_fp_rate"] = output["age_minus_22"] * final_rate
    output["age_x_peak_fp_rate"] = output["age_minus_22"] * peak_rate
    return output


def attach_age_adjusted_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit college-only age curves inside each walk-forward split."""
    train = train.copy()
    test = test.copy()
    feature_columns: list[str] = [
        column for column in AGE_TRAJECTORY_COLUMNS
        if column not in {
            "age_adjusted_early_fp_rate", "age_adjusted_final_fp_rate",
            "age_adjusted_peak_fp_rate", "age_adjusted_last_two_fp_rate",
        }
        and column in train.columns
    ]
    for source, output_name, age_column in (
        ("early_college_fp_per_game", "age_adjusted_early_fp_rate", "first_college_age_est"),
        ("final_college_fp_full_ppr_per_game", "age_adjusted_final_fp_rate", "model_age_at_final"),
        ("peak_college_fp_full_ppr_per_game", "age_adjusted_peak_fp_rate", "peak_college_age_est"),
        ("last_two_college_fp_full_ppr_per_game", "age_adjusted_last_two_fp_rate", "model_age_at_final"),
    ):
        train_target = pd.to_numeric(train[source], errors="coerce")
        test_target = pd.to_numeric(test[source], errors="coerce")
        train_age_value = pd.to_numeric(train[age_column], errors="coerce")
        test_age_value = pd.to_numeric(test[age_column], errors="coerce")
        train_age = pd.DataFrame({"age": train_age_value, "age_centered": train_age_value - 22.0})
        test_age = pd.DataFrame({"age": test_age_value, "age_centered": test_age_value - 22.0})
        valid = train_target.notna() & train_age.notna().all(axis=1)
        if valid.sum() < 30:
            train[output_name] = train_target - train_target.median()
            test[output_name] = test_target - train_target.median()
        else:
            curve = Ridge(alpha=25.0)
            curve.fit(train_age.loc[valid], train_target.loc[valid])
            train[output_name] = train_target - curve.predict(train_age.fillna(train_age.median()))
            test[output_name] = test_target - curve.predict(test_age.fillna(train_age.median()))
        feature_columns.append(output_name)
    return train, test, {"feature_columns": feature_columns}


def fit_quantile_total(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
) -> np.ndarray:
    """Fit an upper-quantile production model conditional on positive outcomes."""
    target = pd.to_numeric(train[target_column], errors="coerce").fillna(0.0).clip(lower=0.0)
    positive = target.gt(0.0)
    positive_train = train.loc[positive]
    positive_target = target.loc[positive]
    if len(positive_train) < 30 or positive_target.nunique() < 3:
        return np.repeat(float(positive_target.quantile(CEILING_QUANTILE)) if len(positive_target) else 0.0, len(test))

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", HistGradientBoostingRegressor(random_state=17, **QUANTILE_CONFIG)),
    ])
    model.fit(positive_train[feature_columns], np.log1p(positive_target))
    predicted = np.expm1(model.predict(test[feature_columns]))
    cap = max(float(positive_target.quantile(0.995) * 1.25), 1.0)
    return np.clip(predicted, 0.0, cap)


def evaluate_draftability(
    test: pd.DataFrame,
    probability: np.ndarray,
    position: str,
    held_out_class: int,
) -> dict[str, object]:
    """Evaluate the draftability classifier on a held-out college class."""
    actual = pd.to_numeric(test.get("draft_year"), errors="coerce").notna().astype(float)
    predicted = pd.Series(probability, index=test.index).clip(0.0, 1.0)
    if actual.nunique() < 2:
        return {
            "model": "hgb_draftability",
            "position": position,
            "horizon": 0,
            "held_out_class": held_out_class,
            "n_test": int(len(test)),
            "draft_rate": float(actual.mean()),
            "brier": None,
            "roc_auc": None,
            "average_precision": None,
            "top_decile_draft_rate": None,
            "top_decile_lift": None,
        }
    k = max(5, int(np.ceil(len(actual) * 0.10)))
    top_rate = float(actual.loc[predicted.nlargest(k).index].mean())
    base_rate = float(actual.mean())
    return {
        "model": "hgb_draftability",
        "position": position,
        "horizon": 0,
        "held_out_class": held_out_class,
        "n_test": int(len(test)),
        "draft_rate": base_rate,
        "brier": float(brier_score_loss(actual, predicted)),
        "roc_auc": float(roc_auc_score(actual, predicted)),
        "average_precision": float(average_precision_score(actual, predicted)),
        "top_decile_draft_rate": top_rate,
        "top_decile_lift": float(top_rate / base_rate) if base_rate else None,
    }


def score_split_v5(
    train: pd.DataFrame,
    test: pd.DataFrame,
    prediction_set: str,
    held_out_class: int,
    train_classes: list[int],
    feature_map: dict[str, list[str]],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Score one walk-forward split with expected, productive, and ceiling outputs."""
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
        train_position, test_position, profile_prior_info = attach_profile_outcome_priors(
            train_position, test_position
        )
        train_position, test_position, age_info = attach_age_adjusted_features(
            train_position, test_position
        )
        # The empirical profile prior is retained as a leakage-safe output
        # adjustment and uncertainty signal, but is not fed into HGB. The
        # ablation showed that target-encoded profile outcomes made the small
        # position-specific training sets overfit badly, especially at QB.
        features = [
            column for column in (
                *feature_map[position],
                *profile_info["feature_columns"],
                *age_info["feature_columns"],
            )
            if column in train_position.columns and column not in AGE_REPLACED_PRODUCTION_FEATURES
        ]
        train_position["drafted"] = pd.to_numeric(
            train_position.get("draft_year"), errors="coerce"
        ).notna()
        test_position["drafted"] = pd.to_numeric(
            test_position.get("draft_year"), errors="coerce"
        ).notna()
        draft_probability = fit_binary_probability(
            train_position,
            test_position,
            "drafted",
            "hgb_hurdle",
            features,
        )
        fitted = fit_v4_hurdle(
            train_position, test_position, position, "hgb_hurdle", features
        )
        predictions, probabilities, useful_probabilities, games_predictions, ppg_predictions = fitted
        row_mask = output["final_position"].eq(position)
        output.loc[row_mask, "probability_hgb_drafted"] = draft_probability
        if prediction_set == "loso":
            metrics.append(evaluate_draftability(
                test_position,
                draft_probability,
                position,
                held_out_class,
            ))

        for column in (
            "profile_cluster_id", "profile_cluster", "profile_min_distance", "profile_support_n",
            "profile_outcome_n", "profile_3yr_mean", "profile_nfl_entry_y1", "profile_useful_y3",
            "profile_ood_flag",
        ):
            if column in test_position.columns:
                output.loc[row_mask, column] = test_position[column].to_numpy()
        for column in AGE_TRAJECTORY_COLUMNS:
            if column in test_position.columns:
                output.loc[row_mask, column] = test_position[column].to_numpy()
        for column in PROFILE_PRIOR_FEATURES:
            if column in test_position.columns:
                output.loc[row_mask, column] = test_position[column].to_numpy()
        for column in MARKET_SHARE_FEATURES:
            if column in test_position.columns:
                output.loc[row_mask, column] = test_position[column].to_numpy()

        for horizon in HORIZONS:
            train_horizon = train_position[train_position[f"horizon_complete_y{horizon}"].astype(bool)].copy()
            if len(train_horizon) < 30:
                train_horizon = train_position

            predicted, probability, useful_probability, support, shrink, role_ood = apply_role_support_shrinkage(
                train_horizon,
                test_position,
                position,
                horizon,
                predictions[horizon],
                probabilities[horizon],
                useful_probabilities[horizon],
            )
            predicted, probability, useful_probability, history_shrink, shallow_history = apply_experience_shrinkage(
                train_horizon,
                test_position,
                horizon,
                predicted,
                probability,
                useful_probability,
            )
            predicted, probability, useful_probability, position_shrink = apply_position_shrinkage(
                train_horizon,
                position,
                horizon,
                predicted,
                probability,
                useful_probability,
            )

            ceiling_conditional = fit_quantile_total(
                train_horizon,
                test_position,
                f"fantasy_points_full_ppr_y{horizon}",
                features,
            )
            ceiling = ceiling_conditional * np.asarray(probability)
            output.loc[row_mask, "role_archetype"] = test_position["role_archetype"].to_numpy()
            output.loc[row_mask, "role_support_n"] = support.to_numpy()
            output.loc[row_mask, "role_shrink_factor"] = shrink.to_numpy()
            output.loc[row_mask, "role_ood_flag"] = role_ood.to_numpy()
            output.loc[row_mask, "history_shrink_factor"] = history_shrink.to_numpy()
            output.loc[row_mask, "position_shrink_factor"] = position_shrink
            output.loc[row_mask, "shallow_history_flag"] = shallow_history.to_numpy()
            output.loc[row_mask, f"predicted_hgb_hurdle_y{horizon}"] = predicted
            output.loc[row_mask, f"probability_hgb_hurdle_entry_y{horizon}"] = probability
            output.loc[row_mask, f"probability_hgb_hurdle_useful_y{horizon}"] = useful_probability
            output.loc[row_mask, f"predicted_hgb_hurdle_games_y{horizon}"] = games_predictions[horizon]
            output.loc[row_mask, f"predicted_hgb_hurdle_ppg_y{horizon}"] = ppg_predictions[horizon]
            opportunity_mask = train_horizon[f"nfl_entry_y{horizon}"].astype(bool)
            if horizon > 1:
                opportunity_mask &= train_horizon[f"nfl_entry_y{horizon - 1}"].astype(bool)
            # This is deliberately conditional on positive fantasy output,
            # not merely an NFL roster/game appearance. Otherwise the large
            # group of active-but-zero players pulls the talent projection down
            # even after entry risk has been separated out.
            active_train_mask = opportunity_mask & train_horizon[
                f"fantasy_points_full_ppr_y{horizon}"
            ].gt(0.0)
            # fit_conditional_production filters positive targets internally;
            # pass only the appropriate NFL-opportunity cohort by slicing the
            # training frame first.
            active_prediction = fit_conditional_production(
                train_horizon.loc[active_train_mask],
                test_position,
                f"fantasy_points_full_ppr_y{horizon}",
                "hgb_hurdle",
                features,
            )
            useful_if_active = fit_binary_probability(
                train_horizon,
                test_position,
                f"fantasy_useful_y{horizon}",
                "hgb_hurdle",
                features,
                opportunity_mask,
            )
            output.loc[row_mask, f"predicted_hgb_active_y{horizon}"] = active_prediction
            output.loc[row_mask, f"probability_hgb_useful_if_active_y{horizon}"] = useful_if_active
            output.loc[row_mask, f"predicted_hgb_ceiling_y{horizon}"] = ceiling

            complete_mask = test_position[f"horizon_complete_y{horizon}"].astype(bool).to_numpy()
            if complete_mask.any():
                metric = evaluate_prediction(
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
                metric["n_train"] = int(len(train_horizon))
                metric["profile_cluster_count"] = int(profile_info["cluster_count"])
                metrics.append(metric)

                actual = pd.to_numeric(
                    test_position.loc[complete_mask, f"fantasy_points_full_ppr_y{horizon}"],
                    errors="coerce",
                ).fillna(0.0)
                positive_complete = actual.gt(0.0).to_numpy()
                if int(positive_complete.sum()) >= 10:
                    actual_positive = actual.to_numpy()[positive_complete]
                    active_positive = np.asarray(active_prediction)[complete_mask][positive_complete]
                    metrics.append({
                        "model": "hgb_conditional_active",
                        "position": position,
                        "horizon": horizon,
                        "held_out_class": held_out_class,
                        "n_train": int(active_train_mask.sum()),
                        "n_test": int(len(actual_positive)),
                        "spearman": spearman(
                            pd.Series(actual_positive), pd.Series(active_positive)
                        ),
                        "mae": float(np.mean(np.abs(actual_positive - active_positive))),
                        "mae_mean_baseline": float(
                            np.mean(np.abs(actual_positive - actual_positive.mean()))
                        ),
                        "top_decile_overlap": None,
                        "entry_brier": None,
                        "useful_brier": None,
                        "actual_positive_rate": 1.0,
                        "predicted_positive_rate": 1.0,
                        "actual_useful_rate": float(
                            test_position.loc[complete_mask, f"fantasy_useful_y{horizon}"]
                            .to_numpy()[positive_complete].mean()
                        ),
                        "predicted_useful_rate": None,
                        "profile_cluster_count": int(profile_info["cluster_count"]),
                    })
                ceiling_metric = {
                    "model": "hgb_quantile_ceiling",
                    "position": position,
                    "horizon": horizon,
                    "held_out_class": held_out_class,
                    "n_train": int(len(train_horizon)),
                    "n_test": int(len(actual)),
                    "spearman": spearman(actual, pd.Series(np.asarray(ceiling)[complete_mask], index=actual.index)),
                    "mae": float(np.mean(np.abs(actual.to_numpy() - np.asarray(ceiling)[complete_mask]))),
                    "mae_mean_baseline": float(np.mean(np.abs(actual.to_numpy() - actual.mean()))),
                    "top_decile_overlap": None,
                    "entry_brier": None,
                    "useful_brier": None,
                    "actual_positive_rate": float(actual.gt(0).mean()),
                    "predicted_positive_rate": None,
                    "actual_useful_rate": float(test_position.loc[complete_mask, f"fantasy_useful_y{horizon}"].mean()),
                    "predicted_useful_rate": None,
                    "profile_cluster_count": int(profile_info["cluster_count"]),
                }
                metrics.append(ceiling_metric)

    for model_name in ("hgb_hurdle", "hgb_ceiling"):
        total = [f"predicted_{model_name}_y{horizon}" for horizon in HORIZONS]
        output[f"predicted_{model_name}_3yr"] = output[total].sum(axis=1, min_count=1)
        output[f"fantasy_grade_{model_name}"] = (
            output.groupby("final_position")[f"predicted_{model_name}_3yr"].rank(pct=True) * 100.0
        ).round(1)

    output["predicted_hgb_active_3yr"] = output[
        [f"predicted_hgb_active_y{horizon}" for horizon in HORIZONS]
    ].sum(axis=1, min_count=1)
    output["fantasy_grade_hgb_active"] = (
        output.groupby("final_position")["predicted_hgb_active_3yr"].rank(pct=True) * 100.0
    ).round(1)

    output["ceiling_spread_3yr"] = (
        output["predicted_hgb_ceiling_3yr"] - output["predicted_hgb_hurdle_3yr"]
    ).clip(lower=0.0)
    output["ceiling_spread_pct"] = output["ceiling_spread_3yr"].div(
        output["predicted_hgb_hurdle_3yr"].abs() + 1.0
    ).fillna(0.0)
    return output, metrics


def assign_v5_board_quality(output: pd.DataFrame) -> pd.DataFrame:
    output = output.copy()
    entry_probability = pd.to_numeric(
        output.get(
            "probability_draft_adjusted_entry_y1",
            output.get("probability_profile_adjusted_entry_y1", output["probability_hgb_hurdle_entry_y1"]),
        ),
        errors="coerce",
    ).fillna(0.0)
    spread = pd.to_numeric(output["ceiling_spread_pct"], errors="coerce").fillna(np.inf)
    output["uncertainty_band"] = np.select(
        [
            entry_probability.lt(0.20) | spread.gt(3.00),
            entry_probability.lt(0.35) | spread.gt(1.50),
            entry_probability.lt(0.60) | spread.gt(0.75),
        ],
        ["Very high", "High", "Moderate"],
        default="Low",
    )
    # Board eligibility, tiering, and rank must use the same expected-value axis.
    # Conditional-active talent remains visible separately; using it as the gate
    # here can admit low-expected-value players while excluding stronger overall
    # bets whose conditional projection is conservative.
    expected_grade = pd.to_numeric(
        output.get(
            "fantasy_grade_draft_adjusted",
            output.get("fantasy_grade_profile_adjusted", output["fantasy_grade_active"]),
        ),
        errors="coerce",
    ).fillna(0.0)
    ceiling_grade = pd.to_numeric(output["fantasy_grade_ceiling"], errors="coerce").fillna(0.0)
    # A moderate spread is not enough for a high-confidence label if the
    # profile prior still says the player is unlikely to reach the NFL.
    stable = output["uncertainty_band"].isin(["Low", "Moderate"]) & entry_probability.ge(0.60)
    viable_entry = (~output["uncertainty_band"].eq("Very high")) & entry_probability.ge(0.35)
    output["board_signal"] = np.select(
        [
            expected_grade.ge(85.0) & ceiling_grade.ge(90.0) & stable,
            expected_grade.ge(85.0) & stable,
            ceiling_grade.ge(85.0) & expected_grade.lt(85.0),
            expected_grade.ge(65.0) & viable_entry,
        ],
        [
            "High-confidence + high-ceiling",
            "High-confidence",
            "High-ceiling / volatile",
            "Strong primary",
        ],
        default="Developing / watch",
    )
    output["board_eligible"] = (
        output["prediction_set"].eq("current_class")
        & output["current_prospect_eligible"].astype(bool)
        & expected_grade.ge(BOARD_GRADE_MIN)
    )
    output["board_tier"] = np.select(
        [expected_grade.ge(85.0), expected_grade.ge(75.0), expected_grade.ge(BOARD_GRADE_MIN)],
        ["Tier 1", "Tier 2", "Tier 3"],
        default="Monitor",
    )
    output["board_rank"] = np.nan
    output["active_rank"] = np.nan
    board = output["board_eligible"]
    output.loc[board, "board_rank"] = output.loc[board].groupby("final_position")[
        "primary_board_score_3yr"
    ].rank(method="first", ascending=False)
    output.loc[board, "active_rank"] = output.loc[board].groupby("final_position")[
        "predicted_hgb_active_3yr"
    ].rank(method="first", ascending=False)
    return output


def apply_profile_entry_prior(output: pd.DataFrame) -> pd.DataFrame:
    """Blend the individual entry model with the leakage-safe profile prior."""
    output = output.copy()
    raw_probability = pd.to_numeric(
        output["probability_hgb_hurdle_entry_y1"], errors="coerce"
    )
    prior = pd.to_numeric(output.get("profile_prior_entry_y1"), errors="coerce")
    adjusted_probability = raw_probability.mul(1.0 - PROFILE_PRIOR_WEIGHT).add(
        prior.mul(PROFILE_PRIOR_WEIGHT)
    )
    adjusted_probability = adjusted_probability.where(
        prior.notna(), raw_probability
    ).clip(0.0, 1.0)
    adjustment_factor = adjusted_probability.div(raw_probability.replace(0.0, np.nan))
    adjustment_factor = adjustment_factor.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.25, 1.25)
    output["probability_profile_adjusted_entry_y1"] = adjusted_probability
    output["profile_entry_prior_weight"] = PROFILE_PRIOR_WEIGHT
    output["profile_entry_adjustment_factor"] = adjustment_factor
    for horizon in HORIZONS:
        output[f"predicted_profile_adjusted_hurdle_y{horizon}"] = (
            pd.to_numeric(output[f"predicted_hgb_hurdle_y{horizon}"], errors="coerce")
            * adjustment_factor
        )
    output["predicted_profile_adjusted_3yr"] = output[
        [f"predicted_profile_adjusted_hurdle_y{horizon}" for horizon in HORIZONS]
    ].sum(axis=1, min_count=1)
    output["fantasy_grade_profile_adjusted"] = np.nan
    for position in POSITIONS:
        historical = output[
            output["prediction_set"].eq("loso")
            & output["final_position"].eq(position)
            & output["predicted_profile_adjusted_3yr"].notna()
        ]["predicted_profile_adjusted_3yr"]
        current_mask = output["prediction_set"].eq("current_class") & output["final_position"].eq(position)
        output.loc[current_mask, "fantasy_grade_profile_adjusted"] = empirical_percentile(
            output.loc[current_mask, "predicted_profile_adjusted_3yr"].to_numpy(), historical
        )
    output["fantasy_grade_profile_adjusted"] = output["fantasy_grade_profile_adjusted"].round(1)
    output["primary_board_model"] = "hgb_expected_with_profile_entry_prior"
    output["primary_board_score_3yr"] = output["predicted_profile_adjusted_3yr"]
    output["risk_adjusted_score_3yr"] = output["predicted_profile_adjusted_3yr"]
    output["fantasy_grade_risk_adjusted"] = output["fantasy_grade_profile_adjusted"]
    return output


def apply_draftability_prior(output: pd.DataFrame) -> pd.DataFrame:
    """Use draftability as a conservative gate on the profile entry prior.

    The symmetric blend remains a diagnostic because it is useful for entry
    calibration, but it can make a merely plausible draft probability raise a
    player's fantasy projection. The board gate only allows draftability to
    reduce the profile prior; it does not turn uncertain draft probability
    into extra production credit.
    """
    output = output.copy()
    profile_probability = pd.to_numeric(
        output["probability_profile_adjusted_entry_y1"], errors="coerce"
    )
    draft_probability = pd.to_numeric(
        output.get("probability_hgb_drafted"), errors="coerce"
    )
    blend_probability = profile_probability.mul(1.0 - DRAFTABILITY_WEIGHT).add(
        draft_probability.mul(DRAFTABILITY_WEIGHT)
    )
    blend_probability = blend_probability.where(
        draft_probability.notna(), profile_probability
    ).clip(0.0, 1.0)
    conservative_draft_probability = pd.concat(
        [profile_probability.rename("profile"), draft_probability.rename("draft")], axis=1
    ).min(axis=1)
    adjusted_probability = profile_probability.mul(1.0 - DRAFTABILITY_WEIGHT).add(
        conservative_draft_probability.mul(DRAFTABILITY_WEIGHT)
    )
    adjusted_probability = adjusted_probability.where(
        draft_probability.notna(), profile_probability
    ).clip(0.0, 1.0)
    raw_probability = pd.to_numeric(
        output["probability_hgb_hurdle_entry_y1"], errors="coerce"
    )
    adjustment_factor = adjusted_probability.div(raw_probability.replace(0.0, np.nan))
    adjustment_factor = adjustment_factor.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.15, 1.50)
    output["probability_draft_blend_entry_y1"] = blend_probability
    output["probability_draft_adjusted_entry_y1"] = adjusted_probability
    output["draftability_prior_weight"] = DRAFTABILITY_WEIGHT
    output["draftability_combination"] = "conservative_profile_gate"
    output["draftability_adjustment_factor"] = adjustment_factor
    for horizon in HORIZONS:
        raw_prediction = pd.to_numeric(
            output[f"predicted_hgb_hurdle_y{horizon}"], errors="coerce"
        )
        output[f"predicted_draft_adjusted_hurdle_y{horizon}"] = raw_prediction * adjustment_factor
    output["predicted_draft_adjusted_3yr"] = output[
        [f"predicted_draft_adjusted_hurdle_y{horizon}" for horizon in HORIZONS]
    ].sum(axis=1, min_count=1)
    output["fantasy_grade_draft_adjusted"] = np.nan
    for position in POSITIONS:
        historical = output[
            output["prediction_set"].eq("loso")
            & output["final_position"].eq(position)
            & output["predicted_draft_adjusted_3yr"].notna()
        ]["predicted_draft_adjusted_3yr"]
        current_mask = output["prediction_set"].eq("current_class") & output["final_position"].eq(position)
        output.loc[current_mask, "fantasy_grade_draft_adjusted"] = empirical_percentile(
            output.loc[current_mask, "predicted_draft_adjusted_3yr"].to_numpy(), historical
        )
    output["fantasy_grade_draft_adjusted"] = output["fantasy_grade_draft_adjusted"].round(1)
    output["primary_board_model"] = "hgb_expected_with_profile_and_conservative_draftability_gate"
    output["primary_board_score_3yr"] = output["predicted_draft_adjusted_3yr"]
    output["risk_adjusted_score_3yr"] = output["predicted_draft_adjusted_3yr"]
    output["fantasy_grade_risk_adjusted"] = output["fantasy_grade_draft_adjusted"]
    output["predicted_confidence_adjusted_3yr"] = output["predicted_draft_adjusted_3yr"]
    output["fantasy_grade_confidence_adjusted"] = output["fantasy_grade_draft_adjusted"]
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--college-path", type=Path, default=ROOT / "data/player_2014_2026/player_season_adjusted.parquet")
    parser.add_argument("--linkage-path", type=Path, default=ROOT / "data/nfl_outcomes/player_linkage.parquet")
    parser.add_argument("--nfl-season-path", type=Path, default=ROOT / "data/nfl_outcomes/nfl_player_season.parquet")
    parser.add_argument("--recruiting-path", type=Path, default=ROOT / "data/recruiting/recruiting.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/fantasy_model_2026_v5")
    parser.add_argument("--train-min-class", type=int, default=2014)
    parser.add_argument("--train-max-class", type=int, default=None)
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

    frame = add_recruiting_features(
        add_market_share_features(
            add_age_trajectory_features(prepare_frame(args), args.college_path),
            args.college_path,
        ),
        args.recruiting_path,
    )
    feature_map = {
        position: [
            column for column in dict.fromkeys((
                *POSITION_FEATURES[position], *MARKET_SHARE_FEATURES,
                "recruiting_composite", "recruiting_stars", "recruiting_national_rank", "recruiting_missing",
            ))
            if column in frame.columns
        ]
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
        prediction, fold_metrics = score_split_v5(
            train, test, "loso", held_out_class, train_classes, feature_map
        )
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
    current_prediction, _ = score_split_v5(
        current_train,
        current_test,
        "current_class",
        args.score_class,
        sorted(current_train["class_season"].unique().tolist()),
        feature_map,
    )
    predictions.append(current_prediction)
    output = pd.concat(predictions, ignore_index=True)
    output, calibration_rows = add_historical_calibration(
        output, frame, base_model="hgb_hurdle"
    )

    output["fantasy_grade_ceiling"] = np.nan
    historical_ceiling = output[
        output["prediction_set"].eq("loso")
        & output["predicted_hgb_ceiling_3yr"].notna()
    ]
    for position in POSITIONS:
        current_mask = (
            output["prediction_set"].eq("current_class")
            & output["final_position"].eq(position)
        )
        reference = historical_ceiling[
            historical_ceiling["final_position"].eq(position)
        ]["predicted_hgb_ceiling_3yr"]
        output.loc[current_mask, "fantasy_grade_ceiling"] = empirical_percentile(
            output.loc[current_mask, "predicted_hgb_ceiling_3yr"].to_numpy(), reference
        )
    output["fantasy_grade_ceiling"] = output["fantasy_grade_ceiling"].round(1)
    output["fantasy_grade_active"] = output["fantasy_grade_hgb_active"]
    historical_active = output[
        output["prediction_set"].eq("loso")
        & output["target_window_complete"].astype(bool)
        & output["predicted_hgb_active_3yr"].notna()
    ]
    for position in POSITIONS:
        current_mask = (
            output["prediction_set"].eq("current_class")
            & output["final_position"].eq(position)
        )
        reference = historical_active[
            historical_active["final_position"].eq(position)
        ]["predicted_hgb_active_3yr"]
        output.loc[current_mask, "fantasy_grade_active"] = empirical_percentile(
            output.loc[current_mask, "predicted_hgb_active_3yr"].to_numpy(), reference
        )
    output["fantasy_grade_active"] = output["fantasy_grade_active"].round(1)
    output["fantasy_grade_risk_adjusted"] = output["fantasy_grade_absolute"]
    output["conditional_active_score_3yr"] = output["predicted_hgb_active_3yr"]
    output["predicted_calibrated_hurdle_3yr_unbounded"] = output["predicted_calibrated_hurdle_3yr"]
    output["calibration_extrapolation_ratio"] = output["predicted_calibrated_hurdle_3yr_unbounded"].div(
        output["predicted_hgb_hurdle_3yr"].abs().replace(0, np.nan)
    )
    output["calibration_bound_flag"] = (
        output["predicted_calibrated_hurdle_3yr_unbounded"]
        > output["predicted_hgb_active_3yr"]
    )
    output["predicted_calibrated_hurdle_3yr"] = np.minimum(
        output["predicted_calibrated_hurdle_3yr_unbounded"],
        output["predicted_hgb_active_3yr"],
    )
    output["fantasy_grade_calibrated_unbounded"] = output["fantasy_grade_outcome_reference"]
    output["primary_board_model"] = "hgb_raw_expected_with_conditional_active_view"
    output["primary_board_score_3yr"] = output["predicted_hgb_hurdle_3yr"]
    output["predicted_confidence_adjusted_3yr"] = output["predicted_hgb_hurdle_3yr"]
    output["fantasy_grade_confidence_adjusted"] = output["fantasy_grade_risk_adjusted"]
    output["risk_adjusted_score_3yr"] = output["predicted_hgb_hurdle_3yr"]
    output["prediction_confidence_factor"] = 1.0
    output["prediction_disagreement_3yr"] = output["ceiling_spread_3yr"]
    output["prediction_disagreement_pct"] = output["ceiling_spread_pct"]
    output = apply_profile_entry_prior(output)
    output = apply_draftability_prior(output)
    output["predicted_confidence_adjusted_3yr"] = output["predicted_draft_adjusted_3yr"]
    output["fantasy_grade_confidence_adjusted"] = output["fantasy_grade_draft_adjusted"]
    output = assign_v5_board_quality(output)
    output = output.sort_values(
        ["prediction_set", "class_season", "final_position", "predicted_hgb_hurdle_3yr"],
        ascending=[True, True, True, False],
    )

    output.to_parquet(args.output_dir / "fantasy_v5_predictions.parquet", index=False, compression="zstd")
    frame[frame["prospect_eligible"]].to_parquet(
        args.output_dir / "fantasy_v5_outcome_targets.parquet", index=False, compression="zstd"
    )

    current_board = output[output["board_eligible"]].copy()
    board_columns = [
        "player_id", "athlete_name", "final_position", "class_season", "final_season",
        "first_college_season", "college_seasons", "college_teams", "experience_display_value",
        "experience_years", "current_prospect_eligible", "draft_eligible_by_college_timeline",
        "draft_eligibility_source", "board_eligible", "board_rank", "board_tier", "board_signal",
        "uncertainty_band", "role_archetype", "role_support_n", "role_shrink_factor", "role_ood_flag",
        "history_shrink_factor", "shallow_history_flag", "position_shrink_factor", "profile_cluster",
        "profile_min_distance", "profile_support_n", "profile_outcome_n", "profile_3yr_mean",
        "profile_prior_entry_y1", "profile_prior_useful_y3", "profile_prior_3yr_mean", "profile_prior_support_n",
        "probability_hgb_drafted", "probability_draft_blend_entry_y1", "probability_draft_adjusted_entry_y1",
        "draftability_prior_weight", "draftability_combination",
        "draftability_adjustment_factor", "fantasy_grade_draft_adjusted",
        "final_pass_attempt_share", "final_rush_attempt_share", "final_target_share", "final_reception_share",
        "final_receiving_yard_share", "final_rush_yard_share", "final_team_opportunity_share",
        "final_rush_role_share", "final_receive_role_share",
        "final_pass_yard_share", "final_pass_touchdown_share", "final_rush_touchdown_share",
        "final_receiving_touchdown_share", "final_team_pass_yards", "final_team_pass_touchdowns",
        "final_team_rush_yards", "final_team_rush_touchdowns", "final_team_receiving_yards",
        "final_team_receiving_touchdowns", "career_pass_yard_share", "career_pass_touchdown_share",
        "career_rush_yard_share", "career_rush_touchdown_share", "career_receiving_yard_share",
        "career_receiving_touchdown_share", "last_two_pass_yard_share", "last_two_pass_touchdown_share",
        "last_two_rush_yard_share", "last_two_rush_touchdown_share", "last_two_receiving_yard_share",
        "last_two_receiving_touchdown_share", "final_pass_yard_share_change", "final_receiving_yard_share_change",
        "primary_board_model", "primary_board_score_3yr", "predicted_hgb_hurdle_3yr",
        "predicted_profile_adjusted_3yr", "predicted_profile_adjusted_hurdle_y1",
        "predicted_profile_adjusted_hurdle_y2", "predicted_profile_adjusted_hurdle_y3",
        "probability_profile_adjusted_entry_y1", "profile_entry_prior_weight",
        "profile_entry_adjustment_factor", "fantasy_grade_profile_adjusted",
        "predicted_draft_adjusted_3yr", "predicted_draft_adjusted_hurdle_y1",
        "predicted_draft_adjusted_hurdle_y2", "predicted_draft_adjusted_hurdle_y3",
        "predicted_hgb_hurdle_y1", "predicted_hgb_hurdle_y2", "predicted_hgb_hurdle_y3",
        "predicted_hgb_active_y1", "predicted_hgb_active_y2", "predicted_hgb_active_y3",
        "predicted_hgb_active_3yr", "conditional_active_score_3yr", "predicted_calibrated_hurdle_3yr", "risk_adjusted_score_3yr",
        "predicted_calibrated_hurdle_3yr_unbounded", "calibration_extrapolation_ratio", "calibration_bound_flag",
        "predicted_hgb_ceiling_y1", "predicted_hgb_ceiling_y2", "predicted_hgb_ceiling_y3",
        "predicted_hgb_ceiling_3yr", "fantasy_grade_active", "fantasy_grade_risk_adjusted",
        "ceiling_spread_3yr", "ceiling_spread_pct", "fantasy_grade_absolute",
        "fantasy_grade_outcome_reference", "fantasy_grade_calibrated_unbounded",
        "fantasy_grade_confidence_adjusted", "fantasy_grade_ceiling",
        "predicted_confidence_adjusted_3yr", "prediction_confidence_factor", "prediction_disagreement_3yr",
        "prediction_disagreement_pct", "probability_hgb_hurdle_entry_y1",
        "probability_hgb_hurdle_entry_y2", "probability_hgb_hurdle_entry_y3",
        "probability_hgb_useful_if_active_y1", "probability_hgb_useful_if_active_y2",
        "probability_hgb_useful_if_active_y3", "active_rank", "has_nfl_identity",
        "height_in", "weight_lbs", "age_at_final", "final_college_fp_game_median_adj",
        "model_age_at_final", "age_at_final_imputed_flag", "first_college_age_est", "peak_college_age_est",
        "early_college_fp_per_game", "college_fp_rate_slope", "age_minus_22", "age_x_final_fp_rate",
        "age_x_peak_fp_rate", "age_adjusted_early_fp_rate", "age_adjusted_final_fp_rate", "age_adjusted_peak_fp_rate",
        "age_adjusted_last_two_fp_rate",
        "final_college_fp_game_p75_adj", "final_college_fp_game_max_adj", "final_college_fp_game_cv_adj",
        "final_college_fp_positive_game_rate_adj", "final_usage_10_plus_game_rate",
        "final_late_season_fp_change_adj", "final_late_season_usage_change",
        "recruiting_composite", "recruiting_stars", "recruiting_national_rank", "recruiting_missing",
    ]
    board_columns = [column for column in board_columns if column in current_board.columns]
    current_board.sort_values(
        ["final_position", "board_tier", "board_rank"],
        ascending=[True, True, True],
    )[board_columns].to_csv(
        args.output_dir / f"fantasy_v5_{args.score_class}_board.csv", index=False
    )

    metrics_frame = pd.DataFrame(metrics)
    summary = (
        metrics_frame.groupby(["model", "position", "horizon"])[
            ["spearman", "mae", "mae_mean_baseline"]
        ].mean(numeric_only=True).reset_index().round(4).to_dict(orient="records")
        if not metrics_frame.empty else []
    )
    draftability_summary = (
        metrics_frame[metrics_frame["model"].eq("hgb_draftability")]
        .groupby("position")[["draft_rate", "brier", "roc_auc", "average_precision", "top_decile_draft_rate", "top_decile_lift"]]
        .mean(numeric_only=True).reset_index().round(4).to_dict(orient="records")
        if not metrics_frame.empty and metrics_frame["model"].eq("hgb_draftability").any() else []
    )
    training = frame[
        frame["class_season"].between(args.train_min_class, args.train_max_class)
        & frame["prospect_eligible"]
        & frame["final_position"].isin(POSITIONS)
        & frame["horizon_complete_y3"].astype(bool)
    ]
    payload = {
        "model_version": MODEL_VERSION,
        "validation_protocol": "walk_forward",
        "training_classes": [args.train_min_class, args.train_max_class],
        "score_class": args.score_class,
        "primary_board_model": "hgb_expected_with_profile_and_conservative_draftability_gate",
        "ceiling_quantile": CEILING_QUANTILE,
        "board_grade_min": BOARD_GRADE_MIN,
        "draftability_prior_weight": DRAFTABILITY_WEIGHT,
        "candidate_rows": int(frame["prospect_eligible"].sum()),
        "training_rows": int(len(training)),
        "training_rows_with_nfl_identity": int(training["has_nfl_identity"].sum()),
        "training_rows_unresolved_identity": int((~training["has_nfl_identity"]).sum()),
        "recruiting_file_used": bool(args.recruiting_path.exists()),
        "recruiting_rows_linked": int(frame["recruiting_composite"].notna().sum()) if "recruiting_composite" in frame else 0,
        "historical_prediction_rows": int((output["prediction_set"] == "loso").sum()),
        "current_prediction_rows": int((output["prediction_set"] == "current_class").sum()),
        "current_board_rows": int(len(current_board)),
        "current_board_rows_by_position": current_board["final_position"].value_counts().to_dict(),
        "current_board_rows_by_signal": current_board["board_signal"].value_counts().to_dict(),
        "calibration": calibration_rows,
        "draftability_summary": draftability_summary,
        "quantile_config": QUANTILE_CONFIG,
        "useful_thresholds_full_ppr": USEFUL_THRESHOLDS,
        "metrics": metrics,
        "summary": summary,
    }
    (args.output_dir / "fantasy_v5_metrics.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print(json.dumps({
        "predictions": str(args.output_dir / "fantasy_v5_predictions.parquet"),
        "board": str(args.output_dir / f"fantasy_v5_{args.score_class}_board.csv"),
        "candidate_rows": int(frame["prospect_eligible"].sum()),
        "training_rows": int(len(training)),
        "training_rows_with_nfl_identity": int(training["has_nfl_identity"].sum()),
        "training_rows_unresolved_identity": int((~training["has_nfl_identity"]).sum()),
        "current_board_rows": int(len(current_board)),
        "current_board_rows_by_signal": current_board["board_signal"].value_counts().to_dict(),
    }, indent=2))


if __name__ == "__main__":
    main()
