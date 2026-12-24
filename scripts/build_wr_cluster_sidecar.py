#!/usr/bin/env python3
"""Build a WR-only playstyle clustering and outcome-projection sidecar.

This artifact is deliberately independent from the rolling board model. It
fits a Gaussian mixture model to each WR's latest observed college profile
using body, efficiency, catch, depth, and explosive-play features. Workload is
reported as context but is deliberately excluded from the style clustering. A
silhouette sweep selects the number of supported profiles, and each player
retains a posterior probability for every profile before leakage-safe
historical NFL outcome rates are attached to the top profile.

The projection is an empirical archetype prior, not a replacement for the
rolling model. Historical walk-forward splits fit the clusters and outcome
rates using only earlier college classes before scoring a held-out class.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_rolling_prospect_model import (  # noqa: E402
    attach_outcomes,
    build_player_seasons,
    build_snapshots,
    load_recruiting,
)


DEFAULT_OUTPUT_DIR = ROOT / "data" / "fantasy_model_wr_sidecar"
# These are intentionally style features. Per-game volume, games played, and
# team opportunity are computed later as usage context rather than allowing
# them to define the player's playstyle cluster.
PROFILE_FEATURES = [
    "height_in", "weight_lbs", "current_yards_per_reception",
    "current_yards_per_target", "current_receiving_epa_per_play",
    "current_catch_rate", "current_explosive_rate",
]
USAGE_FEATURES = ["current_target_share", "current_receiving_yard_share"]
CLUSTER_CANDIDATES = tuple(range(2, 9))
MIN_TARGETS = 20.0
MIN_GAMES = 4.0
MIN_CLUSTER_SUPPORT = 60
PREFERRED_MIN_CLUSTERS = 4
SILHOUETTE_TOLERANCE = 0.85
OUTCOME_PRIOR_ROWS = 25.0
USEFUL_PPG_THRESHOLD = 9.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--college-path", type=Path,
        default=ROOT / "data/player_2014_2026/player_season_adjusted.parquet",
    )
    parser.add_argument(
        "--linkage-path", type=Path,
        default=ROOT / "data/nfl_outcomes/player_linkage.parquet",
    )
    parser.add_argument(
        "--nfl-season-path", type=Path,
        default=ROOT / "data/nfl_outcomes/nfl_player_season.parquet",
    )
    parser.add_argument(
        "--recruiting-path", type=Path,
        default=ROOT / "data/recruiting/recruiting.csv",
    )
    parser.add_argument("--score-season", type=int, default=2026)
    parser.add_argument("--outcome-max-season", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def normalize_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def numeric(frame: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").fillna(default)


def build_wr_profiles(
    college_path: Path,
    linkage_path: Path,
    recruiting_path: Path,
    nfl_season_path: Path,
    outcome_max_season: int,
) -> pd.DataFrame:
    """Build one latest observed WR profile per player and attach outcomes."""
    player_seasons = build_player_seasons(college_path)
    linkage = pd.read_parquet(linkage_path).copy()
    linkage["college_player_id"] = normalize_ids(linkage["college_player_id"])
    recruiting = load_recruiting(recruiting_path)
    snapshots = build_snapshots(player_seasons, linkage, recruiting)
    snapshots = snapshots[snapshots["position"].eq("WR")].copy()
    snapshots = snapshots.sort_values(["player_id", "season"])
    profiles = snapshots.groupby("player_id", as_index=False).tail(1).copy()
    profiles["player_id"] = normalize_ids(profiles["player_id"])

    profiles["current_targets_per_game"] = safe_div(
        numeric(profiles, "targets"), numeric(profiles, "current_games")
    )
    profiles["current_receptions_per_game"] = safe_div(
        numeric(profiles, "receptions"), numeric(profiles, "current_games")
    )
    profiles["current_receiving_yards_per_game"] = safe_div(
        numeric(profiles, "receiving_yards_use"), numeric(profiles, "current_games")
    )
    profiles["current_yards_per_reception"] = safe_div(
        numeric(profiles, "receiving_yards_use"), numeric(profiles, "receptions")
    )
    profiles["current_yards_per_target"] = safe_div(
        numeric(profiles, "receiving_yards_use"), numeric(profiles, "targets")
    )
    profiles["current_target_share"] = safe_div(
        numeric(profiles, "targets"), numeric(profiles, "team_targets")
    )
    profiles["current_receiving_yard_share"] = safe_div(
        numeric(profiles, "receiving_yards_use"), numeric(profiles, "team_receiving_yards")
    )
    profiles["current_team_opportunity_share"] = numeric(profiles, "current_team_opportunity_share")
    profiles["current_explosive_denominator"] = numeric(profiles, "current_explosive_denominator")
    profiles["current_explosive_rate"] = pd.to_numeric(
        profiles.get("current_explosive_rate"), errors="coerce"
    )

    profiles = attach_outcomes(profiles, nfl_season_path, outcome_max_season)
    profiles["class_season"] = pd.to_numeric(profiles["class_season"], errors="coerce")
    profiles["future_3yr_complete"] = pd.Series(
        profiles.get("future_3yr_complete", pd.Series(pd.NA, index=profiles.index)),
        index=profiles.index,
    ).astype("boolean").fillna(False).astype(bool)
    profiles["nfl_entry_3yr"] = pd.Series(
        profiles.get("nfl_entry_3yr", pd.Series(pd.NA, index=profiles.index)),
        index=profiles.index,
    ).astype("boolean").fillna(False).astype(bool)
    profiles["useful_3yr"] = numeric(profiles, "future_3yr_ppg").ge(USEFUL_PPG_THRESHOLD)
    profiles["profile_eligible"] = (
        numeric(profiles, "current_games").ge(MIN_GAMES)
        & numeric(profiles, "targets").ge(MIN_TARGETS)
    )
    profiles["sample_flag"] = np.where(
        profiles["profile_eligible"], "usable sample", "small sample"
    )
    return profiles.reset_index(drop=True)


def feature_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    output = frame.reindex(columns=columns).copy()
    for column in columns:
        output[column] = pd.to_numeric(output[column], errors="coerce")
    return output.replace([np.inf, -np.inf], np.nan)


def fit_clusterer(train: pd.DataFrame) -> tuple[SimpleImputer, RobustScaler, GaussianMixture, np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    columns = [column for column in PROFILE_FEATURES if column in train and train[column].notna().any()]
    if len(columns) < 4:
        raise ValueError(f"WR sidecar needs at least four profile features; found {columns}")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = RobustScaler()
    train_matrix = scaler.fit_transform(imputer.fit_transform(feature_matrix(train, columns)))
    unique_rows = max(int(np.unique(train_matrix, axis=0).shape[0]), 1)
    max_clusters = min(max(CLUSTER_CANDIDATES), max(2, len(train) // MIN_CLUSTER_SUPPORT), unique_rows)
    sweep_rows = []
    candidates = [candidate for candidate in CLUSTER_CANDIDATES if candidate <= max_clusters]
    for cluster_count in candidates:
        try:
            candidate_model = GaussianMixture(
                n_components=cluster_count,
                covariance_type="full",
                n_init=8,
                max_iter=500,
                reg_covar=1e-5,
                random_state=23,
            )
            candidate_labels = candidate_model.fit_predict(train_matrix)
            counts = pd.Series(candidate_labels).value_counts()
            valid = len(counts) == cluster_count and int(counts.min()) >= MIN_CLUSTER_SUPPORT
            silhouette = float(silhouette_score(train_matrix, candidate_labels)) if valid else np.nan
            sweep_rows.append({
                "cluster_count": cluster_count,
                "silhouette_score": silhouette,
                "min_cluster_n": int(counts.min()) if not counts.empty else 0,
                "min_supported_n": MIN_CLUSTER_SUPPORT,
                "valid": bool(valid),
            })
        except (ValueError, FloatingPointError):
            sweep_rows.append({
                "cluster_count": cluster_count,
                "silhouette_score": np.nan,
                "min_cluster_n": 0,
                "min_supported_n": MIN_CLUSTER_SUPPORT,
                "valid": False,
            })
    sweep = pd.DataFrame(sweep_rows)
    valid_sweep = sweep[sweep["valid"] & sweep["silhouette_score"].notna()]
    if valid_sweep.empty:
        selected_count = min(4, max_clusters)
    else:
        best_silhouette = float(valid_sweep["silhouette_score"].max())
        # Silhouette almost always favors two broad buckets. The sidecar is
        # explicitly intended to describe playstyle, so select the best
        # supported solution at a richer resolution (four or more profiles)
        # when one is available. Two- and three-profile solutions remain in
        # the sweep as diagnostics rather than becoming the displayed model.
        richer = valid_sweep[valid_sweep["cluster_count"].ge(PREFERRED_MIN_CLUSTERS)]
        selection_pool = richer if not richer.empty else valid_sweep
        selected_count = int(
            selection_pool.sort_values(
                ["silhouette_score", "cluster_count"], ascending=[False, True]
            ).iloc[0]["cluster_count"]
        )
        sweep["within_selection_tolerance"] = (
            sweep["silhouette_score"].ge(best_silhouette * SILHOUETTE_TOLERANCE)
        )
    clusterer = GaussianMixture(
        n_components=selected_count,
        covariance_type="full",
        n_init=12,
        max_iter=500,
        reg_covar=1e-5,
        random_state=23,
    )
    clusterer.fit(train_matrix)
    probabilities = clusterer.predict_proba(train_matrix)
    labels = probabilities.argmax(axis=1)
    return imputer, scaler, clusterer, labels, probabilities, columns, sweep


def assign_clusters(
    frame: pd.DataFrame,
    imputer: SimpleImputer,
    scaler: RobustScaler,
    clusterer: GaussianMixture,
    columns: list[str],
) -> tuple[pd.Series, np.ndarray, pd.Series]:
    matrix = scaler.transform(imputer.transform(feature_matrix(frame, columns)))
    probabilities = clusterer.predict_proba(matrix)
    labels = pd.Series(probabilities.argmax(axis=1), index=frame.index, dtype="int64")
    uncertainty = pd.Series(1.0 - probabilities.max(axis=1), index=frame.index, dtype=float)
    return labels, probabilities, uncertainty


def _style_relative_scores(
    cluster_mean: pd.Series, global_mean: pd.Series, global_scale: pd.Series
) -> dict[str, float]:
    relative = (cluster_mean - global_mean).div(global_scale.replace(0.0, np.nan)).fillna(0.0)
    verticality = float(
        relative.reindex(["current_yards_per_reception", "current_yards_per_target", "current_explosive_rate"])
        .mean()
    )
    efficiency = float(
        relative.reindex(["current_receiving_epa_per_play", "current_catch_rate"])
        .mean()
    )
    size = (relative.get("height_in", 0.0) + relative.get("weight_lbs", 0.0)) / 2.0
    return {
        "verticality": verticality,
        "efficiency": efficiency,
        "size": float(size),
    }


def cluster_label(cluster_mean: pd.Series, global_mean: pd.Series, global_scale: pd.Series) -> str:
    scores = _style_relative_scores(cluster_mean, global_mean, global_scale)
    verticality = scores["verticality"]
    efficiency = scores["efficiency"]
    if verticality > 0.35 and efficiency > 0.25:
        base = "Vertical Efficiency"
    elif verticality > 0.35 and efficiency < -0.25:
        base = "Mid-Range Volatility"
    elif verticality > 0.35:
        base = "Vertical Efficiency"
    elif verticality < -0.35 and efficiency > 0.25:
        base = "Short-Area Connector"
    elif verticality < -0.35 and efficiency < -0.25:
        base = "Short-Area Low-Yield"
    elif verticality < -0.35:
        base = "Short-Area Connector"
    elif efficiency > 0.35:
        base = "Balanced Possession"
    elif efficiency < -0.35:
        base = "Mid-Range Volatility"
    else:
        base = "Balanced Possession"
    return base


def cluster_description(
    cluster_mean: pd.Series, global_mean: pd.Series, global_scale: pd.Series
) -> str:
    scores = _style_relative_scores(cluster_mean, global_mean, global_scale)
    traits = []
    if scores["verticality"] > 0.35:
        traits.append("higher yards per catch, yards per target, and explosive-play rate")
    elif scores["verticality"] < -0.35:
        traits.append("shorter-yardage production with fewer explosive plays")
    else:
        traits.append("middle-of-distribution depth and explosiveness")
    if scores["efficiency"] > 0.35:
        traits.append("above-average catch rate and receiving EPA/play")
    elif scores["efficiency"] < -0.35:
        traits.append("below-average catch rate and receiving EPA/play")
    else:
        traits.append("neutral catch and efficiency results")
    if scores["size"] > 0.35:
        traits.append("a larger frame")
    elif scores["size"] < -0.35:
        traits.append("a smaller frame")
    else:
        traits.append("an average frame")
    return "Style cluster defined by " + "; ".join(traits) + "."


def percentile_rank(values: pd.Series, reference: pd.Series) -> pd.Series:
    """Return an empirical percentile using only the historical reference set."""
    reference_values = pd.to_numeric(reference, errors="coerce").dropna().sort_values().to_numpy()
    numeric_values = pd.to_numeric(values, errors="coerce")
    if not len(reference_values):
        return pd.Series(50.0, index=values.index, dtype=float)
    output = pd.Series(np.nan, index=values.index, dtype=float)
    valid = numeric_values.notna()
    output.loc[valid] = np.searchsorted(
        reference_values,
        numeric_values.loc[valid].to_numpy(),
        side="right",
    ) / len(reference_values) * 100.0
    return output.fillna(50.0)


def style_bucket(value: float, high: str, low: str, middle: str) -> str:
    if value >= 70.0:
        return high
    if value <= 30.0:
        return low
    return middle


def attach_style_descriptors(frame: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Attach readable style axes and a separate workload context."""
    output = frame.copy()
    verticality = pd.concat(
        [
            percentile_rank(output["current_yards_per_reception"], reference["current_yards_per_reception"]),
            percentile_rank(output["current_yards_per_target"], reference["current_yards_per_target"]),
            percentile_rank(output["current_explosive_rate"], reference["current_explosive_rate"]),
        ],
        axis=1,
    ).mean(axis=1)
    efficiency = pd.concat(
        [
            percentile_rank(output["current_receiving_epa_per_play"], reference["current_receiving_epa_per_play"]),
            percentile_rank(output["current_catch_rate"], reference["current_catch_rate"]),
        ],
        axis=1,
    ).mean(axis=1)
    build = pd.concat(
        [
            percentile_rank(output["height_in"], reference["height_in"]),
            percentile_rank(output["weight_lbs"], reference["weight_lbs"]),
        ],
        axis=1,
    ).mean(axis=1)
    usage = pd.concat(
        [
            percentile_rank(output["current_target_share"], reference["current_target_share"]),
            percentile_rank(output["current_receiving_yard_share"], reference["current_receiving_yard_share"]),
        ],
        axis=1,
    ).mean(axis=1)
    output["wr_style_verticality_score"] = verticality.round(1)
    output["wr_style_efficiency_score"] = efficiency.round(1)
    output["wr_style_build_score"] = build.round(1)
    output["wr_usage_score"] = usage.round(1)
    output["wr_usage_tier"] = np.select(
        [usage.ge(75.0), usage.ge(40.0)],
        ["featured", "secondary"],
        default="complementary",
    )

    tags = []
    for index in output.index:
        vertical_tag = style_bucket(
            float(verticality.loc[index]), "vertical", "short-area", "balanced-depth"
        )
        efficiency_tag = style_bucket(
            float(efficiency.loc[index]), "efficient", "efficiency-risk", "neutral-efficiency"
        )
        build_tag = style_bucket(
            float(build.loc[index]), "big-bodied", "smaller-framed", "average-build"
        )
        tags.append(
            " · ".join(
                [str(output.at[index, "wr_usage_tier"]).title(), vertical_tag, efficiency_tag, build_tag]
            )
        )
    output["wr_style_tags"] = tags
    output["wr_style_confidence"] = np.select(
        [
            output["wr_cluster_membership_max"].ge(0.70)
            & output["profile_eligible"].map(bool),
            output["wr_cluster_membership_max"].ge(0.50)
            & output["profile_eligible"].map(bool),
        ],
        ["high", "moderate"],
        default="low",
    )
    return output


def outcome_stats(train: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, dict[str, float]]:
    complete = train["future_3yr_complete"].astype(bool)
    observed = train.loc[complete].copy()
    observed["_cluster"] = labels.loc[observed.index]
    observed["_entry"] = observed["nfl_entry_3yr"].astype(float)
    observed["_useful"] = observed["useful_3yr"].astype(float)
    observed["_ppr"] = numeric(observed, "future_3yr_ppr")
    observed["_ppg"] = numeric(observed, "future_3yr_ppg")
    global_stats = {
        "entry_rate": float(observed["_entry"].mean()) if not observed.empty else 0.0,
        "useful_rate": float(observed["_useful"].mean()) if not observed.empty else 0.0,
        "expected_3yr_ppr": float(observed["_ppr"].mean()) if not observed.empty else 0.0,
        "expected_3yr_ppg": float(observed["_ppg"].mean()) if not observed.empty else 0.0,
        "outcome_n": int(len(observed)),
    }
    if observed.empty:
        return pd.DataFrame(), global_stats
    grouped = observed.groupby("_cluster").agg(
        profile_outcome_n=("_ppr", "size"),
        entry_sum=("_entry", "sum"),
        useful_sum=("_useful", "sum"),
        ppr_sum=("_ppr", "sum"),
        ppg_sum=("_ppg", "sum"),
        entry_rate=("_entry", "mean"),
        useful_rate=("_useful", "mean"),
        expected_3yr_ppr=("_ppr", "mean"),
        expected_3yr_ppg=("_ppg", "mean"),
    )
    grouped["failure_rate"] = 1.0 - grouped["useful_rate"]
    grouped["entry_lift"] = grouped["entry_rate"].div(global_stats["entry_rate"]).replace([np.inf, -np.inf], np.nan)
    grouped["useful_lift"] = grouped["useful_rate"].div(global_stats["useful_rate"]).replace([np.inf, -np.inf], np.nan)
    denominator = grouped["profile_outcome_n"] + OUTCOME_PRIOR_ROWS
    grouped["entry_rate_shrunk"] = (grouped["entry_sum"] + global_stats["entry_rate"] * OUTCOME_PRIOR_ROWS) / denominator
    grouped["useful_rate_shrunk"] = (grouped["useful_sum"] + global_stats["useful_rate"] * OUTCOME_PRIOR_ROWS) / denominator
    grouped["expected_3yr_ppr_shrunk"] = (grouped["ppr_sum"] + global_stats["expected_3yr_ppr"] * OUTCOME_PRIOR_ROWS) / denominator
    grouped["expected_3yr_ppg_shrunk"] = (grouped["ppg_sum"] + global_stats["expected_3yr_ppg"] * OUTCOME_PRIOR_ROWS) / denominator
    return grouped.reset_index().rename(columns={"_cluster": "cluster_id"}), global_stats


def apply_projection(
    frame: pd.DataFrame,
    labels: pd.Series,
    probabilities: np.ndarray,
    uncertainty: pd.Series,
    stats: pd.DataFrame,
    global_stats: dict[str, float],
) -> pd.DataFrame:
    output = frame.copy()
    output["wr_cluster_id"] = labels.astype(int)
    output["wr_cluster_membership_max"] = probabilities.max(axis=1)
    output["wr_cluster_membership_uncertainty"] = uncertainty
    output["wr_cluster_membership_entropy"] = (
        -(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum(axis=1)
        / np.log(probabilities.shape[1])
        if probabilities.shape[1] > 1 else 0.0
    )
    # Keep the previous field name for compatibility; it now represents
    # membership uncertainty rather than geometric distance.
    output["wr_cluster_min_distance"] = uncertainty
    for cluster_id in range(probabilities.shape[1]):
        output[f"wr_cluster_probability_{cluster_id}"] = probabilities[:, cluster_id]
    if stats.empty:
        for column in [
            "wr_cluster_label", "wr_cluster_support_n", "wr_cluster_outcome_n",
            "wr_cluster_entry_rate", "wr_cluster_useful_rate", "wr_cluster_failure_rate",
            "wr_cluster_expected_3yr_ppr", "wr_cluster_expected_3yr_ppg", "wr_cluster_entry_lift",
            "wr_cluster_useful_lift", "wr_role_blended_outcome_n",
            "wr_role_blended_entry_rate", "wr_role_blended_useful_rate",
            "wr_role_blended_failure_rate", "wr_role_blended_expected_3yr_ppr",
            "wr_role_blended_expected_3yr_ppg", "wr_role_blended_entry_lift",
            "wr_role_blended_useful_lift", "wr_sidecar_projection",
        ]:
            output[column] = np.nan
        return output
    stat_frame = stats.set_index("cluster_id")
    output["wr_cluster_support_n"] = output["wr_cluster_id"].map(stat_frame["profile_support_n"])
    output["wr_cluster_outcome_n"] = output["wr_cluster_id"].map(stat_frame["profile_outcome_n"])
    output["wr_cluster_entry_rate"] = output["wr_cluster_id"].map(stat_frame["entry_rate_shrunk"])
    output["wr_cluster_useful_rate"] = output["wr_cluster_id"].map(stat_frame["useful_rate_shrunk"])
    output["wr_cluster_failure_rate"] = 1.0 - output["wr_cluster_useful_rate"]
    output["wr_cluster_expected_3yr_ppr"] = output["wr_cluster_id"].map(stat_frame["expected_3yr_ppr_shrunk"])
    output["wr_cluster_expected_3yr_ppg"] = output["wr_cluster_id"].map(stat_frame["expected_3yr_ppg_shrunk"])
    output["wr_cluster_entry_lift"] = output["wr_cluster_id"].map(stat_frame["entry_lift"])
    output["wr_cluster_useful_lift"] = output["wr_cluster_id"].map(stat_frame["useful_lift"])

    # The top profile remains available above for interpretability, but the
    # sidecar projection itself is posterior-weighted across all GMM roles.
    # This avoids a discontinuous forecast when a player sits near the role
    # boundary and lets uncertainty affect the outcome estimate directly.
    stat_rows = stat_frame.reindex(range(probabilities.shape[1]))
    entry_rates = pd.to_numeric(stat_rows["entry_rate_shrunk"], errors="coerce").fillna(global_stats["entry_rate"]).to_numpy()
    useful_rates = pd.to_numeric(stat_rows["useful_rate_shrunk"], errors="coerce").fillna(global_stats["useful_rate"]).to_numpy()
    ppr_rates = pd.to_numeric(stat_rows["expected_3yr_ppr_shrunk"], errors="coerce").fillna(global_stats["expected_3yr_ppr"]).to_numpy()
    ppg_rates = pd.to_numeric(stat_rows["expected_3yr_ppg_shrunk"], errors="coerce").fillna(global_stats["expected_3yr_ppg"]).to_numpy()
    output["wr_role_blended_outcome_n"] = global_stats["outcome_n"]
    output["wr_role_blended_entry_rate"] = probabilities @ entry_rates
    output["wr_role_blended_useful_rate"] = probabilities @ useful_rates
    output["wr_role_blended_failure_rate"] = 1.0 - output["wr_role_blended_useful_rate"]
    output["wr_role_blended_expected_3yr_ppr"] = probabilities @ ppr_rates
    output["wr_role_blended_expected_3yr_ppg"] = probabilities @ ppg_rates
    output["wr_role_blended_entry_lift"] = output["wr_role_blended_entry_rate"].div(global_stats["entry_rate"]).replace([np.inf, -np.inf], np.nan)
    output["wr_role_blended_useful_lift"] = output["wr_role_blended_useful_rate"].div(global_stats["useful_rate"]).replace([np.inf, -np.inf], np.nan)
    output["wr_sidecar_projection"] = output["wr_role_blended_expected_3yr_ppr"]
    return output


def profile_summary(train: pd.DataFrame, labels: pd.Series, columns: list[str], stats: pd.DataFrame) -> pd.DataFrame:
    global_mean = feature_matrix(train, columns).mean()
    global_scale = feature_matrix(train, columns).std().replace(0.0, np.nan)
    summary_rows = []
    support = labels.value_counts()
    for cluster_id in sorted(labels.unique()):
        members = train.loc[labels.eq(cluster_id)]
        raw_mean = feature_matrix(members, columns).mean()
        relative_scores = _style_relative_scores(raw_mean, global_mean, global_scale)
        record = {
            "cluster_id": int(cluster_id),
            "cluster_label": cluster_label(raw_mean, global_mean, global_scale),
            "cluster_description": cluster_description(raw_mean, global_mean, global_scale),
            "profile_support_n": int(support.get(cluster_id, 0)),
            "style_verticality_relative": relative_scores["verticality"],
            "style_efficiency_relative": relative_scores["efficiency"],
            "style_size_relative": relative_scores["size"],
        }
        if not stats.empty:
            row = stats[stats["cluster_id"].eq(cluster_id)]
            if not row.empty:
                record.update(row.iloc[0].to_dict())
        for column in columns:
            record[f"mean_{column}"] = raw_mean.get(column)
        summary_rows.append(record)
    return pd.DataFrame(summary_rows)


def fit_and_project(train: pd.DataFrame, target: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    train = train[train["profile_eligible"]].copy()
    target = target.copy()
    imputer, scaler, clusterer, train_labels, train_probabilities, columns, sweep = fit_clusterer(train)
    train_labels = pd.Series(train_labels, index=train.index)
    train_uncertainty = pd.Series(1.0 - train_probabilities.max(axis=1), index=train.index, dtype=float)
    target_labels, target_probabilities, target_uncertainty = assign_clusters(target, imputer, scaler, clusterer, columns)
    stats, global_stats = outcome_stats(train, train_labels)
    if not stats.empty:
        support = train_labels.value_counts().rename("profile_support_n")
        stats = stats.merge(support, left_on="cluster_id", right_index=True, how="left")
    target_projection = apply_projection(target, target_labels, target_probabilities, target_uncertainty, stats, global_stats)
    train_projection = apply_projection(train, train_labels, train_probabilities, train_uncertainty, stats, global_stats)
    target_projection = attach_style_descriptors(target_projection, train)
    train_projection = attach_style_descriptors(train_projection, train)
    summary = profile_summary(train, train_labels, columns, stats)
    summary["global_entry_rate"] = global_stats["entry_rate"]
    summary["global_useful_rate"] = global_stats["useful_rate"]
    summary["global_expected_3yr_ppr"] = global_stats["expected_3yr_ppr"]
    meta = {
        "feature_columns": columns,
        "cluster_count": int(clusterer.n_components),
        "training_rows": int(len(train)),
        "target_rows": int(len(target)),
        "global_outcome_n": int(global_stats["outcome_n"]),
        "global_entry_rate": global_stats["entry_rate"],
        "global_useful_rate": global_stats["useful_rate"],
        "global_expected_3yr_ppr": global_stats["expected_3yr_ppr"],
        "global_expected_3yr_ppg": global_stats["expected_3yr_ppg"],
        "cluster_prior_rows": OUTCOME_PRIOR_ROWS,
        "minimum_profile_targets": MIN_TARGETS,
        "minimum_profile_games": MIN_GAMES,
        "minimum_cluster_support": MIN_CLUSTER_SUPPORT,
        "preferred_minimum_clusters": PREFERRED_MIN_CLUSTERS,
        "silhouette_tolerance": SILHOUETTE_TOLERANCE,
        "excluded_volume_features": [
            "current_games", "current_targets_per_game", "current_receptions_per_game",
            "current_receiving_yards_per_game", "current_opportunity_per_game",
            "current_team_opportunity_share", "team_pass_rate",
        ],
        "silhouette_sweep": sweep.to_dict(orient="records"),
        "selected_silhouette_score": (
            float(sweep.loc[sweep["cluster_count"].eq(clusterer.n_components), "silhouette_score"].iloc[0])
            if not sweep.loc[sweep["cluster_count"].eq(clusterer.n_components), "silhouette_score"].dropna().empty
            else None
        ),
    }
    return target_projection, train_projection, {"meta": meta, "summary": summary}


def validate_walk_forward(profiles: pd.DataFrame, score_season: int) -> tuple[pd.DataFrame, dict[str, object]]:
    complete = profiles[profiles["profile_eligible"] & profiles["future_3yr_complete"]].copy()
    classes = sorted(int(value) for value in complete["class_season"].dropna().unique() if int(value) < score_season)
    rows = []
    for held_out_class in classes:
        train = complete[complete["class_season"].lt(held_out_class)].copy()
        test = complete[complete["class_season"].eq(held_out_class)].copy()
        if len(train) < 150 or len(test) < 10:
            continue
        projected, _, details = fit_and_project(train, test)
        actual_entry = test["nfl_entry_3yr"].astype(int)
        actual_useful = test["useful_3yr"].astype(int)
        p_entry = pd.to_numeric(projected["wr_role_blended_entry_rate"], errors="coerce").clip(0.0, 1.0)
        p_useful = pd.to_numeric(projected["wr_role_blended_useful_rate"], errors="coerce").clip(0.0, 1.0)
        p_entry_top = pd.to_numeric(projected["wr_cluster_entry_rate"], errors="coerce").clip(0.0, 1.0)
        p_useful_top = pd.to_numeric(projected["wr_cluster_useful_rate"], errors="coerce").clip(0.0, 1.0)
        rows.append({
            "held_out_class": held_out_class,
            "training_rows": len(train),
            "test_rows": len(test),
            "cluster_count": details["meta"]["cluster_count"],
            "entry_rate_actual": float(actual_entry.mean()),
            "entry_rate_predicted": float(p_entry.mean()),
            "entry_brier": float(brier_score_loss(actual_entry, p_entry)),
            "entry_auc": float(roc_auc_score(actual_entry, p_entry)) if actual_entry.nunique() > 1 else None,
            "entry_brier_top_profile": float(brier_score_loss(actual_entry, p_entry_top)),
            "entry_auc_top_profile": float(roc_auc_score(actual_entry, p_entry_top)) if actual_entry.nunique() > 1 else None,
            "useful_rate_actual": float(actual_useful.mean()),
            "useful_rate_predicted": float(p_useful.mean()),
            "useful_brier": float(brier_score_loss(actual_useful, p_useful)),
            "useful_auc": float(roc_auc_score(actual_useful, p_useful)) if actual_useful.nunique() > 1 else None,
            "useful_brier_top_profile": float(brier_score_loss(actual_useful, p_useful_top)),
            "useful_auc_top_profile": float(roc_auc_score(actual_useful, p_useful_top)) if actual_useful.nunique() > 1 else None,
            "useful_average_precision": float(average_precision_score(actual_useful, p_useful)) if actual_useful.sum() else None,
            "cluster_useful_spread": float(projected.groupby("wr_cluster_id")["useful_3yr"].mean().max() - projected.groupby("wr_cluster_id")["useful_3yr"].mean().min()) if projected["wr_cluster_id"].nunique() > 1 else None,
        })
    validation = pd.DataFrame(rows)
    summary = {
        "splits": int(len(validation)),
        "rows": int(validation["test_rows"].sum()) if not validation.empty else 0,
        "mean_entry_brier": float(validation["entry_brier"].mean()) if not validation.empty else None,
        "mean_entry_auc": float(validation["entry_auc"].dropna().mean()) if not validation.empty and validation["entry_auc"].notna().any() else None,
        "mean_entry_brier_top_profile": float(validation["entry_brier_top_profile"].mean()) if not validation.empty else None,
        "mean_entry_auc_top_profile": float(validation["entry_auc_top_profile"].dropna().mean()) if not validation.empty and validation["entry_auc_top_profile"].notna().any() else None,
        "mean_useful_brier": float(validation["useful_brier"].mean()) if not validation.empty else None,
        "mean_useful_auc": float(validation["useful_auc"].dropna().mean()) if not validation.empty and validation["useful_auc"].notna().any() else None,
        "mean_useful_brier_top_profile": float(validation["useful_brier_top_profile"].mean()) if not validation.empty else None,
        "mean_useful_auc_top_profile": float(validation["useful_auc_top_profile"].dropna().mean()) if not validation.empty and validation["useful_auc_top_profile"].notna().any() else None,
        "mean_useful_average_precision": float(validation["useful_average_precision"].dropna().mean()) if not validation.empty and validation["useful_average_precision"].notna().any() else None,
        "mean_cluster_useful_spread": float(validation["cluster_useful_spread"].dropna().mean()) if not validation.empty and validation["cluster_useful_spread"].notna().any() else None,
    }
    return validation, summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profiles = build_wr_profiles(
        args.college_path, args.linkage_path, args.recruiting_path,
        args.nfl_season_path, args.outcome_max_season,
    )
    history, validation_summary = validate_walk_forward(profiles, args.score_season)
    historical_train = profiles[
        profiles["profile_eligible"]
        & profiles["future_3yr_complete"]
        & profiles["class_season"].lt(args.score_season)
    ].copy()
    current = profiles[profiles["class_season"].eq(args.score_season)].copy()
    current, historical_projection, details = fit_and_project(historical_train, current)
    summary = details["summary"]
    label_map = summary.set_index("cluster_id")["cluster_label"].to_dict()
    current["wr_cluster_label"] = current["wr_cluster_id"].map(label_map)
    historical_projection["wr_cluster_label"] = historical_projection["wr_cluster_id"].map(label_map)
    historical_projection["projection_set"] = "historical_fit"
    current["projection_set"] = "current_class"
    all_profiles = pd.concat([historical_projection, current], ignore_index=True, sort=False)

    metrics = {
        "model_version": "wr_playstyle_gmm_sidecar_v3_style_first",
        "position": "WR",
        "score_season": args.score_season,
        "profile_features": details["meta"]["feature_columns"],
        "cluster_count": details["meta"]["cluster_count"],
        "selected_cluster_count": details["meta"]["cluster_count"],
        "selected_silhouette_score": details["meta"]["selected_silhouette_score"],
        "silhouette_sweep": details["meta"]["silhouette_sweep"],
        "historical_training_rows": details["meta"]["training_rows"],
        "current_rows": details["meta"]["target_rows"],
        "current_eligible_rows": int(current["profile_eligible"].sum()),
        "current_small_sample_rows": int((~current["profile_eligible"]).sum()),
        "global_outcome_n": details["meta"]["global_outcome_n"],
        "global_entry_rate": details["meta"]["global_entry_rate"],
        "global_useful_rate": details["meta"]["global_useful_rate"],
        "global_expected_3yr_ppr": details["meta"]["global_expected_3yr_ppr"],
        "global_expected_3yr_ppg": details["meta"]["global_expected_3yr_ppg"],
        "minimum_profile_targets": MIN_TARGETS,
        "minimum_profile_games": MIN_GAMES,
        "minimum_cluster_support": MIN_CLUSTER_SUPPORT,
        "style_axes": {
            "verticality": "percentile blend of yards/reception, yards/target, and explosive-play rate",
            "efficiency": "percentile blend of receiving EPA/play and catch rate",
            "build": "percentile blend of height and weight",
            "usage_context": "percentile blend of target share and receiving-yard share; not used for clustering",
        },
        "useful_ppg_threshold": USEFUL_PPG_THRESHOLD,
        "validation": validation_summary,
        "outcome_definition": {
            "entry_3yr": "any NFL games within three seasons",
            "useful_3yr": f"three-year NFL fantasy PPG >= {USEFUL_PPG_THRESHOLD} for WR",
            "projection": "posterior-weighted blend of GMM style-profile empirical rates/means shrunk toward the global WR prior; top profile and full membership probabilities are retained",
        },
    }
    all_profiles.to_parquet(args.output_dir / "wr_cluster_profiles.parquet", index=False, compression="zstd")
    current.to_parquet(args.output_dir / "wr_cluster_current_predictions.parquet", index=False, compression="zstd")
    current.to_csv(args.output_dir / f"wr_{args.score_season}_sidecar.csv", index=False)
    summary.to_csv(args.output_dir / "wr_cluster_summary.csv", index=False)
    history.to_csv(args.output_dir / "wr_cluster_validation.csv", index=False)
    (args.output_dir / "wr_cluster_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "profiles": len(profiles),
        "historical_training_rows": len(historical_train),
        "current_rows": len(current),
        "clusters": int(details["meta"]["cluster_count"]),
        "output_dir": str(args.output_dir),
        "validation": validation_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
