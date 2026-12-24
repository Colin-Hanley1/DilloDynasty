#!/usr/bin/env python3
"""Walk-forward backtest for the unified college-to-NFL Bayesian experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_nfl_dynasty_model import (  # noqa: E402
    POSITIONS,
    ROSTER_COLUMNS,
    REGULAR_SEASON_GAMES,
    add_age_features,
    player_live_record,
    position_baselines,
    position_likelihood_scales,
    read_current_roster,
    read_linkage,
    read_players,
    read_weekly_games,
)
from build_unified_bayesian_experiment import (  # noqa: E402
    AVAILABILITY_WEIGHT,
    DEFAULT_COLLEGE_DIR,
    DEFAULT_LINKAGE_PATH,
    DEFAULT_NFL_SEASON_PATH,
    DEFAULT_WEEKLY_DIR,
    HORIZONS,
    NFL_REPLACEMENT_PPG,
    VALUE_WEIGHTS,
    add_college_features,
    availability_posterior,
    build_college_summary,
    college_age_factor,
    entry_probability,
    fit_entry_models,
    fit_translation,
    forecast_record,
    first_nfl_seasons,
    normalize_ids,
    posterior_from_history,
    read_college_ages,
    read_college_games,
)


DEFAULT_OUTPUT_DIR = ROOT / "data" / "fantasy_model_unified_experiment"
MODEL_VERSION = "unified_bayesian_walk_forward_backtest_v1"
COLLEGE_FOLDS = tuple(range(2017, 2023))
NFL_SEASONS = tuple(range(2019, 2025))
NFL_CHECKPOINTS = (4, 8, 12)
ENTRY_HORIZON = 2


def json_default(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def spearman(left: pd.Series, right: pd.Series) -> float | None:
    values = pd.DataFrame({"left": left, "right": right}).dropna()
    if len(values) < 3 or values["left"].nunique() < 2 or values["right"].nunique() < 2:
        return None
    return float(values["left"].rank().corr(values["right"].rank()))


def interval_coverage(actual: pd.Series, low: pd.Series, high: pd.Series) -> float | None:
    values = pd.DataFrame({"actual": actual, "low": low, "high": high}).dropna()
    if values.empty:
        return None
    return float(values["actual"].between(values["low"], values["high"]).mean())


def production_metrics(frame: pd.DataFrame, prediction: str, actual: str, low: str, high: str) -> dict[str, float | None]:
    values = frame[[prediction, actual, low, high]].dropna()
    if values.empty:
        return {"n": 0.0, "spearman": None, "mae": None, "coverage_80": None}
    return {
        "n": float(len(values)),
        "spearman": spearman(values[prediction], values[actual]),
        "mae": float(mean_absolute_error(values[actual], values[prediction])),
        "coverage_80": interval_coverage(values[actual], values[low], values[high]),
    }


def apply_interval_multiplier(
    record: dict[str, object],
    multiplier: float | dict[int, float],
) -> dict[str, object]:
    """Inflate an interval without changing the point forecast.

    The raw Bayesian posterior is retained in the output. The multiplier is
    learned only from earlier walk-forward folds, so interval calibration does
    not use the current fold's outcomes.
    """
    output = dict(record)
    for horizon in HORIZONS:
        scale = multiplier[horizon] if isinstance(multiplier, dict) else multiplier
        scale = float(np.clip(scale, 1.0, 4.0))
        mean_key = f"predicted_y{horizon}"
        low_key = f"predicted_y{horizon}_low"
        high_key = f"predicted_y{horizon}_high"
        raw_low = float(output[low_key])
        raw_high = float(output[high_key])
        mean = float(output[mean_key])
        raw_half_width = max(raw_high - mean, mean - raw_low, 1e-6)
        output[f"raw_{low_key}"] = raw_low
        output[f"raw_{high_key}"] = raw_high
        output[f"interval_multiplier_y{horizon}"] = scale
        output[low_key] = max(mean - scale * raw_half_width, 0.0)
        output[high_key] = mean + scale * raw_half_width
    return output


def interval_multiplier(
    history: pd.DataFrame,
    actual: str,
    prediction: str,
    raw_low: str,
    raw_high: str,
    position: str | None = None,
) -> float:
    """Estimate a conservative interval inflation factor from prior folds."""
    if history.empty:
        return 1.0
    columns = [prediction, actual, raw_low, raw_high]
    if position is not None:
        columns.append("position")
    sample = history[columns].dropna()
    if len(sample) < 20:
        return 1.0
    widths = np.maximum(
        sample[raw_high].to_numpy(dtype=float) - sample[prediction].to_numpy(dtype=float),
        sample[prediction].to_numpy(dtype=float) - sample[raw_low].to_numpy(dtype=float),
    )
    ratios = np.abs(sample[actual].to_numpy(dtype=float) - sample[prediction].to_numpy(dtype=float)) / np.maximum(widths, 1e-6)
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) < 20:
        return 1.0
    global_scale = float(np.clip(np.quantile(ratios, 0.80), 1.0, 4.0))
    if position is None:
        return global_scale
    position_sample = sample[sample["position"].astype(str).str.upper().eq(position)]
    if len(position_sample) < 20:
        return global_scale
    position_widths = np.maximum(
        position_sample[raw_high].to_numpy(dtype=float) - position_sample[prediction].to_numpy(dtype=float),
        position_sample[prediction].to_numpy(dtype=float) - position_sample[raw_low].to_numpy(dtype=float),
    )
    position_ratios = np.abs(
        position_sample[actual].to_numpy(dtype=float) - position_sample[prediction].to_numpy(dtype=float)
    ) / np.maximum(position_widths, 1e-6)
    position_ratios = position_ratios[np.isfinite(position_ratios)]
    if len(position_ratios) < 20:
        return global_scale
    position_scale = float(np.clip(np.quantile(position_ratios, 0.80), 1.0, 4.0))
    # Stabilize early position-specific estimates toward the pooled estimate.
    weight = min(1.0, len(position_ratios) / 60.0)
    return float(np.clip(weight * position_scale + (1.0 - weight) * global_scale, 1.0, 4.0))


def build_outcome_table(nfl_season_path: Path, max_season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    nfl = pd.read_parquet(nfl_season_path).copy()
    nfl["college_player_id"] = normalize_ids(nfl["college_player_id"])
    nfl["nfl_season"] = pd.to_numeric(nfl["nfl_season"], errors="coerce")
    nfl["games_played_est"] = pd.to_numeric(nfl["games_played_est"], errors="coerce").fillna(0.0)
    nfl["fantasy_points_full_ppr"] = pd.to_numeric(nfl["fantasy_points_full_ppr"], errors="coerce").fillna(0.0)
    nfl["nfl_position"] = nfl["nfl_position"].astype(str).str.upper()
    nfl = nfl[nfl["nfl_season"].le(max_season) & nfl["nfl_position"].isin(POSITIONS)].copy()
    nfl["fantasy_points_per_game"] = nfl["fantasy_points_full_ppr"].div(nfl["games_played_est"].replace(0, np.nan))
    first = nfl[nfl["games_played_est"].gt(0)].sort_values(["college_player_id", "nfl_season"])
    first = first.drop_duplicates("college_player_id")
    first = first[["college_player_id", "nfl_season", "nfl_position", "fantasy_points_per_game"]].rename(
        columns={"nfl_season": "entry_season", "nfl_position": "position"}
    )
    first = first.rename(columns={"fantasy_points_per_game": "nfl_rookie_ppg"})
    nfl = nfl.drop(columns=["rookie_season"], errors="ignore").merge(first, on="college_player_id", how="left")
    nfl["year_index"] = nfl["nfl_season"] - nfl["entry_season"] + 1
    nfl = nfl[nfl["year_index"].between(1, 3)].copy()
    totals = nfl.pivot_table(index="college_player_id", columns="year_index", values="fantasy_points_full_ppr", aggfunc="sum")
    rates = nfl.pivot_table(index="college_player_id", columns="year_index", values="fantasy_points_per_game", aggfunc="first")
    totals.columns = [f"actual_y{int(column)}" for column in totals.columns]
    rates.columns = [f"actual_y{int(column)}_ppg" for column in rates.columns]
    outcomes = totals.join(rates, how="outer").reset_index()
    return first.rename(columns={"entry_season": "nfl_season"}), outcomes


def college_forecast_fold(
    college_summary: pd.DataFrame,
    rookie: pd.DataFrame,
    cutoff: int,
    outcome_max: int,
    interval_multipliers: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    target = college_summary[college_summary["college_last_season"].eq(cutoff)].copy()
    prior = college_summary[college_summary["college_last_season"].lt(cutoff)].copy()
    mature_prior = prior[
        prior["college_last_season"].le(cutoff - ENTRY_HORIZON)
    ].copy()
    rookie = rookie[rookie["nfl_season"].le(outcome_max)].copy()
    known_rookie = rookie[rookie["nfl_season"].le(cutoff)].copy()
    translations, linked = fit_translation(mature_prior, known_rookie)
    entry_models = fit_entry_models(mature_prior, rookie, entry_horizon=ENTRY_HORIZON)
    records = []
    for _, row in target.iterrows():
        position = str(row["position"]).upper()
        translation = translations[position]
        translated_mean = translation["intercept"] + translation["slope"] * float(row["college_posterior_rate"])
        translated_sd = float(np.sqrt(
            translation["noise"] ** 2
            + (translation["slope"] * float(row["college_posterior_sd"])) ** 2
        ))
        entry = entry_probability(position, row, entry_models)
        value_factor = entry * ((1.0 - AVAILABILITY_WEIGHT) + AVAILABILITY_WEIGHT * 0.75)
        record = {
            "fold_type": "college_entry",
            "fold_season": cutoff,
            "college_player_id": row["college_player_id"],
            "athlete_name": row["athlete_name"],
            "position": position,
            "college_posterior_rate": row["college_posterior_rate"],
            "college_effective_games": row["college_effective_games"],
            "entry_probability": entry,
        }
        record = forecast_record(
            record,
            translated_mean,
            translated_sd,
            float(row["college_current_age"]),
            position,
            value_factor,
            entry,
            0.75,
        )
        record = apply_interval_multiplier(
            record,
            {
                horizon: (interval_multipliers or {}).get(f"y{horizon}:{position}", 1.0)
                for horizon in HORIZONS
            },
        )
        records.append(record)
    return pd.DataFrame(records), {
        "translation_rows": int(len(linked)),
        "prior_players": int(len(mature_prior)),
        "target_players": int(len(target)),
    }


def evaluate_college_folds(
    college_summary: pd.DataFrame,
    rookie: pd.DataFrame,
    outcomes: pd.DataFrame,
    output_rows: list[pd.DataFrame],
) -> list[dict[str, object]]:
    fold_metrics = []
    calibration_history = pd.DataFrame()
    first_nfl_season = rookie.groupby("college_player_id")["nfl_season"].min()
    for cutoff in COLLEGE_FOLDS:
        multipliers = {
            f"y{horizon}:{position}": interval_multiplier(
                calibration_history,
                f"actual_y{horizon}",
                f"predicted_y{horizon}",
                f"raw_predicted_y{horizon}_low",
                f"raw_predicted_y{horizon}_high",
                position,
            )
            for horizon in HORIZONS
            for position in POSITIONS
        }
        prediction, fold_meta = college_forecast_fold(
            college_summary,
            rookie,
            cutoff,
            max(NFL_SEASONS),
            multipliers,
        )
        prediction = prediction.merge(outcomes, on="college_player_id", how="left")
        prediction["first_nfl_season"] = prediction["college_player_id"].map(first_nfl_season)
        prediction["entry_actual"] = (
            prediction["first_nfl_season"].notna()
            & prediction["first_nfl_season"].le(cutoff + ENTRY_HORIZON)
        )
        output_rows.append(prediction)
        calibration_history = pd.concat([calibration_history, prediction], ignore_index=True, sort=False)
        metrics: dict[str, object] = {
            "fold_type": "college_entry",
            "fold_season": cutoff,
            **fold_meta,
            "entry": {
                "n": float(len(prediction)),
                "brier": float(brier_score_loss(prediction["entry_actual"].astype(int), prediction["entry_probability"])),
                "auc": float(roc_auc_score(prediction["entry_actual"].astype(int), prediction["entry_probability"])) if prediction["entry_actual"].nunique() == 2 else None,
            },
            "production": {},
        }
        for horizon in HORIZONS:
            actual = f"actual_y{horizon}"
            if actual not in prediction:
                continue
            sample = prediction[prediction[actual].notna()].copy()
            metrics["production"][f"y{horizon}"] = production_metrics(
                sample,
                f"predicted_y{horizon}",
                actual,
                f"predicted_y{horizon}_low",
                f"predicted_y{horizon}_high",
            )
            if not sample.empty:
                position_baseline = sample.groupby("position")[actual].transform("mean")
                metrics["production"][f"y{horizon}"]["position_mean_baseline_mae"] = float(
                    mean_absolute_error(sample[actual], position_baseline)
                )
        fold_metrics.append(metrics)
    return fold_metrics


def read_roster_snapshot(path: Path, season: int, week: int) -> pd.DataFrame:
    roster = pd.read_parquet(path, columns=ROSTER_COLUMNS).copy()
    roster["gsis_id"] = normalize_ids(roster["gsis_id"])
    roster["position"] = roster["position"].astype(str).str.upper()
    roster["season"] = pd.to_numeric(roster["season"], errors="coerce")
    roster["week"] = pd.to_numeric(roster["week"], errors="coerce")
    roster = roster[
        roster["season"].eq(season)
        & roster["week"].le(week)
        & roster["game_type"].astype(str).str.upper().eq("REG")
        & roster["position"].isin(POSITIONS)
    ].copy()
    if roster.empty:
        return roster
    latest_week = int(roster["week"].max())
    roster = roster[roster["week"].eq(latest_week)].copy()
    priority = {"ACT": 4, "RES": 3, "INA": 2, "DEV": 1}
    roster["status_priority"] = roster["status"].map(priority).fillna(0)
    roster = roster.sort_values(["gsis_id", "status_priority"]).drop_duplicates("gsis_id", keep="last")
    return roster[~roster["status"].astype(str).str.upper().isin({"CUT", "RET"})].reset_index(drop=True)


def future_game_totals(games: pd.DataFrame, season: int, start_week: int, end_week: int) -> pd.DataFrame:
    future = games[
        games["season"].eq(season)
        & games["week"].gt(start_week)
        & games["week"].le(end_week)
    ].copy()
    if future.empty:
        return pd.DataFrame(columns=["player_id", "actual_total", "actual_games"])
    return future.groupby("player_id", as_index=False).agg(
        actual_total=("ppr", "sum"),
        actual_games=("game_id", "nunique"),
    )


def next_season_totals(games: pd.DataFrame, season: int) -> pd.DataFrame:
    future = games[games["season"].eq(season + 1)].copy()
    if future.empty:
        return pd.DataFrame(columns=["player_id", "next_season_total", "next_season_games"])
    return future.groupby("player_id", as_index=False).agg(
        next_season_total=("ppr", "sum"),
        next_season_games=("game_id", "nunique"),
    )


def nfl_forecast_snapshot(
    games: pd.DataFrame,
    players: pd.DataFrame,
    linkage: pd.DataFrame,
    college_summary: pd.DataFrame,
    translations: dict[str, dict[str, float]],
    roster: pd.DataFrame,
    season: int,
    week: int,
    interval_multipliers: dict[str, float] | None = None,
    use_college_prior: bool = True,
    prior_strength: float = 1.0,
) -> pd.DataFrame:
    history_games = games[(games["season"] < season) | ((games["season"].eq(season)) & games["week"].le(week))].copy()
    scales = position_likelihood_scales(history_games)
    by_player = {key: group for key, group in history_games.groupby("player_id", sort=False)}
    college_lookup = college_summary.set_index("college_player_id")
    nfl_to_college = (
        linkage.dropna(subset=["nfl_gsis_id", "college_player_id"])
        .drop_duplicates("nfl_gsis_id")
        .set_index("nfl_gsis_id")["college_player_id"]
        .to_dict()
    )
    records = []
    for _, roster_row in roster.iterrows():
        player_id = str(roster_row["gsis_id"])
        position = str(roster_row["position"]).upper()
        history = by_player.get(player_id, history_games.iloc[0:0].copy())
        college_id = nfl_to_college.get(player_id)
        college_row = college_lookup.loc[college_id] if college_id in college_lookup.index else None
        translation = translations[position]
        if (
            use_college_prior
            and prior_strength > 0.0
            and college_row is not None
            and str(college_row["position"]).upper() == position
        ):
            translated_mean = translation["intercept"] + translation["slope"] * float(college_row["college_posterior_rate"])
            translated_sd = float(np.sqrt(
                translation["noise"] ** 2
                + (translation["slope"] * float(college_row["college_posterior_sd"])) ** 2
            ))
            prior_games = float(np.clip((scales[position] / translated_sd) ** 2, 1.5, 12.0) * prior_strength)
            college_rate = float(college_row["college_posterior_rate"])
            college_sd = float(college_row["college_posterior_sd"])
            college_effective_games = float(college_row["college_effective_games"])
        else:
            translated_mean = NFL_REPLACEMENT_PPG[position]
            translated_sd = 8.0
            prior_games = 4.0
            college_id = None
            college_rate = np.nan
            college_sd = np.nan
            college_effective_games = 0.0
        posterior = posterior_from_history(
            history,
            "age_adjusted_ppr",
            translated_mean,
            prior_games,
            scales[position],
        )
        metadata = players[players["gsis_id"].eq(player_id)]
        metadata_row = metadata.iloc[0] if not metadata.empty else pd.Series(dtype=object)
        birth_year = pd.to_numeric(metadata_row.get("birth_year"), errors="coerce")
        if pd.notna(birth_year):
            current_age = float(season + 0.5 - birth_year)
        elif not history.empty and pd.notna(history.iloc[-1].get("season_age")):
            current_age = float(history.iloc[-1]["season_age"])
        else:
            current_age = 25.0
        current_age = float(np.clip(current_age, 19.0, 45.0))
        availability, availability_sd = availability_posterior(history, season)
        value_factor = (1.0 - AVAILABILITY_WEIGHT) + AVAILABILITY_WEIGHT * availability
        current = history[history["season"].eq(season)]
        current_games = int(current["game_id"].nunique()) if not current.empty else 0
        current_ppg = float(current["ppr"].sum() / current_games) if current_games else 0.0
        record = {
            "athlete_name": metadata_row.get("display_name") or roster_row.get("full_name") or "Unknown player",
            "position": position,
            "college_player_id": college_id,
            "nfl_gsis_id": player_id,
            "translated_nfl_prior_rate": translated_mean,
            "translated_nfl_prior_sd": translated_sd,
            "college_posterior_rate": college_rate,
            "college_posterior_sd": college_sd,
            "college_effective_games": college_effective_games,
            "nfl_prior_games": prior_games,
            "nfl_effective_games": posterior["effective_games"],
            "nfl_weighted_games": posterior["weighted_games"],
            "availability_posterior_sd": availability_sd,
        }
        record = forecast_record(
            record,
            posterior["mean"],
            posterior["sd"],
            current_age,
            position,
            value_factor,
            1.0,
            availability,
        )
        raw_next4 = record["projected_ppg_y1"] * 4.0
        raw_next4_low = record["projected_ppg_y1_low"] * 4.0
        raw_next4_high = record["projected_ppg_y1_high"] * 4.0
        raw_next_season = record["predicted_y1"]
        raw_next_season_low = record["predicted_y1_low"]
        raw_next_season_high = record["predicted_y1_high"]
        next4_scale = (interval_multipliers or {}).get(f"next4:{position}", 1.0)
        next_season_scale = (interval_multipliers or {}).get(f"next_season:{position}", 1.0)
        next4_half_width = max(raw_next4_high - raw_next4, raw_next4 - raw_next4_low, 1e-6)
        next_season_half_width = max(raw_next_season_high - raw_next_season, raw_next_season - raw_next_season_low, 1e-6)
        effective_evidence = posterior["effective_games"] + prior_games
        records.append({
            "fold_type": "nfl_rolling",
            "fold_season": season,
            "fold_week": week,
            "player_id": player_id,
            "athlete_name": record["athlete_name"],
            "position": record["position"],
            "college_player_id": college_id,
            "translated_nfl_prior_rate": translated_mean,
            "translated_nfl_prior_sd": translated_sd,
            "nfl_prior_games": prior_games,
            "nfl_effective_games": posterior["effective_games"],
            "predicted_next4": raw_next4,
            "predicted_next4_low": max(raw_next4 - next4_scale * next4_half_width, 0.0),
            "predicted_next4_high": raw_next4 + next4_scale * next4_half_width,
            "raw_predicted_next4_low": raw_next4_low,
            "raw_predicted_next4_high": raw_next4_high,
            "interval_multiplier_next4": next4_scale,
            "predicted_next_season": raw_next_season,
            "predicted_next_season_low": max(raw_next_season - next_season_scale * next_season_half_width, 0.0),
            "predicted_next_season_high": raw_next_season + next_season_scale * next_season_half_width,
            "raw_predicted_next_season_low": raw_next_season_low,
            "raw_predicted_next_season_high": raw_next_season_high,
            "interval_multiplier_next_season": next_season_scale,
            "current_ppg_baseline_next4": current_ppg * 4.0,
            "current_ppg_baseline_next_season": current_ppg * REGULAR_SEASON_GAMES,
            "uncertainty_band": "Low" if effective_evidence >= 18 else "Moderate" if effective_evidence >= 8 else "High" if effective_evidence >= 3 else "Very high",
        })
    return pd.DataFrame(records)


def evaluate_nfl_folds(
    games: pd.DataFrame,
    players: pd.DataFrame,
    linkage: pd.DataFrame,
    college_summary: pd.DataFrame,
    rookie: pd.DataFrame,
    weekly_dir: Path,
    output_rows: list[pd.DataFrame],
) -> list[dict[str, object]]:
    fold_metrics = []
    calibration_history = pd.DataFrame()
    replacement_calibration_history = pd.DataFrame()
    for season in NFL_SEASONS:
        roster_path = weekly_dir / f"roster_weekly_{season}.parquet"
        if not roster_path.exists():
            continue
        prior_college = college_summary[college_summary["college_last_season"].lt(season)].copy()
        prior_rookie = rookie[rookie["nfl_season"].lt(season)].copy()
        translations, _ = fit_translation(prior_college, prior_rookie)
        for week in NFL_CHECKPOINTS:
            roster = read_roster_snapshot(roster_path, season, week)
            if roster.empty:
                continue
            multipliers = {
                f"{target}:{position}": interval_multiplier(
                    calibration_history,
                    actual,
                    prediction_column,
                    raw_low,
                    raw_high,
                    position,
                )
                for target, actual, prediction_column, raw_low, raw_high in (
                    (
                        "next4",
                        "actual_next4",
                        "predicted_next4",
                        "raw_predicted_next4_low",
                        "raw_predicted_next4_high",
                    ),
                    (
                        "next_season",
                        "actual_next_season",
                        "predicted_next_season",
                        "raw_predicted_next_season_low",
                        "raw_predicted_next_season_high",
                    ),
                )
                for position in POSITIONS
            }
            replacement_multipliers = {
                f"{target}:{position}": interval_multiplier(
                    replacement_calibration_history,
                    actual,
                    prediction_column,
                    raw_low,
                    raw_high,
                    position,
                )
                for target, actual, prediction_column, raw_low, raw_high in (
                    (
                        "next4",
                        "actual_next4",
                        "predicted_next4",
                        "raw_predicted_next4_low",
                        "raw_predicted_next4_high",
                    ),
                    (
                        "next_season",
                        "actual_next_season",
                        "predicted_next_season",
                        "raw_predicted_next_season_low",
                        "raw_predicted_next_season_high",
                    ),
                )
                for position in POSITIONS
            }
            prediction = nfl_forecast_snapshot(
                games,
                players,
                linkage,
                college_summary,
                translations,
                roster,
                season,
                week,
                multipliers,
            )
            replacement = nfl_forecast_snapshot(
                games,
                players,
                linkage,
                college_summary,
                translations,
                roster,
                season,
                week,
                replacement_multipliers,
                use_college_prior=False,
            )
            ablation_predictions: dict[float, pd.DataFrame] = {0.0: replacement}
            for strength in (0.25, 0.50):
                ablation_predictions[strength] = nfl_forecast_snapshot(
                    games,
                    players,
                    linkage,
                    college_summary,
                    translations,
                    roster,
                    season,
                    week,
                    {},
                    prior_strength=strength,
                )
            next4 = future_game_totals(games, season, week, week + 4)
            next_season = next_season_totals(games, season)
            def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
                frame = frame.merge(next4, on="player_id", how="left")
                frame = frame.merge(next_season, on="player_id", how="left")
                frame["actual_next4"] = frame["actual_total"]
                frame["actual_next_season"] = frame["next_season_total"]
                return frame

            prediction = add_targets(prediction)
            replacement = add_targets(replacement)
            for strength, candidate in list(ablation_predictions.items()):
                ablation_predictions[strength] = add_targets(candidate)
            comparison_columns = [
                "predicted_next4",
                "predicted_next4_low",
                "predicted_next4_high",
                "raw_predicted_next4_low",
                "raw_predicted_next4_high",
                "interval_multiplier_next4",
                "predicted_next_season",
                "predicted_next_season_low",
                "predicted_next_season_high",
                "raw_predicted_next_season_low",
                "raw_predicted_next_season_high",
                "interval_multiplier_next_season",
            ]
            replacement_for_output = replacement[["player_id"] + comparison_columns].rename(
                columns={column: f"replacement_{column}" for column in comparison_columns}
            )
            prediction = prediction.merge(replacement_for_output, on="player_id", how="left")
            output_rows.append(prediction)
            calibration_history = pd.concat([calibration_history, prediction], ignore_index=True, sort=False)
            replacement_calibration_history = pd.concat(
                [replacement_calibration_history, replacement],
                ignore_index=True,
                sort=False,
            )
            metrics: dict[str, object] = {
                "fold_type": "nfl_rolling",
                "fold_season": season,
                "fold_week": week,
                "n": float(len(prediction)),
                "next4": production_metrics(
                    prediction,
                    "predicted_next4",
                    "actual_next4",
                    "predicted_next4_low",
                    "predicted_next4_high",
                ),
                "next_season": {},
            }
            replacement_metrics: dict[str, object] = {
                "next4": production_metrics(
                    replacement,
                    "predicted_next4",
                    "actual_next4",
                    "predicted_next4_low",
                    "predicted_next4_high",
                ),
                "next_season": {},
            }
            prior_strength_metrics: dict[str, object] = {}
            for strength, candidate in ablation_predictions.items():
                candidate_next4 = candidate[candidate["actual_next4"].notna()].copy()
                candidate_next_season = candidate[candidate["actual_next_season"].notna()].copy()
                prior_strength_metrics[str(strength)] = {
                    "next4": {
                        "n": float(len(candidate_next4)),
                        "spearman": spearman(candidate_next4["predicted_next4"], candidate_next4["actual_next4"]),
                        "mae": float(mean_absolute_error(candidate_next4["actual_next4"], candidate_next4["predicted_next4"]))
                        if not candidate_next4.empty else None,
                    },
                    "next_season": {
                        "n": float(len(candidate_next_season)),
                        "spearman": spearman(candidate_next_season["predicted_next_season"], candidate_next_season["actual_next_season"]),
                        "mae": float(mean_absolute_error(candidate_next_season["actual_next_season"], candidate_next_season["predicted_next_season"]))
                        if not candidate_next_season.empty else None,
                    },
                }
            next4_sample = prediction[prediction["actual_next4"].notna()].copy()
            if not next4_sample.empty:
                metrics["next4"]["current_ppg_baseline_mae"] = float(
                    mean_absolute_error(
                        next4_sample["actual_next4"],
                        next4_sample["current_ppg_baseline_next4"],
                    )
                )
            replacement_next4_sample = replacement[replacement["actual_next4"].notna()].copy()
            if not replacement_next4_sample.empty:
                replacement_metrics["next4"]["current_ppg_baseline_mae"] = float(
                    mean_absolute_error(
                        replacement_next4_sample["actual_next4"],
                        replacement_next4_sample["current_ppg_baseline_next4"],
                    )
                )
            next_season_sample = prediction[prediction["actual_next_season"].notna()].copy()
            if not next_season_sample.empty:
                metrics["next_season"] = production_metrics(
                    next_season_sample,
                    "predicted_next_season",
                    "actual_next_season",
                    "predicted_next_season_low",
                    "predicted_next_season_high",
                )
                metrics["next_season"]["current_ppg_baseline_mae"] = float(
                    mean_absolute_error(
                        next_season_sample["actual_next_season"],
                        next_season_sample["current_ppg_baseline_next_season"],
                    )
                )
            replacement_next_season_sample = replacement[replacement["actual_next_season"].notna()].copy()
            if not replacement_next_season_sample.empty:
                replacement_metrics["next_season"] = production_metrics(
                    replacement_next_season_sample,
                    "predicted_next_season",
                    "actual_next_season",
                    "predicted_next_season_low",
                    "predicted_next_season_high",
                )
                replacement_metrics["next_season"]["current_ppg_baseline_mae"] = float(
                    mean_absolute_error(
                        replacement_next_season_sample["actual_next_season"],
                        replacement_next_season_sample["current_ppg_baseline_next_season"],
                    )
                )
            metrics["comparisons"] = {"replacement_prior": replacement_metrics}
            metrics["prior_strength_ablation"] = prior_strength_metrics
            fold_metrics.append(metrics)
    return fold_metrics


def aggregate_metrics(
    predictions: pd.DataFrame,
    nfl_fold_metrics: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Summarize pooled out-of-fold performance and calibration."""
    output: dict[str, object] = {}
    college = predictions[predictions["fold_type"].eq("college_entry")].copy()
    if not college.empty:
        entry_actual = college["entry_actual"].astype(int)
        output["college_entry"] = {
            "n": float(len(college)),
            "brier": float(brier_score_loss(entry_actual, college["entry_probability"])),
            "auc": float(roc_auc_score(entry_actual, college["entry_probability"]))
            if entry_actual.nunique() == 2 else None,
        }
        production: dict[str, object] = {}
        for horizon in HORIZONS:
            actual = f"actual_y{horizon}"
            if actual not in college:
                continue
            sample = college[college[actual].notna()].copy()
            if sample.empty:
                continue
            metric = production_metrics(
                sample,
                f"predicted_y{horizon}",
                actual,
                f"predicted_y{horizon}_low",
                f"predicted_y{horizon}_high",
            )
            raw_low = f"raw_predicted_y{horizon}_low"
            raw_high = f"raw_predicted_y{horizon}_high"
            metric["raw_coverage_80"] = interval_coverage(
                sample[actual],
                sample[raw_low],
                sample[raw_high],
            )
            position_mean = sample.groupby("position")[actual].transform("mean")
            metric["position_mean_baseline_mae"] = float(
                mean_absolute_error(sample[actual], position_mean)
            )
            production[f"y{horizon}"] = metric
        output["college_production"] = production

    nfl = predictions[predictions["fold_type"].eq("nfl_rolling")].copy()
    if not nfl.empty:
        production = {}
        for target, actual, prediction, low, high, raw_low, raw_high, baseline in (
            (
                "next4",
                "actual_next4",
                "predicted_next4",
                "predicted_next4_low",
                "predicted_next4_high",
                "raw_predicted_next4_low",
                "raw_predicted_next4_high",
                "current_ppg_baseline_next4",
            ),
            (
                "next_season",
                "actual_next_season",
                "predicted_next_season",
                "predicted_next_season_low",
                "predicted_next_season_high",
                "raw_predicted_next_season_low",
                "raw_predicted_next_season_high",
                "current_ppg_baseline_next_season",
            ),
        ):
            sample = nfl[nfl[actual].notna()].copy()
            if sample.empty:
                continue
            metric = production_metrics(sample, prediction, actual, low, high)
            metric["raw_coverage_80"] = interval_coverage(sample[actual], sample[raw_low], sample[raw_high])
            metric["current_ppg_baseline_mae"] = float(
                mean_absolute_error(sample[actual], sample[baseline])
            )
            production[target] = metric
        output["nfl_rolling"] = production
        replacement_production = {}
        for target, actual, prediction, low, high, raw_low, raw_high in (
            (
                "next4",
                "actual_next4",
                "replacement_predicted_next4",
                "replacement_predicted_next4_low",
                "replacement_predicted_next4_high",
                "replacement_raw_predicted_next4_low",
                "replacement_raw_predicted_next4_high",
            ),
            (
                "next_season",
                "actual_next_season",
                "replacement_predicted_next_season",
                "replacement_predicted_next_season_low",
                "replacement_predicted_next_season_high",
                "replacement_raw_predicted_next_season_low",
                "replacement_raw_predicted_next_season_high",
            ),
        ):
            sample = nfl[nfl[actual].notna()].copy()
            if sample.empty:
                continue
            metric = production_metrics(sample, prediction, actual, low, high)
            metric["raw_coverage_80"] = interval_coverage(sample[actual], sample[raw_low], sample[raw_high])
            replacement_baseline = (
                "current_ppg_baseline_next4" if target == "next4" else "current_ppg_baseline_next_season"
            )
            metric["current_ppg_baseline_mae"] = float(
                mean_absolute_error(sample[actual], sample[replacement_baseline])
            )
            replacement_production[target] = metric
        output["nfl_rolling_comparison"] = {"replacement_prior": replacement_production}
    if nfl_fold_metrics:
        ablation: dict[str, dict[str, object]] = {}
        for fold in nfl_fold_metrics:
            for strength, targets in fold.get("prior_strength_ablation", {}).items():
                target_output = ablation.setdefault(strength, {})
                for target, metric in targets.items():
                    bucket = target_output.setdefault(target, {"n": 0.0, "weighted_mae": 0.0, "spearman_values": []})
                    n = float(metric.get("n") or 0.0)
                    mae = metric.get("mae")
                    rho = metric.get("spearman")
                    bucket["n"] += n
                    if mae is not None:
                        bucket["weighted_mae"] += n * float(mae)
                    if rho is not None:
                        bucket["spearman_values"].append(float(rho))
        for targets in ablation.values():
            for metric in targets.values():
                n = float(metric.pop("n"))
                weighted_mae = float(metric.pop("weighted_mae"))
                spearman_values = metric.pop("spearman_values")
                metric["n"] = n
                metric["mae"] = weighted_mae / n if n else None
                metric["mean_fold_spearman"] = float(np.mean(spearman_values)) if spearman_values else None
        output["nfl_prior_strength_ablation"] = ablation
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekly-dir", type=Path, default=DEFAULT_WEEKLY_DIR)
    parser.add_argument("--college-dir", type=Path, default=DEFAULT_COLLEGE_DIR)
    parser.add_argument("--players-path", type=Path, default=DEFAULT_WEEKLY_DIR / "players.parquet")
    parser.add_argument("--nfl-season-path", type=Path, default=DEFAULT_NFL_SEASON_PATH)
    parser.add_argument("--linkage-path", type=Path, default=DEFAULT_LINKAGE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    college_games = add_college_features(read_college_games(args.college_dir), read_college_ages(args.college_dir))
    college_summary, _ = build_college_summary(college_games)
    players = read_players(args.players_path)
    linkage = read_linkage(args.linkage_path)
    nfl_games = add_age_features(read_weekly_games(args.weekly_dir), players)
    rookie, outcomes = build_outcome_table(args.nfl_season_path, max(NFL_SEASONS))

    all_prediction_rows: list[pd.DataFrame] = []
    college_metrics = evaluate_college_folds(college_summary, rookie, outcomes, all_prediction_rows)
    nfl_metrics = evaluate_nfl_folds(
        nfl_games,
        players,
        linkage,
        college_summary,
        rookie,
        args.weekly_dir,
        all_prediction_rows,
    )
    predictions = pd.concat(all_prediction_rows, ignore_index=True, sort=False) if all_prediction_rows else pd.DataFrame()
    aggregate = aggregate_metrics(predictions, nfl_metrics)
    predictions.to_parquet(args.output_dir / "unified_bayesian_backtest_predictions.parquet", index=False)
    metrics = {
        "model_version": MODEL_VERSION,
        "college_entry_horizon_seasons": ENTRY_HORIZON,
        "college_folds": college_metrics,
        "nfl_folds": nfl_metrics,
        "counts": {
            "college_game_rows": int(len(college_games)),
            "college_players": int(len(college_summary)),
            "prediction_rows": int(len(predictions)),
            "college_folds": len(college_metrics),
            "nfl_folds": len(nfl_metrics),
        },
        "aggregate": aggregate,
        "leakage_controls": [
            "College translation and entry models refit using only earlier college cohorts per fold.",
            "College entry labels use a fixed two-season horizon and only mature prior cohorts train the entry model.",
            "NFL college-to-NFL translations refit using only cohorts completed before each NFL season.",
            "NFL rolling snapshots use only weekly games through the checkpoint.",
            "Uncertainty multipliers are learned from earlier folds before being applied to the current fold.",
            "Future season totals are evaluation targets only.",
        ],
        "predictions": str(args.output_dir / "unified_bayesian_backtest_predictions.parquet"),
    }
    (args.output_dir / "unified_bayesian_backtest_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=json_default) + "\n"
    )
    print(json.dumps({
        "model_version": MODEL_VERSION,
        "college_folds": len(college_metrics),
        "nfl_folds": len(nfl_metrics),
        "prediction_rows": len(predictions),
    }, indent=2, default=json_default))


if __name__ == "__main__":
    main()
