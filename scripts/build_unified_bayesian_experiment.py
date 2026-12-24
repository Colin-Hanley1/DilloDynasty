#!/usr/bin/env python3
"""Build a side-experiment Bayesian posterior rolling from college into the NFL.

The experiment keeps one latent age-adjusted NFL fantasy-rate state per player.
College game evidence is translated into an NFL prior using linked historical
players. NFL game evidence then updates that same posterior. The existing v5
prospect and active boards are not modified by this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_nfl_dynasty_model import (  # noqa: E402
    AGE_CURVES,
    EWMA_HALFLIFE_GAMES,
    POSITIONS,
    REGULAR_SEASON_GAMES,
    age_factor,
    add_age_features,
    normalize_ids,
    read_current_roster,
    read_linkage,
    read_players,
    read_weekly_games,
)


DEFAULT_OUTPUT_DIR = ROOT / "data" / "fantasy_model_unified_experiment"
DEFAULT_WEEKLY_DIR = ROOT / "data" / "source" / "nflverse"
DEFAULT_COLLEGE_DIR = ROOT / "data"
DEFAULT_NFL_SEASON_PATH = ROOT / "data" / "nfl_outcomes" / "nfl_player_season.parquet"
DEFAULT_LINKAGE_PATH = ROOT / "data" / "nfl_outcomes" / "player_linkage.parquet"
MODEL_VERSION = "unified_bayesian_college_to_nfl_experiment_v1"
HORIZONS = (1, 2, 3)
VALUE_WEIGHTS = {1: 0.50, 2: 0.30, 3: 0.20}
AVAILABILITY_WEIGHT = 0.25
COLLEGE_PRIOR_GAMES = {"QB": 4.0, "RB": 4.0, "WR": 4.0, "TE": 5.0}
COLLEGE_REPLACEMENT_PPG = {"QB": 3.0, "RB": 1.5, "WR": 1.5, "TE": 1.0}
NFL_REPLACEMENT_PPG = {"QB": 3.0, "RB": 1.5, "WR": 1.5, "TE": 1.0}

COLLEGE_AGE_CURVES = {
    "QB": {18: 0.76, 19: 0.86, 20: 0.95, 21: 1.00, 22: 1.02, 23: 1.00, 24: 0.95, 25: 0.88},
    "RB": {18: 0.78, 19: 0.88, 20: 0.97, 21: 1.02, 22: 1.01, 23: 0.94, 24: 0.85, 25: 0.76},
    "WR": {18: 0.70, 19: 0.82, 20: 0.93, 21: 1.00, 22: 1.04, 23: 1.04, 24: 1.00, 25: 0.93},
    "TE": {18: 0.65, 19: 0.76, 20: 0.88, 21: 0.97, 22: 1.03, 23: 1.05, 24: 1.02, 25: 0.94},
}


def json_default(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def college_age_factor(position: str, age: float) -> float:
    curve = COLLEGE_AGE_CURVES[position]
    ages = np.asarray(sorted(curve), dtype=float)
    values = np.asarray([curve[int(value)] for value in ages], dtype=float)
    return float(np.clip(np.interp(float(age), ages, values), 0.50, 1.05))


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def read_college_games(college_dir: Path) -> pd.DataFrame:
    columns = [
        "game_id", "season", "week", "player_id", "athlete_name", "position",
        "pass_yards", "pass_touchdowns", "interceptions", "rush_yards",
        "rush_touchdowns", "receiving_yards", "receiving_touchdowns", "receptions",
        "rush_fumbles_lost", "receiving_fumbles_lost",
    ]
    frames: list[pd.DataFrame] = []
    for path in sorted(college_dir.glob("player_*/player_game_raw.parquet")):
        frame = pd.read_parquet(path, columns=columns)
        frame["position"] = frame["position"].astype(str).str.upper()
        frame = frame[frame["position"].isin(POSITIONS) & frame["game_id"].notna()].copy()
        if frame.empty:
            continue
        frame["player_id"] = normalize_ids(frame["player_id"])
        frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
        frame["week"] = pd.to_numeric(frame["week"], errors="coerce").fillna(0)
        frame["ppr"] = (
            numeric(frame, "pass_yards") * 0.04
            + numeric(frame, "pass_touchdowns") * 4.0
            - numeric(frame, "interceptions") * 2.0
            + numeric(frame, "rush_yards") * 0.10
            + numeric(frame, "rush_touchdowns") * 6.0
            + numeric(frame, "receiving_yards") * 0.10
            + numeric(frame, "receiving_touchdowns") * 6.0
            + numeric(frame, "receptions")
            - (numeric(frame, "rush_fumbles_lost") + numeric(frame, "receiving_fumbles_lost")) * 2.0
        )
        group_columns = ["game_id", "season", "week", "player_id", "athlete_name", "position"]
        frame = frame.groupby(group_columns, as_index=False, dropna=False)["ppr"].sum()
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(
        ["player_id", "season", "week", "game_id"]
    ).reset_index(drop=True)


def read_college_ages(college_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    columns = ["season", "athlete_id", "date_of_birth"]
    for path in sorted((college_dir / "source").glob("espn_cfb_*/rosters.parquet")):
        roster = pd.read_parquet(path, columns=columns).copy()
        roster["player_id"] = normalize_ids(roster["athlete_id"])
        roster["season"] = pd.to_numeric(roster["season"], errors="coerce")
        roster["dob"] = pd.to_datetime(roster["date_of_birth"], errors="coerce", utc=True)
        roster["age"] = (
            pd.to_datetime(roster["season"].astype("Int64").astype(str) + "-08-01", errors="coerce", utc=True)
            - roster["dob"]
        ).dt.days.div(365.25)
        frames.append(roster[["player_id", "season", "age"]])
    if not frames:
        return pd.DataFrame(columns=["player_id", "season", "age"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["player_id", "season"])


def add_college_features(games: pd.DataFrame, ages: pd.DataFrame) -> pd.DataFrame:
    frame = games.merge(ages, on=["player_id", "season"], how="left")
    first_seasons = frame.groupby("player_id")["season"].transform("min")
    frame["age"] = frame["age"].fillna(18.5 + frame["season"] - first_seasons).clip(18.0, 28.0)
    frame["age_factor"] = [
        college_age_factor(position, age)
        for position, age in zip(frame["position"], frame["age"])
    ]
    frame["age_adjusted_ppr"] = frame["ppr"].div(frame["age_factor"]).fillna(0.0)
    return frame


def robust_scales(games: pd.DataFrame) -> dict[str, float]:
    scales: dict[str, float] = {}
    for position in POSITIONS:
        values = games.loc[games["position"].eq(position), "age_adjusted_ppr"].to_numpy(dtype=float)
        if len(values) < 20:
            scales[position] = 8.0
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scales[position] = float(np.clip(1.4826 * mad, 4.0, 12.0))
    return scales


def posterior_from_history(
    history: pd.DataFrame,
    value_column: str,
    prior_mean: float,
    prior_games: float,
    likelihood_scale: float,
) -> dict[str, float]:
    if history.empty:
        weighted_games = 0.0
        effective_games = 0.0
        weighted_rate = 0.0
        last_age = np.nan
    else:
        history = history.sort_values(["season", "week", "game_id"]).copy()
        ages = np.arange(len(history) - 1, -1, -1, dtype=float)
        weights = np.power(0.5, ages / EWMA_HALFLIFE_GAMES)
        weighted_games = float(weights.sum())
        effective_games = float(weighted_games**2 / np.square(weights).sum())
        weighted_rate = float((history[value_column].to_numpy() * weights).sum() / weighted_games)
        last_age = float(history.iloc[-1].get("age", np.nan))
    posterior_weight = prior_games + weighted_games
    posterior_mean = (prior_games * prior_mean + weighted_games * weighted_rate) / posterior_weight
    posterior_sd = likelihood_scale / np.sqrt(posterior_weight)
    return {
        "mean": max(float(posterior_mean), 0.0),
        "sd": float(posterior_sd),
        "weighted_games": weighted_games,
        "effective_games": effective_games,
        "games": float(len(history)),
        "last_age": last_age,
    }


def build_college_summary(games: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    scales = robust_scales(games)
    records = []
    for player_id, history in games.groupby("player_id", sort=False):
        position = str(history["position"].iloc[-1]).upper()
        posterior = posterior_from_history(
            history,
            "age_adjusted_ppr",
            COLLEGE_REPLACEMENT_PPG[position],
            COLLEGE_PRIOR_GAMES[position],
            scales[position],
        )
        records.append({
            "college_player_id": player_id,
            "athlete_name": history["athlete_name"].iloc[-1],
            "position": position,
            "college_first_season": int(history["season"].min()),
            "college_last_season": int(history["season"].max()),
            "college_current_age": float(history.sort_values(["season", "week"]).iloc[-1]["age"]),
            "college_posterior_rate": posterior["mean"],
            "college_posterior_sd": posterior["sd"],
            "college_effective_games": posterior["effective_games"],
            "college_weighted_games": posterior["weighted_games"],
            "college_games": posterior["games"],
        })
    return pd.DataFrame(records), scales


def first_nfl_seasons(nfl_season_path: Path, players: pd.DataFrame, calibration_max_season: int) -> pd.DataFrame:
    nfl = pd.read_parquet(nfl_season_path).copy()
    nfl["college_player_id"] = normalize_ids(nfl["college_player_id"])
    nfl["nfl_season"] = pd.to_numeric(nfl["nfl_season"], errors="coerce")
    nfl["nfl_position"] = nfl["nfl_position"].astype(str).str.upper()
    nfl["games_played_est"] = pd.to_numeric(nfl["games_played_est"], errors="coerce").fillna(0.0)
    nfl["fantasy_points_full_ppr"] = pd.to_numeric(nfl["fantasy_points_full_ppr"], errors="coerce").fillna(0.0)
    nfl = nfl[
        nfl["nfl_position"].isin(POSITIONS)
        & nfl["games_played_est"].gt(0)
        & nfl["nfl_season"].le(calibration_max_season)
    ].copy()
    first = nfl.sort_values(["college_player_id", "nfl_season"]).drop_duplicates("college_player_id")
    first["nfl_rookie_ppg"] = first["fantasy_points_full_ppr"].div(first["games_played_est"])
    first = first.rename(columns={"nfl_position": "position"})
    first = first[["college_player_id", "position", "nfl_season", "nfl_rookie_ppg"]]
    return first


def fit_translation(college: pd.DataFrame, rookie: pd.DataFrame) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    linked = college.merge(rookie, on=["college_player_id", "position"], how="inner")
    translations: dict[str, dict[str, float]] = {}
    for position in POSITIONS:
        sample = linked[linked["position"].eq(position)].copy()
        if len(sample) < 20:
            translations[position] = {
                "intercept": 4.0,
                "slope": 0.50,
                "noise": 8.0,
                "n": float(len(sample)),
            }
            continue
        x = sample["college_posterior_rate"].to_numpy(dtype=float)
        y = sample["nfl_rookie_ppg"].to_numpy(dtype=float)
        x_center = float(np.median(x))
        y_center = float(np.median(y))
        centered_x = x - x_center
        slope = float(
            np.sum(centered_x * (y - y_center))
            / (np.sum(centered_x**2) + 20.0)
        )
        slope = float(np.clip(slope, 0.10, 1.00))
        intercept = y_center - slope * x_center
        residuals = y - (intercept + slope * x)
        noise = float(np.clip(1.4826 * np.median(np.abs(residuals - np.median(residuals))), 4.0, 10.0))
        translations[position] = {
            "intercept": intercept,
            "slope": slope,
            "noise": noise,
            "n": float(len(sample)),
        }
    return translations, linked


def fit_entry_models(
    college: pd.DataFrame,
    rookie: pd.DataFrame,
    entry_horizon: int | None = None,
) -> dict[str, object]:
    labeled = college[[
        "college_player_id",
        "position",
        "college_posterior_rate",
        "college_effective_games",
        "college_last_season",
    ]].copy()
    if entry_horizon is None:
        labeled["entry"] = labeled["college_player_id"].isin(set(rookie["college_player_id"]))
    else:
        first_nfl = rookie.groupby("college_player_id")["nfl_season"].min()
        labeled["first_nfl_season"] = labeled["college_player_id"].map(first_nfl)
        labeled["entry"] = (
            labeled["first_nfl_season"].notna()
            & labeled["first_nfl_season"].le(
                pd.to_numeric(labeled["college_last_season"], errors="coerce") + entry_horizon
            )
        )
    models: dict[str, object] = {}
    for position in POSITIONS:
        sample = labeled[labeled["position"].eq(position)].copy()
        if len(sample) < 40 or sample["entry"].nunique() < 2:
            models[position] = {"type": "constant", "probability": float(sample["entry"].mean()) if len(sample) else 0.10}
            continue
        x = np.column_stack([
            sample["college_posterior_rate"].to_numpy(dtype=float),
            np.log1p(sample["college_effective_games"].to_numpy(dtype=float)),
        ])
        model = LogisticRegression(C=0.75, class_weight="balanced", max_iter=500)
        model.fit(x, sample["entry"].astype(int).to_numpy())
        models[position] = {"type": "logistic", "model": model}
    return models


def entry_probability(position: str, row: pd.Series, models: dict[str, object]) -> float:
    model_info = models[position]
    if model_info["type"] == "constant":
        value = model_info["probability"]
    else:
        model = model_info["model"]
        features = np.array([[
            float(row["college_posterior_rate"]),
            np.log1p(float(row["college_effective_games"])),
        ]])
        value = float(model.predict_proba(features)[0, 1])
    return float(np.clip(value, 0.05, 0.95))


def translation_validation(linked: pd.DataFrame, translations: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for position in POSITIONS:
        sample = linked[linked["position"].eq(position)].copy()
        if sample.empty:
            output[position] = {"n": 0.0}
            continue
        predicted = translations[position]["intercept"] + translations[position]["slope"] * sample["college_posterior_rate"]
        output[position] = {
            "n": float(len(sample)),
            "spearman_college_to_rookie_ppg": float(sample["college_posterior_rate"].corr(sample["nfl_rookie_ppg"], method="spearman")),
            "rmse_rookie_ppg": float(np.sqrt(np.mean(np.square(predicted - sample["nfl_rookie_ppg"])))),
            "mean_rookie_ppg": float(sample["nfl_rookie_ppg"].mean()),
        }
    return output


def availability_posterior(history: pd.DataFrame, as_of_season: int) -> tuple[float, float]:
    if history.empty:
        games = 0.0
    else:
        games = float(
            history.groupby("season")["game_id"].nunique()
            .reindex(range(as_of_season - 2, as_of_season + 1), fill_value=0.0)
            .sum()
        )
    opportunities = 3.0 * REGULAR_SEASON_GAMES
    alpha = 2.0 + games
    beta = 2.0 + max(opportunities - games, 0.0)
    mean = alpha / (alpha + beta)
    sd = np.sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0)))
    return float(mean), float(sd)


def forecast_record(
    base: dict[str, object],
    posterior_mean: float,
    posterior_sd: float,
    current_age: float,
    position: str,
    value_factor: float,
    entry_prob: float,
    availability: float,
) -> dict[str, object]:
    output = dict(base)
    output.update({
        "posterior_rate": posterior_mean,
        "posterior_rate_sd": posterior_sd,
        "entry_probability": entry_prob,
        "availability_rate": availability,
        "availability_value_factor": value_factor,
        "current_age": current_age,
    })
    for horizon in HORIZONS:
        factor = age_factor(position, current_age + horizon)
        ppg = max(posterior_mean * factor, 0.0)
        ppg_sd = posterior_sd * factor
        output[f"projected_ppg_y{horizon}"] = ppg
        output[f"projected_ppg_y{horizon}_low"] = max(ppg - 1.28 * ppg_sd, 0.0)
        output[f"projected_ppg_y{horizon}_high"] = ppg + 1.28 * ppg_sd
        output[f"predicted_y{horizon}"] = ppg * REGULAR_SEASON_GAMES * value_factor
        output[f"predicted_y{horizon}_low"] = output[f"projected_ppg_y{horizon}_low"] * REGULAR_SEASON_GAMES * value_factor
        output[f"predicted_y{horizon}_high"] = output[f"projected_ppg_y{horizon}_high"] * REGULAR_SEASON_GAMES * value_factor
    output["unified_value_points"] = sum(
        VALUE_WEIGHTS[horizon] * output[f"predicted_y{horizon}"] for horizon in HORIZONS
    )
    output["rate_value_points"] = sum(
        VALUE_WEIGHTS[horizon] * output[f"projected_ppg_y{horizon}"] * REGULAR_SEASON_GAMES
        for horizon in HORIZONS
    )
    return output


def build_unified_board(
    college: pd.DataFrame,
    nfl_games: pd.DataFrame,
    active_roster: pd.DataFrame,
    players: pd.DataFrame,
    linkage: pd.DataFrame,
    translations: dict[str, dict[str, float]],
    entry_models: dict[str, object],
    nfl_scales: dict[str, float],
    as_of_nfl: int,
    as_of_college: int,
) -> pd.DataFrame:
    college_lookup = college.set_index("college_player_id")
    nfl_to_college = linkage.dropna(subset=["nfl_gsis_id"]).drop_duplicates("nfl_gsis_id").set_index("nfl_gsis_id")["college_player_id"].to_dict()
    nfl_by_player = {key: group for key, group in nfl_games.groupby("player_id", sort=False)}
    records: list[dict[str, object]] = []

    for _, roster_row in active_roster.iterrows():
        nfl_id = str(roster_row["gsis_id"])
        position = str(roster_row["position"]).upper()
        history = nfl_by_player.get(nfl_id, nfl_games.iloc[0:0].copy())
        college_id = nfl_to_college.get(nfl_id)
        college_row = college_lookup.loc[college_id] if college_id in college_lookup.index else None
        translation = translations[position]
        if college_row is not None:
            translated_mean = translation["intercept"] + translation["slope"] * float(college_row["college_posterior_rate"])
            translated_sd = float(np.sqrt(
                translation["noise"] ** 2
                + (translation["slope"] * float(college_row["college_posterior_sd"])) ** 2
            ))
            prior_games = float(np.clip((nfl_scales[position] / translated_sd) ** 2, 1.5, 12.0))
            college_rate = float(college_row["college_posterior_rate"])
            college_sd = float(college_row["college_posterior_sd"])
            college_effective_games = float(college_row["college_effective_games"])
        else:
            translated_mean = NFL_REPLACEMENT_PPG[position]
            translated_sd = 8.0
            prior_games = 4.0
            college_rate = np.nan
            college_sd = np.nan
            college_effective_games = 0.0
        posterior = posterior_from_history(
            history,
            "age_adjusted_ppr",
            translated_mean,
            prior_games,
            nfl_scales[position],
        )
        metadata = players[players["gsis_id"].eq(nfl_id)]
        metadata_row = metadata.iloc[0] if not metadata.empty else pd.Series(dtype=object)
        birth_year = pd.to_numeric(metadata_row.get("birth_year"), errors="coerce")
        current_age = float(as_of_nfl + 0.5 - birth_year) if pd.notna(birth_year) else float(posterior["last_age"] if pd.notna(posterior["last_age"]) else 25.0)
        availability, availability_sd = availability_posterior(history, as_of_nfl)
        value_factor = (1.0 - AVAILABILITY_WEIGHT) + AVAILABILITY_WEIGHT * availability
        record = {
            "asset_id": f"nfl:{nfl_id}",
            "asset_type": "nfl_player",
            "stage": "nfl_active",
            "athlete_name": metadata_row.get("display_name") or roster_row.get("full_name") or "Unknown player",
            "position": position,
            "team": roster_row.get("team"),
            "college_player_id": college_id,
            "nfl_gsis_id": nfl_id,
            "college_posterior_rate": college_rate,
            "college_posterior_sd": college_sd,
            "college_effective_games": college_effective_games,
            "translated_nfl_prior_rate": translated_mean,
            "translated_nfl_prior_sd": translated_sd,
            "nfl_games": posterior["games"],
            "nfl_effective_games": posterior["effective_games"],
            "nfl_weighted_games": posterior["weighted_games"],
            "availability_posterior_sd": availability_sd,
        }
        record = forecast_record(record, posterior["mean"], posterior["sd"], current_age, position, value_factor, 1.0, availability)
        record["uncertainty_band"] = "Low" if posterior["effective_games"] >= 18 else "Moderate" if posterior["effective_games"] >= 8 else "High" if posterior["effective_games"] >= 3 else "Very high"
        records.append(record)

    active_college_ids = {str(value) for value in nfl_to_college.values()}
    for _, college_row in college.iterrows():
        college_id = str(college_row["college_player_id"])
        if college_id in active_college_ids or int(college_row["college_last_season"]) != as_of_college:
            continue
        position = str(college_row["position"]).upper()
        translation = translations[position]
        translated_mean = translation["intercept"] + translation["slope"] * float(college_row["college_posterior_rate"])
        translated_sd = float(np.sqrt(
            translation["noise"] ** 2
            + (translation["slope"] * float(college_row["college_posterior_sd"])) ** 2
        ))
        entry_prob = entry_probability(position, college_row, entry_models)
        rookie_availability_prior = 0.75
        value_factor = entry_prob * ((1.0 - AVAILABILITY_WEIGHT) + AVAILABILITY_WEIGHT * rookie_availability_prior)
        record = {
            "asset_id": f"prospect:{college_id}",
            "asset_type": "prospect",
            "stage": "college_only",
            "athlete_name": college_row["athlete_name"],
            "position": position,
            "team": None,
            "college_player_id": college_id,
            "nfl_gsis_id": None,
            "college_posterior_rate": college_row["college_posterior_rate"],
            "college_posterior_sd": college_row["college_posterior_sd"],
            "college_effective_games": college_row["college_effective_games"],
            "translated_nfl_prior_rate": translated_mean,
            "translated_nfl_prior_sd": translated_sd,
            "nfl_games": 0.0,
            "nfl_effective_games": 0.0,
            "nfl_weighted_games": 0.0,
            "availability_posterior_sd": np.nan,
        }
        current_age = float(college_row["college_current_age"])
        record = forecast_record(record, translated_mean, translated_sd, current_age, position, value_factor, entry_prob, rookie_availability_prior)
        record["uncertainty_band"] = "Very high" if college_row["college_effective_games"] < 8 else "High" if college_row["college_effective_games"] < 18 else "Moderate"
        records.append(record)

    board = pd.DataFrame(records)
    board["position_rank"] = board.groupby("position")["unified_value_points"].rank(method="first", ascending=False)
    board["unified_rank"] = board["unified_value_points"].rank(method="first", ascending=False)
    board["unified_grade"] = board.groupby("position")["unified_value_points"].rank(pct=True).mul(100.0).round(1)
    return board.sort_values("unified_rank").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekly-dir", type=Path, default=DEFAULT_WEEKLY_DIR)
    parser.add_argument("--college-dir", type=Path, default=DEFAULT_COLLEGE_DIR)
    parser.add_argument("--players-path", type=Path, default=DEFAULT_WEEKLY_DIR / "players.parquet")
    parser.add_argument("--nfl-season-path", type=Path, default=DEFAULT_NFL_SEASON_PATH)
    parser.add_argument("--linkage-path", type=Path, default=DEFAULT_LINKAGE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--as-of-nfl-season", type=int, default=None)
    parser.add_argument("--as-of-college-season", type=int, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    college_games = add_college_features(
        read_college_games(args.college_dir),
        read_college_ages(args.college_dir),
    )
    if college_games.empty:
        raise ValueError("No eligible college game rows were found.")
    college_summary, college_scales = build_college_summary(college_games)
    players = read_players(args.players_path)
    linkage = read_linkage(args.linkage_path)
    nfl_games = add_age_features(read_weekly_games(args.weekly_dir), players)
    active_roster, nfl_season, nfl_week = read_current_roster(args.weekly_dir, args.as_of_nfl_season)
    as_of_nfl = args.as_of_nfl_season or nfl_season
    as_of_college = args.as_of_college_season or int(college_games["season"].max())
    calibration_max = as_of_nfl - 1
    rookie = first_nfl_seasons(args.nfl_season_path, players, calibration_max)
    translations, linked = fit_translation(college_summary, rookie)
    entry_models = fit_entry_models(college_summary[college_summary["college_last_season"].le(calibration_max)], rookie)
    nfl_scales = {}
    for position in POSITIONS:
        values = nfl_games.loc[nfl_games["position"].eq(position), "age_adjusted_ppr"].to_numpy(dtype=float)
        if len(values) < 20:
            nfl_scales[position] = 8.0
        else:
            median = float(np.median(values))
            nfl_scales[position] = float(np.clip(
                1.4826 * np.median(np.abs(values - median)), 5.0, 12.0
            ))
    board = build_unified_board(
        college_summary,
        nfl_games,
        active_roster,
        players,
        linkage,
        translations,
        entry_models,
        nfl_scales,
        as_of_nfl,
        as_of_college,
    )
    board.to_csv(args.output_dir / "unified_bayesian_board.csv", index=False)
    board.to_parquet(args.output_dir / "unified_bayesian_predictions.parquet", index=False)
    metrics = {
        "model_version": MODEL_VERSION,
        "as_of_nfl_season": as_of_nfl,
        "as_of_nfl_week": nfl_week,
        "as_of_college_season": as_of_college,
        "college_game_rows": int(len(college_games)),
        "college_players": int(len(college_summary)),
        "historical_translation_rows": int(len(linked)),
        "translation_validation": translation_validation(linked, translations),
        "board_rows": int(len(board)),
        "board_rows_by_stage": board["stage"].value_counts().to_dict(),
        "college_scales": college_scales,
        "nfl_scales": nfl_scales,
        "translation": translations,
        "posterior": {
            "likelihood": "Normal game-level PPR with recency half-life",
            "recency_halflife_games": EWMA_HALFLIFE_GAMES,
            "college_prior_games": COLLEGE_PRIOR_GAMES,
            "availability_prior": {"alpha": 2.0, "beta": 2.0},
            "availability_weight": AVAILABILITY_WEIGHT,
        },
        "board": str(args.output_dir / "unified_bayesian_board.csv"),
        "predictions": str(args.output_dir / "unified_bayesian_predictions.parquet"),
    }
    (args.output_dir / "unified_bayesian_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=json_default) + "\n"
    )
    print(json.dumps({
        "model_version": MODEL_VERSION,
        "as_of_nfl_season": as_of_nfl,
        "as_of_nfl_week": nfl_week,
        "as_of_college_season": as_of_college,
        "board_rows": len(board),
        "board_rows_by_stage": metrics["board_rows_by_stage"],
    }, indent=2, default=json_default))


if __name__ == "__main__":
    main()
