#!/usr/bin/env python3
"""Build a live NFL dynasty value board from game-level performance.

This is intentionally not a black-box future-outcome regressor. It treats
player fantasy performance as a latent age-adjusted PPR/game rate, starts from
a conservative position prior, updates that prior with recency-weighted game
observations, and carries the posterior forward along a typical age curve. A
separate availability posterior converts rate value into expected dynasty
value. The artifact is designed to be rebuilt after each new NFL week.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEEKLY_DIR = ROOT / "data" / "source" / "nflverse"
DEFAULT_PLAYERS_PATH = DEFAULT_WEEKLY_DIR / "players.parquet"
DEFAULT_LINKAGE_PATH = ROOT / "data" / "nfl_outcomes" / "player_linkage.parquet"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "fantasy_model_active"
DEFAULT_ROOKIE_BOARD_PATH = ROOT / "data" / "fantasy_model_rolling" / "historical_rookie_boards.json"
POSITIONS = ("QB", "RB", "WR", "TE")
HORIZONS = (1, 2, 3)
REGULAR_SEASON_GAMES = 17.0
EWMA_HALFLIFE_GAMES = 8.0
VALUE_WEIGHTS = {1: 0.50, 2: 0.30, 3: 0.20}
AVAILABILITY_WEIGHT = 0.25
BAYESIAN_PRIOR_GAMES = {"QB": 4.0, "RB": 4.0, "WR": 4.0, "TE": 5.0}
MODEL_VERSION = "nfl_live_dynasty_v7_draft_capital_youth_prior"
# A rostered player with no NFL game history is not an average player-game.
# The old prior used the median of observed game rows, which is heavily
# starter-selected and incorrectly projected untouched backup QBs at starter
# rates. These are replacement-level PPR/game priors used only until the
# player accumulates meaningful NFL history.
REPLACEMENT_PPG = {"QB": 3.0, "RB": 1.5, "WR": 1.5, "TE": 1.0}
# Replacement-level shrinkage is useful for a player with little NFL history,
# but a fixed prior remains too influential after many seasons because the
# performance likelihood is recency-weighted. Cap the prior's effective career
# sample so established producers are driven by their own history.
ADAPTIVE_PRIOR_HISTORY_CAP_GAMES = 12.0
# A small NFL sample should not erase a strong entry signal. These targets are
# expected PPR points per game for a high-capital entrant, not ceilings. The
# draft prior decays exponentially as the player accumulates NFL games, so it
# primarily protects rookies and second-year players from replacement-level
# shrinkage and then gets out of the way.
DRAFT_PRIOR_TARGET_PPG = {"QB": 15.5, "RB": 9.5, "WR": 9.5, "TE": 7.0}
DRAFT_PRIOR_MAX_GAMES = 8.0
DRAFT_PRIOR_DECAY_GAMES = 10.0

# These are deliberately smooth, conservative age priors. They are not meant
# to claim that every player follows the same curve; they remove the survivor
# bias that appears when an empirical curve is fit directly to fantasy points
# (older players who remain rostered are a selected group).
AGE_CURVES = {
    "QB": {
        20: 0.74, 21: 0.80, 22: 0.86, 23: 0.92, 24: 0.97, 25: 1.00,
        26: 1.02, 27: 1.03, 28: 1.04, 29: 1.03, 30: 1.01, 31: 0.98,
        32: 0.94, 33: 0.89, 34: 0.83, 35: 0.76, 36: 0.69, 37: 0.62,
        38: 0.55, 39: 0.48, 40: 0.41, 41: 0.35, 42: 0.29, 43: 0.24,
    },
    "RB": {
        20: 0.75, 21: 0.84, 22: 0.93, 23: 1.00, 24: 1.04, 25: 1.04,
        26: 1.00, 27: 0.93, 28: 0.84, 29: 0.74, 30: 0.64, 31: 0.54,
        32: 0.46, 33: 0.39, 34: 0.33, 35: 0.28, 36: 0.24, 37: 0.20,
    },
    "WR": {
        20: 0.72, 21: 0.80, 22: 0.88, 23: 0.95, 24: 1.00, 25: 1.03,
        26: 1.04, 27: 1.04, 28: 1.02, 29: 0.98, 30: 0.93, 31: 0.87,
        32: 0.80, 33: 0.72, 34: 0.64, 35: 0.56, 36: 0.49, 37: 0.43,
        38: 0.37, 39: 0.32, 40: 0.28,
    },
    "TE": {
        20: 0.64, 21: 0.72, 22: 0.81, 23: 0.89, 24: 0.96, 25: 1.00,
        26: 1.03, 27: 1.04, 28: 1.04, 29: 1.01, 30: 0.97, 31: 0.92,
        32: 0.86, 33: 0.79, 34: 0.71, 35: 0.63, 36: 0.55, 37: 0.48,
        38: 0.41, 39: 0.35, 40: 0.30,
    },
}

WEEKLY_COLUMNS = [
    "player_id", "player_display_name", "position", "season", "week",
    "season_type", "game_id", "team", "fantasy_points_ppr", "targets",
    "carries", "receptions", "receiving_yards", "rushing_yards",
    "passing_yards", "target_share", "air_yards_share", "wopr",
]
ROSTER_COLUMNS = [
    "season", "team", "position", "depth_chart_position", "status", "full_name",
    "gsis_id", "week", "game_type", "rookie_year", "draft_club", "draft_number",
]
PLAYER_COLUMNS = [
    "gsis_id", "display_name", "birth_date", "position_group", "position",
    "rookie_season", "last_season", "latest_team", "years_of_experience",
    "draft_year", "draft_round", "draft_pick", "draft_team",
]


def normalize_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def json_default(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def age_factor(position: str, age: float) -> float:
    curve = AGE_CURVES[position]
    ages = np.asarray(sorted(curve), dtype=float)
    values = np.asarray([curve[int(value)] for value in ages], dtype=float)
    return float(np.clip(np.interp(float(age), ages, values), 0.15, 1.05))


def read_weekly_games(weekly_dir: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in sorted(weekly_dir.glob("stats_player_week_*.parquet")):
        frame = pd.read_parquet(path, columns=WEEKLY_COLUMNS)
        frame = frame[
            frame["season_type"].astype(str).str.upper().eq("REG")
            & frame["position"].astype(str).str.upper().isin(POSITIONS)
            & frame["game_id"].notna()
        ].copy()
        if frame.empty:
            continue
        frame["player_id"] = normalize_ids(frame["player_id"])
        frame["position"] = frame["position"].astype(str).str.upper()
        for column in WEEKLY_COLUMNS:
            if column not in {"player_id", "player_display_name", "position", "season_type", "game_id", "team"}:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    frame = pd.concat(rows, ignore_index=True, sort=False)
    group_columns = ["player_id", "player_display_name", "position", "season", "week", "game_id", "team"]
    numeric = [column for column in WEEKLY_COLUMNS if column not in group_columns + ["season_type"]]
    numeric = [column for column in numeric if column in frame.columns]
    # nflverse is generally one row per player/game. This protects against a
    # duplicate row or a multi-team split without double-counting PPR.
    frame = frame.groupby(group_columns, dropna=False, as_index=False)[numeric].sum()
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce").astype(int)
    frame["week"] = pd.to_numeric(frame["week"], errors="coerce").astype(int)
    frame["ppr"] = pd.to_numeric(frame["fantasy_points_ppr"], errors="coerce").fillna(0.0)
    return frame.sort_values(["player_id", "season", "week", "game_id"]).reset_index(drop=True)


def read_players(path: Path) -> pd.DataFrame:
    players = pd.read_parquet(path, columns=PLAYER_COLUMNS).copy()
    players["gsis_id"] = normalize_ids(players["gsis_id"])
    players["birth_year"] = pd.to_datetime(players["birth_date"], errors="coerce").dt.year
    return players.drop_duplicates("gsis_id", keep="last")


def read_linkage(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["nfl_gsis_id", "college_player_id"])
    linkage = pd.read_parquet(path, columns=["nfl_gsis_id", "college_player_id"]).copy()
    linkage["nfl_gsis_id"] = normalize_ids(linkage["nfl_gsis_id"])
    linkage["college_player_id"] = normalize_ids(linkage["college_player_id"])
    return linkage.drop_duplicates("nfl_gsis_id", keep="first")


def read_rookie_board_priors(path: Path) -> dict[str, dict[str, float | None]]:
    """Load the latest available pre-draft signal keyed by college player ID."""
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    rows = payload.get("rows", []) if isinstance(payload, dict) else []
    priors: dict[str, dict[str, float | None]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        player_id = str(row.get("player_id") or "").strip()
        if not player_id:
            continue
        priors[player_id] = {
            "pre_draft_board_rank": pd.to_numeric(row.get("board_rank"), errors="coerce"),
            "pre_draft_position_rank": pd.to_numeric(row.get("position_rank"), errors="coerce"),
            "pre_draft_grade": pd.to_numeric(
                row.get("capital_adjusted_grade", row.get("historical_grade")),
                errors="coerce",
            ),
            "pre_draft_score": pd.to_numeric(
                row.get("capital_adjusted_score", row.get("primary_board_score_3yr")),
                errors="coerce",
            ),
        }
    return priors


def draft_capital_strength(draft_round: object, draft_pick: object) -> float:
    """Convert draft slot into a smooth 0-1 prior strength."""
    round_value = pd.to_numeric(draft_round, errors="coerce")
    pick_value = pd.to_numeric(draft_pick, errors="coerce")
    if pd.isna(round_value) or pd.isna(pick_value):
        return 0.0
    round_number = int(round_value)
    pick_number = max(float(pick_value), 1.0)
    if round_number == 1:
        return float(np.clip(np.exp(-(pick_number - 1.0) / 28.0), 0.0, 1.0))
    round_starts = {2: 33.0, 3: 65.0, 4: 102.0, 5: 140.0, 6: 178.0, 7: 216.0}
    base_strength = {2: 0.55, 3: 0.36, 4: 0.24, 5: 0.15, 6: 0.10, 7: 0.07}.get(round_number, 0.04)
    round_start = round_starts.get(round_number, pick_number)
    return float(np.clip(base_strength * np.exp(-max(pick_number - round_start, 0.0) / 35.0), 0.0, 1.0))


def read_current_roster(weekly_dir: Path, as_of_season: int | None = None) -> tuple[pd.DataFrame, int, int]:
    path = weekly_dir / f"roster_weekly_{as_of_season}.parquet" if as_of_season else None
    if path is None or not path.exists():
        paths = sorted(weekly_dir.glob("roster_weekly_*.parquet"))
        if not paths:
            return pd.DataFrame(), 0, 0
        path = paths[-1]
    roster = pd.read_parquet(path, columns=ROSTER_COLUMNS).copy()
    roster["gsis_id"] = normalize_ids(roster["gsis_id"])
    roster["position"] = roster["position"].astype(str).str.upper()
    roster["season"] = pd.to_numeric(roster["season"], errors="coerce")
    roster["week"] = pd.to_numeric(roster["week"], errors="coerce")
    roster = roster[roster["position"].isin(POSITIONS)].copy()
    if roster.empty:
        return roster, 0, 0
    season = int(roster["season"].max())
    regular = roster[
        roster["season"].eq(season)
        & roster["game_type"].astype(str).str.upper().eq("REG")
    ].copy()
    latest_week = int(regular["week"].max()) if not regular.empty else int(roster["week"].max())
    # Keep each player's most recent roster observation instead of requiring
    # every player to appear in the single latest global week. Weekly roster
    # feeds can omit a player during a bye, transaction window, or partial
    # update even when that player remains rostered and fantasy-relevant.
    latest = regular.copy()
    status_priority = {"ACT": 4, "RES": 3, "INA": 2, "DEV": 1}
    latest["status_priority"] = latest["status"].map(status_priority).fillna(0)
    latest = latest.sort_values(["gsis_id", "week", "status_priority"]).drop_duplicates("gsis_id", keep="last")
    latest = latest[~latest["status"].astype(str).str.upper().isin({"CUT", "RET"})].copy()
    return latest.reset_index(drop=True), season, latest_week


def add_age_features(games: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    frame = games.merge(
        players[["gsis_id", "birth_year", "rookie_season"]],
        left_on="player_id",
        right_on="gsis_id",
        how="left",
    )
    frame["season_age"] = frame["season"] + 0.5 - pd.to_numeric(frame["birth_year"], errors="coerce")
    fallback_age = 22.0 + (
        frame["season"] - pd.to_numeric(frame["rookie_season"], errors="coerce").fillna(frame["season"])
    )
    frame["season_age"] = frame["season_age"].fillna(fallback_age).clip(19.0, 45.0)
    frame["age_factor"] = [
        age_factor(position, age)
        for position, age in zip(frame["position"], frame["season_age"])
    ]
    frame["age_adjusted_ppr"] = frame["ppr"].div(frame["age_factor"].replace(0, np.nan)).fillna(0.0)
    return frame


def position_baselines(games: pd.DataFrame) -> dict[str, float]:
    # Do not derive this from game rows: those rows are conditional on a
    # player appearing in an NFL game and therefore mostly represent starters
    # and useful backups, not the replacement-level roster population.
    return {position: float(REPLACEMENT_PPG[position]) for position in POSITIONS}


def position_likelihood_scales(games: pd.DataFrame) -> dict[str, float]:
    """Estimate robust game-level noise for the Bayesian likelihood."""
    scales: dict[str, float] = {}
    for position in POSITIONS:
        values = pd.to_numeric(
            games.loc[games["position"].eq(position), "age_adjusted_ppr"], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        if len(values) < 10:
            scales[position] = 8.0
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scales[position] = float(np.clip(1.4826 * mad, 5.0, 12.0))
    return scales


def player_live_record(
    roster_row: pd.Series,
    history: pd.DataFrame,
    players: pd.DataFrame,
    linkage: pd.DataFrame,
    as_of_season: int,
    baselines: dict[str, float],
    likelihood_scales: dict[str, float],
    rookie_board_priors: dict[str, dict[str, float | None]],
) -> dict[str, object]:
    position = str(roster_row["position"]).upper()
    player_id = str(roster_row["gsis_id"])
    metadata = players[players["gsis_id"].eq(player_id)]
    metadata_row = metadata.iloc[0] if not metadata.empty else pd.Series(dtype=object)
    history = history.sort_values(["season", "week", "game_id"]).copy()
    current = history[history["season"].eq(as_of_season)].copy()
    if not history.empty:
        game_ages = np.arange(len(history) - 1, -1, -1, dtype=float)
        history["recency_weight"] = np.power(0.5, game_ages / EWMA_HALFLIFE_GAMES)
        history["rolling_8_age_adjusted_ppr"] = history["age_adjusted_ppr"].rolling(
            8, min_periods=1
        ).mean()
        history["rolling_16_age_adjusted_ppr"] = history["age_adjusted_ppr"].rolling(
            16, min_periods=1
        ).mean()
        last = history.iloc[-1]
        current_age = float(last["season_age"]) if pd.notna(last["season_age"]) else np.nan
        recent_8 = float(last["rolling_8_age_adjusted_ppr"])
        recent_16 = float(last["rolling_16_age_adjusted_ppr"])
        career_rate = float(history["age_adjusted_ppr"].mean())
    else:
        current_age = np.nan
        recent_8 = recent_16 = career_rate = baselines[position]

    rookie_season = pd.to_numeric(metadata_row.get("rookie_season"), errors="coerce")
    birth_year = pd.to_numeric(metadata_row.get("birth_year"), errors="coerce")
    if pd.notna(birth_year):
        # Players without a game in the latest season still age forward to
        # the board's as-of date; their age must not remain frozen at their
        # last season of appearance.
        current_age = float(as_of_season + 0.5 - birth_year)
    elif pd.isna(current_age):
        current_age = float(
            22.0 + (as_of_season - (rookie_season if pd.notna(rookie_season) else as_of_season))
        )
    current_age = float(np.clip(current_age, 19.0, 45.0))

    history_games = int(len(history))
    if history.empty:
        weighted_games = 0.0
        effective_games = 0.0
        weighted_rate = 0.0
    else:
        weighted_games = float(history["recency_weight"].sum())
        effective_games = float(
            weighted_games**2 / np.square(history["recency_weight"]).sum()
        )
        weighted_rate = float(
            (history["age_adjusted_ppr"] * history["recency_weight"]).sum()
            / weighted_games
        ) if weighted_games else 0.0

    base_prior_games = BAYESIAN_PRIOR_GAMES[position]
    prior_games = base_prior_games * min(
        1.0,
        ADAPTIVE_PRIOR_HISTORY_CAP_GAMES / max(float(history_games), 1.0),
    )
    likelihood_scale = likelihood_scales[position]

    season_games = history.groupby("season")["game_id"].nunique().sort_index()
    recent_seasons = season_games.reindex(range(as_of_season - 2, as_of_season + 1), fill_value=0.0)
    # Beta-binomial availability posterior over the recent three seasons.
    # The weak prior prevents a short injury or a tiny sample from becoming a
    # certainty, while still allowing repeated missed seasons to matter.
    availability_prior_alpha = 2.0
    availability_prior_beta = 2.0
    availability_games = float(recent_seasons.sum())
    availability_opportunities = float(len(recent_seasons) * REGULAR_SEASON_GAMES)
    availability_alpha = availability_prior_alpha + availability_games
    availability_beta = availability_prior_beta + max(availability_opportunities - availability_games, 0.0)
    availability = float(availability_alpha / (availability_alpha + availability_beta))
    availability_sd = float(np.sqrt(
        availability_alpha * availability_beta
        / ((availability_alpha + availability_beta) ** 2 * (availability_alpha + availability_beta + 1.0))
    ))

    current_ppr = float(current["ppr"].sum()) if not current.empty else 0.0
    current_games = int(current["game_id"].nunique()) if not current.empty else 0
    current_ppg = current_ppr / current_games if current_games else 0.0
    if effective_games >= 18 and current_games >= 8:
        uncertainty = "Low"
    elif effective_games >= 8 and current_games >= 5:
        uncertainty = "Moderate"
    elif effective_games >= 3:
        uncertainty = "High"
    else:
        uncertainty = "Very high"
    linkage_row = linkage[linkage["nfl_gsis_id"].eq(player_id)]
    college_id = linkage_row.iloc[0].get("college_player_id") if not linkage_row.empty else None
    rookie_prior = rookie_board_priors.get(str(college_id or ""), {})
    draft_strength = draft_capital_strength(
        metadata_row.get("draft_round"),
        metadata_row.get("draft_pick"),
    )
    pre_draft_grade = pd.to_numeric(rookie_prior.get("pre_draft_grade"), errors="coerce")
    pre_draft_quality = float(np.clip(pre_draft_grade / 100.0, 0.0, 1.0)) if pd.notna(pre_draft_grade) else np.nan
    if pd.notna(pre_draft_quality):
        draft_signal = 0.70 * draft_strength + 0.30 * pre_draft_quality
    else:
        draft_signal = draft_strength
    draft_prior_games = float(
        DRAFT_PRIOR_MAX_GAMES
        * draft_signal
        * np.exp(-history_games / DRAFT_PRIOR_DECAY_GAMES)
    )
    draft_target_ppg = float(
        baselines[position]
        + draft_signal * (DRAFT_PRIOR_TARGET_PPG[position] - baselines[position])
    )
    # Use the draft prior as the expected-performance prior when it is
    # materially stronger than the normal replacement prior. This matters
    # most for a high-capital rookie whose short NFL sample is too small to
    # identify him. The prior's sample weight still decays quickly with NFL
    # history, so actual performance takes over and established players are
    # not moved by stale draft information.
    draft_prior_active = draft_prior_games >= 0.50 * prior_games
    effective_prior_games = prior_games + draft_prior_games if draft_prior_active else prior_games
    prior_rate = draft_target_ppg if draft_prior_active else baselines[position]

    posterior_weight = effective_prior_games + weighted_games
    posterior_mean = (
        effective_prior_games * prior_rate + weighted_games * weighted_rate
    ) / max(posterior_weight, 1.0)
    posterior_sd = likelihood_scale / np.sqrt(max(posterior_weight, 1.0))
    talent_rate = max(float(posterior_mean), 0.0)
    reliability = float(np.clip(weighted_games / max(posterior_weight, 1.0), 0.0, 0.90))

    # Dynasty value is intentionally rate-first. A player who is excellent
    # when active should not be ranked below a merely adequate player just
    # because one recent injury lowered his historical availability. Keep
    # availability in the value, but only as a partial discount; the
    # per-game projections remain the clean talent signal.
    future = {}
    effective_availability = (1.0 - AVAILABILITY_WEIGHT) + AVAILABILITY_WEIGHT * availability
    for horizon in HORIZONS:
        future_age_factor = age_factor(position, current_age + horizon)
        projected_ppg = talent_rate * future_age_factor
        projected_ppg_sd = posterior_sd * future_age_factor
        rate_points = projected_ppg * REGULAR_SEASON_GAMES
        future[f"projected_ppg_y{horizon}"] = projected_ppg
        future[f"projected_ppg_y{horizon}_low"] = max(projected_ppg - 1.28 * projected_ppg_sd, 0.0)
        future[f"projected_ppg_y{horizon}_high"] = projected_ppg + 1.28 * projected_ppg_sd
        future[f"rate_value_y{horizon}"] = rate_points
        future[f"predicted_y{horizon}"] = rate_points * effective_availability
        future[f"predicted_y{horizon}_low"] = future[f"projected_ppg_y{horizon}_low"] * REGULAR_SEASON_GAMES * effective_availability
        future[f"predicted_y{horizon}_high"] = future[f"projected_ppg_y{horizon}_high"] * REGULAR_SEASON_GAMES * effective_availability
    value = sum(VALUE_WEIGHTS[horizon] * future[f"predicted_y{horizon}"] for horizon in HORIZONS)

    record: dict[str, object] = {
        "player_id": player_id,
        "nfl_gsis_id": player_id,
        "athlete_name": metadata_row.get("display_name") or roster_row.get("full_name") or (history["player_display_name"].iloc[-1] if not history.empty else "Unknown player"),
        "position": position,
        "nfl_season": as_of_season,
        "nfl_teams": roster_row.get("team"),
        "roster_statuses": roster_row.get("status"),
        "depth_chart_position": roster_row.get("depth_chart_position"),
        "college_player_id": college_id,
        "rookie_season": metadata_row.get("rookie_season", rookie_season),
        "draft_year": metadata_row.get("draft_year"),
        "draft_round": metadata_row.get("draft_round"),
        "draft_pick": metadata_row.get("draft_pick"),
        "draft_team": metadata_row.get("draft_team"),
        "last_season": metadata_row.get("last_season"),
        "experience_years": max(float(as_of_season - rookie_season), 0.0) if pd.notna(rookie_season) else 0.0,
        "current_age": current_age,
        "current_age_factor": age_factor(position, current_age),
        "current_fantasy_points_full_ppr": current_ppr,
        "fantasy_points_full_ppr": current_ppr,
        "games_played_est": current_games,
        "current_fantasy_points_per_game": current_ppg,
        "history_games": history_games,
        "posterior_effective_games": effective_games,
        "posterior_weighted_games": weighted_games,
        "posterior_prior_games": effective_prior_games,
        "replacement_prior_games": prior_games,
        "draft_prior_games": draft_prior_games,
        "draft_prior_active": draft_prior_active,
        "draft_capital_prior_strength": draft_strength,
        "draft_prior_signal": draft_signal,
        "draft_prior_target_ppg": draft_target_ppg,
        "pre_draft_board_rank": rookie_prior.get("pre_draft_board_rank"),
        "pre_draft_position_rank": rookie_prior.get("pre_draft_position_rank"),
        "pre_draft_grade": pre_draft_grade,
        "pre_draft_prior_available": bool(rookie_prior),
        "posterior_likelihood_scale": likelihood_scale,
        "posterior_age_adjusted_ppr_per_game": talent_rate,
        "posterior_age_adjusted_ppr_sd": posterior_sd,
        "career_age_adjusted_ppr_per_game": career_rate,
        "smoothed_age_adjusted_ppr_per_game": talent_rate,
        "recent_8_age_adjusted_ppr_per_game": recent_8,
        "recent_16_age_adjusted_ppr_per_game": recent_16,
        "availability_rate": availability,
        "availability_posterior_sd": availability_sd,
        "availability_value_factor": effective_availability,
        "sample_reliability": reliability,
        "age_curve_phase": "prime" if 0.98 <= age_factor(position, current_age) else "rising" if current_age < 25 else "declining",
        "uncertainty_band": uncertainty,
        "live_confidence": min(1.0, 0.40 * reliability + 0.35 * min(1.0, effective_games / 18.0) + 0.25 * availability),
        "rate_value_points": sum(
            VALUE_WEIGHTS[horizon] * future[f"rate_value_y{horizon}"] for horizon in HORIZONS
        ),
        **future,
        "dynasty_value_points": value,
        "active_now": True,
        "asset_type": "nfl_player",
        "source_model": MODEL_VERSION,
    }
    return record


def build_board(
    games: pd.DataFrame,
    roster: pd.DataFrame,
    players: pd.DataFrame,
    linkage: pd.DataFrame,
    as_of_season: int,
    rookie_board_priors: dict[str, dict[str, float | None]],
) -> pd.DataFrame:
    enriched = add_age_features(games, players)
    baselines = position_baselines(enriched)
    likelihood_scales = position_likelihood_scales(enriched)
    history_by_player = {player_id: group for player_id, group in enriched.groupby("player_id", sort=False)}
    records = []
    for _, roster_row in roster.iterrows():
        player_id = str(roster_row["gsis_id"])
        records.append(player_live_record(
            roster_row,
            history_by_player.get(player_id, enriched.iloc[0:0].copy()),
            players,
            linkage,
            as_of_season,
            baselines,
            likelihood_scales,
            rookie_board_priors,
        ))
    board = pd.DataFrame(records)
    board["dynasty_grade"] = board.groupby("position")["dynasty_value_points"].rank(pct=True, method="average").mul(100.0).round(1)
    board["dynasty_rank_position"] = board.groupby("position")["dynasty_value_points"].rank(method="first", ascending=False)
    board["dynasty_rank"] = board["dynasty_value_points"].rank(method="first", ascending=False)
    board["dynasty_tier"] = pd.cut(
        board["dynasty_grade"],
        bins=[-np.inf, 50, 75, 90, np.inf],
        labels=["Watch", "Solid", "Strong", "Elite"],
    ).astype(str)
    return board.sort_values("dynasty_rank").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the live game-level NFL dynasty value model.")
    parser.add_argument("--weekly-dir", type=Path, default=DEFAULT_WEEKLY_DIR)
    parser.add_argument("--players-path", type=Path, default=DEFAULT_PLAYERS_PATH)
    parser.add_argument("--linkage-path", type=Path, default=DEFAULT_LINKAGE_PATH)
    parser.add_argument("--rookie-board-path", type=Path, default=DEFAULT_ROOKIE_BOARD_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--as-of-season", type=int, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    games = read_weekly_games(args.weekly_dir)
    if games.empty:
        raise ValueError("No eligible weekly NFL game rows were found.")
    players = read_players(args.players_path)
    linkage = read_linkage(args.linkage_path)
    roster, roster_season, latest_week = read_current_roster(args.weekly_dir, args.as_of_season)
    as_of = args.as_of_season or roster_season or int(games["season"].max())
    if roster.empty or roster_season != as_of:
        roster, roster_season, latest_week = read_current_roster(args.weekly_dir, as_of)
    if roster.empty:
        raise ValueError(f"No current roster rows were found for {as_of}.")

    rookie_board_priors = read_rookie_board_priors(args.rookie_board_path)
    board = build_board(games, roster, players, linkage, as_of, rookie_board_priors)
    board.to_csv(args.output_dir / "nfl_dynasty_board.csv", index=False)
    board.to_parquet(args.output_dir / "nfl_dynasty_predictions.parquet", index=False)
    metrics = {
        "model_version": MODEL_VERSION,
        "as_of_season": as_of,
        "as_of_week": latest_week,
        "historical_game_rows": int(len(games)),
        "current_rows": int(len(board)),
        "current_rows_by_position": board["position"].value_counts().to_dict(),
        "smoothing": {
            "ewma_halflife_games": EWMA_HALFLIFE_GAMES,
            "posterior": "Normal prior + recency-weighted Normal game likelihood",
            "prior_games": BAYESIAN_PRIOR_GAMES,
            "adaptive_prior_history_cap_games": ADAPTIVE_PRIOR_HISTORY_CAP_GAMES,
            "likelihood_scales": position_likelihood_scales(add_age_features(games, players)),
            "availability_prior": {"alpha": 2.0, "beta": 2.0},
            "availability_weight_in_value": AVAILABILITY_WEIGHT,
            "replacement_ppg": REPLACEMENT_PPG,
            "value_weights": VALUE_WEIGHTS,
            "draft_prior": {
                "target_ppg": DRAFT_PRIOR_TARGET_PPG,
                "max_games": DRAFT_PRIOR_MAX_GAMES,
                "decay_games": DRAFT_PRIOR_DECAY_GAMES,
                "rookie_board_path": str(args.rookie_board_path),
                "rookie_board_prior_rows": len(rookie_board_priors),
            },
        },
        "age_curve": AGE_CURVES,
        "board": str(args.output_dir / "nfl_dynasty_board.csv"),
        "predictions": str(args.output_dir / "nfl_dynasty_predictions.parquet"),
    }
    (args.output_dir / "nfl_dynasty_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=json_default) + "\n"
    )
    print(json.dumps({
        "model_version": MODEL_VERSION,
        "as_of_season": as_of,
        "as_of_week": latest_week,
        "current_rows": len(board),
        "current_rows_by_position": metrics["current_rows_by_position"],
    }, indent=2, default=json_default))


if __name__ == "__main__":
    main()
