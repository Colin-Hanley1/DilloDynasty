#!/usr/bin/env python3
"""Build the compact weekly trend artifact used by the Dynasty view.

The dynasty value model is intentionally long-horizon. This artifact is a
separate descriptive layer: it summarizes the current NFL season by player,
then exposes the underlying week rows so the UI can show what changed in
production and role without pretending that a short run is a new projection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEEKLY_DIR = ROOT / "data" / "source" / "nflverse"
DEFAULT_OUTPUT = ROOT / "data" / "fantasy_model_active" / "nfl_weekly_trends.json"
POSITIONS = ("QB", "RB", "WR", "TE")
WEEKLY_COLUMNS = [
    "player_id", "player_display_name", "position", "season", "week",
    "season_type", "game_id", "team", "fantasy_points_ppr", "targets",
    "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
    "sacks_suffered", "passing_epa", "passing_cpoe", "carries", "rushing_yards",
    "rushing_tds", "rushing_first_downs", "rushing_epa", "rushing_20", "receptions",
    "receiving_yards", "receiving_epa", "target_share",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekly-dir", type=Path, default=DEFAULT_WEEKLY_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--season", type=int, default=None)
    return parser.parse_args()


def clean(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    return value


def normalize_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def load_weekly_games(weekly_dir: Path, season: int | None) -> pd.DataFrame:
    paths = sorted(weekly_dir.glob("stats_player_week_*.parquet"))
    if season is not None:
        paths = [weekly_dir / f"stats_player_week_{season}.parquet"]
    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            continue
        available_columns = set(pq.ParquetFile(path).schema.names)
        selected_columns = [column for column in WEEKLY_COLUMNS if column in available_columns]
        frame = pd.read_parquet(path, columns=selected_columns)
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
                if column not in frame.columns:
                    frame[column] = 0.0
                frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    games = pd.concat(frames, ignore_index=True, sort=False)
    games["season"] = pd.to_numeric(games["season"], errors="coerce")
    games["week"] = pd.to_numeric(games["week"], errors="coerce")
    games = games[games["season"].notna() & games["week"].notna()].copy()
    games["rb_opportunities"] = np.where(games["position"].eq("RB"), games["carries"] + games["targets"], 0.0)
    team_totals = games.groupby(["season", "week", "team"], dropna=False, as_index=False).agg(
        team_pass_attempts=("attempts", "sum"),
        team_pass_yards=("passing_yards", "sum"),
        team_carries=("carries", "sum"),
        team_rb_opportunities=("rb_opportunities", "sum"),
    )
    games = games.merge(team_totals, on=["season", "week", "team"], how="left")
    games["pass_attempt_share"] = np.where(
        games["position"].eq("QB") & games["team_pass_attempts"].gt(0),
        games["attempts"] / games["team_pass_attempts"],
        0.0,
    )
    games["pass_yard_share"] = np.where(
        games["position"].eq("QB") & games["team_pass_yards"].gt(0),
        games["passing_yards"] / games["team_pass_yards"],
        0.0,
    )
    games["carry_share"] = np.where(
        games["position"].eq("RB") & games["team_carries"].gt(0),
        games["carries"] / games["team_carries"],
        0.0,
    )
    games["opportunity_share"] = np.where(
        games["position"].eq("RB") & games["team_rb_opportunities"].gt(0),
        games["rb_opportunities"] / games["team_rb_opportunities"],
        0.0,
    )
    games["passing_cpoe_attempt_points"] = games["passing_cpoe"] * games["attempts"]
    # Keep one descriptive row per player/week. The stat fields are summed
    # across a rare same-week team split; target share is averaged and team
    # labels are joined for players who changed teams in the same week.
    group_columns = ["player_id", "player_display_name", "position", "season", "week"]
    sum_columns = [
        "fantasy_points_ppr", "attempts", "completions", "passing_yards", "passing_tds",
        "passing_interceptions", "sacks_suffered", "passing_epa", "carries", "rushing_yards",
        "rushing_tds", "rushing_first_downs", "rushing_epa", "rushing_20", "targets", "receptions",
        "receiving_yards", "receiving_epa", "pass_attempt_share", "pass_yard_share", "carry_share",
        "opportunity_share", "passing_cpoe_attempt_points",
    ]
    weekly = games.groupby(group_columns, dropna=False, as_index=False)[sum_columns].sum()
    teams = (
        games.groupby(["player_id", "season", "week"], dropna=False)["team"]
        .agg(lambda values: "/".join(sorted({str(value) for value in values if pd.notna(value) and str(value).strip()})))
        .reset_index()
    )
    weekly = weekly.merge(teams, on=["player_id", "season", "week"], how="left")
    shares = games.groupby(["player_id", "season", "week"], dropna=False, as_index=False)["target_share"].mean()
    weekly = weekly.merge(shares, on=["player_id", "season", "week"], how="left")
    weekly["season"] = weekly["season"].astype(int)
    weekly["week"] = weekly["week"].astype(int)
    weekly["ppr"] = pd.to_numeric(weekly["fantasy_points_ppr"], errors="coerce").fillna(0.0)
    weekly["completion_rate"] = np.where(weekly["attempts"].gt(0), weekly["completions"] / weekly["attempts"], 0.0)
    weekly["yards_per_attempt"] = np.where(weekly["attempts"].gt(0), weekly["passing_yards"] / weekly["attempts"], 0.0)
    weekly["passing_epa_per_attempt"] = np.where(weekly["attempts"].gt(0), weekly["passing_epa"] / weekly["attempts"], 0.0)
    weekly["passing_cpoe"] = np.where(weekly["attempts"].gt(0), weekly["passing_cpoe_attempt_points"] / weekly["attempts"], 0.0)
    weekly["sack_rate"] = np.where(
        (weekly["attempts"] + weekly["sacks_suffered"]).gt(0),
        weekly["sacks_suffered"] / (weekly["attempts"] + weekly["sacks_suffered"]),
        0.0,
    )
    weekly["touches"] = weekly["carries"] + weekly["receptions"]
    weekly["yards_per_carry"] = np.where(weekly["carries"].gt(0), weekly["rushing_yards"] / weekly["carries"], 0.0)
    weekly["rushing_epa_per_carry"] = np.where(weekly["carries"].gt(0), weekly["rushing_epa"] / weekly["carries"], 0.0)
    weekly["explosive_run_rate"] = np.where(weekly["carries"].gt(0), weekly["rushing_20"] / weekly["carries"], 0.0)
    weekly["receiving_yards_per_target"] = np.where(weekly["targets"].gt(0), weekly["receiving_yards"] / weekly["targets"], 0.0)
    weekly["receiving_epa_per_target"] = np.where(weekly["targets"].gt(0), weekly["receiving_epa"] / weekly["targets"], 0.0)
    weekly["role_volume"] = np.where(
        weekly["position"].eq("QB"),
        weekly["passing_yards"].mul(0.0) + weekly.get("attempts", 0.0) + weekly["carries"],
        np.where(weekly["position"].eq("RB"), weekly["carries"] + weekly["targets"], weekly["targets"] + weekly["carries"]),
    )
    qb_mask = weekly["position"].eq("QB")
    if qb_mask.any():
        weekly.loc[qb_mask, "role_volume"] = weekly.loc[qb_mask, "attempts"] + weekly.loc[qb_mask, "carries"]
    return weekly.sort_values(["player_id", "season", "week", "team"]).reset_index(drop=True)


def average(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.mean()) if not values.empty else None


def delta(recent: float | None, prior: float | None) -> float | None:
    if recent is None or prior is None:
        return None
    return float(recent - prior)


def trend_label(change: float | None, baseline: float | None) -> str:
    if change is None:
        return "No prior window"
    threshold = max(1.5, abs(float(baseline or 0.0)) * 0.12)
    if change >= threshold:
        return "Rising"
    if change <= -threshold:
        return "Falling"
    return "Stable"


def build_player_record(group: pd.DataFrame, season: int, as_of_week: int) -> dict[str, object]:
    observed = group.sort_values("week").copy()
    position = str(observed["position"].iloc[-1]).upper()
    observed_weeks = set(pd.to_numeric(observed["week"], errors="coerce").dropna().astype(int))
    calendar = pd.DataFrame({"week": range(1, as_of_week + 1)})
    group = calendar.merge(observed, on="week", how="left")
    group["is_observed"] = group["week"].isin(observed_weeks)
    group["position"] = group["position"].fillna(position)
    group["team"] = group["team"].fillna("")
    for column in (
        "targets", "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
        "sacks_suffered", "passing_epa", "passing_cpoe", "carries", "rushing_yards", "rushing_tds",
        "rushing_first_downs", "rushing_epa", "rushing_20", "receptions", "receiving_yards", "receiving_epa",
        "target_share", "pass_attempt_share", "pass_yard_share", "carry_share", "opportunity_share",
        "completion_rate", "yards_per_attempt", "passing_epa_per_attempt", "sack_rate", "touches",
        "yards_per_carry", "rushing_epa_per_carry", "explosive_run_rate", "receiving_yards_per_target",
        "receiving_epa_per_target", "ppr", "role_volume",
    ):
        if column in group.columns:
            group[column] = pd.to_numeric(group[column], errors="coerce").fillna(0.0)
    ppr = pd.to_numeric(group["ppr"], errors="coerce").fillna(0.0)
    role = pd.to_numeric(group["role_volume"], errors="coerce").fillna(0.0)
    last4 = group.tail(4)
    prior4 = group.iloc[max(len(group) - 8, 0):max(len(group) - 4, 0)]
    last8 = group.tail(8)
    prior8 = group.iloc[max(len(group) - 16, 0):max(len(group) - 8, 0)]
    last4_ppr = average(last4["ppr"])
    prior4_ppr = average(prior4["ppr"])
    last8_ppr = average(last8["ppr"])
    prior8_ppr = average(prior8["ppr"])
    last4_role = average(last4["role_volume"])
    prior4_role = average(prior4["role_volume"])
    last8_role = average(last8["role_volume"])
    prior8_role = average(prior8["role_volume"])
    ppr_delta_4 = delta(last4_ppr, prior4_ppr)
    role_delta_4 = delta(last4_role, prior4_role)
    production_trend = trend_label(ppr_delta_4, prior4_ppr)
    role_trend = trend_label(role_delta_4, prior4_role)
    if production_trend == "Rising" and role_trend == "Rising":
        evaluation = "Production + role up"
    elif production_trend == "Falling" and role_trend == "Falling":
        evaluation = "Production + role down"
    elif production_trend == "Rising":
        evaluation = "Production up"
    elif role_trend == "Rising":
        evaluation = "Role up"
    elif production_trend == "Falling":
        evaluation = "Production down"
    elif role_trend == "Falling":
        evaluation = "Role down"
    else:
        evaluation = "Stable profile"

    week_rows = []
    for _, row in group.iterrows():
        week_rows.append({
            "week": row["week"],
            "team": row.get("team") or None,
            "is_observed": bool(row.get("is_observed")),
            "ppr": row.get("ppr"),
            "role_volume": row.get("role_volume"),
            "targets": row.get("targets"),
            "attempts": row.get("attempts"),
            "carries": row.get("carries"),
            "receptions": row.get("receptions"),
            "receiving_yards": row.get("receiving_yards"),
            "rushing_yards": row.get("rushing_yards"),
            "passing_yards": row.get("passing_yards"),
            "target_share": row.get("target_share"),
            "pass_attempt_share": row.get("pass_attempt_share"),
            "pass_yard_share": row.get("pass_yard_share"),
            "carry_share": row.get("carry_share"),
            "opportunity_share": row.get("opportunity_share"),
            "completion_rate": row.get("completion_rate"),
            "yards_per_attempt": row.get("yards_per_attempt"),
            "passing_epa_per_attempt": row.get("passing_epa_per_attempt"),
            "passing_cpoe": row.get("passing_cpoe"),
            "sack_rate": row.get("sack_rate"),
            "passing_tds": row.get("passing_tds"),
            "passing_interceptions": row.get("passing_interceptions"),
            "rushing_tds": row.get("rushing_tds"),
            "rushing_first_downs": row.get("rushing_first_downs"),
            "touches": row.get("touches"),
            "yards_per_carry": row.get("yards_per_carry"),
            "rushing_epa_per_carry": row.get("rushing_epa_per_carry"),
            "explosive_run_rate": row.get("explosive_run_rate"),
            "receiving_yards_per_target": row.get("receiving_yards_per_target"),
            "receiving_epa_per_target": row.get("receiving_epa_per_target"),
        })
    latest = group.iloc[-1]
    latest_observed_week = int(observed["week"].max())
    return {
        "player_id": observed["player_id"].iloc[0],
        "athlete_name": observed["player_display_name"].dropna().iloc[-1] if observed["player_display_name"].notna().any() else observed["player_id"].iloc[0],
        "position": position,
        "team": latest.get("team") or observed.iloc[-1].get("team"),
        "season": season,
        "latest_week": int(as_of_week),
        "last_observed_week": latest_observed_week,
        "season_games": int(len(observed)),
        "season_ppr": float(ppr.sum()),
        "season_ppg": average(ppr),
        "current_week_ppr": float(latest.get("ppr") or 0.0),
        "last4_games": int(last4["is_observed"].sum()),
        "last4_ppr_avg": last4_ppr,
        "prior4_ppr_avg": prior4_ppr,
        "last4_ppr_delta": ppr_delta_4,
        "last8_ppr_avg": last8_ppr,
        "prior8_ppr_avg": prior8_ppr,
        "last8_ppr_delta": delta(last8_ppr, prior8_ppr),
        "last4_role_avg": last4_role,
        "prior4_role_avg": prior4_role,
        "last4_role_delta": role_delta_4,
        "last8_role_avg": last8_role,
        "prior8_role_avg": prior8_role,
        "last8_role_delta": delta(last8_role, prior8_role),
        "last8_games": int(last8["is_observed"].sum()),
        "weekly_ppr_sd": float(ppr.std(ddof=0)) if len(ppr) > 1 else 0.0,
        "weekly_floor_ppr": float(ppr.min()) if not ppr.empty else None,
        "weekly_ceiling_ppr": float(ppr.max()) if not ppr.empty else None,
        "double_digit_rate": float((ppr.ge(10.0)).mean()) if not ppr.empty else None,
        "production_trend": production_trend,
        "role_trend": role_trend,
        "trend_evaluation": evaluation,
        "trend_score": float((ppr_delta_4 or 0.0) + 0.75 * (role_delta_4 or 0.0)),
        "weeks": week_rows,
    }


def build(args: argparse.Namespace) -> dict[str, object]:
    weekly = load_weekly_games(args.weekly_dir, args.season)
    if weekly.empty:
        raise SystemExit("No eligible weekly NFL rows found.")
    season = int(args.season or weekly["season"].max())
    weekly = weekly[weekly["season"].eq(season)].copy()
    if weekly.empty:
        raise SystemExit(f"No weekly NFL rows found for {season}.")
    as_of_week = int(weekly["week"].max())
    rows = [
        build_player_record(group, season, as_of_week)
        for _, group in weekly.groupby("player_id", sort=False)
    ]
    payload = {
        "model_version": "nfl_weekly_trends_v1",
        "season": season,
        "as_of_week": as_of_week,
        "definition": "Descriptive current-season player trends; last four and last eight calendar weeks compared with the preceding window. Missing weeks are zero production.",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, default=clean, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "season": season, "as_of_week": as_of_week, "players": len(rows)}, indent=2))
    return payload


if __name__ == "__main__":
    build(parse_args())
