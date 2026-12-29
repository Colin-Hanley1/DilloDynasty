from __future__ import annotations

import argparse
import json
import math
import re
from bisect import bisect_left, bisect_right
from itertools import combinations
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "web" / "static"
LEAGUE_STATE_PATH = ROOT / "dynasty_league.json"
PLAYER_PATH = ROOT / "data" / "player_2014_2026" / "player_season_adjusted.parquet"
NFL_LINKAGE_PATH = ROOT / "data" / "nfl_outcomes" / "player_linkage.parquet"
NFL_SEASON_PATH = ROOT / "data" / "nfl_outcomes" / "nfl_player_season.parquet"
NFL_CAREER_PATH = ROOT / "data" / "nfl_outcomes" / "nfl_player_career.parquet"
NFL_PLAYERS_PATH = ROOT / "data" / "source" / "nflverse" / "players.parquet"
NFL_WEEKLY_ROSTER_DIR = ROOT / "data" / "source" / "nflverse"
MODEL_DIRS = {
    2025: ROOT / "data" / "fantasy_model",
    2026: ROOT / "data" / "fantasy_model_2026",
}
ACTIVE_MODEL_DIR = ROOT / "data" / "fantasy_model_active"
ROLLING_MODEL_DIR = ROOT / "data" / "fantasy_model_rolling"
WR_SIDECAR_DIR = ROOT / "data" / "fantasy_model_wr_sidecar"
RB_SIDECAR_DIR = ROOT / "data" / "fantasy_model_rb_sidecar"
ESPN_ROSTER_GLOB = ROOT / "data" / "source"
BIRTHDAY_CACHE_PATH = ROOT / "data" / "player_birthdays.csv"
HISTORICAL_ROOKIE_PATH = ROOT / "data" / "fantasy_model_rolling" / "historical_rookie_boards.json"
NFL_WEEKLY_TRENDS_PATH = ROOT / "data" / "fantasy_model_active" / "nfl_weekly_trends.json"
DRAFTABILITY_SAMPLE_GAMES = 4.0
ADAPTIVE_NFL_PRIOR_HISTORY_CAP_GAMES = 12.0
DRAFTABLE_SCORE_THRESHOLD = 0.55
WATCH_SCORE_THRESHOLD = 0.35
MARKET_SOURCE_DIR = ROOT / "data" / "market_sources"
MOCK_DRAFT_CONSENSUS_PATH = ROOT / "data" / "mock_drafts" / "2027" / "consensus.csv"
BOARDED_PLAYERS_PATH = ROOT / "data" / "boarded_players.csv"
BOARDED_PLAYERS_TEXT_PATH = ROOT / "data" / "boarded_players.txt"
DYNASTY_POSITIONS = {"QB", "RB", "WR", "TE"}
DYNASTY_VALUE_WEIGHTS = {1: 0.50, 2: 0.30, 3: 0.20}
# Prospect values are expected dynasty values, not conditional ceilings. Keep
# an unproven player's floor well below the live-player distribution and let
# the modeled outcome probability determine how much of the comparable value
# they receive.
PROSPECT_UNPROVEN_VALUE_FLOOR = 0.35
PROSPECT_OUTCOME_VALUE_WEIGHT = 0.55
DYNASTY_FORMATS = {
    "superflex": {
        "label": "Superflex",
        "qb_replacement_rank": 24,
        "note": "12-team superflex · QB scarcity above QB24",
    },
    "1qb": {
        "label": "1QB",
        "qb_replacement_rank": 12,
        "note": "12-team 1QB · QB scarcity above QB12",
    },
}
WR_STYLE_LABEL_ALIASES = {
    "Vertical efficient threat": "Vertical Efficiency",
    "Balanced efficiency-risk profile": "Mid-Range Volatility",
    "Balanced field receiver": "Balanced Possession",
    "Short-area efficiency-risk profile": "Short-Area Low-Yield",
}
MARKET_SOURCE_DEFINITIONS = {
    "dynastyprocess": {
        "label": "DynastyProcess",
        "file": "dynastyprocess.csv",
        "kind": "open_csv",
        "note": "Weekly expert-consensus values",
    },
    "fantasypros": {
        "label": "FantasyPros",
        "file": "fantasypros.csv",
        "kind": "public_html",
        "note": "Public PPR superflex dynasty consensus rankings",
        "format": "PPR superflex",
        "minimum_rows": 25,
        "requires_format_metadata": True,
    },
    "fantasycalc": {
        "label": "FantasyCalc",
        "file": "fantasycalc.csv",
        "kind": "public_api",
        "note": "Real-trade market values · attribution required",
        "format": "12-team full-PPR superflex",
        "attribution": "FantasyCalc values sourced from FantasyCalc.com",
    },
    "dynastynerds": {
        "label": "Dynasty Nerds",
        "file": "dynastynerds.csv",
        "kind": "public_html",
        "note": "Weekly four-ranker superflex consensus",
        "format": "superflex",
        "requires_format_metadata": True,
    },
}


def _safe_value(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_safe_value(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_value(v) for v in value]
    return value


def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
    return {str(k): _safe_value(v) for k, v in record.items()}


def _key(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    try:
        return str(int(value))
    except (TypeError, ValueError, OverflowError):
        return str(value).strip()


def _player_name_key(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\b(?:jr|sr|ii|iii|iv|v|rs|so|[2-5](?:st|nd|rd|th))\b", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def _truthy(value: Any) -> bool:
    if value is None or value is pd.NA:
        return False
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes", "y"}
    return bool(value)


def _wr_style_label(value: Any) -> Any:
    if value is None or value is pd.NA:
        return value
    text = str(value).strip()
    return WR_STYLE_LABEL_ALIASES.get(text, value)


def _number(value: Any, digits: int = 1) -> float | None:
    if value is None or value is pd.NA:
        return None
    try:
        value = float(value)
        return None if not math.isfinite(value) else round(value, digits)
    except (TypeError, ValueError):
        return None


def historical_outcome_fields(row: Any) -> dict[str, Any]:
    """Expose historical NFL results in stable, display-ready fields."""
    get = row.get if hasattr(row, "get") else lambda key, default=None: default
    y1_games = _number(get("nfl_games_y1"), 1) or 0.0
    y1_ppg = _number(get("nfl_ppg_y1"), 1)
    y1_points = _number(get("nfl_points_y1"), 1)
    three_games = _number(get("future_3yr_games"), 1) or 0.0
    three_ppg = _number(get("future_3yr_ppg"), 1)
    three_ppr = _number(get("future_3yr_ppr"), 1)
    three_year_complete = _truthy(get("future_3yr_complete"))
    y1_observed = _truthy(get("nfl_entry_y1")) or y1_games > 0
    three_observed = _truthy(get("nfl_entry_3yr")) or three_games > 0

    if three_year_complete and three_observed:
        status = "3YR NFL outcome"
    elif three_observed:
        status = "NFL outcome through available seasons"
    elif y1_observed:
        status = "NFL year 1 observed"
    else:
        status = "No NFL outcome"

    y1_line = f"{y1_games:.0f} games · {y1_ppg:.1f} PPG" if y1_observed and y1_ppg is not None else "No rookie-season games"
    y1_detail = f"{y1_points:.1f} PPR points" if y1_points is not None and y1_observed else "No rookie-season points"
    three_line = f"{three_games:.0f} games · {three_ppg:.1f} PPG" if three_observed and three_ppg is not None else "No 3YR NFL sample"
    if three_ppr is not None and three_observed:
        three_detail = f"{three_ppr:.1f} PPR points · {'completed sample' if three_year_complete else 'through available seasons'}"
    else:
        three_detail = "No three-year points"
    return {
        "nfl_outcome_available": bool(y1_observed or three_observed),
        "nfl_outcome_status": status,
        "nfl_y1_outcome": y1_line,
        "nfl_y1_outcome_detail": y1_detail,
        "nfl_3yr_outcome": three_line,
        "nfl_3yr_outcome_detail": three_detail,
    }


def _weekly_trend_label(change: Any, baseline: Any) -> str:
    change_value = _number(change, 4)
    baseline_value = abs(_number(baseline, 4) or 0.0)
    if change_value is None:
        return "No prior window"
    threshold = max(1.5, baseline_value * 0.12)
    if change_value >= threshold:
        return "Rising"
    if change_value <= -threshold:
        return "Falling"
    return "Stable"


def _weekly_trend_evaluation(production: str, role: str) -> str:
    if production == "Rising" and role == "Rising":
        return "Production + role up"
    if production == "Falling" and role == "Falling":
        return "Production + role down"
    if production == "Rising":
        return "Production up"
    if role == "Rising":
        return "Role up"
    if production == "Falling":
        return "Production down"
    if role == "Falling":
        return "Role down"
    return "Stable profile"


def _read_json(path: Path, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.exists():
        return fallback or {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return fallback or {}


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(_safe_value(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


class ModelStore:
    def __init__(self) -> None:
        self.players = pd.read_parquet(PLAYER_PATH)
        self.players["player_id_key"] = self.players["player_id"].map(_key)
        self.players["season"] = pd.to_numeric(self.players["season"], errors="coerce").astype("Int64")

        self.headshots = self._load_headshots()
        self.nfl_headshots = self._load_nfl_headshots()
        self.nfl_birthdays = self._load_nfl_birthdays()
        self.birthdays = self._load_birthdays()
        headshot_map = self.headshots.set_index("player_id_key") if not self.headshots.empty else pd.DataFrame()
        if not headshot_map.empty:
            self.players["headshot_url"] = self.players["player_id_key"].map(headshot_map["headshot_url"])
            self.players["headshot_alt"] = self.players["player_id_key"].map(headshot_map["headshot_alt"])
        else:
            self.players["headshot_url"] = None
            self.players["headshot_alt"] = None

        self.linkage = pd.read_parquet(NFL_LINKAGE_PATH)
        self.linkage["player_id_key"] = self.linkage["college_player_id"].map(_key)
        self.nfl_season = pd.read_parquet(NFL_SEASON_PATH)
        self.nfl_season["player_id_key"] = self.nfl_season["college_player_id"].map(_key)
        self.nfl_career = pd.read_parquet(NFL_CAREER_PATH)
        self.nfl_career["player_id_key"] = self.nfl_career["college_player_id"].map(_key)

        self.team_names = self._load_team_names()
        self._attach_schools(self.players)
        team_yard_fields = ["pass_yards", "rush_yards", "receiving_yards"]
        self._profile_team_totals = (
            self.players.groupby(["season", "team_id"], as_index=False)[team_yard_fields]
            .sum()
            .rename(columns={field: f"team_{field}" for field in team_yard_fields})
        )

        self.model = {}
        for season, directory in MODEL_DIRS.items():
            v5_directory = ROOT / ("data/fantasy_model_v5" if season == 2025 else "data/fantasy_model_2026_v5")
            # A V5-only install is valid. The older V2/V4 directory may have
            # been removed after its artifacts were superseded, so do not
            # skip the season before checking the V5 directory.
            if not directory.exists() and not v5_directory.exists():
                continue
            v5_board_path = v5_directory / f"fantasy_v5_{season}_board.csv"
            v5_prediction_path = v5_directory / "fantasy_v5_predictions.parquet"
            v5_target_path = v5_directory / "fantasy_v5_outcome_targets.parquet"
            v5_metrics_path = v5_directory / "fantasy_v5_metrics.json"
            use_v5 = v5_board_path.exists() and v5_prediction_path.exists() and v5_metrics_path.exists()
            v4_board_path = directory / f"fantasy_v4_{season}_board.csv"
            v4_prediction_path = directory / "fantasy_v4_predictions.parquet"
            v4_target_path = directory / "fantasy_v4_outcome_targets.parquet"
            v4_metrics_path = directory / "fantasy_v4_metrics.json"
            use_v4 = v4_board_path.exists() and v4_prediction_path.exists() and v4_metrics_path.exists()
            if use_v5:
                board_path = v5_board_path
                prediction_path = v5_prediction_path
                target_path = v5_target_path
                metrics_path = v5_metrics_path
                artifact_version = "v5"
            else:
                board_path = v4_board_path if use_v4 else directory / f"fantasy_v2_{season}_board.csv"
                prediction_path = v4_prediction_path if use_v4 else directory / "fantasy_v2_loso_predictions.parquet"
                target_path = v4_target_path if use_v4 and v4_target_path.exists() else directory / "fantasy_outcome_targets.parquet"
                metrics_path = v4_metrics_path if use_v4 else directory / "fantasy_v2_loso_metrics.json"
                artifact_version = "v4" if use_v4 else "v3.1"
            self.model[season] = {
                "board": self._load_table(board_path),
                "predictions": self._load_table(prediction_path),
                "targets": self._load_table(target_path),
                "metrics": _read_json(metrics_path),
                "artifact_version": artifact_version,
                "post_board": pd.DataFrame(),
                "post_predictions": pd.DataFrame(),
                "post_metrics": {},
                "post_draft_available": False,
            }
            # Keep post-draft artifacts alongside the pre-draft artifacts. The
            # front end chooses between them explicitly so the model switch is
            # reversible and the default board remains pre-draft V5.
            if use_v5:
                post_prediction_path = v5_directory / "fantasy_v5_post_draft_predictions.parquet"
                post_board_path = v5_directory / f"fantasy_v5_{season}_post_draft_board.csv"
                post_metrics_path = v5_directory / "fantasy_v5_post_draft_metrics.json"
                post_predictions = self._load_table(post_prediction_path)
                post_board = self._load_table(post_board_path)
                self.model[season]["post_predictions"] = post_predictions
                self.model[season]["post_board"] = post_board
                self.model[season]["post_metrics"] = _read_json(post_metrics_path)
                self.model[season]["post_draft_available"] = not post_board.empty
            for key in ("board", "predictions", "targets", "post_board", "post_predictions"):
                frame = self.model[season][key]
                if not frame.empty and "player_id" in frame.columns:
                    # Parquet/CSV artifacts can arrive highly fragmented after
                    # their feature columns are assembled. Copy before adding
                    # the lookup key so public/export builds do not emit a
                    # PerformanceWarning for every artifact.
                    frame = frame.copy()
                    frame["player_id_key"] = frame["player_id"].map(_key)
                    if not self.headshots.empty:
                        frame["headshot_url"] = frame["player_id_key"].map(headshot_map["headshot_url"])
                        frame["headshot_alt"] = frame["player_id_key"].map(headshot_map["headshot_alt"])
                    frame = self._attach_birthday_fields(frame)
                    self.model[season][key] = frame

        rolling_metrics = _read_json(ROLLING_MODEL_DIR / "rolling_metrics.json")
        rolling_predictions = self._load_table(ROLLING_MODEL_DIR / "rolling_predictions.parquet")
        rolling_board = self._load_table(
            ROLLING_MODEL_DIR / f"rolling_{int(rolling_metrics.get('score_season', 2026))}_board.csv"
        )
        rolling_snapshots = self._load_table(ROLLING_MODEL_DIR / "prospect_snapshots.parquet")
        rolling_frames = []
        for frame in (rolling_board, rolling_predictions, rolling_snapshots):
            if not frame.empty and "player_id" in frame.columns:
                frame = frame.copy()
                frame["player_id_key"] = frame["player_id"].map(_key)
                if not self.headshots.empty:
                    frame["headshot_url"] = frame["player_id_key"].map(headshot_map["headshot_url"])
                    frame["headshot_alt"] = frame["player_id_key"].map(headshot_map["headshot_alt"])
                frame = self._attach_birthday_fields(frame)
            rolling_frames.append(frame)
        rolling_board, rolling_predictions, rolling_snapshots = rolling_frames
        self.rolling_model = {
            "board": rolling_board,
            "predictions": rolling_predictions,
            "snapshots": rolling_snapshots,
            "metrics": rolling_metrics,
            "available": not rolling_predictions.empty,
        }
        self.historical_rookie_artifact = _read_json(HISTORICAL_ROOKIE_PATH, {"classes": [], "rows": []})
        self.weekly_trends_artifact = _read_json(NFL_WEEKLY_TRENDS_PATH, {"rows": []})
        self.weekly_trends_by_player = {
            _key(row.get("player_id")): row
            for row in self.weekly_trends_artifact.get("rows", [])
            if _key(row.get("player_id"))
        }
        wr_sidecar_metrics = _read_json(WR_SIDECAR_DIR / "wr_cluster_metrics.json")
        wr_sidecar_predictions = self._load_table(WR_SIDECAR_DIR / "wr_cluster_current_predictions.parquet")
        wr_sidecar_profiles = self._load_table(WR_SIDECAR_DIR / "wr_cluster_profiles.parquet")
        wr_sidecar_summary = self._load_table(WR_SIDECAR_DIR / "wr_cluster_summary.csv")
        for frame in (wr_sidecar_predictions, wr_sidecar_profiles, wr_sidecar_summary):
            if not frame.empty and "player_id" in frame.columns:
                frame["player_id_key"] = frame["player_id"].map(_key)
                if not self.headshots.empty:
                    frame["headshot_url"] = frame["player_id_key"].map(headshot_map["headshot_url"])
                    frame["headshot_alt"] = frame["player_id_key"].map(headshot_map["headshot_alt"])
        self.wr_sidecar = {
            "predictions": wr_sidecar_predictions,
            "profiles": wr_sidecar_profiles,
            "summary": wr_sidecar_summary,
            "metrics": wr_sidecar_metrics,
            "available": not wr_sidecar_predictions.empty and not wr_sidecar_summary.empty,
        }
        rb_sidecar_metrics = _read_json(RB_SIDECAR_DIR / "rb_cluster_metrics.json")
        rb_sidecar_predictions = self._load_table(RB_SIDECAR_DIR / "rb_cluster_current_predictions.parquet")
        rb_sidecar_profiles = self._load_table(RB_SIDECAR_DIR / "rb_cluster_profiles.parquet")
        rb_sidecar_summary = self._load_table(RB_SIDECAR_DIR / "rb_cluster_summary.csv")
        for frame in (rb_sidecar_predictions, rb_sidecar_profiles, rb_sidecar_summary):
            if not frame.empty and "player_id" in frame.columns:
                frame["player_id_key"] = frame["player_id"].map(_key)
                if not self.headshots.empty:
                    frame["headshot_url"] = frame["player_id_key"].map(headshot_map["headshot_url"])
                    frame["headshot_alt"] = frame["player_id_key"].map(headshot_map["headshot_alt"])
        self.rb_sidecar = {
            "predictions": rb_sidecar_predictions,
            "profiles": rb_sidecar_profiles,
            "summary": rb_sidecar_summary,
            "metrics": rb_sidecar_metrics,
            "available": not rb_sidecar_predictions.empty and not rb_sidecar_summary.empty,
        }

        self.available_model_seasons = sorted(self.model)
        self.available_seasons = sorted(self.players["season"].dropna().astype(int).unique().tolist())
        self.active_model = {
            "board": self._load_table(ACTIVE_MODEL_DIR / "nfl_dynasty_board.csv"),
            "predictions": self._load_table(ACTIVE_MODEL_DIR / "nfl_dynasty_predictions.parquet"),
            "metrics": _read_json(ACTIVE_MODEL_DIR / "nfl_dynasty_metrics.json"),
        }
        for key in ("board", "predictions"):
            frame = self._attach_nfl_headshots(self.active_model[key])
            if not frame.empty and "player_id" in frame.columns:
                frame["player_id_key"] = frame["player_id"].map(_key)
                if not self.headshots.empty:
                    college_urls = frame["player_id_key"].map(headshot_map["headshot_url"])
                    college_alts = frame["player_id_key"].map(headshot_map["headshot_alt"])
                    current_urls = frame.get("headshot_url", pd.Series("", index=frame.index)).fillna("").astype(str).str.strip()
                    current_alts = frame.get("headshot_alt", pd.Series("", index=frame.index)).fillna("").astype(str).str.strip()
                    frame["headshot_url"] = current_urls.where(current_urls.ne(""), college_urls)
                    frame["headshot_alt"] = current_alts.where(current_alts.ne(""), college_alts)
            self.active_model[key] = frame
        self.mock_draft_consensus = self._load_mock_draft_consensus()
        self._inactive_nfl_cache: dict[int, pd.DataFrame] = {}
        self._nfl_roster_state_cache: dict[int, dict[str, dict[str, Any]]] = {}
        self._active_dynasty_cache: pd.DataFrame | None = None
        self._prospect_dynasty_cache: dict[tuple[int, str], pd.DataFrame] = {}
        self._manager_universe_cache: dict[tuple[int, str, int], pd.DataFrame] = {}
        self._market_source_cache: dict[str, tuple[int, pd.DataFrame]] = {}
        self._historical_nfl_comp_cache: dict[tuple[str, int, str, int | None], dict[str, Any]] = {}

    @staticmethod
    def _load_headshots() -> pd.DataFrame:
        """Load the latest cached ESPN college headshot for each player."""
        frames = []
        for path in sorted(ESPN_ROSTER_GLOB.glob("espn_cfb_*/rosters.parquet")):
            try:
                frame = pd.read_parquet(path, columns=["season", "athlete_id", "headshot_href", "headshot_alt"])
            except (FileNotFoundError, ValueError):
                continue
            frame = frame.rename(columns={"athlete_id": "player_id", "headshot_href": "headshot_url"})
            frame["player_id_key"] = frame["player_id"].map(_key)
            frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
            frame["headshot_url"] = frame["headshot_url"].where(frame["headshot_url"].notna(), "")
            frame["headshot_alt"] = frame["headshot_alt"].where(frame["headshot_alt"].notna(), "")
            frames.append(frame[["player_id_key", "season", "headshot_url", "headshot_alt"]])
        if not frames:
            return pd.DataFrame(columns=["player_id_key", "headshot_url", "headshot_alt"])
        all_rows = pd.concat(frames, ignore_index=True)
        all_rows = all_rows[all_rows["player_id_key"].ne("") & all_rows["headshot_url"].astype(str).str.strip().ne("")]
        if all_rows.empty:
            return pd.DataFrame(columns=["player_id_key", "headshot_url", "headshot_alt"])
        return (
            all_rows.sort_values(["player_id_key", "season"])
            .groupby("player_id_key", as_index=False)
            .tail(1)[["player_id_key", "headshot_url", "headshot_alt"]]
            .reset_index(drop=True)
        )

    @staticmethod
    def _load_nfl_headshots() -> pd.DataFrame:
        """Load NFL headshots keyed by GSIS ID, with an ESPN CDN fallback."""
        try:
            frame = pd.read_parquet(
                NFL_PLAYERS_PATH,
                columns=["gsis_id", "display_name", "headshot", "espn_id"],
            )
        except (FileNotFoundError, ValueError):
            return pd.DataFrame(columns=["nfl_gsis_id_key", "headshot_url", "headshot_alt"])
        frame = frame.copy()
        frame["nfl_gsis_id_key"] = frame["gsis_id"].map(_key)
        nfl_url = frame["headshot"].fillna("").astype(str).str.strip()
        espn_id = frame["espn_id"].map(_key)
        espn_url = espn_id.where(espn_id.ne(""), "").map(
            lambda value: f"https://a.espncdn.com/i/headshots/nfl/players/full/{value}.png" if value else ""
        )
        frame["headshot_url"] = nfl_url.where(nfl_url.ne(""), espn_url)
        frame["headshot_alt"] = frame["display_name"].fillna("").astype(str).str.strip()
        frame = frame[
            frame["nfl_gsis_id_key"].ne("") & frame["headshot_url"].astype(str).str.strip().ne("")
        ]
        return frame.drop_duplicates("nfl_gsis_id_key", keep="last")[[
            "nfl_gsis_id_key", "headshot_url", "headshot_alt"
        ]].reset_index(drop=True)

    @staticmethod
    def _load_nfl_birthdays() -> pd.DataFrame:
        """Load NFL birth dates keyed by the stable GSIS player ID."""
        try:
            frame = pd.read_parquet(
                NFL_PLAYERS_PATH,
                columns=["gsis_id", "birth_date"],
            )
        except (FileNotFoundError, ValueError):
            return pd.DataFrame(columns=["nfl_gsis_id_key", "date_of_birth"])
        frame = frame.copy()
        frame["nfl_gsis_id_key"] = frame["gsis_id"].map(_key)
        frame["date_of_birth"] = pd.to_datetime(frame["birth_date"], errors="coerce", utc=True)
        frame = frame[
            frame["nfl_gsis_id_key"].ne("") & frame["date_of_birth"].notna()
        ]
        return frame.drop_duplicates("nfl_gsis_id_key", keep="last")[[
            "nfl_gsis_id_key", "date_of_birth"
        ]].reset_index(drop=True)

    def _attach_nfl_headshots(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty or "nfl_gsis_id" not in frame.columns or self.nfl_headshots.empty:
            return frame.copy()
        out = frame.copy()
        nfl_map = self.nfl_headshots.set_index("nfl_gsis_id_key")
        keys = out["nfl_gsis_id"].map(_key)
        out["headshot_url"] = keys.map(nfl_map["headshot_url"])
        out["headshot_alt"] = keys.map(nfl_map["headshot_alt"])
        return out

    def _attach_nfl_birthday_fields(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Replace model age estimates with exact age from the NFL birth date."""
        if frame.empty or "nfl_gsis_id" not in frame.columns:
            return frame.copy()
        out = frame.copy()
        keys = out["nfl_gsis_id"].map(_key)
        birthday = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        if not self.nfl_birthdays.empty:
            birthday_map = self.nfl_birthdays.set_index("nfl_gsis_id_key")
            birthday = keys.map(birthday_map["date_of_birth"])
        existing_birthday = (
            pd.to_datetime(out["date_of_birth"], errors="coerce", utc=True)
            if "date_of_birth" in out
            else pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        )
        out["date_of_birth"] = birthday.combine_first(existing_birthday)

        # The display value is current age, not the model's mid-season age
        # approximation. Keeping the calculation here also makes the table,
        # profile, and static GitHub Pages export use the same as-of date.
        as_of = pd.Timestamp.now(tz="UTC").normalize()
        exact_age = (as_of - out["date_of_birth"]).dt.days.div(365.2425).round(1)
        existing_age = pd.to_numeric(out.get("current_age"), errors="coerce")
        out["current_age"] = exact_age.combine_first(existing_age).round(1)
        out["age_as_of"] = as_of.strftime("%Y-%m-%d")
        out["age_source"] = np.where(
            exact_age.notna(), "nflverse birth date", "estimated from rookie season"
        )
        out["age_is_estimated"] = exact_age.isna()
        return out

    @staticmethod
    def _load_birthdays() -> pd.DataFrame:
        """Load verified birthday records from the local cache and ESPN rosters."""
        frames = []
        if BIRTHDAY_CACHE_PATH.exists():
            try:
                cached = pd.read_csv(BIRTHDAY_CACHE_PATH, dtype={"player_id": str})
                if {"player_id", "date_of_birth"}.issubset(cached.columns):
                    cached = cached.copy()
                    cached["player_id_key"] = cached["player_id"].map(_key)
                    cached["date_of_birth"] = pd.to_datetime(cached["date_of_birth"], errors="coerce", utc=True)
                    cached["birthday_source"] = cached.get("source", "ESPN Core API")
                    frames.append(cached[["player_id_key", "date_of_birth", "birthday_source"]])
            except (FileNotFoundError, pd.errors.EmptyDataError, ValueError):
                pass
        for path in sorted(ESPN_ROSTER_GLOB.glob("espn_cfb_*/rosters.parquet")):
            try:
                roster = pd.read_parquet(path, columns=["athlete_id", "date_of_birth"])
            except (FileNotFoundError, ValueError):
                continue
            roster = roster.rename(columns={"athlete_id": "player_id"})
            roster["player_id_key"] = roster["player_id"].map(_key)
            roster["date_of_birth"] = pd.to_datetime(roster["date_of_birth"], errors="coerce", utc=True)
            roster["birthday_source"] = "ESPN roster snapshot"
            frames.append(roster[["player_id_key", "date_of_birth", "birthday_source"]])
        if not frames:
            return pd.DataFrame(columns=["player_id_key", "date_of_birth", "birthday_source"])
        all_rows = pd.concat(frames, ignore_index=True)
        all_rows = all_rows[all_rows["player_id_key"].ne("") & all_rows["date_of_birth"].notna()].copy()
        if all_rows.empty:
            return pd.DataFrame(columns=["player_id_key", "date_of_birth", "birthday_source"])
        return all_rows.drop_duplicates("player_id_key", keep="first").reset_index(drop=True)

    def _attach_birthday_fields(self, frame: pd.DataFrame, calculate_age: bool = True) -> pd.DataFrame:
        if frame.empty or "player_id_key" not in frame.columns:
            return frame
        out = frame.copy()
        if self.birthdays.empty:
            if calculate_age and "age_source" not in out:
                out["age_source"] = np.where(
                    out.get("age_missing", pd.Series(False, index=out.index)).map(_truthy),
                    "estimated from college year",
                    "roster-reported age",
                )
                out["age_is_estimated"] = out["age_source"].eq("estimated from college year")
            return out
        birthday_map = self.birthdays.set_index("player_id_key")
        birthday = out["player_id_key"].map(birthday_map["date_of_birth"])
        source = out["player_id_key"].map(birthday_map["birthday_source"])
        existing_birthday = pd.to_datetime(out.get("date_of_birth"), errors="coerce", utc=True) if "date_of_birth" in out else pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out["date_of_birth"] = birthday.combine_first(existing_birthday)
        out["birthday_source"] = source.where(source.notna(), out.get("birthday_source"))
        if not calculate_age:
            return out
        season_column = next((column for column in ("season", "snapshot_season", "final_season", "class_season") if column in out.columns), None)
        if not season_column:
            return out
        season = pd.to_numeric(out[season_column], errors="coerce")
        anchor = pd.to_datetime(season.astype("Int64").astype(str) + "-08-01", errors="coerce", utc=True)
        exact_age = (anchor - out["date_of_birth"]).dt.days.div(365.25)
        existing_age = pd.to_numeric(out.get("age_at_snapshot"), errors="coerce") if "age_at_snapshot" in out else pd.Series(np.nan, index=out.index)
        age_missing = out.get("age_missing", pd.Series(False, index=out.index)).map(_truthy)
        out["age_at_snapshot"] = exact_age.combine_first(existing_age)
        out["age_source"] = np.select(
            [exact_age.notna(), existing_age.notna() & ~age_missing],
            ["ESPN birthday", "roster-reported age"],
            default="estimated from college year",
        )
        out["age_is_estimated"] = exact_age.isna() & (existing_age.isna() | age_missing)
        return out

    @staticmethod
    def league_state() -> dict[str, Any]:
        state = _read_json(LEAGUE_STATE_PATH)
        return {
            "exists": bool(state),
            "path": LEAGUE_STATE_PATH.name,
            "state": state or None,
        }

    @staticmethod
    def save_league_state(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("League state must be a JSON object.")
        if not isinstance(payload.get("teams"), list) or not payload["teams"]:
            raise ValueError("League state needs a non-empty teams array.")
        saved_at = pd.Timestamp.utcnow().isoformat()
        state = {**payload, "savedAt": saved_at, "version": 1}
        _save_json(LEAGUE_STATE_PATH, state)
        return {"saved": True, "path": LEAGUE_STATE_PATH.name, "saved_at": saved_at}

    @staticmethod
    def _load_table(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)

    def _load_team_names(self) -> dict[str, str]:
        names: dict[str, str] = {}
        for path in sorted((ROOT / "data" / "source").glob("espn_cfb_*/rosters.parquet")):
            try:
                frame = pd.read_parquet(path, columns=["team_id", "team_display_name", "team_name"])
            except Exception:
                continue
            for _, row in frame.drop_duplicates("team_id").iterrows():
                team_id = _key(row.get("team_id"))
                name = row.get("team_display_name") or row.get("team_name")
                if team_id and name is not None and str(name) != "nan":
                    names[team_id] = str(name)
        return names

    def _load_mock_draft_consensus(self) -> pd.DataFrame:
        frame = self._load_table(MOCK_DRAFT_CONSENSUS_PATH)
        required = {"athlete_name", "position", "mock_adp_mean", "mock_pick_min", "mock_pick_max"}
        if frame.empty or not required.issubset(frame.columns):
            return pd.DataFrame()
        out = frame.copy()
        out["name_key"] = out["athlete_name"].map(_player_name_key)
        out["position"] = out["position"].astype(str).str.upper()
        for column in ("source_count", "mock_adp_mean", "mock_adp_median", "mock_pick_min", "mock_pick_max"):
            if column in out.columns:
                out[column] = pd.to_numeric(out[column], errors="coerce")
        return out.drop_duplicates(["name_key", "position"])

    def _load_boarded_players(self) -> pd.DataFrame:
        """Load the user-editable prospect allowlist used by the Boarded filter.

        The plain-text list is intentionally the preferred source: one player
        name per line is enough to maintain the curated group. The structured
        CSV remains a fallback for older builds and for users who need
        season/position-specific matching.
        """
        columns = ["prospect_season", "player_id", "athlete_name", "position", "notes"]
        if BOARDED_PLAYERS_TEXT_PATH.exists():
            try:
                names = [
                    line.split("#", 1)[0].strip()
                    for line in BOARDED_PLAYERS_TEXT_PATH.read_text(encoding="utf-8").splitlines()
                ]
            except OSError:
                names = []
            names = [name for name in names if name]
            frame = pd.DataFrame({
                "prospect_season": [np.nan] * len(names),
                "player_id": [""] * len(names),
                "athlete_name": names,
                "position": [""] * len(names),
                "notes": ["plain-text allowlist"] * len(names),
            })
        elif not BOARDED_PLAYERS_PATH.exists():
            return pd.DataFrame(columns=columns + ["player_id_key", "name_key"])
        else:
            try:
                frame = pd.read_csv(BOARDED_PLAYERS_PATH)
            except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
                return pd.DataFrame(columns=columns + ["player_id_key", "name_key"])
        if frame.empty:
            return pd.DataFrame(columns=columns + ["player_id_key", "name_key"])
        if "prospect_season" not in frame.columns:
            frame["prospect_season"] = frame.get("season")
        if "athlete_name" not in frame.columns:
            frame["athlete_name"] = frame.get("name", "")
        for column in columns:
            if column not in frame.columns:
                frame[column] = ""
        frame["prospect_season"] = pd.to_numeric(frame["prospect_season"], errors="coerce")
        frame["player_id_key"] = frame["player_id"].map(_key)
        frame["name_key"] = frame["athlete_name"].map(_player_name_key)
        frame["position"] = frame["position"].fillna("").astype(str).str.upper().str.strip()
        return frame[columns + ["player_id_key", "name_key"]].copy()

    def _apply_boarded_filter(self, frame: pd.DataFrame, season: int) -> pd.DataFrame:
        """Mark rows included in the editable allowlist without changing model values."""
        out = frame.copy()
        out["is_boarded"] = False
        if out.empty:
            return out
        allowlist = self._load_boarded_players()
        if allowlist.empty:
            return out
        allowlist = allowlist[
            allowlist["prospect_season"].isna() | allowlist["prospect_season"].eq(season)
        ]
        if allowlist.empty:
            return out
        out["player_id_key"] = out["player_id"].map(_key)
        out["name_key"] = out["athlete_name"].map(_player_name_key)
        out["position_key"] = out.get("final_position", out.get("position", "")).astype(str).str.upper().str.strip()
        id_keys = set(allowlist.loc[allowlist["player_id_key"].ne(""), "player_id_key"])
        wildcard_names = set(allowlist.loc[
            allowlist["name_key"].ne("") & allowlist["position"].eq(""), "name_key"
        ])
        positioned = allowlist[
            allowlist["name_key"].ne("") & allowlist["position"].ne("")
        ]
        positioned_names = set(zip(positioned["name_key"], positioned["position"]))
        out["is_boarded"] = out["player_id_key"].isin(id_keys) | out["name_key"].isin(wildcard_names)
        if positioned_names:
            positioned_mask = pd.Series(
                [
                    (name, position) in positioned_names
                    for name, position in zip(out["name_key"], out["position_key"])
                ],
                index=out.index,
            )
            out["is_boarded"] = out["is_boarded"] | positioned_mask
        return out.drop(columns=["name_key", "position_key"], errors="ignore")

    def _attach_schools(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame["school"] = frame["team_id"].map(lambda value: self.team_names.get(_key(value), "Unknown school"))
        return frame

    @staticmethod
    def _production_column(position: str) -> str:
        return {
            "QB": "pass_yards",
            "RB": "rush_yards",
            "WR": "receiving_yards",
            "TE": "receiving_yards",
        }.get(position, "receiving_yards")

    def _school_context(self, season: int | None = None) -> pd.DataFrame:
        frame = self.players.copy()
        if season is not None:
            frame = frame[frame["season"] <= season]
        frame = frame.sort_values(["player_id_key", "season"])
        latest = frame.groupby("player_id_key", as_index=False).tail(1)
        return latest[["player_id_key", "team_id", "school", "position", "athlete_name"]].drop_duplicates("player_id_key")

    def _context_for_ids(self, ids: set[str], season: int | None = None) -> pd.DataFrame:
        context = self._school_context(season)
        return context[context["player_id_key"].isin(ids)]

    def _attach_context(self, frame: pd.DataFrame, season: int | None = None) -> pd.DataFrame:
        if frame.empty:
            return frame.copy()
        context = self._school_context(season)
        out = frame.copy()
        if "player_id_key" not in out:
            out["player_id_key"] = out["player_id"].map(_key)
        out = out.drop(columns=[c for c in ["team_id", "school"] if c in out.columns], errors="ignore")
        return out.merge(context[["player_id_key", "team_id", "school"]], on="player_id_key", how="left")

    def _prospect_row(self, row: pd.Series, season: int, rank: int | None = None) -> dict[str, Any]:
        position = str(row.get("final_position") or row.get("position") or "")
        grade = row.get("fantasy_grade_active", row.get("fantasy_grade_absolute"))
        disagreement = row.get("prediction_disagreement_3yr")
        projection = row.get("post_draft_board_score_3yr", row.get("primary_board_score_3yr"))
        if projection is None or pd.isna(projection):
            projection = row.get(
                "predicted_post_draft_3yr",
                row.get("predicted_hgb_hurdle_3yr", row.get("predicted_blend_hurdle_3yr")),
            )
        if rank is None or pd.isna(rank):
            rank = row.get("board_rank")
        birthday = row.get("date_of_birth")
        birthday_fields = {}
        if birthday is not None and not pd.isna(birthday):
            birthday_fields = {
                "date_of_birth": birthday,
                "birthday_source": row.get("birthday_source"),
            }
        return _clean_record({
            "player_id": row.get("player_id"),
            "athlete_name": row.get("athlete_name"),
            "school": row.get("school") or "Unknown school",
            "headshot_url": row.get("headshot_url"),
            "headshot_alt": row.get("headshot_alt") or row.get("athlete_name"),
            "team_id": row.get("team_id"),
            "position": position,
            "class_season": row.get("class_season") or season,
            "final_season": row.get("final_season") or season,
            "snapshot_season": row.get("season", row.get("final_season")),
            "snapshot_label": row.get("snapshot_label"),
            "college_year": row.get("college_year"),
            "model_stage": row.get("model_stage"),
            "roster_experience_years": row.get("roster_experience_years"),
            "experience_gap": row.get("experience_gap"),
            "is_snapshot_model": row.get("is_snapshot_model", False),
            "board_rank": rank,
            "active_rank": row.get("active_rank"),
            "rank_scope": row.get("rank_scope"),
            "combined_board_score": row.get("combined_board_score"),
            "combined_rank_driver": row.get("combined_rank_driver"),
            "positional_dominance_score": row.get("positional_dominance_score"),
            "is_boarded": row.get("is_boarded", False),
            "board_tier": row.get("board_tier") or "Watch",
            "board_eligible": row.get("board_eligible"),
            "fantasy_grade_absolute": row.get("fantasy_grade_absolute", grade),
            "fantasy_grade_cohort": row.get("fantasy_grade_cohort"),
            "fantasy_grade_combined": row.get("fantasy_grade_combined"),
            "fantasy_grade_active": grade,
            "fantasy_grade_risk_adjusted": row.get("fantasy_grade_risk_adjusted", row.get("fantasy_grade_absolute")),
            "fantasy_grade_confidence_adjusted": row.get("fantasy_grade_confidence_adjusted"),
            "grade_reference": row.get("grade_reference"),
            "fantasy_grade_outcome_reference": row.get("fantasy_grade_outcome_reference"),
            "fantasy_grade_ceiling": row.get("fantasy_grade_ceiling"),
            "rolling_raw_score_3yr": row.get("rolling_raw_score_3yr"),
            "predicted_snapshot_conditional_ppg_3yr": row.get("predicted_snapshot_conditional_ppg_3yr"),
            "predicted_snapshot_expected_ppg_3yr": row.get("predicted_snapshot_expected_ppg_3yr"),
            "predicted_snapshot_conditional_games_3yr": row.get("predicted_snapshot_conditional_games_3yr"),
            "predicted_snapshot_expected_3yr": row.get("predicted_snapshot_expected_3yr"),
            "predicted_snapshot_draft_adjusted_3yr": row.get("predicted_snapshot_draft_adjusted_3yr"),
            "predicted_snapshot_ceiling_ppg_3yr": row.get("predicted_snapshot_ceiling_ppg_3yr"),
            "predicted_snapshot_ceiling_3yr": row.get("predicted_snapshot_ceiling_3yr"),
            "confidence_factor": row.get("confidence_factor"),
            "probability_hgb_drafted": row.get("probability_hgb_drafted"),
            "draftability_score": row.get("draftability_score"),
            "draftability_sample_confidence": row.get("draftability_sample_confidence"),
            "draftability_status": row.get("draftability_status"),
            "draftability_sample_games_min": row.get("draftability_sample_games_min"),
            "stage_shrinkage_weight": row.get("stage_shrinkage_weight"),
            "stage_observed_rows": row.get("stage_observed_rows"),
            "experience_gap_shrinkage_weight": row.get("experience_gap_shrinkage_weight"),
            "experience_gap_reference_rows": row.get("experience_gap_reference_rows"),
            "annual_weight_y1": row.get("annual_weight_y1"),
            "annual_weight_y2": row.get("annual_weight_y2"),
            "annual_weight_y3": row.get("annual_weight_y3"),
            "probability_hgb_hurdle_entry_3yr": row.get("probability_hgb_hurdle_entry_3yr"),
            "probability_hgb_starter_y3": row.get("probability_hgb_starter_y3"),
            "probability_hgb_starter_if_entry_y3": row.get("probability_hgb_starter_if_entry_y3"),
            "probability_hgb_elite_y3": row.get("probability_hgb_elite_y3"),
            "probability_hgb_elite_if_entry_y3": row.get("probability_hgb_elite_if_entry_y3"),
            "probability_hgb_direct_useful_y3": row.get("probability_hgb_direct_useful_y3"),
            "starter_ppg_threshold": row.get("starter_ppg_threshold"),
            "elite_ppg_threshold": row.get("elite_ppg_threshold"),
            "starter_model_fallback": row.get("starter_model_fallback"),
            "probability_hgb_useful_y3": row.get("probability_hgb_useful_y3"),
            "stage_model_fallback": row.get("stage_model_fallback"),
            "height_in": row.get("height_in"),
            "weight_lbs": row.get("weight_lbs"),
            "age_at_snapshot": row.get("age_at_snapshot"),
            "age_minus_22": row.get("age_minus_22"),
            **birthday_fields,
            "team_pass_rate": row.get("team_pass_rate"),
            "team_opportunity_per_game": row.get("team_opportunity_per_game"),
            "team_fpi": row.get("team_fpi"),
            "team_epa_offense": row.get("team_epa_offense"),
            "team_epa_defense": row.get("team_epa_defense"),
            "team_fpi_missing": row.get("team_fpi_missing"),
            "current_team_count": row.get("current_team_count"),
            "current_transfer_flag": row.get("current_transfer_flag"),
            "career_transfer_seasons": row.get("career_transfer_seasons"),
            "current_games": row.get("current_games"),
            "current_opportunity": row.get("current_opportunity"),
            "current_opportunity_per_game": row.get("current_opportunity_per_game"),
            "current_fp_per_game": row.get("current_fp_per_game"),
            "career_fp_per_game": row.get("career_fp_per_game"),
            "pass_attempts": row.get("pass_attempts"),
            "pass_play_count": row.get("pass_play_count"),
            "pass_explosive_count": row.get("pass_explosive_count"),
            "pass_yards": row.get("pass_yards"),
            "pass_touchdowns": row.get("pass_touchdowns"),
            "rush_attempts": row.get("rush_attempts"),
            "rush_play_count": row.get("rush_play_count"),
            "rush_explosive_count": row.get("rush_explosive_count"),
            "rush_yards": row.get("rush_yards"),
            "rush_touchdowns": row.get("rush_touchdowns"),
            "targets": row.get("targets"),
            "target_play_count": row.get("target_play_count"),
            "reception_explosive_count": row.get("reception_explosive_count"),
            "receptions": row.get("receptions"),
            "receiving_yards": row.get("receiving_yards"),
            "receiving_touchdowns": row.get("receiving_touchdowns"),
            "current_fp_share": row.get("current_fp_share"),
            "career_fp_share": row.get("career_fp_share"),
            "current_team_opportunity_share": row.get("current_team_opportunity_share"),
            "career_team_opportunity_share": row.get("career_team_opportunity_share"),
            "current_pass_yard_share": row.get("current_pass_yard_share"),
            "current_rush_yard_share": row.get("current_rush_yard_share"),
            "current_receiving_yard_share": row.get("current_receiving_yard_share"),
            "share_trend": row.get("share_trend"),
            "current_adj_epa_per_opportunity": row.get("current_adj_epa_per_opportunity"),
            "career_adj_epa_per_opportunity": row.get("career_adj_epa_per_opportunity"),
            "current_yards_per_attempt": row.get("current_yards_per_attempt"),
            "current_yards_per_carry": row.get("current_yards_per_carry"),
            "current_yards_per_target": row.get("current_yards_per_target"),
            "current_yards_per_opportunity": row.get("current_yards_per_opportunity"),
            "current_completion_rate": row.get("current_completion_rate"),
            "current_catch_rate": row.get("current_catch_rate"),
            "current_pass_epa_per_play": row.get("current_pass_epa_per_play"),
            "current_rush_epa_per_play": row.get("current_rush_epa_per_play"),
            "current_receiving_epa_per_play": row.get("current_receiving_epa_per_play"),
            "current_position_epa_per_play": row.get("current_position_epa_per_play"),
            "current_explosive_plays": row.get("current_explosive_plays"),
            "current_explosive_denominator": row.get("current_explosive_denominator"),
            "current_explosive_rate": row.get("current_explosive_rate"),
            "team_pass_rate": row.get("team_pass_rate"),
            "team_opportunity_per_game": row.get("team_opportunity_per_game"),
            "opponent_fpi_current": row.get("opponent_fpi_current"),
            "opponent_def_efficiency_current": row.get("opponent_def_efficiency_current"),
            "recruiting_composite": row.get("recruiting_composite"),
            "recruiting_stars": row.get("recruiting_stars"),
            "recruiting_national_rank": row.get("recruiting_national_rank"),
            "recruiting_missing": row.get("recruiting_missing"),
            "primary_board_model": row.get("primary_board_model"),
            "primary_board_score_3yr": projection,
            "board_signal": row.get("board_signal"),
            "uncertainty_band": row.get("uncertainty_band"),
            "predicted_hgb_hurdle_3yr": row.get("predicted_hgb_hurdle_3yr"),
            "predicted_hgb_hurdle_y1": row.get("predicted_hgb_hurdle_y1"),
            "predicted_hgb_hurdle_y2": row.get("predicted_hgb_hurdle_y2"),
            "predicted_hgb_hurdle_y3": row.get("predicted_hgb_hurdle_y3"),
            "predicted_hgb_active_y1": row.get("predicted_hgb_active_y1"),
            "predicted_hgb_active_y2": row.get("predicted_hgb_active_y2"),
            "predicted_hgb_active_y3": row.get("predicted_hgb_active_y3"),
            "predicted_hgb_active_3yr": row.get("predicted_hgb_active_3yr"),
            "predicted_profile_adjusted_3yr": row.get("predicted_profile_adjusted_3yr"),
            "predicted_profile_adjusted_hurdle_y1": row.get("predicted_profile_adjusted_hurdle_y1"),
            "predicted_profile_adjusted_hurdle_y2": row.get("predicted_profile_adjusted_hurdle_y2"),
            "predicted_profile_adjusted_hurdle_y3": row.get("predicted_profile_adjusted_hurdle_y3"),
            "risk_adjusted_score_3yr": row.get("risk_adjusted_score_3yr", row.get("predicted_calibrated_hurdle_3yr")),
            "probability_profile_adjusted_entry_y1": row.get("probability_profile_adjusted_entry_y1"),
            "profile_entry_prior_weight": row.get("profile_entry_prior_weight"),
            "profile_entry_adjustment_factor": row.get("profile_entry_adjustment_factor"),
            "fantasy_grade_profile_adjusted": row.get("fantasy_grade_profile_adjusted"),
            "probability_hgb_drafted": row.get("probability_hgb_drafted"),
            "probability_draft_blend_entry_y1": row.get("probability_draft_blend_entry_y1"),
            "probability_draft_adjusted_entry_y1": row.get("probability_draft_adjusted_entry_y1"),
            "draftability_prior_weight": row.get("draftability_prior_weight"),
            "draftability_combination": row.get("draftability_combination"),
            "draftability_adjustment_factor": row.get("draftability_adjustment_factor"),
            "predicted_draft_adjusted_3yr": row.get("predicted_draft_adjusted_3yr"),
            "predicted_draft_adjusted_hurdle_y1": row.get("predicted_draft_adjusted_hurdle_y1"),
            "predicted_draft_adjusted_hurdle_y2": row.get("predicted_draft_adjusted_hurdle_y2"),
            "predicted_draft_adjusted_hurdle_y3": row.get("predicted_draft_adjusted_hurdle_y3"),
            "fantasy_grade_draft_adjusted": row.get("fantasy_grade_draft_adjusted"),
            "draft_year": row.get("draft_year"),
            "draft_round": row.get("draft_round"),
            "draft_pick": row.get("draft_pick"),
            "draft_capital_score": row.get("draft_capital_score"),
            "post_draft_status": row.get("post_draft_status"),
            "post_draft_available": row.get("post_draft_available"),
            "probability_post_draft_entry_y1": row.get("probability_post_draft_entry_y1"),
            "probability_post_draft_useful_y3": row.get("probability_post_draft_useful_y3"),
            "predicted_post_draft_raw_y1": row.get("predicted_post_draft_raw_y1"),
            "predicted_post_draft_raw_y2": row.get("predicted_post_draft_raw_y2"),
            "predicted_post_draft_raw_y3": row.get("predicted_post_draft_raw_y3"),
            "predicted_post_draft_y1": row.get("predicted_post_draft_y1"),
            "predicted_post_draft_y2": row.get("predicted_post_draft_y2"),
            "predicted_post_draft_y3": row.get("predicted_post_draft_y3"),
            "predicted_post_draft_3yr": row.get("predicted_post_draft_3yr"),
            "post_draft_multiplier": row.get("post_draft_multiplier"),
            "fantasy_grade_post_draft": row.get("fantasy_grade_post_draft"),
            "post_draft_rank": row.get("post_draft_rank"),
            "predicted_calibrated_hurdle_3yr_unbounded": row.get("predicted_calibrated_hurdle_3yr_unbounded"),
            "calibration_extrapolation_ratio": row.get("calibration_extrapolation_ratio"),
            "calibration_bound_flag": row.get("calibration_bound_flag"),
            "predicted_hgb_ceiling_y1": row.get("predicted_hgb_ceiling_y1"),
            "predicted_hgb_ceiling_y2": row.get("predicted_hgb_ceiling_y2"),
            "predicted_hgb_ceiling_y3": row.get("predicted_hgb_ceiling_y3"),
            "predicted_blend_hurdle_3yr": row.get("predicted_blend_hurdle_3yr"),
            "predicted_confidence_adjusted_3yr": row.get("predicted_confidence_adjusted_3yr"),
            "confidence_penalty": row.get("confidence_penalty"),
            "predicted_calibrated_hurdle_3yr": row.get("predicted_calibrated_hurdle_3yr"),
            "prediction_disagreement_3yr": disagreement,
            "prediction_disagreement_pct": row.get("prediction_disagreement_pct"),
            "probability_hgb_hurdle_entry_y1": row.get("probability_hgb_hurdle_entry_y1"),
            "probability_hgb_hurdle_entry_y2": row.get("probability_hgb_hurdle_entry_y2"),
            "probability_hgb_hurdle_entry_y3": row.get("probability_hgb_hurdle_entry_y3"),
            "probability_hgb_hurdle_useful_y1": row.get("probability_hgb_hurdle_useful_y1"),
            "probability_hgb_hurdle_useful_y2": row.get("probability_hgb_hurdle_useful_y2"),
            "probability_hgb_hurdle_useful_y3": row.get("probability_hgb_hurdle_useful_y3"),
            "probability_hgb_useful_if_active_y1": row.get("probability_hgb_useful_if_active_y1"),
            "probability_hgb_useful_if_active_y2": row.get("probability_hgb_useful_if_active_y2"),
            "probability_hgb_useful_if_active_y3": row.get("probability_hgb_useful_if_active_y3"),
            "probability_blend_hurdle_entry_y1": row.get("probability_blend_hurdle_entry_y1"),
            "probability_blend_hurdle_useful_y1": row.get("probability_blend_hurdle_useful_y1"),
            "college_seasons": row.get("college_seasons"),
            "first_college_season": row.get("first_college_season"),
            "experience_display_value": row.get("experience_display_value"),
            "experience_years": row.get("experience_years"),
            "draft_eligibility_source": row.get("draft_eligibility_source"),
            "role_archetype": row.get("role_archetype"),
            "role_ood_flag": row.get("role_ood_flag"),
            "profile_cluster": row.get("profile_cluster"),
            "profile_min_distance": row.get("profile_min_distance"),
            "profile_support_n": row.get("profile_support_n"),
            "profile_outcome_n": row.get("profile_outcome_n"),
            "profile_3yr_mean": row.get("profile_3yr_mean"),
            "profile_nfl_entry_y1": row.get("profile_nfl_entry_y1"),
            "profile_useful_y3": row.get("profile_useful_y3"),
            "profile_prior_entry_y1": row.get("profile_prior_entry_y1"),
            "profile_prior_useful_y3": row.get("profile_prior_useful_y3"),
            "profile_prior_3yr_mean": row.get("profile_prior_3yr_mean"),
            "profile_prior_support_n": row.get("profile_prior_support_n"),
            "final_pass_yard_share": row.get("final_pass_yard_share"),
            "final_pass_touchdown_share": row.get("final_pass_touchdown_share"),
            "final_rush_touchdown_share": row.get("final_rush_touchdown_share"),
            "final_receiving_touchdown_share": row.get("final_receiving_touchdown_share"),
            "final_team_pass_yards": row.get("final_team_pass_yards"),
            "final_team_pass_touchdowns": row.get("final_team_pass_touchdowns"),
            "final_team_rush_yards": row.get("final_team_rush_yards"),
            "final_team_rush_touchdowns": row.get("final_team_rush_touchdowns"),
            "final_team_receiving_yards": row.get("final_team_receiving_yards"),
            "final_team_receiving_touchdowns": row.get("final_team_receiving_touchdowns"),
            "career_pass_yard_share": row.get("career_pass_yard_share"),
            "career_receiving_yard_share": row.get("career_receiving_yard_share"),
            "last_two_pass_yard_share": row.get("last_two_pass_yard_share"),
            "last_two_receiving_yard_share": row.get("last_two_receiving_yard_share"),
            "final_pass_yard_share_change": row.get("final_pass_yard_share_change"),
            "final_receiving_yard_share_change": row.get("final_receiving_yard_share_change"),
            "profile_ood_flag": row.get("profile_ood_flag"),
            "shallow_history_flag": row.get("shallow_history_flag"),
            "has_nfl_identity": row.get("has_nfl_identity"),
            "height_in": row.get("height_in"),
            "weight_lbs": row.get("weight_lbs"),
            "age_at_final": row.get("age_at_final"),
            "model_age_at_final": row.get("model_age_at_final", row.get("age_at_final")),
            "age_at_final_imputed_flag": row.get("age_at_final_imputed_flag"),
            "first_college_age_est": row.get("first_college_age_est"),
            "peak_college_age_est": row.get("peak_college_age_est"),
            "early_college_fp_per_game": row.get("early_college_fp_per_game"),
            "college_fp_rate_slope": row.get("college_fp_rate_slope"),
            "age_minus_22": row.get("age_minus_22"),
            "age_adjusted_early_fp_rate": row.get("age_adjusted_early_fp_rate"),
            "age_adjusted_final_fp_rate": row.get("age_adjusted_final_fp_rate"),
            "age_adjusted_peak_fp_rate": row.get("age_adjusted_peak_fp_rate"),
            "age_adjusted_last_two_fp_rate": row.get("age_adjusted_last_two_fp_rate"),
        })

    def _artifact(self, season: int, model_mode: str = "pre_draft") -> dict[str, Any]:
        model = self.model.get(season, {})
        requested = model_mode if model_mode in {"pre_draft", "post_draft"} else "pre_draft"
        post_available = bool(model.get("post_draft_available"))
        use_post = requested == "post_draft" and post_available
        return {
            "board": model.get("post_board" if use_post else "board", pd.DataFrame()),
            "predictions": model.get("post_predictions" if use_post else "predictions", pd.DataFrame()),
            "targets": model.get("targets", pd.DataFrame()),
            "metrics": model.get("post_metrics" if use_post else "metrics", {}),
            "requested_mode": requested,
            "effective_mode": "post_draft" if use_post else "pre_draft",
            "post_draft_available": post_available,
        }

    def model_summary(self, season: int, model_mode: str = "pre_draft") -> dict[str, Any]:
        artifact = self._artifact(season, model_mode)
        board = artifact["board"]
        metrics = artifact["metrics"]
        by_position = board["final_position"].value_counts().to_dict() if not board.empty and "final_position" in board else {}
        by_tier = board["board_tier"].value_counts().to_dict() if not board.empty and "board_tier" in board else {}
        by_signal = board["board_signal"].value_counts().to_dict() if not board.empty and "board_signal" in board else {}
        by_uncertainty = board["uncertainty_band"].value_counts().to_dict() if not board.empty and "uncertainty_band" in board else {}
        active_grade = pd.to_numeric(board.get("fantasy_grade_active"), errors="coerce") if "fantasy_grade_active" in board else pd.Series(dtype=float)
        risk_score = pd.to_numeric(board.get("risk_adjusted_score_3yr"), errors="coerce") if "risk_adjusted_score_3yr" in board else pd.Series(dtype=float)
        active_score = pd.to_numeric(board.get("conditional_active_score_3yr"), errors="coerce") if "conditional_active_score_3yr" in board else pd.Series(dtype=float)
        entry_column = "probability_post_draft_entry_y1" if artifact["effective_mode"] == "post_draft" and "probability_post_draft_entry_y1" in board else "probability_draft_adjusted_entry_y1" if "probability_draft_adjusted_entry_y1" in board else "probability_profile_adjusted_entry_y1"
        entry = pd.to_numeric(board.get(entry_column), errors="coerce") if entry_column in board else pd.Series(dtype=float)
        ceiling_grade = pd.to_numeric(board.get("fantasy_grade_ceiling"), errors="coerce") if "fantasy_grade_ceiling" in board else pd.Series(dtype=float)
        return _clean_record({
            "season": season,
            "model_mode_requested": artifact["requested_mode"],
            "model_mode_effective": artifact["effective_mode"],
            "model_mode_available": artifact["post_draft_available"],
            "model_version": metrics.get("model_version", "fantasy production model"),
            "primary_board_model": metrics.get("primary_board_model", "calibrated consensus"),
            "board_rows": len(board),
            "board_rows_by_position": by_position,
            "board_rows_by_tier": by_tier,
            "board_rows_by_signal": by_signal,
            "board_rows_by_uncertainty": by_uncertainty,
            "board_averages": {
                "active_grade": active_grade.mean() if not active_grade.empty else None,
                "risk_adjusted_score_3yr": risk_score.mean() if not risk_score.empty else None,
                "conditional_active_score_3yr": active_score.mean() if not active_score.empty else None,
                "entry_y1": entry.mean() if not entry.empty else None,
                "ceiling_grade": ceiling_grade.mean() if not ceiling_grade.empty else None,
            },
            "candidate_rows": metrics.get("candidate_rows"),
            "training_rows": metrics.get("training_rows"),
            "training_classes": metrics.get("training_classes", []),
            "absolute_grade_board_min": metrics.get("absolute_grade_board_min", metrics.get("board_grade_min")),
            "artifact_version": "v5-post-draft" if artifact["effective_mode"] == "post_draft" else self.model.get(season, {}).get("artifact_version", "v3.1"),
            "calibration": metrics.get("calibration", []),
        })

    def rolling_summary(self, season: int, snapshot_stage: str = "latest") -> dict[str, Any]:
        metrics = self.rolling_model.get("metrics", {})
        frame = self._rolling_predictions_for_view(season, snapshot_stage)
        by_position = frame["position"].value_counts().to_dict() if not frame.empty and "position" in frame else {}
        by_tier = frame["board_tier"].value_counts().to_dict() if not frame.empty and "board_tier" in frame else {}
        return _clean_record({
            "season": season,
            "model_mode_requested": "rolling",
            "model_mode_effective": "rolling",
            "model_mode_available": True,
            "model_version": metrics.get("model_version", "rolling snapshot model"),
            "primary_board_model": metrics.get("model_version", "rolling_snapshot_stage_specific_ppg_hurdle_v5_cohort_calibrated"),
            "board_rows": int(len(frame)),
            "board_rows_by_position": by_position,
            "board_rows_by_tier": by_tier,
            "candidate_rows": metrics.get("score_rows"),
            "training_rows": metrics.get("training_rows"),
            "artifact_version": "rolling-snapshot-v5-cohort-calibrated",
            "snapshot_stage": self._normalize_snapshot_stage(snapshot_stage),
            "backtest": metrics.get("backtest", []),
            "backtest_summary": metrics.get("backtest_summary", {}),
            "fallback_rate": metrics.get("fallback_rate"),
        })

    @staticmethod
    def _normalize_snapshot_stage(snapshot_stage: str) -> str:
        stage = str(snapshot_stage or "latest").lower()
        if stage == "latest":
            return stage
        stage_map = {"freshman": 1, "sophomore": 2, "junior": 3, "senior": 4}
        stage_value = stage_map.get(stage)
        if stage_value is None:
            try:
                stage_value = int(stage)
            except ValueError:
                return "latest"
        return str(stage_value) if stage_value > 0 else "latest"

    def _rolling_predictions_for_view(self, season: int, snapshot_stage: str = "latest") -> pd.DataFrame:
        if not self.rolling_model.get("available"):
            return pd.DataFrame()
        score_season = int(self.rolling_model.get("metrics", {}).get("score_season", 0) or 0)
        if season != score_season:
            return pd.DataFrame()
        frame = self.rolling_model["predictions"].copy()
        if frame.empty:
            return frame
        stage = self._normalize_snapshot_stage(snapshot_stage)
        if stage == "latest":
            frame = (
                frame.sort_values(["player_id", "season"])
                .groupby("player_id", as_index=False)
                .tail(1)
            )
        else:
            frame = frame[pd.to_numeric(frame["college_year"], errors="coerce").eq(int(stage))].copy()
        if "draftability_score" not in frame.columns and {"probability_hgb_drafted", "confidence_factor"}.issubset(frame.columns):
            draft_probability = pd.to_numeric(frame["probability_hgb_drafted"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
            sample_confidence = (
                pd.to_numeric(frame["draftability_sample_confidence"], errors="coerce")
                if "draftability_sample_confidence" in frame
                else pd.Series(np.nan, index=frame.index, dtype=float)
            )
            if sample_confidence.isna().all():
                # Legacy artifact fallback; refreshed rolling artifacts carry
                # the sample-only reliability explicitly.
                sample_confidence = pd.to_numeric(frame["confidence_factor"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
            frame["draftability_sample_confidence"] = sample_confidence.fillna(0.0).clip(0.0, 1.0)
            frame["draftability_score"] = (draft_probability * frame["draftability_sample_confidence"]).clip(0.0, 1.0)
            current_games = pd.to_numeric(frame.get("current_games", 0.0), errors="coerce").fillna(0.0)
            frame["draftability_status"] = np.select(
                [
                    current_games.lt(DRAFTABILITY_SAMPLE_GAMES),
                    frame["draftability_score"].ge(DRAFTABLE_SCORE_THRESHOLD),
                    frame["draftability_score"].ge(WATCH_SCORE_THRESHOLD),
                ],
                ["Developmental sample", "Draftable signal", "Watch / developing"],
                default="Low draftability signal",
            )
            frame["draftability_sample_games_min"] = DRAFTABILITY_SAMPLE_GAMES
        return frame.reset_index(drop=True)

    def _current_predictions(self, season: int, model_mode: str = "pre_draft") -> pd.DataFrame:
        predictions = self._artifact(season, model_mode)["predictions"].copy()
        if predictions.empty:
            return predictions
        if "prediction_set" in predictions.columns:
            current = predictions[predictions["prediction_set"].astype(str).str.lower().eq("current_class")]
            if not current.empty:
                predictions = current
        if "current_prospect_eligible" in predictions.columns:
            eligible = predictions[predictions["current_prospect_eligible"].map(_truthy)]
            if not eligible.empty:
                predictions = eligible
        return predictions

    def _sidecar_for_player(self, player_id: str, season: int, sidecar_name: str) -> dict[str, Any] | None:
        sidecar = getattr(self, f"{sidecar_name}_sidecar", {})
        if not sidecar.get("available"):
            return None
        cluster_prefix = f"{sidecar_name}_cluster"
        predictions = sidecar["predictions"]
        rows = predictions[predictions["player_id"].map(_key).eq(_key(player_id))].copy()
        if "class_season" in rows.columns:
            rows = rows[pd.to_numeric(rows["class_season"], errors="coerce").eq(int(season))]
        if rows.empty:
            return None
        row = rows.iloc[-1]
        cluster_id = pd.to_numeric(row.get(f"{cluster_prefix}_id"), errors="coerce")
        summary = sidecar["summary"]
        cluster_row = pd.DataFrame()
        if pd.notna(cluster_id) and "cluster_id" in summary.columns:
            cluster_row = summary[pd.to_numeric(summary["cluster_id"], errors="coerce").eq(float(cluster_id))]
        label_map = {}
        if {"cluster_id", "cluster_label"}.issubset(summary.columns):
            label_map = {
                int(value): _wr_style_label(label)
                for value, label in zip(summary["cluster_id"], summary["cluster_label"])
                if pd.notna(value)
            }
        probability_columns = [
            column for column in rows.columns
            if str(column).startswith(f"{cluster_prefix}_probability_")
        ]
        cluster_probabilities = []
        for column in sorted(
            probability_columns,
            key=lambda value: int(str(value).rsplit("_", 1)[-1]),
        ):
            probability_cluster_id = int(str(column).rsplit("_", 1)[-1])
            cluster_probabilities.append({
                "cluster_id": probability_cluster_id,
                "label": _wr_style_label(label_map.get(probability_cluster_id, f"{sidecar_name.upper()} profile {probability_cluster_id + 1}")),
                "probability": row.get(column),
            })
        historical_comps = []
        profiles = sidecar.get("profiles", pd.DataFrame())
        profile_features = [
            column for column in sidecar.get("metrics", {}).get("profile_features", [])
            if column in profiles.columns and column in rows.columns
        ]
        if not profiles.empty and profile_features:
            historical = profiles[
                profiles.get("projection_set", pd.Series("", index=profiles.index)).astype(str).eq("historical_fit")
            ].copy()
            if "profile_eligible" in historical.columns:
                eligible = historical[historical["profile_eligible"].map(_truthy)]
                if not eligible.empty:
                    historical = eligible
            if "nfl_entry_3yr" in historical.columns:
                entered_nfl = historical[historical["nfl_entry_3yr"].map(_truthy)]
                historical = entered_nfl
            if pd.notna(cluster_id) and f"{cluster_prefix}_id" in historical.columns:
                same_cluster = historical[pd.to_numeric(historical[f"{cluster_prefix}_id"], errors="coerce").eq(float(cluster_id))]
                if len(same_cluster) >= 5:
                    historical = same_cluster.copy()
            historical_matrix = historical[profile_features].apply(pd.to_numeric, errors="coerce")
            medians = historical_matrix.median()
            scales = historical_matrix.std().replace(0.0, np.nan).fillna(1.0)
            current_vector = pd.to_numeric(pd.Series({column: row.get(column) for column in profile_features}), errors="coerce")
            current_vector = current_vector.fillna(medians)
            distances = np.sqrt(((historical_matrix.fillna(medians) - current_vector) / scales).pow(2).mean(axis=1))
            comp_distance = f"{sidecar_name}_comp_distance"
            historical[comp_distance] = distances
            for _, comp in historical.sort_values(comp_distance).head(5).iterrows():
                historical_comps.append({
                    "player_id": comp.get("player_id"),
                    "athlete_name": comp.get("athlete_name"),
                    "class_season": comp.get("class_season"),
                    "cluster_label": _wr_style_label(comp.get(f"{cluster_prefix}_label")),
                    "similarity_distance": comp.get(comp_distance),
                    "future_3yr_ppr": comp.get("future_3yr_ppr"),
                    "future_3yr_ppg": comp.get("future_3yr_ppg"),
                    "outcome_label": "Fantasy starter-caliber" if _truthy(comp.get("useful_3yr")) else "Below fantasy starter caliber",
                })
        return _clean_record({
            **row.to_dict(),
            f"{cluster_prefix}_label": _wr_style_label(row.get(f"{cluster_prefix}_label")),
            "cluster_profile": (
                {
                    **cluster_row.iloc[0].to_dict(),
                    "cluster_label": _wr_style_label(cluster_row.iloc[0].get("cluster_label")),
                }
                if not cluster_row.empty else {}
            ),
            "cluster_probabilities": sorted(
                cluster_probabilities,
                key=lambda value: float(value["probability"] or 0.0),
                reverse=True,
            ),
            "historical_comps": historical_comps,
            "sidecar_metrics": sidecar.get("metrics", {}),
        })

    def _wr_sidecar_for_player(self, player_id: str, season: int) -> dict[str, Any] | None:
        return self._sidecar_for_player(player_id, season, "wr")

    def _rb_sidecar_for_player(self, player_id: str, season: int) -> dict[str, Any] | None:
        return self._sidecar_for_player(player_id, season, "rb")

    def _historical_nfl_comps(self, row: pd.Series, season: int, limit: int = 6) -> dict[str, Any]:
        """Return same-position historical snapshots whose NFL entry is observed.

        This is intentionally a profile comparison, not a second projection. It
        matches the current snapshot against completed historical snapshots and
        only keeps players with an observed three-year NFL entry outcome.
        """
        player_key = _key(row.get("player_id"))
        position = str(row.get("final_position") or row.get("position") or "").upper()
        stage_value = pd.to_numeric(row.get("college_year", row.get("model_stage")), errors="coerce")
        stage = int(stage_value) if pd.notna(stage_value) else None
        cache_key = (player_key, int(season), position, stage)
        if cache_key in self._historical_nfl_comp_cache:
            return self._historical_nfl_comp_cache[cache_key]

        empty = {"rows": [], "meta": {"eligible_rows": 0, "comparison_stage": stage, "feature_count": 0}}
        snapshots = self.rolling_model.get("snapshots", pd.DataFrame())
        if snapshots.empty or not position:
            self._historical_nfl_comp_cache[cache_key] = empty
            return empty

        history = snapshots.copy()
        history["_position"] = history.get("final_position", history.get("position", "")).astype(str).str.upper()
        history["_class_season"] = pd.to_numeric(history.get("class_season"), errors="coerce")
        history = history[
            history["_position"].eq(position)
            & history["_class_season"].lt(int(season))
            & history.get("future_3yr_complete", pd.Series(False, index=history.index)).map(_truthy)
            & history.get("nfl_entry_3yr", pd.Series(False, index=history.index)).map(_truthy)
        ].copy()
        if history.empty:
            self._historical_nfl_comp_cache[cache_key] = empty
            return empty

        same_stage = False
        if stage is not None and "college_year" in history:
            stage_history = history[pd.to_numeric(history["college_year"], errors="coerce").eq(stage)].copy()
            if len(stage_history) >= max(limit * 2, 12):
                history = stage_history
                same_stage = True

        shared_features = [
            "current_fp_per_game", "current_opportunity_per_game", "current_position_epa_per_play",
            "current_explosive_rate", "current_team_opportunity_share", "height_in", "weight_lbs",
        ]
        position_features = {
            "QB": ["current_pass_yard_share", "current_yards_per_attempt", "current_pass_epa_per_play"],
            "RB": ["current_rush_yard_share", "current_yards_per_carry", "current_rush_epa_per_play"],
            "WR": ["current_receiving_yard_share", "current_yards_per_target", "current_receiving_epa_per_play"],
            "TE": ["current_receiving_yard_share", "current_yards_per_target", "current_receiving_epa_per_play"],
        }
        features = [field for field in shared_features + position_features.get(position, []) if field in history.columns and field in row.index]
        target = pd.to_numeric(pd.Series({field: row.get(field) for field in features}), errors="coerce")
        features = [field for field in features if pd.notna(target.get(field))]
        if len(features) < 3:
            empty["meta"].update({"eligible_rows": int(len(history)), "comparison_stage": stage if same_stage else "all", "feature_count": len(features)})
            self._historical_nfl_comp_cache[cache_key] = empty
            return empty

        matrix = history[features].apply(pd.to_numeric, errors="coerce")
        medians = matrix.median()
        scales = matrix.std().replace(0.0, np.nan).fillna(1.0)
        normalized = (matrix.fillna(medians) - target[features].fillna(medians)) / scales
        history["_comp_distance"] = np.sqrt(normalized.pow(2).mean(axis=1))
        history = history.sort_values(["_comp_distance", "class_season"], ascending=[True, False])
        history = history.drop_duplicates("player_id_key", keep="first") if "player_id_key" in history else history.drop_duplicates("player_id", keep="first")

        rows: list[dict[str, Any]] = []
        for _, comp in history.head(limit).iterrows():
            comp_id = _key(comp.get("player_id"))
            comp_season = pd.to_numeric(comp.get("season"), errors="coerce")
            school_rows = self.players[self.players["player_id_key"].eq(comp_id)]
            if pd.notna(comp_season):
                season_rows = school_rows[school_rows["season"].eq(int(comp_season))]
                if not season_rows.empty:
                    school_rows = season_rows
            school = school_rows.iloc[-1].get("school") if not school_rows.empty else None
            rows.append(_clean_record({
                "player_id": comp.get("player_id"),
                "athlete_name": comp.get("athlete_name"),
                "school": school,
                "position": position,
                "class_season": comp.get("class_season"),
                "snapshot_season": comp.get("season"),
                "college_year": comp.get("college_year"),
                "similarity_distance": comp.get("_comp_distance"),
                "similarity_score": 1.0 / (1.0 + float(comp.get("_comp_distance") or 0.0)),
                "nfl_entry_3yr": True,
                "drafted": comp.get("drafted"),
                "draft_round": comp.get("draft_round"),
                "draft_pick": comp.get("draft_pick"),
                "rookie_season": comp.get("rookie_season"),
                "future_3yr_ppr": comp.get("future_3yr_ppr"),
                "future_3yr_ppg": comp.get("future_3yr_ppg"),
                "nfl_points_y1": comp.get("nfl_points_y1"),
                "nfl_points_y2": comp.get("nfl_points_y2"),
                "nfl_points_y3": comp.get("nfl_points_y3"),
            }))
        result = {
            "rows": rows,
            "meta": {
                "eligible_rows": int(len(history)),
                "comparison_stage": stage if same_stage else "all completed stages",
                "feature_count": len(features),
            },
        }
        self._historical_nfl_comp_cache[cache_key] = result
        return result

    @staticmethod
    def _assign_prediction_ranks(
        frame: pd.DataFrame,
        model_mode: str = "pre_draft",
        combined: bool = False,
    ) -> pd.DataFrame:
        """Give every eligible prediction a position rank, including watch-list rows.

        The generated board only writes ranks for players above its board cutoff.
        The full prediction artifact still has model scores for the remaining
        eligible players, so use those scores to provide a continuous rank when
        the user is viewing all eligible or boarded-only players.
        """
        out = frame.copy()
        if out.empty:
            return out
        position_values = out["final_position"] if "final_position" in out.columns else out.get("position", pd.Series("", index=out.index))
        position = position_values.astype(str).str.upper().str.strip()
        def numeric_column(name: str) -> pd.Series:
            if name not in out.columns:
                return pd.Series(np.nan, index=out.index, dtype=float)
            return pd.to_numeric(out[name], errors="coerce")

        if model_mode == "post_draft" and "post_draft_board_score_3yr" in out.columns:
            board_score = numeric_column("post_draft_board_score_3yr")
        else:
            board_score = numeric_column("primary_board_score_3yr")
        if board_score.isna().all():
            board_score = numeric_column("predicted_confidence_adjusted_3yr")
        active_score = numeric_column("predicted_hgb_active_3yr")
        if active_score.isna().all():
            active_score = numeric_column("fantasy_grade_active")
        snapshot_model = "is_snapshot_model" in out and out["is_snapshot_model"].map(_truthy).any()
        rolling_rank_score = None
        if snapshot_model and "draftability_score" in out.columns:
            # Use one rolling-model ranking driver in both the overall and
            # position-filtered views. Only the rank scope changes.
            draftability_score = numeric_column("draftability_score").clip(0.0, 1.0)
            value_grade = numeric_column("fantasy_grade_risk_adjusted")
            if value_grade.isna().all():
                value_grade = board_score.groupby(position).rank(method="average", pct=True).mul(100.0)
            value_grade = value_grade.fillna(50.0)
            # Give a true positional outlier a big-board bump. This is based
            # on the top player's log-value gap over the next player at the
            # same position, so Jeremiah-like separation is visible while a
            # raw QB/TE scoring scale does not dominate every position.
            log_value = np.log1p(board_score.clip(lower=0.0))
            dominance_order = pd.DataFrame({"position": position, "log_value": log_value}, index=out.index).sort_values(
                ["position", "log_value"], ascending=[True, False]
            )
            top_value = dominance_order.groupby("position")["log_value"].first()
            second_value = dominance_order.groupby("position")["log_value"].apply(
                lambda values: values.iloc[1] if len(values) > 1 else np.nan
            )
            top_gap = (top_value - second_value).fillna(0.0)
            position_gap = position.map(top_gap).fillna(0.0)
            position_rank = board_score.groupby(position).rank(method="first", ascending=False)
            dominance_score = pd.Series(
                np.where(
                    position_rank.eq(1),
                    100.0 * np.tanh(position_gap / np.log1p(0.50)),
                    0.0,
                ),
                index=out.index,
            ).clip(0.0, 100.0)
            out["positional_dominance_score"] = dominance_score
            rolling_rank_score = (
                draftability_score.mul(75.0)
                .add(value_grade.mul(0.15))
                .add(dominance_score.mul(0.10))
            )
            out["combined_board_score"] = rolling_rank_score
            out["combined_rank_driver"] = "sample-adjusted draftability + position-normalized value + positional outlier bonus"
        if combined:
            if rolling_rank_score is not None:
                out["board_rank"] = rolling_rank_score.rank(method="first", ascending=False)
                out["active_rank"] = active_score.rank(method="first", ascending=False)
                combined_grade = rolling_rank_score.rank(method="average", pct=True).mul(100.0)
            else:
                out["combined_board_score"] = board_score
                out["combined_rank_driver"] = "raw projected value"
                out["board_rank"] = board_score.rank(method="first", ascending=False)
                out["active_rank"] = active_score.rank(method="first", ascending=False)
                combined_grade = board_score.rank(method="average", pct=True).mul(100.0)
            out["fantasy_grade_combined"] = combined_grade.round(1)
            out["combined_board_grade"] = out["fantasy_grade_combined"]
            out["combined_board_tier"] = np.select(
                [combined_grade.ge(99.0), combined_grade.ge(90.0), combined_grade.ge(75.0)],
                ["Tier 1", "Tier 2", "Tier 3"],
                default="Monitor",
            )
            out["combined_board_signal"] = np.select(
                [out["combined_board_tier"].eq("Tier 1"), out["combined_board_tier"].eq("Tier 2"), out["combined_board_tier"].eq("Tier 3")],
                ["Strong combined signal", "Positive combined signal", "Developing / watch"],
                default="Monitor",
            )
            # Position-relative cohort tiers are useful in a position view but
            # misleading in an overall list. Make the combined list internally
            # consistent: rank, grade, tier, and signal all use the same pool.
            out["board_tier"] = out["combined_board_tier"]
            out["board_signal"] = out["combined_board_signal"]
            out["rank_scope"] = "combined eligible pool"
        else:
            rank_score = rolling_rank_score if rolling_rank_score is not None else board_score
            out["board_rank"] = rank_score.groupby(position).rank(method="first", ascending=False)
            out["active_rank"] = active_score.groupby(position).rank(method="first", ascending=False)
            out["rank_scope"] = "full eligible pool"
        return out

    @staticmethod
    def _dynasty_percentile(values: pd.Series) -> pd.Series:
        return values.rank(pct=True, method="average").mul(100.0)

    @staticmethod
    def _dynasty_format_scores(frame: pd.DataFrame) -> dict[str, pd.Series]:
        """Apply a transparent QB scarcity overlay for the league format."""
        raw = pd.to_numeric(frame["dynasty_value_points"], errors="coerce").fillna(0.0).clip(lower=0.0)
        positions = frame["position"].astype(str).str.upper()
        qb_values = raw.loc[positions.eq("QB")].sort_values(ascending=False)

        def replacement_value(rank: int) -> float:
            if qb_values.empty:
                return 0.0
            index = min(max(rank - 1, 0), len(qb_values) - 1)
            return float(qb_values.iloc[index])

        sf_replacement = replacement_value(DYNASTY_FORMATS["superflex"]["qb_replacement_rank"])
        one_qb_replacement = replacement_value(DYNASTY_FORMATS["1qb"]["qb_replacement_rank"])
        scarcity_weight = 0.35
        sf_excess = (raw - sf_replacement).clip(lower=0.0)
        one_qb_excess = (raw - one_qb_replacement).clip(lower=0.0)
        superflex = raw + np.where(positions.eq("QB"), scarcity_weight * sf_excess, 0.0)
        one_qb = raw - np.where(positions.eq("QB"), scarcity_weight * one_qb_excess, 0.0)
        return {
            "superflex": pd.Series(superflex, index=frame.index, dtype=float),
            "1qb": pd.Series(one_qb, index=frame.index, dtype=float).clip(lower=0.0),
        }

    @staticmethod
    def _nfl_roster_state(status: Any, description: Any) -> dict[str, Any]:
        """Translate weekly roster codes into dynasty-relevant availability states."""
        code = str(status or "").upper().strip()
        description_code = str(description or "").upper().strip()
        if code == "CUT":
            return {"state": "free_agent", "label": "free agent · cut", "value_factor": 0.50}
        if code == "RET":
            return {"state": "retired", "label": "retired", "value_factor": 0.05}
        if code == "TRD":
            return {"state": "traded", "label": "traded", "value_factor": 1.00}
        if code == "RES":
            return {"state": "reserve", "label": "reserve / injured", "value_factor": 0.90}
        if code == "INA":
            return {"state": "inactive", "label": "inactive", "value_factor": 0.90}
        if code == "DEV":
            return {"state": "developmental", "label": "developmental", "value_factor": 0.75}
        if code == "EXE":
            return {"state": "exempt", "label": "exempt", "value_factor": 0.80}
        if code in {"TRC", "TRT"}:
            return {"state": "transaction", "label": "transaction status", "value_factor": 0.85}
        return {
            "state": "active",
            "label": "active",
            "value_factor": 1.00,
            "status_description_abbr": description_code,
        }

    def _latest_nfl_roster_states(self, season: int) -> dict[str, dict[str, Any]]:
        if season in self._nfl_roster_state_cache:
            return self._nfl_roster_state_cache[season]
        path = NFL_WEEKLY_ROSTER_DIR / f"roster_weekly_{season}.parquet"
        if not path.exists():
            self._nfl_roster_state_cache[season] = {}
            return {}
        try:
            roster = pd.read_parquet(
                path,
                columns=[
                    "season", "week", "team", "position", "depth_chart_position",
                    "status", "status_description_abbr", "gsis_id", "full_name", "game_type",
                ],
            )
        except (FileNotFoundError, ValueError):
            self._nfl_roster_state_cache[season] = {}
            return {}
        roster = roster[
            pd.to_numeric(roster["season"], errors="coerce").eq(season)
            & roster["game_type"].astype(str).str.upper().eq("REG")
            & roster["position"].astype(str).str.upper().isin(DYNASTY_POSITIONS)
        ].copy()
        if roster.empty:
            self._nfl_roster_state_cache[season] = {}
            return {}
        roster["nfl_gsis_id_key"] = roster["gsis_id"].map(_key)
        roster["week"] = pd.to_numeric(roster["week"], errors="coerce").fillna(0)
        status_priority = {"ACT": 5, "INA": 4, "RES": 3, "DEV": 2, "EXE": 2, "TRC": 1, "TRT": 1, "TRD": 1, "CUT": 0, "RET": 0}
        roster["status_priority"] = roster["status"].map(status_priority).fillna(0)
        latest = (
            roster.sort_values(["nfl_gsis_id_key", "week", "status_priority"])
            .drop_duplicates("nfl_gsis_id_key", keep="last")
        )
        states: dict[str, dict[str, Any]] = {}
        for _, row in latest.iterrows():
            player_id = str(row.get("nfl_gsis_id_key") or "")
            if not player_id:
                continue
            state = self._nfl_roster_state(row.get("status"), row.get("status_description_abbr"))
            state.update({
                "status": str(row.get("status") or "").upper(),
                "status_description_abbr": str(row.get("status_description_abbr") or "").upper(),
                "team": str(row.get("team") or "").strip(),
                "position": str(row.get("position") or "").upper(),
                "depth_chart_position": str(row.get("depth_chart_position") or "").strip(),
                "week": int(row.get("week") or 0),
            })
            states[player_id] = state
        self._nfl_roster_state_cache[season] = states
        return states

    def _inactive_nfl_dynasty_frame(self, active_season: int) -> pd.DataFrame:
        """Project recent NFL players missing from the latest weekly roster.

        The live artifact is intentionally built from the latest roster file,
        which can omit injured, reserve, waived, or otherwise inactive players.
        The manager still needs those players as tradeable dynasty assets, so
        this fallback carries their recent game history through the same
        position-specific age curve and availability discount.
        """
        if active_season in self._inactive_nfl_cache:
            return self._inactive_nfl_cache[active_season].copy()
        seasons = self.nfl_season.copy()
        if seasons.empty:
            return pd.DataFrame()
        seasons["nfl_gsis_id_key"] = seasons["nfl_gsis_id"].map(_key)
        seasons["nfl_position"] = seasons["nfl_position"].astype(str).str.upper()
        seasons = seasons[seasons["nfl_position"].isin(DYNASTY_POSITIONS)].copy()
        seasons["nfl_season"] = pd.to_numeric(seasons["nfl_season"], errors="coerce")
        seasons["games_played_est"] = pd.to_numeric(seasons["games_played_est"], errors="coerce").fillna(0.0)
        seasons["fantasy_points_full_ppr"] = pd.to_numeric(seasons["fantasy_points_full_ppr"], errors="coerce").fillna(0.0)
        seasons = seasons[seasons["nfl_season"].notna()].copy()
        if seasons.empty:
            return pd.DataFrame()

        active_board = self.active_model.get("board", pd.DataFrame())
        active_ids = set(active_board.get("nfl_gsis_id", pd.Series(dtype=str)).map(_key))
        last_seen = seasons.groupby("nfl_gsis_id_key")["nfl_season"].max()
        candidate_ids = set(last_seen[last_seen.ge(active_season - 2)].index) - active_ids
        if not candidate_ids:
            return pd.DataFrame()
        roster_states = self._latest_nfl_roster_states(active_season)

        metrics = self.active_model.get("metrics", {})
        smoothing = metrics.get("smoothing", {}) if isinstance(metrics, dict) else {}
        replacement = smoothing.get("replacement_ppg", {"QB": 3.0, "RB": 1.5, "WR": 1.5, "TE": 1.0})
        likelihood_scales = smoothing.get("likelihood_scales", {})
        age_curves = metrics.get("age_curve", {}) if isinstance(metrics, dict) else {}
        value_weights = {1: 0.50, 2: 0.30, 3: 0.20}
        regular_season_games = 17.0
        availability_weight = float(smoothing.get("availability_weight_in_value", 0.25))
        prior_games_by_position = {"QB": 4.0, "RB": 4.0, "WR": 4.0, "TE": 5.0}

        def age_factor(position: str, age: float) -> float:
            curve = age_curves.get(position, {}) if isinstance(age_curves, dict) else {}
            if not curve:
                return 1.0
            ages = np.asarray(sorted(float(value) for value in curve), dtype=float)
            values = np.asarray([float(curve[str(int(value))] if str(int(value)) in curve else curve[int(value)]) for value in ages], dtype=float)
            return float(np.clip(np.interp(age, ages, values), 0.15, 1.05))

        linkage = self.linkage.copy()
        linkage["nfl_gsis_id_key"] = linkage["nfl_gsis_id"].map(_key)
        linkage = linkage.drop_duplicates("nfl_gsis_id_key")
        rows: list[dict[str, Any]] = []
        for player_id in sorted(candidate_ids):
            history = seasons[seasons["nfl_gsis_id_key"].eq(player_id)].sort_values("nfl_season")
            if history.empty:
                continue
            current_trend = self.weekly_trends_by_player.get(player_id, {})
            trend_season = pd.to_numeric(current_trend.get("season"), errors="coerce")
            current_season_override: dict[str, Any] | None = None
            if pd.notna(trend_season) and int(trend_season) == active_season and not history["nfl_season"].eq(active_season).any():
                prior_latest = history.iloc[-1]
                current_season_override = {
                    "nfl_gsis_id": player_id,
                    "nfl_gsis_id_key": player_id,
                    "nfl_season": active_season,
                    "nfl_roster_seen": True,
                    "games_played_est": float(current_trend.get("season_games") or 0.0),
                    "fantasy_points_full_ppr": float(current_trend.get("season_ppr") or 0.0),
                    "nfl_teams": current_trend.get("team"),
                    "nfl_position": current_trend.get("position"),
                    "nfl_display_name": current_trend.get("athlete_name"),
                    "rookie_season": prior_latest.get("rookie_season"),
                    "draft_year": prior_latest.get("draft_year"),
                    "draft_round": prior_latest.get("draft_round"),
                    "draft_pick": prior_latest.get("draft_pick"),
                    "college_player_id": prior_latest.get("college_player_id"),
                }
            latest = history.iloc[-1].copy()
            if current_season_override:
                for key, value in current_season_override.items():
                    latest[key] = value
            position = str(latest.get("nfl_position") or "").upper()
            if position not in DYNASTY_POSITIONS:
                continue
            roster_state = roster_states.get(player_id, {
                "state": "not_on_roster",
                "label": "not on latest roster",
                "value_factor": 0.60,
                "status": "",
                "status_description_abbr": "",
                "team": "",
                "position": position,
                "depth_chart_position": "",
                "week": None,
            })
            rookie_season = pd.to_numeric(latest.get("rookie_season"), errors="coerce")
            if pd.isna(rookie_season):
                rookie_season = pd.to_numeric(latest.get("draft_year"), errors="coerce")
            current_age = 22.0 + max(active_season - float(rookie_season), 0.0) if pd.notna(rookie_season) else 26.0
            current_age = float(np.clip(current_age, 20.0, 40.0))

            season_rows = []
            projection_rows = [row for _, row in history.iterrows()]
            if current_season_override:
                projection_rows.append(pd.Series(current_season_override))
            for season_row in projection_rows:
                season = int(season_row["nfl_season"])
                games = max(float(season_row["games_played_est"]), 0.0)
                ppr = float(season_row["fantasy_points_full_ppr"])
                ppg = ppr / games if games else 0.0
                season_age = current_age - max(active_season - season, 0)
                adjusted = ppg / max(age_factor(position, season_age), 0.15)
                recency = 0.5 ** (max(active_season - season, 0) / 2.0)
                season_rows.append((games, adjusted, recency))
            weighted_games = sum(games * recency for games, _, recency in season_rows)
            weighted_rate = (
                sum(games * adjusted * recency for games, adjusted, recency in season_rows) / weighted_games
                if weighted_games else float(replacement.get(position, 1.5))
            )
            base_prior_games = prior_games_by_position[position]
            prior_games = base_prior_games * min(
                1.0,
                ADAPTIVE_NFL_PRIOR_HISTORY_CAP_GAMES / max(float(len(history)), 1.0),
            )
            talent_rate = max(
                (prior_games * float(replacement.get(position, 1.5)) + weighted_games * weighted_rate)
                / max(prior_games + weighted_games, 1.0),
                0.0,
            )
            likelihood_scale = float(likelihood_scales.get(position, 8.0))
            posterior_sd = likelihood_scale / np.sqrt(max(prior_games + weighted_games, 1.0))
            recent = history[history["nfl_season"].ge(active_season - 2)]
            recent_games = float(recent["games_played_est"].sum())
            if current_season_override:
                recent_games += float(current_season_override.get("games_played_est") or 0.0)
            availability_alpha = 2.0 + recent_games
            availability_beta = 2.0 + max(3.0 * regular_season_games - recent_games, 0.0)
            availability = availability_alpha / (availability_alpha + availability_beta)
            effective_availability = (1.0 - availability_weight) + availability_weight * availability
            future: dict[str, float] = {}
            for horizon in (1, 2, 3):
                projected_ppg = talent_rate * age_factor(position, current_age + horizon)
                future[f"predicted_y{horizon}"] = projected_ppg * regular_season_games * effective_availability
                future[f"predicted_y{horizon}_low"] = max(projected_ppg - 1.28 * posterior_sd, 0.0) * regular_season_games * effective_availability
                future[f"predicted_y{horizon}_high"] = (projected_ppg + 1.28 * posterior_sd) * regular_season_games * effective_availability
                future[f"predicted_y{horizon}_ppg"] = projected_ppg
                future[f"predicted_y{horizon}_ppg_low"] = max(projected_ppg - 1.28 * posterior_sd, 0.0)
                future[f"predicted_y{horizon}_ppg_high"] = projected_ppg + 1.28 * posterior_sd
            status_value_factor = float(roster_state.get("value_factor", 1.0))
            for horizon in (1, 2, 3):
                future[f"predicted_y{horizon}"] *= status_value_factor
                future[f"predicted_y{horizon}_low"] *= status_value_factor
                future[f"predicted_y{horizon}_high"] *= status_value_factor
            value = sum(value_weights[horizon] * future[f"predicted_y{horizon}"] for horizon in (1, 2, 3))
            last_season = int(latest["nfl_season"])
            latest_games = float(latest["games_played_est"])
            latest_ppr = float(latest["fantasy_points_full_ppr"])
            link = linkage[linkage["nfl_gsis_id_key"].eq(player_id)]
            college_id = link.iloc[0].get("college_player_id") if not link.empty else None
            rows.append({
                "asset_id": f"nfl:{player_id}",
                "nfl_gsis_id": player_id,
                "profile_id": _key(college_id),
                "asset_type": "nfl_player",
                "athlete_name": latest.get("nfl_display_name") or latest.get("athlete_name") or player_id,
                "position": position,
                "team": "FA" if roster_state.get("state") in {"free_agent", "retired", "not_on_roster"} else (roster_state.get("team") or latest.get("nfl_teams")),
                "class_season": active_season,
                "current_season": active_season,
                "experience_years": max(active_season - float(rookie_season), 0.0) if pd.notna(rookie_season) else None,
                "draft_round": latest.get("draft_round"),
                "draft_pick": latest.get("draft_pick"),
                "current_fantasy_points": latest_ppr,
                "current_age": current_age,
                "games_played": latest_games,
                "current_fantasy_points_per_game": latest_ppr / latest_games if latest_games else 0.0,
                "smoothed_age_adjusted_ppr_per_game": talent_rate,
                "posterior_effective_games": prior_games + weighted_games,
                "posterior_age_adjusted_ppr_sd": posterior_sd,
                "availability_posterior_sd": None,
                "sample_reliability": min(weighted_games / max(prior_games + weighted_games, 1.0), 0.90),
                "rate_value_points": sum(value_weights[horizon] * future[f"predicted_y{horizon}_ppg"] * regular_season_games for horizon in (1, 2, 3)),
                "availability_value_factor": effective_availability,
                "status_value_factor": status_value_factor,
                "availability_state": roster_state.get("state"),
                "roster_status": roster_state.get("status"),
                "roster_status_description": roster_state.get("status_description_abbr"),
                "roster_last_observed_week": roster_state.get("week"),
                "depth_chart_position": roster_state.get("depth_chart_position"),
                "availability_rate": availability,
                "live_confidence": min(1.0, weighted_games / max(prior_games + weighted_games, 1.0)),
                "age_curve_phase": "rising" if current_age < 25 else "declining" if current_age > 29 else "prime",
                "predicted_y1": future["predicted_y1"],
                "predicted_y2": future["predicted_y2"],
                "predicted_y3": future["predicted_y3"],
                "dynasty_value_points": value,
                "position_grade": None,
                "dynasty_tier": "Watch",
                "uncertainty_band": "High" if weighted_games >= 8 else "Very high",
                "ceiling_grade": None,
                "status": f"{roster_state.get('label', 'not on latest roster')} · last observed {last_season}",
                "source_model": "nfl_history_fallback",
                "last_observed_season": last_season,
                "active_now": False,
                **{key: future[key] for key in future if key.startswith("predicted_y")},
            })
        result = pd.DataFrame(rows)
        if not result.empty and not self.nfl_headshots.empty:
            nfl_map = self.nfl_headshots.set_index("nfl_gsis_id_key")
            keys = result["asset_id"].astype(str).str.replace(r"^nfl:", "", regex=True)
            result["headshot_url"] = keys.map(nfl_map["headshot_url"])
            result["headshot_alt"] = keys.map(nfl_map["headshot_alt"])
        result = self._attach_nfl_birthday_fields(result)
        self._inactive_nfl_cache[active_season] = result
        return result.copy()

    def _active_dynasty_frame(self) -> pd.DataFrame:
        if self._active_dynasty_cache is not None:
            return self._active_dynasty_cache.copy()
        board = self.active_model.get("board", pd.DataFrame()).copy()
        metrics = self.active_model.get("metrics", {})
        active_season = int(metrics.get("as_of_season", board["nfl_season"].max() if not board.empty else 2025))
        if board.empty:
            self._active_dynasty_cache = self._inactive_nfl_dynasty_frame(active_season)
            return self._active_dynasty_cache.copy()
        out = pd.DataFrame(index=board.index)
        out["asset_id"] = "nfl:" + board["nfl_gsis_id"].map(_key)
        out["nfl_gsis_id"] = board["nfl_gsis_id"]
        out["profile_id"] = board["college_player_id"].map(_key)
        out["asset_type"] = "nfl_player"
        out["athlete_name"] = board["athlete_name"]
        out["headshot_url"] = board.get("headshot_url")
        out["headshot_alt"] = board.get("headshot_alt")
        out["position"] = board["position"]
        out["team"] = board["nfl_teams"]
        out["class_season"] = board["nfl_season"]
        out["current_season"] = board["nfl_season"]
        out["experience_years"] = board["experience_years"]
        out["draft_round"] = board["draft_round"]
        out["draft_pick"] = board["draft_pick"]
        for source in (
            "draft_capital_prior_strength",
            "draft_prior_signal",
            "draft_prior_target_ppg",
            "draft_prior_games",
            "draft_prior_active",
            "pre_draft_board_rank",
            "pre_draft_position_rank",
            "pre_draft_grade",
            "pre_draft_prior_available",
        ):
            if source in board.columns:
                out[source] = board[source]
        out["current_fantasy_points"] = board["fantasy_points_full_ppr"]
        for source, target in (
            ("current_age", "current_age"),
            ("games_played_est", "games_played"),
            ("current_fantasy_points_per_game", "current_fantasy_points_per_game"),
            ("smoothed_age_adjusted_ppr_per_game", "smoothed_age_adjusted_ppr_per_game"),
            ("posterior_effective_games", "posterior_effective_games"),
            ("posterior_age_adjusted_ppr_sd", "posterior_age_adjusted_ppr_sd"),
            ("availability_posterior_sd", "availability_posterior_sd"),
            ("sample_reliability", "sample_reliability"),
            ("rate_value_points", "rate_value_points"),
            ("availability_value_factor", "availability_value_factor"),
            ("availability_rate", "availability_rate"),
            ("live_confidence", "live_confidence"),
            ("age_curve_phase", "age_curve_phase"),
        ):
            out[target] = board.get(source)
        out["predicted_y1"] = board["predicted_y1"]
        out["predicted_y2"] = board["predicted_y2"]
        out["predicted_y3"] = board["predicted_y3"]
        out["predicted_y1_ppg"] = board["projected_ppg_y1"]
        out["predicted_y2_ppg"] = board["projected_ppg_y2"]
        out["predicted_y3_ppg"] = board["projected_ppg_y3"]
        for horizon in (1, 2, 3):
            out[f"predicted_y{horizon}_low"] = board[f"predicted_y{horizon}_low"]
            out[f"predicted_y{horizon}_high"] = board[f"predicted_y{horizon}_high"]
            out[f"predicted_y{horizon}_ppg_low"] = board[f"projected_ppg_y{horizon}_low"]
            out[f"predicted_y{horizon}_ppg_high"] = board[f"projected_ppg_y{horizon}_high"]
        out["dynasty_value_points"] = board["dynasty_value_points"]
        out["position_grade"] = board["dynasty_grade"]
        out["dynasty_tier"] = board["dynasty_tier"]
        out["uncertainty_band"] = board["uncertainty_band"]
        out["ceiling_grade"] = np.nan
        out["status"] = board["roster_statuses"]
        out["source_model"] = board["source_model"]
        fallback = self._inactive_nfl_dynasty_frame(active_season)
        if not fallback.empty:
            out = pd.concat([
                out.reset_index(drop=True).dropna(axis=1, how="all"),
                fallback.dropna(axis=1, how="all"),
            ], ignore_index=True, sort=False)
        out = self._attach_nfl_birthday_fields(out)
        out["position"] = out["position"].astype(str).str.upper()
        out["position_grade"] = out.groupby("position")["dynasty_value_points"].rank(pct=True).mul(100.0)
        self._active_dynasty_cache = out.reset_index(drop=True)
        return self._active_dynasty_cache.copy()

    def _rolling_prospect_dynasty_available(self, season: int, model_mode: str) -> bool:
        if model_mode == "post_draft" or not self.rolling_model.get("available"):
            return False
        score_season = int(self.rolling_model.get("metrics", {}).get("score_season", 0) or 0)
        return int(season) == score_season

    def _attach_weekly_trends(self, frame: pd.DataFrame, window: int = 4) -> pd.DataFrame:
        """Attach descriptive current-season trend summaries to dynasty rows."""
        if frame.empty:
            return frame
        window = 8 if int(window) == 8 else 4
        records = []
        for _, row in frame.iterrows():
            asset_id = str(row.get("asset_id") or "")
            player_id = asset_id.split(":", 1)[1] if asset_id.startswith("nfl:") else ""
            trend = self.weekly_trends_by_player.get(_key(player_id), {})
            ppr_avg = trend.get(f"last{window}_ppr_avg")
            prior_ppr_avg = trend.get(f"prior{window}_ppr_avg")
            ppr_delta = trend.get(f"last{window}_ppr_delta")
            role_avg = trend.get(f"last{window}_role_avg")
            prior_role_avg = trend.get(f"prior{window}_role_avg")
            role_delta = trend.get(f"last{window}_role_delta")
            production_label = _weekly_trend_label(ppr_delta, prior_ppr_avg)
            role_label = _weekly_trend_label(role_delta, prior_role_avg)
            record = {
                "weekly_trend_available": bool(trend),
                "trend_window": window,
                "trend_season": trend.get("season"),
                "trend_latest_week": trend.get("latest_week"),
                "trend_last_observed_week": trend.get("last_observed_week"),
                "trend_games": trend.get(f"last{window}_games"),
                "trend_ppr_avg": ppr_avg,
                "trend_prior_ppr_avg": prior_ppr_avg,
                "trend_ppr_delta": ppr_delta,
                "trend_role_avg": role_avg,
                "trend_prior_role_avg": prior_role_avg,
                "trend_role_delta": role_delta,
                "trend_production_label": production_label,
                "trend_role_label": role_label,
                "trend_evaluation": _weekly_trend_evaluation(production_label, role_label),
                "trend_score": (_number(ppr_delta, 4) or 0.0) + 0.75 * (_number(role_delta, 4) or 0.0),
                "trend_season_ppr": trend.get("season_ppr"),
                "trend_season_ppg": trend.get("season_ppg"),
                "trend_current_week_ppr": trend.get("current_week_ppr"),
                "trend_weekly_sd": trend.get("weekly_ppr_sd"),
                "trend_weekly_floor": trend.get("weekly_floor_ppr"),
                "trend_weekly_ceiling": trend.get("weekly_ceiling_ppr"),
                "trend_double_digit_rate": trend.get("double_digit_rate"),
            }
            for candidate_window in (4, 8):
                record.update({
                    f"last{candidate_window}_ppr_avg": trend.get(f"last{candidate_window}_ppr_avg"),
                    f"prior{candidate_window}_ppr_avg": trend.get(f"prior{candidate_window}_ppr_avg"),
                    f"last{candidate_window}_ppr_delta": trend.get(f"last{candidate_window}_ppr_delta"),
                    f"last{candidate_window}_role_avg": trend.get(f"last{candidate_window}_role_avg"),
                    f"prior{candidate_window}_role_avg": trend.get(f"prior{candidate_window}_role_avg"),
                    f"last{candidate_window}_role_delta": trend.get(f"last{candidate_window}_role_delta"),
                })
            records.append(record)
        trend_frame = pd.DataFrame(records)
        return pd.concat([frame.reset_index(drop=True), trend_frame.reset_index(drop=True)], axis=1)

    def _weekly_trend_for_player(self, player_id: str) -> dict[str, Any] | None:
        trend = self.weekly_trends_by_player.get(_key(player_id))
        return trend.copy() if isinstance(trend, dict) else None

    def _prospect_dynasty_frame(self, season: int, model_mode: str, boarded_only: bool = False) -> pd.DataFrame:
        cache_key = (season, model_mode, bool(boarded_only))
        if cache_key in self._prospect_dynasty_cache:
            return self._prospect_dynasty_cache[cache_key].copy()
        artifact = self._artifact(season, model_mode)
        use_rolling = self._rolling_prospect_dynasty_available(season, model_mode)
        if use_rolling:
            predictions = self._rolling_predictions_for_view(season, "latest")
            # Keep the dynasty bridge on the same rolling prospect driver as
            # the Rookie Board. Previously this path used the raw three-year
            # production score while the Rookie Board used the combined
            # draftability + normalized value + positional dominance score,
            # which could move a player like CJ Carr from near the top of the
            # Rookie Board to the middle of the dynasty prospect list.
            predictions = self._assign_prediction_ranks(
                predictions,
                "pre_draft",
                combined=True,
            )
            # Keep the general dynasty universe stable while replacing the
            # prospect value source. Retain every legacy candidate, and add
            # only rolling rows that clear the model's explicit draftable
            # threshold. This lets high-confidence rolling names enter the
            # dynasty board without treating every snapshot row as a rookie
            # asset.
            legacy_candidates = self._current_predictions(season, model_mode)
            eligible_ids = set(legacy_candidates.get("player_id_key", pd.Series(dtype=str)).map(_key))
            rolling_draftability = pd.to_numeric(
                predictions.get(
                    "draftability_score",
                    pd.Series(np.nan, index=predictions.index),
                ),
                errors="coerce",
            )
            eligible_ids.update(
                predictions.loc[
                    rolling_draftability.ge(DRAFTABLE_SCORE_THRESHOLD),
                    "player_id_key",
                ].map(_key)
            )
            predictions = predictions[predictions["player_id_key"].isin(eligible_ids)].copy()
        else:
            predictions = self._current_predictions(season, model_mode)
        if predictions.empty:
            return pd.DataFrame()
        if boarded_only:
            # The dynasty board uses the curated 2027 Draft Likelies group.
            # Apply it before the bridge is calculated so non-likely prospects
            # cannot affect the combined rank distribution or public export.
            predictions = self._apply_boarded_filter(predictions, season)
            predictions = predictions[predictions["is_boarded"]].copy()
            if predictions.empty:
                return pd.DataFrame()
        predictions = predictions[predictions["final_position"].astype(str).str.upper().isin(DYNASTY_POSITIONS)].copy()
        predictions = self._attach_context(predictions, season)
        out = pd.DataFrame(index=predictions.index)
        out["asset_id"] = "prospect:" + predictions["player_id"].map(_key)
        out["player_id"] = predictions["player_id"]
        out["profile_id"] = predictions["player_id"].map(_key)
        out["asset_type"] = "prospect"
        out["headshot_url"] = predictions.get("headshot_url")
        out["headshot_alt"] = predictions.get("headshot_alt")
        out["is_boarded"] = predictions.get("is_boarded", False)
        out["athlete_name"] = predictions["athlete_name"]
        out["position"] = predictions["final_position"]
        out["team"] = predictions["school"]
        out["class_season"] = predictions["class_season"]
        out["current_season"] = predictions["class_season"]
        out["experience_years"] = predictions.get(
            "experience_years", predictions.get("roster_experience_years", 0.0)
        )
        out["rookie_board_rank"] = predictions.get("board_rank")
        out["rookie_board_score"] = predictions.get(
            "combined_board_score", predictions.get("primary_board_score_3yr")
        )
        out["rookie_board_rank_scope"] = predictions.get("rank_scope", "combined eligible pool")
        out["draft_round"] = predictions.get("draft_round")
        out["draft_pick"] = predictions.get("draft_pick")
        out["current_fantasy_points"] = 0.0
        if use_rolling:
            horizon_columns = [f"predicted_hgb_active_y{horizon}" for horizon in (1, 2, 3)]
            source_model = "rolling_snapshot_dynasty_bridge"
        elif artifact["effective_mode"] == "post_draft":
            horizon_columns = [f"predicted_post_draft_y{horizon}" for horizon in (1, 2, 3)]
            source_model = "post_draft_capital_overlay"
        else:
            horizon_columns = [f"predicted_draft_adjusted_hurdle_y{horizon}" for horizon in (1, 2, 3)]
            source_model = "pre_draft_v5_expected_value"
        for horizon, column in zip((1, 2, 3), horizon_columns):
            fallback = f"predicted_hgb_hurdle_y{horizon}"
            out[f"predicted_y{horizon}"] = pd.to_numeric(
                predictions[column] if column in predictions else predictions[fallback], errors="coerce"
            ).fillna(0.0)
        raw_value = sum(
            DYNASTY_VALUE_WEIGHTS[horizon] * out[f"predicted_y{horizon}"]
            for horizon in (1, 2, 3)
        )
        # Prospect outputs are on a college-to-NFL projection scale, while the
        # live NFL board is a current full-season production scale. Use the
        # prospect's conditional active grade to locate the equivalent live
        # player value within the same position, then apply entry and
        # uncertainty risk. Preserve the prospect's horizon shape after this
        # level calibration so the combined board has a coherent unit.
        active_reference = self._active_dynasty_frame()
        # The active grade is a current-production cohort percentile. It is
        # useful for the rookie table, but it compresses elite prospects when
        # we translate them into the live dynasty value scale: Jeremiah-like
        # players can have a strong historical grade while still landing in
        # the middle of the current-production distribution. For the rolling
        # bridge, preserve the separation that actually drives the rookie
        # board. Use the position-relative primary board score as the main
        # talent signal and the historical risk-adjusted grade as a modest
        # stabilizer. The score ratio is square-rooted so the top prospect is
        # rewarded for a real gap without making every above-average row look
        # like a top-tier dynasty asset.
        historical_grade = pd.to_numeric(
            predictions.get(
                "fantasy_grade_risk_adjusted",
                predictions.get("fantasy_grade_absolute", predictions.get("fantasy_grade_active")),
            ),
            errors="coerce",
        ).clip(0.0, 100.0)
        board_grade_component = pd.Series(np.nan, index=predictions.index, dtype=float)
        bridge_score_column = (
            "combined_board_score"
            if use_rolling and "combined_board_score" in predictions.columns
            else "primary_board_score_3yr"
        )
        if bridge_score_column in predictions.columns:
            board_scores = pd.to_numeric(predictions[bridge_score_column], errors="coerce").clip(lower=0.0)
            board_position = predictions["final_position"].astype(str).str.upper()
            board_max = board_scores.groupby(board_position).transform("max").replace(0.0, np.nan)
            board_ratio = board_scores.div(board_max).clip(0.0, 1.0)
            board_grade_component = board_ratio.pow(0.5).mul(100.0)
        if board_grade_component.notna().any():
            prospect_grade = board_grade_component.mul(0.80).add(historical_grade.mul(0.20))
            prospect_grade = prospect_grade.fillna(board_grade_component).fillna(historical_grade)
            bridge_grade_method = f"position-relative {bridge_score_column} + historical outcome grade"
        else:
            prospect_grade = historical_grade
            bridge_grade_method = "historical outcome grade"
        prospect_grade = prospect_grade.fillna(50.0).clip(0.0, 100.0)
        if use_rolling:
            entry_probability = pd.to_numeric(
                predictions.get(
                    "probability_hgb_hurdle_entry_3yr",
                    predictions.get("probability_hgb_hurdle_entry_y1", predictions.get("probability_hgb_drafted")),
                ),
                errors="coerce",
            ).fillna(0.25).clip(0.05, 0.95)
        else:
            entry_probability = pd.to_numeric(
                predictions.get("probability_draft_adjusted_entry_y1", predictions.get("probability_hgb_drafted")),
                errors="coerce",
            ).fillna(0.25).clip(0.05, 0.95)
        uncertainty_band = predictions["uncertainty_band"] if "uncertainty_band" in predictions else pd.Series(
            "Moderate", index=predictions.index
        )
        uncertainty_penalty = uncertainty_band.astype(str).map({
            "Low": 1.00,
            "Moderate": 0.98,
            "High": 0.93,
            "Very high": 0.86,
        }).fillna(0.94)
        live_reference_values = []
        for position, grade_value in zip(predictions["final_position"], prospect_grade):
            position_values = pd.to_numeric(
                active_reference.loc[active_reference["position"].astype(str).str.upper().eq(str(position).upper()), "dynasty_value_points"],
                errors="coerce",
            ).dropna().sort_values()
            if position_values.empty:
                live_reference_values.append(float(active_reference["dynasty_value_points"].median()) if not active_reference.empty else 0.0)
            else:
                live_reference_values.append(float(np.quantile(position_values.to_numpy(), grade_value / 100.0)))
        live_reference = pd.Series(live_reference_values, index=predictions.index)
        if use_rolling and "probability_hgb_starter_y3" in predictions.columns:
            # Entry alone is not enough for a dynasty valuation. A highly
            # draftable prospect can still have a modest fantasy-starter
            # probability, and an unproven player should not exceed an
            # established elite merely because his upside grade is 100. Keep
            # some entry signal, but let the factorized starter probability
            # carry most of the uncertainty discount.
            starter_probability = pd.to_numeric(
                predictions["probability_hgb_starter_y3"], errors="coerce"
            ).fillna(entry_probability).clip(0.02, 0.95)
            outcome_probability = starter_probability.mul(0.65).add(entry_probability.mul(0.35))
            risk_multiplier = (
                PROSPECT_UNPROVEN_VALUE_FLOOR
                + PROSPECT_OUTCOME_VALUE_WEIGHT * outcome_probability
            ) * uncertainty_penalty
        else:
            starter_probability = entry_probability.copy()
            outcome_probability = entry_probability.copy()
            risk_multiplier = (0.62 + 0.38 * entry_probability) * uncertainty_penalty
        calibrated_value = live_reference * risk_multiplier
        scale = calibrated_value.div(raw_value.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        for horizon in (1, 2, 3):
            out[f"predicted_y{horizon}"] = out[f"predicted_y{horizon}"].mul(scale).clip(lower=0.0)
        out["raw_prospect_value_points"] = raw_value
        out["live_reference_value_points"] = live_reference
        out["prospect_risk_multiplier"] = risk_multiplier
        out["rookie_conditional_grade"] = prospect_grade
        out["prospect_bridge_grade_component"] = historical_grade
        out["prospect_board_score_component"] = board_grade_component
        out["prospect_bridge_grade_method"] = bridge_grade_method
        out["rookie_entry_probability"] = entry_probability
        out["rookie_starter_probability"] = starter_probability
        out["rookie_outcome_probability"] = outcome_probability
        out["rookie_source_model"] = source_model
        out["dynasty_value_points"] = sum(
            DYNASTY_VALUE_WEIGHTS[horizon] * out[f"predicted_y{horizon}"]
            for horizon in (1, 2, 3)
        )
        out["position_grade"] = predictions.get("fantasy_grade_active", predictions.get("fantasy_grade_absolute"))
        out["dynasty_tier"] = predictions.get("board_tier", "Prospect")
        out["uncertainty_band"] = predictions.get("uncertainty_band", "Unknown")
        out["ceiling_grade"] = predictions.get("fantasy_grade_ceiling")
        out["status"] = predictions.get("post_draft_status", "pre_draft_only")
        out["source_model"] = source_model
        self._prospect_dynasty_cache[cache_key] = out.reset_index(drop=True)
        return self._prospect_dynasty_cache[cache_key].copy()

    @staticmethod
    def _market_name_key(name: Any, position: Any) -> str:
        normalized_name = re.sub(r"[^a-z0-9]+", "", str(name or "").lower())
        normalized_position = str(position or "").upper().strip()
        return f"{normalized_name}|{normalized_position}"

    @classmethod
    def _normalize_market_source(cls, source: str, raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return pd.DataFrame()

        def column(*names: str) -> pd.Series:
            for name in names:
                if name in raw.columns:
                    return raw[name]
            return pd.Series(index=raw.index, dtype="object")

        if source == "dynastyprocess":
            rank = column("ecr_2qb", "ecr_1qb", "market_rank", "rank", "overall_rank")
            value = column("value_2qb", "value_1qb", "market_value", "value", "player_value")
        elif source == "fantasypros":
            rank = column("rank_ecr", "ecr", "market_rank", "rank", "overall_rank")
            value = column("market_value", "value", "player_value")
        elif source == "fantasycalc":
            rank = column("overall_rank", "market_rank", "rank")
            value = column("market_value", "value", "player_value")
        else:
            rank = column("overall_rank", "market_rank", "rank", "ranking")
            value = column("market_value", "value", "player_value")

        normalized = pd.DataFrame({
            "market_name": column("athlete_name", "player_name", "player", "name", "full_name").astype(str).str.strip(),
            "market_position": column("position", "pos", "player_position").astype(str).str.upper().str.strip(),
            "market_team": column("team", "player_team", "player_team_id", "team_abbr").astype(str).str.strip(),
            "market_rank": pd.to_numeric(rank, errors="coerce"),
            "market_value": pd.to_numeric(value.astype(str).str.replace(",", "", regex=False), errors="coerce"),
            "market_id": column("market_id", "fp_id", "fantasycalc_id", "ktc_id", "id").astype(str).replace("nan", "", regex=False),
            "market_as_of": column("market_as_of", "as_of", "scrape_date", "updated_at", "last_updated").astype(str).replace("nan", "", regex=False),
            "market_format": column("market_format", "format", "scoring_format").astype(str).replace("nan", "", regex=False),
        })
        normalized = normalized[normalized["market_name"].ne("") & normalized["market_name"].ne("nan")].copy()
        if normalized["market_rank"].isna().all() and normalized["market_value"].notna().any():
            normalized["market_rank"] = normalized["market_value"].rank(method="min", ascending=False)
        normalized["_market_key"] = normalized.apply(
            lambda row: cls._market_name_key(row["market_name"], row["market_position"]),
            axis=1,
        )
        normalized = normalized.sort_values(["market_rank", "market_value"], ascending=[True, False], na_position="last")
        return normalized.drop_duplicates("_market_key").reset_index(drop=True)

    def _load_market_source(self, source: str) -> pd.DataFrame:
        definition = MARKET_SOURCE_DEFINITIONS.get(source)
        if not definition:
            return pd.DataFrame()
        path = MARKET_SOURCE_DIR / definition["file"]
        if not path.exists():
            return pd.DataFrame()
        try:
            modified_ns = path.stat().st_mtime_ns
        except OSError:
            return pd.DataFrame()
        cached = self._market_source_cache.get(source)
        if cached and cached[0] == modified_ns:
            return cached[1].copy()
        try:
            if path.suffix.lower() == ".json":
                parsed = json.loads(path.read_text(encoding="utf-8"))
                records = parsed.get("players", parsed) if isinstance(parsed, dict) else parsed
                flattened = []
                for record in records if isinstance(records, list) else []:
                    if not isinstance(record, dict):
                        continue
                    player = record.get("player") if isinstance(record.get("player"), dict) else {}
                    flattened.append({**player, **{key: value for key, value in record.items() if key != "player"}})
                raw = pd.DataFrame(flattened)
            else:
                raw = pd.read_csv(path)
            normalized = self._normalize_market_source(source, raw)
        except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError):
            normalized = pd.DataFrame()
        self._market_source_cache[source] = (modified_ns, normalized.copy())
        return normalized

    def market_source_status(self) -> dict[str, Any]:
        sources = []
        for source, definition in MARKET_SOURCE_DEFINITIONS.items():
            frame = self._load_market_source(source)
            minimum_rows = int(definition.get("minimum_rows", 1))
            available = not frame.empty and len(frame) >= minimum_rows
            formats = set()
            if not frame.empty and "market_format" in frame.columns:
                for raw_value in frame["market_format"].tolist():
                    if pd.isna(raw_value):
                        continue
                    value = str(raw_value).strip().lower()
                    if value and value != "nan":
                        formats.add(value)
            as_of = None
            if available and frame["market_as_of"].astype(str).ne("").any():
                as_of = frame.loc[frame["market_as_of"].astype(str).ne(""), "market_as_of"].iloc[0]
            warning = None
            if not frame.empty and len(frame) < minimum_rows:
                warning = f"Partial snapshot: {len(frame)} rows; waiting for at least {minimum_rows}"
            if available and definition.get("requires_format_metadata"):
                if not formats or not any("superflex" in value for value in formats):
                    available = False
                    warning = "Snapshot predates explicit superflex metadata; refresh required"
            sources.append({
                "source": source,
                "label": definition["label"],
                "kind": definition["kind"],
                "note": definition["note"],
                "attribution": definition.get("attribution"),
                "available": available,
                "rows": int(len(frame)),
                "as_of": as_of,
                "format": sorted(formats)[0] if formats else definition.get("format"),
                "warning": warning,
                "path": f"data/market_sources/{definition['file']}",
            })
        return {"sources": sources}

    def _attach_market_comparisons(
        self,
        frame: pd.DataFrame,
        requested_sources: list[str],
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        requested = list(dict.fromkeys(source for source in requested_sources if source in MARKET_SOURCE_DEFINITIONS))
        out = frame.copy()
        out["market_source_count"] = 0
        out["market_average_rank"] = np.nan
        out["market_average_value"] = np.nan
        out["market_consensus_rank"] = np.nan
        out["market_consensus_value"] = np.nan
        out["market_consensus_percentile"] = np.nan
        out["market_gap"] = np.nan
        out["market_model_rank_delta"] = np.nan
        out["market_sources_used"] = [[] for _ in range(len(out))]
        status = self.market_source_status()["sources"]
        usable_sources = {item["source"] for item in status if item["available"]}
        percentile_columns = []
        rank_columns = []
        value_columns = []
        out["_market_key"] = out.apply(
            lambda row: self._market_name_key(row.get("athlete_name"), row.get("position")),
            axis=1,
        )
        for source in requested:
            if source not in usable_sources:
                continue
            source_frame = self._load_market_source(source)
            if source_frame.empty:
                continue
            rank_count = max(int(source_frame["market_rank"].notna().sum()), 1)
            source_frame = source_frame.copy()
            source_frame["_market_percentile"] = (
                1.0 - (source_frame["market_rank"] - 1.0) / max(rank_count - 1, 1)
            ).clip(0.0, 1.0)
            source_columns = source_frame[["_market_key", "market_rank", "market_value", "_market_percentile", "market_as_of"]].rename(columns={
                "market_rank": f"market_{source}_rank",
                "market_value": f"market_{source}_value",
                "_market_percentile": f"market_{source}_percentile",
                "market_as_of": f"market_{source}_as_of",
            })
            out = out.merge(source_columns, on="_market_key", how="left")
            percentile_columns.append(f"market_{source}_percentile")
            rank_columns.append(f"market_{source}_rank")
            value_columns.append(f"market_{source}_value")
        if percentile_columns:
            out["market_source_count"] = out[percentile_columns].notna().sum(axis=1).astype(int)
            out["market_average_rank"] = out[rank_columns].mean(axis=1, skipna=True)
            out["market_average_value"] = out[value_columns].mean(axis=1, skipna=True)
            out["market_consensus_percentile"] = out[percentile_columns].median(axis=1, skipna=True)
            out["market_consensus_rank"] = out[rank_columns].median(axis=1, skipna=True)
            out["market_consensus_value"] = out[value_columns].median(axis=1, skipna=True)
            out["market_gap"] = out["market_consensus_percentile"] - pd.to_numeric(out["dynasty_grade"], errors="coerce").div(100.0)
            out["market_model_rank_delta"] = pd.to_numeric(out["dynasty_rank"], errors="coerce") - out["market_average_rank"]
            out["market_sources_used"] = out[percentile_columns].notna().apply(
                lambda row: [source for source in requested if pd.notna(row.get(f"market_{source}_percentile"))],
                axis=1,
            )
            for source in requested:
                source_rank = f"market_{source}_rank"
                if source_rank in out.columns:
                    out[f"market_{source}_model_delta"] = pd.to_numeric(out["dynasty_rank"], errors="coerce") - out[source_rank]
                    out[f"market_{source}_average_delta"] = out["market_average_rank"] - out[source_rank]
        out = out.drop(columns=["_market_key"], errors="ignore")
        matched = int(out["market_source_count"].gt(0).sum())
        summary = {
            "requested_sources": requested,
            "available_sources": [item["source"] for item in status if item["available"]],
            "source_status": status,
            "matched_assets": matched,
            "coverage": matched / max(len(out), 1),
            "mean_gap": _number(out["market_gap"].dropna().mean(), 3) if out["market_gap"].notna().any() else None,
        }
        return out, summary

    def dynasty_base(self, params: dict[str, str]) -> dict[str, Any]:
        """Return the complete dynasty dataset before table-view transforms.

        The browser owns table filtering, sorting, and view-relative ranks in
        both the local app and the static Pages build. Python remains the
        source of truth for model calculations and data joins, but it should
        not produce a second, subtly different table implementation here.
        """
        base_params = dict(params)
        base_params.update({
            "include_prospects": "true",
            "asset_type": "all",
            "position": "ALL",
            "q": "",
            "metric": "",
            "metric_min": "",
            "sort": "value",
            "direction": "desc",
            "limit": "10000",
        })
        return self.dynasty(base_params)

    def dynasty(self, params: dict[str, str]) -> dict[str, Any]:
        active_board = self.active_model.get("board", pd.DataFrame())
        metrics = self.active_model.get("metrics", {})
        default_active_season = int(metrics.get("as_of_season", active_board["nfl_season"].max() if not active_board.empty else 2025))
        try:
            active_season = int(params.get("season", default_active_season))
        except ValueError:
            active_season = default_active_season
        try:
            prospect_season = int(params.get("prospect_season", max(self.available_model_seasons or [2026])))
        except ValueError:
            prospect_season = max(self.available_model_seasons or [2026])
        prospect_season = prospect_season if prospect_season in self.model else max(self.available_model_seasons or [2026])
        prospect_model = params.get("prospect_model", "pre_draft").lower()
        prospect_pool = str(params.get("prospect_pool", "boarded")).lower()
        boarded_prospects_only = prospect_pool in {"boarded", "likelies", "2027_likelies"}
        include_prospects = _truthy(params.get("include_prospects", "true"))
        position = params.get("position", "ALL").upper()
        search = params.get("q", "").strip().lower()
        sort = params.get("sort", "value").lower()
        direction = params.get("direction", "").lower()
        default_sort_directions = {
            "age": "asc", "position": "asc", "name": "asc", "consistency": "asc",
        }
        if direction not in {"asc", "desc"}:
            direction = default_sort_directions.get(sort, "desc")
        ascending = direction == "asc"
        metric = params.get("metric", "").lower()
        try:
            metric_min = float(params.get("metric_min", "")) if params.get("metric_min", "") not in {None, ""} else None
        except (TypeError, ValueError):
            metric_min = None
        asset_type = params.get("asset_type", "all").lower()
        dynasty_format = str(params.get("format", params.get("dynasty_format", "superflex"))).lower()
        if dynasty_format not in DYNASTY_FORMATS:
            dynasty_format = "superflex"
        market_sources = [source.strip().lower() for source in str(params.get("market_sources", "")).split(",") if source.strip()]
        try:
            trend_window = 8 if int(params.get("trend_window", 4)) == 8 else 4
        except (TypeError, ValueError):
            trend_window = 4

        frames: list[pd.DataFrame] = []
        if asset_type in {"all", "nfl_player", "nfl"}:
            frames.append(self._active_dynasty_frame())
        if include_prospects and asset_type in {"all", "prospect", "prospects"}:
            frames.append(self._prospect_dynasty_frame(prospect_season, prospect_model, boarded_prospects_only))
        valid_frames = []
        for part in frames:
            if part.empty:
                continue
            part = part.copy()
            all_missing = [column for column in part.columns if part[column].isna().all()]
            valid_frames.append(part.drop(columns=all_missing))
        frame = pd.concat(valid_frames, ignore_index=True, sort=False) if valid_frames else pd.DataFrame()
        if frame.empty:
            return {"season": active_season, "prospect_season": prospect_season, "total": 0, "rows": [], "summary": {}}
        if "ceiling_grade" not in frame.columns:
            frame["ceiling_grade"] = np.nan

        frame = self._attach_weekly_trends(frame, trend_window)

        def numeric_column(*names: str) -> pd.Series:
            values = pd.Series(np.nan, index=frame.index, dtype=float)
            for name in names:
                if name in frame.columns:
                    values = values.fillna(pd.to_numeric(frame[name], errors="coerce"))
            return values

        frame["current_ppr_per_game"] = numeric_column("current_fantasy_points_per_game", "trend_season_ppg")
        frame["recent_ppr_per_game"] = numeric_column("trend_ppr_avg", "last4_ppr_avg")
        frame["recent_role_per_week"] = numeric_column("trend_role_avg", "last4_role_avg")
        frame["age_sort"] = numeric_column("current_age")
        frame["availability_sort"] = numeric_column("availability_rate")

        frame["position"] = frame["position"].astype(str).str.upper()
        frame["raw_dynasty_value_points"] = pd.to_numeric(frame["dynasty_value_points"], errors="coerce").fillna(0.0).clip(lower=0.0)
        format_scores = self._dynasty_format_scores(frame)
        for format_key, values in format_scores.items():
            frame[f"dynasty_value_points_{format_key}"] = values
            frame[f"dynasty_grade_{format_key}"] = self._dynasty_percentile(values).round(1)
            frame[f"dynasty_rank_{format_key}"] = values.rank(method="first", ascending=False)
            frame[f"position_rank_{format_key}"] = values.groupby(frame["position"]).rank(method="first", ascending=False)
            frame[f"dynasty_tier_{format_key}"] = pd.cut(
                frame[f"dynasty_grade_{format_key}"], bins=[-np.inf, 50, 75, 90, np.inf],
                labels=["Watch", "Solid", "Strong", "Elite"],
            ).astype(str)
        frame["dynasty_value_points"] = format_scores[dynasty_format]
        frame["dynasty_grade"] = frame[f"dynasty_grade_{dynasty_format}"]
        frame["dynasty_rank"] = frame[f"dynasty_rank_{dynasty_format}"]
        frame["position_rank"] = frame[f"position_rank_{dynasty_format}"]
        frame["dynasty_tier"] = frame[f"dynasty_tier_{dynasty_format}"]
        frame["dynasty_format"] = dynasty_format
        frame["dynasty_format_label"] = DYNASTY_FORMATS[dynasty_format]["label"]
        frame["format_value_adjustment"] = frame["dynasty_value_points"] - frame["raw_dynasty_value_points"]
        if position != "ALL":
            frame = frame[frame["position"].eq(position)]
        if asset_type in {"nfl_player", "nfl"}:
            frame = frame[frame["asset_type"].eq("nfl_player")]
        elif asset_type in {"prospect", "prospects"}:
            frame = frame[frame["asset_type"].eq("prospect")]
        if search:
            haystack = frame["athlete_name"].fillna("").astype(str) + " " + frame["team"].fillna("").astype(str)
            frame = frame[haystack.str.lower().str.contains(re.escape(search), na=False)]

        metric_columns = {
            "current_ppr": "current_ppr_per_game",
            "trend_ppr": "recent_ppr_per_game",
            "trend_delta": "trend_ppr_delta",
            "role": "recent_role_per_week",
            "role_delta": "trend_role_delta",
            "availability": "availability_sort",
            "value": "dynasty_value_points",
            "y1": "predicted_y1",
            "y3": "predicted_y3",
        }
        if metric in metric_columns and metric_min is not None:
            frame = frame[pd.to_numeric(frame[metric_columns[metric]], errors="coerce").ge(metric_min)]

        if market_sources:
            frame, market_summary = self._attach_market_comparisons(frame, market_sources)
        else:
            market_summary = {}

        if sort in {"value", "rank"}:
            frame = frame.sort_values(["dynasty_rank", "athlete_name"], ascending=[not ascending, True])
        elif sort == "grade":
            frame = frame.sort_values("dynasty_grade", ascending=ascending, na_position="last")
        elif sort == "y1":
            frame = frame.sort_values("predicted_y1", ascending=ascending, na_position="last")
        elif sort == "y2":
            frame = frame.sort_values("predicted_y2", ascending=ascending, na_position="last")
        elif sort == "y3":
            frame = frame.sort_values("predicted_y3", ascending=ascending, na_position="last")
        elif sort == "current_ppr":
            frame = frame.sort_values("current_ppr_per_game", ascending=ascending, na_position="last")
        elif sort == "trend_ppr":
            frame = frame.sort_values("recent_ppr_per_game", ascending=ascending, na_position="last")
        elif sort == "trend_delta":
            frame = frame.sort_values("trend_ppr_delta", ascending=ascending, na_position="last")
        elif sort == "role":
            frame = frame.sort_values("recent_role_per_week", ascending=ascending, na_position="last")
        elif sort == "role_delta":
            frame = frame.sort_values("trend_role_delta", ascending=ascending, na_position="last")
        elif sort == "age":
            frame = frame.sort_values("age_sort", ascending=ascending, na_position="last")
        elif sort == "availability":
            frame = frame.sort_values("availability_sort", ascending=ascending, na_position="last")
        elif sort == "ceiling":
            frame = frame.sort_values("ceiling_grade", ascending=ascending, na_position="last")
        elif sort == "position":
            frame = frame.sort_values(["position", "dynasty_rank"], ascending=[ascending, True])
        elif sort == "name":
            frame = frame.sort_values("athlete_name", ascending=ascending, na_position="last")
        elif sort == "trend":
            frame = frame.sort_values(["trend_score", "dynasty_rank"], ascending=[ascending, True], na_position="last")
        elif sort == "recent":
            frame = frame.sort_values("trend_ppr_avg", ascending=ascending, na_position="last")
        elif sort == "role":
            frame = frame.sort_values("trend_role_delta", ascending=ascending, na_position="last")
        elif sort == "consistency":
            frame = frame.sort_values("trend_weekly_sd", ascending=ascending, na_position="last")
        elif sort == "market_average" and "market_average_rank" in frame.columns:
            frame = frame.sort_values("market_average_rank", ascending=ascending, na_position="last")
        elif sort.startswith("market_") and sort.removeprefix("market_") in MARKET_SOURCE_DEFINITIONS:
            source = sort.removeprefix("market_")
            if f"market_{source}_rank" in frame.columns:
                frame = frame.sort_values(f"market_{source}_rank", ascending=ascending, na_position="last")

        try:
            limit = min(max(int(params.get("limit", 1000)), 1), 10000)
        except (TypeError, ValueError):
            limit = 1000
        rows = [_clean_record(row.to_dict()) for _, row in frame.head(limit).iterrows()]
        summary = {
            "active_model_version": metrics.get("model_version", "active NFL model"),
            "active_season": active_season,
            "active_week": metrics.get("as_of_week"),
            "prospect_season": prospect_season,
            "prospect_model_requested": prospect_model,
            "prospect_model_effective": (
                "rolling_snapshot"
                if self._rolling_prospect_dynasty_available(prospect_season, prospect_model)
                else self._artifact(prospect_season, prospect_model)["effective_mode"]
            ),
            "prospect_source_model": (
                "rolling_snapshot_dynasty_bridge"
                if self._rolling_prospect_dynasty_available(prospect_season, prospect_model)
                else "post_draft_capital_overlay"
                if self._artifact(prospect_season, prospect_model)["effective_mode"] == "post_draft"
                else "pre_draft_v5_expected_value"
            ),
            "prospect_pool": "2027 Draft Likelies" if boarded_prospects_only else "all eligible prospects",
            "prospects_included": include_prospects,
            "dynasty_format": dynasty_format,
            "dynasty_format_label": DYNASTY_FORMATS[dynasty_format]["label"],
            "dynasty_format_note": DYNASTY_FORMATS[dynasty_format]["note"],
            "qb_replacement_rank": DYNASTY_FORMATS[dynasty_format]["qb_replacement_rank"],
            "sort": sort,
            "direction": direction,
            "total_assets": int(len(frame)),
            "nfl_players": int(frame["asset_type"].eq("nfl_player").sum()),
            "prospects": int(frame["asset_type"].eq("prospect").sum()),
            "value_weights": DYNASTY_VALUE_WEIGHTS,
            "trend_season": self.weekly_trends_artifact.get("season"),
            "trend_latest_week": self.weekly_trends_artifact.get("as_of_week"),
            "trend_window": trend_window,
            "trend_definition": self.weekly_trends_artifact.get("definition"),
        }
        payload = {
            "season": active_season,
            "prospect_season": prospect_season,
            "total": int(len(frame)),
            "rows": rows,
            "summary": _clean_record(summary),
            "view_stats": _clean_record({
                "avg_value": frame["dynasty_value_points"].mean(),
                "avg_y1": pd.to_numeric(frame["predicted_y1"], errors="coerce").mean(),
                "elite_assets": int(frame["dynasty_tier"].eq("Elite").sum()),
                "nfl_players": int(frame["asset_type"].eq("nfl_player").sum()),
                "prospects": int(frame["asset_type"].eq("prospect").sum()),
                "tracked_players": int(frame.get("weekly_trend_available", pd.Series(False, index=frame.index)).sum()),
                "rising_players": int(frame.get("trend_production_label", pd.Series(dtype=str)).eq("Rising").sum()),
                "falling_players": int(frame.get("trend_production_label", pd.Series(dtype=str)).eq("Falling").sum()),
                "avg_recent_ppr": frame.get("trend_ppr_avg", pd.Series(dtype=float)).mean(),
            }),
        }
        if market_summary:
            payload["market"] = _clean_record(market_summary)
        return payload

    def dynasty_player(self, asset_id: str, asset_type: str, prospect_season: int = 2026, prospect_model: str = "pre_draft", trend_window: int = 4, dynasty_format: str = "superflex") -> dict[str, Any] | None:
        if asset_type == "prospect":
            pipeline = "rolling" if self._rolling_prospect_dynasty_available(prospect_season, prospect_model) else "v5"
            return self.prospect(prospect_season, asset_id.split(":", 1)[-1], prospect_model, pipeline)
        gsis_id = asset_id.split(":", 1)[-1]
        board = self.active_model.get("board", pd.DataFrame())
        row = board[board["nfl_gsis_id"].map(_key).eq(_key(gsis_id))] if not board.empty else pd.DataFrame()
        if row.empty:
            fallback_board = self._active_dynasty_frame()
            row = fallback_board[fallback_board["asset_id"].astype(str).eq(str(asset_id))]
        if row.empty:
            return None
        detail_row = self._attach_nfl_birthday_fields(row.copy())
        record = _clean_record(detail_row.iloc[0].to_dict())
        dynasty_format = dynasty_format.lower()
        if dynasty_format not in DYNASTY_FORMATS:
            dynasty_format = "superflex"
        active_frame = self._active_dynasty_frame().copy()
        if not active_frame.empty:
            active_frame["position"] = active_frame["position"].astype(str).str.upper()
            active_frame["dynasty_value_points"] = pd.to_numeric(active_frame["dynasty_value_points"], errors="coerce").fillna(0.0).clip(lower=0.0)
            format_scores = self._dynasty_format_scores(active_frame)
            selected = format_scores[dynasty_format]
            active_frame["dynasty_value_points"] = selected
            active_frame["dynasty_grade"] = self._dynasty_percentile(selected).round(1)
            active_frame["dynasty_rank"] = selected.rank(method="first", ascending=False)
            active_frame["position_rank"] = selected.groupby(active_frame["position"]).rank(method="first", ascending=False)
            format_row = active_frame[active_frame["asset_id"].astype(str).eq(str(asset_id))]
            if not format_row.empty:
                for key in ("dynasty_value_points", "dynasty_grade", "dynasty_rank", "position_rank"):
                    record[key] = _safe_value(format_row.iloc[0].get(key))
                record["dynasty_format"] = dynasty_format
                record["dynasty_format_label"] = DYNASTY_FORMATS[dynasty_format]["label"]
        trend_window = 8 if int(trend_window) == 8 else 4
        trend = self._weekly_trend_for_player(gsis_id)
        if trend:
            production_label = _weekly_trend_label(trend.get(f"last{trend_window}_ppr_delta"), trend.get(f"prior{trend_window}_ppr_avg"))
            role_label = _weekly_trend_label(trend.get(f"last{trend_window}_role_delta"), trend.get(f"prior{trend_window}_role_avg"))
            record.update({
                "weekly_trend_available": True,
                "trend_window": trend_window,
                "trend_ppr_avg": trend.get(f"last{trend_window}_ppr_avg"),
                "trend_prior_ppr_avg": trend.get(f"prior{trend_window}_ppr_avg"),
                "trend_ppr_delta": trend.get(f"last{trend_window}_ppr_delta"),
                "trend_role_avg": trend.get(f"last{trend_window}_role_avg"),
                "trend_prior_role_avg": trend.get(f"prior{trend_window}_role_avg"),
                "trend_role_delta": trend.get(f"last{trend_window}_role_delta"),
                "trend_production_label": production_label,
                "trend_role_label": role_label,
                "trend_evaluation": _weekly_trend_evaluation(production_label, role_label),
            })
        profile_id = _key(row.iloc[0].get("college_player_id") or row.iloc[0].get("profile_id"))
        return {
            "asset_type": "nfl_player",
            "player": record,
            "model": record,
            "profile": self.profile(profile_id) if profile_id else None,
            "weekly_trends": _clean_record(trend or {
                "player_id": gsis_id,
                "season": self.weekly_trends_artifact.get("season"),
                "latest_week": self.weekly_trends_artifact.get("as_of_week"),
                "weeks": [],
            }),
        }

    @staticmethod
    def _manager_slots(params: dict[str, str]) -> dict[str, Any]:
        def integer(key: str, fallback: int) -> int:
            try:
                return max(0, int(params.get(key, fallback)))
            except (TypeError, ValueError):
                return fallback

        slots = {
            "QB": integer("qb", 1),
            "RB": integer("rb", 2),
            "WR": integer("wr", 3),
            "TE": integer("te", 1),
            "FLEX": integer("flex", 2),
        }
        raw_superflex_slots = params.get("superflex_slots")
        if raw_superflex_slots is None:
            legacy_flex_type = str(params.get("flex_type", "")).lower()
            raw_superflex_slots = "1" if legacy_flex_type == "superflex" or _truthy(params.get("superflex", "false")) else "0"
        try:
            slots["SUPERFLEX"] = max(0, int(raw_superflex_slots))
        except (TypeError, ValueError):
            slots["SUPERFLEX"] = 0
        return slots

    @staticmethod
    def _manager_lineup(frame: pd.DataFrame, horizon: int, slots: dict[str, Any]) -> dict[str, Any]:
        if frame.empty:
            return {"score": 0.0, "players": [], "coverage": 0.0}
        value_column = f"predicted_y{horizon}"
        ranked = frame.copy()
        ranked[value_column] = pd.to_numeric(ranked.get(value_column), errors="coerce").fillna(0.0)
        ranked["position"] = ranked["position"].astype(str).str.upper()
        used: set[str] = set()
        starters: list[dict[str, Any]] = []
        core_positions = ("QB", "RB", "WR", "TE")
        covered = 0
        required = sum(slots.get(position, 0) for position in core_positions)
        for position in core_positions:
            candidates = ranked[
                ranked["position"].eq(position)
                & ~ranked["asset_id"].astype(str).isin(used)
            ].sort_values(value_column, ascending=False)
            take = candidates.head(slots.get(position, 0))
            covered += min(len(candidates), slots.get(position, 0))
            for _, row in take.iterrows():
                asset_id = str(row["asset_id"])
                used.add(asset_id)
                starters.append({
                    "asset_id": asset_id,
                    "athlete_name": row.get("athlete_name"),
                    "position": position,
                    "value": row.get(value_column, 0.0),
                    "slot": position,
                })
        flex_count = slots.get("FLEX", 0)
        flex = ranked[
            ranked["position"].isin(["RB", "WR", "TE"])
            & ~ranked["asset_id"].astype(str).isin(used)
        ].sort_values(value_column, ascending=False).head(flex_count)
        for _, row in flex.iterrows():
            asset_id = str(row["asset_id"])
            used.add(asset_id)
            starters.append({
                "asset_id": asset_id,
                "athlete_name": row.get("athlete_name"),
                "position": row.get("position"),
                "value": row.get(value_column, 0.0),
                "slot": "FLEX",
            })
        superflex_count = slots.get("SUPERFLEX", 0)
        superflex = ranked[
            ranked["position"].isin(["QB", "RB", "WR", "TE"])
            & ~ranked["asset_id"].astype(str).isin(used)
        ].sort_values(value_column, ascending=False).head(superflex_count)
        for _, row in superflex.iterrows():
            asset_id = str(row["asset_id"])
            used.add(asset_id)
            starters.append({
                "asset_id": asset_id,
                "athlete_name": row.get("athlete_name"),
                "position": row.get("position"),
                "value": row.get(value_column, 0.0),
                "slot": "SUPERFLEX",
            })
        total_required = required + flex_count + superflex_count
        return {
            "score": float(sum(float(player["value"] or 0.0) for player in starters)),
            "players": starters,
            "coverage": float(len(starters) / total_required) if total_required else 0.0,
        }

    @staticmethod
    def _manager_lineup_score(frame: pd.DataFrame, horizon: int, slots: dict[str, Any]) -> float:
        """Fast lineup score used inside the trade search."""
        value_column = f"predicted_y{horizon}"
        if frame.empty or value_column not in frame.columns:
            return 0.0

        # This is called hundreds of times during trade search. Avoid making
        # filtered DataFrames and running nlargest for every slot group.
        values = pd.to_numeric(frame[value_column], errors="coerce").fillna(0.0)
        positions = frame["position"].astype(str).str.upper()
        by_position: dict[str, list[tuple[float, str]]] = {}
        for asset_id, position, value in zip(frame["asset_id"].astype(str), positions, values):
            by_position.setdefault(position, []).append((float(value), asset_id))
        for candidates in by_position.values():
            candidates.sort(key=lambda item: item[0], reverse=True)

        used: set[str] = set()
        total = 0.0

        def take(allowed_positions: list[str] | tuple[str, ...], count: int) -> None:
            nonlocal total
            if not count:
                return
            candidates = sorted(
                (
                    candidate
                    for position in allowed_positions
                    for candidate in by_position.get(position, [])
                    if candidate[1] not in used
                ),
                key=lambda item: item[0],
                reverse=True,
            )[:count]
            used.update(asset_id for _, asset_id in candidates)
            total += sum(value for value, _ in candidates)

        for position in ("QB", "RB", "WR", "TE"):
            take((position,), slots.get(position, 0))
        for count, allowed_positions in (
            (slots.get("FLEX", 0), ["RB", "WR", "TE"]),
            (slots.get("SUPERFLEX", 0), ["QB", "RB", "WR", "TE"]),
        ):
            take(allowed_positions, count)
        return total

    @classmethod
    def _manager_waiver_adds(
        cls,
        available: pd.DataFrame,
        roster: pd.DataFrame,
        slots: dict[str, Any],
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Rank unrostered assets by the lineup lift they create for one team."""
        available = available[available["asset_type"].astype(str).eq("nfl_player")].copy()
        if available.empty:
            return []
        position_frames: list[pd.DataFrame] = []
        for position in ("QB", "RB", "WR", "TE"):
            position_frame = available[available["position"].astype(str).str.upper().eq(position)]
            for sort_column in ("dynasty_value_points", "predicted_y1", "predicted_y3"):
                if sort_column in position_frame.columns:
                    position_frames.append(
                        position_frame.sort_values(sort_column, ascending=False, na_position="last").head(20)
                    )
        if not position_frames:
            return []
        candidate_pool = pd.concat(position_frames, ignore_index=True).drop_duplicates("asset_id")
        baseline_y1 = cls._manager_lineup_score(roster, 1, slots)
        baseline_y3 = cls._manager_lineup_score(roster, 3, slots)
        before_lineups = {horizon: cls._manager_lineup(roster, horizon, slots) for horizon in (1, 3)}
        candidates: list[dict[str, Any]] = []
        for _, row in candidate_pool.iterrows():
            candidate_id = str(row.get("asset_id"))
            after = pd.concat([roster, pd.DataFrame([row])], ignore_index=True)
            after_y1 = cls._manager_lineup_score(after, 1, slots)
            after_y3 = cls._manager_lineup_score(after, 3, slots)
            delta_y1 = after_y1 - baseline_y1
            delta_y3 = after_y3 - baseline_y3
            if delta_y1 <= 0.05 and delta_y3 <= 0.05:
                continue
            impact_score = max(delta_y1, 0.0) + 0.35 * max(delta_y3, 0.0)
            candidates.append({
                "row": row,
                "asset_id": candidate_id,
                "delta_y1": delta_y1,
                "delta_y3": delta_y3,
                "impact_score": impact_score,
            })
        candidates.sort(
            key=lambda item: (
                item["impact_score"],
                float(pd.to_numeric(item["row"].get("dynasty_value_points"), errors="coerce"))
                if pd.notna(pd.to_numeric(item["row"].get("dynasty_value_points"), errors="coerce")) else 0.0,
            ),
            reverse=True,
        )
        recommendations: list[dict[str, Any]] = []
        for candidate in candidates[:limit]:
            row = candidate["row"]
            after = pd.concat([roster, pd.DataFrame([row])], ignore_index=True)
            after_lineups = {horizon: cls._manager_lineup(after, horizon, slots) for horizon in (1, 3)}
            best_horizon = 1 if candidate["delta_y1"] >= candidate["delta_y3"] else 3
            before_players = before_lineups[best_horizon]["players"]
            after_players = after_lineups[best_horizon]["players"]
            candidate_player = next((player for player in after_players if player["asset_id"] == candidate["asset_id"]), None)
            if candidate_player is None:
                continue
            replacement = next((player for player in before_players if player["asset_id"] not in {item["asset_id"] for item in after_players}), None)
            recommendations.append({
                "asset_id": candidate["asset_id"],
                "athlete_name": row.get("athlete_name"),
                "position": row.get("position"),
                "team": row.get("team"),
                "asset_type": row.get("asset_type"),
                "status": row.get("status"),
                "dynasty_value_points": row.get("dynasty_value_points"),
                "predicted_y1": row.get("predicted_y1"),
                "predicted_y3": row.get("predicted_y3"),
                "delta_y1": candidate["delta_y1"],
                "delta_y3": candidate["delta_y3"],
                "impact_score": candidate["impact_score"],
                "best_horizon": f"Y{best_horizon}",
                "starter_slot": candidate_player.get("slot"),
                "replaces": replacement.get("athlete_name") if replacement else None,
                "rationale": (
                    f"Adds {candidate['delta_y1']:.1f} Y1 points by improving the {candidate_player.get('slot')} slot"
                    + (f" over {replacement.get('athlete_name')}." if replacement else " with an open lineup slot.")
                ),
            })
            if len(recommendations) >= limit:
                break
        return [_clean_record(recommendation) for recommendation in recommendations]

    @staticmethod
    def _manager_picks(raw: Any, current_year: int) -> list[dict[str, Any]]:
        picks = []
        if isinstance(raw, list):
            entries = raw
        else:
            entries = re.split(r"[,;]+", str(raw or ""))
        for entry in entries:
            if isinstance(entry, dict):
                try:
                    year = int(entry.get("year"))
                    round_number = int(str(entry.get("round", "")).replace("R", "").replace("r", ""))
                except (TypeError, ValueError):
                    entry = entry.get("label", "")
                else:
                    tier = str(entry.get("tier", "mid")).lower()
                    slot = entry.get("slot")
                    try:
                        slot = int(slot) if slot not in (None, "") else None
                    except (TypeError, ValueError):
                        slot = None
                    suffix = {
                        1: "st", 2: "nd", 3: "rd",
                    }.get(round_number, "th")
                    if slot is not None and tier == "exact":
                        label = f"{year} {round_number}.{slot:02d}"
                    elif tier in {"early", "mid", "late"}:
                        label = f"{year} {tier.title()} {round_number}{suffix}"
                    else:
                        label = f"{year} {round_number}{suffix}"
                    base = {1: 100.0, 2: 48.0, 3: 22.0, 4: 12.0, 5: 7.0, 6: 4.0, 7: 2.0}.get(round_number, 0.0)
                    tier_multiplier = {"early": 1.08, "mid": 1.0, "late": 0.92}.get(tier, 1.0)
                    if tier == "exact" and slot is not None:
                        tier_multiplier = max(0.90, 1.10 - 0.018 * max(slot - 1, 0))
                    time_discount = max(0.78, 1.0 - 0.08 * max(year - current_year, 0))
                    picks.append({
                        "label": label,
                        "year": year,
                        "round": round_number,
                        "tier": tier,
                        "slot": slot,
                        "value": round(base * tier_multiplier * time_discount, 1),
                    })
                    continue
            token = str(entry).strip()
            token = token.strip()
            if not token:
                continue
            tier_match = re.search(r"\b(early|mid|late)\b", token, re.I)
            tier = tier_match.group(1).lower() if tier_match else "mid"
            slot_match = re.search(r"[1-7]\.(\d{1,2})", token)
            match = re.search(
                r"(20\d{2})\s*(?:[- ]\s*)?(?:(?:early|mid|late)\s*)?(?:(?:round|r)\s*)?(1st|2nd|3rd|4th|5th|6th|7th|[1-7])",
                token,
                re.I,
            )
            if not match:
                continue
            year = int(match.group(1))
            round_text = match.group(2).lower()
            round_number = int(round_text[0])
            base = {1: 100.0, 2: 48.0, 3: 22.0, 4: 12.0, 5: 7.0, 6: 4.0, 7: 2.0}[round_number]
            slot = int(slot_match.group(1)) if slot_match else None
            tier = "exact" if slot is not None else tier
            tier_multiplier = {"early": 1.08, "mid": 1.0, "late": 0.92}.get(tier, 1.0)
            if tier == "exact" and slot is not None:
                tier_multiplier = max(0.90, 1.10 - 0.018 * max(slot - 1, 0))
            time_discount = max(0.78, 1.0 - 0.08 * max(year - current_year, 0))
            picks.append({
                "label": f"{year} {round_number}.{slot:02d}" if slot is not None else f"{year} {tier.title()} {round_number}{'st' if round_number == 1 else 'nd' if round_number == 2 else 'rd' if round_number == 3 else 'th'}",
                "year": year,
                "round": round_number,
                "tier": tier,
                "slot": slot,
                "value": round(base * tier_multiplier * time_discount, 1),
            })
        return picks

    @staticmethod
    def _manager_model_pick_window(pick: dict[str, Any], team_size: int = 12) -> dict[str, Any] | None:
        """Translate a specific/tiered rookie pick into an overall model-rank window."""
        if int(pick.get("year") or 0) != 2027:
            return None
        round_number = int(pick.get("round") or 0)
        if round_number < 1:
            return None
        slot = pick.get("slot")
        tier = str(pick.get("tier") or "mid").lower()
        if slot is not None and tier == "exact":
            lower = upper = (round_number - 1) * team_size + int(slot)
        else:
            round_start = (round_number - 1) * team_size + 1
            tier_offsets = {"early": (0, 3), "mid": (4, 7), "late": (8, 11)}
            offset_lower, offset_upper = tier_offsets.get(tier, tier_offsets["mid"])
            lower = round_start + offset_lower
            upper = round_start + min(offset_upper, team_size - 1)
        return {
            "label": pick.get("label"),
            "tier": tier,
            "round": round_number,
            "lower": lower,
            "upper": upper,
            "target": (lower + upper) / 2.0,
            "format": f"{team_size}-team PPR Superflex",
            "basis": "available prospect model rank",
        }

    def _manager_mock_context(self, frame: pd.DataFrame, pick_window: dict[str, Any] | None) -> pd.DataFrame:
        if frame.empty or pick_window is None or self.mock_draft_consensus.empty:
            return frame.copy()
        mock = self.mock_draft_consensus[
            ["name_key", "position", "source_count", "mock_adp_mean", "mock_adp_median", "mock_pick_min", "mock_pick_max"]
        ].copy()
        mock = mock.rename(columns={
            "source_count": "mock_source_count",
            "mock_adp_mean": "mock_adp_mean_source",
            "mock_adp_median": "mock_adp_median_source",
            "mock_pick_min": "mock_pick_min_source",
            "mock_pick_max": "mock_pick_max_source",
        })
        out = frame.copy()
        out["name_key"] = out["athlete_name"].map(_player_name_key)
        out["position"] = out["position"].astype(str).str.upper()
        out = out.merge(mock, on=["name_key", "position"], how="left")
        out["mock_adp"] = pd.to_numeric(out["mock_adp_median_source"], errors="coerce").fillna(
            pd.to_numeric(out["mock_adp_mean_source"], errors="coerce")
        )
        lower = float(pick_window["lower"])
        upper = float(pick_window["upper"])
        # A tiered pick represents a fairly narrow part of the round. For an
        # exact pick, allow a couple of adjacent slots; for a tier, only allow
        # one slot on either side. This prevents a player mocked materially
        # later from being surfaced as a realistic target just because the
        # model likes him.
        adjacent_lower = max(1.0, lower - 1.0)
        adjacent_upper = upper + (2.0 if str(pick_window.get("tier")) == "exact" else 1.0)
        out["mock_in_range"] = out["mock_adp"].ge(lower) & out["mock_adp"].le(upper)
        out["mock_near_range"] = out["mock_adp"].ge(adjacent_lower) & out["mock_adp"].le(adjacent_upper)
        out["mock_available"] = out["mock_adp"].isna() | out["mock_near_range"]
        distance = out["mock_adp"] - float(pick_window["target"])
        out["mock_availability_score"] = 1.0 / (1.0 + np.exp(-distance.fillna(0.0) / 1.5))
        out["mock_availability_label"] = np.select(
            [
                out["mock_adp"].isna(),
                out["mock_in_range"],
                out["mock_near_range"],
                out["mock_adp"].lt(lower),
                out["mock_adp"].gt(upper),
            ],
            ["NO MOCK COVERAGE", "IN MOCK RANGE", "NEAR MOCK RANGE", "LIKELY GONE", "LIKELY LATER"],
            default="OUTSIDE MOCK RANGE",
        )
        return out.drop(columns=["name_key"], errors="ignore")

    def manager(self, params: dict[str, str]) -> dict[str, Any]:
        active_board = self.active_model.get("board", pd.DataFrame())
        metrics = self.active_model.get("metrics", {})
        active_season = int(metrics.get("as_of_season", active_board["nfl_season"].max() if not active_board.empty else 2025))
        try:
            prospect_season = int(params.get("prospect_season", max(self.available_model_seasons or [2026])))
        except ValueError:
            prospect_season = max(self.available_model_seasons or [2026])
        prospect_season = prospect_season if prospect_season in self.model else max(self.available_model_seasons or [2026])
        prospect_model = params.get("prospect_model", "pre_draft").lower()
        slots = self._manager_slots(params)
        try:
            league_size = max(4, int(params.get("teams", 12)))
        except (TypeError, ValueError):
            league_size = 12
        raw_asset_ids = [value.strip() for value in params.get("roster", "").split(",") if value.strip()]
        asset_ids = list(dict.fromkeys(raw_asset_ids))
        board_payload = self.dynasty({
            "season": str(active_season),
            "prospect_season": str(prospect_season),
            "include_prospects": "true",
            "prospect_model": prospect_model,
            "position": "ALL",
            "sort": "value",
            "q": "",
        })
        universe = pd.DataFrame(board_payload.get("rows", []))
        if universe.empty:
            return {
                "team": {"phase": "SETUP", "phase_label": "Add assets to begin"},
                "roster": [],
                "picks": [],
                "recommendations": [],
                "targets": [],
                "slots": slots,
                "universe_count": 0,
            }
        universe["asset_id"] = universe["asset_id"].astype(str)
        roster = universe[universe["asset_id"].isin(asset_ids)].copy()
        roster = roster.drop_duplicates("asset_id")
        rosters_ids = set(roster["asset_id"])
        lineups = {
            horizon: self._manager_lineup(roster, horizon, slots)
            for horizon in (1, 2, 3)
        }
        all_lineups = {
            horizon: self._manager_lineup(universe, horizon, slots)
            for horizon in (1, 2, 3)
        }
        counts = roster["position"].astype(str).str.upper().value_counts().to_dict()
        needs = []
        for position in ("QB", "RB", "WR", "TE"):
            missing = max(slots.get(position, 0) - int(counts.get(position, 0)), 0)
            if missing:
                needs.append({
                    "position": position,
                    "missing": missing,
                    "label": f"{position} depth",
                })
        age_values = pd.to_numeric(roster.get("current_age"), errors="coerce").dropna()
        active_roster = roster[roster["asset_type"].eq("nfl_player")]
        older_assets = active_roster[
            pd.to_numeric(active_roster.get("current_age"), errors="coerce").ge(29)
        ].sort_values("dynasty_value_points", ascending=False)
        young_assets = roster[
            pd.to_numeric(roster.get("current_age"), errors="coerce").lt(25)
            | roster["asset_type"].eq("prospect")
        ]
        strength_ratio = lineups[1]["score"] / max(all_lineups[1]["score"], 1.0)
        future_ratio = (
            (lineups[2]["score"] + lineups[3]["score"]) / max(lineups[1]["score"] * 2.0, 1.0)
        )
        coverage = lineups[1]["coverage"]
        contender_threshold = 0.62 + 0.01 * (league_size - 12)
        if roster.empty:
            phase = "SETUP"
            phase_label = "Build your roster"
            phase_reason = "Add players from the asset finder to generate a team diagnosis."
        elif strength_ratio >= contender_threshold and coverage >= 0.80:
            phase = "CONTENDER"
            phase_label = "Contender"
            phase_reason = "Your projected starting lineup has enough near-term strength to consolidate depth."
        elif future_ratio >= 1.08 or (len(young_assets) / max(len(roster), 1)) >= 0.55:
            phase = "REBUILD"
            phase_label = "Rebuild"
            phase_reason = "The roster is tilted toward future value; protect growth and convert older points into picks."
        else:
            phase = "RETOOL"
            phase_label = "Retool"
            phase_reason = "The roster has a usable core but needs targeted upgrades rather than a full reset."
        picks = self._manager_picks(params.get("picks", ""), active_season + 1)
        pick_value = sum(float(pick["value"]) for pick in picks)
        recommendations: list[dict[str, Any]] = []
        if needs:
            recommendations.append({
                "type": "NEED",
                "title": f"Address {needs[0]['position']} depth",
                "body": f"You are short approximately {needs[0]['missing']} starter slot{'s' if needs[0]['missing'] != 1 else ''} at {needs[0]['position']}.",
                "tone": "risk",
            })
        if phase == "CONTENDER":
            recommendations.append({
                "type": "POSTURE",
                "title": "Consolidate for points",
                "body": "Shop depth and uncertain assets for one reliable starter at a position of need.",
                "tone": "positive",
            })
        elif phase == "REBUILD":
            recommendations.append({
                "type": "POSTURE",
                "title": "Protect the runway",
                "body": "Prioritize young, ascending assets and future firsts; avoid paying for short-term points.",
                "tone": "warning",
            })
        elif roster.any().any():
            recommendations.append({
                "type": "POSTURE",
                "title": "Make one targeted upgrade",
                "body": "Keep the core intact and use your weakest starter slot as the trade target.",
                "tone": "positive",
            })
        for _, row in older_assets.head(2).iterrows():
            recommendations.append({
                "type": "SELL",
                "title": f"Shop {row.get('athlete_name')}",
                "body": f"Age {_number(row.get('current_age'), 1)} with {_number(row.get('predicted_y1'), 0)} projected Y1 points; value is more fragile than the roster average.",
                "tone": "warning",
                "asset_id": row.get("asset_id"),
            })
        target_positions = {need["position"] for need in needs}
        targets_frame = universe[
            ~universe["asset_id"].isin(rosters_ids)
            & (universe["position"].astype(str).str.upper().isin(target_positions) if target_positions else universe["asset_id"].notna())
        ].sort_values(["dynasty_value_points", "predicted_y1"], ascending=False)
        targets = [_clean_record(row.to_dict()) for _, row in targets_frame.head(8).iterrows()]
        roster_rows = [_clean_record(row.to_dict()) for _, row in roster.sort_values("dynasty_value_points", ascending=False).iterrows()]
        return _clean_record({
            "team": {
                "phase": phase,
                "phase_label": phase_label,
                "phase_reason": phase_reason,
                "roster_size": int(len(roster)),
                "pick_value": pick_value,
                "starter_coverage": coverage,
                "strength_ratio": strength_ratio,
                "average_age": age_values.mean() if not age_values.empty else None,
                "young_asset_share": len(young_assets) / max(len(roster), 1),
                "lineup": {
                    f"y{horizon}": {
                        "score": lineups[horizon]["score"],
                        "coverage": lineups[horizon]["coverage"],
                        "players": lineups[horizon]["players"],
                    }
                    for horizon in (1, 2, 3)
                },
                "position_counts": {position: int(counts.get(position, 0)) for position in ("QB", "RB", "WR", "TE")},
                "needs": needs,
                "settings": {"league_size": league_size, **slots},
            },
            "roster": roster_rows,
            "picks": picks,
            "recommendations": recommendations,
            "targets": targets,
            "universe_count": int(len(universe)),
            "active_season": active_season,
            "prospect_season": prospect_season,
            "prospect_model": board_payload.get("summary", {}).get("prospect_model_effective", prospect_model),
        })

    def _manager_asset_universe(self, prospect_season: int, prospect_model: str) -> pd.DataFrame:
        active_board = self.active_model.get("board", pd.DataFrame())
        metrics = self.active_model.get("metrics", {})
        active_season = int(metrics.get("as_of_season", active_board["nfl_season"].max() if not active_board.empty else 2025))
        cache_key = (prospect_season, prospect_model, active_season)
        if cache_key in self._manager_universe_cache:
            return self._manager_universe_cache[cache_key].copy()
        board_payload = self.dynasty({
            "season": str(active_season),
            "prospect_season": str(prospect_season),
            "include_prospects": "true",
            "prospect_model": prospect_model,
            "position": "ALL",
            "sort": "value",
            "q": "",
            "limit": "10000",
        })
        universe = pd.DataFrame(board_payload.get("rows", []))
        if not universe.empty:
            universe["asset_id"] = universe["asset_id"].astype(str)
        self._manager_universe_cache[cache_key] = universe
        return universe.copy()

    def _manager_team_snapshot(
        self,
        universe: pd.DataFrame,
        roster_ids: list[str],
        picks_raw: Any,
        starters_raw: Any,
        slots: dict[str, int],
        league_size: int,
        active_season: int,
        team_name: str,
        universe_lineups: dict[int, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        roster_ids = list(dict.fromkeys(str(value) for value in (roster_ids or [])))
        roster = universe[universe["asset_id"].isin(roster_ids)].drop_duplicates("asset_id").copy()
        lineups = {
            horizon: self._manager_lineup(roster, horizon, slots)
            for horizon in (1, 2, 3)
        }
        all_lineups = universe_lineups or {
            horizon: self._manager_lineup(universe, horizon, slots)
            for horizon in (1, 2, 3)
        }
        counts = roster["position"].astype(str).str.upper().value_counts().to_dict() if not roster.empty else {}
        needs = []
        for position in ("QB", "RB", "WR", "TE"):
            missing = max(slots.get(position, 0) - int(counts.get(position, 0)), 0)
            if missing:
                needs.append({
                    "position": position,
                    "missing": missing,
                    "label": f"{position} depth",
                })
        age_values = pd.to_numeric(roster.get("current_age"), errors="coerce").dropna()
        value_weights = pd.to_numeric(roster.get("dynasty_value_points"), errors="coerce").fillna(0.0).clip(lower=0.0)
        age_frame = pd.DataFrame({
            "age": pd.to_numeric(roster.get("current_age"), errors="coerce"),
            "value": value_weights,
        }).dropna(subset=["age"])
        weighted_value_total = float(age_frame["value"].sum()) if not age_frame.empty else 0.0
        value_rated_age = (
            float((age_frame["age"] * age_frame["value"]).sum() / weighted_value_total)
            if weighted_value_total > 0 else age_values.mean() if not age_values.empty else None
        )
        value_age_delta = value_rated_age - age_values.mean() if value_rated_age is not None and not age_values.empty else None
        young_value_share = None
        if weighted_value_total > 0 and not age_frame.empty:
            young_value_share = float(age_frame.loc[age_frame["age"].lt(25), "value"].sum() / weighted_value_total)
        active_roster = roster[roster["asset_type"].eq("nfl_player")] if not roster.empty else roster
        older_assets = active_roster[
            pd.to_numeric(active_roster.get("current_age"), errors="coerce").ge(29)
        ].sort_values("dynasty_value_points", ascending=False)
        young_assets = roster[
            pd.to_numeric(roster.get("current_age"), errors="coerce").lt(25)
            | roster["asset_type"].eq("prospect")
        ] if not roster.empty else roster
        manual_starter_ids = list(dict.fromkeys(str(value) for value in (starters_raw or [])))
        manual_starter_ids = [asset_id for asset_id in manual_starter_ids if asset_id in set(roster["asset_id"].astype(str))]
        starter_mode = "MANUAL" if manual_starter_ids else "AUTO"
        starter_ids = manual_starter_ids or [player["asset_id"] for player in lineups[1]["players"]]
        starter_frame = roster[roster["asset_id"].astype(str).isin(starter_ids)].copy()
        bench_frame = roster[~roster["asset_id"].astype(str).isin(starter_ids)].copy()
        projected_lineups = (
            {horizon: self._manager_lineup(starter_frame, horizon, slots) for horizon in (1, 2, 3)}
            if starter_mode == "MANUAL" else lineups
        )
        bench_lineups = {
            horizon: self._manager_lineup(bench_frame, horizon, slots)
            for horizon in (1, 2, 3)
        }
        coverage = projected_lineups[1]["coverage"]
        strength_ratio = projected_lineups[1]["score"] / max(all_lineups[1]["score"], 1.0)
        future_ratio = (
            (projected_lineups[2]["score"] + projected_lineups[3]["score"])
            / max(projected_lineups[1]["score"] * 2.0, 1.0)
        )
        contender_threshold = 0.62 + 0.01 * (league_size - 12)
        if roster.empty:
            phase = "SETUP"
            phase_label = "Build your roster"
            phase_reason = "Assign assets to this team to generate a diagnosis."
        elif strength_ratio >= contender_threshold and coverage >= 0.80:
            phase = "CONTENDER"
            phase_label = "Contender"
            phase_reason = "The projected starting lineup is strong enough to consolidate depth."
        elif future_ratio >= 1.08 or (len(young_assets) / max(len(roster), 1)) >= 0.55:
            phase = "REBUILD"
            phase_label = "Rebuild"
            phase_reason = "The roster is tilted toward future value; protect growth and convert older points into picks."
        else:
            phase = "RETOOL"
            phase_label = "Retool"
            phase_reason = "The roster has a usable core but needs targeted upgrades."
        picks = self._manager_picks(picks_raw, active_season + 1)
        recommendations: list[dict[str, Any]] = []
        if needs:
            need = needs[0]
            recommendations.append({
                "type": "NEED",
                "title": f"Address {need['position']} depth",
                "body": f"Short approximately {need['missing']} starter slot{'s' if need['missing'] != 1 else ''} at {need['position']}.",
                "tone": "risk",
            })
        if phase == "CONTENDER":
            recommendations.append({
                "type": "POSTURE",
                "title": "Consolidate for points",
                "body": "Shop depth and uncertain assets for one reliable starter at a position of need.",
                "tone": "positive",
            })
        elif phase == "REBUILD":
            recommendations.append({
                "type": "POSTURE",
                "title": "Protect the runway",
                "body": "Prioritize young ascending assets and future firsts over short-term points.",
                "tone": "warning",
            })
        elif not roster.empty:
            recommendations.append({
                "type": "POSTURE",
                "title": "Make one targeted upgrade",
                "body": "Keep the core intact and use the weakest starter slot as the trade target.",
                "tone": "positive",
            })
        for _, row in older_assets.head(2).iterrows():
            recommendations.append({
                "type": "SELL",
                "title": f"Shop {row.get('athlete_name')}",
                "body": f"Age {_number(row.get('current_age'), 1)} with {_number(row.get('predicted_y1'), 0)} projected Y1 points.",
                "tone": "warning",
                "asset_id": row.get("asset_id"),
            })
        team_payload = {
            "name": team_name,
            "phase": phase,
            "phase_label": phase_label,
            "phase_reason": phase_reason,
            "roster_size": int(len(roster)),
            "pick_value": sum(float(pick["value"]) for pick in picks),
            "starter_coverage": coverage,
            "starter_mode": starter_mode,
            "starter_ids": starter_ids,
            "strength_ratio": strength_ratio,
            "average_age": age_values.mean() if not age_values.empty else None,
            "value_rated_age": value_rated_age,
            "value_age_delta": value_age_delta,
            "young_value_share": young_value_share,
            "young_asset_share": len(young_assets) / max(len(roster), 1),
            "lineup": {
                f"y{horizon}": {
                    "score": projected_lineups[horizon]["score"],
                    "coverage": projected_lineups[horizon]["coverage"],
                    "players": projected_lineups[horizon]["players"],
                }
                for horizon in (1, 2, 3)
            },
            "auto_lineup": {
                f"y{horizon}": {
                    "score": lineups[horizon]["score"],
                    "coverage": lineups[horizon]["coverage"],
                    "players": lineups[horizon]["players"],
                }
                for horizon in (1, 2, 3)
            },
            "bench_lineup": {
                f"y{horizon}": {
                    "score": bench_lineups[horizon]["score"],
                    "coverage": bench_lineups[horizon]["coverage"],
                    "players": bench_lineups[horizon]["players"],
                }
                for horizon in (1, 2, 3)
            },
            "position_counts": {
                position: int(counts.get(position, 0))
                for position in ("QB", "RB", "WR", "TE")
            },
            "needs": needs,
            "settings": {"league_size": league_size, **slots},
        }
        return {
            "team": team_payload,
            "roster": [_clean_record(row.to_dict()) for _, row in roster.sort_values("dynasty_value_points", ascending=False).iterrows()],
            "picks": picks,
            "starter_ids": starter_ids,
            "starter_mode": starter_mode,
            "recommendations": recommendations,
        }

    @staticmethod
    def _manager_trade_pick_asset(pick: dict[str, Any], owner_id: str, owner_name: str) -> dict[str, Any]:
        pick_key = f"{pick.get('year')}:{pick.get('round')}:{pick.get('tier')}:{pick.get('slot') or 'range'}"
        value = float(pick.get("value") or 0.0)
        return {
            "asset_id": f"pick:{owner_id}:{pick_key}",
            "asset_type": "pick",
            "athlete_name": pick.get("label") or "Future pick",
            "label": pick.get("label") or "Future pick",
            "position": "PICK",
            "team": owner_name,
            "year": pick.get("year"),
            "round": pick.get("round"),
            "tier": pick.get("tier"),
            "slot": pick.get("slot"),
            "dynasty_value_points": value,
            "model_value": value,
            "market_value": value,
            "market_proxy": True,
        }

    @staticmethod
    def _manager_trade_player_assets(frame: pd.DataFrame, limit: int = 12) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        candidates: list[pd.DataFrame] = []
        for column in ("dynasty_value_points", "predicted_y1", "predicted_y3"):
            if column in frame.columns:
                candidates.append(frame.sort_values(column, ascending=False, na_position="last").head(limit))
        if not candidates:
            candidates = [frame.head(limit)]
        selected = pd.concat(candidates, ignore_index=True).drop_duplicates("asset_id")
        selected = selected.sort_values("dynasty_value_points", ascending=False, na_position="last").head(limit)
        assets = []
        for _, row in selected.iterrows():
            model_value_raw = pd.to_numeric(row.get("dynasty_value_points"), errors="coerce")
            model_value = float(model_value_raw) if pd.notna(model_value_raw) else 0.0
            market_value = pd.to_numeric(row.get("market_equivalent_value"), errors="coerce")
            market_percentile = pd.to_numeric(row.get("market_consensus_percentile"), errors="coerce")
            has_market = pd.notna(market_value) and pd.notna(market_percentile)
            assets.append({
                "asset_id": str(row.get("asset_id")),
                "asset_type": str(row.get("asset_type") or "nfl_player"),
                "athlete_name": row.get("athlete_name"),
                "label": row.get("athlete_name"),
                "position": row.get("position"),
                "team": row.get("team"),
                "model_value": model_value,
                "market_value": float(market_value) if has_market else model_value,
                "market_proxy": not has_market,
                "row": row.to_dict(),
            })
        return assets

    @staticmethod
    def _manager_trade_packages(assets: list[dict[str, Any]], max_size: int = 3) -> list[dict[str, Any]]:
        packages = []
        for size in range(1, max_size + 1):
            for combo in combinations(assets, size):
                model_value = sum(float(asset.get("model_value") or 0.0) for asset in combo)
                market_value = sum(float(asset.get("market_value") or 0.0) for asset in combo)
                if model_value <= 0.0:
                    continue
                packages.append({
                    "assets": list(combo),
                    "model_value": model_value,
                    "market_value": market_value,
                    "market_proxy_count": sum(bool(asset.get("market_proxy")) for asset in combo),
                })
        return packages

    @staticmethod
    def _manager_package_names(package: dict[str, Any]) -> str:
        return ", ".join(str(asset.get("label") or asset.get("athlete_name") or "Asset") for asset in package.get("assets", []))

    @staticmethod
    def _manager_trade_asset_payload(asset: dict[str, Any]) -> dict[str, Any]:
        fields = (
            "asset_id", "asset_type", "athlete_name", "label", "position", "team",
            "year", "round", "tier", "slot", "model_value", "market_value", "market_proxy",
        )
        return {field: asset.get(field) for field in fields if asset.get(field) is not None}

    def _manager_trade_candidates(
        self,
        universe: pd.DataFrame,
        roster: pd.DataFrame,
        picks: list[dict[str, Any]],
        owner_id: str,
        owner_name: str,
    ) -> list[dict[str, Any]]:
        # Keep the package search bounded for full-roster leagues. The pool is
        # intentionally focused on each team's highest-value movable assets;
        # the lineup/waiver tools cover the long tail more efficiently.
        player_assets = self._manager_trade_player_assets(roster, limit=8)
        pick_assets = [self._manager_trade_pick_asset(pick, owner_id, owner_name) for pick in picks]
        pick_assets.sort(key=lambda asset: float(asset.get("model_value") or 0.0), reverse=True)
        return player_assets + pick_assets[:6]

    def _manager_market_value_curve(self, universe: pd.DataFrame) -> None:
        """Map market percentiles onto the model's value scale for package trades."""
        if universe.empty or "market_consensus_percentile" not in universe.columns:
            return
        values = pd.to_numeric(universe.get("dynasty_value_points"), errors="coerce").dropna().sort_values(ascending=False).to_numpy()
        if len(values) == 0:
            return
        percentiles = pd.to_numeric(universe["market_consensus_percentile"], errors="coerce")
        indices = (1.0 - percentiles.clip(0.0, 1.0)) * (len(values) - 1)
        mapped = pd.Series(np.nan, index=universe.index, dtype=float)
        valid = indices.notna()
        mapped.loc[valid] = np.interp(indices.loc[valid].to_numpy(), np.arange(len(values)), values)
        universe["market_equivalent_value"] = mapped

    def _manager_market_frame(self, universe: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        available_sources = [item["source"] for item in self.market_source_status()["sources"] if item["available"]]
        if not available_sources:
            return universe, []
        enriched, _ = self._attach_market_comparisons(universe, available_sources)
        self._manager_market_value_curve(enriched)
        return enriched, available_sources

    def league_manager(self, payload: dict[str, Any]) -> dict[str, Any]:
        active_board = self.active_model.get("board", pd.DataFrame())
        metrics = self.active_model.get("metrics", {})
        active_season = int(metrics.get("as_of_season", active_board["nfl_season"].max() if not active_board.empty else 2025))
        try:
            prospect_season = int(payload.get("prospect_season", max(self.available_model_seasons or [2026])))
        except (TypeError, ValueError):
            prospect_season = max(self.available_model_seasons or [2026])
        prospect_season = prospect_season if prospect_season in self.model else max(self.available_model_seasons or [2026])
        prospect_model = str(payload.get("prospect_model", "pre_draft")).lower()
        settings = payload.get("settings") or {}
        params = {str(key): str(value) for key, value in settings.items()}
        slots = self._manager_slots(params)
        try:
            league_size = max(4, int(settings.get("teams", settings.get("league_size", 12))))
        except (TypeError, ValueError):
            league_size = 12
        universe = self._manager_asset_universe(prospect_season, prospect_model)
        if universe.empty:
            return {"league": {}, "active_team": {}, "overview": [], "trades": [], "draft": [], "warnings": ["No dynasty asset universe is available."]}
        universe, market_sources = self._manager_market_frame(universe)
        raw_teams = payload.get("teams") or []
        teams: list[dict[str, Any]] = []
        seen_team_ids: set[str] = set()
        for index, raw_team in enumerate(raw_teams):
            if not isinstance(raw_team, dict):
                continue
            team_id = str(raw_team.get("id") or f"team-{index + 1}")
            if team_id in seen_team_ids:
                continue
            seen_team_ids.add(team_id)
            raw_starters = raw_team.get("starters") or raw_team.get("starting_lineup") or []
            if isinstance(raw_starters, str):
                raw_starters = [raw_starters]
            teams.append({
                "id": team_id,
                "name": str(raw_team.get("name") or f"Team {index + 1}"),
                "roster": [str(value) for value in (raw_team.get("roster") or [])],
                "picks": raw_team.get("picks") or [],
                "starters": [str(value) for value in raw_starters],
            })
        if not teams:
            teams = [{"id": f"team-{index + 1}", "name": f"Team {index + 1}", "roster": [], "picks": [], "starters": []} for index in range(league_size)]
        if len(teams) != league_size:
            league_size = len(teams)
        valid_assets = set(universe["asset_id"].astype(str))
        owner_by_asset: dict[str, str] = {}
        warnings: list[str] = []
        snapshots: dict[str, dict[str, Any]] = {}
        clean_teams: list[dict[str, Any]] = []
        universe_lineups = {
            horizon: self._manager_lineup(universe, horizon, slots)
            for horizon in (1, 2, 3)
        }
        for team in teams:
            roster_ids = []
            for asset_id in team["roster"]:
                if asset_id not in valid_assets:
                    warnings.append(f"{team['name']}: {asset_id} is not in the current asset universe.")
                    continue
                if asset_id in owner_by_asset:
                    warnings.append(f"{asset_id} appears on both {owner_by_asset[asset_id]} and {team['name']}; kept on {owner_by_asset[asset_id]}.")
                    continue
                owner_by_asset[asset_id] = team["id"]
                roster_ids.append(asset_id)
            clean_starters = [asset_id for asset_id in team["starters"] if asset_id in roster_ids]
            clean_team = {**team, "roster": roster_ids, "starters": clean_starters}
            clean_teams.append(clean_team)
            snapshots[team["id"]] = self._manager_team_snapshot(
                universe,
                roster_ids,
                team["picks"],
                clean_starters,
                slots,
                league_size,
                active_season,
                team["name"],
                universe_lineups,
            )
        active_team_id = str(payload.get("active_team_id") or payload.get("activeTeamId") or clean_teams[0]["id"])
        if active_team_id not in snapshots:
            active_team_id = clean_teams[0]["id"]
        overview = []
        for team in clean_teams:
            snapshot = snapshots[team["id"]]
            team_data = snapshot["team"]
            overview.append({
                "team_id": team["id"],
                "team_name": team["name"],
                "phase": team_data["phase"],
                "roster_size": team_data["roster_size"],
                "y1_score": team_data["lineup"]["y1"]["score"],
                "y3_score": team_data["lineup"]["y3"]["score"],
                "coverage": team_data["starter_coverage"],
                "average_age": team_data["average_age"],
                "value_rated_age": team_data["value_rated_age"],
                "value_age_delta": team_data["value_age_delta"],
                "young_value_share": team_data["young_value_share"],
                "pick_value": team_data["pick_value"],
                "needs": [need["position"] for need in team_data["needs"]],
            })
        active_snapshot = snapshots[active_team_id]
        active_roster_ids = next(team["roster"] for team in clean_teams if team["id"] == active_team_id)
        active_frame = universe[universe["asset_id"].isin(active_roster_ids)].copy()
        team_frames = {
            team["id"]: universe[universe["asset_id"].isin(team["roster"])].copy()
            for team in clean_teams
        }
        active_needs = {need["position"] for need in active_snapshot["team"]["needs"]}
        active_team = next(team for team in clean_teams if team["id"] == active_team_id)
        active_picks = self._manager_picks(active_team["picks"], active_season + 1)
        include_trades = payload.get("include_trades", True) not in (False, "false", "0", 0)
        active_trade_assets = self._manager_trade_candidates(
            universe, active_frame, active_picks, active_team_id, active_team["name"]
        ) if include_trades else []
        active_packages = self._manager_trade_packages(active_trade_assets, max_size=3)
        # Search high-value asks first. A bounded search keeps the endpoint
        # responsive without changing the advertised 1-to-3 asset range.
        active_packages.sort(key=lambda package: package["model_value"], reverse=True)
        active_baseline = active_snapshot["team"].get("auto_lineup", active_snapshot["team"]["lineup"])
        trades: list[dict[str, Any]] = []
        evaluated_pairs = 0
        # Lineup scoring is the expensive part of the trade search. The UI
        # only surfaces the top twelve deals, so a small per-partner budget is
        # enough to find useful 1-to-3 asset combinations without making a
        # roster refresh wait on thousands of equivalent packages.
        max_pairs_per_partner = 96
        max_total_pairs = 800
        for partner in clean_teams:
            if not include_trades:
                break
            if partner["id"] == active_team_id:
                continue
            partner_frame = team_frames[partner["id"]]
            partner_picks = self._manager_picks(partner["picks"], active_season + 1)
            partner_trade_assets = self._manager_trade_candidates(
                universe, partner_frame, partner_picks, partner["id"], partner["name"]
            )
            partner_packages = self._manager_trade_packages(partner_trade_assets, max_size=3)
            if not partner_packages:
                continue
            partner_packages.sort(key=lambda package: package["model_value"])
            partner_model_values = [package["model_value"] for package in partner_packages]
            partner_snapshot = snapshots[partner["id"]]
            partner_baseline = partner_snapshot["team"].get("auto_lineup", partner_snapshot["team"]["lineup"])
            partner_pairs_evaluated = 0
            partner_trade_count = 0
            for give_package in active_packages:
                target = give_package["model_value"]
                left = bisect_left(partner_model_values, target * 0.35)
                right = bisect_right(partner_model_values, target * 1.80)
                nearby_packages = sorted(
                    partner_packages[left:right],
                    key=lambda package: abs(package["model_value"] - target),
                )[:8]
                give_ids = {asset["asset_id"] for asset in give_package["assets"]}
                for receive_package in nearby_packages:
                    receive_ids = {asset["asset_id"] for asset in receive_package["assets"]}
                    model_delta = receive_package["model_value"] - give_package["model_value"]
                    model_edge_threshold = max(4.0, give_package["model_value"] * 0.015)
                    if model_delta < model_edge_threshold:
                        continue
                    if give_ids & receive_ids:
                        continue
                    market_delta = receive_package["market_value"] - give_package["market_value"]
                    market_relative_gap = abs(market_delta) / max(receive_package["market_value"], give_package["market_value"], 1.0)
                    if market_relative_gap > 0.16:
                        continue
                    evaluated_pairs += 1
                    partner_pairs_evaluated += 1
                    if evaluated_pairs > max_total_pairs or partner_pairs_evaluated > max_pairs_per_partner:
                        break
                    active_after = active_frame[
                        ~active_frame["asset_id"].astype(str).isin({asset["asset_id"] for asset in give_package["assets"] if asset.get("row")})
                    ].copy()
                    incoming_rows = [asset["row"] for asset in receive_package["assets"] if asset.get("row")]
                    if incoming_rows:
                        active_after = pd.concat([active_after, pd.DataFrame(incoming_rows)], ignore_index=True)
                    partner_after = partner_frame[
                        ~partner_frame["asset_id"].astype(str).isin({asset["asset_id"] for asset in receive_package["assets"] if asset.get("row")})
                    ].copy()
                    outgoing_rows = [asset["row"] for asset in give_package["assets"] if asset.get("row")]
                    if outgoing_rows:
                        partner_after = pd.concat([partner_after, pd.DataFrame(outgoing_rows)], ignore_index=True)
                    active_y1_after = self._manager_lineup_score(active_after, 1, slots)
                    active_y3_after = self._manager_lineup_score(active_after, 3, slots)
                    partner_y1_after = self._manager_lineup_score(partner_after, 1, slots)
                    partner_y3_after = self._manager_lineup_score(partner_after, 3, slots)
                    active_delta_y1 = active_y1_after - active_baseline["y1"]["score"]
                    active_delta_y3 = active_y3_after - active_baseline["y3"]["score"]
                    partner_delta_y1 = partner_y1_after - partner_baseline["y1"]["score"]
                    partner_delta_y3 = partner_y3_after - partner_baseline["y3"]["score"]
                    market_fairness = max(0.0, 1.0 - market_relative_gap / 0.16)
                    market_proxy_count = give_package["market_proxy_count"] + receive_package["market_proxy_count"]
                    score = model_delta + 0.35 * max(active_delta_y1, 0.0) + 0.12 * max(active_delta_y3, 0.0) + 0.10 * max(partner_delta_y1, 0.0) + market_fairness * 8.0
                    give_payload = [self._manager_trade_asset_payload(asset) for asset in give_package["assets"]]
                    receive_payload = [self._manager_trade_asset_payload(asset) for asset in receive_package["assets"]]
                    trades.append({
                        "score": score,
                        "partner_team_id": partner["id"],
                        "partner_team_name": partner["name"],
                        "give": give_payload,
                        "receive": receive_payload,
                        "give_assets": give_payload,
                        "receive_assets": receive_payload,
                        "give_count": len(give_payload),
                        "receive_count": len(receive_payload),
                        "model_value_delta": model_delta,
                        "market_value_delta": market_delta,
                        "active_delta_y1": active_delta_y1,
                        "active_delta_y3": active_delta_y3,
                        "partner_delta_y1": partner_delta_y1,
                        "partner_delta_y3": partner_delta_y3,
                        "fairness": market_fairness,
                        "market_fairness": market_fairness,
                        "market_relative_gap": market_relative_gap,
                        "market_proxy_count": market_proxy_count,
                        "market_sources": market_sources,
                        "rationale": (
                            f"Model gains {model_delta:.1f} value points while the market package gap is "
                            f"{market_relative_gap * 100:.0f}%. Adds {active_delta_y1:.1f} projected Y1 lineup points."
                        ),
                    })
                    partner_trade_count += 1
                if evaluated_pairs > max_total_pairs:
                    break
                # The nearby packages are already ordered by model proximity;
                # after enough fair pairs, further combinations add little
                # signal and make full-league refreshes unnecessarily slow.
                if partner_pairs_evaluated >= max_pairs_per_partner or partner_trade_count >= max_pairs_per_partner:
                    break
            if evaluated_pairs > max_total_pairs:
                break
        unique_trade_keys = set()
        deduped_trades = []
        partner_counts: dict[str, int] = {}
        give_anchor_counts: dict[str, int] = {}
        receive_anchor_counts: dict[str, int] = {}
        selected_asset_sets: list[tuple[str, set[str], set[str]]] = []
        for trade in sorted(trades, key=lambda item: item["score"], reverse=True):
            give_assets = trade["give_assets"]
            receive_assets = trade["receive_assets"]
            give_ids = {asset["asset_id"] for asset in give_assets}
            receive_ids = {asset["asset_id"] for asset in receive_assets}
            key = (
                trade["partner_team_id"],
                tuple(sorted(give_ids)),
                tuple(sorted(receive_ids)),
            )
            if key in unique_trade_keys:
                continue
            partner_id = trade["partner_team_id"]
            give_anchor = max(give_assets, key=lambda asset: float(asset.get("model_value") or 0.0))["asset_id"]
            receive_anchor = max(receive_assets, key=lambda asset: float(asset.get("model_value") or 0.0))["asset_id"]
            concept_key = (partner_id, give_anchor, receive_anchor)
            if concept_key in unique_trade_keys:
                continue
            if partner_counts.get(partner_id, 0) >= 2:
                continue
            if give_anchor_counts.get(give_anchor, 0) >= 2 or receive_anchor_counts.get(receive_anchor, 0) >= 2:
                continue
            too_similar = False
            for selected_partner, selected_give, selected_receive in selected_asset_sets:
                if selected_partner != partner_id:
                    continue
                give_overlap = len(give_ids & selected_give) / max(min(len(give_ids), len(selected_give)), 1)
                receive_overlap = len(receive_ids & selected_receive) / max(min(len(receive_ids), len(selected_receive)), 1)
                combined_overlap = len((give_ids | receive_ids) & (selected_give | selected_receive)) / max(min(len(give_ids | receive_ids), len(selected_give | selected_receive)), 1)
                if (give_overlap >= 0.67 and receive_overlap >= 0.67) or combined_overlap >= 0.80:
                    too_similar = True
                    break
            if too_similar:
                continue
            unique_trade_keys.add(key)
            unique_trade_keys.add(concept_key)
            deduped_trades.append(trade)
            partner_counts[partner_id] = partner_counts.get(partner_id, 0) + 1
            give_anchor_counts[give_anchor] = give_anchor_counts.get(give_anchor, 0) + 1
            receive_anchor_counts[receive_anchor] = receive_anchor_counts.get(receive_anchor, 0) + 1
            selected_asset_sets.append((partner_id, give_ids, receive_ids))
            if len(deduped_trades) >= 12:
                break
        available_assets = universe[~universe["asset_id"].isin(set(owner_by_asset))].copy()
        available_prospects = available_assets[available_assets["asset_type"].eq("prospect")].copy()
        if not available_prospects.empty:
            available_prospect_values = pd.to_numeric(
                available_prospects["dynasty_value_points"], errors="coerce"
            ).fillna(0.0)
            available_prospects["model_rank"] = available_prospect_values.rank(
                method="first", ascending=False
            ).astype(int)
            # Keep the displayed recommendation score interpretable: model
            # rank #1 is 100, rank #30 is 70, and ranks beyond 100 are zero.
            # The actual rank is also returned explicitly beside the score.
            available_prospects["model_rank_score"] = (
                101.0 - available_prospects["model_rank"]
            ).clip(lower=0.0, upper=100.0)
        needs_for_draft = active_needs
        draft: list[dict[str, Any]] = []
        active_team = next(team for team in clean_teams if team["id"] == active_team_id)
        active_picks = self._manager_picks(active_team["picks"], active_season + 1)
        for pick in active_picks:
            candidates = available_prospects.copy()
            model_window = self._manager_model_pick_window(pick, team_size=league_size)
            if model_window and not candidates.empty:
                model_rank = pd.to_numeric(candidates["model_rank"], errors="coerce")
                in_window = model_rank.ge(float(model_window["lower"])) & model_rank.le(float(model_window["upper"]))
                # Keep the requested window as the anchor, while giving the
                # manager a few adjacent model ranks as alternatives. This
                # is deliberately model-only; no external mock ADP can move
                # a player into or out of the recommendation set.
                adjacent_buffer = 2.0
                adjacent_window = model_rank.ge(max(1.0, float(model_window["lower"]) - adjacent_buffer)) & model_rank.le(
                    float(model_window["upper"]) + adjacent_buffer
                )
                if bool(adjacent_window.any()):
                    candidates = candidates[adjacent_window].copy()
                    candidates["model_window_status"] = np.where(
                        candidates["model_rank"].between(float(model_window["lower"]), float(model_window["upper"])),
                        "IN MODEL WINDOW",
                        "ADJACENT MODEL RANK",
                    )
                else:
                    candidates["model_window_status"] = "MODEL ONLY"
            else:
                candidates["model_window_status"] = "MODEL ONLY"
            candidates["fit_bonus"] = candidates["position"].astype(str).str.upper().isin(needs_for_draft).astype(float) * 8.0
            candidates["draft_score"] = candidates["model_rank_score"] + candidates["fit_bonus"]
            suggestions = []
            for _, row in candidates.sort_values("draft_score", ascending=False).head(5).iterrows():
                model_rank = int(row.get("model_rank")) if pd.notna(row.get("model_rank")) else None
                if model_window and model_rank is not None:
                    reason = f"Model ranks #{model_rank} for the {model_window['label']} window."
                else:
                    reason = "Best remaining model value."
                if str(row.get("position")).upper() in needs_for_draft:
                    reason += " Fills a current positional need."
                suggestions.append({
                    "asset_id": row.get("asset_id"),
                    "athlete_name": row.get("athlete_name"),
                    "position": row.get("position"),
                    "school": row.get("team"),
                    "dynasty_value_points": row.get("dynasty_value_points"),
                    "draft_score": row.get("draft_score"),
                    "model_rank_score": row.get("model_rank_score"),
                    "model_rank": row.get("model_rank"),
                    "model_window_status": row.get("model_window_status"),
                    "grade": row.get("position_grade"),
                    "uncertainty": row.get("uncertainty_band"),
                    "reason": reason,
                })
            draft.append({"pick": pick, "model_window": model_window, "suggestions": _safe_value(suggestions)})
        active_targets = available_assets if not active_needs else available_assets[
            available_assets["position"].astype(str).str.upper().isin(active_needs)
        ]
        targets = [_clean_record(row.to_dict()) for _, row in active_targets.sort_values("dynasty_value_points", ascending=False).head(8).iterrows()]
        waiver_adds = self._manager_waiver_adds(available_assets, active_frame, slots)
        pick_board: dict[str, list[dict[str, Any]]] = {}
        tier_order = {"exact": 0, "early": 1, "mid": 2, "late": 3}
        for team in clean_teams:
            for pick in self._manager_picks(team["picks"], active_season + 1):
                item = {**pick, "team_id": team["id"], "team_name": team["name"]}
                pick_board.setdefault(str(pick["year"]), []).append(item)
        for year, picks in pick_board.items():
            picks.sort(key=lambda pick: (
                int(pick.get("round") or 99),
                tier_order.get(str(pick.get("tier") or "mid"), 9),
                int(pick.get("slot") or 99),
                str(pick.get("team_name") or ""),
            ))
        return _clean_record({
            "league": {
                "name": str(payload.get("league_name") or payload.get("leagueName") or "My dynasty league"),
                "teams": len(clean_teams),
                "active_team_id": active_team_id,
                "active_season": active_season,
                "prospect_season": prospect_season,
                "prospect_model": prospect_model,
                "rostered_assets": len(owner_by_asset),
                "universe_assets": len(universe),
            },
            "teams": clean_teams,
            "active_team": active_snapshot,
            "overview": overview,
            "trades": deduped_trades,
            "draft": draft,
            "targets": targets,
            "waiver_adds": waiver_adds,
            "pick_board": pick_board,
            "draft_market": {
                "available": False,
                "mode": "model-only",
                "reason": "External mock drafts are temporarily excluded from draft recommendations.",
                "year": 2027,
            },
            "trade_market": {
                "sources": market_sources,
                "mode": "model-positive / market-fair",
                "max_package_size": 3,
                "market_fairness_tolerance": 0.16,
                "deferred": not include_trades,
            },
            "trade_analysis_deferred": not include_trades,
            "warnings": warnings[:25],
        })

    def prospects_base(self, params: dict[str, str]) -> dict[str, Any]:
        """Return the complete prospect dataset before table-view transforms."""
        base_params = dict(params)
        base_params.update({
            "pool": "all",
            "boarded_only": "false",
            "position": "ALL",
            "tier": "ALL",
            "q": "",
            "metric": "",
            "metric_min": "",
            "volume_field": "",
            "volume_min": "",
            # This is the one prospects sort path that intentionally returns
            # the complete prediction pool instead of the normal 500-row view.
            "sort": "position",
            "direction": "asc",
            "limit": "10000",
        })
        return self.prospects(base_params)

    def prospects(self, params: dict[str, str]) -> dict[str, Any]:
        default_season = max(self.available_model_seasons or [2026])
        try:
            season = int(params.get("season", default_season))
        except ValueError:
            season = default_season
        season = season if season in self.model else default_season
        pool = params.get("pool", "board").lower()
        boarded_only = pool == "boarded" or _truthy(params.get("boarded_only", "false"))
        position = params.get("position", "ALL").upper()
        tier = params.get("tier", "ALL")
        search = params.get("q", "").strip().lower()
        sort = params.get("sort", "grade").lower()
        direction = params.get("direction", "").lower()
        default_sort_directions = {
            "grade": "asc", "name": "asc", "position": "asc", "tier": "asc", "snapshot": "desc",
            "certainty": "asc",
        }
        if direction not in {"asc", "desc"}:
            direction = default_sort_directions.get(sort, "desc")
        metric = params.get("metric", "").lower()
        volume_field = params.get("volume_field", "").lower()
        try:
            metric_min = float(params["metric_min"]) if params.get("metric_min", "").strip() else None
        except ValueError:
            metric_min = None
        try:
            volume_min = float(params["volume_min"]) if params.get("volume_min", "").strip() else None
        except ValueError:
            volume_min = None
        model_mode = params.get("model", "pre_draft").lower()
        pipeline = params.get("pipeline", "rolling").lower()
        snapshot_stage = self._normalize_snapshot_stage(params.get("snapshot_stage", "latest"))

        artifact = self._artifact(season, model_mode)
        rolling_pipeline = pipeline == "rolling" and self.rolling_model.get("available")
        if rolling_pipeline:
            frame = self._rolling_predictions_for_view(season, snapshot_stage)
            from_prediction_pool = True
            response_summary = self.rolling_summary(season, snapshot_stage)
        else:
            # "Boarded only" is the user-maintained allowlist and should be able to
            # surface any eligible player, not just the smaller generated board.
            from_prediction_pool = pool == "all" or boarded_only
            if from_prediction_pool:
                frame = self._current_predictions(season, model_mode)
            else:
                frame = artifact["board"].copy()
            response_summary = self.model_summary(season, model_mode)
        if frame.empty:
            return {
                "season": season,
                "pool": pool,
                "boarded_only": boarded_only,
                "pipeline": "rolling" if rolling_pipeline else "v5",
                "snapshot_stage": snapshot_stage,
                "total": 0,
                "rows": [],
                "rank_scope": "filtered view",
                "rank_driver": "sample-adjusted draftability + position-normalized value + positional outlier bonus" if rolling_pipeline else "projected value",
                "filters": {
                    "sort": sort,
                    "direction": direction,
                    "metric": metric or None,
                    "metric_min": metric_min,
                    "volume_field": volume_field or None,
                    "volume_min": volume_min,
                },
                "summary": response_summary,
                "model_mode_requested": artifact["requested_mode"],
                "model_mode_effective": "rolling" if rolling_pipeline else artifact["effective_mode"],
                "model_mode_available": True if rolling_pipeline else artifact["post_draft_available"],
            }
        frame["player_id_key"] = frame["player_id"].map(_key)
        frame = self._attach_context(frame, season)
        if from_prediction_pool:
            frame = self._assign_prediction_ranks(frame, model_mode, combined=position == "ALL")
        frame = self._apply_boarded_filter(frame, season)
        if boarded_only:
            frame = frame[frame["is_boarded"]].copy()
        if position != "ALL":
            frame = frame[frame["final_position"].astype(str).str.upper().eq(position)]
        if tier != "ALL" and "board_tier" in frame:
            frame = frame[frame["board_tier"].astype(str).eq(tier)]
        if search:
            haystack = frame["athlete_name"].fillna("").astype(str) + " " + frame["school"].fillna("").astype(str)
            frame = frame[haystack.str.lower().str.contains(re.escape(search), na=False)]

        position_values = frame.get("final_position", frame.get("position", pd.Series("", index=frame.index))).astype(str).str.upper()

        def metric_values(name: str) -> pd.Series:
            columns = {
                "explosive_rate": "current_explosive_rate",
                "epa_play": "current_position_epa_per_play",
                "pass_epa_play": "current_pass_epa_per_play",
                "rush_epa_play": "current_rush_epa_per_play",
                "receiving_epa_play": "current_receiving_epa_per_play",
                "fp_per_game": "current_fp_per_game",
                "opportunity_per_game": "current_opportunity_per_game",
                "yards_per_opportunity": "current_yards_per_opportunity",
                "risk_adjusted_3yr": "risk_adjusted_score_3yr",
            }
            if name == "share":
                values = pd.to_numeric(frame.get("current_receiving_yard_share", pd.Series(np.nan, index=frame.index)), errors="coerce")
                values = values.where(~position_values.eq("QB"), pd.to_numeric(frame.get("current_pass_yard_share", pd.Series(np.nan, index=frame.index)), errors="coerce"))
                values = values.where(~position_values.eq("RB"), pd.to_numeric(frame.get("current_rush_yard_share", pd.Series(np.nan, index=frame.index)), errors="coerce"))
                return values
            column = columns.get(name, name if name in frame.columns else "")
            if not column:
                return pd.Series(np.nan, index=frame.index, dtype=float)
            return pd.to_numeric(frame[column], errors="coerce")

        volume_columns = {
            "games": "current_games",
            "opportunity": "current_opportunity",
            "pass_attempts": "pass_attempts",
            "pass_plays": "pass_play_count",
            "rush_attempts": "rush_attempts",
            "rush_plays": "rush_play_count",
            "targets": "targets",
            "target_plays": "target_play_count",
            "native_plays": "current_explosive_denominator",
            "receptions": "receptions",
            "pass_yards": "pass_yards",
            "rush_yards": "rush_yards",
            "receiving_yards": "receiving_yards",
        }
        if metric and metric_min is not None:
            metric_frame = metric_values(metric)
            frame = frame[metric_frame.ge(metric_min).fillna(False)].copy()
            position_values = frame.get("final_position", frame.get("position", pd.Series("", index=frame.index))).astype(str).str.upper()
        if volume_field and volume_min is not None and volume_field in volume_columns:
            volume_values = pd.to_numeric(frame.get(volume_columns[volume_field]), errors="coerce")
            frame = frame[volume_values.ge(volume_min).fillna(False)].copy()

        # Board rank is a display rank for the active view, not a permanent
        # rank from the unfiltered prediction pool. Recalculate after every
        # filter so position, tier, search, metric, and volume views each start
        # at #1 while preserving the model's ordering driver.
        if "combined_board_score" in frame.columns:
            board_score = pd.to_numeric(frame["combined_board_score"], errors="coerce")
        elif model_mode == "post_draft" and "post_draft_board_score_3yr" in frame.columns:
            board_score = pd.to_numeric(frame["post_draft_board_score_3yr"], errors="coerce")
        elif "primary_board_score_3yr" in frame.columns:
            board_score = pd.to_numeric(frame["primary_board_score_3yr"], errors="coerce")
        elif "predicted_confidence_adjusted_3yr" in frame.columns:
            board_score = pd.to_numeric(frame["predicted_confidence_adjusted_3yr"], errors="coerce")
        else:
            board_score = pd.Series(np.nan, index=frame.index, dtype=float)
        if board_score.notna().any():
            frame["board_rank"] = board_score.rank(method="first", ascending=False)
        elif "board_rank" in frame.columns:
            existing_board_rank = pd.to_numeric(frame["board_rank"], errors="coerce")
            frame["board_rank"] = existing_board_rank.rank(method="first", ascending=True)

        active_column = next(
            (column for column in ("conditional_active_score_3yr", "predicted_hgb_active_3yr") if column in frame.columns),
            None,
        )
        active_score = (
            pd.to_numeric(frame[active_column], errors="coerce")
            if active_column
            else pd.Series(np.nan, index=frame.index, dtype=float)
        )
        if active_score.notna().any():
            frame["active_rank"] = active_score.rank(method="first", ascending=False)
        elif "active_rank" in frame.columns:
            existing_active_rank = pd.to_numeric(frame["active_rank"], errors="coerce")
            frame["active_rank"] = existing_active_rank.rank(method="first", ascending=True)
        frame["rank_scope"] = "filtered view"

        ascending = direction == "asc"
        combined_sort = from_prediction_pool and position == "ALL" and "fantasy_grade_combined" in frame.columns
        if sort in {"explosive_rate", "epa_play", "pass_epa_play", "rush_epa_play", "receiving_epa_play", "fp_per_game", "opportunity_per_game", "yards_per_opportunity", "share"}:
            frame = frame.assign(_sort_metric=metric_values(sort)).sort_values("_sort_metric", ascending=ascending, na_position="last")
        elif sort == "projection":
            projection_column = "primary_board_score_3yr" if "primary_board_score_3yr" in frame.columns else "predicted_blend_hurdle_3yr"
            frame = frame.sort_values(projection_column, ascending=ascending, na_position="last")
        elif sort == "active":
            active_column = "conditional_active_score_3yr" if "conditional_active_score_3yr" in frame.columns else "predicted_hgb_active_3yr"
            frame = frame.sort_values(active_column, ascending=ascending, na_position="last")
        elif sort == "ceiling":
            ceiling_column = "fantasy_grade_ceiling" if "fantasy_grade_ceiling" in frame.columns else "fantasy_grade_ridge_hurdle"
            frame = frame.sort_values(ceiling_column, ascending=ascending, na_position="last")
        elif sort in {"model_grade", "grade_value"}:
            grade_column = (
                "combined_board_score"
                if from_prediction_pool and "combined_board_score" in frame.columns
                else "fantasy_grade_combined"
                if combined_sort
                else "fantasy_grade_active"
                if "fantasy_grade_active" in frame.columns
                else "fantasy_grade_absolute"
            )
            frame = frame.sort_values(grade_column, ascending=ascending, na_position="last")
        elif sort == "team_fpi":
            frame = frame.sort_values("team_fpi", ascending=ascending, na_position="last")
        elif sort == "draftability":
            draftability_column = "draftability_score" if "draftability_score" in frame.columns else "probability_hgb_drafted"
            frame = frame.sort_values(draftability_column, ascending=ascending, na_position="last")
        elif sort == "entry":
            entry_sort_column = (
                "probability_hgb_hurdle_entry_3yr"
                if rolling_pipeline and "probability_hgb_hurdle_entry_3yr" in frame
                else "probability_post_draft_entry_y1"
                if artifact["effective_mode"] == "post_draft" and "probability_post_draft_entry_y1" in frame
                else "probability_hgb_hurdle_entry_y1"
            )
            frame = frame.sort_values(entry_sort_column, ascending=ascending, na_position="last")
        elif sort == "position":
            # Keep the active board order inside each position. Without this
            # secondary key, pandas preserves the artifact's storage order,
            # which makes players appear to reshuffle when position is chosen.
            frame = frame.sort_values(
                ["final_position", "board_rank"],
                ascending=[ascending, True],
                na_position="last",
            )
        elif sort == "snapshot":
            frame = frame.sort_values("model_stage", ascending=ascending, na_position="last")
        elif sort == "tier":
            tier_order = {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3, "Monitor": 4, "Watch": 5}
            frame = frame.assign(_sort_metric=frame["board_tier"].map(tier_order).fillna(99)).sort_values("_sort_metric", ascending=ascending, na_position="last")
        elif sort == "certainty":
            frame = frame.sort_values("prediction_disagreement_3yr", ascending=ascending, na_position="last")
        elif sort == "name":
            frame = frame.sort_values("athlete_name", ascending=ascending, na_position="last")
        else:
            grade_column = "fantasy_grade_active" if "fantasy_grade_active" in frame.columns else "fantasy_grade_absolute"
            frame = frame.sort_values(["board_rank", grade_column], ascending=[ascending, False], na_position="last")
        frame = frame.drop(columns=["_sort_metric"], errors="ignore")

        # A grouped position view needs the complete result; otherwise the
        # 500-row safety cap can truncate the table inside the first position
        # (for example, all QB rows) and make the sort look incorrect.
        row_limit = len(frame) if sort == "position" and position == "ALL" else 500
        rows = [self._prospect_row(row, season) for _, row in frame.head(row_limit).iterrows()]
        combined_view = from_prediction_pool and position == "ALL" and "fantasy_grade_combined" in frame.columns
        grade_column = "fantasy_grade_combined" if combined_view else "fantasy_grade_active" if "fantasy_grade_active" in frame.columns else "fantasy_grade_absolute"
        grades = pd.to_numeric(frame.get(grade_column), errors="coerce")
        risk_scores = pd.to_numeric(frame["risk_adjusted_score_3yr"], errors="coerce") if "risk_adjusted_score_3yr" in frame else pd.Series(dtype=float)
        active_column = "conditional_active_score_3yr" if "conditional_active_score_3yr" in frame else "predicted_hgb_active_3yr"
        active_scores = pd.to_numeric(frame[active_column], errors="coerce") if active_column in frame else pd.Series(dtype=float)
        entry_column = (
            "probability_hgb_hurdle_entry_3yr"
            if rolling_pipeline and "probability_hgb_hurdle_entry_3yr" in frame
            else "probability_post_draft_entry_y1"
            if artifact["effective_mode"] == "post_draft" and "probability_post_draft_entry_y1" in frame
            else "probability_hgb_hurdle_entry_y1"
        )
        entry_probabilities = pd.to_numeric(frame[entry_column], errors="coerce") if entry_column in frame else pd.Series(dtype=float)
        ceiling_grades = pd.to_numeric(frame["fantasy_grade_ceiling"], errors="coerce") if "fantasy_grade_ceiling" in frame else pd.Series(dtype=float)
        current_fp = pd.to_numeric(frame["current_fp_per_game"], errors="coerce") if "current_fp_per_game" in frame else pd.Series(dtype=float)
        current_opportunity = pd.to_numeric(frame["current_opportunity_per_game"], errors="coerce") if "current_opportunity_per_game" in frame else pd.Series(dtype=float)
        current_epa = pd.to_numeric(frame["current_adj_epa_per_opportunity"], errors="coerce") if "current_adj_epa_per_opportunity" in frame else pd.Series(dtype=float)
        return {
            "season": season,
            "pool": pool,
            "boarded_only": boarded_only,
            "pipeline": "rolling" if rolling_pipeline else "v5",
            "snapshot_stage": snapshot_stage,
            "total": int(len(frame)),
            "rows": rows,
            "rank_scope": "filtered view",
            "rank_driver": (
                "sample-adjusted draftability + position-normalized value + positional outlier bonus"
                if rolling_pipeline
                else "projected value"
            ),
            "filters": {
                "sort": sort,
                "direction": direction,
                "metric": metric or None,
                "metric_min": metric_min,
                "volume_field": volume_field or None,
                "volume_min": volume_min,
            },
            "boarded_file": str(BOARDED_PLAYERS_PATH.relative_to(ROOT)),
            "summary": response_summary,
            "model_mode_requested": "rolling" if rolling_pipeline else artifact["requested_mode"],
            "model_mode_effective": "rolling" if rolling_pipeline else artifact["effective_mode"],
            "model_mode_available": True if rolling_pipeline else artifact["post_draft_available"],
            "view_stats": _clean_record({
                "avg_grade": grades.mean() if not grades.empty else None,
                "avg_risk_score": risk_scores.mean() if not risk_scores.empty else None,
                "avg_active_score": active_scores.mean() if not active_scores.empty else None,
                "avg_entry": entry_probabilities.mean() if not entry_probabilities.empty else None,
                "avg_draftability": pd.to_numeric(frame.get("draftability_score"), errors="coerce").mean() if "draftability_score" in frame else None,
                "avg_ceiling_grade": ceiling_grades.mean() if not ceiling_grades.empty else None,
                "avg_current_fp_per_game": current_fp.mean() if not current_fp.empty else None,
                "avg_current_opportunity_per_game": current_opportunity.mean() if not current_opportunity.empty else None,
                "avg_current_adj_epa_per_opportunity": current_epa.mean() if not current_epa.empty else None,
                "avg_current_position_epa_per_play": pd.to_numeric(frame.get("current_position_epa_per_play"), errors="coerce").mean() if "current_position_epa_per_play" in frame else None,
                "nfl_linked": int(frame.get("has_nfl_identity", pd.Series(dtype=bool)).map(_truthy).sum()) if "has_nfl_identity" in frame else 0,
                "tier_one": int(frame.get("board_tier", pd.Series(dtype=str)).astype(str).eq("Tier 1").sum()) if "board_tier" in frame else 0,
            }),
        }

    def historical_rookie_board(self, params: dict[str, str]) -> dict[str, Any]:
        payload = self.historical_rookie_artifact if isinstance(self.historical_rookie_artifact, dict) else {"classes": [], "rows": []}
        rows = pd.DataFrame(payload.get("rows", []))
        classes = [int(item.get("class_season")) for item in payload.get("classes", []) if item.get("class_season") is not None]
        if rows.empty or not classes:
            return {"classes": classes, "class_season": None, "total": 0, "rows": []}
        try:
            class_season = int(params.get("class_season", max(classes)))
        except (TypeError, ValueError):
            class_season = max(classes)
        if class_season not in classes:
            class_season = max(classes)
        rows = rows[pd.to_numeric(rows["class_season"], errors="coerce").eq(class_season)].copy()
        position = str(params.get("position", "ALL")).upper()
        status = str(params.get("status", "ALL")).upper()
        search = str(params.get("q", "")).strip().lower()
        sort = str(params.get("sort", "rank")).lower()
        direction = str(params.get("direction", "asc")).lower()
        model_mode = str(params.get("model", "pre_draft")).lower()
        capital_adjusted = model_mode in {"capital", "capital_adjusted", "post_draft"}
        if position != "ALL":
            rows = rows[rows["position"].astype(str).str.upper().eq(position)]
        if status == "DRAFTED":
            rows = rows[rows["drafted"].map(_truthy)]
        elif status == "UDFA":
            rows = rows[~rows["drafted"].map(_truthy)]
        elif status == "NFL_ENTRY":
            rows = rows[~rows["drafted"].map(_truthy) & (rows["nfl_entry_y1"].map(_truthy) | rows["nfl_entry_3yr"].map(_truthy))]
        elif status == "MODEL_UDFA":
            rows = rows[rows["historical_inclusion"].astype(str).eq("UDFA model watch")]
        if search:
            haystack = rows["athlete_name"].fillna("").astype(str) + " " + rows["school"].fillna("").astype(str)
            rows = rows[haystack.str.lower().str.contains(re.escape(search), na=False)]
        sort_columns = {
            "rank": "capital_board_rank" if capital_adjusted else "board_rank",
            "grade": "capital_adjusted_grade" if capital_adjusted else "historical_grade",
            "score": "capital_adjusted_score" if capital_adjusted else "primary_board_score_3yr",
            "entry": "capital_adjusted_entry_3yr" if capital_adjusted else "probability_hgb_hurdle_entry_3yr",
            "production": "current_fp_per_game", "share": "current_team_opportunity_share",
            "epa": "current_position_epa_per_play", "rookie": "nfl_ppg_y1", "y1_games": "nfl_games_y1",
            "three_year": "future_3yr_ppg", "three_year_games": "future_3yr_games",
            "current_nfl": "nfl_current_ppg",
            "position": "position", "name": "athlete_name", "draft": "draft_pick",
        }
        sort_column = sort_columns.get(sort, "board_rank")
        if sort == "current_nfl":
            rows["_nfl_current_ppg"] = rows.apply(
                lambda item: self.historical_in_progress_fields(item).get("nfl_current_ppg"), axis=1
            )
            sort_column = "_nfl_current_ppg"
        rows = rows.sort_values(sort_column, ascending=direction != "desc", na_position="last")
        if "_nfl_current_ppg" in rows:
            rows = rows.drop(columns=["_nfl_current_ppg"])
        if not self.headshots.empty and "player_id" in rows.columns:
            headshot_map = self.headshots.set_index("player_id_key")
            rows["player_id_key"] = rows["player_id"].map(_key)
            rows["headshot_url"] = rows["player_id_key"].map(headshot_map["headshot_url"])
            rows["headshot_alt"] = rows["player_id_key"].map(headshot_map["headshot_alt"])
        meta = next((item for item in payload.get("classes", []) if int(item.get("class_season", -1)) == class_season), {})
        return _clean_record({
            "classes": classes,
            "class_season": class_season,
            "total": int(len(rows)),
            "rows": [
                _clean_record({
                    **row.to_dict(),
                    **historical_outcome_fields(row),
                    **self.historical_in_progress_fields(row),
                })
                for _, row in rows.head(1000).iterrows()
            ],
            "filters": {"position": position, "status": status, "sort": sort, "direction": direction, "q": search, "model": model_mode},
            "meta": meta,
            "model_mode": "capital_adjusted" if capital_adjusted else "pre_draft",
            "capital_model_rows": int(rows.get("capital_model_available", pd.Series(dtype=bool)).map(_truthy).sum()) if "capital_model_available" in rows else 0,
            "model_version": payload.get("model_version"),
            "ranking_rule": payload.get("ranking_rule"),
            "undrafted_rule": payload.get("undrafted_rule"),
        })

    def historical_in_progress_fields(self, row: Any) -> dict[str, Any]:
        """Attach the current NFL season to a historical college player row."""
        season = self.weekly_trends_artifact.get("season")
        latest_week = self.weekly_trends_artifact.get("as_of_week")
        empty = {
            "nfl_current_available": False,
            "nfl_current_season": season,
            "nfl_current_latest_week": latest_week,
            "nfl_current_last_observed_week": None,
            "nfl_current_games": 0,
            "nfl_current_ppr": 0.0,
            "nfl_current_ppg": 0.0,
            "nfl_current_trend": None,
            "nfl_current_evaluation": None,
        }
        player_key = _key(row.get("player_id") if hasattr(row, "get") else None)
        if not player_key or self.linkage.empty or "player_id_key" not in self.linkage:
            return empty
        linked = self.linkage[self.linkage["player_id_key"].eq(player_key)]
        if linked.empty or "nfl_gsis_id" not in linked:
            return empty
        for nfl_id in linked["nfl_gsis_id"].dropna().tolist():
            trend = self.weekly_trends_by_player.get(_key(nfl_id))
            if not trend:
                continue
            return {
                "nfl_current_available": True,
                "nfl_current_player_id": trend.get("player_id"),
                "nfl_current_team": trend.get("team"),
                "nfl_current_season": trend.get("season", season),
                "nfl_current_latest_week": trend.get("latest_week", latest_week),
                "nfl_current_last_observed_week": trend.get("last_observed_week"),
                "nfl_current_games": trend.get("season_games"),
                "nfl_current_ppr": trend.get("season_ppr"),
                "nfl_current_ppg": trend.get("season_ppg"),
                "nfl_current_week_ppr": trend.get("current_week_ppr"),
                "nfl_current_last4_ppg": trend.get("last4_ppr_avg"),
                "nfl_current_trend": trend.get("production_trend"),
                "nfl_current_evaluation": trend.get("trend_evaluation"),
            }
        return empty

    def historical_rookie_profile(self, class_season: int, player_id: str, model_mode: str = "pre_draft") -> dict[str, Any] | None:
        """Build the standard profile payload for a historical board row."""
        raw_rows = self.historical_rookie_artifact.get("rows", []) if isinstance(self.historical_rookie_artifact, dict) else []
        matching = [
            row for row in raw_rows
            if int(row.get("class_season", -1)) == int(class_season)
            and _key(row.get("player_id")) == _key(player_id)
        ]
        if not matching:
            return None
        row = matching[0]
        outcome = historical_outcome_fields(row)
        current_nfl = self.historical_in_progress_fields(row)
        record = _clean_record({**row, **outcome, **current_nfl})
        capital_adjusted = str(model_mode).lower() in {"capital", "capital_adjusted", "post_draft"}
        grade_value = record.get("capital_adjusted_grade") if capital_adjusted else record.get("historical_grade")
        score_value = record.get("capital_adjusted_score") if capital_adjusted else record.get("primary_board_score_3yr")
        record.update({
            "is_snapshot_model": True,
            "snapshot_label": f"Walk-forward {int(class_season) + 1} draft evaluation",
            "fantasy_grade_active": grade_value,
            "fantasy_grade_combined": grade_value,
            "combined_board_score": score_value,
            "board_signal": "Historical walk-forward result",
            "primary_board_model": "historical_rookie_walk_forward",
            "predicted_hgb_active_3yr": record.get("predicted_snapshot_expected_3yr"),
            "predicted_hgb_hurdle_3yr": record.get("predicted_snapshot_expected_3yr"),
            "predicted_hgb_ceiling_3yr": record.get("predicted_snapshot_ceiling_3yr"),
            "probability_hgb_useful_y3": None,
        })
        profile = self.profile(str(player_id)) or {
            "identity": {}, "college": [], "nfl": [], "career": {},
        }
        identity = dict(profile.get("identity") or {})
        identity.update({
            "player_id": record.get("player_id"),
            "athlete_name": record.get("athlete_name"),
            "school": record.get("school") or identity.get("school"),
            "position": record.get("position"),
            "headshot_url": record.get("headshot_url") or identity.get("headshot_url"),
            "headshot_alt": record.get("headshot_alt") or identity.get("headshot_alt"),
        })
        profile["identity"] = identity
        return _clean_record({
            "historical": True,
            "historical_class_season": int(class_season),
            "season": int(class_season) + 1,
            "pipeline": "historical",
            "snapshot_stage": record.get("model_stage"),
            "prospect": record,
            "model": record,
            "profile": profile,
            "features": {},
            "historical_outcomes": outcome,
            "historical_current_nfl": current_nfl,
        })

    def prospect(
        self,
        season: int,
        player_id: str,
        model_mode: str = "pre_draft",
        pipeline: str = "rolling",
        snapshot_stage: str = "latest",
    ) -> dict[str, Any] | None:
        if pipeline.lower() == "rolling" and self.rolling_model.get("available"):
            snapshot_stage = self._normalize_snapshot_stage(snapshot_stage)
            rolling = self._rolling_predictions_for_view(season, snapshot_stage)
            player_key = _key(player_id)
            row_frame = rolling[rolling["player_id"].map(_key).eq(player_key)] if not rolling.empty else pd.DataFrame()
            if row_frame.empty:
                return None
            row = row_frame.iloc[0].copy()
            context = self._context_for_ids({player_key}, season)
            if not context.empty:
                for key, value in context.iloc[0].to_dict().items():
                    if key not in row or pd.isna(row.get(key)):
                        row[key] = value
            prospect = self._prospect_row(row, season)
            history_frame = self.rolling_model["predictions"].copy()
            history_frame = history_frame[history_frame["player_id"].map(_key).eq(player_key)].sort_values("season")
            school_by_season = (
                self.players[self.players["player_id_key"].eq(player_key)]
                .sort_values("season")
                .drop_duplicates("season", keep="last")
                .set_index("season")["school"]
                .to_dict()
                if not self.players.empty and "school" in self.players
                else {}
            )
            history_fields = [
                "season", "class_season", "snapshot_season", "snapshot_label", "college_year", "model_stage",
                "current_games", "current_fp_per_game", "current_opportunity", "current_opportunity_per_game",
                "current_yards_per_opportunity", "current_yards_per_attempt", "current_yards_per_carry",
                "current_yards_per_target", "current_adj_epa_per_opportunity", "current_position_epa_per_play",
                "current_pass_epa_per_play", "current_rush_epa_per_play", "current_receiving_epa_per_play",
                "current_explosive_plays", "current_explosive_denominator", "current_explosive_rate",
                "current_team_opportunity_share", "current_pass_yard_share", "current_rush_yard_share",
                "current_receiving_yard_share", "share_trend", "team_pass_rate", "team_opportunity_per_game",
                "team_fpi", "team_epa_offense", "team_epa_defense", "fantasy_grade_active",
                "probability_hgb_hurdle_entry_3yr", "predicted_snapshot_expected_ppg_3yr",
                "stage_model_fallback", "confidence_factor", "stage_observed_rows", "experience_gap",
            ]
            snapshot_history = []
            for _, history_row in history_frame.iterrows():
                history_record = {field: history_row.get(field) for field in history_fields if field in history_row}
                history_record["school"] = school_by_season.get(history_row.get("season"))
                snapshot_history.append(_clean_record(history_record))
            rolling_fields = [
                "primary_board_model", "primary_board_score_3yr", "board_rank", "active_rank", "board_signal",
                "uncertainty_band", "probability_hgb_drafted", "draftability_score", "draftability_sample_confidence", "draftability_status",
                "draftability_sample_games_min", "combined_board_score", "combined_rank_driver",
                "probability_hgb_hurdle_entry_y1",
                "probability_hgb_hurdle_entry_3yr",
                "predicted_snapshot_conditional_3yr", "predicted_snapshot_expected_3yr", "predicted_snapshot_ceiling_3yr",
                "predicted_snapshot_conditional_ppg_3yr", "predicted_snapshot_expected_ppg_3yr",
                "predicted_snapshot_conditional_games_3yr", "predicted_snapshot_draft_adjusted_3yr",
                "predicted_snapshot_ceiling_ppg_3yr", "confidence_factor", "probability_hgb_starter_y3",
                "probability_hgb_starter_if_entry_y3", "probability_hgb_elite_y3", "probability_hgb_elite_if_entry_y3",
                "probability_hgb_direct_useful_y3", "starter_ppg_threshold", "elite_ppg_threshold", "starter_model_fallback",
                "probability_hgb_useful_y3",
                "stage_model_fallback", "stage_shrinkage_weight", "stage_observed_rows",
                "experience_gap_shrinkage_weight", "experience_gap_reference_rows",
                "annual_weight_y1", "annual_weight_y2", "annual_weight_y3",
                "height_in", "weight_lbs", "age_at_snapshot", "age_minus_22",
                "team_pass_rate", "team_opportunity_per_game", "team_fpi", "team_epa_offense",
                "team_epa_defense", "team_fpi_missing", "current_team_count", "current_transfer_flag",
                "career_transfer_seasons",
                "current_yards_per_opportunity", "current_completion_rate", "current_catch_rate",
                "current_pass_epa_per_play", "current_rush_epa_per_play", "current_receiving_epa_per_play",
                "current_position_epa_per_play", "current_explosive_plays", "current_explosive_denominator",
                "current_explosive_rate", "current_pass_yard_share", "current_rush_yard_share",
                "current_receiving_yard_share", "current_team_opportunity_share", "share_trend",
                "current_games", "current_opportunity", "current_opportunity_per_game", "current_fp_per_game",
                "career_fp_per_game", "pass_attempts", "pass_yards", "pass_touchdowns", "rush_attempts",
                "rush_yards", "rush_touchdowns", "targets", "receptions", "receiving_yards", "receiving_touchdowns",
                "pass_play_count", "rush_play_count", "target_play_count", "team_opportunity_per_game",
                "recruiting_composite", "recruiting_stars", "recruiting_national_rank", "recruiting_missing",
                "predicted_hgb_hurdle_y1", "predicted_hgb_hurdle_y2", "predicted_hgb_hurdle_y3",
                "predicted_hgb_active_y1", "predicted_hgb_active_y2", "predicted_hgb_active_y3",
                "predicted_hgb_hurdle_3yr", "predicted_hgb_active_3yr", "fantasy_grade_active",
                "fantasy_grade_absolute", "fantasy_grade_cohort", "fantasy_grade_risk_adjusted", "fantasy_grade_confidence_adjusted",
                "grade_reference",
                "fantasy_grade_ceiling", "risk_adjusted_score_3yr", "prediction_disagreement_3yr",
                "prediction_disagreement_pct", "profile_support_n", "role_archetype", "profile_cluster",
                "college_year", "model_stage", "roster_experience_years", "experience_gap",
                "snapshot_season", "snapshot_label", "recruiting_missing",
                "rolling_raw_score_3yr",
            ]
            historical_comps = self._historical_nfl_comps(row, season)
            return {
                "season": season,
                "model_mode_requested": "rolling",
                "model_mode_effective": "rolling",
                "model_mode_available": True,
                "pipeline": "rolling",
                "snapshot_stage": snapshot_stage,
                "prospect": prospect,
                "wr_sidecar": self._wr_sidecar_for_player(player_id, season) if str(prospect.get("position")) == "WR" else None,
                "rb_sidecar": self._rb_sidecar_for_player(player_id, season) if str(prospect.get("position")) == "RB" else None,
                "model": _clean_record({field: row.get(field) for field in rolling_fields}),
                "snapshot_history": snapshot_history,
                "historical_nfl_comps": historical_comps["rows"],
                "historical_nfl_comp_meta": historical_comps["meta"],
                "features": _clean_record({
                    field: row.get(field)
                    for field in self.rolling_model.get("metrics", {}).get("feature_columns", [])
                    if field in row
                }),
                "profile": self.profile(player_id),
            }
        if season not in self.model:
            return None
        artifact = self._artifact(season, model_mode)
        player_key = _key(player_id)
        board = artifact["board"]
        prediction = self._current_predictions(season, model_mode)
        board_row = board[board["player_id"].map(_key).eq(player_key)] if not board.empty else pd.DataFrame()
        prediction_row = prediction[prediction["player_id"].map(_key).eq(player_key)] if not prediction.empty else pd.DataFrame()
        if board_row.empty and prediction_row.empty:
            return None
        combined: dict[str, Any] = {}
        if not prediction_row.empty:
            combined.update(prediction_row.iloc[0].to_dict())
        if not board_row.empty:
            combined.update(board_row.iloc[0].to_dict())
        row = pd.Series(combined)
        context = self._context_for_ids({player_key}, season)
        if not context.empty:
            for key, value in context.iloc[0].to_dict().items():
                if key not in combined or pd.isna(combined.get(key)):
                    row[key] = value
        prospect = self._prospect_row(row, season)

        targets = artifact["targets"]
        target_row = targets[targets["player_id"].map(_key).eq(player_key)] if not targets.empty else pd.DataFrame()
        features: dict[str, Any] = {}
        if not target_row.empty:
            target = target_row.iloc[0]
            feature_names = [
                "final_games", "final_pass_attempts", "final_pass_yards", "final_pass_touchdowns", "final_interceptions",
                "final_rush_attempts", "final_rush_yards", "final_rush_touchdowns", "final_targets", "final_receptions",
                "final_receiving_yards", "final_receiving_touchdowns", "final_completion_rate", "final_catch_rate",
                "final_pass_yards_per_attempt_adj", "final_rush_yards_per_carry_adj", "final_receiving_yards_per_target_adj",
                "final_pass_epa_per_attempt_adj", "final_rush_epa_per_carry_adj", "final_receiving_epa_per_target_adj",
                "final_pass_attempt_share", "final_rush_role_share", "final_receive_role_share", "final_target_share",
                "final_pass_yard_share", "final_rush_yard_share", "final_receiving_yard_share", "final_strength_coverage",
                "final_opponent_fpi_mean", "final_opponent_def_efficiency_mean", "final_adjustment_no_strength_rate",
                "height_in", "weight_lbs", "age_at_final", "peak_college_fp_full_ppr_per_game",
                "last_two_college_fp_full_ppr_per_game", "final_vs_peak_college_fp_per_game",
                "final_college_fp_game_median_adj", "final_college_fp_game_p75_adj",
                "final_college_fp_game_max_adj", "final_college_fp_game_cv_adj",
                "final_college_fp_positive_game_rate_adj", "final_college_fp_10_plus_game_rate_adj",
                "final_usage_5_plus_game_rate", "final_usage_10_plus_game_rate",
                "final_usage_15_plus_game_rate", "final_late_season_fp_change_adj",
                "final_late_season_usage_change",
                "model_age_at_final", "first_college_age_est", "peak_college_age_est",
                "early_college_fp_per_game", "college_fp_rate_slope",
                "age_adjusted_early_fp_rate", "age_adjusted_final_fp_rate",
                "age_adjusted_peak_fp_rate", "age_adjusted_last_two_fp_rate",
                "final_pass_yard_share", "final_pass_touchdown_share", "final_rush_touchdown_share",
                "final_receiving_touchdown_share", "final_team_pass_yards", "final_team_pass_touchdowns",
                "final_team_rush_yards", "final_team_rush_touchdowns", "final_team_receiving_yards",
                "final_team_receiving_touchdowns", "career_pass_yard_share", "career_pass_touchdown_share",
                "career_rush_yard_share", "career_rush_touchdown_share", "career_receiving_yard_share",
                "career_receiving_touchdown_share", "last_two_pass_yard_share", "last_two_pass_touchdown_share",
                "last_two_rush_yard_share", "last_two_rush_touchdown_share", "last_two_receiving_yard_share",
                "last_two_receiving_touchdown_share", "final_pass_yard_share_change", "final_receiving_yard_share_change",
            ]
            features = _clean_record({name: target.get(name) for name in feature_names if name in target})
            for name in (
                "model_age_at_final", "first_college_age_est", "peak_college_age_est",
                "early_college_fp_per_game", "college_fp_rate_slope",
                "age_adjusted_early_fp_rate", "age_adjusted_final_fp_rate",
                "age_adjusted_peak_fp_rate", "age_adjusted_last_two_fp_rate",
            ):
                if name in row and pd.notna(row.get(name)):
                    features[name] = row.get(name)

        model_fields = [
            "primary_board_model", "primary_board_score_3yr", "active_rank",
            "board_signal", "uncertainty_band",
            "predicted_hgb_hurdle_y1", "predicted_hgb_hurdle_y2", "predicted_hgb_hurdle_y3",
            "predicted_hgb_active_y1", "predicted_hgb_active_y2", "predicted_hgb_active_y3",
            "probability_hgb_hurdle_entry_y1", "probability_hgb_hurdle_entry_y2", "probability_hgb_hurdle_entry_y3",
            "probability_hgb_useful_if_active_y1", "probability_hgb_useful_if_active_y2", "probability_hgb_useful_if_active_y3",
            "probability_hgb_starter_y3", "probability_hgb_starter_if_entry_y3", "probability_hgb_elite_y3",
            "probability_hgb_elite_if_entry_y3", "probability_hgb_direct_useful_y3", "starter_ppg_threshold", "elite_ppg_threshold",
            "predicted_hgb_ceiling_y1", "predicted_hgb_ceiling_y2", "predicted_hgb_ceiling_y3",
            "predicted_blend_hurdle_y1", "predicted_blend_hurdle_y2", "predicted_blend_hurdle_y3",
            "probability_blend_hurdle_entry_y1", "probability_blend_hurdle_entry_y2", "probability_blend_hurdle_entry_y3",
            "probability_blend_hurdle_useful_y1", "probability_blend_hurdle_useful_y2", "probability_blend_hurdle_useful_y3",
            "predicted_ridge_hurdle_3yr", "predicted_hgb_hurdle_3yr", "predicted_blend_hurdle_3yr",
            "predicted_hgb_ceiling_3yr", "ceiling_spread_3yr", "ceiling_spread_pct", "fantasy_grade_ceiling",
            "predicted_hgb_active_3yr", "conditional_active_score_3yr", "risk_adjusted_score_3yr", "predicted_calibrated_hurdle_3yr",
            "predicted_profile_adjusted_3yr", "predicted_profile_adjusted_hurdle_y1", "predicted_profile_adjusted_hurdle_y2",
            "predicted_profile_adjusted_hurdle_y3", "probability_profile_adjusted_entry_y1", "profile_entry_prior_weight",
            "profile_entry_adjustment_factor", "fantasy_grade_profile_adjusted",
            "probability_hgb_drafted", "probability_draft_blend_entry_y1", "probability_draft_adjusted_entry_y1",
            "draftability_prior_weight", "draftability_combination",
            "draftability_adjustment_factor", "predicted_draft_adjusted_3yr",
            "predicted_draft_adjusted_hurdle_y1", "predicted_draft_adjusted_hurdle_y2",
            "predicted_draft_adjusted_hurdle_y3", "fantasy_grade_draft_adjusted",
            "post_draft_status", "post_draft_available", "draft_year", "draft_round", "draft_pick",
            "draft_capital_score", "probability_post_draft_entry_y1", "probability_post_draft_useful_y3",
            "predicted_post_draft_raw_y1", "predicted_post_draft_raw_y2", "predicted_post_draft_raw_y3",
            "predicted_post_draft_y1", "predicted_post_draft_y2", "predicted_post_draft_y3",
            "predicted_post_draft_3yr", "post_draft_multiplier", "fantasy_grade_post_draft", "post_draft_rank",
            "predicted_calibrated_hurdle_3yr_unbounded", "calibration_extrapolation_ratio", "calibration_bound_flag",
            "prediction_disagreement_3yr", "prediction_disagreement_pct",
            "fantasy_grade_ridge_hurdle", "fantasy_grade_hgb_hurdle", "fantasy_grade_blend_hurdle",
            "predicted_confidence_adjusted_3yr", "confidence_penalty", "fantasy_grade_absolute",
            "fantasy_grade_active", "fantasy_grade_risk_adjusted",
            "fantasy_grade_confidence_adjusted", "fantasy_grade_outcome_reference", "fantasy_grade_calibrated_unbounded",
            "role_archetype", "role_support_n",
            "role_ood_flag", "shallow_history_flag", "history_shrink_factor", "position_shrink_factor",
            "profile_prior_entry_y1", "profile_prior_useful_y3", "profile_prior_3yr_mean", "profile_prior_support_n",
            "final_pass_yard_share", "final_pass_touchdown_share", "final_rush_touchdown_share",
            "final_receiving_touchdown_share", "final_team_pass_yards", "final_team_pass_touchdowns",
            "final_team_rush_yards", "final_team_rush_touchdowns", "final_team_receiving_yards",
            "final_team_receiving_touchdowns", "career_pass_yard_share", "career_pass_touchdown_share",
            "career_rush_yard_share", "career_rush_touchdown_share", "career_receiving_yard_share",
            "career_receiving_touchdown_share", "last_two_pass_yard_share", "last_two_pass_touchdown_share",
            "last_two_rush_yard_share", "last_two_rush_touchdown_share", "last_two_receiving_yard_share",
            "last_two_receiving_touchdown_share", "final_pass_yard_share_change", "final_receiving_yard_share_change",
            "model_age_at_final", "age_at_final_imputed_flag", "first_college_age_est", "peak_college_age_est",
            "early_college_fp_per_game", "college_fp_rate_slope", "age_minus_22", "age_x_final_fp_rate",
            "age_x_peak_fp_rate", "age_adjusted_early_fp_rate", "age_adjusted_final_fp_rate", "age_adjusted_peak_fp_rate",
            "age_adjusted_last_two_fp_rate",
        ]
        model_view = _clean_record({field: row.get(field) for field in model_fields})
        historical_comps = self._historical_nfl_comps(row, season)
        return {
            "season": season,
            "model_mode_requested": artifact["requested_mode"],
            "model_mode_effective": artifact["effective_mode"],
            "model_mode_available": artifact["post_draft_available"],
            "prospect": prospect,
            "model": model_view,
            "historical_nfl_comps": historical_comps["rows"],
            "historical_nfl_comp_meta": historical_comps["meta"],
            "features": features,
            "profile": self.profile(player_id),
        }

    def _nfl_rows(self, player_id: str) -> list[dict[str, Any]]:
        key = _key(player_id)
        rows = self.nfl_season[self.nfl_season["player_id_key"].eq(key)].copy()
        if rows.empty:
            return []
        rows = rows.sort_values("nfl_season")
        cols = [
            "nfl_season", "nfl_teams", "nfl_position", "games_played_est", "offensive_opportunity",
            "pass_yards", "pass_touchdowns", "interceptions", "rush_yards", "rush_touchdowns",
            "targets", "receptions", "receiving_yards", "receiving_touchdowns",
            "fantasy_points_non_ppr", "fantasy_points_half_ppr", "fantasy_points_full_ppr",
            "fantasy_relevant", "nfl_game_played", "row_scope",
        ]
        return [_clean_record({col: row.get(col) for col in cols}) for _, row in rows.iterrows()]

    def profile(self, player_id: str) -> dict[str, Any] | None:
        key = _key(player_id)
        rows = self.players[self.players["player_id_key"].eq(key)].copy()
        if rows.empty:
            linkage = self.linkage[self.linkage["player_id_key"].eq(key)]
            if linkage.empty:
                return None
            identity = linkage.iloc[0].to_dict()
            return {"identity": _clean_record(identity), "college": [], "nfl": self._nfl_rows(player_id), "career": {}}

        rows = rows.sort_values("season")
        identity = rows.iloc[-1].to_dict()
        identity.update({
            "player_id": identity.get("player_id"),
            "athlete_name": identity.get("athlete_name"),
            "position": identity.get("position"),
            "school": identity.get("school"),
            "headshot_url": identity.get("headshot_url"),
            "headshot_alt": identity.get("headshot_alt") or identity.get("athlete_name"),
        })
        profile_rows = rows.copy()
        share_fields = {
            "pass_yards": "pass_yard_share",
            "rush_yards": "rush_yard_share",
            "receiving_yards": "receiving_yard_share",
        }
        profile_rows = profile_rows.merge(self._profile_team_totals, on=["season", "team_id"], how="left")
        for field, output in share_fields.items():
            profile_rows[output] = profile_rows[field].div(
                pd.to_numeric(profile_rows[f"team_{field}"], errors="coerce").replace(0.0, np.nan)
            )
        college_cols = [
            "season", "school", "team_id", "athlete_name", "position", "games", "pass_attempts", "pass_yards",
            "pass_touchdowns", "interceptions", "rush_attempts", "rush_yards", "rush_touchdowns", "targets",
            "receptions", "receiving_yards", "receiving_touchdowns", "completion_rate", "yards_per_attempt",
            "yards_per_carry", "yards_per_target", "catch_rate", "yards_per_attempt_adj", "yards_per_carry_adj",
            "yards_per_target_adj", "pass_epa_per_attempt_adj", "rush_epa_per_carry_adj", "receiving_epa_per_target_adj",
            "pass_yard_share", "rush_yard_share", "receiving_yard_share",
            "opponent_games_with_fpi", "opponent_fpi_mean", "opponent_def_efficiency_mean", "adjustment_no_strength",
        ]
        college = [_clean_record({col: row.get(col) for col in college_cols}) for _, row in profile_rows.iterrows()]

        career: dict[str, Any] = {}
        for col in [
            "games", "pass_attempts", "pass_yards", "pass_touchdowns", "interceptions", "rush_attempts", "rush_yards",
            "rush_touchdowns", "targets", "receptions", "receiving_yards", "receiving_touchdowns",
        ]:
            career[col] = rows[col].sum(min_count=1) if col in rows else None
        career["college_seasons"] = rows["season"].nunique()
        career["teams"] = rows["school"].dropna().nunique()
        career["full_ppr_college_proxy"] = (
            rows["pass_yards"].fillna(0) * 0.04 + rows["pass_touchdowns"].fillna(0) * 4 - rows["interceptions"].fillna(0) * 2
            + rows["rush_yards"].fillna(0) * 0.1 + rows["rush_touchdowns"].fillna(0) * 6
            + rows["receptions"].fillna(0) * 1 + rows["receiving_yards"].fillna(0) * 0.1 + rows["receiving_touchdowns"].fillna(0) * 6
        ).sum()

        link = self.linkage[self.linkage["player_id_key"].eq(key)]
        identity_clean = _clean_record(identity)
        if not link.empty:
            identity_clean.update(_clean_record(link.iloc[0].to_dict()))
        return {
            "identity": identity_clean,
            "college": college,
            "nfl": self._nfl_rows(player_id),
            "career": _clean_record(career),
        }

    def filtered_players(self, params: dict[str, str]) -> dict[str, Any]:
        frame = self.players.copy()
        season = params.get("season", "ALL").upper()
        position = params.get("position", "ALL").upper()
        search = params.get("q", "").strip().lower()
        sort = params.get("sort", "production").lower()
        if season != "ALL":
            try:
                frame = frame[frame["season"].eq(int(season))]
            except ValueError:
                pass
        if position != "ALL":
            frame = frame[frame["position"].astype(str).str.upper().eq(position)]
        frame = self._attach_context(frame)
        if search:
            haystack = frame["athlete_name"].fillna("").astype(str) + " " + frame["school"].fillna("").astype(str)
            frame = frame[haystack.str.lower().str.contains(re.escape(search), na=False)]
        if frame.empty:
            return {"total": 0, "rows": [], "season": season}
        # Show a player once, using the most recent row in the selected slice.
        frame = frame.sort_values(["player_id_key", "season"])
        latest = frame.groupby("player_id_key", as_index=False).tail(1).copy()
        nfl_totals = self.nfl_career[["player_id_key", "fantasy_points_full_ppr", "fantasy_points_half_ppr", "fantasy_points_non_ppr", "last_season"]].copy()
        latest = latest.merge(nfl_totals, on="player_id_key", how="left", suffixes=("", "_nfl"))
        latest["career_seasons"] = frame.groupby("player_id_key")["season"].nunique().reindex(latest["player_id_key"]).to_numpy()
        latest["career_games"] = frame.groupby("player_id_key")["games"].sum(min_count=1).reindex(latest["player_id_key"]).to_numpy()
        latest["career_college_yards"] = (
            frame.assign(_yards=frame["pass_yards"].fillna(0) + frame["rush_yards"].fillna(0) + frame["receiving_yards"].fillna(0))
            .groupby("player_id_key")["_yards"].sum().reindex(latest["player_id_key"]).to_numpy()
        )
        if sort == "name":
            latest = latest.sort_values("athlete_name")
        elif sort == "nfl":
            latest = latest.sort_values("fantasy_points_full_ppr", ascending=False, na_position="last")
        elif sort == "season":
            latest = latest.sort_values("season", ascending=False)
        else:
            latest = latest.sort_values("career_college_yards", ascending=False, na_position="last")
        fields = [
            "player_id", "athlete_name", "headshot_url", "headshot_alt", "position", "season", "school", "games", "career_seasons", "career_games",
            "career_college_yards", "fantasy_points_non_ppr", "fantasy_points_half_ppr", "fantasy_points_full_ppr",
            "last_season", "has_nfl_identity",
        ]
        rows = [_clean_record({field: row.get(field) for field in fields}) for _, row in latest.head(500).iterrows()]
        return {"total": int(len(latest)), "rows": rows, "season": season}

    def summary(self) -> dict[str, Any]:
        linkage = self.linkage
        return _clean_record({
            "players": int(self.players["player_id_key"].nunique()),
            "player_season_rows": int(len(self.players)),
            "college_seasons": self.available_seasons,
            "nfl_linked_players": int(linkage["nfl_game_played"].map(_truthy).sum()),
            "fantasy_relevant_players": int(linkage["fantasy_relevant"].map(_truthy).sum()),
            "nfl_season_rows": int(len(self.nfl_season)),
            "model_seasons": self.available_model_seasons,
            "active_model_season": self.active_model.get("metrics", {}).get("as_of_season"),
            "active_model_version": self.active_model.get("metrics", {}).get("model_version"),
            "model_version": self.model_summary(max(self.available_model_seasons or [2026])).get("model_version"),
        })


STORE = ModelStore()


class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def end_headers(self) -> None:  # noqa: N802
        # The local explorer is an actively edited artifact. Prevent a browser
        # session from silently holding onto an older table shell or stylesheet.
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
        try:
            if path == "/api/summary":
                return self._send_json(STORE.summary())
            if path == "/api/model-summary":
                season = int(query.get("season", max(STORE.available_model_seasons or [2026])))
                return self._send_json(STORE.model_summary(season, query.get("model", "pre_draft")))
            if path == "/api/prospects":
                return self._send_json(STORE.prospects(query))
            if path == "/api/prospects-base":
                return self._send_json(STORE.prospects_base(query))
            if path == "/api/historical-rookies":
                return self._send_json(STORE.historical_rookie_board(query))
            if path.startswith("/api/historical-rookie-profile/"):
                parts = path.split("/")
                if len(parts) >= 5:
                    result = STORE.historical_rookie_profile(
                        int(parts[3]),
                        unquote(parts[4]),
                        query.get("model", "pre_draft"),
                    )
                    return self._send_json(result or {"error": "historical player not found"}, 200 if result else 404)
            if path == "/api/dynasty":
                return self._send_json(STORE.dynasty(query))
            if path == "/api/dynasty-base":
                return self._send_json(STORE.dynasty_base(query))
            if path == "/api/market-sources":
                return self._send_json(STORE.market_source_status())
            if path == "/api/league-state":
                return self._send_json(STORE.league_state())
            if path == "/api/manager":
                return self._send_json(STORE.manager(query))
            if path.startswith("/api/prospect/"):
                parts = path.split("/")
                if len(parts) >= 5:
                    result = STORE.prospect(
                        int(parts[3]),
                        parts[4],
                        query.get("model", "pre_draft"),
                        query.get("pipeline", "rolling"),
                        query.get("snapshot_stage", "latest"),
                    )
                    return self._send_json(result or {"error": "prospect not found"}, 200 if result else 404)
            if path.startswith("/api/dynasty-player/"):
                asset_id = unquote(path.split("/", 3)[3])
                result = STORE.dynasty_player(
                    asset_id,
                    query.get("asset_type", "nfl_player"),
                    int(query.get("prospect_season", max(STORE.available_model_seasons or [2026]))),
                    query.get("prospect_model", "pre_draft"),
                    int(query.get("trend_window", 4)),
                    query.get("format", "superflex"),
                )
                return self._send_json(result or {"error": "asset not found"}, 200 if result else 404)
            if path == "/api/players":
                return self._send_json(STORE.filtered_players(query))
            if path.startswith("/api/profile/"):
                result = STORE.profile(path.split("/", 3)[3])
                return self._send_json(result or {"error": "player not found"}, 200 if result else 404)
            if path.startswith("/api/player/"):
                result = STORE.profile(path.split("/", 3)[3])
                return self._send_json(result or {"error": "player not found"}, 200 if result else 404)
            return super().do_GET()
        except (ValueError, KeyError, IndexError) as exc:
            return self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # pragma: no cover - keep the local explorer alive for malformed rows.
            return self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"
            payload = json.loads(body.decode("utf-8"))
            if path == "/api/league-state":
                return self._send_json(STORE.save_league_state(payload if isinstance(payload, dict) else {}))
            if path == "/api/league-manager":
                return self._send_json(STORE.league_manager(payload if isinstance(payload, dict) else {}))
            return self._send_json({"error": "Unknown POST route."}, 404)
        except (ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
            return self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # pragma: no cover - keep the local explorer alive for malformed rows.
            return self._send_json({"error": str(exc)}, 500)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Dynasty Model scouting lab.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"Scouting lab: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
