#!/usr/bin/env python3
"""Audit college-to-NFL linkage and surface high-signal unmatched players."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fantasy_production_model import (  # noqa: E402
    DEFAULT_LINKAGE_PATH,
    aggregate_college,
    mark_prospect_eligibility,
)


def normalize_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--college-path", type=Path,
        default=ROOT / "data/player_2014_2026/player_season_adjusted.parquet",
    )
    parser.add_argument("--linkage-path", type=Path, default=DEFAULT_LINKAGE_PATH)
    parser.add_argument(
        "--outcome-path", type=Path,
        default=ROOT / "data/fantasy_model_2026/fantasy_v4_outcome_targets.parquet",
    )
    parser.add_argument(
        "--metrics-path", type=Path,
        default=ROOT / "data/fantasy_model_2026/fantasy_v4_metrics.json",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data/fantasy_model_2026",
    )
    parser.add_argument("--top-per-position", type=int, default=100)
    return parser.parse_args()


def percentile_by_position(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    return values.groupby(frame["final_position"]).rank(pct=True).fillna(0.0)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    college = pd.read_parquet(args.college_path)
    features = mark_prospect_eligibility(aggregate_college(college))
    linkage = pd.read_parquet(args.linkage_path).copy()
    linkage["player_id"] = normalize_ids(linkage["college_player_id"])
    linkage = linkage.drop_duplicates("player_id")

    keep_linkage = [
        column for column in [
            "player_id", "match_method", "nfl_position", "rookie_season",
            "draft_year", "draft_round", "draft_pick",
        ] if column in linkage.columns
    ]
    audit = features.merge(linkage[keep_linkage], on="player_id", how="left")
    audit["match_method"] = audit["match_method"].fillna("unmatched")
    audit["has_nfl_identity"] = audit["match_method"].isin(
        ["direct_espn_id", "alternate_espn_id", "reviewed_exact_name_position_school"]
    )
    audit["final_college_fp_full_ppr_per_game"] = pd.to_numeric(
        audit["final_college_fp_full_ppr_per_game"], errors="coerce"
    ).fillna(0.0)
    audit["final_games"] = pd.to_numeric(audit["final_games"], errors="coerce").fillna(0.0)
    audit["production_percentile"] = percentile_by_position(
        audit, "final_college_fp_full_ppr_per_game"
    )
    audit["games_percentile"] = percentile_by_position(audit, "final_games")
    audit["review_score"] = (
        0.70 * audit["production_percentile"] + 0.30 * audit["games_percentile"]
    ) * 100.0

    unmatched = audit[
        audit["prospect_eligible"]
        & ~audit["has_nfl_identity"]
    ].copy()
    unmatched = unmatched.sort_values(
        ["final_position", "review_score", "final_college_fp_full_ppr_per_game"],
        ascending=[True, False, False],
    )
    surfaced = unmatched.groupby("final_position", group_keys=False).head(args.top_per_position)
    output_columns = [
        "player_id", "athlete_name", "final_position", "class_season", "first_college_season",
        "college_seasons", "college_teams", "final_games", "final_college_fp_full_ppr_per_game",
        "final_pass_attempts", "final_rush_attempts", "final_targets", "final_receptions",
        "production_percentile", "games_percentile", "review_score", "match_method",
    ]
    output_columns = [column for column in output_columns if column in surfaced.columns]
    surfaced[output_columns].to_csv(args.output_dir / "nfl_linkage_audit.csv", index=False)

    payload: dict[str, object] = {
        "college_rows": int(len(audit)),
        "prospect_eligible_rows": int(audit["prospect_eligible"].sum()),
        "linked_rows": int(audit["has_nfl_identity"].sum()),
        "unmatched_rows": int((~audit["has_nfl_identity"]).sum()),
        "eligible_unmatched_rows": int(len(unmatched)),
        "eligible_unmatched_by_position": unmatched["final_position"].value_counts().to_dict(),
        "match_method_counts": audit["match_method"].value_counts().to_dict(),
        "surfaced_rows": int(len(surfaced)),
        "surfaced_output": str(args.output_dir / "nfl_linkage_audit.csv"),
    }
    if args.outcome_path.exists():
        outcomes = pd.read_parquet(args.outcome_path)
        if "model_training_row" in outcomes.columns and "has_nfl_identity" in outcomes.columns:
            training = outcomes[outcomes["model_training_row"].astype(bool)]
            payload["training_rows"] = int(len(training))
            payload["training_linked_rows"] = int(training["has_nfl_identity"].astype(bool).sum())
            payload["training_unmatched_rows"] = int(
                (~training["has_nfl_identity"].astype(bool)).sum()
            )
    if args.metrics_path.exists():
        try:
            metrics = json.loads(args.metrics_path.read_text())
            payload["model_training_classes"] = metrics.get("training_classes")
        except json.JSONDecodeError:
            payload["model_training_classes"] = None

    (args.output_dir / "nfl_linkage_audit.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n"
    )
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
