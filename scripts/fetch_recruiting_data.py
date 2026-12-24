#!/usr/bin/env python3
"""Fetch and link historical high-school football recruiting data.

The default source is the public SportsDataverse ``cfb_recruits`` release,
which publishes one Parquet file per recruiting class from 2002 onward.  An
optional CollegeFootballData API source is supported when ``CFBD_API_KEY`` is
available; it provides the richer CFBD/247-style fields directly.

Examples:

    python3 scripts/fetch_recruiting_data.py --start-year 2002 --end-year 2026
    CFBD_API_KEY=... python3 scripts/fetch_recruiting_data.py --source cfbd
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "recruiting"
DEFAULT_COLLEGE_PATH = ROOT / "data" / "player_2014_2026" / "player_season_adjusted.parquet"
SPORTSDATAVERSE_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "cfb_recruits/cfb_recruits_{year}.parquet"
)
CFBD_URL = "https://api.collegefootballdata.com/recruiting/players"
USER_AGENT = "DynastyModel recruiting ingestor/1.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("sportsdataverse", "cfbd"), default="sportsdataverse")
    parser.add_argument("--start-year", type=int, default=2002)
    parser.add_argument("--end-year", type=int, default=datetime.now().year)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--college-path", type=Path, default=DEFAULT_COLLEGE_PATH)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def clean_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\.0$", "", str(value).strip())


def normalize_name(value: Any) -> str:
    value = str(value or "").lower().replace("&", "and")
    value = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", value)
    return re.sub(r"[^a-z0-9]+", "", value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, retries: int, timeout: int) -> None:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            command = [
                "curl", "-L", "--fail", "--silent", "--show-error", "--max-time", str(timeout),
                "-A", USER_AGENT, "-o", str(temporary), url,
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                raise RuntimeError(completed.stderr.strip() or f"curl exited with {completed.returncode}")
            temporary.replace(destination)
            return
        except (OSError, RuntimeError) as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last_error}")


def first_column(frame: pd.DataFrame, names: list[str], default: Any = np.nan) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series(default, index=frame.index)


def normalize_records(frame: pd.DataFrame, year: int, source: str) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["recruiting_class"] = year
    out["recruit_id"] = first_column(frame, ["athleteId", "athlete_id", "recruit_id", "id"]).map(clean_id)
    out["athlete_name"] = first_column(frame, ["player_name", "name", "athlete_name"]).fillna("").astype(str).str.strip()
    out["position"] = first_column(frame, ["position", "position_abbreviation"]).fillna("").astype(str).str.upper().str.strip()
    out["school"] = first_column(frame, ["school", "high_school"]).fillna("").astype(str).str.strip()
    out["committed_to"] = first_column(frame, ["committed_to", "team"]).fillna("").astype(str).str.strip()
    out["recruiting_stars"] = pd.to_numeric(first_column(frame, ["stars"]), errors="coerce")
    raw_rating = pd.to_numeric(first_column(frame, ["rating", "grade", "composite"]), errors="coerce")
    out["rating_raw"] = raw_rating
    out["recruiting_composite"] = raw_rating.where(raw_rating.le(1.5), raw_rating.div(100.0))
    out["recruiting_composite"] = out["recruiting_composite"].clip(0.0, 1.0)
    out["recruiting_national_rank"] = pd.to_numeric(
        first_column(frame, ["ranking", "national_rank", "rank"]), errors="coerce"
    )
    out["source"] = source
    out["name_key"] = out["athlete_name"].map(normalize_name)
    out = out[out["athlete_name"].ne("")].copy()
    missing_rank = out["recruiting_national_rank"].isna() & out["recruiting_composite"].notna()
    out.loc[missing_rank, "recruiting_national_rank"] = (
        out.loc[missing_rank].groupby("recruiting_class")["recruiting_composite"]
        .rank(method="min", ascending=False)
    )
    out["rank_derived_from_rating"] = missing_rank
    return out.reset_index(drop=True)


def load_cfbd(session: requests.Session, year: int, api_key: str, timeout: int) -> pd.DataFrame:
    response = session.get(
        CFBD_URL,
        params={"year": year, "classification": "HighSchool"},
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    return pd.DataFrame(response.json())


def load_college_players(path: Path) -> pd.DataFrame:
    college = pd.read_parquet(path, columns=["player_id", "athlete_name", "season"])
    college["player_id"] = college["player_id"].map(clean_id)
    college["season"] = pd.to_numeric(college["season"], errors="coerce")
    college["name_key"] = college["athlete_name"].map(normalize_name)
    return college.drop_duplicates(["player_id", "season"])


def link_to_college(recruits: pd.DataFrame, college: pd.DataFrame) -> pd.DataFrame:
    valid_ids = set(college["player_id"].dropna())
    first_season = college.groupby("player_id")["season"].min().to_dict()
    names: dict[str, list[str]] = {}
    for row in college[["player_id", "name_key"]].drop_duplicates().itertuples(index=False):
        if row.name_key:
            names.setdefault(row.name_key, []).append(row.player_id)

    linked_ids = []
    methods = []
    for row in recruits.itertuples(index=False):
        if row.recruit_id in valid_ids:
            linked_ids.append(row.recruit_id)
            methods.append("direct_recruit_id")
            continue
        candidates = list(dict.fromkeys(names.get(row.name_key, [])))
        nearby = [
            candidate for candidate in candidates
            if row.recruiting_class - 1 <= first_season.get(candidate, 9999) <= row.recruiting_class + 2
        ]
        candidates = nearby or candidates
        if len(candidates) == 1:
            linked_ids.append(candidates[0])
            methods.append("exact_name")
        elif candidates:
            candidates.sort(key=lambda candidate: abs(first_season.get(candidate, row.recruiting_class) - row.recruiting_class))
            linked_ids.append(candidates[0])
            methods.append("name_nearest_class")
        else:
            linked_ids.append("")
            methods.append("unmatched")
    out = recruits.copy()
    out["player_id"] = linked_ids
    out["match_method"] = methods
    return out


def main() -> int:
    args = parse_args()
    if args.start_year > args.end_year:
        raise SystemExit("--start-year must be <= --end-year")
    if args.source == "cfbd" and not os.environ.get("CFBD_API_KEY"):
        raise SystemExit("--source cfbd requires CFBD_API_KEY")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    records: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []
    failures: list[int] = []

    for year in range(args.start_year, args.end_year + 1):
        if args.source == "sportsdataverse":
            url = SPORTSDATAVERSE_URL.format(year=year)
            destination = raw_dir / f"cfb_recruits_{year}.parquet"
            try:
                if not destination.exists() or args.force:
                    download(url, destination, args.retries, args.timeout)
                frame = pd.read_parquet(destination)
                normalized = normalize_records(frame, year, "sportsdataverse_cfb_recruits")
                status = "loaded"
            except Exception as error:  # noqa: BLE001 - retain year-level diagnostics
                destination.unlink(missing_ok=True)
                failures.append(year)
                status = f"error: {error}"
                normalized = pd.DataFrame()
        else:
            url = f"{CFBD_URL}?year={year}&classification=HighSchool"
            destination = raw_dir / f"cfbd_recruits_{year}.json"
            try:
                if not destination.exists() or args.force:
                    response_frame = load_cfbd(session, year, os.environ["CFBD_API_KEY"], args.timeout)
                    destination.write_text(json.dumps(response_frame.to_dict(orient="records"), indent=2) + "\n")
                else:
                    response_frame = pd.DataFrame(json.loads(destination.read_text()))
                normalized = normalize_records(response_frame, year, "cfbd_api")
                status = "loaded"
            except Exception as error:  # noqa: BLE001
                destination.unlink(missing_ok=True)
                failures.append(year)
                status = f"error: {error}"
                normalized = pd.DataFrame()
        if not normalized.empty:
            frames.append(normalized)
        records.append({
            "year": year, "url": url, "status": status,
            "rows": int(len(normalized)),
            "sha256": sha256_file(destination) if destination.exists() else None,
        })
        print(f"{year}: {status} ({len(normalized)} rows)")

    if not frames:
        raise RuntimeError("No recruiting seasons were loaded.")
    recruits = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["recruiting_class", "recruit_id", "athlete_name"], keep="first"
    )
    college = load_college_players(args.college_path)
    linked = link_to_college(recruits, college)
    linked = linked[linked["player_id"].ne("")].copy()
    linked = linked.sort_values(["match_method", "recruiting_composite"], ascending=[True, False])
    linked = linked.drop_duplicates("player_id", keep="first")

    output_columns = [
        "player_id", "athlete_name", "recruiting_class", "position", "school", "committed_to",
        "recruiting_composite", "recruiting_stars", "recruiting_national_rank",
        "rank_derived_from_rating", "source", "match_method",
    ]
    linked[output_columns].to_csv(args.output_dir / "recruiting.csv", index=False)
    recruits.to_parquet(args.output_dir / "recruiting_raw.parquet", index=False, compression="zstd")
    manifest = {
        "dataset": "high_school_recruiting",
        "source": "SportsDataverse cfb_recruits release" if args.source == "sportsdataverse" else "CollegeFootballData recruiting API",
        "coverage_requested": {"start_year": args.start_year, "end_year": args.end_year},
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "records": records,
        "raw_rows": int(len(recruits)),
        "linked_rows": int(len(linked)),
        "match_methods": linked["match_method"].value_counts().to_dict(),
        "recruiting_file": str(args.output_dir / "recruiting.csv"),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(json.dumps({"raw_rows": len(recruits), "linked_rows": len(linked), "output": str(args.output_dir / "recruiting.csv")}, indent=2))
    if failures and not args.allow_missing:
        print("Failed seasons: " + ", ".join(map(str, failures)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
