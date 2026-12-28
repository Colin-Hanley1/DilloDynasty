#!/usr/bin/env python3
"""Build a cached ESPN college-player birthday lookup.

The local ESPN roster snapshots already contain ``date_of_birth`` for a small
subset of players. This script preserves those values and can optionally fill
gaps from ESPN's athlete Core API. The resulting CSV is safe to commit and is
used as a read-only lookup by the model server and public-site build.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "player_birthdays.csv"
ROSTER_GLOB = ROOT / "data" / "source"
ESPN_ENDPOINT = "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/athletes/{player_id}?lang=en&region=us"


def normalize_id(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def normalize_dob(value: object) -> str | None:
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def roster_records() -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for path in sorted(ROSTER_GLOB.glob("espn_cfb_*/rosters.parquet")):
        try:
            frame = pd.read_parquet(path, columns=["athlete_id", "date_of_birth"])
        except (FileNotFoundError, ValueError):
            continue
        frame = frame.rename(columns={"athlete_id": "player_id"})
        frame["player_id"] = frame["player_id"].map(normalize_id)
        frame["date_of_birth"] = frame["date_of_birth"].map(normalize_dob)
        frame = frame[frame["player_id"].ne("") & frame["date_of_birth"].notna()].copy()
        if frame.empty:
            continue
        frame["source"] = "ESPN roster snapshot"
        frame["source_priority"] = 1
        records.append(frame[["player_id", "date_of_birth", "source", "source_priority"]])
    if not records:
        return pd.DataFrame(columns=["player_id", "date_of_birth", "source", "source_priority"])
    return pd.concat(records, ignore_index=True)


def cached_records(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["player_id", "date_of_birth", "source", "source_priority"])
    try:
        frame = pd.read_csv(path, dtype={"player_id": str})
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=["player_id", "date_of_birth", "source", "source_priority"])
    for column in ["player_id", "date_of_birth", "source"]:
        if column not in frame:
            frame[column] = ""
    frame["player_id"] = frame["player_id"].map(normalize_id)
    frame["date_of_birth"] = frame["date_of_birth"].map(normalize_dob)
    frame["source"] = frame["source"].fillna("").astype(str)
    frame["source_priority"] = 0
    return frame[["player_id", "date_of_birth", "source", "source_priority"]]


def unique_records(*frames: pd.DataFrame) -> pd.DataFrame:
    available = [frame for frame in frames if not frame.empty]
    if not available:
        return pd.DataFrame(columns=["player_id", "date_of_birth", "source"])
    combined = pd.concat(available, ignore_index=True)
    combined = combined[combined["player_id"].ne("") & combined["date_of_birth"].notna()].copy()
    combined = combined.sort_values(["player_id", "source_priority"])
    return combined.drop_duplicates("player_id", keep="first")[["player_id", "date_of_birth", "source"]].sort_values("player_id")


def fetch_birthday(player_id: str, timeout: int) -> str | None:
    request = urllib.request.Request(
        ESPN_ENDPOINT.format(player_id=player_id),
        headers={"User-Agent": "DilloDynasty/1.0 (+https://github.com/Colin-Hanley1/DilloDynasty)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return None
    return normalize_dob(payload.get("dateOfBirth") or payload.get("date_of_birth"))


def write_records(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fetch", action="store_true", help="Query ESPN for players missing from the local roster DOB cache.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of missing ESPN IDs to query; 0 means all.")
    parser.add_argument("--delay", type=float, default=0.15, help="Seconds between ESPN requests.")
    parser.add_argument("--timeout", type=int, default=15)
    args = parser.parse_args()

    cached = cached_records(args.output)
    roster = roster_records()
    records = unique_records(cached, roster)
    known_ids = set(records["player_id"].astype(str))

    fetched = 0
    if args.fetch:
        roster_ids = set()
        for path in sorted(ROSTER_GLOB.glob("espn_cfb_*/rosters.parquet")):
            try:
                ids = pd.read_parquet(path, columns=["athlete_id"])["athlete_id"].map(normalize_id)
            except (FileNotFoundError, ValueError):
                continue
            roster_ids.update(value for value in ids if value)
        missing = sorted(roster_ids - known_ids)
        if args.limit > 0:
            missing = missing[: args.limit]
        fetched_rows = []
        for player_id in missing:
            dob = fetch_birthday(player_id, args.timeout)
            if dob:
                fetched_rows.append({
                    "player_id": player_id,
                    "date_of_birth": dob,
                    "source": "ESPN Core API",
                    "source_priority": 0,
                })
            fetched += 1
            if args.delay > 0 and player_id != missing[-1]:
                time.sleep(args.delay)
        if fetched_rows:
            records = unique_records(records, pd.DataFrame(fetched_rows))

    write_records(args.output, records)
    print(json.dumps({
        "output": str(args.output),
        "records": int(len(records)),
        "local_roster_records": int(len(roster)),
        "espn_requests": fetched,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))


if __name__ == "__main__":
    main()
