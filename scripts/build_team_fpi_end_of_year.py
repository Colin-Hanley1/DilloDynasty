#!/usr/bin/env python3
"""Build one final FPI row per team-season from weekly snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_INPUT_DIR = Path("data/team_fpi_weekly")
DEFAULT_OUTPUT = Path("data/team_fpi_end_of_year.parquet")
DEFAULT_MANIFEST = Path("data/team_fpi_end_of_year_manifest.json")

OUTPUT_COLUMNS = [
    "season",
    "season_type",
    "week",
    "team_id",
    "last_updated",
    "run_date_time_key",
    "snapshot_out_of_sequence",
    "snapshot_is_contemporaneous",
    "fpi",
    "rank",
    "fpirank",
    "epaoffense",
    "epadefense",
    "epaspecialteams",
    "offefficiency",
    "offefficiencyrank",
    "defefficiency",
    "defefficiencyrank",
    "stefficiency",
    "stefficiencyrank",
    "totefficiency",
    "totefficiencyrank",
    "numwins",
    "numlosses",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--start-season", type=int, default=2010)
    parser.add_argument("--end-season", type=int, default=datetime.now().year - 1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows_by_team_season: dict[tuple[int, str], dict[str, object]] = {}
    input_files: list[str] = []

    for season in range(args.start_season, args.end_season + 1):
        source = args.input_dir / f"cfb_fpi_weekly_{season}.parquet"
        if not source.exists():
            raise SystemExit(f"missing source file: {source}")
        input_files.append(str(source))
        for row in pq.read_table(source).to_pylist():
            if row.get("fpi") is None or row.get("rank") is None:
                continue
            if row.get("snapshot_out_of_sequence"):
                continue
            team_id = row.get("team_id")
            run_key = row.get("run_date_time_key")
            if team_id is None or run_key is None:
                continue
            key = (int(row["season"]), str(team_id))
            previous = rows_by_team_season.get(key)
            sort_key = (
                int(run_key),
                int(row.get("season_type") or 0),
                int(row.get("week") or 0),
            )
            previous_sort_key = previous.get("_sort_key") if previous else None
            if previous is None or sort_key > previous_sort_key:
                selected = {column: row.get(column) for column in OUTPUT_COLUMNS}
                selected["_sort_key"] = sort_key
                rows_by_team_season[key] = selected

    rows = []
    for row in rows_by_team_season.values():
        row.pop("_sort_key", None)
        rows.append(row)
    rows.sort(key=lambda row: (int(row["season"]), int(row["rank"]), str(row["team_id"])))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, args.output, compression="zstd")

    manifest = {
        "dataset": "team_fpi_end_of_year",
        "source": "SportsDataverse cfb_fpi_weekly release (ESPN-derived)",
        "selection_rule": (
            "For each team-season, select the latest valid non-null snapshot by "
            "run_date_time_key, excluding snapshot_out_of_sequence rows."
        ),
        "coverage": {"start_season": args.start_season, "end_season": args.end_season},
        "row_count": len(rows),
        "input_files": input_files,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output": {
            "path": str(args.output),
            "size_bytes": args.output.stat().st_size,
            "sha256": sha256_file(args.output),
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
