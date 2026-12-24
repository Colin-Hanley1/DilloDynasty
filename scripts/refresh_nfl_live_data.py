#!/usr/bin/env python3
"""Download the latest nflverse player-week and roster inputs for live values."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "source" / "nflverse"
NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"


def download(url: str, target: Path, force: bool) -> dict[str, object]:
    if target.exists() and not force:
        return {"path": str(target), "status": "exists", "bytes": target.stat().st_size}
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".part", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        urllib.request.urlretrieve(url, temporary)
        size = temporary.stat().st_size
        if size < 1024:
            raise ValueError(f"Downloaded file is unexpectedly small: {size} bytes")
        temporary.replace(target)
        return {"path": str(target), "status": "downloaded", "bytes": size}
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--season",
        type=int,
        default=datetime.now(timezone.utc).year,
        help="NFL regular season to refresh (default: current year)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--force", action="store_true", help="Redownload existing files")
    args = parser.parse_args()

    files = [
        (
            f"{NFLVERSE_BASE}/players/players.parquet",
            args.output_dir / "players.parquet",
        ),
        (
            f"{NFLVERSE_BASE}/stats_player/stats_player_week_{args.season}.parquet",
            args.output_dir / f"stats_player_week_{args.season}.parquet",
        ),
        (
            f"{NFLVERSE_BASE}/weekly_rosters/roster_weekly_{args.season}.parquet",
            args.output_dir / f"roster_weekly_{args.season}.parquet",
        ),
    ]
    results = [download(url, target, args.force) for url, target in files]
    print(json.dumps({"season": args.season, "files": results}, indent=2))


if __name__ == "__main__":
    main()
