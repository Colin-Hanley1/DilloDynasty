#!/usr/bin/env python3
"""Fetch compact weekly ESPN FPI snapshots from the SportsDataverse release.

The source release is organized as one Parquet file per season. This script
keeps that compact layout, retries transient failures, and writes a manifest
with source URLs, checksums, sizes, and retrieval timestamps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


BASE_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "cfb_fpi_weekly/cfb_fpi_weekly_{season}.parquet"
)
DEFAULT_OUTPUT_DIR = Path("data/team_fpi_weekly")
USER_AGENT = "DynastyModel/0.1 team-fpi-weekly-ingestor"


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
                "curl",
                "-L",
                "--fail",
                "--silent",
                "--show-error",
                "--max-time",
                str(timeout),
                "-A",
                USER_AGENT,
                "-o",
                str(temporary),
                url,
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                detail = completed.stderr.strip() or f"curl exited with {completed.returncode}"
                raise RuntimeError(detail)
            temporary.replace(destination)
            return
        except (OSError, RuntimeError) as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))

    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last_error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-season", type=int, default=2010)
    parser.add_argument("--end-season", type=int, default=datetime.now().year)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="record unavailable seasons and exit successfully",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.start_season > args.end_season:
        raise SystemExit("--start-season must be less than or equal to --end-season")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    records: list[dict[str, object]] = []
    failures: list[int] = []

    for season in range(args.start_season, args.end_season + 1):
        filename = f"cfb_fpi_weekly_{season}.parquet"
        destination = args.output_dir / filename
        url = BASE_URL.format(season=season)
        retrieved_at = datetime.now(timezone.utc).isoformat()

        if destination.exists() and not args.force:
            status = "existing"
        else:
            try:
                download(url, destination, args.retries, args.timeout)
                status = "downloaded"
            except Exception as error:  # noqa: BLE001 - preserve season-level failure details
                destination.unlink(missing_ok=True)
                status = f"error: {error}"
                failures.append(season)

        record: dict[str, object] = {
            "season": season,
            "filename": filename,
            "url": url,
            "retrieved_at": retrieved_at,
            "status": status,
        }
        if destination.exists():
            record["size_bytes"] = destination.stat().st_size
            record["sha256"] = sha256_file(destination)
        records.append(record)
        print(f"{season}: {status}")

    manifest = {
        "dataset": "team_fpi_weekly",
        "source": "SportsDataverse cfb_fpi_weekly release (ESPN-derived)",
        "source_release": "cfb_fpi_weekly",
        "coverage_requested": {"start_season": args.start_season, "end_season": args.end_season},
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if failures and not args.allow_missing:
        print(
            "Missing or failed seasons: "
            + ", ".join(str(season) for season in failures)
            + ". Re-run with --allow-missing only if partial coverage is intentional.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
