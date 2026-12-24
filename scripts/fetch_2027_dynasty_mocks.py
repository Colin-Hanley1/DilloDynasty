#!/usr/bin/env python3
"""Fetch public 2027 dynasty rookie mock-draft snapshots.

The snapshots are deliberately kept separate from the model and market
comparison files. They are forward-looking proxy draft capital, not actual NFL
draft capital. Each source is scraped from its public HTML page only; this
script does not authenticate, bypass a paywall, or call private app APIs.

Usage:

    python3 scripts/fetch_2027_dynasty_mocks.py
    python3 scripts/fetch_2027_dynasty_mocks.py --source freegm
    python3 scripts/fetch_2027_dynasty_mocks.py --source bigboard --source fantasytradepro
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import datetime, timezone
from html import unescape
from io import StringIO
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "mock_drafts" / "2027"
SOURCE_URLS = {
    "freegm": "https://freegm.com/2027-rookie-mock-draft/",
    "bigboard": "https://www.thebigboard.gg/dynasty/rookie-mock-draft-2027",
    "fantasytradepro": "https://fantasytrade.pro/dynasty-rookie-mock-draft/",
    "tankathon": "https://tankathon.com/nfl/mock-draft",
}
USER_AGENT = "DynastyModel 2027 mock snapshot fetcher/1.0 (+local analytics dashboard)"
POSITIONS = {"QB", "RB", "WR", "TE"}
PICK_RE = re.compile(r"(?<!\d)([1-4])\.(\d{1,2})(?!\d)")
POSITION_RE = re.compile(r"\b(QB|RB|WR|TE)(?=\d|\b)", re.IGNORECASE)
SOURCE_COLUMNS = [
    "mock_year",
    "source",
    "source_url",
    "snapshot_as_of",
    "format",
    "source_rank",
    "mock_pick",
    "mock_pick_label",
    "round",
    "slot",
    "athlete_name",
    "position",
    "school",
    "pick_probability",
    "source_note",
]


def fetched_at() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", unescape(str(value or ""))).strip()


def normalize_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", clean_text(value).lower()).strip("_")


def source_date(text: str, fallback: str) -> str:
    match = re.search(
        r"(?:updated|data dated|last run|values updated)\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})",
        text,
        re.IGNORECASE,
    )
    return match.group(1) if match else fallback


def parse_pick(value: Any) -> tuple[int | None, int | None, int | None, str | None]:
    match = PICK_RE.search(clean_text(value))
    if not match:
        return None, None, None, None
    round_number = int(match.group(1))
    slot = int(match.group(2))
    overall = (round_number - 1) * 12 + slot
    return round_number, slot, overall, f"{round_number}.{slot:02d}"


def clean_player_name(value: Any) -> str:
    name = clean_text(value)
    # FantasyTrade Pro adds class/eligibility notes after a comma. Suffixes
    # are removed for consistent joins with the model's player names.
    name = name.split(",", 1)[0]
    name = re.sub(r"^(?:every week|this week)\s+", "", name, flags=re.IGNORECASE)
    name = re.sub(
        r"\s*(?:RS(?:\s*(?:So|Jr|Sr))?|(?:[2-5](?:st|nd|rd|th)|[2-5])\s*(?:yr|year)|Jr\.?|Sr\.?|II|III|IV|V)$",
        "",
        name,
        flags=re.IGNORECASE,
    )
    return clean_text(name)


def normalize_name(value: Any) -> str:
    name = clean_player_name(value).lower()
    name = name.replace("&", "and")
    return re.sub(r"[^a-z0-9]+", "", name)


def extract_position(value: Any) -> str:
    match = POSITION_RE.search(clean_text(value))
    return match.group(1).upper() if match else ""


def row(
    *,
    source: str,
    as_of: str,
    athlete_name: Any,
    position: Any,
    school: Any = "",
    source_rank: Any = None,
    mock_pick: Any = None,
    mock_pick_label: Any = None,
    pick_probability: Any = None,
    source_note: Any = "",
    format_label: str = "12-team PPR Superflex",
) -> dict[str, Any] | None:
    name = clean_player_name(athlete_name)
    pos = extract_position(position)
    if not name or pos not in POSITIONS:
        return None
    round_number, slot, parsed_overall, parsed_label = parse_pick(mock_pick_label) if mock_pick_label else (None, None, None, None)
    numeric_pick = pd.to_numeric(pd.Series([mock_pick]), errors="coerce").iloc[0]
    if pd.isna(numeric_pick):
        numeric_pick = parsed_overall
    if numeric_pick is None or pd.isna(numeric_pick):
        return None
    if round_number is None:
        overall = int(round(float(numeric_pick)))
        round_number = (overall - 1) // 12 + 1
        slot = (overall - 1) % 12 + 1
        parsed_label = f"{round_number}.{slot:02d}"
    probability = pd.to_numeric(pd.Series([pick_probability]), errors="coerce").iloc[0]
    return {
        "mock_year": 2027,
        "source": source,
        "source_url": SOURCE_URLS[source],
        "snapshot_as_of": as_of,
        "format": format_label,
        "source_rank": int(source_rank) if source_rank is not None and not pd.isna(source_rank) else None,
        "mock_pick": float(numeric_pick),
        "mock_pick_label": parsed_label,
        "round": round_number,
        "slot": slot,
        "athlete_name": name,
        "position": pos,
        "school": clean_text(school),
        "pick_probability": float(probability) if not pd.isna(probability) else None,
        "source_note": clean_text(source_note),
    }


def fetch_html(session: requests.Session, url: str) -> tuple[str, str]:
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.text, fetched_at()


def fetch_freegm(session: requests.Session) -> list[dict[str, Any]]:
    html, fetched = fetch_html(session, SOURCE_URLS["freegm"])
    try:
        from bs4 import BeautifulSoup
        text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", html)
    text = clean_text(text)
    section_start = text.lower().find("projected 2027 12-team rookie mock draft (superflex)")
    section_end = text.lower().find("trade vault", section_start)
    section = text[section_start:section_end if section_end > section_start else None]
    as_of = source_date(section, fetched)
    rows: list[dict[str, Any]] = []
    pattern = re.compile(
        r"(?P<name>[A-Z][A-Za-z.'’\-]*(?:\s+[A-Z][A-Za-z.'’\-]*)*)\s+"
        r"(?P<position>QB|RB|WR|TE)\s+(?P<school>[A-Z]{2,6})\s+"
        r"(?P<pick>[1-4]\.\d{1,2})(?=\s|$)",
        re.IGNORECASE,
    )
    for rank, match in enumerate(pattern.finditer(section), start=1):
        parsed = row(
            source="freegm",
            as_of=as_of,
            athlete_name=match.group("name"),
            position=match.group("position"),
            school=match.group("school"),
            source_rank=rank,
            mock_pick_label=match.group("pick"),
            source_note="Projected rookie mock / weekly consensus",
        )
        if parsed:
            rows.append(parsed)
    return dedupe_rows(rows)


def table_records(html: str) -> list[pd.DataFrame]:
    try:
        tables = pd.read_html(StringIO(html))
    except (ValueError, ImportError):
        return []
    output = []
    for table in tables:
        if table.empty:
            continue
        table = table.copy()
        table.columns = [normalize_column(column) for column in table.columns]
        output.append(table)
    return output


def fetch_bigboard(session: requests.Session) -> list[dict[str, Any]]:
    html, fetched = fetch_html(session, SOURCE_URLS["bigboard"])
    as_of = source_date(clean_text(html), fetched)
    rows: list[dict[str, Any]] = []
    for table in table_records(html):
        pick_column = next((column for column in table.columns if column in {"pick", "pick_1"}), None)
        most_column = next((column for column in table.columns if "most_often" in column), None)
        if pick_column and most_column:
            for _, record in table.iterrows():
                pick_label = record.get(pick_column)
                most = clean_text(record.get(most_column))
                player = re.match(r"(?P<name>.+?)\s+(?P<position>QB|RB|WR|TE)\s*[·•]", most, re.IGNORECASE)
                if not player:
                    continue
                count = re.search(r"(\d+)\s+of\s+(\d+)", most, re.IGNORECASE)
                probability = float(count.group(1)) / float(count.group(2)) if count else None
                parsed = row(
                    source="bigboard",
                    as_of=as_of,
                    athlete_name=player.group("name"),
                    position=player.group("position"),
                    source_rank=parse_pick(pick_label)[2],
                    mock_pick_label=pick_label,
                    pick_probability=probability,
                    source_note="Most common pick in 300 simulated drafts",
                )
                if parsed:
                    rows.append(parsed)
            if rows:
                return dedupe_rows(rows)

    # Fallback to the source's player-average table if the pick-by-pick table
    # changes layout. This retains fractional ADP rather than rounding it.
    for table in table_records(html):
        player_column = next((column for column in table.columns if column in {"player", "player_name"}), None)
        position_column = next((column for column in table.columns if column in {"pos", "position"}), None)
        average_column = next((column for column in table.columns if "avg_pick" in column or column == "average_pick"), None)
        if not player_column or not position_column or not average_column:
            continue
        for rank, (_, record) in enumerate(table.iterrows(), start=1):
            parsed = row(
                source="bigboard",
                as_of=as_of,
                athlete_name=record.get(player_column),
                position=record.get(position_column),
                source_rank=rank,
                mock_pick=record.get(average_column),
                source_note="Average pick across simulated Superflex drafts",
            )
            if parsed:
                rows.append(parsed)
        if rows:
            return dedupe_rows(rows)
    return []


def fetch_fantasytradepro(session: requests.Session) -> list[dict[str, Any]]:
    html, fetched = fetch_html(session, SOURCE_URLS["fantasytradepro"])
    as_of = source_date(clean_text(html), fetched)
    rows: list[dict[str, Any]] = []
    for table in table_records(html):
        pick_column = next((column for column in table.columns if column == "pick"), None)
        player_column = next((column for column in table.columns if column == "player"), None)
        position_column = next((column for column in table.columns if column in {"pos", "position"}), None)
        if not pick_column or not player_column or not position_column:
            continue
        for rank, (_, record) in enumerate(table.iterrows(), start=1):
            pick_label = record.get(pick_column)
            if not parse_pick(pick_label)[0]:
                continue
            parsed = row(
                source="fantasytradepro",
                as_of=as_of,
                athlete_name=record.get(player_column),
                position=record.get(position_column),
                source_rank=rank,
                mock_pick_label=pick_label,
                source_note="Projected Superflex rookie ADP board",
            )
            if parsed:
                rows.append(parsed)
        if rows:
            return dedupe_rows(rows)
    return []


def fetch_tankathon(session: requests.Session) -> list[dict[str, Any]]:
    """Read fantasy-relevant players from Tankathon's NFL mock.

    Tankathon is an NFL mock rather than a dynasty rookie ADP source. The
    overall NFL pick is therefore retained as the proxy pick, and only QB,
    RB, WR, and TE prospects are written into the dynasty-source snapshot.
    The first 48 overall selections cover the useful early-capital range for
    the current 4-round dynasty board.
    """
    html, fetched = fetch_html(session, SOURCE_URLS["tankathon"])
    rows: list[dict[str, Any]] = []
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        BeautifulSoup = None

    if BeautifulSoup is None:
        return rows

    soup = BeautifulSoup(html, "html.parser")
    for anchor in soup.find_all("a"):
        player_text = clean_text(anchor.get_text(" ", strip=True))
        match = re.match(
            r"^(?P<name>.+?)\s+(?P<position>QB|RB|WR|TE)\s*\|\s*(?P<school>.+)$",
            player_text,
            re.IGNORECASE,
        )
        if not match:
            continue

        overall_pick: int | None = None
        # The overall pick is normally the numeric label immediately before
        # the player link inside the same pick card. Walk a few ancestors so
        # minor markup changes do not break the scraper.
        current = anchor
        for _ in range(5):
            current = getattr(current, "parent", None)
            if current is None:
                break
            container_text = clean_text(current.get_text(" ", strip=True))
            prefix = container_text.split(player_text, 1)[0].rstrip()
            pick_match = re.search(r"(?:^|\s)(\d{1,3})\s*$", prefix)
            if pick_match:
                overall_pick = int(pick_match.group(1))
                break
        if overall_pick is None or not 1 <= overall_pick <= 48:
            continue

        parsed = row(
            source="tankathon",
            as_of=source_date(clean_text(soup.get_text(" ", strip=True)), fetched),
            athlete_name=match.group("name"),
            position=match.group("position"),
            school=match.group("school"),
            source_rank=overall_pick,
            mock_pick=overall_pick,
            source_note="NFL mock draft capital proxy; team needs factored into mock",
            format_label="NFL draft capital proxy",
        )
        if parsed:
            rows.append(parsed)
    return dedupe_rows(rows)


def dedupe_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    output: dict[tuple[str, str], dict[str, Any]] = {}
    for item in rows:
        key = (normalize_name(item["athlete_name"]), item["position"])
        if not key[0]:
            continue
        existing = output.get(key)
        if existing is None or (item.get("pick_probability") or 0) > (existing.get("pick_probability") or 0):
            output[key] = item
    return sorted(output.values(), key=lambda item: (item["mock_pick"], item["athlete_name"]))


def write_snapshot(source: str, rows: list[dict[str, Any]]) -> Path:
    if not rows:
        raise RuntimeError(f"{source} returned no usable Superflex rows")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{source}.csv"
    temporary = output.with_name(f".{output.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows({column: item.get(column, "") for column in SOURCE_COLUMNS} for item in rows)
    temporary.replace(output)
    return output


def build_consensus() -> pd.DataFrame:
    frames = []
    for source in SOURCE_URLS:
        path = OUTPUT_DIR / f"{source}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["athlete_name"] = frame["athlete_name"].map(clean_player_name)
        frame["name_key"] = frame["athlete_name"].map(normalize_name)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=SOURCE_COLUMNS + ["sources", "source_count", "mock_adp_mean", "mock_adp_median", "mock_pick_min", "mock_pick_max"])
    combined = pd.concat(frames, ignore_index=True)
    grouped = []
    for (name_key, position), group in combined.groupby(["name_key", "position"], dropna=False):
        group = group.sort_values("mock_pick")
        grouped.append({
            "mock_year": 2027,
            "athlete_name": group.iloc[0]["athlete_name"],
            "position": position,
            "school": next((value for value in group["school"] if clean_text(value)), ""),
            "sources": ",".join(sorted(set(group["source"]))),
            "source_count": int(group["source"].nunique()),
            "mock_adp_mean": float(group["mock_pick"].mean()),
            "mock_adp_median": float(group["mock_pick"].median()),
            "mock_pick_min": float(group["mock_pick"].min()),
            "mock_pick_max": float(group["mock_pick"].max()),
        })
    return pd.DataFrame(grouped).sort_values(["mock_adp_mean", "athlete_name"])


def write_consensus(frame: pd.DataFrame) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "consensus.csv"
    temporary = output.with_name(f".{output.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(output)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=tuple(SOURCE_URLS), help="Fetch one source; repeat for multiple sources.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    })
    fetchers = {
        "freegm": fetch_freegm,
        "bigboard": fetch_bigboard,
        "fantasytradepro": fetch_fantasytradepro,
        "tankathon": fetch_tankathon,
    }
    failures = []
    for source in args.source or list(SOURCE_URLS):
        try:
            rows = fetchers[source](session)
            path = write_snapshot(source, rows)
            print(f"{source}: wrote {len(rows):,} rows to {path.relative_to(ROOT)}")
        except (OSError, RuntimeError, requests.RequestException, ValueError) as error:
            failures.append(f"{source}: {error}")
            print(f"{source}: FAILED — {error}", file=sys.stderr)
    consensus = build_consensus()
    if not consensus.empty:
        path = write_consensus(consensus)
        print(f"consensus: wrote {len(consensus):,} players to {path.relative_to(ROOT)}")
    if failures:
        print("; ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
