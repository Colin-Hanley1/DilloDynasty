"""Fetch optional dynasty-market comparison snapshots.

The dashboard reads normalized CSV snapshots from ``data/market_sources`` so
the UI stays fast and the model is never silently blended with market data.

Sources:

* FantasyCalc's public current-values JSON endpoint. The default request is
  12-team, full-PPR superflex dynasty values.
* FantasyPros' public PPR dynasty consensus rankings page.
* Dynasty Nerds' public rankings page. The scraper first looks for a public
  CSV/export link or embedded ranking state and falls back to the rendered
  HTML table. It does not authenticate or access premium app data.

Usage:

    python3 scripts/fetch_market_sources.py
    python3 scripts/fetch_market_sources.py --source fantasypros
    python3 scripts/fetch_market_sources.py --source fantasycalc
    python3 scripts/fetch_market_sources.py --source dynastynerds

The current environment may not have outbound DNS/network access. In that
case this command exits non-zero without touching an existing snapshot.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from html import unescape
from io import StringIO
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "market_sources"
FANTASYCALC_URL = "https://api.fantasycalc.com/values/current"
FANTASYPROS_URL = "https://www.fantasypros.com/nfl/fantasy-football-rankings/dynasty-superflex.php?print=true"
DYNASTYNERDS_URL = "https://www.dynastynerds.com/dynasty-rankings/superflex/"
USER_AGENT = "DynastyModel market snapshot fetcher/1.0 (+local analytics dashboard)"
POSITION_RE = re.compile(r"\b(QB|RB|WR|TE)\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def fetched_at() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", unescape(str(value or ""))).strip()


def number(value: Any) -> float | None:
    if value is None:
        return None
    match = NUMBER_RE.search(clean_text(value).replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def integer(value: Any) -> int | None:
    parsed = number(value)
    return int(parsed) if parsed is not None else None


def request_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
    })
    return session


def write_snapshot(source: str, rows: Iterable[dict[str, Any]]) -> Path:
    rows = list(rows)
    if not rows:
        raise RuntimeError(f"{source} returned no usable player rows")

    output = OUT_DIR / f"{source}.csv"
    temporary = output.with_name(f".{output.name}.tmp")
    columns = [
        "athlete_name",
        "position",
        "team",
        "market_rank",
        "market_value",
        "market_id",
        "market_as_of",
        "market_format",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in columns} for row in rows)
    temporary.replace(output)
    return output


def fetch_fantasycalc(
    session: requests.Session,
    *,
    num_qbs: int = 2,
    num_teams: int = 12,
    ppr: float = 1,
) -> list[dict[str, Any]]:
    response = session.get(
        FANTASYCALC_URL,
        params={
            "isDynasty": "true",
            "numQbs": num_qbs,
            "numTeams": num_teams,
            "ppr": ppr,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise RuntimeError("FantasyCalc response was not a list")

    as_of = fetched_at()
    rows = []
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        player = entry.get("player") if isinstance(entry.get("player"), dict) else {}
        name = clean_text(player.get("name"))
        position = clean_text(player.get("position")).upper()
        if not name or position not in {"QB", "RB", "WR", "TE"}:
            continue
        rows.append({
            "athlete_name": name,
            "position": position,
            "team": clean_text(player.get("maybeTeam")) or "FA",
            "market_rank": entry.get("overallRank"),
            "market_value": entry.get("value"),
            "market_id": player.get("id") or player.get("sleeperId") or "",
            "market_as_of": as_of,
            "market_format": "12-team full-PPR superflex",
        })
    rows.sort(key=lambda row: (
        row["market_rank"] is None,
        row["market_rank"] if row["market_rank"] is not None else float("inf"),
    ))
    return rows


FANTASYPROS_PLAYER_RE = re.compile(
    r"^(?P<name>.+?)\s*(?:\((?P<position>QB|RB|WR|TE)\s*-\s*(?P<team>[A-Z]{2,4})\)|\b(?P<position_inline>QB|RB|WR|TE)\s*-\s*(?P<team_inline>[A-Z]{2,4})\b)$",
    re.IGNORECASE,
)


def _fantasypros_record(record: dict[str, Any], as_of: str) -> dict[str, Any] | None:
    lowered = {str(key).lower().replace(" ", "_"): value for key, value in record.items()}

    def get(*keys: str) -> Any:
        for key in keys:
            if key in lowered:
                return lowered[key]
        return None

    raw_player = clean_text(get("player", "player_(team)", "player_name", "name", "full_name"))
    rank = integer(get("rank", "#", "overall_rank", "overallrank", "ecr", "rank_ecr"))
    position = clean_text(get("position", "pos", "player_position")).upper()
    team = clean_text(get("team", "player_team", "team_abbr"))
    match = FANTASYPROS_PLAYER_RE.match(raw_player)
    if match:
        raw_player = clean_text(match.group("name"))
        position = (match.group("position") or match.group("position_inline") or position).upper()
        team = team or match.group("team") or match.group("team_inline") or ""
    else:
        # Some table versions render "Player (Team)" and expose the position
        # in a separate column. Remove only the team/position suffix when it
        # is unambiguously present.
        suffix = re.search(r"\s*\((QB|RB|WR|TE)\s*-\s*([A-Z]{2,4})\)\s*$", raw_player, re.IGNORECASE)
        if suffix:
            position = position or suffix.group(1).upper()
            team = team or suffix.group(2).upper()
            raw_player = clean_text(raw_player[:suffix.start()])
        else:
            suffix = re.search(r"\s+([A-Z]{2,4})\s+(QB|RB|WR|TE)\s*$", raw_player, re.IGNORECASE)
            if suffix:
                team = team or suffix.group(1).upper()
                position = position or suffix.group(2).upper()
                raw_player = clean_text(raw_player[:suffix.start()])
    if position not in {"QB", "RB", "WR", "TE"}:
        match = POSITION_RE.search(position)
        position = match.group(1).upper() if match else ""
    if not raw_player or position not in {"QB", "RB", "WR", "TE"}:
        return None
    return {
        "athlete_name": raw_player,
        "position": position,
        "team": team,
        "market_rank": rank,
        "market_value": None,
        "market_id": "",
        "market_as_of": as_of,
        "market_format": "PPR superflex",
    }


def _extract_fantasypros_dom_rows(html: str, as_of: str) -> list[dict[str, Any]]:
    """Extract full ranking rows from the public HTML table when present."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict[str, Any]] = []
    for table in soup.find_all("table"):
        for tr in table.find_all("tr"):
            cells = tr.find_all("td")
            if len(cells) < 2:
                continue
            rank = integer(cells[0].get_text(" ", strip=True))
            if rank is None:
                continue
            anchor = tr.find("a", href=re.compile(r"/nfl/.*player", re.IGNORECASE))
            raw_player = clean_text(anchor.get_text(" ", strip=True) if anchor else cells[1].get_text(" ", strip=True))
            row_text = clean_text(tr.get_text(" ", strip=True))
            position = ""
            team = ""
            match = re.search(r"\b([A-Z]{2,4})\s+(QB|RB|WR|TE)\b", row_text, re.IGNORECASE)
            if match:
                team, position = match.group(1).upper(), match.group(2).upper()
            else:
                match = re.search(r"\b(QB|RB|WR|TE)\s*-\s*([A-Z]{2,4})\b", row_text, re.IGNORECASE)
                if match:
                    position, team = match.group(1).upper(), match.group(2).upper()
            normalized = _fantasypros_record({
                "rank": rank,
                "player_(team)": f"{raw_player} ({position} - {team})",
            }, as_of)
            if normalized:
                rows.append(normalized)
    return rows


def _extract_fantasypros_text_rows(html: str, as_of: str) -> list[dict[str, Any]]:
    """Parse the public cheat-sheet list layout used by FantasyPros."""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", html)
    text = clean_text(text)
    rows: list[dict[str, Any]] = []
    pattern = re.compile(
        r"(?<!\d)(?P<rank>\d{1,3})\.\s+(?P<name>.+?)\s+(?P<position>QB|RB|WR|TE)\s*-\s*(?P<team>[A-Z]{2,4})(?=\s|$)",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        name = clean_text(match.group("name"))
        # Avoid turning section labels or expert names into player records.
        if not name or len(name) > 60 or any(token in name.lower() for token in ("rankings", "experts", "consensus")):
            continue
        rows.append({
            "athlete_name": name,
            "position": match.group("position").upper(),
            "team": match.group("team").upper(),
            "market_rank": int(match.group("rank")),
            "market_value": None,
            "market_id": "",
            "market_as_of": as_of,
            "market_format": "superflex",
        })
    return rows


def fetch_fantasypros(session: requests.Session) -> list[dict[str, Any]]:
    response = session.get(FANTASYPROS_URL, timeout=30)
    response.raise_for_status()
    as_of = fetched_at()
    rows: list[dict[str, Any]] = []
    rows.extend(_extract_fantasypros_dom_rows(response.text, as_of))
    try:
        tables = pd.read_html(StringIO(response.text))
    except (ValueError, ImportError):
        tables = []
    for table in tables:
        if table.empty:
            continue
        table.columns = [clean_text(column).lower().replace(" ", "_") for column in table.columns]
        if not any("player" in column or "name" in column for column in table.columns):
            continue
        for record in table.to_dict(orient="records"):
            normalized = _fantasypros_record(record, as_of)
            if normalized:
                rows.append(normalized)

    # The public page has had both table and list layouts. Embedded JSON is a
    # useful fallback for a list layout, while still staying on the public page.
    for record in _extract_embedded_records(response.text):
        normalized = _fantasypros_record(record, as_of)
        if normalized:
            rows.append(normalized)
    rows.extend(_extract_fantasypros_text_rows(response.text, as_of))
    return _dedupe_market_rows(rows)


def _flatten_records(value: Any) -> list[dict[str, Any]]:
    """Find player-like dicts in arbitrary embedded JSON state."""
    found: list[dict[str, Any]] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            keys = {str(key).lower() for key in node}
            name_key = next((key for key in ("name", "player", "player_name", "playername", "athlete_name", "fullname", "displayname") if key in keys), None)
            position_key = next((key for key in ("position", "pos", "positionname") if key in keys), None)
            rank_key = next((key for key in ("rank", "overallrank", "overall_rank", "ranking") if key in keys), None)
            value_key = next((key for key in ("value", "market_value", "dynastyvalue", "dynasty_value") if key in keys), None)
            if name_key and position_key and (rank_key or value_key):
                found.append(node)
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(value)
    return found


def _extract_embedded_records(html: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    script_pattern = re.compile(r"<script(?:[^>]+)?>(.*?)</script>", re.IGNORECASE | re.DOTALL)
    for script in script_pattern.findall(html):
        text = script.strip()
        if not text or not ("position" in text.lower() and ("rank" in text.lower() or "value" in text.lower())):
            continue
        candidates = [text]
        next_data = re.search(r"<script[^>]+id=[\"']__NEXT_DATA__[\"'][^>]*>(.*?)</script>", html, re.IGNORECASE | re.DOTALL)
        if next_data:
            candidates.append(next_data.group(1))
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            records.extend(_flatten_records(parsed))
    return records


def _record_from_mapping(record: dict[str, Any], as_of: str) -> dict[str, Any] | None:
    lowered = {str(key).lower(): value for key, value in record.items()}

    def get(*keys: str) -> Any:
        for key in keys:
            if key in lowered:
                value = lowered[key]
                if isinstance(value, dict):
                    return value.get("name") or value.get("value") or value.get("id")
                return value
        return None

    name = clean_text(get("athlete_name", "player_name", "playername", "player", "name", "fullname", "full_name", "displayname"))
    position = clean_text(get("position", "pos", "player_position", "positionname")).upper()
    if position not in {"QB", "RB", "WR", "TE"}:
        match = POSITION_RE.search(position)
        position = match.group(1).upper() if match else ""
    if not name or not position:
        return None
    return {
        "athlete_name": name,
        "position": position,
        "team": clean_text(get("team", "player_team", "team_abbr")),
        "market_rank": integer(get("market_rank", "overall_rank", "overallrank", "rank", "ranking")),
        "market_value": number(get("market_value", "value", "dynasty_value", "dynastyvalue")),
        "market_id": clean_text(get("market_id", "id", "player_id")),
        "market_as_of": clean_text(get("market_as_of", "as_of", "updated_at", "last_updated")) or as_of,
        "market_format": clean_text(get("market_format", "format", "scoring_format")),
    }


def _extract_export_links(html: str, base_url: str) -> list[str]:
    links = []
    for href in re.findall(r"(?:href|data-href|data-url)=[\"']([^\"']+)[\"']", html, re.IGNORECASE):
        lowered = href.lower()
        if ".csv" in lowered or "export" in lowered or "download" in lowered:
            links.append(urljoin(base_url, unescape(href)))
    return list(dict.fromkeys(links))


def _extract_html_table_rows(html: str, as_of: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        tables = pd.read_html(StringIO(html))
    except (ValueError, ImportError):
        tables = []
    for table in tables:
        if table.empty:
            continue
        table.columns = [clean_text(column).lower().replace(" ", "_") for column in table.columns]
        for record in table.to_dict(orient="records"):
            normalized = _record_from_mapping(record, as_of)
            if normalized:
                rows.append(normalized)
    return rows


def _dedupe_market_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (re.sub(r"[^a-z0-9]+", "", row["athlete_name"].lower()), row["position"])
        if not key[0]:
            continue
        existing = deduped.get(key)
        if existing is None or (
            existing.get("market_rank") is None and row.get("market_rank") is not None
        ):
            deduped[key] = row
    output = list(deduped.values())
    output.sort(key=lambda row: (
        row.get("market_rank") is None,
        row.get("market_rank") if row.get("market_rank") is not None else float("inf"),
        -(row.get("market_value") or 0),
    ))
    return output


def fetch_dynastynerds(session: requests.Session) -> list[dict[str, Any]]:
    response = session.get(DYNASTYNERDS_URL, timeout=30)
    response.raise_for_status()
    html = response.text
    as_of = fetched_at()
    rows: list[dict[str, Any]] = []

    # Prefer a public export if the page exposes one. This usually includes
    # all rows even when the visible table is paginated to the first 25.
    for export_url in _extract_export_links(html, response.url):
        try:
            export_response = session.get(export_url, timeout=30)
            export_response.raise_for_status()
        except requests.RequestException:
            continue
        content_type = export_response.headers.get("content-type", "").lower()
        if ".csv" not in export_url.lower() and "csv" not in content_type:
            continue
        try:
            export_table = pd.read_csv(StringIO(export_response.text))
        except (pd.errors.ParserError, ValueError):
            continue
        for record in export_table.to_dict(orient="records"):
            normalized = _record_from_mapping(record, as_of)
            if normalized:
                normalized["market_format"] = "superflex"
                rows.append(normalized)
        if rows:
            break

    # Public ranking state is more reliable than CSS selectors when present.
    for record in _extract_embedded_records(html):
        normalized = _record_from_mapping(record, as_of)
        if normalized:
            normalized["market_format"] = "superflex"
            rows.append(normalized)

    # Finally parse any server-rendered tables. This also handles future HTML
    # layout changes as long as the table retains named columns.
    for normalized in _extract_html_table_rows(html, as_of):
        normalized["market_format"] = "superflex"
        rows.append(normalized)
    return _dedupe_market_rows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        choices=("fantasypros", "fantasycalc", "dynastynerds"),
        help="Fetch only this source; repeat to fetch both (default: both).",
    )
    parser.add_argument("--num-qbs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--num-teams", type=int, default=12)
    parser.add_argument("--ppr", type=float, choices=(0, 0.5, 1), default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sources = args.source or ["fantasypros", "fantasycalc", "dynastynerds"]
    session = request_session()
    fetchers = {
        "fantasypros": lambda: fetch_fantasypros(session),
        "fantasycalc": lambda: fetch_fantasycalc(
            session,
            num_qbs=args.num_qbs,
            num_teams=args.num_teams,
            ppr=args.ppr,
        ),
        "dynastynerds": lambda: fetch_dynastynerds(session),
    }
    failures = []
    for source in sources:
        try:
            rows = fetchers[source]()
            output = write_snapshot(source, rows)
            print(f"{source}: wrote {len(rows):,} rows to {output.relative_to(ROOT)}")
        except (OSError, RuntimeError, requests.RequestException, ValueError) as error:
            failures.append(f"{source}: {error}")
            print(f"{source}: FAILED — {error}", file=sys.stderr)
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
