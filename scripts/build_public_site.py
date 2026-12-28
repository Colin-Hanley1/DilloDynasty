"""Build the read-only static bundle used by GitHub Pages.

The local explorer uses ``web/app.py`` to read parquet files and answer API
queries. GitHub Pages cannot run that Python process, so this script preserves
the same frontend while exporting the public-safe, derived responses to JSON.
The browser performs the remaining filtering and sorting client-side.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

try:
    from PIL import Image
except ImportError:  # pragma: no cover - the public build can still run without the optional cache.
    Image = None

ROOT = Path(__file__).resolve().parents[1]
STATIC_SOURCE = ROOT / "web" / "static"
HISTORICAL_ROOKIE_PATH = ROOT / "data" / "fantasy_model_rolling" / "historical_rookie_boards.json"
NFL_WEEKLY_TRENDS_PATH = ROOT / "data" / "fantasy_model_active" / "nfl_weekly_trends.json"
PUBLIC_PROSPECT_FIELDS = """
player_id athlete_name school team_id position class_season final_season snapshot_season snapshot_label
college_year model_stage roster_experience_years experience_gap experience_display_value is_snapshot_model
board_rank active_rank rank_scope combined_board_score combined_rank_driver positional_dominance_score is_boarded
board_tier board_signal fantasy_grade_active fantasy_grade_combined fantasy_grade_ceiling fantasy_grade_risk_adjusted
headshot_url headshot_alt current_fp_per_game pass_yards pass_touchdowns rush_yards rush_touchdowns receiving_yards receiving_touchdowns
current_games career_fp_per_game current_opportunity_per_game current_opportunity current_pass_yard_share
current_rush_yard_share current_receiving_yard_share current_team_opportunity_share current_position_epa_per_play
current_pass_epa_per_play current_rush_epa_per_play current_receiving_epa_per_play current_explosive_rate
current_explosive_plays current_explosive_denominator current_yards_per_attempt current_yards_per_carry
current_yards_per_target current_yards_per_opportunity share_trend team_fpi team_epa_offense team_pass_rate
predicted_snapshot_expected_ppg_3yr predicted_snapshot_expected_3yr predicted_snapshot_ceiling_3yr rolling_raw_score_3yr
primary_board_score_3yr conditional_active_score_3yr predicted_hgb_active_3yr risk_adjusted_score_3yr
probability_hgb_drafted draftability_score draftability_sample_confidence draftability_status
probability_hgb_hurdle_entry_3yr probability_hgb_starter_y3 probability_hgb_starter_if_entry_y3 probability_hgb_elite_y3
probability_hgb_elite_if_entry_y3 probability_hgb_direct_useful_y3 starter_ppg_threshold elite_ppg_threshold
probability_hgb_useful_if_active_y1 probability_hgb_useful_y3 uncertainty_band
prediction_disagreement_3yr profile_cluster role_archetype profile_ood_flag role_ood_flag shallow_history_flag
has_nfl_identity recruiting_stars recruiting_composite recruiting_national_rank height_in weight_lbs date_of_birth
age_at_snapshot birthday_source model_age_at_final
age_at_final first_college_age_est age_adjusted_early_fp_rate age_adjusted_final_fp_rate age_adjusted_peak_fp_rate
age_adjusted_last_two_fp_rate stage_observed_rows confidence_factor stage_model_fallback team_fpi_missing
pass_attempts pass_play_count rush_attempts rush_play_count targets target_play_count receptions
""".split()
sys.path.insert(0, str(ROOT))

from web.app import ModelStore, _read_json, _safe_value, historical_outcome_fields  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_safe_value(payload), allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )


def compact_prospect_payload(payload: dict) -> dict:
    return {
        **payload,
        "rows": [
            {field: row.get(field) for field in PUBLIC_PROSPECT_FIELDS}
            for row in payload.get("rows", [])
        ],
    }


def clear_output(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for child in output.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


class PublicHeadshotCache:
    """Download small, deterministic headshot assets for the static bundle."""

    CACHE_ROOT = ROOT / ".cache" / "public_headshots"
    MAX_BYTES = 8 * 1024 * 1024
    THUMBNAIL_SIZE = (96, 120)

    def __init__(self, output: Path) -> None:
        self.output = output
        self.urls: set[str] = set()

    def collect(self, payload: object) -> None:
        if isinstance(payload, dict):
            source = payload.get("headshot_url")
            if source:
                url = str(source).strip()
                if url.startswith(("http://", "https://")):
                    self.urls.add(url)
            for value in payload.values():
                self.collect(value)
        elif isinstance(payload, list):
            for value in payload:
                self.collect(value)

    @staticmethod
    def filename(url: str) -> str:
        return f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:20]}.webp"

    def _download_one(self, url: str) -> bool:
        self.CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        target = self.CACHE_ROOT / self.filename(url)
        if target.exists() and target.stat().st_size > 0:
            return True
        if Image is None:
            return False

        temporary = target.with_suffix(".tmp.webp")
        try:
            request = Request(url, headers={"User-Agent": "DilloDynasty public site build"})
            with urlopen(request, timeout=15) as response:  # noqa: S310 - URLs come from the model data.
                content = response.read(self.MAX_BYTES + 1)
            if len(content) > self.MAX_BYTES:
                return False
            with Image.open(BytesIO(content)) as image:
                image = image.convert("RGBA")
                image.thumbnail(self.THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
                image.save(temporary, format="WEBP", quality=78, method=6)
            temporary.replace(target)
            return True
        except Exception:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            return False

    def prepare(self) -> dict[str, str]:
        if not self.urls:
            return {}
        if Image is None:
            print("headshots: Pillow unavailable; using remote URLs")
            return {}

        public_dir = self.output / "assets" / "headshots"
        public_dir.mkdir(parents=True, exist_ok=True)
        urls = sorted(self.urls)
        with ThreadPoolExecutor(max_workers=min(12, max(1, len(urls)))) as executor:
            results = list(executor.map(self._download_one, urls))
        successful = [url for url, ok in zip(urls, results) if ok]
        for url in successful:
            shutil.copyfile(self.CACHE_ROOT / self.filename(url), public_dir / self.filename(url))
        print(f"headshots: cached {len(successful)}/{len(urls)} local thumbnails")
        return {
            url: f"./assets/headshots/{self.filename(url)}"
            for url in successful
        }


def export_profiles(store: ModelStore, season: int, rows: list[dict], output: Path, profile_limit: int) -> int:
    written = 0
    for row in rows:
        rank = row.get("board_rank")
        # The curated default board must remain fully explorable even when the
        # public build uses a compact top-N profile export. Boarded players
        # outside that cutoff still need their full comp and timeline payload.
        if profile_limit > 0 and not bool(row.get("is_boarded")) and (rank is None or float(rank) > profile_limit):
            continue
        player_id = row.get("player_id")
        if player_id is None:
            continue
        payload = store.prospect(season, str(player_id), "pre_draft", "rolling", "latest")
        if payload:
            write_json(output / "profiles" / str(season) / f"{player_id}.json", payload)
            written += 1
    return written


def export_legacy_profiles(store: ModelStore, rows: list[dict], output: Path) -> int:
    written = 0
    for row in rows:
        player_id = row.get("player_id")
        if player_id is None:
            continue
        payload = store.profile(str(player_id))
        if payload:
            write_json(output / "profiles" / "legacy" / f"{player_id}.json", payload)
            written += 1
    return written


def export_historical_profiles(store: ModelStore, payload: dict, output: Path) -> int:
    written = 0
    for row in payload.get("rows", []):
        player_id = row.get("player_id")
        class_season = row.get("class_season")
        if player_id is None or class_season is None:
            continue
        profile = store.historical_rookie_profile(int(class_season), str(player_id), "pre_draft")
        if profile:
            write_json(output / "historical-profiles" / str(class_season) / f"{player_id}.json", profile)
            written += 1
    return written


def build(output: Path, profile_limit: int) -> dict[str, object]:
    clear_output(output)
    shutil.copytree(STATIC_SOURCE, output, dirs_exist_ok=True, ignore=shutil.ignore_patterns("README.md", "config.js"))

    store = ModelStore()
    score_season = int(store.rolling_model.get("metrics", {}).get("score_season", 2026))
    data_root = output / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    headshots = PublicHeadshotCache(output)
    historical_payload: dict | None = None
    if HISTORICAL_ROOKIE_PATH.exists():
        historical_payload = _read_json(HISTORICAL_ROOKIE_PATH, {"classes": [], "rows": []})
        historical_payload["rows"] = [
            {
                **row,
                **historical_outcome_fields(row),
                **store.historical_in_progress_fields(row),
            }
            for row in historical_payload.get("rows", [])
        ]
        headshots.collect(historical_payload)
        write_json(data_root / "historical-rookie-boards.json", historical_payload)
    if NFL_WEEKLY_TRENDS_PATH.exists():
        shutil.copyfile(NFL_WEEKLY_TRENDS_PATH, data_root / "dynasty-trends.json")

    summary = store.summary()
    summary["model_seasons"] = [score_season]
    summary["public_static"] = True
    write_json(data_root / "summary.json", summary)

    exported_stages: list[str] = []
    latest_rows: list[dict] = []
    for stage in ("latest", "1", "2", "3", "4"):
        payload = store.prospects_base({
            "season": str(score_season),
            "pipeline": "rolling",
            "snapshot_stage": stage,
        })
        if not payload.get("rows"):
            continue
        headshots.collect(payload)
        write_json(data_root / "prospects" / f"{score_season}-{stage}.json", compact_prospect_payload(payload))
        exported_stages.append(stage)
        if stage == "latest":
            latest_rows = payload["rows"]

    dynasty = store.dynasty_base({
        "season": str(store.active_model.get("metrics", {}).get("as_of_season", 2025)),
        "prospect_season": str(score_season),
        "prospect_model": "pre_draft",
    })
    dynasty_season = dynasty.get("season", 2025)
    headshots.collect(dynasty)
    write_json(data_root / "dynasty" / f"{dynasty_season}-{score_season}.json", dynasty)
    if str(dynasty_season) != "2025":
        # The frontend historically defaulted to 2025 for the active NFL view;
        # keep that URL stable while the payload identifies the actual as-of year.
        write_json(data_root / "dynasty" / f"2025-{score_season}.json", dynasty)

    players = store.filtered_players({"season": "ALL", "position": "ALL", "sort": "production"})
    headshots.collect(players)
    write_json(data_root / "players.json", players)

    headshot_map = headshots.prepare()
    write_json(data_root / "headshots.json", headshot_map)

    public_profiles = export_profiles(store, score_season, latest_rows, output, profile_limit)
    legacy_profiles = export_legacy_profiles(store, players.get("rows", []), output)
    historical_profiles = export_historical_profiles(store, historical_payload or {}, output)

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "static_mode": True,
        "rolling_season": score_season,
        "rolling_model_version": store.rolling_model.get("metrics", {}).get("model_version"),
        "prospect_stages": exported_stages,
        "prospect_count": len(latest_rows),
        "public_profile_count": public_profiles,
        "legacy_profile_count": legacy_profiles,
        "historical_profile_count": historical_profiles,
        "dynasty_count": dynasty.get("total", 0),
        "headshot_count": len(headshot_map),
        "headshot_format": "webp",
        "headshot_dimensions": list(PublicHeadshotCache.THUMBNAIL_SIZE),
        "historical_rookie_classes": len(_read_json(HISTORICAL_ROOKIE_PATH).get("classes", [])) if HISTORICAL_ROOKIE_PATH.exists() else 0,
        "dynasty_trend_season": _read_json(NFL_WEEKLY_TRENDS_PATH).get("season") if NFL_WEEKLY_TRENDS_PATH.exists() else None,
        "dynasty_trend_week": _read_json(NFL_WEEKLY_TRENDS_PATH).get("as_of_week") if NFL_WEEKLY_TRENDS_PATH.exists() else None,
        "notes": "Derived public exports only; raw parquet and local league state are not deployed.",
    }
    write_json(data_root / "manifest.json", manifest)

    (output / "config.js").write_text(
        "window.DYNASTY_CONFIG = { staticMode: true, dataRoot: './data/' };\n",
        encoding="utf-8",
    )
    (output / ".nojekyll").write_text("", encoding="utf-8")
    shutil.copyfile(output / "index.html", output / "404.html")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the public GitHub Pages bundle.")
    parser.add_argument("--output", type=Path, default=ROOT / "dist", help="Output directory for the deployable site.")
    parser.add_argument(
        "--profile-limit",
        type=int,
        default=500,
        help="Export detailed rolling profiles through this board rank; other rows get a lightweight fallback.",
    )
    args = parser.parse_args()
    manifest = build(args.output.resolve(), args.profile_limit)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
