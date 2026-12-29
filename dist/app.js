function createDefaultLeague() {
  return {
    version: 1,
    leagueName: "My dynasty league",
    activeTeamId: "team-1",
    settings: { qb: "1", rb: "2", wr: "3", te: "1", flex: "2", superflex_slots: "0", superflex: false },
    teams: Array.from({ length: 12 }, (_, index) => ({ id: "team-" + (index + 1), name: "Team " + (index + 1), roster: [], picks: [], starters: [] })),
  };
}

function normalizeLeague(raw) {
  const fallback = createDefaultLeague();
  const source = raw && typeof raw === "object" ? raw : {};
  const rawTeams = Array.isArray(source.teams) && source.teams.length ? source.teams : fallback.teams;
  const teams = rawTeams.map((team, index) => ({
    id: String(team?.id || "team-" + (index + 1)),
    name: String(team?.name || "Team " + (index + 1)),
    roster: Array.isArray(team?.roster) ? team.roster.map(String) : [],
    picks: Array.isArray(team?.picks) ? team.picks : typeof team?.picks === "string" ? team.picks.split(",").map((pick) => pick.trim()).filter(Boolean) : [],
    starters: Array.isArray(team?.starters) ? team.starters.map(String) : Array.isArray(team?.starting_lineup) ? team.starting_lineup.map(String) : [],
  }));
  const activeTeamId = String(source.activeTeamId || source.active_team_id || teams[0].id);
  return {
    version: 1,
    leagueName: String(source.leagueName || source.league_name || fallback.leagueName),
    activeTeamId: teams.some((team) => team.id === activeTeamId) ? activeTeamId : teams[0].id,
    settings: { ...fallback.settings, ...(source.settings && typeof source.settings === "object" ? source.settings : {}) },
    teams,
  };
}

const state = {
  mode: "prospects",
  prospectSeason: "2026",
  prospectPipeline: "rolling",
  prospectSnapshotStage: "latest",
  prospectPool: "boarded",
  prospectPosition: "ALL",
  prospectTier: "ALL",
  prospectModel: "pre_draft",
  prospectSort: "grade",
  prospectSortDirection: "asc",
  prospectMetric: "",
  prospectMetricMin: "",
  prospectVolumeField: "",
  prospectVolumeMin: "",
  prospectSearch: "",
  // Historical artifacts are keyed by the last college season; the UI labels
  // them by the following draft year. Default to the latest class with NFL
  // outcomes available rather than the current incoming class.
  historicalSeason: "2024",
  historicalModel: "pre_draft",
  historicalPosition: "ALL",
  historicalStatus: "ALL",
  historicalSort: "rank",
  historicalSortDirection: "asc",
  historicalSearch: "",
  dynastySeason: "2026",
  dynastyFormat: "superflex",
  dynastyProspectSeason: "2026",
  dynastyIncludeProspects: true,
  dynastyPostDraft: false,
  dynastyPosition: "ALL",
  dynastyTrendWindow: "4",
  dynastyShowFringe: false,
  dynastySort: "value",
  dynastySortDirection: "desc",
  dynastyMetric: "",
  dynastyMetricMin: "",
  dynastySearch: "",
  querySource: "rookie",
  queryPosition: "ALL",
  queryMetric: "explosive_rate",
  queryMetricMin: "",
  queryVolumeField: "native_plays",
  queryVolumeMin: "100",
  querySearch: "",
  queryPool: "boarded",
  queryPayload: null,
  compareFormat: "superflex",
  compareLeft: "",
  compareRight: "",
  compareUniverse: [],
  compareUniversePromise: null,
  moversTrendWindow: "4",
  moversPosition: "ALL",
  moversPayload: null,
  managerTeamName: "My dynasty team",
  managerRoster: [],
  managerPicks: "",
  managerTeams: "12",
  managerQb: "1",
  managerRb: "2",
  managerWr: "3",
  managerTe: "1",
  managerFlex: "2",
  managerSuperflexSlots: "0",
  managerPosition: "ALL",
  managerSearch: "",
  managerFinderAssets: [],
  managerFinderKey: "",
  managerAutoStarterIds: [],
  managerLeague: createDefaultLeague(),
  historySeason: "ALL",
  historyPosition: "ALL",
  historySort: "production",
  historySearch: "",
  activeRequest: 0,
};

let managerSaveTimer = null;
let managerRefreshTimer = null;
let managerTradeRefreshTimer = null;
let managerRefreshGeneration = 0;

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const html = (value) => String(value ?? "").replace(/[&<>'"]/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;",
}[character]));
const numeric = (value) => value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value)) ? Number(value) : null;
const number = (value, digits = 0) => numeric(value) === null ? "—" : new Intl.NumberFormat("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(Number(value));
const calendarYear = (value) => numeric(value) === null ? "—" : String(Math.trunc(Number(value)));
const compact = (value, digits = 0) => numeric(value) === null ? "—" : new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: digits }).format(Number(value));
const percent = (value) => numeric(value) === null ? "—" : `${(Number(value) <= 1 ? Number(value) * 100 : Number(value)).toFixed(0)}%`;
const score = (value) => numeric(value) === null ? "—" : Number(value).toFixed(0);
const grade = (value) => numeric(value) === null ? "—" : Number(value).toFixed(1);
const slug = (value) => String(value || "unknown").toLowerCase().replace(/[^a-z0-9]+/g, "-");
const truthy = (value) => value === true || ["true", "1", "yes", "y"].includes(String(value).toLowerCase());
function readableRole(value, fallback = "Prospect") {
  const label = String(value || "").trim().replaceAll("_", " ");
  if (!label || /snapshot|stage specific|fallback|unknown|cluster/i.test(label)) return fallback;
  return label;
}

function collegeStageLabel(value) {
  return ({ 1: "freshman-year", 2: "sophomore-year", 3: "junior-year", 4: "senior-year" }[Number(value)] || "college-year");
}
function playerInitials(name) {
  const parts = String(name || "?").trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "?";
  return parts.length === 1 ? parts[0].slice(0, 2).toUpperCase() : `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

function abbreviatedPlayerName(name) {
  const parts = String(name || "Unknown player").trim().split(/\s+/).filter(Boolean);
  if (parts.length < 2) return parts[0] || "Unknown player";
  const suffixes = new Set(["jr", "sr", "ii", "iii", "iv", "v"]);
  const suffix = suffixes.has(parts.at(-1).replace(/\./g, "").toLowerCase()) ? parts.pop() : "";
  const first = parts.shift();
  const last = parts.join(" ");
  const initial = first.includes(".") ? first : `${first[0]}.`;
  return `${initial} ${last}${suffix ? ` ${suffix}` : ""}`;
}

function tablePlayerName(name) {
  const full = String(name || "Unknown player").trim() || "Unknown player";
  return `<strong class="player-name-full" title="${html(full)}">${html(full)}</strong><strong class="player-name-compact" title="${html(full)}">${html(abbreviatedPlayerName(full))}</strong>`;
}

let headshotMap = {};

function resolvedHeadshotUrl(player) {
  const sourceUrl = String(player?.headshot_url || "").trim();
  return headshotMap[sourceUrl] || sourceUrl;
}

function handleHeadshotError(image) {
  const fallback = image?.dataset?.headshotFallback;
  if (fallback && !image.dataset.headshotFallbackTried) {
    image.dataset.headshotFallbackTried = "1";
    image.src = fallback;
    return;
  }
  const parent = image?.parentElement;
  image?.remove();
  parent?.classList.add("headshot-missing");
}

function playerHeadshot(player, className = "player-headshot") {
  const name = player?.headshot_alt || player?.athlete_name || "Player";
  const sourceUrl = String(player?.headshot_url || "").trim();
  const url = resolvedHeadshotUrl(player);
  const fallback = playerInitials(name);
  const deferred = className === "player-headshot";
  const image = url
    ? `<img ${deferred ? `data-headshot-src="${html(url)}"` : `src="${html(url)}"`} ${url !== sourceUrl && sourceUrl ? `data-headshot-fallback="${html(sourceUrl)}"` : ""} alt="" loading="${deferred ? "lazy" : "eager"}" decoding="async" ${deferred ? "fetchpriority=\"low\"" : ""} onerror="handleHeadshotError(this)">`
    : "";
  return `<span class="${className}${url ? " has-image" : " headshot-missing"}" role="img" aria-label="${html(name)} headshot"><span class="headshot-initials">${fallback}</span>${image}</span>`;
}

let headshotObserver = null;
function initLazyHeadshots(root = document) {
  const images = [...root.querySelectorAll("img[data-headshot-src]")];
  if (!images.length) return;
  const load = (image) => {
    const source = image.dataset.headshotSrc;
    if (!source) return;
    image.src = source;
    image.removeAttribute("data-headshot-src");
  };
  if (!("IntersectionObserver" in window)) {
    images.forEach(load);
    return;
  }
  headshotObserver ||= new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      load(entry.target);
      headshotObserver.unobserve(entry.target);
    });
  }, { rootMargin: "120px 0px" });
  images.forEach((image) => headshotObserver.observe(image));
}
const siteConfig = window.DYNASTY_CONFIG || {};
const staticSite = Boolean(siteConfig.staticMode);
const staticDataRoot = String(siteConfig.dataRoot || "./data/").replace(/\/?$/, "/");
const staticDataCache = new Map();

async function staticJSON(file) {
  if (!staticDataCache.has(file)) {
    const response = await fetch(staticDataRoot + file);
    if (!response.ok) throw new Error(`Public data file unavailable: ${file}`);
    staticDataCache.set(file, response.json());
  }
  return staticDataCache.get(file);
}

async function staticProfileJSON(file) {
  const cacheKey = `profile:${file}`;
  if (!staticDataCache.has(cacheKey)) {
    const response = await fetch(new URL(`./${file}`, window.location.href));
    if (!response.ok) throw new Error(`Public profile file unavailable: ${file}`);
    staticDataCache.set(cacheKey, response.json());
  }
  return staticDataCache.get(cacheKey);
}

function staticParamURL(path) {
  return new URL(path, window.location.href);
}

function staticValue(row, key) {
  const value = row?.[key];
  return numeric(value);
}

function staticMetricValue(row, metric) {
  const position = String(row?.position || row?.final_position || "").toUpperCase();
  if (metric === "share") {
    if (position === "QB") return staticValue(row, "current_pass_yard_share");
    if (position === "RB") return staticValue(row, "current_rush_yard_share");
    return staticValue(row, "current_receiving_yard_share");
  }
  const columns = {
    explosive_rate: "current_explosive_rate",
    epa_play: "current_position_epa_per_play",
    pass_epa_play: "current_pass_epa_per_play",
    rush_epa_play: "current_rush_epa_per_play",
    receiving_epa_play: "current_receiving_epa_per_play",
    fp_per_game: "current_fp_per_game",
    opportunity_per_game: "current_opportunity_per_game",
    yards_per_opportunity: "current_yards_per_opportunity",
    draftability: "draftability_score",
  };
  return staticValue(row, columns[metric] || metric);
}

function staticCompare(a, b, ascending = true) {
  const av = a === null || a === undefined || Number.isNaN(Number(a)) ? null : Number(a);
  const bv = b === null || b === undefined || Number.isNaN(Number(b)) ? null : Number(b);
  if (av === null && bv === null) return 0;
  if (av === null) return 1;
  if (bv === null) return -1;
  return (av - bv) * (ascending ? 1 : -1);
}

function staticProspectSort(rows, sort, direction) {
  const ascending = direction === "asc";
  const sorted = [...rows];
  const tierOrder = { "Tier 1": 1, "Tier 2": 2, "Tier 3": 3, Monitor: 4, Watch: 5 };
  sorted.sort((a, b) => {
    if (sort === "position") {
      const positionCompare = String(a.position || "").localeCompare(String(b.position || "")) * (ascending ? 1 : -1);
      return positionCompare || staticCompare(a.board_rank, b.board_rank, true);
    }
    if (sort === "name") return String(a.athlete_name || "").localeCompare(String(b.athlete_name || "")) * (ascending ? 1 : -1);
    if (sort === "snapshot") return staticCompare(a.model_stage, b.model_stage, ascending);
    if (sort === "tier") return staticCompare(tierOrder[a.board_tier] || 99, tierOrder[b.board_tier] || 99, ascending);
    if (sort === "draftability") return staticCompare(a.draftability_score ?? a.probability_hgb_drafted, b.draftability_score ?? b.probability_hgb_drafted, ascending);
    if (["explosive_rate", "epa_play", "pass_epa_play", "rush_epa_play", "receiving_epa_play", "fp_per_game", "opportunity_per_game", "yards_per_opportunity", "share"].includes(sort)) return staticCompare(staticMetricValue(a, sort), staticMetricValue(b, sort), ascending);
    if (sort === "projection") return staticCompare(a.primary_board_score_3yr, b.primary_board_score_3yr, ascending);
    if (sort === "active") return staticCompare(a.conditional_active_score_3yr ?? a.predicted_hgb_active_3yr, b.conditional_active_score_3yr ?? b.predicted_hgb_active_3yr, ascending);
    if (sort === "ceiling") return staticCompare(a.fantasy_grade_ceiling, b.fantasy_grade_ceiling, ascending);
    if (sort === "team_fpi") return staticCompare(a.team_fpi, b.team_fpi, ascending);
    if (sort === "entry") return staticCompare(a.probability_hgb_hurdle_entry_3yr, b.probability_hgb_hurdle_entry_3yr, ascending);
    if (sort === "certainty") return staticCompare(a.prediction_disagreement_3yr, b.prediction_disagreement_3yr, ascending);
    return staticCompare(a.board_rank, b.board_rank, ascending);
  });
  return sorted;
}

function staticProspectPayload(base, url) {
  const params = url.searchParams;
  const position = (params.get("position") || "ALL").toUpperCase();
  const pool = (params.get("pool") || "board").toLowerCase();
  const tier = params.get("tier") || "ALL";
  const search = (params.get("q") || "").trim().toLowerCase();
  const sort = (params.get("sort") || "grade").toLowerCase();
  const direction = params.get("direction") || (sort === "draftability" ? "desc" : "asc");
  const metric = (params.get("metric") || "").toLowerCase();
  const metricMin = params.get("metric_min") === "" ? null : Number(params.get("metric_min"));
  const volumeField = (params.get("volume_field") || "").toLowerCase();
  const volumeMin = params.get("volume_min") === "" ? null : Number(params.get("volume_min"));
  const volumeColumns = {
    games: "current_games", opportunity: "current_opportunity", native_plays: "current_explosive_denominator",
    pass_attempts: "pass_attempts", pass_plays: "pass_play_count", rush_attempts: "rush_attempts",
    rush_plays: "rush_play_count", targets: "targets", target_plays: "target_play_count",
    receptions: "receptions", pass_yards: "pass_yards", rush_yards: "rush_yards", receiving_yards: "receiving_yards",
  };
  let rows = (base.rows || []).map((row) => ({ ...row }));
  if (pool === "boarded") rows = rows.filter((row) => row.is_boarded);
  if (position !== "ALL") rows = rows.filter((row) => String(row.position || "").toUpperCase() === position);
  if (tier !== "ALL") rows = rows.filter((row) => row.board_tier === tier);
  if (search) rows = rows.filter((row) => `${row.athlete_name || ""} ${row.school || ""}`.toLowerCase().includes(search));
  if (metric && Number.isFinite(metricMin)) rows = rows.filter((row) => {
    const value = staticMetricValue(row, metric);
    return value !== null && value >= metricMin;
  });
  if (volumeField && Number.isFinite(volumeMin)) rows = rows.filter((row) => {
    const value = staticValue(row, volumeColumns[volumeField]);
    return value !== null && value >= volumeMin;
  });

  // Board rank is a view-relative display rank. Recalculate it after every
  // active filter so a position, tier, search, metric, or volume view starts
  // at #1 without changing the underlying model score or sort behavior.
  const boardOrdered = [...rows].sort((a, b) => staticCompare(
    a.combined_board_score ?? a.post_draft_board_score_3yr ?? a.primary_board_score_3yr ?? a.draftability_score,
    b.combined_board_score ?? b.post_draft_board_score_3yr ?? b.primary_board_score_3yr ?? b.draftability_score,
    false,
  ));
  const activeOrdered = [...rows].sort((a, b) => staticCompare(
    a.conditional_active_score_3yr ?? a.predicted_hgb_active_3yr,
    b.conditional_active_score_3yr ?? b.predicted_hgb_active_3yr,
    false,
  ));
  const activeRanks = new Map(activeOrdered.map((row, index) => [String(row.player_id), index + 1]));
  boardOrdered.forEach((row, index) => {
    row.board_rank = index + 1;
    row.rank_scope = "filtered view";
    row.active_rank = activeRanks.get(String(row.player_id));
  });
  rows = staticProspectSort(rows, sort, direction);
  const total = rows.length;
  const visibleRows = sort === "position" && position === "ALL" ? rows : rows.slice(0, 500);
  const average = (key) => {
    const values = rows.map((row) => numeric(row[key])).filter((value) => value !== null);
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  };
  return {
    ...base,
    season: Number(params.get("season") || base.season),
    pool,
    snapshot_stage: params.get("snapshot_stage") || base.snapshot_stage,
    total,
    rows: visibleRows,
    rank_scope: "filtered view",
    filters: { sort, direction, metric: metric || null, metric_min: Number.isFinite(metricMin) ? metricMin : null, volume_field: volumeField || null, volume_min: Number.isFinite(volumeMin) ? volumeMin : null },
    view_stats: {
      ...(base.view_stats || {}),
      avg_current_fp_per_game: average("current_fp_per_game"),
      avg_current_opportunity_per_game: average("current_opportunity_per_game"),
      avg_current_position_epa_per_play: average("current_position_epa_per_play"),
      avg_draftability: average("draftability_score"),
      avg_entry: average("probability_hgb_hurdle_entry_3yr"),
      avg_risk_score: average("rolling_raw_score_3yr"),
    },
  };
}

function staticHistoricalPayload(base, url) {
  const params = url.searchParams;
  const classMetadata = Array.isArray(base.classes) ? base.classes : [];
  const classes = classMetadata.map((item) => Number(item?.class_season ?? item)).filter((value) => Number.isFinite(value));
  const classSeason = Number(params.get("class_season") || Math.max(...(classes, 2025)));
  const meta = classMetadata.find((item) => Number(item?.class_season ?? item) === classSeason) || {};
  const position = (params.get("position") || "ALL").toUpperCase();
  const status = (params.get("status") || "ALL").toUpperCase();
  const search = (params.get("q") || "").trim().toLowerCase();
  const sort = params.get("sort") || "rank";
  const direction = params.get("direction") || "asc";
  const model = params.get("model") || "pre_draft";
  const capitalAdjusted = ["capital", "capital_adjusted", "post_draft"].includes(model);
  let rows = (base.rows || []).filter((row) => Number(row.class_season) === classSeason);
  if (position !== "ALL") rows = rows.filter((row) => String(row.position || "").toUpperCase() === position);
  if (status === "DRAFTED") rows = rows.filter((row) => truthy(row.drafted));
  if (status === "UDFA") rows = rows.filter((row) => !truthy(row.drafted));
  if (status === "NFL_ENTRY") rows = rows.filter((row) => !truthy(row.drafted) && (truthy(row.nfl_entry_y1) || truthy(row.nfl_entry_3yr)));
  if (status === "MODEL_UDFA") rows = rows.filter((row) => row.historical_inclusion === "UDFA model watch");
  if (search) rows = rows.filter((row) => `${row.athlete_name || ""} ${row.school || ""}`.toLowerCase().includes(search));
  const columns = {
    rank: capitalAdjusted ? "capital_board_rank" : "board_rank",
    grade: capitalAdjusted ? "capital_adjusted_grade" : "historical_grade",
    score: capitalAdjusted ? "capital_adjusted_score" : "primary_board_score_3yr",
    entry: capitalAdjusted ? "capital_adjusted_entry_3yr" : "probability_hgb_hurdle_entry_3yr",
    production: "current_fp_per_game", share: "current_team_opportunity_share",
    epa: "current_position_epa_per_play", rookie: "nfl_ppg_y1", y1_games: "nfl_games_y1",
    three_year: "future_3yr_ppg", three_year_games: "future_3yr_games",
    current_nfl: "nfl_current_ppg",
    position: "position", name: "athlete_name", draft: "draft_pick",
  };
  const column = columns[sort] || "board_rank";
  const ascending = direction !== "desc";
  rows.sort((a, b) => {
    if (column === "position" || column === "athlete_name") return String(a[column] || "").localeCompare(String(b[column] || "")) * (ascending ? 1 : -1);
    return staticCompare(a[column], b[column], ascending);
  });
  return {
    ...base,
    classes,
    class_season: classSeason,
    total: rows.length,
    rows: rows.slice(0, 1000),
    filters: { position, status, sort, direction, q: search, model },
    meta,
    model_mode: capitalAdjusted ? "capital_adjusted" : "pre_draft",
    capital_model_rows: rows.filter((row) => truthy(row.capital_model_available)).length,
  };
}

function normalizeDynastyFormat(value) {
  return String(value || "superflex").toLowerCase() === "1qb" ? "1qb" : "superflex";
}

function applyStaticDynastyFormat(row, format) {
  const key = normalizeDynastyFormat(format);
  const suffix = `_${key}`;
  return {
    ...row,
    dynasty_format: key,
    dynasty_format_label: key === "1qb" ? "1QB" : "Superflex",
    raw_dynasty_value_points: row.raw_dynasty_value_points ?? row.dynasty_value_points,
    dynasty_value_points: row[`dynasty_value_points${suffix}`] ?? row.dynasty_value_points,
    dynasty_grade: row[`dynasty_grade${suffix}`] ?? row.dynasty_grade,
    dynasty_rank: row[`dynasty_rank${suffix}`] ?? row.dynasty_rank,
    position_rank: row[`position_rank${suffix}`] ?? row.position_rank,
    dynasty_tier: row[`dynasty_tier${suffix}`] ?? row.dynasty_tier,
  };
}

function staticDynastyPayload(base, url) {
  const params = url.searchParams;
  const dynastyFormat = normalizeDynastyFormat(params.get("format"));
  const relevance = String(params.get("relevance") || "all").toLowerCase();
  const includeProspects = params.get("include_prospects") !== "false";
  const position = (params.get("position") || "ALL").toUpperCase();
  const search = (params.get("q") || "").trim().toLowerCase();
  const sort = params.get("sort") || "value";
  const requestedDirection = (params.get("direction") || "").toLowerCase();
  const direction = ["asc", "desc"].includes(requestedDirection)
    ? requestedDirection
    : defaultDynastySortDirection(sort);
  const ascending = direction === "asc";
  const metric = (params.get("metric") || "").toLowerCase();
  const metricMin = params.get("metric_min") === "" ? null : Number(params.get("metric_min"));
  const trendWindow = Number(params.get("trend_window")) === 8 ? 8 : 4;
  const suffix = String(trendWindow);
  const weeklyTrendLabel = (change, baseline) => {
    const delta = numeric(change);
    const prior = Math.abs(numeric(baseline) || 0);
    if (delta === null) return "No prior window";
    const threshold = Math.max(1.5, prior * 0.12);
    return delta >= threshold ? "Rising" : delta <= -threshold ? "Falling" : "Stable";
  };
  const weeklyEvaluation = (production, role) => production === "Rising" && role === "Rising" ? "Production + role up" : production === "Falling" && role === "Falling" ? "Production + role down" : production === "Rising" ? "Production up" : role === "Rising" ? "Role up" : production === "Falling" ? "Production down" : role === "Falling" ? "Role down" : "Stable profile";
  const remapTrend = (row) => ({
    ...row,
    trend_window: trendWindow,
    trend_ppr_avg: row[`last${suffix}_ppr_avg`],
    trend_prior_ppr_avg: row[`prior${suffix}_ppr_avg`],
    trend_ppr_delta: row[`last${suffix}_ppr_delta`],
    trend_role_avg: row[`last${suffix}_role_avg`],
    trend_prior_role_avg: row[`prior${suffix}_role_avg`],
    trend_role_delta: row[`last${suffix}_role_delta`],
    trend_production_label: weeklyTrendLabel(row[`last${suffix}_ppr_delta`], row[`prior${suffix}_ppr_avg`]),
    trend_role_label: weeklyTrendLabel(row[`last${suffix}_role_delta`], row[`prior${suffix}_role_avg`]),
    trend_evaluation: weeklyEvaluation(weeklyTrendLabel(row[`last${suffix}_ppr_delta`], row[`prior${suffix}_ppr_avg`]), weeklyTrendLabel(row[`last${suffix}_role_delta`], row[`prior${suffix}_role_avg`])),
    trend_score: (Number(row[`last${suffix}_ppr_delta`]) || 0) + 0.75 * (Number(row[`last${suffix}_role_delta`]) || 0),
  });
  let rows = (base.rows || []).filter((row) => includeProspects || row.asset_type !== "prospect").map(remapTrend).map((row) => applyStaticDynastyFormat(row, dynastyFormat));
  if (relevance === "core") {
    rows = rows.filter((row) => {
      if (row.asset_type === "prospect") return true;
      const value = staticValue(row, "dynasty_value_points") || 0;
      const ppg = staticValue(row, "current_fantasy_points_per_game") ?? staticValue(row, "trend_season_ppg") ?? 0;
      const availability = String(row.availability_state || "").toLowerCase();
      const status = String(row.status || "").toLowerCase();
      const unavailable = ["free_agent", "not_on_roster", "retired"].includes(availability) || ["retired", "free agent", "not on latest roster"].some((term) => status.includes(term));
      if (unavailable && value < 50) return false;
      return value >= 40 || ppg >= 5;
    });
  }
  if (position !== "ALL") rows = rows.filter((row) => String(row.position || "").toUpperCase() === position);
  if (search) rows = rows.filter((row) => `${row.athlete_name || ""} ${row.team_name || row.school || ""}`.toLowerCase().includes(search));
  const sortColumns = {
    value: "dynasty_value_points", grade: "dynasty_grade", current_ppr: "current_ppr_per_game", trend_ppr: "trend_ppr_avg",
    trend_delta: "trend_ppr_delta", role: "trend_role_avg", role_delta: "trend_role_delta", age: "current_age",
    availability: "availability_rate", y1: "predicted_y1", y2: "predicted_y2", y3: "predicted_y3",
    recent: "trend_ppr_avg", consistency: "trend_weekly_sd", trend: "trend_score", ceiling: "prospect_ceiling",
    position: "position", name: "athlete_name",
  };
  const metricColumns = {
    current_ppr: "current_ppr_per_game", trend_ppr: "trend_ppr_avg", trend_delta: "trend_ppr_delta",
    role: "trend_role_avg", role_delta: "trend_role_delta", availability: "availability_rate",
    value: "dynasty_value_points", y1: "predicted_y1", y3: "predicted_y3",
  };
  if (metric && Number.isFinite(metricMin) && metricColumns[metric]) {
    rows = rows.filter((row) => {
      const value = staticValue(row, metricColumns[metric]);
      return value !== null && value >= metricMin;
    });
  }
  if (sort === "position" || sort === "name") {
    rows.sort((a, b) => String(a[sortColumns[sort]] || "").localeCompare(String(b[sortColumns[sort]] || "")) * (ascending ? 1 : -1));
  } else {
    rows.sort((a, b) => staticCompare(a[sortColumns[sort] || "dynasty_value_points"], b[sortColumns[sort] || "dynasty_value_points"], ascending));
  }
  const summary = {
    ...(base.summary || {}),
    prospects_included: includeProspects,
    dynasty_format: dynastyFormat,
    dynasty_format_label: dynastyFormat === "1qb" ? "1QB" : "Superflex",
    trend_window: trendWindow,
    relevance,
  };
  const viewStats = {
    ...(base.view_stats || {}),
    tracked_players: rows.filter((row) => truthy(row.weekly_trend_available)).length,
    rising_players: rows.filter((row) => row.trend_production_label === "Rising").length,
    falling_players: rows.filter((row) => row.trend_production_label === "Falling").length,
    avg_recent_ppr: averageNumeric(rows.map((row) => row.trend_ppr_avg)),
  };
  return { ...base, summary, view_stats: viewStats, total: rows.length, rows: rows.slice(0, 1000), filters: { ...(base.filters || {}), sort, direction } };
}

function averageNumeric(values) {
  const numbers = values.map(Number).filter(Number.isFinite);
  return numbers.length ? numbers.reduce((sum, value) => sum + value, 0) / numbers.length : null;
}

async function staticDynastyPlayer(path, url) {
  const assetId = decodeURIComponent(path.split("/").filter(Boolean).pop() || "");
  const season = url.searchParams.get("season") || "2026";
  const prospectSeason = url.searchParams.get("prospect_season") || "2026";
  const trendWindow = Number(url.searchParams.get("trend_window")) === 8 ? 8 : 4;
  const dynastyFormat = normalizeDynastyFormat(url.searchParams.get("format"));
  const base = await staticJSON(`dynasty/${season}-${prospectSeason}.json`);
  const found = (base.rows || []).map((candidate) => applyStaticDynastyFormat(candidate, dynastyFormat)).find((candidate) => String(candidate.asset_id) === assetId);
  if (!found) throw new Error("Dynasty player not found.");
  const suffix = String(trendWindow);
  const label = (change, baseline) => {
    const delta = numeric(change);
    const prior = Math.abs(numeric(baseline) || 0);
    if (delta === null) return "No prior window";
    const threshold = Math.max(1.5, prior * 0.12);
    return delta >= threshold ? "Rising" : delta <= -threshold ? "Falling" : "Stable";
  };
  const productionLabel = label(found[`last${suffix}_ppr_delta`], found[`prior${suffix}_ppr_avg`]);
  const roleLabel = label(found[`last${suffix}_role_delta`], found[`prior${suffix}_role_avg`]);
  const row = {
    ...found,
    trend_window: trendWindow,
    trend_ppr_avg: found[`last${suffix}_ppr_avg`],
    trend_prior_ppr_avg: found[`prior${suffix}_ppr_avg`],
    trend_ppr_delta: found[`last${suffix}_ppr_delta`],
    trend_role_avg: found[`last${suffix}_role_avg`],
    trend_prior_role_avg: found[`prior${suffix}_role_avg`],
    trend_role_delta: found[`last${suffix}_role_delta`],
    trend_production_label: productionLabel,
    trend_role_label: roleLabel,
    trend_evaluation: productionLabel === "Rising" && roleLabel === "Rising" ? "Production + role up" : productionLabel === "Falling" && roleLabel === "Falling" ? "Production + role down" : productionLabel === "Rising" ? "Production up" : roleLabel === "Rising" ? "Role up" : productionLabel === "Falling" ? "Production down" : roleLabel === "Falling" ? "Role down" : "Stable profile",
  };
  let weekly = { player_id: assetId.replace(/^nfl:/, ""), season: base.summary?.trend_season, latest_week: base.summary?.trend_latest_week, weeks: [] };
  if (row.asset_type === "nfl_player") {
    const trends = await staticJSON("dynasty-trends.json");
    weekly = (trends.rows || []).find((candidate) => String(candidate.player_id) === assetId.replace(/^nfl:/, "")) || weekly;
  }
  return { asset_type: row.asset_type, player: row, model: row, weekly_trends: weekly };
}

function staticPlayersPayload(base, url) {
  const params = url.searchParams;
  const position = (params.get("position") || "ALL").toUpperCase();
  const season = (params.get("season") || "ALL").toUpperCase();
  const search = (params.get("q") || "").trim().toLowerCase();
  let rows = (base.rows || []).filter((row) => (position === "ALL" || String(row.position || "").toUpperCase() === position) && (season === "ALL" || String(row.season) === season));
  if (search) rows = rows.filter((row) => `${row.athlete_name || ""} ${row.school || ""}`.toLowerCase().includes(search));
  const sort = params.get("sort") || "production";
  if (sort === "name") rows.sort((a, b) => String(a.athlete_name || "").localeCompare(String(b.athlete_name || "")));
  else if (sort === "season") rows.sort((a, b) => staticCompare(a.season, b.season, false));
  else if (sort === "nfl") rows.sort((a, b) => staticCompare(a.fantasy_points_full_ppr, b.fantasy_points_full_ppr, false));
  else rows.sort((a, b) => staticCompare(a.career_college_yards, b.career_college_yards, false));
  return { ...base, season, total: rows.length, rows: rows.slice(0, 500) };
}

async function staticProfile(path) {
  const parts = path.split("/").filter(Boolean);
  if (parts[1] === "prospect" && parts.length >= 4) {
    const season = parts[2];
    const playerId = decodeURIComponent(parts[3]);
    try {
      return await staticProfileJSON(`profiles/${season}/${encodeURIComponent(playerId)}.json`);
    } catch (error) {
      const base = await staticJSON(`prospects/${season}-latest.json`);
      const row = (base.rows || []).find((candidate) => String(candidate.player_id) === String(playerId));
      if (!row) throw error;
      return { season: Number(season), pipeline: "rolling", snapshot_stage: "latest", prospect: row, model: row, snapshot_history: [], features: {}, profile: { college: [], nfl: [], career: {} } };
    }
  }
  if (parts[1] === "profile" && parts.length >= 3) {
    const playerId = decodeURIComponent(parts[2]);
    try {
      return await staticProfileJSON(`profiles/legacy/${encodeURIComponent(playerId)}.json`);
    } catch (error) {
      const players = await staticJSON("players.json");
      const row = (players.rows || []).find((candidate) => String(candidate.player_id) === String(playerId));
      if (!row) throw error;
      return { profile: { identity: row, college: [], nfl: [], career: { college_seasons: row.career_seasons, games: row.career_games } } };
    }
  }
  throw new Error("Public profile route unavailable.");
}

async function staticHistoricalProfile(path) {
  const parts = path.split("/").filter(Boolean);
  if (parts[1] !== "historical-rookie-profile" || parts.length < 4) throw new Error("Historical profile route unavailable.");
  const classSeason = decodeURIComponent(parts[2]);
  const playerId = decodeURIComponent(parts[3]);
  try {
    return await staticProfileJSON(`historical-profiles/${encodeURIComponent(classSeason)}/${encodeURIComponent(playerId)}.json`);
  } catch (error) {
    const base = await staticJSON("historical-rookie-boards.json");
    const row = (base.rows || []).find((candidate) => String(candidate.class_season) === String(classSeason) && String(candidate.player_id) === String(playerId));
    if (!row) throw error;
    return {
      historical: true,
      historical_class_season: Number(classSeason),
      season: Number(classSeason) + 1,
      pipeline: "historical",
      prospect: row,
      model: row,
      profile: { identity: row, college: [], nfl: [], career: {} },
      historical_outcomes: row,
      historical_current_nfl: row,
    };
  }
}

async function staticRequest(path, options = {}) {
  const url = staticParamURL(path);
  if (options.method && options.method.toUpperCase() === "POST") {
    if (url.pathname === "/api/league-state") return { saved: false, local_only: true };
    throw new Error("This workspace action is available in the local app only.");
  }
  if (url.pathname.startsWith("/api/historical-rookie-profile/")) return staticHistoricalProfile(url.pathname);
  if (url.pathname.startsWith("/api/prospect/") || url.pathname.startsWith("/api/profile/")) return staticProfile(url.pathname);
  if (url.pathname === "/api/summary") return staticJSON("summary.json");
  if (url.pathname === "/api/league-state") return { exists: false, state: null, local_only: true };
  if (url.pathname === "/api/historical-rookies") return staticHistoricalPayload(await staticJSON("historical-rookie-boards.json"), url);
  if (url.pathname === "/api/prospects") {
    const season = url.searchParams.get("season") || "2026";
    const stage = url.searchParams.get("snapshot_stage") || "latest";
    let base;
    try { base = await staticJSON(`prospects/${season}-${stage}.json`); } catch (error) { base = await staticJSON(`prospects/${season}-latest.json`); }
    return staticProspectPayload(base, url);
  }
  if (url.pathname === "/api/dynasty") {
    const season = url.searchParams.get("season") || "2025";
    const prospectSeason = url.searchParams.get("prospect_season") || "2026";
    return staticDynastyPayload(await staticJSON(`dynasty/${season}-${prospectSeason}.json`), url);
  }
  if (url.pathname.startsWith("/api/dynasty-player/")) return staticDynastyPlayer(url.pathname, url);
  if (url.pathname === "/api/players") return staticPlayersPayload(await staticJSON("players.json"), url);
  throw new Error("This public build does not expose that workspace endpoint.");
}

// The local server and the GitHub Pages build intentionally share this view
// layer. Local-only base endpoints provide the same unfiltered model payloads
// that the static build exports, so table filters/sorts/ranks cannot drift by
// environment. Keep these responses cached for the browser session: changing
// a table control should not re-run the expensive Python model assembly.
const localBaseCache = new Map();

async function fetchJSON(path, options = {}) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Request failed.");
  return payload;
}

function localBaseURL(pathname, sourceURL, names, overrides = {}) {
  const baseURL = new URL(pathname, window.location.href);
  names.forEach((name) => {
    const value = sourceURL.searchParams.get(name);
    if (value !== null && value !== "") baseURL.searchParams.set(name, value);
  });
  Object.entries(overrides).forEach(([name, value]) => {
    if (value === null || value === undefined || value === "") baseURL.searchParams.delete(name);
    else baseURL.searchParams.set(name, String(value));
  });
  return baseURL;
}

async function localBaseJSON(url) {
  const key = `${url.pathname}?${url.searchParams.toString()}`;
  if (!localBaseCache.has(key)) {
    localBaseCache.set(key, fetchJSON(key).catch((error) => {
      localBaseCache.delete(key);
      throw error;
    }));
  }
  return localBaseCache.get(key);
}

async function request(path, options = {}) {
  if (staticSite) return staticRequest(path, options);
  const method = String(options.method || "GET").toUpperCase();
  if (method === "GET") {
    const url = new URL(path, window.location.href);
    if (url.pathname === "/api/prospects") {
      const baseURL = localBaseURL(
        "/api/prospects-base",
        url,
        ["season", "pipeline", "snapshot_stage", "model"],
      );
      return staticProspectPayload(await localBaseJSON(baseURL), url);
    }
    if (url.pathname === "/api/dynasty") {
      const baseURL = localBaseURL(
        "/api/dynasty-base",
        url,
        ["season", "prospect_season", "prospect_pool", "prospect_model", "format"],
        { include_prospects: "true", trend_window: "4" },
      );
      return staticDynastyPayload(await localBaseJSON(baseURL), url);
    }
  }
  return fetchJSON(path, options);
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  window.clearTimeout(showToast.timeout);
  showToast.timeout = window.setTimeout(() => toast.classList.remove("show"), 2600);
}

async function copyText(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const input = document.createElement("textarea");
  input.value = text;
  input.setAttribute("readonly", "");
  input.style.position = "fixed";
  input.style.opacity = "0";
  document.body.appendChild(input);
  input.select();
  document.execCommand("copy");
  input.remove();
}

function setSelectValue(id, value) {
  const element = $(`#${id}`);
  if (element && [...element.options].some((option) => option.value === String(value))) element.value = String(value);
}

const prospectSortDirections = {
  grade: "asc",
  draftability: "desc",
  name: "asc",
  position: "asc",
  tier: "asc",
  snapshot: "desc",
  certainty: "asc",
};

function defaultProspectSortDirection(sort) {
  return prospectSortDirections[sort] || "desc";
}

const dynastySortDirections = {
  age: "asc",
  position: "asc",
  name: "asc",
  consistency: "asc",
};

function defaultDynastySortDirection(sort) {
  return dynastySortDirections[sort] || "desc";
}

const historicalSortDirections = {
  name: "asc",
  position: "asc",
  draft: "asc",
};

function defaultHistoricalSortDirection(sort) {
  return historicalSortDirections[sort] || "desc";
}

function toggleProspectSort(sort) {
  if (state.prospectSort === sort) {
    state.prospectSortDirection = state.prospectSortDirection === "asc" ? "desc" : "asc";
  } else {
    state.prospectSort = sort;
    state.prospectSortDirection = defaultProspectSortDirection(sort);
  }
  setSelectValue("prospect-sort", sort);
  loadProspects();
}

function toggleDynastySort(sort) {
  if (state.dynastySort === sort) {
    state.dynastySortDirection = state.dynastySortDirection === "asc" ? "desc" : "asc";
  } else {
    state.dynastySort = sort;
    state.dynastySortDirection = defaultDynastySortDirection(sort);
  }
  setSelectValue("dynasty-sort", sort);
  loadDynasty();
}

function toggleHistoricalSort(sort) {
  if (state.historicalSort === sort) {
    state.historicalSortDirection = state.historicalSortDirection === "asc" ? "desc" : "asc";
  } else {
    state.historicalSort = sort;
    state.historicalSortDirection = defaultHistoricalSortDirection(sort);
  }
  setSelectValue("historical-sort", sort);
  loadHistorical();
}

function setMode(mode) {
  state.mode = mode;
  $$("[data-mode]").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
    button.setAttribute("aria-selected", button.dataset.mode === mode ? "true" : "false");
  });
  $("#prospect-view").classList.toggle("hidden", mode !== "prospects");
  $("#historical-view").classList.toggle("hidden", mode !== "historical");
  $("#dynasty-view").classList.toggle("hidden", mode !== "dynasty");
  $("#compare-view").classList.toggle("hidden", mode !== "compare");
  $("#movers-view").classList.toggle("hidden", mode !== "movers");
  $("#manager-view").classList.toggle("hidden", mode !== "manager");
  $("#archive-view").classList.toggle("hidden", mode !== "archive");
  $("#topbar-context").textContent = mode === "prospects" ? "ROOKIE BOARD" : mode === "historical" ? "HISTORICAL ROOKIE BOARDS" : mode === "dynasty" ? "DYNASTY RANKINGS" : mode === "compare" ? "PLAYER COMPARE" : mode === "movers" ? "WEEKLY MOVERS" : mode === "manager" ? "TEAM MANAGER" : "PLAYER ARCHIVE";
  if (mode === "prospects") loadProspects();
  else if (mode === "historical") loadHistorical();
  else if (mode === "dynasty") loadDynasty();
  else if (mode === "compare") loadCompare();
  else if (mode === "movers") loadMovers();
  else if (mode === "manager") loadManager();
  else loadHistory();
}

function modelLabel(value) {
  const model = String(value || "");
  if (model.includes("rolling_snapshot")) return "ROLLING SNAPSHOT";
  if (model.includes("post_draft")) return "POST-DRAFT";
  if (model.includes("draftability")) return "DRAFTABILITY";
  if (model.includes("profile_entry_prior")) return "PROFILE ENTRY";
  if (model.includes("conditional_active")) return "ACTIVE TALENT";
  if (model.includes("expected")) return "EXPECTED VALUE";
  return "MODEL OUTPUT";
}

function countBy(rows, key) {
  return rows.reduce((counts, row) => {
    const value = row[key] || "Unknown";
    counts[value] = (counts[value] || 0) + 1;
    return counts;
  }, {});
}

function mean(rows, key) {
  const values = rows.map((row) => numeric(row[key])).filter((value) => value !== null);
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function renderBoardMetrics(payload) {
  const rows = payload.rows || [];
  const stats = payload.view_stats || {};
  const highConfidence = rows.filter((row) => String(row.board_signal || "").startsWith("High-confidence")).length;
  const highCeiling = rows.filter((row) => numeric(row.fantasy_grade_ceiling) >= 85).length;
  const metrics = payload.pipeline === "rolling"
    ? [
      ["NAMES IN VIEW", payload.total, payload.rank_driver || "rolling candidate universe", ""],
      ["AVG COLLEGE FP/G", number(stats.avg_current_fp_per_game, 1), "current snapshot production", "active-metric"],
      ["AVG OPP/G", number(stats.avg_current_opportunity_per_game, 1), "usage volume", ""],
      ["AVG EPA / PLAY", number(stats.avg_current_position_epa_per_play, 2), "position-adjusted play efficiency", "risk-metric"],
      ["AVG DRAFTABILITY", percent(stats.avg_draftability), "sample-adjusted draft signal", "active-metric"],
      ["AVG 3YR ENTRY", percent(stats.avg_entry), "NFL entry probability", ""],
      ["AVG RISK-ADJ PPR", score(stats.avg_risk_score), "three-year expected value", "ceiling-metric"],
    ]
    : [
      ["NAMES IN VIEW", payload.total, `${payload.pool === "board" ? "quality-filtered board" : "all eligible prospects"}`, ""],
      [payload.rank_scope === "combined eligible pool" ? "AVG COMBINED GRADE" : "AVG ACTIVE GRADE", grade(stats.avg_grade), payload.rank_scope === "combined eligible pool" ? "cross-position board percentile" : "conditional productive talent", "active-metric"],
      ["AVG RISK-ADJ PPR", score(stats.avg_risk_score), "three-year expected value", "risk-metric"],
      ["AVG Y1 ENTRY", percent(stats.avg_entry), "NFL entry probability", ""],
      ["HIGH CONFIDENCE", highConfidence, "stable active talent signal", ""],
      ["85+ CEILING GRADE", highCeiling, "upper-tail historical reference", "ceiling-metric"],
    ];
  $("#board-metrics").innerHTML = metrics.map(([label, value, note, tone]) => `<div class="metric-card ${tone}"><span class="metric-label">${label}</span><strong>${value}</strong><small>${note}</small></div>`).join("");
}

function renderBars(target, counts, tone = "") {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const max = Math.max(...entries.map(([, value]) => value), 1);
  $(target).innerHTML = entries.length ? entries.map(([label, value]) => `<div class="bar-row"><span class="bar-label">${html(label)}</span><div class="bar-track"><i class="bar-fill ${tone}" style="width:${Math.max(2, value / max * 100)}%"></i></div><strong>${number(value)}</strong></div>`).join("") : `<span class="quiet-copy">No rows in this view.</span>`;
}

function renderBoardAnalytics(rows) {
  renderBars("#signal-chart", countBy(rows, "board_signal"), "");
  renderBars("#position-chart", countBy(rows, "position"), "sky");
  const uncertainty = { "Low": 0, "Moderate": 0, "High": 0, "Very high": 0 };
  rows.forEach((row) => { uncertainty[row.uncertainty_band || "Very high"] = (uncertainty[row.uncertainty_band || "Very high"] || 0) + 1; });
  renderBars("#uncertainty-chart", uncertainty, "coral");
}

function rowFlagMarkup(player) {
  const flags = [];
  if (player.is_boarded) flags.push("BOARDED");
  if (player.has_nfl_identity) flags.push(`<span><i class="linked-dot"></i>NFL</span>`);
  if (player.role_ood_flag) flags.push("UNUSUAL ROLE");
  if (player.profile_ood_flag) flags.push("UNUSUAL PROFILE");
  if (player.shallow_history_flag) flags.push("LIMITED HISTORY");
  return flags.length ? `<small class="row-flags">${flags.join(" · ")}</small>` : "";
}

function prospectShare(player) {
  if (player.position === "QB") return [player.current_pass_yard_share, "pass-yard share"];
  if (player.position === "RB") return [player.current_rush_yard_share, "rush-yard share"];
  return [player.current_receiving_yard_share, "receiving-yard share"];
}

function prospectEfficiency(player) {
  if (player.position === "QB") return [player.current_yards_per_attempt, "Y/A"];
  if (player.position === "RB") return [player.current_yards_per_carry, "Y/C"];
  return [player.current_yards_per_target, "Y/T"];
}

function prospectProductionLine(player) {
  if (player.position === "QB") return `${compact(player.pass_yards)} pass yds · ${number(player.pass_touchdowns)} TD`;
  if (player.position === "RB") return `${compact(player.rush_yards)} rush yds · ${number(player.rush_touchdowns)} TD`;
  return `${compact(player.receiving_yards)} rec yds · ${number(player.receiving_touchdowns)} TD`;
}

function prospectAge(player) {
  const age = numeric(player.age_at_snapshot);
  if (age === null) return "age n/a";
  return `${number(age, 1)}${player.date_of_birth ? "" : " est."}`;
}

function shareTrend(value) {
  const change = numeric(value);
  if (change === null || Math.abs(change) < 0.0005) return "flat share";
  return `${change > 0 ? "↑" : "↓"} ${Math.abs(change * 100).toFixed(1)} pt share`;
}

function prospectTableRow(player) {
  const risk = player.predicted_post_draft_3yr ?? player.risk_adjusted_score_3yr ?? player.primary_board_score_3yr;
  const active = player.conditional_active_score_3yr ?? player.predicted_hgb_active_3yr;
  const combinedView = player.rank_scope === "combined eligible pool";
  const snapshotModel = Boolean(player.is_snapshot_model);
  const displayGrade = combinedView ? (player.fantasy_grade_combined ?? player.fantasy_grade_active) : player.fantasy_grade_active;
  const boardScore = player.combined_board_score ?? (snapshotModel ? null : player.primary_board_score_3yr);
  const entry = player.is_snapshot_model ? player.probability_hgb_hurdle_entry_3yr : player.probability_post_draft_entry_y1 ?? player.probability_draft_adjusted_entry_y1 ?? player.probability_profile_adjusted_entry_y1 ?? player.probability_hgb_hurdle_entry_y1;
  const starterOutcome = player.probability_hgb_starter_y3 ?? player.probability_hgb_useful_y3;
  const eliteOutcome = player.probability_hgb_elite_y3;
  const [share, shareLabel] = prospectShare(player);
  const [efficiency, efficiencyLabel] = prospectEfficiency(player);
  const stage = player.model_stage ? `YEAR ${number(player.model_stage)}` : player.snapshot_label || "LATEST";
  const experience = player.experience_display_value || (player.roster_experience_years ? `${number(player.roster_experience_years)} seasons` : "experience n/a");
  const uncertainty = slug(player.uncertainty_band);
  const tier = slug(player.board_tier);
  const draftabilityStatus = player.draftability_status || "—";
  const dominanceNote = numeric(player.positional_dominance_score) > 0 ? ` · ${number(player.positional_dominance_score, 0)} positional outlier` : "";
  const modelPrimary = snapshotModel
    ? `${number(boardScore, 1)} / 100`
    : `${grade(displayGrade)} · ${score(risk)}`;
  const modelSecondary = snapshotModel
    ? `${html(draftabilityStatus)} · ${percent(player.draftability_score)} sample-adjusted${dominanceNote}`
    : `${number(player.predicted_snapshot_expected_ppg_3yr, 1)} expected fantasy points / game · ${grade(player.fantasy_grade_ceiling)} upside`;
  return `<tr class="prospect-row" data-prospect-id="${html(player.player_id)}" data-prospect-season="${html(player.class_season || state.prospectSeason)}" tabindex="0">
    <td class="rank-cell" data-label="Rank"><strong>${player.board_rank ? `#${number(player.board_rank)}` : "—"}</strong><small>${player.active_rank ? `A${number(player.active_rank)}` : "not ranked"}</small></td>
    <td class="player-cell" data-label="Prospect"><div class="player-cell-inner">${playerHeadshot(player)}<div class="player-cell-copy">${tablePlayerName(player.athlete_name)}<span>${html(player.school || "Unknown school")}</span><span class="player-age-line">age ${html(prospectAge(player))} · ${html(experience)}</span><small>${html(player.profile_cluster || "no profile cluster")} ${rowFlagMarkup(player)}</small></div></div></td>
    <td class="position-cell" data-label="Position"><b>${html(player.position)}</b></td>
    <td class="snapshot-cell" data-label="Snapshot"><strong>${stage}</strong><small>${html(player.snapshot_label || "current snapshot")}</small></td>
    <td class="production-cell" data-label="Production"><strong>${number(player.current_fp_per_game, 1)} FP/G</strong><small>${prospectProductionLine(player)}</small><small>${number(player.career_fp_per_game, 1)} career · ${number(player.current_games)} games</small></td>
    <td class="usage-cell" data-label="Yard share / usage"><strong>${percent(share)} ${shareLabel}</strong><small>${number(player.current_opportunity_per_game, 1)} opp/G · ${percent(player.current_team_opportunity_share)} team opp</small></td>
    <td class="efficiency-cell" data-label="Advanced"><strong>${number(player.current_position_epa_per_play, 2)} EPA/play</strong><small>${percent(player.current_explosive_rate)} explosive · ${number(player.current_explosive_plays)}/${number(player.current_explosive_denominator)} plays</small><small>${number(efficiency, 1)} ${efficiencyLabel} · ${shareTrend(player.share_trend)}</small></td>
    <td class="context-cell" data-label="Team context"><strong>FPI ${number(player.team_fpi, 1)}</strong><small>${number(player.team_epa_offense, 1)} off EPA · ${percent(player.team_pass_rate)} pass rate</small></td>
    <td class="score-cell model-score" data-label="Model grade"><strong>${modelPrimary}</strong><small>${modelSecondary}</small><small>${number(player.predicted_snapshot_expected_ppg_3yr, 1)} expected fantasy points / game · ${grade(player.fantasy_grade_ceiling)} upside</small></td>
    <td class="prob-cell" data-label="Entry / fantasy starter"><strong>${percent(entry)}</strong><small>starter ${percent(starterOutcome)} · elite ${percent(eliteOutcome)} · ${html(player.uncertainty_band || "Unknown")}</small></td>
    <td class="tier-cell" data-label="Tier"><span class="tier-tag ${tier}">${html(player.board_tier || "Monitor")}</span><small>${html(player.board_signal || "No signal")}</small></td>
  </tr>`;
}

function renderProspectTable(rows) {
  if (!rows.length) {
    $("#prospect-grid").innerHTML = "";
    return;
  }
  const combinedView = rows.some((row) => row.rank_scope === "combined eligible pool");
  const snapshotBoard = rows.some((row) => row.is_snapshot_model);
  const gradeHeader = snapshotBoard ? "BOARD SCORE" : combinedView ? "COMBINED MODEL" : "MODEL";
  const gradeSubheader = snapshotBoard ? "0–100 RANK DRIVER" : "MODEL GRADE";
  const header = (label, sort, sublabel, title = label) => {
    const active = state.prospectSort === sort;
    const direction = active ? state.prospectSortDirection : "";
    const arrow = active ? direction === "asc" ? "↑" : "↓" : "↕";
    const ariaSort = active ? direction === "asc" ? "ascending" : "descending" : "none";
    return `<th aria-sort="${ariaSort}" title="${html(title)}"><button class="table-sort-button prospect-sort-button${active ? " is-active" : ""}" type="button" data-prospect-sort="${html(sort)}"><span class="table-heading-name">${html(label)}</span><small class="table-heading-key">${html(sublabel)}</small><i aria-hidden="true">${arrow}</i></button></th>`;
  };
  $("#prospect-grid").innerHTML = `<table class="prospect-table rolling-table"><thead><tr>${header("RANK", "grade", "BOARD RANK", "Sort by board rank")}${header("PROSPECT", "name", "PLAYER NAME", "Sort alphabetically by player name")}${header("POS", "position", "POSITION", "Sort by position")}${header("SNAPSHOT", "snapshot", "MODEL STAGE", "Sort by snapshot stage")}${header("PRODUCTION", "fp_per_game", "FP / GAME", "Sort by current college fantasy points per game")}${header("YARD SHARE / USAGE", "share", "TEAM YARDS %", "Sort by position-adjusted share of team passing, rushing, or receiving yards")}${header("ADVANCED", "epa_play", "EPA / PLAY", "Sort by position-adjusted EPA/play; explosive rate is shown in the cell")}${header("TEAM CONTEXT", "team_fpi", "TEAM FPI", "Sort by team FPI")}${header(gradeHeader, "model_grade", gradeSubheader, snapshotBoard ? "Sort by the score that drives the rolling board rank" : "Sort by model grade")}${header("3YR ENTRY / STARTER", "entry", "ENTRY PROBABILITY", "Sort by three-year entry probability")}${header("TIER", "tier", "BOARD TIER", "Sort by board tier")}</tr></thead><tbody>${rows.map(prospectTableRow).join("")}</tbody></table>`;
  initLazyHeadshots($("#prospect-grid"));
}

function prospectQueryNote(payload) {
  const filters = payload.filters || {};
  const sortLabel = $("#prospect-sort")?.selectedOptions?.[0]?.textContent || "Board rank";
  const direction = filters.direction === "asc" ? "↑" : "↓";
  const parts = [`sorted: ${sortLabel} ${direction}`];
  const metricLabel = $("#prospect-metric")?.selectedOptions?.[0]?.textContent;
  if (filters.metric && filters.metric_min !== null && filters.metric_min !== undefined) parts.push(`${metricLabel || filters.metric} ≥ ${number(filters.metric_min, 2)}`);
  const volumeLabel = $("#prospect-volume-field")?.selectedOptions?.[0]?.textContent;
  if (filters.volume_field && filters.volume_min !== null && filters.volume_min !== undefined) parts.push(`${volumeLabel || filters.volume_field} ≥ ${number(filters.volume_min)}`);
  return ` · ${parts.join(" · ")}`;
}

function dynastyQueryNote(payload) {
  const filters = payload.filters || {};
  const sortLabel = $("#dynasty-sort")?.selectedOptions?.[0]?.textContent || "Dynasty value";
  const direction = filters.direction === "asc" ? "↑" : "↓";
  const parts = [`sorted: ${sortLabel} ${direction}`];
  const metricLabel = $("#dynasty-metric")?.selectedOptions?.[0]?.textContent;
  if (filters.metric && filters.metric_min !== null && filters.metric_min !== undefined) parts.push(`${metricLabel || filters.metric} ≥ ${number(filters.metric_min, 2)}`);
  if (state.dynastyPosition !== "ALL") parts.push(state.dynastyPosition);
  if (state.dynastySearch) parts.push(`search: ${state.dynastySearch}`);
  parts.push(state.dynastyShowFringe ? "full player pool" : "core assets");
  return parts.join(" · ");
}

function boardCutURL(kind) {
  const url = new URL(window.location.href);
  if (kind === "rookie") {
    const params = new URLSearchParams({ season: state.prospectSeason, snapshot_stage: state.prospectSnapshotStage, pool: state.prospectPool, position: state.prospectPosition, tier: state.prospectTier, sort: state.prospectSort, direction: state.prospectSortDirection, metric: state.prospectMetric, metric_min: state.prospectMetricMin, volume_field: state.prospectVolumeField, volume_min: state.prospectVolumeMin, q: state.prospectSearch });
    url.hash = `rookie=${encodeURIComponent(params.toString())}`;
  } else {
    const params = new URLSearchParams({ season: state.dynastySeason, format: state.dynastyFormat, prospect_season: state.dynastyProspectSeason, include_prospects: state.dynastyIncludeProspects ? "true" : "false", relevance: state.dynastyShowFringe ? "all" : "core", trend_window: state.dynastyTrendWindow, position: state.dynastyPosition, sort: state.dynastySort, direction: state.dynastySortDirection, metric: state.dynastyMetric, metric_min: state.dynastyMetricMin, q: state.dynastySearch });
    url.hash = `dynasty=${encodeURIComponent(params.toString())}`;
  }
  return url.toString();
}

function readBoardHash() {
  const hash = window.location.hash;
  if (!hash.startsWith("#rookie=") && !hash.startsWith("#dynasty=")) return;
  try {
    const dynasty = hash.startsWith("#dynasty=");
    const params = new URLSearchParams(decodeURIComponent(hash.slice(dynasty ? 9 : 8)));
    if (dynasty) {
      state.mode = "dynasty";
      state.dynastySeason = params.get("season") || state.dynastySeason;
      state.dynastyFormat = normalizeDynastyFormat(params.get("format"));
      state.dynastyProspectSeason = params.get("prospect_season") || state.dynastyProspectSeason;
      state.dynastyIncludeProspects = params.get("include_prospects") !== "false";
      state.dynastyShowFringe = params.get("relevance") === "all";
      state.dynastyTrendWindow = params.get("trend_window") || state.dynastyTrendWindow;
      state.dynastyPosition = params.get("position") || "ALL";
      state.dynastySort = params.get("sort") || state.dynastySort;
      state.dynastySortDirection = params.get("direction") || state.dynastySortDirection;
      state.dynastyMetric = params.get("metric") || "";
      state.dynastyMetricMin = params.get("metric_min") || "";
      state.dynastySearch = params.get("q") || "";
    } else {
      state.mode = "prospects";
      state.prospectSeason = params.get("season") || state.prospectSeason;
      state.prospectSnapshotStage = params.get("snapshot_stage") || state.prospectSnapshotStage;
      state.prospectPool = params.get("pool") || state.prospectPool;
      state.prospectPosition = params.get("position") || "ALL";
      state.prospectTier = params.get("tier") || "ALL";
      state.prospectSort = params.get("sort") || state.prospectSort;
      state.prospectSortDirection = params.get("direction") || state.prospectSortDirection;
      state.prospectMetric = params.get("metric") || "";
      state.prospectMetricMin = params.get("metric_min") || "";
      state.prospectVolumeField = params.get("volume_field") || "";
      state.prospectVolumeMin = params.get("volume_min") || "";
      state.prospectSearch = params.get("q") || "";
    }
  } catch (error) {
    // Ignore malformed shared board URLs.
  }
}

async function copyBoardCut(kind) {
  try {
    await copyText(boardCutURL(kind));
    showToast(`Copied ${kind === "rookie" ? "rookie" : "dynasty"} board cut`);
  } catch (error) {
    showToast("Could not copy board cut");
  }
}

async function loadProspects() {
  const requestId = ++state.activeRequest;
  $("#prospect-grid").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Loading rolling snapshot rows…</span></div>`;
  const query = new URLSearchParams({ season: state.prospectSeason, pipeline: state.prospectPipeline, snapshot_stage: state.prospectSnapshotStage, pool: state.prospectPool, position: state.prospectPosition, tier: state.prospectTier, model: state.prospectModel, sort: state.prospectSort, direction: state.prospectSortDirection, metric: state.prospectMetric, metric_min: state.prospectMetricMin, volume_field: state.prospectVolumeField, volume_min: state.prospectVolumeMin, q: state.prospectSearch });
  try {
    const payload = await request(`/api/prospects?${query}`);
    if (requestId !== state.activeRequest) return;
    $("#board-view-name").textContent = "Rookie board";
    $("#board-season-label").textContent = payload.season;
    $("#board-model-label").textContent = payload.pipeline === "rolling" ? "Rolling snapshot" : modelLabel(payload.summary?.primary_board_model);
    const effectiveMode = payload.model_mode_effective || "pre_draft";
    const capitalAvailable = Boolean(payload.model_mode_available);
    $("#topbar-context").textContent = payload.pipeline === "rolling" ? "ROOKIE BOARD" : effectiveMode === "post_draft" ? "POST-DRAFT BOARD" : "LEGACY BOARD";
    const boardedNote = payload.boarded_only ? " · boarded list" : "";
    $("#model-mode-note").textContent = payload.pipeline === "rolling"
      ? `${payload.snapshot_stage === "latest" ? "Latest snapshot" : `After year ${payload.snapshot_stage}`} · production, efficiency, and entry` + prospectQueryNote(payload) + boardedNote
      : effectiveMode === "post_draft"
      ? "Post-draft capital included" + boardedNote
      : state.prospectModel === "post_draft" && !capitalAvailable
        ? "Pre-draft output · no capital overlay" + boardedNote
        : "Pre-draft output · capital excluded" + boardedNote;
    $("#prospect-count").textContent = number(payload.total);
    $("#prospect-cut-summary").textContent = prospectQueryNote(payload).replace(/^ · /, "");
    renderBoardMetrics(payload);
    renderBoardAnalytics(payload.rows || []);
    renderProspectTable(payload.rows || []);
    $("#prospect-empty").classList.toggle("hidden", Boolean(payload.rows?.length));
  } catch (error) {
    $("#prospect-grid").innerHTML = `<div class="error-state"><strong>Board unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

function historicalStatusLabel(player) {
  if (truthy(player.drafted)) {
    return numeric(player.draft_round) ? `R${number(player.draft_round)} · P${number(player.draft_pick)}` : "Drafted";
  }
  return "UDFA";
}

function historicalOutcomePrimary(player, horizon) {
  const observed = horizon === "y1" ? truthy(player.nfl_entry_y1) : truthy(player.nfl_entry_3yr);
  const ppg = horizon === "y1" ? player.nfl_ppg_y1 : player.future_3yr_ppg;
  if (observed || numeric(ppg) !== null) return `${number(ppg, 1)} PPG`;
  return horizon === "y1" ? "No NFL Y1" : "No 3YR sample";
}

function historicalOutcomeDetail(player, horizon) {
  const line = player[horizon === "y1" ? "nfl_y1_outcome_detail" : "nfl_3yr_outcome_detail"];
  const games = horizon === "y1" ? player.nfl_games_y1 : player.future_3yr_games;
  if (line) return `${number(games, 0)} games · ${line}`;
  return horizon === "y1" ? `${number(games, 0)} games · ${number(player.nfl_points_y1, 1)} PPR` : `${number(games, 0)} games · ${number(player.future_3yr_ppr, 1)} PPR`;
}

function historicalCurrentNflPrimary(player) {
  return truthy(player.nfl_current_available) ? `${number(player.nfl_current_ppg, 1)} PPG` : "No current NFL data";
}

function historicalCurrentNflDetail(player) {
  if (!truthy(player.nfl_current_available)) return "No linked in-progress season row";
  const week = player.nfl_current_last_observed_week || player.nfl_current_latest_week;
  return `${number(player.nfl_current_games, 0)} games · ${number(player.nfl_current_ppr, 1)} PPR · through W${number(week, 0)}`;
}

function historicalYardShare(player) {
  if (player.position === "QB") return player.current_pass_yard_share;
  if (player.position === "RB") return player.current_rush_yard_share;
  return player.current_receiving_yard_share;
}

function historicalTableRow(player, model = "pre_draft") {
  const statusClass = truthy(player.drafted) ? "drafted" : "udfa";
  const capitalAdjusted = model === "capital_adjusted";
  const rank = capitalAdjusted ? player.capital_board_rank : player.board_rank;
  const modelGrade = capitalAdjusted ? player.capital_adjusted_grade : player.historical_grade;
  const modelScore = capitalAdjusted ? player.capital_adjusted_score : player.primary_board_score_3yr;
  const modelEntry = capitalAdjusted ? player.capital_adjusted_entry_3yr : player.probability_hgb_hurdle_entry_3yr;
  const currentTrend = player.nfl_current_trend ? `${player.nfl_current_trend} · last 4 ${number(player.nfl_current_last4_ppg, 1)} PPG` : "—";
  return `<tr class="historical-rookie-row" data-historical-id="${html(player.player_id)}" data-historical-class="${html(player.class_season)}" tabindex="0">
    <td class="rank-cell" data-label="Rank"><strong>#${number(rank)}</strong></td>
    <td class="player-cell" data-label="Player"><div class="player-cell-inner">${playerHeadshot(player)}<div class="player-cell-copy">${tablePlayerName(player.athlete_name)}<span>${html(player.school || "Unknown school")}</span><small>${calendarYear(player.draft_year || Number(player.class_season) + 1)} draft</small></div></div></td>
    <td class="position-cell" data-label="Position"><b>${html(player.position)}</b></td>
    <td class="historical-status-cell ${statusClass}" data-label="Draft status"><strong>${html(historicalStatusLabel(player))}</strong><small>${html(player.historical_inclusion || "Historical cohort")}</small></td>
    <td class="score-cell" data-label="Grade"><strong>${grade(modelGrade)}</strong><small>${number(modelScore, 1)} score · ${capitalAdjusted ? "capital" : "pre-draft"}</small></td>
    <td class="production-cell" data-label="College signal"><strong>${number(player.current_fp_per_game, 1)} FP/G</strong><small>${percent(historicalYardShare(player))} yard share · ${number(player.current_position_epa_per_play, 2)} EPA/play</small></td>
    <td class="prob-cell" data-label="Entry"><strong>${percent(modelEntry)}</strong><small>${capitalAdjusted ? "capital-adjusted" : "pre-draft"} 3YR entry</small></td>
    <td class="historical-outcome-cell" data-label="NFL Y1"><strong>${html(historicalOutcomePrimary(player, "y1"))}</strong><small>${html(historicalOutcomeDetail(player, "y1"))}</small></td>
    <td class="historical-outcome-cell historical-three-year-cell" data-label="NFL 3YR"><strong>${html(historicalOutcomePrimary(player, "3yr"))}</strong><small>${html(historicalOutcomeDetail(player, "3yr"))}</small></td>
    <td class="historical-current-cell" data-label="Current NFL"><strong>${html(historicalCurrentNflPrimary(player))}</strong><small>${html(historicalCurrentNflDetail(player))}</small><small>${html(currentTrend)}</small></td>
  </tr>`;
}

function openHistoricalProfile(row) {
  const playerId = row.dataset.historicalId;
  const classSeason = row.dataset.historicalClass;
  if (!playerId || !classSeason) return;
  $("#detail-overlay").classList.remove("hidden");
  $("#detail-overlay").setAttribute("aria-hidden", "false");
  $("#detail-content").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Building historical profile…</span></div>`;
  document.body.classList.add("drawer-open");
  const query = new URLSearchParams({ model: state.historicalModel });
  request(`/api/historical-rookie-profile/${encodeURIComponent(classSeason)}/${encodeURIComponent(playerId)}?${query}`)
    .then((payload) => renderProfile(payload, true))
    .catch((error) => {
      $("#detail-content").innerHTML = `<div class="error-state"><strong>Historical profile unavailable.</strong><span>${html(error.message)}</span></div>`;
    });
}

function renderHistoricalTable(rows, model = "pre_draft") {
  const header = (label, sort, sublabel, title = label) => {
    const active = state.historicalSort === sort;
    const direction = active ? state.historicalSortDirection : "";
    const arrow = active ? direction === "asc" ? "↑" : "↓" : "↕";
    const ariaSort = active ? direction === "asc" ? "ascending" : "descending" : "none";
    return `<th aria-sort="${ariaSort}" title="${html(title)}"><button class="table-sort-button prospect-sort-button" type="button" data-historical-sort="${html(sort)}"><span class="table-heading-name">${html(label)}</span><small class="table-heading-key">${html(sublabel)}</small><i aria-hidden="true">${arrow}</i></button></th>`;
  };
  const hasPartialThreeYearOutcomes = rows.some((row) => truthy(row.nfl_outcome_available) && !truthy(row.future_3yr_complete));
  const threeYearLabel = hasPartialThreeYearOutcomes ? "NFL 3YR / TO DATE" : "NFL 3YR OUTCOME";
  const threeYearSublabel = hasPartialThreeYearOutcomes ? "PPG / AVAILABLE SAMPLE" : "PPG / GAMES";
  $("#historical-grid").innerHTML = rows.length
    ? `<table class="prospect-table historical-rookie-table"><thead><tr>${header("RANK", "rank", "BOARD RANK", "Sort by board rank")}${header("PLAYER", "name", "PLAYER NAME", "Sort alphabetically by player name")}${header("POS", "position", "POSITION", "Sort by position")}${header("DRAFT", "draft", "CAPITAL / ENTRY", "Sort by draft pick")}${header("GRADE", "grade", "HISTORICAL GRADE", "Sort by historical grade")}${header("COLLEGE SIGNAL", "production", "FP/G", "Sort by college fantasy points per game")}${header("3YR ENTRY", "entry", "PROBABILITY", "Sort by three-year NFL entry probability")}${header("NFL Y1", "rookie", "PPG / GAMES", "Sort by rookie-year PPG")}${header(threeYearLabel, "three_year", threeYearSublabel, "Sort by three-year PPG or the available NFL sample")}${header("CURRENT NFL", "current_nfl", "IN-PROGRESS", "Sort by current NFL season PPG")}</tr></thead><tbody>${rows.map((row) => historicalTableRow(row, model)).join("")}</tbody></table>`
    : "";
  initLazyHeadshots($("#historical-grid"));
}

async function loadHistorical() {
  const query = new URLSearchParams({
    class_season: state.historicalSeason,
    position: state.historicalPosition,
    status: state.historicalStatus,
    model: state.historicalModel,
    sort: state.historicalSort,
    direction: state.historicalSortDirection,
    q: state.historicalSearch,
  });
  try {
    const payload = await request(`/api/historical-rookies?${query}`);
    const seasonSelect = $("#historical-season");
    if (payload.classes?.length && seasonSelect) {
      const nextSeason = String(payload.class_season || state.historicalSeason);
      seasonSelect.innerHTML = payload.classes.slice().sort((a, b) => b - a).map((season) => `<option value="${season}">${season + 1} draft</option>`).join("");
      setSelectValue("historical-season", nextSeason);
      state.historicalSeason = nextSeason;
    }
    $("#historical-count").textContent = number(payload.total);
    const modelLabel = payload.model_mode === "capital_adjusted"
      ? (payload.capital_model_rows ? `capital-adjusted model · ${number(payload.capital_model_rows)} rows with learned overlay` : "capital-adjusted view · pre-draft fallback")
      : "pre-draft model";
    const outcomeCount = (payload.rows || []).filter((row) => truthy(row.nfl_outcome_available) || truthy(row.nfl_entry_y1) || truthy(row.nfl_entry_3yr)).length;
    const draftYear = Number(payload.class_season) + 1;
    $("#historical-meta").textContent = `${draftYear} draft · ${payload.meta?.drafted_count || 0} drafted · ${payload.meta?.notable_udfa_count || 0} undrafted entries · ${number(outcomeCount)} with NFL outcomes · ${modelLabel}`;
    renderHistoricalTable(payload.rows || [], payload.model_mode || state.historicalModel);
    $("#historical-empty").classList.toggle("hidden", Boolean(payload.rows?.length));
  } catch (error) {
    $("#historical-grid").innerHTML = `<div class="error-state"><strong>Historical board unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

function signedValue(value, digits = 1) {
  const parsed = numeric(value);
  return parsed === null ? "—" : `${parsed >= 0 ? "+" : ""}${number(parsed, digits)}`;
}

function renderDynastyMetrics(payload) {
  return payload.summary || {};
}

function trendTone(value) {
  const label = String(value || "").toLowerCase();
  return label.includes("up") || label.includes("rising") ? "trend-up" : label.includes("down") || label.includes("falling") ? "trend-down" : "trend-flat";
}

function deltaTone(value) {
  const delta = numeric(value);
  return delta === null || Math.abs(delta) < 0.05 ? "trend-flat" : delta > 0 ? "trend-up" : "trend-down";
}

function dynastyTableRow(asset) {
  const prospect = asset.asset_type === "prospect";
  const status = prospect ? (asset.status === "capital_available" ? `R${number(asset.draft_round)} · P${number(asset.draft_pick)}` : "pre-draft") : (asset.status || "active");
  const detailId = asset.profile_id || asset.player_id;
  const gradeContext = prospect
    ? `rookie board #${number(asset.rookie_board_rank)} · ${percent(asset.rookie_entry_probability)} entry`
    : `pos ${number(asset.position_grade, 1)}`;
  const currentPpr = asset.current_fantasy_points_per_game ?? asset.trend_season_ppg;
  const currentTotal = asset.current_fantasy_points ?? asset.trend_season_ppr;
  const recentPpr = asset.trend_ppr_avg ?? asset.last4_ppr_avg;
  const recentDelta = asset.trend_ppr_delta ?? asset.last4_ppr_delta;
  const roleAverage = asset.trend_role_avg ?? asset.last4_role_avg;
  const roleDelta = asset.trend_role_delta ?? asset.last4_role_delta;
  const trendWindow = number(asset.trend_window || 4);
  return `<tr class="prospect-row dynasty-row" data-dynasty-id="${html(asset.asset_id)}" data-dynasty-type="${html(asset.asset_type)}" data-profile-id="${html(detailId || "")}" data-dynasty-season="${html(asset.class_season || state.dynastyProspectSeason)}" tabindex="0">
    <td class="rank-cell" data-label="Rank"><strong>#${number(asset.dynasty_rank)}</strong><small>${html(asset.position)} ${number(asset.position_rank)}</small></td>
    <td class="player-cell" data-label="Player / team"><div class="player-cell-inner">${playerHeadshot(asset)}<div class="player-cell-copy">${tablePlayerName(asset.athlete_name)}<span>${html(asset.team || "Unknown team")} · ${prospect ? `${calendarYear(asset.class_season)} class` : `${number(asset.experience_years)} NFL years`}</span><small>${html(status)}</small></div></div></td>
    <td class="position-cell" data-label="Position"><b>${html(asset.position)}</b></td>
    <td class="score-cell dynasty-advanced-cell" data-label="Age"><strong>${number(asset.current_age, 1)}</strong><small>${html(asset.age_curve_phase || "—")}</small></td>
    <td class="score-cell dynasty-advanced-cell" data-label="Availability"><strong>${percent(asset.availability_rate)}</strong><small>${number(asset.posterior_effective_games, 0)} effective games</small></td>
    <td class="score-cell dynasty-advanced-cell" data-label="PPR / game"><strong>${number(currentPpr, 1)} PPR/G</strong><small>${number(currentTotal, 1)} season points</small></td>
    <td class="score-cell dynasty-advanced-cell" data-label="Recent PPR"><strong>${number(recentPpr, 1)} PPR/G</strong><small>${signedValue(recentDelta, 1)} vs prior ${trendWindow}W</small></td>
    <td class="score-cell dynasty-advanced-cell ${deltaTone(recentDelta)}" data-label="PPR change"><strong>${signedValue(recentDelta, 1)}</strong><small>vs prior ${trendWindow}W</small></td>
    <td class="score-cell dynasty-advanced-cell" data-label="Role / week"><strong>${number(roleAverage, 1)} / W</strong><small>${signedValue(roleDelta, 1)} vs prior ${trendWindow}W</small></td>
    <td class="score-cell dynasty-advanced-cell ${deltaTone(roleDelta)}" data-label="Role change"><strong>${signedValue(roleDelta, 1)}</strong><small>vs prior ${trendWindow}W</small></td>
    <td class="score-cell active-score" data-label="Dynasty grade"><strong>${grade(asset.dynasty_grade)}</strong><small>${gradeContext}</small></td>
    <td class="score-cell risk-score" data-label="Value points"><strong>${score(asset.dynasty_value_points)}</strong><small>Y1 ${score(asset.predicted_y1)}</small></td>
    <td class="score-cell projection-cell" data-label="Y1"><strong>${score(asset.predicted_y1)}</strong><small>${number(asset.predicted_y1_ppg, 1)} PPG</small></td>
    <td class="score-cell projection-cell" data-label="Y3"><strong>${score(asset.predicted_y3)}</strong><small>${number(asset.predicted_y3_ppg, 1)} PPG</small></td>
  </tr>`;
}

function dynastyTableHeader(label, sortKey, sublabel, title = label) {
  const active = state.dynastySort === sortKey;
  const direction = active ? state.dynastySortDirection : "";
  const arrow = active ? direction === "asc" ? "↑" : "↓" : "↕";
  const ariaSort = active ? direction === "asc" ? "ascending" : "descending" : "none";
  return `<th aria-sort="${ariaSort}" title="${html(title)}"><button class="table-sort-button prospect-sort-button${active ? " is-active" : ""}" type="button" data-dynasty-sort="${html(sortKey)}"><span class="table-heading-name">${html(label)}</span><small class="table-heading-key">${html(sublabel)}</small><i aria-hidden="true">${arrow}</i></button></th>`;
}

function renderDynastyTable(rows) {
  if (!rows.length) {
    $("#dynasty-grid").innerHTML = "";
    return;
  }
  const headers = [
    dynastyTableHeader("RANK", "value", `${state.dynastyFormat === "1qb" ? "1QB" : "SUPERFLEX"} RANK`, "Sort by dynasty value"),
    dynastyTableHeader("PLAYER / TEAM", "name", "PLAYER NAME", "Sort alphabetically by player name"),
    dynastyTableHeader("POS", "position", "POSITION", "Sort by position"),
    dynastyTableHeader("AGE", "age", "CURRENT AGE", "Sort by current age"),
    dynastyTableHeader("AVAILABILITY", "availability", "POSTERIOR", "Sort by availability"),
    dynastyTableHeader("PPR / GAME", "current_ppr", "CURRENT SEASON", "Sort by current fantasy points per game"),
    dynastyTableHeader("RECENT PPR", "trend_ppr", "TREND WINDOW", "Sort by recent fantasy points per game"),
    dynastyTableHeader("PPR Δ", "trend_delta", "VS PRIOR WINDOW", "Sort by change in recent PPR per game"),
    dynastyTableHeader("ROLE / WEEK", "role", "POSITION ROLE", "Sort by recent position role"),
    dynastyTableHeader("ROLE Δ", "role_delta", "VS PRIOR WINDOW", "Sort by change in recent role"),
    dynastyTableHeader("DYNASTY GRADE", "grade", "OVERALL GRADE", "Sort by dynasty grade"),
    dynastyTableHeader("VALUE POINTS", "value", "FUTURE VALUE", "Sort by dynasty value points"),
    dynastyTableHeader("Y1", "y1", "PROJECTION", "Sort by year one projection"),
    dynastyTableHeader("Y3", "y3", "PROJECTION", "Sort by year three projection"),
  ].join("");
  $("#dynasty-grid").innerHTML = `<table class="prospect-table dynasty-table"><thead><tr>${headers}</tr></thead><tbody>${rows.map(dynastyTableRow).join("")}</tbody></table>`;
  initLazyHeadshots($("#dynasty-grid"));
}

async function loadDynasty() {
  const requestId = ++state.activeRequest;
  $("#dynasty-grid").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Loading combined value board…</span></div>`;
  const query = new URLSearchParams({
    season: state.dynastySeason,
    format: state.dynastyFormat,
    prospect_season: state.dynastyProspectSeason,
    prospect_pool: "boarded",
    include_prospects: state.dynastyIncludeProspects ? "true" : "false",
    relevance: state.dynastyShowFringe ? "all" : "core",
    prospect_model: state.dynastyPostDraft ? "post_draft" : "pre_draft",
    trend_window: state.dynastyTrendWindow,
    position: state.dynastyPosition,
    sort: state.dynastySort,
    direction: state.dynastySortDirection,
    metric: state.dynastyMetric,
    metric_min: state.dynastyMetricMin,
    q: state.dynastySearch,
  });
  try {
    const payload = await request(`/api/dynasty?${query}`);
    if (requestId !== state.activeRequest) return;
    const summary = renderDynastyMetrics(payload);
    $("#board-view-name").textContent = "Dynasty board";
    $("#board-season-label").textContent = summary.active_season || state.dynastySeason;
    $("#topbar-context").textContent = "DYNASTY BOARD";
    $("#board-model-label").textContent = `${summary.dynasty_format_label || (state.dynastyFormat === "1qb" ? "1QB" : "Superflex")} dynasty value model`;
    $("#dynasty-count").textContent = number(payload.total);
    $("#dynasty-cut-summary").textContent = dynastyQueryNote(payload);
    const activeAsOf = `NFL ${summary.active_season}${summary.active_week ? ` Week ${summary.active_week}` : ""}`;
    const formatNote = summary.dynasty_format_note || `${summary.dynasty_format_label || "Superflex"} format`;
    const relevanceNote = state.dynastyShowFringe ? "full player pool" : "core fantasy assets";
    const prospectNote = summary.prospect_pool === "2027 Draft Likelies" ? "2027 Draft Likelies" : `${summary.prospect_season} prospects`;
    $("#dynasty-mode-note").textContent = !state.dynastyIncludeProspects
      ? `${activeAsOf} · ${formatNote} · prospects excluded · ${relevanceNote}`
      : summary.prospect_model_effective === "post_draft"
        ? `${activeAsOf} · ${formatNote} + ${prospectNote} · draft capital included · ${relevanceNote}`
        : summary.prospect_model_effective === "rolling_snapshot"
          ? `${activeAsOf} · ${formatNote} + ${prospectNote} · rolling snapshot rookie signal · ${relevanceNote}`
        : state.dynastyPostDraft
          ? `${activeAsOf} · ${formatNote} + ${prospectNote} · no capital-scored class artifact; using pre-draft V5 · ${relevanceNote}`
          : `${activeAsOf} · ${formatNote} + ${prospectNote} · pre-draft V5 prospect signal · ${relevanceNote}`;
    renderDynastyTable(payload.rows || []);
    $("#dynasty-empty").classList.toggle("hidden", Boolean(payload.rows?.length));
  } catch (error) {
    $("#dynasty-grid").innerHTML = `<div class="error-state"><strong>Dynasty board unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

const queryMetricSets = {
  rookie: [
    ["explosive_rate", "Explosive rate"],
    ["epa_play", "EPA / play"],
    ["pass_epa_play", "Pass EPA / play"],
    ["rush_epa_play", "Rush EPA / play"],
    ["receiving_epa_play", "Receiving EPA / play"],
    ["fp_per_game", "College FP / game"],
    ["opportunity_per_game", "Opportunity / game"],
    ["yards_per_opportunity", "Yards / opportunity"],
    ["share", "Position yard share"],
    ["draftability", "Draftability"],
  ],
  dynasty: [
    ["current_ppr", "Current PPR / game"],
    ["trend_ppr", "Recent PPR / game"],
    ["trend_delta", "PPR change"],
    ["role", "Recent role / week"],
    ["role_delta", "Role change"],
    ["availability", "Availability"],
    ["value", "Dynasty value"],
    ["y1", "Y1 projection"],
    ["y3", "Y3 projection"],
  ],
};

const queryVolumeOptions = [
  ["", "No volume floor"],
  ["games", "Games"],
  ["opportunity", "Opportunities"],
  ["native_plays", "Native plays"],
  ["pass_attempts", "Pass attempts"],
  ["pass_plays", "Pass plays"],
  ["rush_attempts", "Rush attempts"],
  ["rush_plays", "Rush plays"],
  ["targets", "Targets"],
  ["target_plays", "Target plays"],
  ["receptions", "Receptions"],
  ["pass_yards", "Pass yards"],
  ["rush_yards", "Rush yards"],
  ["receiving_yards", "Receiving yards"],
];

function syncQueryControls() {
  const source = state.querySource === "dynasty" ? "dynasty" : "rookie";
  const metric = $("#query-metric");
  const volume = $("#query-volume-field");
  if (!metric || !volume) return;
  metric.innerHTML = queryMetricSets[source].map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
  if (!queryMetricSets[source].some(([value]) => value === state.queryMetric)) state.queryMetric = queryMetricSets[source][0][0];
  setSelectValue("query-metric", state.queryMetric);
  volume.innerHTML = (source === "rookie" ? queryVolumeOptions : [["", "Not used for dynasty"]]).map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
  if (source === "dynasty") {
    state.queryVolumeField = "";
    state.queryVolumeMin = "";
  } else if (!queryVolumeOptions.some(([value]) => value === state.queryVolumeField)) {
    state.queryVolumeField = "";
  }
  setSelectValue("query-volume-field", state.queryVolumeField);
  $("#query-volume-field").disabled = source === "dynasty";
  $("#query-volume-min").disabled = source === "dynasty";
  $("#query-volume-min-label").textContent = source === "dynasty" ? "No volume floor" : "Minimum volume";
  $("#query-pool").disabled = source === "dynasty";
  $("#query-note").textContent = source === "rookie"
    ? "A research cut over the rolling snapshot rows. Thresholds are applied before the table is ranked."
    : "A research cut over the current dynasty board. Trend fields compare adjacent weekly windows; value still comes from the dynasty model.";
}

function queryValue(row, source, metric) {
  if (source === "rookie") return staticMetricValue(row, metric);
  const columns = { current_ppr: "current_ppr_per_game", trend_ppr: "trend_ppr_avg", trend_delta: "trend_ppr_delta", role: "trend_role_avg", role_delta: "trend_role_delta", availability: "availability_rate", value: "dynasty_value_points", y1: "predicted_y1", y3: "predicted_y3" };
  return staticValue(row, columns[metric] || metric);
}

function queryMetricFormat(value, metric) {
  if (metric === "explosive_rate" || metric === "share" || metric === "availability" || metric === "draftability") return percent(value);
  if (["epa_play", "pass_epa_play", "rush_epa_play", "receiving_epa_play", "yards_per_opportunity"].includes(metric)) return number(value, 2);
  if (["trend_delta", "role_delta"].includes(metric)) return signedValue(value, 1);
  return number(value, 1);
}

function queryMetricSubline(row, source, metric) {
  if (source === "rookie") {
    if (metric === "explosive_rate") return `${number(row.current_explosive_plays, 0)}/${number(row.current_explosive_denominator, 0)} plays`;
    if (metric === "share") return `${html(prospectShare(row)[1])} · ${number(row.current_games, 0)} games`;
    if (metric.includes("epa")) return `${number(row.current_opportunity_per_game, 1)} opp/G`;
    return `${number(row.current_games, 0)} games · ${html(row.school || "college")}`;
  }
  if (metric === "trend_delta") return `${html(row.trend_evaluation || "trend")}`;
  if (metric === "role_delta") return `${html(row.trend_role_label || "role trend")}`;
  if (metric === "availability") return `${number(row.posterior_effective_games, 0)} effective games`;
  return `${html(row.team || "FA")} · ${html(row.status || "active")}`;
}

function queryVolumeDisplay(row, field) {
  const columns = { games: "current_games", opportunity: "current_opportunity", native_plays: "current_explosive_denominator", pass_attempts: "pass_attempts", pass_plays: "pass_play_count", rush_attempts: "rush_attempts", rush_plays: "rush_play_count", targets: "targets", target_plays: "target_play_count", receptions: "receptions", pass_yards: "pass_yards", rush_yards: "rush_yards", receiving_yards: "receiving_yards" };
  return field ? number(row[columns[field]], 0) : "—";
}

function queryTableRow(row, index, source) {
  const prospect = source === "rookie";
  const rank = prospect ? row.board_rank : row.dynasty_rank;
  const id = prospect ? row.player_id : row.asset_id;
  const teamOrSchool = prospect ? (row.school || "Unknown school") : (row.team || "FA");
  const metric = state.queryMetric;
  const metricValue = queryValue(row, source, metric);
  const detail = prospect
    ? `${grade(row.combined_board_score || row.fantasy_grade_active)} board score · ${percent(row.probability_hgb_hurdle_entry_3yr)} entry`
    : `${grade(row.dynasty_grade)} grade · ${score(row.dynasty_value_points)} value`;
  return `<tr class="research-row" data-query-id="${html(id || "")}" data-query-type="${source}" data-query-season="${html(row.class_season || state.prospectSeason)}" data-query-asset-type="${html(row.asset_type || "nfl_player")}" tabindex="0">
    <td class="rank-cell" data-label="Query rank"><strong>#${number(index + 1)}</strong><small>${rank ? `board #${number(rank)}` : "not ranked"}</small></td>
    <td class="player-cell" data-label="Player"><div class="player-cell-inner">${playerHeadshot(row)}<div class="player-cell-copy">${tablePlayerName(row.athlete_name)}<span>${html(teamOrSchool)} · ${html(row.position || "—")}</span><small>${html(prospect ? row.snapshot_label || "current snapshot" : row.status || "active")}</small></div></div></td>
    <td class="position-cell" data-label="Position"><b>${html(row.position || "—")}</b></td>
    <td class="research-value-cell" data-label="Selected metric"><strong>${queryMetricFormat(metricValue, metric)}</strong><small>${queryMetricSubline(row, source, metric)}</small></td>
    <td class="research-value-cell" data-label="Volume"><strong>${prospect ? queryVolumeDisplay(row, state.queryVolumeField) : number(row.trend_games, 0)}</strong><small>${prospect ? (state.queryVolumeField ? html($("#query-volume-field")?.selectedOptions?.[0]?.textContent || "volume") : "no volume floor") : `${number(row.trend_window || 4)}W trend games`}</small></td>
    <td class="research-value-cell" data-label="Production"><strong>${prospect ? `${number(row.current_fp_per_game, 1)} FP/G` : `${number(row.current_fantasy_points_per_game ?? row.trend_season_ppg, 1)} PPR/G`}</strong><small>${prospect ? `${number(row.current_opportunity_per_game, 1)} opp/G` : `${signedValue(row.trend_ppr_delta, 1)} recent change`}</small></td>
    <td class="research-value-cell" data-label="Advanced"><strong>${prospect ? `${number(row.current_position_epa_per_play, 2)} EPA/play` : `${signedValue(row.trend_role_delta, 1)} role Δ`}</strong><small>${prospect ? `${percent(row.current_explosive_rate)} explosive` : html(row.trend_evaluation || "stable profile")}</small></td>
    <td class="research-value-cell" data-label="Model"><strong>${prospect ? percent(row.probability_hgb_hurdle_entry_3yr) : grade(row.dynasty_grade)}</strong><small>${html(detail)}</small></td>
  </tr>`;
}

function researchTableHeader(label, sublabel) {
  return `<th><span class="table-heading-name">${html(label)}</span><small class="table-heading-key">${html(sublabel)}</small></th>`;
}

function renderQueryTable(rows, source) {
  if (!rows.length) {
    $("#query-grid").innerHTML = "";
    return;
  }
  $("#query-grid").innerHTML = `<table class="research-table"><thead><tr>${researchTableHeader("RANK", "QUERY ORDER")}${researchTableHeader("PLAYER", source === "rookie" ? "SCHOOL" : "TEAM")}${researchTableHeader("POS", "POSITION")}${researchTableHeader("METRIC", $("#query-metric")?.selectedOptions?.[0]?.textContent || "SELECTED")}${researchTableHeader("VOLUME", source === "rookie" ? "FLOOR" : "TREND GAMES")}${researchTableHeader("PRODUCTION", source === "rookie" ? "FP / GAME" : "CURRENT PPR")}${researchTableHeader("CONTEXT", source === "rookie" ? "EPA / PLAY" : "ROLE Δ")}${researchTableHeader("MODEL", source === "rookie" ? "ENTRY" : "GRADE")}</tr></thead><tbody>${rows.map((row, index) => queryTableRow(row, index, source)).join("")}</tbody></table>`;
  initLazyHeadshots($("#query-grid"));
}

async function loadQueryLab() {
  const requestId = ++state.activeRequest;
  const source = state.querySource === "dynasty" ? "dynasty" : "rookie";
  $("#query-grid").innerHTML = `<div class="loading-state"><span>Loading query rows…</span></div>`;
  try {
    let payload;
    if (source === "rookie") {
      const query = new URLSearchParams({ season: state.prospectSeason, pipeline: "rolling", snapshot_stage: "latest", pool: state.queryPool, position: state.queryPosition, sort: state.queryMetric === "draftability" ? "draftability" : state.queryMetric, direction: "desc", metric: state.queryMetric, metric_min: state.queryMetricMin, volume_field: state.queryVolumeField, volume_min: state.queryVolumeMin, q: state.querySearch });
      payload = await request(`/api/prospects?${query}`);
    } else {
      const query = new URLSearchParams({ season: state.dynastySeason, format: state.dynastyFormat, prospect_season: state.dynastyProspectSeason, include_prospects: "true", prospect_model: "pre_draft", trend_window: state.moversTrendWindow || "4", position: state.queryPosition, sort: state.queryMetric, direction: "desc", metric: state.queryMetric, metric_min: state.queryMetricMin, q: state.querySearch });
      payload = await request(`/api/dynasty?${query}`);
    }
    if (requestId !== state.activeRequest) return;
    state.queryPayload = payload;
    $("#query-count").textContent = number(payload.total);
    $("#query-status").textContent = source === "rookie" ? "rolling snapshot · ranked by selected metric" : `${payload.summary?.dynasty_format_label || "Superflex"} · ranked by selected metric`;
    $("#query-note").textContent = source === "rookie"
      ? `${number(payload.total)} rows match · ${$("#query-metric")?.selectedOptions?.[0]?.textContent || "metric"}${state.queryMetricMin !== "" ? ` ≥ ${state.queryMetricMin}` : ""}${state.queryVolumeField && state.queryVolumeMin !== "" ? ` · ${$("#query-volume-field")?.selectedOptions?.[0]?.textContent} ≥ ${state.queryVolumeMin}` : ""}`
      : `${number(payload.total)} rows match · ${$("#query-metric")?.selectedOptions?.[0]?.textContent || "metric"}${state.queryMetricMin !== "" ? ` ≥ ${state.queryMetricMin}` : ""} · trend window ${state.moversTrendWindow || "4"} weeks`;
    renderQueryTable(payload.rows || [], source);
    $("#query-empty").classList.toggle("hidden", Boolean(payload.rows?.length));
  } catch (error) {
    $("#query-grid").innerHTML = `<div class="error-state"><strong>Query unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

const queryPresets = {
  "wr-explosive": { source: "rookie", position: "WR", metric: "explosive_rate", metricMin: "0.15", volumeField: "native_plays", volumeMin: "100", pool: "all" },
  "rb-rush-epa": { source: "rookie", position: "RB", metric: "rush_epa_play", metricMin: "0.10", volumeField: "rush_yards", volumeMin: "200", pool: "all" },
  "wr-share": { source: "rookie", position: "WR", metric: "share", metricMin: "0.25", volumeField: "receiving_yards", volumeMin: "300", pool: "all" },
  "dynasty-risers": { source: "dynasty", position: "ALL", metric: "trend_delta", metricMin: "3", volumeField: "", volumeMin: "", pool: "all" },
};

function applyQueryPreset(name) {
  const preset = queryPresets[name];
  if (!preset) return;
  Object.assign(state, {
    querySource: preset.source,
    queryPosition: preset.position,
    queryMetric: preset.metric,
    queryMetricMin: preset.metricMin,
    queryVolumeField: preset.volumeField,
    queryVolumeMin: preset.volumeMin,
    queryPool: preset.pool,
    querySearch: "",
  });
  setSelectValue("query-source", state.querySource);
  setSelectValue("query-position", state.queryPosition);
  setSelectValue("query-pool", state.queryPool);
  $("#query-metric-min").value = state.queryMetricMin;
  $("#query-volume-min").value = state.queryVolumeMin;
  $("#query-search").value = "";
  syncQueryControls();
  setSelectValue("query-metric", state.queryMetric);
  setSelectValue("query-volume-field", state.queryVolumeField);
  loadQueryLab();
}

function queryLinkURL() {
  const params = new URLSearchParams({ source: state.querySource, position: state.queryPosition, metric: state.queryMetric, min: state.queryMetricMin, volume: state.queryVolumeField, volume_min: state.queryVolumeMin, pool: state.queryPool, q: state.querySearch });
  const url = new URL(window.location.href);
  url.hash = `query=${encodeURIComponent(params.toString())}`;
  return url.toString();
}

function readQueryHash() {
  if (!window.location.hash.startsWith("#query=")) return;
  try {
    const params = new URLSearchParams(decodeURIComponent(window.location.hash.slice(7)));
    state.querySource = params.get("source") === "dynasty" ? "dynasty" : "rookie";
    state.queryPosition = params.get("position") || "ALL";
    state.queryMetric = params.get("metric") || state.queryMetric;
    state.queryMetricMin = params.get("min") || "";
    state.queryVolumeField = params.get("volume") || "";
    state.queryVolumeMin = params.get("volume_min") || "";
    state.queryPool = params.get("pool") || "boarded";
    state.querySearch = params.get("q") || "";
  } catch (error) {
    // Ignore an old or malformed shared query URL.
  }
}

function compareAssetKey(row) {
  return String(row?.asset_id || "");
}

function compareLabel(row) {
  return `${row.athlete_name || "Unknown"} · ${row.position || "—"} · ${row.team || "FA"}`;
}

function compareSelection(id) {
  const value = String($(id)?.value || "").trim().toLowerCase();
  if (!value) return null;
  return state.compareUniverse.find((row) => compareLabel(row).toLowerCase() === value || String(row.asset_id).toLowerCase() === value || String(row.athlete_name || "").toLowerCase() === value) || null;
}

async function loadCompareUniverse() {
  if (state.compareUniversePromise) return state.compareUniversePromise;
  const positions = ["QB", "RB", "WR", "TE"];
  state.compareUniversePromise = Promise.all(positions.map((position) => {
    const query = new URLSearchParams({ season: state.dynastySeason, format: state.compareFormat, prospect_season: state.dynastyProspectSeason, include_prospects: "true", prospect_model: "pre_draft", trend_window: "4", position, sort: "value", direction: "desc" });
    return request(`/api/dynasty?${query}`);
  })).then((payloads) => {
    const rows = payloads.flatMap((payload) => payload.rows || []);
    const unique = new Map(rows.map((row) => [compareAssetKey(row), row]));
    state.compareUniverse = [...unique.values()];
    const counts = new Map();
    state.compareUniverse.forEach((row) => counts.set(row.athlete_name, (counts.get(row.athlete_name) || 0) + 1));
    $("#compare-players").innerHTML = state.compareUniverse.map((row) => `<option value="${html(compareLabel(row))}">${html(counts.get(row.athlete_name) > 1 ? row.asset_id : row.athlete_name)}</option>`).join("");
    if (!state.compareLeft && state.compareUniverse[0]) state.compareLeft = compareLabel(state.compareUniverse[0]);
    if (!state.compareRight && state.compareUniverse[1]) state.compareRight = compareLabel(state.compareUniverse[1]);
    $("#compare-left").value = state.compareLeft;
    $("#compare-right").value = state.compareRight;
    return state.compareUniverse;
  }).finally(() => { state.compareUniversePromise = null; });
  return state.compareUniversePromise;
}

function compareValue(row, key) {
  if (!row) return "—";
  if (key === "rank") return row.dynasty_rank ? `#${number(row.dynasty_rank)}` : "—";
  if (key === "position_rank") return row.position_rank ? `#${number(row.position_rank)}` : "—";
  if (key === "value") return score(row.dynasty_value_points);
  if (key === "grade") return grade(row.dynasty_grade);
  if (key === "age") return number(row.current_age, 1);
  if (key === "current_ppr") return number(row.current_fantasy_points_per_game ?? row.trend_season_ppg, 1);
  if (key === "recent_ppr") return number(row.trend_ppr_avg, 1);
  if (key === "ppr_delta") return signedValue(row.trend_ppr_delta, 1);
  if (key === "role") return number(row.trend_role_avg, 1);
  if (key === "role_delta") return signedValue(row.trend_role_delta, 1);
  if (key === "availability") return percent(row.availability_rate);
  if (key === "y1") return score(row.predicted_y1);
  if (key === "y3") return score(row.predicted_y3);
  if (key === "rookie_grade") return grade(row.rookie_conditional_grade);
  if (key === "entry") return percent(row.rookie_entry_probability);
  if (key === "status") return `${row.team || "FA"} · ${row.status || "active"}`;
  return "—";
}

function compareValueClass(key, row) {
  if (["ppr_delta", "role_delta"].includes(key)) return deltaTone(key === "ppr_delta" ? row?.trend_ppr_delta : row?.trend_role_delta);
  return "";
}

function renderCompare() {
  const left = compareSelection("#compare-left");
  const right = compareSelection("#compare-right");
  if (!left || !right) {
    $("#compare-grid").innerHTML = `<div class="empty-state"><strong>Choose two players.</strong><span>Use the two search fields above to build a side-by-side comparison.</span></div>`;
    return;
  }
  state.compareLeft = compareLabel(left);
  state.compareRight = compareLabel(right);
  const metrics = [["RANK", "rank"], ["POSITION RANK", "position_rank"], ["DYNASTY VALUE", "value"], ["DYNASTY GRADE", "grade"], ["CURRENT PPR / GAME", "current_ppr"], ["RECENT PPR / GAME", "recent_ppr"], ["PPR CHANGE", "ppr_delta"], ["ROLE / WEEK", "role"], ["ROLE CHANGE", "role_delta"], ["AGE", "age"], ["AVAILABILITY", "availability"], ["Y1 PROJECTION", "y1"], ["Y3 PROJECTION", "y3"], ["ROOKIE GRADE", "rookie_grade"], ["ROOKIE ENTRY", "entry"], ["STATUS", "status"]];
  const header = (row) => `<div class="compare-player-head">${playerHeadshot(row, "compare-headshot")}<div><strong>${html(row.athlete_name)}</strong><small>${html(row.position || "—")} · ${html(row.team || "FA")}</small></div></div>`;
  $("#compare-grid").innerHTML = `<table class="research-compare-table"><thead><tr><th>MEASURE</th><th>${header(left)}</th><th>${header(right)}</th></tr></thead><tbody>${metrics.map(([label, key]) => `<tr><th>${label}</th><td class="${compareValueClass(key, left)}">${html(compareValue(left, key))}</td><td class="${compareValueClass(key, right)}">${html(compareValue(right, key))}</td></tr>`).join("")}</tbody></table><div class="compare-footnote">Current ${html($("#compare-format")?.selectedOptions?.[0]?.textContent || "Superflex")} board · trend window 4 weeks · click either name in the board for the full player file.</div>`;
  $("#compare-status").textContent = `${$("#compare-format")?.selectedOptions?.[0]?.textContent || "Superflex"} · ${left.position} vs ${right.position}`;
}

async function loadCompare() {
  $("#compare-grid").innerHTML = `<div class="loading-state"><span>Loading comparison universe…</span></div>`;
  try {
    await loadCompareUniverse();
    renderCompare();
  } catch (error) {
    $("#compare-grid").innerHTML = `<div class="error-state"><strong>Compare unavailable.</strong><span>${html(error.message)}</span></div>`;
  }
}

function moverRow(row) {
  const delta = row.trend_ppr_delta;
  return `<button type="button" class="research-mover-row" data-mover-id="${html(row.asset_id || "")}" data-mover-type="${html(row.asset_type || "nfl_player")}"><span class="research-mover-name"><strong>${html(row.athlete_name)}</strong><small>${html(row.position || "—")} · ${html(row.team || "FA")}</small></span><span><strong>${number(row.trend_ppr_avg, 1)}</strong><small>PPR/G</small></span><span class="${deltaTone(delta)}"><strong>${signedValue(delta, 1)}</strong><small>vs prior</small></span><span class="${deltaTone(row.trend_role_delta)}"><strong>${signedValue(row.trend_role_delta, 1)}</strong><small>role Δ</small></span><span><strong>${html(row.trend_evaluation || "Stable profile")}</strong><small>${grade(row.dynasty_grade)} dynasty grade</small></span></button>`;
}

function renderMoverList(target, rows, emptyText) {
  $(target).innerHTML = rows.length ? rows.map(moverRow).join("") : `<div class="research-list-empty">${html(emptyText)}</div>`;
}

async function loadMovers() {
  $("#movers-rising").innerHTML = `<div class="loading-state"><span>Loading trend rows…</span></div>`;
  $("#movers-falling").innerHTML = "";
  const query = new URLSearchParams({ season: state.dynastySeason, format: state.dynastyFormat, prospect_season: state.dynastyProspectSeason, include_prospects: "false", prospect_model: "pre_draft", trend_window: state.moversTrendWindow, position: state.moversPosition, sort: "trend_delta", direction: "desc" });
  try {
    const payload = await request(`/api/dynasty?${query}`);
    state.moversPayload = payload;
    const rows = (payload.rows || []).filter((row) => numeric(row.trend_ppr_delta) !== null);
    const rising = rows.filter((row) => Number(row.trend_ppr_delta) > 0).sort((a, b) => Number(b.trend_ppr_delta) - Number(a.trend_ppr_delta)).slice(0, 12);
    const falling = rows.filter((row) => Number(row.trend_ppr_delta) < 0).sort((a, b) => Number(a.trend_ppr_delta) - Number(b.trend_ppr_delta)).slice(0, 12);
    const roleUp = rows.filter((row) => Number(row.trend_role_delta) > 0).length;
    const roleDown = rows.filter((row) => Number(row.trend_role_delta) < 0).length;
    $("#movers-summary").innerHTML = [["RISING", rising.length, "production up"], ["FALLING", falling.length, "production down"], ["ROLE UP", roleUp, "recent role gaining"], ["ROLE DOWN", roleDown, "recent role shrinking"]].map(([label, value, note], index) => `<div class="research-summary-card ${index === 0 ? "is-positive" : index === 1 ? "is-negative" : ""}"><span>${label}</span><strong>${number(value)}</strong><small>${note}</small></div>`).join("");
    $("#movers-status").textContent = `${payload.summary?.dynasty_format_label || "Superflex"} · ${state.moversTrendWindow}-week window`;
    $("#movers-note").textContent = `${number(rows.length)} NFL players with a usable trend comparison · sorted by change in PPR / game · prospects excluded`;
    renderMoverList("#movers-rising", rising, "No positive production changes in this cut.");
    renderMoverList("#movers-falling", falling, "No negative production changes in this cut.");
    $("#movers-method").innerHTML = `<div><span>WHAT IT MEASURES</span><strong>Adjacent production windows</strong><p>Recent PPR / game minus the prior window. A missed week is a zero in the weekly record.</p></div><div><span>ROLE CONTEXT</span><strong>Position-specific opportunity</strong><p>Role change is shown beside production so a hot or cold stretch has workload context.</p></div><div><span>MODEL USE</span><strong>Descriptive, not a new rank</strong><p>The page helps find players to investigate. Dynasty rank remains the value model’s output.</p></div>`;
  } catch (error) {
    $("#movers-rising").innerHTML = `<div class="error-state"><strong>Movers unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

function managerSettings() {
  return {
    qb: state.managerQb,
    rb: state.managerRb,
    wr: state.managerWr,
    te: state.managerTe,
    flex: state.managerFlex,
    superflex_slots: state.managerSuperflexSlots,
    superflex: state.managerSuperflexSlots,
  };
}

function activeManagerTeam() {
  const teams = state.managerLeague?.teams || [];
  return teams.find((team) => team.id === state.managerLeague.activeTeamId) || teams[0];
}

function formatManagerPick(pick) {
  if (typeof pick === "string") return pick;
  if (pick?.label && !pick?.year && !pick?.round) return pick.label;
  const year = pick?.year || "—";
  const round = pick?.round || "—";
  const tier = String(pick?.tier || "mid").toLowerCase();
  if (tier === "exact" && pick?.slot) return `${year} R${round}.${String(pick.slot).padStart(2, "0")}`;
  return `${year} ${tier.charAt(0).toUpperCase() + tier.slice(1)} R${round}`;
}

function managerPickKey(pick) {
  if (typeof pick === "string") return pick.trim().toLowerCase();
  if (pick?.label && !pick?.year && !pick?.round) return pick.label.trim().toLowerCase();
  return [pick?.year, pick?.round, pick?.tier || "mid", pick?.slot || ""].join(":");
}

function renderManagerPicks(picks) {
  const list = $("#manager-pick-list");
  if (!list) return;
  list.innerHTML = picks?.length
    ? picks.map((pick, index) => `<span class="manager-pick-chip"><strong>${html(formatManagerPick(pick))}</strong><button type="button" data-manager-remove-pick="${index}" aria-label="Remove ${html(formatManagerPick(pick))}">×</button></span>`).join("")
    : `<span class="manager-pick-empty">No picks assigned to this team.</span>`;
}

function syncManagerPickBuilder() {
  const tier = $("#manager-pick-tier");
  const slotWrap = $("#manager-pick-slot-wrap");
  if (tier && slotWrap) slotWrap.classList.toggle("hidden", tier.value !== "exact");
}

function syncManagerControls() {
  const team = activeManagerTeam();
  if (!team) return;
  state.managerTeamName = team.name || "My dynasty team";
  state.managerRoster = Array.isArray(team.roster) ? team.roster.map(String) : [];
  state.managerPicks = Array.isArray(team.picks) ? team.picks : String(team.picks || "").split(",").map((pick) => pick.trim()).filter(Boolean);
  const settings = state.managerLeague.settings || {};
  state.managerQb = settings.qb || state.managerQb;
  state.managerRb = settings.rb || state.managerRb;
  state.managerWr = settings.wr || state.managerWr;
  state.managerTe = settings.te || state.managerTe;
  state.managerFlex = settings.flex || state.managerFlex;
  const legacySuperflex = settings.flex_type === "superflex" || truthy(settings.superflex);
  state.managerSuperflexSlots = settings.superflex_slots !== undefined
    ? String(settings.superflex_slots)
    : legacySuperflex ? "1" : "0";
  $("#manager-league-name").value = state.managerLeague.leagueName || "My dynasty league";
  $("#manager-team-name").value = state.managerTeamName;
  renderManagerPicks(state.managerPicks);
  $("#manager-qb").value = state.managerQb;
  $("#manager-rb").value = state.managerRb;
  $("#manager-wr").value = state.managerWr;
  $("#manager-te").value = state.managerTe;
  $("#manager-flex").value = state.managerFlex;
  $("#manager-superflex-slots").value = state.managerSuperflexSlots;
  syncManagerPickBuilder();
}

function populateManagerTeamSelect() {
  const select = $("#manager-active-team");
  const teams = state.managerLeague?.teams || [];
  select.innerHTML = teams.map((team) => "<option value=\"" + html(team.id) + "\">" + html(team.name) + "</option>").join("");
  select.value = state.managerLeague.activeTeamId || teams[0]?.id || "";
}

function saveManagerState() {
  try {
    state.managerLeague.updatedAt = new Date().toISOString();
    localStorage.setItem("dynasty-league-state", JSON.stringify(state.managerLeague));
  } catch (error) {
    // Local storage is optional; the manager still works for the session.
  }
  window.clearTimeout(managerSaveTimer);
  managerSaveTimer = window.setTimeout(async () => {
    try {
      await request("/api/league-state", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.managerLeague),
      });
      $("#manager-save-state").textContent = "AUTO-SAVED / dynasty_league.json";
    } catch (error) {
      $("#manager-save-state").textContent = "BROWSER FALLBACK / SERVER SAVE UNAVAILABLE";
    }
  }, 220);
}

function renderManagerLeague(payload) {
  const overview = payload.overview || [];
  $("#manager-league-count").textContent = overview.length + " TEAMS";
  $("#manager-league-overview").innerHTML = overview.length
    ? "<table class=\"league-table\"><thead><tr><th>TEAM</th><th>PHASE</th><th>Y1</th><th>Y3</th><th>COVER</th><th>VALUE AGE</th><th>PICKS</th></tr></thead><tbody>" + overview.map((team) => {
      const phase = slug(team.phase);
      const ageDelta = numeric(team.value_age_delta);
      const ageNote = ageDelta === null ? "" : `<small class="league-mini-note">Δ ${ageDelta >= 0 ? "+" : ""}${number(ageDelta, 1)}</small>`;
      const youngValueNote = numeric(team.young_value_share) === null ? "" : ` · ${percent(team.young_value_share)} value <25`;
      return "<tr class=\"" + (team.team_id === payload.league?.active_team_id ? "active-row" : "") + "\" data-manager-team=\"" + html(team.team_id) + "\"><td><strong>" + html(team.team_name) + "</strong><small class=\"league-mini-note\">" + team.roster_size + " assets" + youngValueNote + (team.needs?.length ? " · need " + html(team.needs.join(", ")) : "") + "</small></td><td><span class=\"phase-mini " + phase + "\">" + html(team.phase) + "</span></td><td>" + score(team.y1_score) + "</td><td>" + score(team.y3_score) + "</td><td>" + percent(team.coverage) + "</td><td>" + number(team.value_rated_age, 1) + ageNote + "</td><td>" + score(team.pick_value) + "</td></tr>";
    }).join("") + "</tbody></table>"
    : "<div class=\"manager-finder-empty\">Add teams to build the league power map.</div>";
}

function renderManagerStrength(payload) {
  const team = payload.active_team?.team || {};
  const lineup = team.lineup || {};
  const bench = team.bench_lineup || {};
  const mode = team.starter_mode === "MANUAL" ? "MANUAL" : "AUTO-OPTIMIZED";
  $("#manager-strength").innerHTML = [1, 2, 3].map((horizon) => {
    const starter = lineup["y" + horizon] || {};
    const reserve = bench["y" + horizon] || {};
    return `<div class="starter-bench-row"><span>Y${horizon}</span><strong>START ${score(starter.score)}</strong><em>${percent(starter.coverage)}</em><span>BENCH ${score(reserve.score)}</span><em>${percent(reserve.coverage)}</em></div>`;
  }).join("") + `<div class="starter-bench-note">${mode} · bench score is the best same-format lineup from remaining assets</div>`;
}

function renderManagerPickBoard(payload) {
  const board = payload.pick_board || {};
  const years = Object.keys(board).sort((a, b) => Number(a) - Number(b));
  $("#manager-pick-board").innerHTML = years.length
    ? years.map((year) => `<section class="pick-board-year"><div class="pick-board-year-head"><strong>${html(year)}</strong><span>${board[year].length} PICKS</span></div><div class="pick-order-list">${board[year].map((pick, index) => `<div class="pick-order-row"><b>${String(index + 1).padStart(2, "0")}</b><strong>${html(pick.label || "Pick")}</strong><span>${html(pick.team_name || "Unassigned")}</span><em>${score(pick.value)}</em></div>`).join("")}</div></section>`).join("")
    : `<div class="manager-finder-empty">Add future picks to any team to build the league draft order.</div>`;
}

function renderManagerTrades(payload) {
  const trades = payload.trades || [];
  const assetLabel = (asset) => asset.asset_type === "pick" ? (asset.label || asset.athlete_name || "Future pick") : (asset.athlete_name || "Asset");
  const assetNames = (assets) => (assets || []).map(assetLabel).join(", ");
  const packageModelValue = (assets) => (assets || []).reduce((total, asset) => total + (numeric(asset.model_value) || 0), 0);
  $("#manager-trades").innerHTML = trades.length
    ? trades.slice(0, 6).map((trade) => {
      const give = trade.give_assets || (Array.isArray(trade.give) ? trade.give : trade.give ? [trade.give] : []);
      const receive = trade.receive_assets || (Array.isArray(trade.receive) ? trade.receive : trade.receive ? [trade.receive] : []);
      const giveModel = packageModelValue(give);
      const receiveModel = packageModelValue(receive);
      const modelDelta = numeric(trade.model_value_delta);
      const activeY1 = numeric(trade.active_delta_y1);
      const activeY3 = numeric(trade.active_delta_y3);
      const modelRationale = `Model value shifts ${modelDelta === null ? "by an unquantified amount" : `${modelDelta >= 0 ? "+" : ""}${number(modelDelta, 1)}`} with projected lineup impact of ${activeY1 === null ? "—" : `${activeY1 >= 0 ? "+" : ""}${score(activeY1)}`} in Y1 and ${activeY3 === null ? "—" : `${activeY3 >= 0 ? "+" : ""}${score(activeY3)}`} in Y3.`;
      return `<article class="trade-card"><div class="trade-card-head"><span>WITH ${html(trade.partner_team_name)}</span><span>${give.length}-for-${receive.length} · MODEL ONLY</span></div><div class="trade-flow"><div class="trade-side"><span class="trade-side-label">GIVE ${give.length}</span><strong>${html(assetNames(give))}</strong><small>MODEL ${number(giveModel, 1)}</small></div><span class="trade-arrow">↔</span><div class="trade-side receive-side"><span class="trade-side-label">GET ${receive.length}</span><strong>${html(assetNames(receive))}</strong><small>MODEL ${number(receiveModel, 1)}</small></div></div><p>${html(modelRationale)}</p><div class="trade-meta"><span>MODEL EDGE ${modelDelta === null ? "—" : `${modelDelta >= 0 ? "+" : ""}${number(modelDelta, 1)}`}</span><span>Y1 ${activeY1 === null ? "—" : `${activeY1 >= 0 ? "+" : ""}${score(activeY1)}`} · Y3 ${activeY3 === null ? "—" : `${activeY3 >= 0 ? "+" : ""}${score(activeY3)}`}</span></div></article>`;
    }).join("")
    : "<div class=\"manager-finder-empty\">No model-positive packages cleared the trade filters.</div>";
}

function renderManagerDraft(payload) {
  const draft = payload.draft || [];
  $("#manager-draft").innerHTML = draft.length
    ? draft.map((entry) => {
      const pick = entry.pick || {};
      const modelWindow = entry.model_window;
      const suggestions = entry.suggestions || [];
      const windowLabel = modelWindow
        ? `MODEL RANKS ${html(modelWindow.lower)}-${html(modelWindow.upper)} · ${html(modelWindow.format || "12-TEAM SF")}`
        : "MODEL ONLY";
      return "<article class=\"draft-card\"><div class=\"draft-card-head\"><span class=\"draft-pick-label\">" + html(pick.label || "Pick") + "</span><span>" + windowLabel + "</span></div><div class=\"draft-candidate-list\">" + suggestions.slice(0, 5).map((candidate, index) => {
        const modelNote = candidate.model_rank ? ` · MODEL #${html(candidate.model_rank)} · ${html(candidate.model_window_status || "MODEL")}` : "";
        return "<div class=\"draft-candidate\"><b>" + (index + 1) + "</b><strong>" + html(candidate.athlete_name) + " <small>" + html(candidate.position) + "</small></strong><small>" + score(candidate.draft_score) + modelNote + " · " + html(candidate.reason) + "</small></div>";
      }).join("") + "</div></article>";
    }).join("")
    : "<div class=\"manager-finder-empty\">Enter picks on the active team to build a rookie board.</div>";
}

function renderManagerWaivers(payload) {
  const adds = payload.waiver_adds || [];
  $("#manager-waivers").innerHTML = adds.length
    ? adds.map((asset) => {
      const kind = asset.asset_type === "prospect" ? "PROSPECT" : "NFL PLAYER";
      const deltaY1 = numeric(asset.delta_y1);
      const deltaY3 = numeric(asset.delta_y3);
      const replacement = asset.replaces ? ` · over ${html(asset.replaces)}` : " · open slot";
      return `<article class="manager-waiver-card"><span class="position-cell"><b>${html(asset.position)}</b></span><div><strong>${html(asset.athlete_name)}</strong><small>${html(asset.team || "Unknown team")} · ${kind} · ${html(asset.starter_slot || "DEPTH")}${replacement}</small><p>${html(asset.rationale || "Improves the projected lineup.")}</p></div><div class="waiver-lift"><b>+${number(deltaY1, 1)}</b><span>Y1 · +${number(deltaY3, 1)} Y3</span></div><button type="button" data-manager-add="${html(asset.asset_id)}">ADD</button></article>`;
    }).join("")
    : "<div class=\"manager-finder-empty\">No unrostered asset currently creates a measurable lineup lift.</div>";
}

function renderManager(payload) {
  const active = payload.active_team || {};
  const team = active.team || {};
  if (Array.isArray(payload.teams) && payload.teams.length) {
    state.managerLeague.teams = payload.teams.map((entry) => ({
      id: String(entry.id),
      name: String(entry.name || "Unnamed team"),
      roster: Array.isArray(entry.roster) ? entry.roster.map(String) : [],
      picks: Array.isArray(entry.picks) ? entry.picks : typeof entry.picks === "string" ? entry.picks.split(",").map((pick) => pick.trim()).filter(Boolean) : [],
      starters: Array.isArray(entry.starters) ? entry.starters.map(String) : [],
    }));
  }
  if (payload.league?.active_team_id) state.managerLeague.activeTeamId = payload.league.active_team_id;
  if (payload.league?.name) state.managerLeague.leagueName = payload.league.name;
  const lineup = team.lineup || {};
  const phase = String(team.phase || "SETUP").toLowerCase();
  const phaseLabel = team.phase_label || "Build your roster";
  const reason = team.phase_reason || "Add players from the asset finder to generate a team diagnosis.";
  const y1 = lineup.y1 || {};
  const roster = active.roster || [];
  const activeTeam = activeManagerTeam();
  if (activeTeam) {
    activeTeam.roster = roster.map((asset) => String(asset.asset_id));
    activeTeam.picks = (active.picks || []).map((pick) => pick.label || pick);
    state.managerAutoStarterIds = active.starter_mode === "AUTO" ? (active.starter_ids || []).map(String) : [];
    activeTeam.starters = active.starter_mode === "MANUAL" ? (active.starter_ids || []).map(String) : [];
  }
  populateManagerTeamSelect();
  syncManagerControls();
  saveManagerState();
  $("#manager-league-status").textContent = (payload.league?.rostered_assets || 0) + " assets assigned across " + (payload.league?.teams || 0) + " teams · " + (payload.league?.universe_assets || 0) + " model assets available" + (payload.warnings?.length ? " · " + payload.warnings.length + " data warning" + (payload.warnings.length === 1 ? "" : "s") : "");
  $("#manager-hero").innerHTML = "<div><span class=\"eyebrow\">" + html(state.managerTeamName || "MY DYNASTY TEAM") + "</span><h2>" + html(phaseLabel) + "</h2><p>" + html(reason) + "</p></div><div class=\"manager-hero-side\"><span>Y1 STARTER INDEX</span><strong>" + score(y1.score) + "</strong><span class=\"manager-phase " + html(phase) + "\">" + html(phase) + "</span></div>";
  const metrics = [
    ["ROSTER SIZE", team.roster_size || 0, "selected assets", ""],
    ["Y1 STARTERS", score(y1.score), "projected full PPR", "active-metric"],
    ["Y3 STARTERS", score((lineup.y3 || {}).score), "future lineup value", "ceiling-metric"],
    ["STARTER COVERAGE", percent(team.starter_coverage), "core slots filled", "risk-metric"],
    ["VALUE-RATED AGE", number(team.value_rated_age, 1), numeric(team.value_age_delta) === null ? "weighted by dynasty value" : `${team.value_age_delta >= 0 ? "+" : ""}${number(team.value_age_delta, 1)} vs roster age`, ""],
    ["PICK VALUE", score(team.pick_value), "simple future-pick proxy", ""],
  ];
  $("#manager-metrics").innerHTML = metrics.map(([label, value, note, tone]) => "<div class=\"metric-card " + tone + "\"><span class=\"metric-label\">" + label + "</span><strong>" + value + "</strong><small>" + note + "</small></div>").join("");
  const recommendations = payload.recommendations || [];
  $("#manager-recommendation-list").innerHTML = recommendations.length
    ? recommendations.map((item) => "<article class=\"recommendation-card " + html(item.tone || "") + "\"><span>" + html(item.type || "NOTE") + "</span><div><strong>" + html(item.title) + "</strong><p>" + html(item.body) + "</p></div></article>").join("")
    : "<div class=\"manager-finder-empty\">Add assets to generate recommendations.</div>";
  $("#manager-lineup").innerHTML = [1, 2, 3].map((horizon) => {
    const row = lineup["y" + horizon] || {};
    const names = (row.players || []).slice(0, 3).map((player) => player.athlete_name).join(", ");
    const coverageClass = numeric(row.coverage) !== null && row.coverage < 0.8 ? " low" : "";
    return "<div class=\"lineup-row\"><span>Y" + horizon + "</span><strong>" + score(row.score) + "</strong><em class=\"coverage" + coverageClass + "\">" + percent(row.coverage) + "</em><em>" + html(names || "No starters") + "</em><em>" + ((row.players || []).length) + " slots</em></div>";
  }).join("");
  renderManagerStrength(payload);
  $("#manager-roster-count").textContent = roster.length + " PLAYERS";
  $("#manager-roster").innerHTML = roster.length
    ? roster.map((asset) => {
      const isStarter = new Set((active.starter_ids || []).map(String)).has(String(asset.asset_id));
      const starterLabel = active.starter_mode === "MANUAL" && isStarter ? "STARTER" : active.starter_mode === "MANUAL" ? "BENCH" : "AUTO";
      return "<article class=\"manager-roster-card\"><span class=\"position-cell\"><b>" + html(asset.position) + "</b></span><div><strong>" + html(asset.athlete_name) + "</strong><small>" + html(asset.team || "Unknown team") + " · " + score(asset.dynasty_value_points) + " value</small></div><button class=\"manager-starter-toggle " + (isStarter && active.starter_mode === "MANUAL" ? "is-starter" : "") + "\" type=\"button\" data-manager-toggle-starter=\"" + html(asset.asset_id) + "\">" + starterLabel + "</button><button class=\"manager-remove\" type=\"button\" data-manager-remove=\"" + html(asset.asset_id) + "\" aria-label=\"Remove " + html(asset.athlete_name) + "\">×</button></article>";
    }).join("")
    : "<div class=\"manager-finder-empty\">Your roster is empty. Use the asset finder below.</div>";
  const targets = payload.targets || [];
  $("#manager-targets").innerHTML = targets.length
    ? targets.slice(0, 6).map((asset) => "<article class=\"manager-target-card\"><span class=\"position-cell\"><b>" + html(asset.position) + "</b></span><div><strong>" + html(asset.athlete_name) + "</strong><small>" + html(asset.team || "Unknown team") + " · Y1 " + score(asset.predicted_y1) + " · " + html(asset.asset_type === "prospect" ? "prospect" : "NFL") + "</small></div><button type=\"button\" data-manager-add=\"" + html(asset.asset_id) + "\">ADD</button></article>").join("")
    : "<div class=\"manager-finder-empty\">Targets will appear after the roster has a positional need.</div>";
  renderManagerLeague(payload);
  if ($("#manager-trade-status")) {
    $("#manager-trade-status").textContent = payload.trade_analysis_deferred ? "REFRESHING MODEL" : "MODEL EDGE";
  }
  if (!payload.trade_analysis_deferred) renderManagerTrades(payload);
  renderManagerDraft(payload);
  renderManagerWaivers(payload);
  renderManagerPickBoard(payload);
}

function managerAssetOwners() {
  const owners = {};
  for (const team of state.managerLeague?.teams || []) {
    for (const assetId of team.roster || []) owners[String(assetId)] = team;
  }
  return owners;
}

function managerFinderRow(asset) {
  const owner = managerAssetOwners()[String(asset.asset_id)];
  const activeId = state.managerLeague.activeTeamId;
  const selected = Boolean(owner);
  const ownerLabel = owner ? (owner.id === activeId ? "ON ACTIVE ROSTER" : "ON " + owner.name) : "";
  const availabilityLabel = String(asset.status || "").toLowerCase().startsWith("inactive") ? " · " + asset.status : "";
  return "<article class=\"manager-finder-row\"><span class=\"position-cell\"><b>" + html(asset.position) + "</b></span><div><strong>" + html(asset.athlete_name) + "</strong><small>" + html(asset.team || "Unknown team") + " · " + html(asset.asset_type === "prospect" ? "prospect" : "NFL player") + " · value " + score(asset.dynasty_value_points) + html(availabilityLabel) + (ownerLabel ? " · " + html(ownerLabel) : "") + "</small></div><button type=\"button\" data-manager-add=\"" + html(asset.asset_id) + "\"" + (selected ? " disabled" : "") + ">" + (selected ? "ASSIGNED" : "ADD") + "</button></article>";
}

async function loadManagerFinder() {
  $("#manager-finder").innerHTML = "<div class=\"loading-state\"><span class=\"loader\"></span><span>Searching the asset universe…</span></div>";
  const query = new URLSearchParams({
    season: state.dynastySeason,
    prospect_season: state.dynastyProspectSeason,
    include_prospects: "true",
    prospect_model: state.dynastyPostDraft ? "post_draft" : "pre_draft",
    position: state.managerPosition,
    sort: "value",
    q: state.managerSearch,
    limit: "10000",
  });
  try {
    const payload = await request("/api/dynasty?" + query);
    state.managerFinderAssets = payload.rows || [];
    state.managerFinderKey = query.toString();
    renderManagerFinderRows(state.managerFinderAssets);
  } catch (error) {
    $("#manager-finder").innerHTML = "<div class=\"error-state\"><strong>Asset finder unavailable.</strong><span>" + html(error.message) + "</span></div>";
  }
}

function renderManagerFinderRows(rows) {
  const visibleRows = (rows || []).slice(0, 40);
  $("#manager-finder").innerHTML = visibleRows.length
    ? visibleRows.map(managerFinderRow).join("")
    : "<div class=\"manager-finder-empty\">No assets match this search.</div>";
}

function queueManagerRefresh() {
  window.clearTimeout(managerRefreshTimer);
  window.clearTimeout(managerTradeRefreshTimer);
  const generation = ++managerRefreshGeneration;
  managerRefreshTimer = window.setTimeout(async () => {
    const loaded = await loadManager({ includeTrades: false });
    if (!loaded || generation !== managerRefreshGeneration) return;
    managerTradeRefreshTimer = window.setTimeout(() => {
      if (generation === managerRefreshGeneration) loadManager({ includeTrades: true, background: true });
    }, 120);
  }, 180);
}

async function loadManager(options = {}) {
  const includeTrades = options.includeTrades !== false;
  const background = options.background === true;
  if (includeTrades) {
    window.clearTimeout(managerRefreshTimer);
    window.clearTimeout(managerTradeRefreshTimer);
    managerRefreshGeneration += 1;
  }
  const requestId = ++state.activeRequest;
  syncManagerControls();
  if (!background) {
    $("#manager-hero").innerHTML = "<div><span class=\"eyebrow\">TEAM</span><h2>Loading team</h2><p>Updating roster and lineup data.</p></div>";
  }
  const leaguePayload = {
    ...state.managerLeague,
    leagueName: state.managerLeague.leagueName || "My dynasty league",
    activeTeamId: state.managerLeague.activeTeamId,
    prospect_season: Number(state.dynastyProspectSeason),
    prospect_model: state.dynastyPostDraft ? "post_draft" : "pre_draft",
    include_trades: includeTrades,
    settings: managerSettings(),
  };
  try {
    const payload = await request("/api/league-manager", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(leaguePayload) });
    if (requestId !== state.activeRequest) return false;
    renderManager(payload);
    $("#topbar-context").textContent = "TEAM MANAGER";
    const finderQuery = new URLSearchParams({
      season: state.dynastySeason,
      prospect_season: state.dynastyProspectSeason,
      include_prospects: "true",
      prospect_model: state.dynastyPostDraft ? "post_draft" : "pre_draft",
      position: state.managerPosition,
      sort: "value",
      q: state.managerSearch,
      limit: "10000",
    }).toString();
    if (state.managerFinderKey === finderQuery) renderManagerFinderRows(state.managerFinderAssets);
    else await loadManagerFinder();
    return true;
  } catch (error) {
    if (!background) {
      $("#manager-hero").innerHTML = "<div><span class=\"eyebrow\">TEAM STATE / ERROR</span><h2>Manager unavailable</h2><p>" + html(error.message) + "</p></div>";
    } else if ($("#manager-trade-status")) {
      $("#manager-trade-status").textContent = "MODEL REFRESH FAILED";
    }
    showToast(error.message);
    return false;
  }
}

function addManagerAsset(assetId) {
  const key = String(assetId);
  const owner = managerAssetOwners()[key];
  const team = activeManagerTeam();
  if (owner || !team) {
    if (owner && owner.id !== team?.id) showToast("That asset is already assigned to " + owner.name + ".");
    return;
  }
  if (!team.roster.includes(key)) {
    team.roster.push(key);
    saveManagerState();
    renderManagerFinderRows(state.managerFinderAssets);
    queueManagerRefresh();
  }
}

function removeManagerAsset(assetId) {
  const team = activeManagerTeam();
  if (!team) return;
  team.roster = team.roster.filter((value) => value !== String(assetId));
  team.starters = (team.starters || []).filter((value) => value !== String(assetId));
  saveManagerState();
  renderManagerFinderRows(state.managerFinderAssets);
  queueManagerRefresh();
}

function toggleManagerStarter(assetId) {
  const team = activeManagerTeam();
  if (!team) return;
  const key = String(assetId);
  if (!Array.isArray(team.starters)) team.starters = [];
  if (!team.starters.length && state.managerAutoStarterIds.length) {
    team.starters = state.managerAutoStarterIds.filter((starterId) => team.roster.includes(starterId));
  }
  const existingIndex = team.starters.indexOf(key);
  if (existingIndex >= 0) {
    team.starters.splice(existingIndex, 1);
  } else {
    const starterCapacity = Number(state.managerQb) + Number(state.managerRb) + Number(state.managerWr) + Number(state.managerTe) + Number(state.managerFlex) + Number(state.managerSuperflexSlots);
    if (team.starters.length >= starterCapacity) {
      showToast("Starter slots are full. Bench someone first.");
      return;
    }
    team.starters.push(key);
  }
  saveManagerState();
  queueManagerRefresh();
}

function addManagerTeam() {
  const number = (state.managerLeague.teams || []).length + 1;
  const id = "team-" + Date.now();
  state.managerLeague.teams.push({ id, name: "Team " + number, roster: [], picks: [], starters: [] });
  state.managerLeague.activeTeamId = id;
  saveManagerState();
  syncManagerControls();
  queueManagerRefresh();
}

function addManagerPick() {
  const team = activeManagerTeam();
  if (!team) return;
  const tier = $("#manager-pick-tier").value;
  const pick = {
    year: Number($("#manager-pick-year").value),
    round: Number($("#manager-pick-round").value),
    tier,
  };
  if (tier === "exact") pick.slot = Number($("#manager-pick-slot").value);
  if (!Array.isArray(team.picks)) team.picks = [];
  if (team.picks.some((existing) => managerPickKey(existing) === managerPickKey(pick))) {
    showToast("That pick is already assigned to this team.");
    return;
  }
  team.picks.push(pick);
  saveManagerState();
  syncManagerControls();
  queueManagerRefresh();
}

function removeManagerPick(index) {
  const team = activeManagerTeam();
  if (!team || !Array.isArray(team.picks)) return;
  team.picks.splice(Number(index), 1);
  saveManagerState();
  syncManagerControls();
  queueManagerRefresh();
}

function exportManagerJSON() {
  const content = JSON.stringify({ ...state.managerLeague, exportedAt: new Date().toISOString() }, null, 2);
  const blob = new Blob([content], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = (state.managerLeague.leagueName || "dynasty-league").toLowerCase().replace(/[^a-z0-9]+/g, "-") + ".json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 0);
  showToast("League JSON saved to your device.");
}

async function importManagerJSON(file) {
  try {
    const parsed = JSON.parse(await file.text());
    if (!Array.isArray(parsed.teams) || !parsed.teams.length) throw new Error("JSON needs a teams array.");
    state.managerLeague = normalizeLeague(parsed);
    saveManagerState();
    populateManagerTeamSelect();
    syncManagerControls();
    await loadManager();
    showToast("League JSON loaded.");
  } catch (error) {
    showToast("Could not load league JSON: " + error.message);
  }
}

function archiveRow(player) {
  const nfl = numeric(player.fantasy_points_full_ppr);
  return `<tr class="archive-row" data-player-id="${html(player.player_id)}" tabindex="0"><td class="archive-player" data-label="Player"><strong>${html(player.athlete_name)}</strong><small>${html(player.school || "Unknown school")} · ${html(player.position)}</small></td><td data-label="Last season">${calendarYear(player.season)}</td><td data-label="College seasons">${number(player.career_seasons)}</td><td data-label="College games">${number(player.career_games)}</td><td data-label="Primary yards">${compact(player.career_college_yards, 0)}</td><td class="${nfl === null ? "" : "nfl-linked"}" data-label="NFL outcome"><strong>${nfl === null ? "COLLEGE ONLY" : `${number(nfl, 1)} PPR`}</strong></td></tr>`;
}

async function loadHistory() {
  const requestId = ++state.activeRequest;
  $("#history-list").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Loading archive…</span></div>`;
  const query = new URLSearchParams({ season: state.historySeason, position: state.historyPosition, sort: state.historySort, q: state.historySearch });
  try {
    const payload = await request(`/api/players?${query}`);
    if (requestId !== state.activeRequest) return;
    $("#history-count").textContent = number(payload.total);
    $("#history-list").innerHTML = payload.rows?.length ? `<table class="archive-table"><thead><tr><th>Player</th><th>Last season</th><th>College seasons</th><th>College games</th><th>Primary yards</th><th>NFL outcome</th></tr></thead><tbody>${payload.rows.map(archiveRow).join("")}</tbody></table>` : "";
    $("#history-empty").classList.toggle("hidden", Boolean(payload.rows?.length));
  } catch (error) {
    $("#history-list").innerHTML = `<div class="error-state"><strong>Archive unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

function statLabel(key) {
  return ({
    final_games: "Final-season games", final_pass_attempts: "Pass attempts", final_pass_yards: "Pass yards", final_pass_touchdowns: "Pass TDs", final_interceptions: "Interceptions", final_rush_attempts: "Rush attempts", final_rush_yards: "Rush yards", final_rush_touchdowns: "Rush TDs", final_targets: "Targets", final_receptions: "Receptions", final_receiving_yards: "Receiving yards", final_receiving_touchdowns: "Receiving TDs", final_completion_rate: "Completion rate", final_catch_rate: "Catch rate", final_pass_yards_per_attempt_adj: "Adj. pass Y/A", final_rush_yards_per_carry_adj: "Adj. rush Y/C", final_receiving_yards_per_target_adj: "Adj. rec Y/T", final_pass_epa_per_attempt_adj: "Adj. pass EPA/att", final_rush_epa_per_carry_adj: "Adj. rush EPA/carry", final_receiving_epa_per_target_adj: "Adj. rec EPA/target", final_pass_attempt_share: "Pass attempt share", final_rush_role_share: "Rush role share", final_receive_role_share: "Receive role share", final_target_share: "Target share", final_pass_yard_share: "Pass yard share", final_rush_yard_share: "Rush yard share", final_receiving_yard_share: "Receive yard share", final_strength_coverage: "Strength coverage", final_opponent_fpi_mean: "Opponent FPI", final_opponent_def_efficiency_mean: "Opponent defense", final_adjustment_no_strength_rate: "No-strength rate", height_in: "Height (in)", weight_lbs: "Weight (lb)", age_at_final: "Age at final", peak_college_fp_full_ppr_per_game: "Peak college FP/G", last_two_college_fp_full_ppr_per_game: "Last-two FP/G", final_vs_peak_college_fp_per_game: "Final vs peak FP/G", final_college_fp_game_median_adj: "Typical game FP", final_college_fp_game_p75_adj: "75th-percentile game FP", final_college_fp_game_max_adj: "Ceiling game FP", final_college_fp_game_cv_adj: "Game volatility", final_college_fp_positive_game_rate_adj: "Positive-game rate", final_college_fp_10_plus_game_rate_adj: "10+ FP game rate", final_usage_5_plus_game_rate: "5+ usage rate", final_usage_10_plus_game_rate: "10+ usage rate", final_usage_15_plus_game_rate: "15+ usage rate", final_late_season_fp_change_adj: "Late-season FP change", final_late_season_usage_change: "Late-season usage change",
    model_age_at_final: "Modeled age at final", first_college_age_est: "Estimated first-season age", peak_college_age_est: "Estimated peak-season age", early_college_fp_per_game: "Early college FP/G", college_fp_rate_slope: "College FP/G slope", age_adjusted_early_fp_rate: "Age-adjusted early FP/G", age_adjusted_final_fp_rate: "Age-adjusted final FP/G", age_adjusted_peak_fp_rate: "Age-adjusted peak FP/G", age_adjusted_last_two_fp_rate: "Age-adjusted last-two FP/G", final_pass_yard_share: "Pass-yard share", final_pass_touchdown_share: "Pass-TD share", final_rush_touchdown_share: "Rush-TD share", final_receiving_touchdown_share: "Receiving-TD share", final_team_pass_yards: "Team pass yards", final_team_pass_touchdowns: "Team pass TDs", final_team_rush_yards: "Team rush yards", final_team_rush_touchdowns: "Team rush TDs", final_team_receiving_yards: "Team receiving yards", final_team_receiving_touchdowns: "Team receiving TDs", career_pass_yard_share: "Career pass-yard share", career_receiving_yard_share: "Career receiving-yard share", last_two_pass_yard_share: "Last-two pass-yard share", last_two_receiving_yard_share: "Last-two receiving-yard share", final_pass_yard_share_change: "Pass-yard share change", final_receiving_yard_share_change: "Receiving-yard share change",
  }[key] || key.replace(/^final_/, "").replaceAll("_", " "));
}

function featureValue(key, value) {
  if (value === null || value === undefined) return "—";
  if (key.includes("fp_rate") || key.includes("fp_per_game")) return number(value, 1);
  if (key.includes("share") || key.includes("rate") || key.includes("coverage") || key === "final_catch_rate" || key === "final_completion_rate") return percent(value);
  return number(value, Math.abs(Number(value)) < 10 && !Number.isInteger(Number(value)) ? 2 : 0);
}

function horizonRows(model, prospect) {
  const value = (key) => model[key] ?? prospect[key];
  if (prospect.is_snapshot_model || model.is_snapshot_model) {
    return `<tr><td>3YR</td><td><strong>${score(value("predicted_hgb_active_3yr"))}</strong></td><td><strong>${score(value("predicted_hgb_hurdle_3yr"))}</strong></td><td><strong>${score(value("predicted_snapshot_ceiling_3yr"))}</strong></td><td>${percent(value("probability_hgb_hurdle_entry_3yr"))}</td><td>${percent(value("probability_hgb_useful_y3"))}</td></tr>`;
  }
  return [1, 2, 3].map((year) => `<tr><td>Y${year}</td><td><strong>${score(value(`predicted_hgb_active_y${year}`))}</strong></td><td><strong>${score(value(`predicted_post_draft_y${year}`) ?? value(`predicted_draft_adjusted_hurdle_y${year}`) ?? value(`predicted_profile_adjusted_hurdle_y${year}`) ?? value(`predicted_hgb_hurdle_y${year}`))}</strong></td><td><strong>${score(value(`predicted_hgb_ceiling_y${year}`))}</strong></td><td>${percent(year === 1 ? (value("probability_post_draft_entry_y1") ?? value("probability_draft_adjusted_entry_y1") ?? value("probability_profile_adjusted_entry_y1") ?? value(`probability_hgb_hurdle_entry_y${year}`)) : value(`probability_hgb_hurdle_entry_y${year}`))}</td><td>${percent(value(`probability_hgb_useful_if_active_y${year}`))}</td></tr>`).join("");
}

function modelBlock(model, prospect) {
  const value = (key) => model[key] ?? prospect[key];
  const rolling = Boolean(prospect.is_snapshot_model || model.is_snapshot_model);
  const diagnostics = [
    ["PLAY STYLE", html(readableRole(value("role_archetype"), `${prospect.position || "Player"} prospect`)), `${number(value("role_support_n"))} historical matches`],
    ["HISTORICAL FIT", html(readableRole(value("profile_cluster"), "Comparable player group")), `${number(value("profile_support_n"))} matches · ${percent(value("profile_prior_entry_y1"))} reached the NFL`],
    ["MODEL CHECK", value("calibration_bound_flag") ? "limited support" : "strong support", value("calibration_bound_flag") ? "projection held near comparable players" : "projection within historical range"],
    ["BUILD / AGE", `${number(value("height_in"))} in · ${number(value("weight_lbs"))} lb`, `${number(value("model_age_at_final"), 1)}${value("age_at_final_imputed_flag") ? " estimated" : ""} at final snapshot`],
  ].map(([label, primary, detail]) => `<div class="diagnostic-cell"><span>${label}</span><strong>${primary}</strong><small>${detail}</small></div>`).join("");
  return `<section id="profile-model" class="profile-section profile-model-section"><div class="profile-section-head"><div><span class="eyebrow">${rolling ? "ROOKIE OUTLOOK" : "MODEL OUTPUT"}</span><h3>${rolling ? "Projected translation" : "Model output"}</h3></div><span class="profile-section-tag">${rolling ? "ROOKIE BOARD" : html(modelLabel(value("primary_board_model")))}</span></div>
    <table class="model-table"><thead><tr><th>WINDOW</th><th>PROJECTED PPR</th><th>RISK-ADJUSTED</th><th>UPSIDE</th><th>NFL ENTRY</th><th>${rolling ? "3YR OUTCOME" : "FANTASY STARTER / ACTIVE"}</th></tr></thead><tbody>${horizonRows(model, prospect)}</tbody></table>
    <div class="diagnostic-grid">${diagnostics}</div>
  </section>`;
}

function rollingShareMetric(prospect) {
  if (prospect.position === "QB") return [prospect.current_pass_yard_share, "pass-yard share"];
  if (prospect.position === "RB") return [prospect.current_rush_yard_share, "rush-yard share"];
  return [prospect.current_receiving_yard_share, "receiving-yard share"];
}

function positionSidecarBlock(sidecar, role = "WR") {
  if (!sidecar) return "";
  const prefix = role.toLowerCase();
  const sidecarField = (suffix) => `${prefix}_${suffix}`;
  const styleLabelAlias = (label) => ({
    "Vertical efficient threat": "Vertical Efficiency",
    "Balanced efficiency-risk profile": "Mid-Range Volatility",
    "Balanced field receiver": "Balanced Possession",
    "Short-area efficiency-risk profile": "Short-Area Low-Yield",
  }[String(label || "").trim()] || label);
  const cluster = sidecar.cluster_profile || {};
  const formatters = { number: (value) => number(value, 1), percent: (value) => percent(value), epa: (value) => number(value, 2) };
  const comparison = (label, key, format = "number") => {
    const formatter = formatters[format];
    const playerValue = sidecar[key];
    const clusterValue = cluster[`mean_${key}`];
    if (numeric(playerValue) === null && numeric(clusterValue) === null) return "";
    return `<div class="wr-sidecar-compare"><span>${html(label)}</span><strong>${formatter(playerValue)}</strong><small>profile avg ${formatter(clusterValue)}</small></div>`;
  };
  const styleLabel = styleLabelAlias(sidecar[sidecarField("cluster_label")] || cluster.cluster_label || `${role} style profile`);
  const styleDescription = cluster.cluster_description || "Style profile based on efficiency, explosiveness, depth, and build.";
  const styleTags = String(sidecar[sidecarField("style_tags")] || "").split(" · ").filter(Boolean);
  const tagMarkup = styleTags.map((tag) => `<span>${html(tag)}</span>`).join("");
  const styleAxis = (label, value, note) => {
    const score = numeric(value);
    return `<div><span>${html(label)}</span><strong>${score === null ? "—" : `${number(score, 0)}th`}</strong><small>${html(note)}</small></div>`;
  };
  const memberships = Array.isArray(sidecar.cluster_probabilities) ? sidecar.cluster_probabilities : [];
  const membershipMarkup = memberships.length ? `<div class="wr-membership"><div class="wr-membership-head"><span>PROFILE</span><span>PROBABILITY</span></div>${memberships.map((profile) => { const probability = Number(profile.probability) || 0; const width = Math.max(0, Math.min(100, probability * 100)); return `<div class="wr-membership-row"><strong>${html(styleLabelAlias(profile.label || `${role} profile ${Number(profile.cluster_id) + 1}`))}</strong><div class="wr-membership-track"><i style="width:${width.toFixed(2)}%"></i></div><span>${percent(probability)}</span></div>`; }).join("")}</div>` : "";
  const warning = sidecar.sample_flag === "small sample" ? " · small current sample" : "";
  const metrics = sidecar.sidecar_metrics || {};
  const measures = role === "RB"
    ? `${comparison("Height", "height_in")} ${comparison("Weight", "weight_lbs")} ${comparison("Yards / carry", "current_rush_yards_per_carry")} ${comparison("Rush EPA / play", "current_rush_epa_per_play", "epa")} ${comparison("Rush explosive rate", "current_rush_explosive_rate", "percent")} ${comparison("Receiving role share", "current_receiving_role_share", "percent")} ${comparison("Receiving yards / target", "current_receiving_yards_per_target")} ${comparison("Receiving EPA / play", "current_receiving_epa_per_play", "epa")} ${comparison("Catch rate", "current_receiving_catch_rate", "percent")}`
    : `${comparison("Height", "height_in")} ${comparison("Weight", "weight_lbs")} ${comparison("Yards / reception", "current_yards_per_reception")} ${comparison("Yards / target", "current_yards_per_target")} ${comparison("Receiving EPA / play", "current_receiving_epa_per_play", "epa")} ${comparison("Catch rate", "current_catch_rate", "percent")} ${comparison("Explosive rate", "current_explosive_rate", "percent")} ${comparison("Target share", "current_target_share", "percent")} ${comparison("Receiving yard share", "current_receiving_yard_share", "percent")}`;
  const axisMarkup = role === "RB"
    ? `${styleAxis("RUSHING", sidecar[sidecarField("style_rushing_score")], "YPC · rush EPA · explosive rate")}${styleAxis("RECEIVING", sidecar[sidecarField("style_receiving_score")], "role share · YPT · catch rate")}${styleAxis("BUILD", sidecar[sidecarField("style_build_score")], "height · weight")}`
    : `${styleAxis("VERTICALITY", sidecar[sidecarField("style_verticality_score")], "YPR · YPT · explosive rate")}${styleAxis("EFFICIENCY", sidecar[sidecarField("style_efficiency_score")], "EPA/play · catch rate")}${styleAxis("BUILD", sidecar[sidecarField("style_build_score")], "height · weight")}`;
  const usageNote = role === "RB" ? "rush share + team opportunity · not used to define the cluster" : "target share + receiving-yard share · not used to define the cluster";
  return `<section id="profile-${prefix}" class="profile-section wr-sidecar-section"><div class="profile-section-head"><div><span class="eyebrow">${role} PLAYSTYLE</span><h3>${html(styleLabel)}</h3></div><span class="profile-section-tag">STYLE SIDECAR</span></div><div class="wr-style-lede"><div><p>${html(styleDescription)}</p><div class="wr-style-tags">${tagMarkup}</div></div><div class="wr-style-context"><span>USAGE CONTEXT</span><strong>${html(String(sidecar[sidecarField("usage_tier")] || "unknown").toUpperCase())}</strong><small>${number(sidecar[sidecarField("usage_score")], 0)}th percentile ${html(usageNote)}</small></div></div><div class="wr-style-axis-grid">${axisMarkup}</div><div class="wr-sidecar-kpis"><div><span>PROFILE ENTRY</span><strong>${percent(sidecar[sidecarField("role_blended_entry_rate")])}</strong><small>${number(sidecar[sidecarField("role_blended_outcome_n")])} historical outcomes</small></div><div><span>FANTASY STARTER RATE</span><strong>${percent(sidecar[sidecarField("role_blended_useful_rate")])}</strong><small>${number(sidecar[sidecarField("role_blended_useful_lift")], 2)}× overall rate</small></div><div><span>BELOW STARTER RATE</span><strong>${percent(sidecar[sidecarField("role_blended_failure_rate")])}</strong><small>historical rate</small></div><div><span>PROFILE 3YR PPR</span><strong>${number(sidecar[sidecarField("role_blended_expected_3yr_ppr")], 0)}</strong><small>${number(sidecar[sidecarField("role_blended_expected_3yr_ppg")], 1)} PPG average</small></div></div><div class="wr-sidecar-meta"><span>SUPPORT ${number(sidecar[sidecarField("cluster_support_n")])}</span><span>${number(metrics.selected_cluster_count || metrics.cluster_count)} STYLE PROFILES · SILHOUETTE ${number(metrics.selected_silhouette_score, 2)}</span><span>CONFIDENCE ${html(String(sidecar[sidecarField("style_confidence")] || "unknown").toUpperCase())}</span><span>MEMBERSHIP ${percent(sidecar[sidecarField("cluster_membership_max")])}${warning}</span></div>${membershipMarkup}<div class="wr-sidecar-table"><div class="wr-sidecar-table-head"><span>MEASURE</span><span>PLAYER</span><span>PROFILE AVG</span></div>${measures}</div></section>`;
}

function wrSidecarBlock(sidecar) {
  return positionSidecarBlock(sidecar, "WR");
}

function rbSidecarBlock(sidecar) {
  return positionSidecarBlock(sidecar, "RB");
}

function rollingGradeContext(prospect, model) {
  const value = (key) => model[key] ?? prospect[key];
  const stage = value("college_year") || value("model_stage");
  const entry = value("probability_hgb_hurdle_entry_3yr");
  return `<div class="snapshot-grade-context"><div class="snapshot-grade-primary"><span>ROOKIE GRADE</span><strong>${grade(value("fantasy_grade_active"))}<small>/ 100</small></strong><em>${html(value("board_signal") || "current evidence")}</em></div><div><span>SNAPSHOT STAGE</span><strong>${stage ? `YEAR ${number(stage)}` : "—"}</strong><small>${collegeStageLabel(stage)} evidence</small></div><div><span>PEER CONTEXT</span><strong>Position peers</strong><small>adjusted for stage and role</small></div><div><span>CONFIDENCE / NFL PATH</span><strong>${percent(value("confidence_factor"))} / ${percent(entry)}</strong><small>${number(value("stage_observed_rows"))} comparable rows · ${number(value("predicted_snapshot_expected_ppg_3yr"), 1)} expected fantasy points / game</small></div></div>`;
}

function rollingSnapshotProfile(prospect, model) {
  const value = (key) => model[key] ?? prospect[key];
  const [share, shareLabel] = rollingShareMetric(prospect);
  const snapshotLabel = value("snapshot_label") || prospect.snapshot_label || "Latest available snapshot";
  const collegeGames = value("current_games");
  const careerFp = value("career_fp_per_game");
  const age = numeric(value("age_at_snapshot"));
  const birthday = value("date_of_birth") ? String(value("date_of_birth")).slice(0, 10) : "No verified birthday";
  const ageLabel = age === null ? "Age unavailable" : `${number(age, 1)}${birthday === "No verified birthday" ? " estimated" : ""}`;
  return `<section id="profile-snapshot" class="profile-section rolling-snapshot-profile"><div class="profile-section-head"><div><span class="eyebrow">ROOKIE EVALUATION</span><h3>Current snapshot</h3></div><span class="profile-section-tag">${html(snapshotLabel)}</span></div>${rollingGradeContext(prospect, model)}<div class="snapshot-kpi-grid"><div class="snapshot-kpi production"><span>COLLEGE FANTASY / G</span><strong>${number(value("current_fp_per_game"), 1)}</strong><small>${number(careerFp, 1)} career average · ${number(collegeGames)} games</small></div><div class="snapshot-kpi"><span>USAGE / G</span><strong>${number(value("current_opportunity_per_game"), 1)}</strong><small>${number(value("current_opportunity"))} current opportunities</small></div><div class="snapshot-kpi advanced"><span>EPA / PLAY</span><strong>${number(value("current_position_epa_per_play"), 2)}</strong><small>${html(prospect.position)} adjusted</small></div><div class="snapshot-kpi advanced"><span>EXPLOSIVE RATE</span><strong>${percent(value("current_explosive_rate"))}</strong><small>${number(value("current_explosive_plays"))}/${number(value("current_explosive_denominator"))} plays used</small></div><div class="snapshot-kpi"><span>TEAM YARD SHARE</span><strong>${percent(share)}</strong><small>${html(shareLabel)} · ${percent(value("current_team_opportunity_share"))} team usage</small></div></div><div class="snapshot-detail-grid"><div><span class="eyebrow">TEAM ENVIRONMENT</span><strong>FPI ${number(value("team_fpi"), 1)}</strong><small>${number(value("team_epa_offense"), 1)} offensive efficiency · ${percent(value("team_pass_rate"))} pass rate</small></div><div><span class="eyebrow">RECRUITING</span><strong>${number(value("recruiting_stars"), 1)} stars</strong><small>composite ${number(value("recruiting_composite"), 1)} · national #${number(value("recruiting_national_rank"))}</small></div><div><span class="eyebrow">AGE / BIRTHDAY</span><strong>${html(ageLabel)}</strong><small>${html(birthday)} · ${html(birthday === "No verified birthday" ? "estimated from college year" : value("birthday_source") || "ESPN roster")}</small></div></div></section>`;
}

function collegeRow(row, position) {
  const share = position === "QB" ? row.pass_yard_share : position === "RB" ? row.rush_yard_share : row.receiving_yard_share;
  const shareLabel = position === "QB" ? "pass yards" : position === "RB" ? "rush yards" : "receiving yards";
  return `<tr class="season-stat-row"><th scope="row"><strong>${calendarYear(row.season)}</strong><small>${html(row.school || "Unknown school")}</small></th><td>${number(row.games)}</td><td class="native-yard-share-cell"><strong>${percent(share)}</strong><small>${shareLabel}</small></td><td>${number(row.pass_attempts)}</td><td>${number(row.pass_yards)}</td><td>${number(row.pass_touchdowns)}</td><td>${number(row.interceptions)}</td><td>${number(row.yards_per_attempt, 1)}<small>${number(row.yards_per_attempt_adj, 1)} adj</small></td><td>${number(row.pass_epa_per_attempt_adj, 2)}</td><td>${number(row.rush_attempts)}</td><td>${number(row.rush_yards)}</td><td>${number(row.rush_touchdowns)}</td><td>${number(row.yards_per_carry, 1)}<small>${number(row.yards_per_carry_adj, 1)} adj</small></td><td>${number(row.rush_epa_per_carry_adj, 2)}</td><td>${number(row.targets)}</td><td>${number(row.receptions)}</td><td>${number(row.receiving_yards)}</td><td>${number(row.receiving_touchdowns)}</td><td>${number(row.yards_per_target, 1)}<small>${number(row.yards_per_target_adj, 1)} adj</small></td><td>${number(row.receiving_epa_per_target_adj, 2)}</td></tr>`;
}

function nflRow(row) {
  return `<div class="nfl-row"><div><strong>${calendarYear(row.nfl_season)}</strong><small>${html(row.nfl_teams || "—")}</small></div><span>${number(row.games_played_est)}</span><strong>${number(row.fantasy_points_non_ppr, 1)}</strong><strong>${number(row.fantasy_points_half_ppr, 1)}</strong><strong class="full-ppr">${number(row.fantasy_points_full_ppr, 1)}</strong></div>`;
}

function nflCompBlock(comps, meta = {}) {
  const rows = Array.isArray(comps) ? comps : [];
  const stage = typeof meta.comparison_stage === "number" ? `YEAR ${meta.comparison_stage} ALIGNED` : "ALL COMPLETED STAGES";
  const table = rows.length
    ? `<div class="nfl-comp-table"><div class="nfl-comp-head"><span>PLAYER / SCHOOL</span><span>CLASS / SEASON</span><span>SIMILARITY</span><span>REACHED NFL</span><span>NFL YEAR 1</span><span>3-YEAR PPG</span></div>${rows.map((comp) => { const draft = numeric(comp.draft_round) ? `R${number(comp.draft_round)} · P${number(comp.draft_pick)}` : "linked entry"; return `<div class="nfl-comp-row"><div><strong>${html(comp.athlete_name || "Unknown player")}</strong><small>${html(comp.school || "Unknown school")} · ${html(comp.position || "—")}</small></div><div><strong>${calendarYear(comp.class_season)}</strong><small>snapshot ${calendarYear(comp.snapshot_season)} · year ${number(comp.college_year)}</small></div><span>${number(comp.similarity_distance, 2)} match</span><span class="comp-entry"><strong>YES</strong><small>${html(draft)}</small></span><span>${number(comp.nfl_points_y1, 1)}</span><span class="comp-outcome">${number(comp.future_3yr_ppg, 1)}</span></div>`; }).join("")}</div>`
    : `<div class="no-comps"><strong>No completed NFL comps available.</strong><p>The comparison library needs same-position historical snapshots with an observed three-year NFL entry outcome.</p></div>`;
  return `<section id="profile-comps" class="profile-section profile-comps-section"><div class="profile-section-head"><div><span class="eyebrow">HISTORICAL COMPS</span><h3>Players who reached the NFL</h3></div><span class="profile-section-tag">${rows.length} MATCHES</span></div><p class="profile-summary-note">Same-position snapshots matched on production, role, efficiency, body, and team context. ${number(meta.eligible_rows)} completed NFL rows in the comparison pool · ${stage}.</p>${table}</section>`;
}

function historicalCurrentNflBlock(current, prospect) {
  const season = current.nfl_current_season || Number(prospect.draft_year || Number(prospect.class_season) + 1);
  if (!truthy(current.nfl_current_available)) {
    return `<section id="profile-current-nfl" class="profile-section historical-current-profile"><div class="profile-section-head"><div><span class="eyebrow">CURRENT NFL SEASON</span><h3>${calendarYear(season)} results</h3></div><span class="profile-section-tag">IN PROGRESS</span></div><div class="no-nfl"><strong>NFL Y1 not available yet.</strong><p>This player has no linked in-progress NFL season row. Current-draft players are shown this way until they enter the league.</p></div></section>`;
  }
  const through = current.nfl_current_last_observed_week || current.nfl_current_latest_week;
  return `<section id="profile-current-nfl" class="profile-section historical-current-profile"><div class="profile-section-head"><div><span class="eyebrow">CURRENT NFL SEASON</span><h3>${calendarYear(season)} results</h3></div><span class="profile-section-tag">THROUGH WEEK ${number(through)}</span></div><div class="snapshot-kpi-grid"><div class="snapshot-kpi production"><span>FULL PPR / GAME</span><strong>${number(current.nfl_current_ppg, 1)}</strong><small>${number(current.nfl_current_games)} games · ${html(current.nfl_current_team || "team n/a")}</small></div><div class="snapshot-kpi"><span>SEASON PPR</span><strong>${number(current.nfl_current_ppr, 1)}</strong><small>${number(current.nfl_current_week_ppr, 1)} current week</small></div><div class="snapshot-kpi"><span>LAST 4 WEEKS</span><strong>${number(current.nfl_current_last4_ppg, 1)}</strong><small>full PPR / game</small></div><div class="snapshot-kpi advanced"><span>PRODUCTION TREND</span><strong>${html(current.nfl_current_trend || "—")}</strong><small>${html(current.nfl_current_evaluation || "No trend label")}</small></div></div></section>`;
}

function rookieMetricRow(label, value, detail, tone = "") {
  return `<div class="rookie-metric-row"><span>${html(label)}</span><strong class="${tone}">${html(value)}</strong><small>${html(detail)}</small></div>`;
}

function rookieRoleMetrics(prospect, model) {
  const value = (key) => model[key] ?? prospect[key];
  const position = String(prospect.position || "").toUpperCase();
  const [share, shareLabel] = rollingShareMetric(prospect);
  const efficiency = position === "QB"
    ? [value("current_pass_epa_per_play") ?? value("current_position_epa_per_play"), "Pass EPA / play"]
    : position === "RB"
      ? [value("current_rush_epa_per_play") ?? value("current_position_epa_per_play"), "Rush EPA / play"]
      : [value("current_receiving_epa_per_play") ?? value("current_position_epa_per_play"), "Receiving EPA / play"];
  const rate = position === "QB"
    ? [value("current_yards_per_attempt"), "Yards / attempt"]
    : position === "RB"
      ? [value("current_yards_per_carry"), "Yards / carry"]
      : [value("current_yards_per_target"), "Yards / target"];
  return [
    rookieMetricRow("College FP / game", number(value("current_fp_per_game"), 1), `${number(value("current_games"))} current games · ${number(value("career_fp_per_game"), 1)} career FP/G`, "accent"),
    rookieMetricRow(shareLabel, percent(share), "position-adjusted team share"),
    rookieMetricRow(efficiency[1], number(efficiency[0], 2), "position-adjusted efficiency", "blue"),
    rookieMetricRow(rate[1], number(rate[0], 1), "current snapshot rate"),
    rookieMetricRow("Explosive rate", percent(value("current_explosive_rate")), `${number(value("current_explosive_plays"))}/${number(value("current_explosive_denominator"))} qualifying plays`, "blue"),
    rookieMetricRow("Opportunity / game", number(value("current_opportunity_per_game"), 1), `${number(value("current_opportunity"))} current opportunities`),
  ].join("");
}

function rookieProjectionBlock(prospect, model) {
  const value = (key) => model[key] ?? prospect[key];
  const starterThreshold = number(value("starter_ppg_threshold"), 1);
  const eliteThreshold = number(value("elite_ppg_threshold"), 1);
  const rows = [
    ["Expected PPG", value("predicted_snapshot_expected_ppg_3yr"), "entry-adjusted projection"],
    ["PPG if NFL", value("predicted_snapshot_conditional_ppg_3yr"), "conditional on reaching the NFL"],
    ["Ceiling PPG", value("predicted_snapshot_ceiling_3yr"), "upper outcome estimate"],
    ["NFL entry", value("probability_hgb_hurdle_entry_3yr"), "reaches the modeled hurdle"],
    ["Fantasy starter outcome", value("probability_hgb_starter_y3") ?? value("probability_hgb_useful_y3"), `${starterThreshold} PPG threshold · overall probability`],
    ["Starter if NFL", value("probability_hgb_starter_if_entry_y3"), `${starterThreshold} PPG threshold · conditional probability`],
    ["Elite outcome", value("probability_hgb_elite_y3"), `${eliteThreshold} PPG upper-tail threshold · overall probability`],
    ["Elite if NFL", value("probability_hgb_elite_if_entry_y3"), `${eliteThreshold} PPG upper-tail threshold · conditional probability`],
  ];
  return rows.map(([label, raw, detail]) => {
    const isPercent = label.toLowerCase().includes("entry") || label.toLowerCase().includes("starter");
    return `<div class="rookie-projection-row"><span>${label}</span><strong>${isPercent ? percent(raw) : number(raw, 1)}</strong><small>${detail}</small></div>`;
  }).join("");
}

function rookieSeasonTable(rows, position) {
  const pos = String(position || "").toUpperCase();
  const columns = pos === "QB"
    ? [["PASS YARD SHARE", "pass_yard_share", "percent"], ["ATT", "pass_attempts"], ["PASS YDS", "pass_yards"], ["TD", "pass_touchdowns"], ["INT", "interceptions"], ["Y/A", "yards_per_attempt", "decimal"], ["ADJ Y/A", "yards_per_attempt_adj", "decimal"], ["EPA / ATT", "pass_epa_per_attempt_adj", "epa"], ["RUSH YDS", "rush_yards"]]
    : pos === "RB"
      ? [["RUSH YARD SHARE", "rush_yard_share", "percent"], ["CAR", "rush_attempts"], ["RUSH YDS", "rush_yards"], ["TD", "rush_touchdowns"], ["Y/C", "yards_per_carry", "decimal"], ["ADJ Y/C", "yards_per_carry_adj", "decimal"], ["EPA / CAR", "rush_epa_per_carry_adj", "epa"], ["TGT", "targets"], ["REC", "receptions"], ["REC YDS", "receiving_yards"]]
      : [["REC YARD SHARE", "receiving_yard_share", "percent"], ["TGT", "targets"], ["REC", "receptions"], ["REC YDS", "receiving_yards"], ["TD", "receiving_touchdowns"], ["Y/T", "yards_per_target", "decimal"], ["ADJ Y/T", "yards_per_target_adj", "decimal"], ["EPA / TGT", "receiving_epa_per_target_adj", "epa"]];
  const cell = (row, [, key, format]) => format === "percent"
    ? percent(row[key])
    : number(row[key], format === "decimal" ? 1 : format === "epa" ? 2 : 0);
  const head = columns.map(([label]) => `<th>${label}</th>`).join("");
  const body = rows.map((row) => `<tr><th scope="row"><strong>${calendarYear(row.season)}</strong><small>${html(row.school || "Unknown school")}</small></th><td>${number(row.games)}</td>${columns.map((column) => `<td>${cell(row, column)}</td>`).join("")}</tr>`).join("");
  return `<div class="rookie-table-scroll"><table class="rookie-season-table"><thead><tr><th>SEASON / SCHOOL</th><th>G</th>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function rookieCompPreview(comps, meta = {}) {
  const rows = Array.isArray(comps) ? comps.slice(0, 5) : [];
  const support = number(meta.eligible_rows);
  if (!rows.length) return `<div class="rookie-empty"><strong>No historical NFL comps available.</strong><span>The comparison pool needs same-position historical snapshots with a completed NFL outcome.</span></div>`;
  return `<div class="rookie-comp-note">Top ${rows.length} matches from ${support} completed same-position historical snapshots.</div><div class="rookie-comp-table"><div class="rookie-comp-head"><span>PLAYER / SCHOOL</span><span>MATCH</span><span>NFL Y1</span><span>3YR PPG</span></div>${rows.map((comp) => `<div class="rookie-comp-row"><div><strong>${html(comp.athlete_name || "Unknown player")}</strong><small>${html(comp.school || "Unknown school")} · ${numeric(comp.draft_round) ? `R${number(comp.draft_round)} · P${number(comp.draft_pick)}` : "linked entry"}</small></div><strong>${number(comp.similarity_distance, 2)}</strong><span>${number(comp.nfl_points_y1, 1)}</span><span class="accent">${number(comp.future_3yr_ppg, 1)}</span></div>`).join("")}</div>`;
}

function rookiePlaystyleBlock(sidecar, position) {
  if (!sidecar) return "";
  const prefix = String(position || "").toUpperCase() === "TE" ? "wr" : String(position || "").toLowerCase();
  const cluster = sidecar.cluster_profile || {};
  const label = sidecar[`${prefix}_cluster_label`] || cluster.cluster_label || `${position} style profile`;
  const description = cluster.cluster_description || "Style profile based on role, efficiency, explosiveness, and build.";
  const axes = prefix === "rb"
    ? [["RUSHING", sidecar.rb_style_rushing_score, "YPC · EPA · explosive rate"], ["RECEIVING", sidecar.rb_style_receiving_score, "role share · YPT · catch rate"], ["BUILD", sidecar.rb_style_build_score, "height · weight"]]
    : [["VERTICALITY", sidecar.wr_style_verticality_score, "YPR · YPT · explosive rate"], ["EFFICIENCY", sidecar.wr_style_efficiency_score, "EPA · catch rate"], ["BUILD", sidecar.wr_style_build_score, "height · weight"]];
  const axisMarkup = axes.map(([axis, raw, detail]) => `<div><span>${axis}</span><strong>${numeric(raw) === null ? "—" : `${number(raw, 0)}th`}</strong><small>${detail}</small></div>`).join("");
  return `<section class="rookie-section rookie-playstyle"><div class="rookie-section-heading"><div><span class="eyebrow">PLAYSTYLE</span><h3>${html(label)}</h3></div><span>${html(String(position || "").toUpperCase())} SIDECAR</span></div><p>${html(description)}</p><div class="rookie-style-axes">${axisMarkup}</div><small class="rookie-support-note">${number(sidecar[`${prefix}_cluster_support_n`])} historical matches · ${percent(sidecar[`${prefix}_cluster_membership_max`])} membership confidence</small></section>`;
}

function rookieModelInputs(payload) {
  const features = payload.features || {};
  const groups = [
    { title: "Efficiency", keys: ["final_pass_yards_per_attempt_adj", "final_rush_yards_per_carry_adj", "final_receiving_yards_per_target_adj", "final_pass_epa_per_attempt_adj", "final_rush_epa_per_carry_adj", "final_receiving_epa_per_target_adj"] },
    { title: "Role / environment", keys: ["final_target_share", "final_pass_attempt_share", "final_rush_role_share", "final_receive_role_share", "final_strength_coverage", "final_opponent_fpi_mean"] },
    { title: "Consistency / trajectory", keys: ["final_college_fp_game_median_adj", "final_college_fp_game_p75_adj", "final_college_fp_game_max_adj", "final_college_fp_game_cv_adj", "final_late_season_fp_change_adj", "height_in", "weight_lbs", "model_age_at_final"] },
  ];
  return groups.map((group) => {
    const cells = group.keys.filter((key) => Object.prototype.hasOwnProperty.call(features, key) && features[key] !== null).map((key) => `<div class="rookie-input-cell"><span>${html(statLabel(key))}</span><strong>${featureValue(key, features[key])}</strong></div>`).join("");
    return cells ? `<div class="rookie-input-group"><span class="eyebrow">${group.title}</span><div>${cells}</div></div>` : "";
  }).join("");
}

function renderRookieDossier(payload) {
  const profile = payload.profile || payload;
  const prospect = payload.prospect || {};
  const model = payload.model || {};
  const value = (key) => model[key] ?? prospect[key];
  const position = String(prospect.position || "—").toUpperCase();
  const name = prospect.athlete_name || "Player profile";
  const school = prospect.school || "Unknown school";
  const gradeValue = value("fantasy_grade_active");
  const rankValue = value("board_rank");
  const stage = value("snapshot_label") || prospect.snapshot_label || "Latest snapshot";
  const age = numeric(value("age_at_snapshot"));
  const profileHeadshot = playerHeadshot({ athlete_name: name, headshot_url: prospect.headshot_url, headshot_alt: prospect.headshot_alt || name }, "rookie-profile-headshot");
  const flags = [prospect.role_ood_flag ? "UNUSUAL ROLE" : "", prospect.profile_ood_flag ? "UNUSUAL PROFILE" : "", prospect.shallow_history_flag ? "LIMITED HISTORY" : ""].filter(Boolean);
  const signal = value("board_signal") || "Current evidence";
  const share = rollingShareMetric(prospect)[0];
  const context = `<div class="rookie-context-row"><span><b>STAGE</b>${html(stage)}</span><span><b>AGE</b>${age === null ? "Unavailable" : `${number(age, 1)}${value("date_of_birth") ? "" : " estimated"}`}</span><span><b>TEAM FPI</b>${number(value("team_fpi"), 1)}</span><span><b>RECRUITING</b>${number(value("recruiting_stars"), 1)} stars · #${number(value("recruiting_national_rank"))}</span><span><b>YARD SHARE</b>${percent(share)}</span></div>`;
  const comps = payload.historical_nfl_comps || profile.historical_nfl_comps || [];
  const compMeta = payload.historical_nfl_comp_meta || profile.historical_nfl_comp_meta || {};
  const sidecar = position === "WR" || position === "TE" ? payload.wr_sidecar : position === "RB" ? payload.rb_sidecar : null;
  const seasonRows = profile.college || [];
  const nflRows = profile.nfl || [];
  const nflSummary = nflRows.length ? `${nflRows.length} NFL seasons linked` : "No NFL production yet";
  const details = rookieModelInputs(payload);
  const flagsMarkup = flags.map((flag) => `<span>${html(flag)}</span>`).join("");
  const nflMarkup = nflRows.length ? `<section class="rookie-section rookie-nfl-history"><div class="rookie-section-heading"><div><span class="eyebrow">NFL HISTORY</span><h3>Linked production</h3></div><span>${html(nflSummary)}</span></div><div class="rookie-nfl-strip">${nflRows.map((row) => `<div><strong>${calendarYear(row.nfl_season)}</strong><span>${html(row.nfl_teams || "—")}</span><b>${number(row.fantasy_points_full_ppr, 1)} PPR</b></div>`).join("")}</div></section>` : "";
  $("#detail-content").innerHTML = `<div class="rookie-dossier"><header class="rookie-dossier-header"><div class="rookie-dossier-topline"><span>ROOKIE FILE</span><span>/</span><span>${html(position)}</span><span>/</span><span>${calendarYear(prospect.class_season)} CLASS</span><span>/</span><span>ROLLING SNAPSHOT</span></div><div class="rookie-dossier-identity"><div class="rookie-dossier-player">${profileHeadshot}<div><h2>${html(name)}</h2><p>${html(school)} · ${html(prospect.model_stage ? `year ${number(prospect.model_stage)}` : stage)}${age === null ? "" : ` · age ${number(age, 1)}`}</p></div></div><div class="rookie-dossier-rank"><span>ROOKIE RANK</span><strong>${rankValue ? `#${number(rankValue)}` : "—"}</strong><small>${grade(gradeValue)} grade · ${html(prospect.board_tier || "ungraded")}</small></div></div><div class="rookie-dossier-meta"><span>${number(prospect.college_seasons)} college seasons</span><span>${number(prospect.career_games || value("current_games"))} college games</span><span>${html(nflSummary)}</span></div></header><main class="rookie-dossier-main"><section class="rookie-section rookie-board-read"><div class="rookie-section-heading"><div><span class="eyebrow">BOARD READ</span><h3>${html(signal)}</h3></div><span>${html(stage)}</span></div><div class="rookie-read-grid"><div class="rookie-grade-block"><span>ROOKIE GRADE</span><strong>${grade(gradeValue)}</strong><small>/ 100</small></div><div class="rookie-read-copy"><p>${number(value("stage_observed_rows"))} historical snapshot rows · ${percent(value("confidence_factor"))} confidence</p><div class="rookie-flags"><span>${html(readableRole(value("role_archetype"), `${position} role`))}</span><span>${html(readableRole(value("profile_cluster"), "historical fit"))}</span>${flagsMarkup}</div></div><div class="rookie-read-path"><span>NFL PATH</span><strong>${percent(value("probability_hgb_hurdle_entry_3yr"))}</strong><small>entry probability</small></div></div>${context}</section><section class="rookie-section-grid"><section class="rookie-panel"><div class="rookie-section-heading"><div><span class="eyebrow">CURRENT SNAPSHOT</span><h3>Role and production</h3></div><span>POSITION ADJUSTED</span></div><div class="rookie-metric-list">${rookieRoleMetrics(prospect, model)}</div></section><section class="rookie-panel"><div class="rookie-section-heading"><div><span class="eyebrow">TRANSLATION</span><h3>Projected NFL outcome</h3></div><span>THREE-YEAR WINDOW</span></div><div class="rookie-projection-list">${rookieProjectionBlock(prospect, model)}</div></section></section>${rookiePlaystyleBlock(sidecar, position)}<section class="rookie-section"><div class="rookie-section-heading"><div><span class="eyebrow">COLLEGE LOG</span><h3>Season-by-season evidence</h3></div><span>${number(seasonRows.length)} SEASONS</span></div>${rookieSeasonTable(seasonRows, position)}</section><section class="rookie-section"><div class="rookie-section-heading"><div><span class="eyebrow">HISTORICAL COMPS</span><h3>Players with NFL outcomes</h3></div><span>${number(comps.length)} MATCHES</span></div>${rookieCompPreview(comps, compMeta)}</section>${nflMarkup}<details class="rookie-details"><summary>Model inputs and context</summary><div class="rookie-details-body">${details || `<p class="quiet-copy">No expanded model inputs are available.</p>`}</div></details></main><div class="profile-footnote">Rolling snapshot evidence is position- and stage-adjusted. Historical comps are descriptive, not player-to-player predictions.</div></div>`;
  initLazyHeadshots($("#detail-content"));
}

function renderProfile(payload, prospectMode = false) {
  if (prospectMode && !payload.historical) {
    renderRookieDossier(payload);
    return;
  }
  const profile = payload.profile || payload;
  const identity = profile.identity || {};
  const prospect = payload.prospect || {};
  const model = payload.model || {};
  const historicalMode = Boolean(payload.historical);
  const value = (key) => model[key] ?? prospect[key];
  const position = prospect.position || identity.position || "—";
  const name = prospect.athlete_name || identity.athlete_name || "Player profile";
  const school = prospect.school || identity.school || "Unknown school";
  const profileHeadshot = playerHeadshot({
    athlete_name: name,
    headshot_url: prospect.headshot_url || identity.headshot_url,
    headshot_alt: prospect.headshot_alt || identity.headshot_alt || name,
  }, "profile-headshot");
  const nflRows = profile.nfl || [];
  const collegeRows = profile.college || [];
  const career = profile.career || {};
  const profileDescriptor = historicalMode
    ? `${calendarYear(prospect.draft_year || Number(prospect.class_season) + 1)} draft class`
    : prospectMode
    ? `${calendarYear(prospect.class_season)} rookie outlook`
    : readableRole(identity.nfl_position, "college profile");
  const profileAge = prospectMode
    ? (numeric(value("age_at_snapshot")) === null ? "age unavailable" : `age ${number(value("age_at_snapshot"), 1)}${value("date_of_birth") ? "" : " estimated"}`)
    : "";
  const flags = [prospect.role_ood_flag ? "UNUSUAL ROLE" : "", prospect.profile_ood_flag ? "UNUSUAL PROFILE" : "", prospect.shallow_history_flag ? "LIMITED HISTORY" : "", prospect.draft_eligibility_source === "college_timeline" ? "ELIGIBILITY CONFIRMED" : ""].filter(Boolean);
  const featureGroups = [
    { title: "Adjusted efficiency", keys: ["final_pass_yards_per_attempt_adj", "final_rush_yards_per_carry_adj", "final_receiving_yards_per_target_adj", "final_pass_epa_per_attempt_adj", "final_rush_epa_per_carry_adj", "final_receiving_epa_per_target_adj"] },
    { title: "Role / environment", keys: ["final_target_share", "final_pass_attempt_share", "final_rush_role_share", "final_receive_role_share", "final_strength_coverage", "final_opponent_fpi_mean"] },
    { title: "Consistency / ceiling", keys: ["final_college_fp_game_median_adj", "final_college_fp_game_p75_adj", "final_college_fp_game_max_adj", "final_college_fp_game_cv_adj", "final_college_fp_positive_game_rate_adj", "final_college_fp_10_plus_game_rate_adj", "final_usage_10_plus_game_rate"] },
    { title: "Trajectory / physical", keys: ["peak_college_fp_full_ppr_per_game", "last_two_college_fp_full_ppr_per_game", "final_vs_peak_college_fp_per_game", "final_late_season_fp_change_adj", "height_in", "weight_lbs", "age_at_final"] },
    { title: "Age-adjusted trajectory", keys: ["model_age_at_final", "first_college_age_est", "peak_college_age_est", "early_college_fp_per_game", "college_fp_rate_slope", "age_adjusted_early_fp_rate", "age_adjusted_final_fp_rate", "age_adjusted_peak_fp_rate", "age_adjusted_last_two_fp_rate"] },
  ];
  const features = payload.features || {};
  const featureMarkup = featureGroups.map((group) => {
    const cells = group.keys.filter((key) => Object.prototype.hasOwnProperty.call(features, key) && features[key] !== null).map((key) => `<div class="feature-cell"><span>${html(statLabel(key))}</span><strong>${featureValue(key, features[key])}</strong></div>`).join("");
    return cells ? `<div class="feature-group"><span class="eyebrow">${group.title}</span><div class="feature-grid">${cells}</div></div>` : "";
  }).join("");
  const rolling = prospectMode && Boolean(historicalMode || prospect.is_snapshot_model || model.is_snapshot_model || payload.pipeline === "rolling");
  const rollingMarkup = rolling ? `${rollingSnapshotProfile(prospect, model)}${wrSidecarBlock(payload.wr_sidecar)}${rbSidecarBlock(payload.rb_sidecar)}` : "";
  const modelMarkup = prospectMode ? modelBlock(model, prospect) : "";
  const currentNfl = payload.historical_current_nfl || {};
  const currentNflMarkup = historicalMode ? historicalCurrentNflBlock(currentNfl, prospect) : "";
  const historicalComps = payload.historical_nfl_comps || profile.historical_nfl_comps || [];
  const historicalCompMeta = payload.historical_nfl_comp_meta || profile.historical_nfl_comp_meta || {};
  const compMarkup = prospectMode || historicalComps.length ? nflCompBlock(historicalComps, historicalCompMeta) : "";
  const historicalGrade = value("fantasy_grade_active") ?? prospect.historical_grade;
  const heroGrade = historicalMode
    ? `<div class="hero-grade"><span>HISTORICAL GRADE</span><strong>${grade(historicalGrade)}</strong><small>walk-forward board grade</small></div>`
    : prospectMode
    ? ""
    : `<div class="hero-grade"><span>LINKED NFL</span><strong>${nflRows.length}</strong><small>${nflRows.length === 1 ? "season" : "seasons"} in archive</small></div>`;
  const rankValue = historicalMode ? (value("board_rank") ? `#${number(value("board_rank"))}` : "—") : prospectMode ? (value("board_rank") ? `#${number(value("board_rank"))}` : "—") : "ARCHIVE";
  const rankNote = historicalMode ? "historical board rank" : prospectMode ? `${value("active_rank") ? `model #${number(value("active_rank"))}` : "not model-ranked"}` : `${number(career.college_seasons)} college seasons`;
  const profileFlags = flags.length ? `<div class="profile-flags">${flags.map((flag) => `<span>${html(flag)}</span>`).join("")}</div>` : "";
  const profileNavLinks = [
    rolling ? ["Overview", "profile-snapshot"] : null,
    modelMarkup ? ["Outlook", "profile-model"] : null,
    payload.wr_sidecar ? ["WR profile", "profile-wr"] : null,
    payload.rb_sidecar ? ["RB profile", "profile-rb"] : null,
    ["College", "profile-production"],
    compMarkup ? ["NFL comps", "profile-comps"] : null,
    ["Timeline", "profile-timeline"],
    historicalMode ? ["Current NFL", "profile-current-nfl"] : null,
    ["NFL", "profile-nfl"],
  ].filter(Boolean).map(([label, id]) => `<a href="#${id}">${label}</a>`).join("");
  const profileClassLabel = historicalMode ? `${calendarYear(prospect.draft_year || Number(prospect.class_season) + 1)} DRAFT` : prospectMode ? `${calendarYear(prospect.class_season)} CLASS` : "HISTORICAL";
  const profileSource = historicalMode ? "WALK-FORWARD HISTORICAL" : rolling ? "ROOKIE BOARD MODEL" : prospectMode ? html(modelLabel(value("primary_board_model"))) : "COLLEGE ARCHIVE";
  const nflMeta = historicalMode && currentNfl.nfl_current_available
    ? `${calendarYear(currentNfl.nfl_current_season)} NFL through W${number(currentNfl.nfl_current_last_observed_week || currentNfl.nfl_current_latest_week)}`
    : nflRows.length ? `${nflRows.length} NFL seasons linked` : historicalMode ? "NFL Y1 not available yet" : "No NFL production in record";
  $("#detail-content").innerHTML = `<div class="profile-sheet"><header class="profile-hero"><div class="profile-hero-top"><div class="profile-topline"><span>PLAYER FILE</span><span>/</span><span>${html(position)}</span><span>/</span><span>${profileClassLabel}</span></div><span class="profile-source">${profileSource}</span></div><div class="profile-title-row"><div class="profile-identity">${profileHeadshot}<div><h2>${html(name)}</h2><p>${html(school)} · ${html(profileDescriptor)}${profileAge ? ` · ${html(profileAge)}` : ""}</p></div></div><div class="profile-hero-scores">${heroGrade}<div class="profile-rank-block"><span>BOARD RANK</span><strong>${rankValue}</strong><small>${rankNote}</small></div></div></div><div class="profile-meta"><span>${prospectMode ? `${number(prospect.college_seasons)} college seasons` : `${number(career.college_seasons)} college seasons`}</span><span>${number(career.games)} college games</span><span>${nflMeta}</span></div>${profileFlags}</header><nav class="profile-nav" aria-label="Profile sections"><span>JUMP TO</span>${profileNavLinks}</nav><main class="profile-body">
    ${rollingMarkup}
    ${modelMarkup}
    <section id="profile-production" class="profile-section production-section"><div class="profile-section-head"><div><span class="eyebrow">COLLEGE SIGNAL</span><h3>Production profile</h3></div><span class="profile-section-tag">CONTEXT ADJUSTED</span></div>${featureMarkup || `<p class="quiet-copy">No current model feature payload is available.</p>`}</section>
    ${compMarkup}
    <section id="profile-timeline" class="profile-section"><div class="profile-section-head"><div><span class="eyebrow">COLLEGE TIMELINE</span><h3>Season-by-season stats</h3></div><span class="profile-section-tag">${collegeRows.length} SEASONS</span></div><div class="season-stat-table-wrap"><table class="season-stat-table"><thead><tr><th>SEASON / SCHOOL</th><th>G</th><th>POSITION YARD SHARE</th><th colspan="6">PASSING</th><th colspan="5">RUSHING</th><th colspan="5">RECEIVING</th></tr><tr><th></th><th></th><th></th><th>ATT</th><th>YDS</th><th>TD</th><th>INT</th><th>Y/A · ADJ</th><th>EPA / ATT</th><th>ATT</th><th>YDS</th><th>TD</th><th>Y/C · ADJ</th><th>EPA / C</th><th>TGT</th><th>REC</th><th>YDS</th><th>TD</th><th>Y/T · ADJ</th><th>EPA / TGT</th></tr></thead><tbody>${collegeRows.map((row) => collegeRow(row, position)).join("")}</tbody></table></div></section>
    ${currentNflMarkup}
    <section id="profile-nfl" class="profile-section"><div class="profile-section-head"><div><span class="eyebrow">NFL OUTLOOK</span><h3>Fantasy production</h3></div><span class="profile-section-tag">NON · HALF · FULL PPR</span></div>${nflRows.length ? `<div class="sparkline">${(() => { const values = nflRows.map((row) => Number(row.fantasy_points_full_ppr) || 0); const max = Math.max(...values, 1); return nflRows.map((row, index) => `<div class="spark-col"><i style="height:${Math.max(4, values[index] / max * 100)}%"></i><span>${String(row.nfl_season).slice(-2)}</span></div>`).join(""); })()}</div><div class="chart-legend"><span>Full PPR by season</span><span>${number(career.fantasy_points_full_ppr, 1)} career PPR</span></div><div class="nfl-table"><div class="nfl-head"><span>SEASON / TEAM</span><span>GAMES</span><span>NON</span><span>HALF</span><span>FULL</span></div>${nflRows.map(nflRow).join("")}</div>` : `<div class="no-nfl"><strong>${historicalMode && currentNfl.nfl_current_available ? "NFL Y1 outcome not finalized yet." : historicalMode && Number(prospect.draft_year || Number(prospect.class_season) + 1) >= Number(currentNfl.nfl_current_season || 0) ? "NFL Y1 not available yet." : "No NFL production in record."}</strong><p>${historicalMode && currentNfl.nfl_current_available ? "Live current-season production is shown in the section above; the finalized rookie outcome will populate after the season closes." : historicalMode && Number(prospect.draft_year || Number(prospect.class_season) + 1) >= Number(currentNfl.nfl_current_season || 0) ? "This player belongs to the current draft class; NFL production will populate after the player enters the league." : "This profile is college-only in the current outcome window. That is a data state, not a career judgment."}</p></div>`}</section>
    <section id="profile-nfl" class="profile-section"><div class="profile-section-head"><div><span class="eyebrow">NFL OUTLOOK</span><h3>Fantasy production</h3></div><span class="profile-section-tag">NON · HALF · FULL PPR</span></div>${nflRows.length ? `<div class="sparkline">${(() => { const values = nflRows.map((row) => Number(row.fantasy_points_full_ppr) || 0); const max = Math.max(...values, 1); return nflRows.map((row, index) => `<div class="spark-col"><i style="height:${Math.max(4, values[index] / max * 100)}%"></i><span>${String(row.nfl_season).slice(-2)}</span></div>`).join(""); })()}</div><div class="chart-legend"><span>Full PPR by season</span><span>${number(career.fantasy_points_full_ppr, 1)} career PPR</span></div><div class="nfl-table"><div class="nfl-head"><span>SEASON / TEAM</span><span>GAMES</span><span>NON</span><span>HALF</span><span>FULL</span></div>${nflRows.map(nflRow).join("")}</div>` : `<div class="no-nfl"><strong>No NFL production in record.</strong><p>This profile is college-only in the current outcome window. That is a data state, not a career judgment.</p></div>`}</section>
    </main><div class="profile-footnote">College and NFL history are shown from the linked player record.</div></div>`;
}

async function openProfile(playerId, prospectSeason = null, modelMode = null) {
  $("#detail-overlay").classList.remove("hidden");
  $("#detail-overlay").setAttribute("aria-hidden", "false");
  $("#detail-content").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Building profile…</span></div>`;
  document.body.classList.add("drawer-open");
  try {
    const modelQuery = prospectSeason ? `?model=${encodeURIComponent(modelMode || state.prospectModel)}&pipeline=${encodeURIComponent(state.prospectPipeline)}&snapshot_stage=${encodeURIComponent(state.prospectSnapshotStage)}` : "";
    const payload = prospectSeason ? await request(`/api/prospect/${encodeURIComponent(prospectSeason)}/${encodeURIComponent(playerId)}${modelQuery}`) : await request(`/api/profile/${encodeURIComponent(playerId)}`);
    renderProfile(payload, Boolean(prospectSeason));
  } catch (error) {
    $("#detail-content").innerHTML = `<div class="error-state"><strong>Profile unavailable.</strong><span>${html(error.message)}</span></div>`;
  }
}

const weeklyChartMetricDefinitions = {
  ppr: { label: "Full PPR", key: "ppr", format: (value) => number(value, 1), unit: "PPR" },
  attempts: { label: "Pass attempts", key: "attempts", format: (value) => number(value), unit: "ATT" },
  pass_attempt_share: { label: "Pass attempt share", key: "pass_attempt_share", format: (value) => percent(value), unit: "%" },
  passing_yards: { label: "Passing yards", key: "passing_yards", format: (value) => number(value), unit: "PASS YDS" },
  passing_tds: { label: "Passing TDs", key: "passing_tds", format: (value) => number(value), unit: "PASS TD" },
  passing_interceptions: { label: "Interceptions", key: "passing_interceptions", format: (value) => number(value), unit: "INT" },
  completion_rate: { label: "Completion rate", key: "completion_rate", format: (value) => percent(value), unit: "%" },
  yards_per_attempt: { label: "Yards / attempt", key: "yards_per_attempt", format: (value) => number(value, 1), unit: "Y/A" },
  passing_epa_per_attempt: { label: "EPA / attempt", key: "passing_epa_per_attempt", format: (value) => signedValue(value, 2), unit: "EPA / ATT" },
  passing_cpoe: { label: "CPOE", key: "passing_cpoe", format: (value) => signedValue(value, 1), unit: "CPOE" },
  sack_rate: { label: "Sack rate", key: "sack_rate", format: (value) => percent(value), unit: "%" },
  rushing_yards: { label: "Rushing yards", key: "rushing_yards", format: (value) => number(value), unit: "RUSH YDS" },
  rushing_tds: { label: "Rushing TDs", key: "rushing_tds", format: (value) => number(value), unit: "RUSH TD" },
  carries: { label: "Carries", key: "carries", format: (value) => number(value), unit: "CAR" },
  carry_share: { label: "Carry share", key: "carry_share", format: (value) => percent(value), unit: "%" },
  opportunity_share: { label: "Opportunity share", key: "opportunity_share", format: (value) => percent(value), unit: "%" },
  touches: { label: "Touches", key: "touches", format: (value) => number(value), unit: "TOUCH" },
  targets: { label: "Targets", key: "targets", format: (value) => number(value), unit: "TGT" },
  target_share: { label: "Target share", key: "target_share", format: (value) => percent(value), unit: "%" },
  yards_per_carry: { label: "Yards / carry", key: "yards_per_carry", format: (value) => number(value, 1), unit: "Y/C" },
  rushing_epa_per_carry: { label: "EPA / carry", key: "rushing_epa_per_carry", format: (value) => signedValue(value, 2), unit: "EPA / CAR" },
  explosive_run_rate: { label: "Explosive run rate", key: "explosive_run_rate", format: (value) => percent(value), unit: "%" },
  receiving_yards: { label: "Receiving yards", key: "receiving_yards", format: (value) => number(value), unit: "REC YDS" },
  receiving_yards_per_target: { label: "Yards / target", key: "receiving_yards_per_target", format: (value) => number(value, 1), unit: "Y/TGT" },
  role_volume: { label: "Role volume", key: "role_volume", format: (value) => number(value, 1), unit: "ROLE / W" },
};

const weeklyChartMetricSets = {
  QB: ["ppr", "attempts", "pass_attempt_share", "passing_yards", "passing_tds", "passing_interceptions", "completion_rate", "yards_per_attempt", "passing_epa_per_attempt", "passing_cpoe", "sack_rate", "rushing_yards"],
  RB: ["ppr", "carries", "carry_share", "opportunity_share", "touches", "targets", "target_share", "rushing_yards", "rushing_tds", "yards_per_carry", "rushing_epa_per_carry", "explosive_run_rate"],
  WR: ["ppr", "targets", "target_share", "receiving_yards", "receiving_yards_per_target", "rushing_yards", "role_volume"],
  TE: ["ppr", "targets", "target_share", "receiving_yards", "receiving_yards_per_target", "rushing_yards", "role_volume"],
};
const weeklySignedMetricKeys = new Set(["passing_epa_per_attempt", "passing_cpoe", "rushing_epa_per_carry"]);

function weeklyChartMetricsForPosition(position) {
  const keys = weeklyChartMetricSets[String(position || "").toUpperCase()] || weeklyChartMetricSets.WR;
  return keys.map((key) => [key, weeklyChartMetricDefinitions[key]]).filter(([, metric]) => metric);
}

function weeklyChartNiceMax(maxValue, metricKey) {
  const percentMetrics = new Set(["pass_attempt_share", "completion_rate", "carry_share", "opportunity_share", "target_share", "sack_rate", "explosive_run_rate"]);
  const baseMax = percentMetrics.has(metricKey) ? Math.max(Number(maxValue) || 0, 0.1) : Math.max(Number(maxValue) || 0, 1);
  const rawStep = baseMax / 5;
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const normalized = rawStep / magnitude;
  const step = (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10) * magnitude;
  return step * 5;
}

function weeklyChartScale(weeks, metricKey) {
  const values = weeks.map((row) => numeric(row[weeklyChartMetricDefinitions[metricKey]?.key || metricKey]) || 0);
  if (!weeklySignedMetricKeys.has(metricKey)) return { min: 0, max: weeklyChartNiceMax(Math.max(...values, 0), metricKey) };
  const rawMin = Math.min(...values, 0);
  const rawMax = Math.max(...values, 0);
  const rawStep = Math.max(rawMax - rawMin, 1) / 5;
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const normalized = rawStep / magnitude;
  const step = (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10) * magnitude;
  return { min: Math.floor(rawMin / step) * step, max: Math.ceil(rawMax / step) * step || step };
}

function weeklyChartSvg(weeks, metricKey) {
  const metric = weeklyChartMetricDefinitions[metricKey] || weeklyChartMetricDefinitions.ppr;
  const width = 820;
  const height = 260;
  const left = 52;
  const right = 16;
  const top = 14;
  const bottom = 34;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const values = weeks.map((row) => numeric(row[metric.key]) || 0);
  const scale = weeklyChartScale(weeks, metricKey);
  const x = (index) => weeks.length <= 1 ? left + plotWidth / 2 : left + (index / (weeks.length - 1)) * plotWidth;
  const y = (value) => top + plotHeight - ((value - scale.min) / (scale.max - scale.min)) * plotHeight;
  const ticks = Array.from({ length: 6 }, (_, index) => scale.min + (scale.max - scale.min) * (index / 5));
  const grid = ticks.map((tick) => {
    const yPosition = y(tick).toFixed(2);
    return `<line class="weekly-chart-grid" x1="${left}" y1="${yPosition}" x2="${width - right}" y2="${yPosition}"></line><text class="weekly-chart-axis-label" x="${left - 8}" y="${Number(yPosition) + 3}" text-anchor="end">${html(metric.format(tick))}</text>`;
  }).join("");
  const step = Math.max(1, Math.ceil(weeks.length / 8));
  const labels = weeks.map((row, index) => ({ row, index })).filter(({ index }) => index % step === 0 || index === weeks.length - 1).map(({ row, index }) => `<text class="weekly-chart-x-label" x="${x(index).toFixed(2)}" y="${height - 10}">W${number(row.week)}</text>`).join("");
  const path = weeks.map((row, index) => `${index ? "L" : "M"}${x(index).toFixed(2)},${y(numeric(row[metric.key]) || 0).toFixed(2)}`).join(" ");
  const points = weeks.map((row, index) => {
    const value = numeric(row[metric.key]) || 0;
    const missed = row.is_observed === false;
    return `<circle class="weekly-chart-point${missed ? " is-missed" : ""}" cx="${x(index).toFixed(2)}" cy="${y(value).toFixed(2)}" r="${missed ? 3 : 4}"><title>Week ${number(row.week)} · ${html(metric.format(value))}${missed ? " · missed week" : ""}</title></circle>`;
  }).join("");
  return `<div class="weekly-chart-svg-wrap"><svg class="weekly-chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${html(metric.label)} by calendar week"><line class="weekly-chart-axis" x1="${left}" y1="${top}" x2="${left}" y2="${height - bottom}"></line><line class="weekly-chart-axis" x1="${left}" y1="${height - bottom}" x2="${width - right}" y2="${height - bottom}"></line>${grid}<path class="weekly-chart-line" d="${path}"></path>${points}${labels}</svg></div>`;
}

function weeklyChartMarkup(weeks, position, metricKey = "ppr") {
  const metrics = weeklyChartMetricsForPosition(position);
  const activeMetric = metrics.some(([key]) => key === metricKey) ? metricKey : metrics[0]?.[0] || "ppr";
  const buttons = metrics.map(([key, metric]) => `<button type="button" class="${key === activeMetric ? "active" : ""}" data-weekly-metric="${key}" aria-pressed="${key === activeMetric}">${html(metric.label)}</button>`).join("");
  return `<div class="weekly-chart" id="weekly-line-chart"><div class="weekly-chart-controls" role="tablist" aria-label="Weekly chart metric">${buttons}</div>${weeklyChartSvg(weeks, activeMetric)}<div class="weekly-chart-legend"><span>Calendar weeks · missed weeks = 0</span><span>${html((weeklyChartMetricDefinitions[activeMetric] || weeklyChartMetricDefinitions.ppr).unit)} · actual y axis</span></div></div>`;
}

function bindWeeklyChart(weeks) {
  const chart = $("#weekly-line-chart");
  if (!chart) return;
  chart.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-weekly-metric]");
    if (!button) return;
    const metricKey = button.dataset.weeklyMetric;
    if (!weeklyChartMetricDefinitions[metricKey]) return;
    chart.querySelectorAll("button[data-weekly-metric]").forEach((item) => {
      const active = item === button;
      item.classList.toggle("active", active);
      item.setAttribute("aria-pressed", String(active));
    });
    const svgWrap = chart.querySelector(".weekly-chart-svg-wrap");
    if (svgWrap) svgWrap.outerHTML = weeklyChartSvg(weeks, metricKey);
    const legend = chart.querySelector(".weekly-chart-legend span:last-child");
    if (legend) legend.textContent = `${weeklyChartMetricDefinitions[metricKey].unit} · actual y axis`;
  });
}

function shareCardMetricValue(metric, row) {
  return numeric(row?.[metric.key]) || 0;
}

function shareCardSvgLegacy(weeks, player, trend, metricKey) {
  const metric = weeklyChartMetricDefinitions[metricKey] || weeklyChartMetricDefinitions.ppr;
  const width = 1200;
  const height = 675;
  const scale = weeklyChartScale(weeks, metricKey);
  const chart = { left: 520, top: 174, width: 615, height: 246 };
  const x = (index) => weeks.length <= 1 ? chart.left + chart.width / 2 : chart.left + (index / (weeks.length - 1)) * chart.width;
  const y = (value) => chart.top + chart.height - ((value - scale.min) / (scale.max - scale.min)) * chart.height;
  const tickMarkup = Array.from({ length: 5 }, (_, index) => {
    const tick = scale.min + (scale.max - scale.min) * index / 4;
    const yPosition = y(tick).toFixed(2);
    return `<line x1="${chart.left}" y1="${yPosition}" x2="${chart.left + chart.width}" y2="${yPosition}" stroke="#303830" stroke-width="1"/><text x="${chart.left - 14}" y="${Number(yPosition) + 4}" fill="#9fa79c" font-family="monospace" font-size="14" text-anchor="end">${html(metric.format(tick))}</text>`;
  }).join("");
  const labelStep = Math.max(1, Math.ceil(weeks.length / 8));
  const labels = weeks.map((row, index) => ({ row, index })).filter(({ index }) => index % labelStep === 0 || index === weeks.length - 1).map(({ row, index }) => `<text x="${x(index).toFixed(2)}" y="${chart.top + chart.height + 31}" fill="#9fa79c" font-family="monospace" font-size="14" text-anchor="middle">W${number(row.week)}</text>`).join("");
  const path = weeks.map((row, index) => `${index ? "L" : "M"}${x(index).toFixed(2)},${y(shareCardMetricValue(metric, row)).toFixed(2)}`).join(" ");
  const points = weeks.map((row, index) => `<circle cx="${x(index).toFixed(2)}" cy="${y(shareCardMetricValue(metric, row)).toFixed(2)}" r="${row.is_observed === false ? 4 : 5}" fill="${row.is_observed === false ? "#303830" : "#111310"}" stroke="${row.is_observed === false ? "#70796e" : "#c5d53d"}" stroke-width="2"/>`).join("");
  const lastWeek = weeks[weeks.length - 1] || {};
  const recent = numeric(player.trend_ppr_avg ?? trend.last4_ppr_avg);
  const seasonPpr = numeric(trend.season_ppr);
  const rank = numeric(player.dynasty_rank);
  const name = player.athlete_name || trend.athlete_name || "Player";
  const team = player.team || trend.team || player.team_name || player.school || "—";
  const position = player.position || trend.position || "—";
  const headshot = resolvedHeadshotUrl(player);
  const initials = playerInitials(name);
  const headshotMarkup = headshot
    ? `<image href="${html(headshot)}" x="58" y="128" width="214" height="252" preserveAspectRatio="xMidYMid slice" filter="url(#dillo-photo)" opacity="0.92"/>`
    : `<text x="165" y="270" fill="#c5d53d" font-family="monospace" font-size="52" text-anchor="middle">${html(initials)}</text>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${html(name)} ${html(metric.label)} weekly graph"><defs><filter id="dillo-photo" color-interpolation-filters="sRGB"><feColorMatrix type="saturate" values="0"/><feComponentTransfer><feFuncR type="linear" slope="1.08" intercept="-0.03"/><feFuncG type="linear" slope="1.08" intercept="-0.03"/><feFuncB type="linear" slope="1.08" intercept="-0.03"/></feComponentTransfer></filter></defs><rect width="${width}" height="${height}" fill="#111310"/><rect x="28" y="28" width="${width - 56}" height="${height - 56}" fill="none" stroke="#3c463b"/><path d="M28 92H1172M28 510H1172" stroke="#3c463b"/><text x="58" y="67" fill="#c5d53d" font-family="monospace" font-size="15" letter-spacing="2">DILLO DYNASTY / WEEKLY CUT</text><text x="1142" y="67" fill="#9fa79c" font-family="monospace" font-size="15" text-anchor="end" letter-spacing="1">${calendarYear(trend.season || player.current_season)} · WEEK ${number(trend.latest_week)}</text><rect x="58" y="128" width="214" height="252" fill="#252b25" stroke="#687365"/>${headshotMarkup}<text x="58" y="426" fill="#c5d53d" font-family="monospace" font-size="14" letter-spacing="2">${html(position)} / DYNASTY #${rank === null ? "—" : number(rank)}</text><text x="58" y="468" fill="#f3f3ee" font-family="sans-serif" font-size="33" font-weight="700">${html(name)}</text><text x="58" y="496" fill="#aeb6aa" font-family="monospace" font-size="15">${html(team)}</text><rect x="470" y="128" width="690" height="326" fill="#171b17" stroke="#3c463b"/><text x="510" y="160" fill="#9fa79c" font-family="monospace" font-size="13" letter-spacing="2">${html(metric.label.toUpperCase())}</text><text x="1140" y="162" fill="#c5d53d" font-family="monospace" font-size="22" text-anchor="end">${html(metric.format(shareCardMetricValue(metric, lastWeek)))}</text>${tickMarkup}<line x1="${chart.left}" y1="${chart.top}" x2="${chart.left}" y2="${chart.top + chart.height}" stroke="#687365"/><line x1="${chart.left}" y1="${chart.top + chart.height}" x2="${chart.left + chart.width}" y2="${chart.top + chart.height}" stroke="#687365"/><path d="${path}" fill="none" stroke="#c5d53d" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>${points}${labels}<text x="58" y="560" fill="#9fa79c" font-family="monospace" font-size="13" letter-spacing="1">LAST ${number(player.trend_window || 4)} WEEKS</text><text x="58" y="600" fill="#f3f3ee" font-family="monospace" font-size="24">${recent === null ? "—" : number(recent, 1)} <tspan fill="#9fa79c" font-size="14">PPR / WEEK</tspan></text><text x="450" y="560" fill="#9fa79c" font-family="monospace" font-size="13" letter-spacing="1">SEASON PPR</text><text x="450" y="600" fill="#f3f3ee" font-family="monospace" font-size="24">${seasonPpr === null ? "—" : number(seasonPpr, 1)}</text><text x="735" y="560" fill="#9fa79c" font-family="monospace" font-size="13" letter-spacing="1">WEEK ${number(lastWeek.week)}</text><text x="735" y="600" fill="#f3f3ee" font-family="monospace" font-size="24">${html(metric.format(shareCardMetricValue(metric, lastWeek)))}</text><text x="1140" y="600" fill="#9fa79c" font-family="monospace" font-size="13" text-anchor="end">DILLO DYNASTY / RESEARCH DESK</text></svg>`;
}

function shareCardSvgResearchPlate(weeks, player, trend, metricKey) {
  const metric = weeklyChartMetricDefinitions[metricKey] || weeklyChartMetricDefinitions.ppr;
  const width = 1200;
  const height = 675;
  const chart = { left: 438, top: 180, width: 650, height: 214 };
  const scale = weeklyChartScale(weeks, metricKey);
  const x = (index) => weeks.length <= 1 ? chart.left + chart.width / 2 : chart.left + (index / (weeks.length - 1)) * chart.width;
  const y = (value) => chart.top + chart.height - ((value - scale.min) / (scale.max - scale.min)) * chart.height;
  const ticks = Array.from({ length: 5 }, (_, index) => scale.min + (scale.max - scale.min) * index / 4);
  const gridMarkup = ticks.map((tick) => {
    const yPosition = y(tick).toFixed(2);
    return `<line x1="${chart.left}" y1="${yPosition}" x2="${chart.left + chart.width}" y2="${yPosition}" stroke="#d4d7cf" stroke-width="1"/><text x="${chart.left - 12}" y="${Number(yPosition) + 4}" fill="#626760" font-family="monospace" font-size="13" text-anchor="end">${html(metric.format(tick))}</text>`;
  }).join("");
  const labelStep = Math.max(1, Math.ceil(weeks.length / 8));
  const labels = weeks.map((row, index) => ({ row, index })).filter(({ index }) => index % labelStep === 0 || index === weeks.length - 1).map(({ row, index }) => `<text x="${x(index).toFixed(2)}" y="${chart.top + chart.height + 28}" fill="#626760" font-family="monospace" font-size="13" text-anchor="middle">W${number(row.week)}</text>`).join("");
  const path = weeks.map((row, index) => `${index ? "L" : "M"}${x(index).toFixed(2)},${y(shareCardMetricValue(metric, row)).toFixed(2)}`).join(" ");
  const points = weeks.map((row, index) => `<circle cx="${x(index).toFixed(2)}" cy="${y(shareCardMetricValue(metric, row)).toFixed(2)}" r="${row.is_observed === false ? 3 : 4}" fill="${row.is_observed === false ? "#d4d7cf" : "#f7f7f2"}" stroke="${row.is_observed === false ? "#91968e" : "#69751d"}" stroke-width="2"/>`).join("");
  const lastWeek = weeks[weeks.length - 1] || {};
  const recent = numeric(player.trend_ppr_avg ?? trend.last4_ppr_avg);
  const seasonPpr = numeric(trend.season_ppr);
  const rank = numeric(player.dynasty_rank);
  const name = player.athlete_name || trend.athlete_name || "Player";
  const team = player.team || trend.team || player.team_name || player.school || "—";
  const position = player.position || trend.position || "—";
  const headshot = resolvedHeadshotUrl(player);
  const brandMark = typeof window !== "undefined" && window.location?.href
    ? new URL("./assets/dillo-armadillo.png", window.location.href).href
    : "./assets/dillo-armadillo.png";
  const headshotMarkup = headshot
    ? `<image href="${html(headshot)}" x="72" y="126" width="204" height="252" preserveAspectRatio="xMidYMid slice"/>`
    : `<text x="174" y="270" fill="#69751d" font-family="monospace" font-size="48" text-anchor="middle">${html(playerInitials(name))}</text>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${html(name)} ${html(metric.label)} weekly graph"><rect width="${width}" height="${height}" fill="#efefe9"/><rect x="32" y="32" width="1136" height="611" fill="none" stroke="#111310" stroke-width="2"/><rect x="32" y="32" width="8" height="611" fill="#69751d"/><image href="${html(brandMark)}" x="64" y="46" width="36" height="36" preserveAspectRatio="xMidYMid meet" style="mix-blend-mode:multiply"/><text x="112" y="72" fill="#111310" font-family="monospace" font-size="15" font-weight="700" letter-spacing="2">DILLO DYNASTY</text><text x="292" y="72" fill="#626760" font-family="monospace" font-size="15" letter-spacing="1">/ RESEARCH DESK / WEEKLY DATA</text><text x="1136" y="72" fill="#626760" font-family="monospace" font-size="14" text-anchor="end">${calendarYear(trend.season || player.current_season)} / THROUGH WEEK ${number(trend.latest_week)}</text><line x1="64" y1="94" x2="1136" y2="94" stroke="#aeb3aa"/><rect x="64" y="126" width="212" height="252" fill="#d9ddd0" stroke="#111310"/><rect x="64" y="126" width="8" height="252" fill="#69751d"/>${headshotMarkup}<rect x="64" y="398" width="54" height="4" fill="#9a4526"/><text x="64" y="414" fill="#69751d" font-family="monospace" font-size="14" font-weight="700" letter-spacing="1">${html(position)} / DYNASTY #${rank === null ? "—" : number(rank)}</text><text x="64" y="454" fill="#111310" font-family="sans-serif" font-size="32" font-weight="700">${html(name)}</text><text x="64" y="480" fill="#626760" font-family="monospace" font-size="15">${html(team)}</text><line x1="374" y1="126" x2="1136" y2="126" stroke="#111310" stroke-width="2"/><text x="374" y="158" fill="#626760" font-family="monospace" font-size="13" letter-spacing="1">${html(metric.label.toUpperCase())} / CALENDAR WEEK</text><text x="1136" y="158" fill="#69751d" font-family="monospace" font-size="22" font-weight="700" text-anchor="end">${html(metric.format(shareCardMetricValue(metric, lastWeek)))}</text>${gridMarkup}<line x1="${chart.left}" y1="${chart.top}" x2="${chart.left}" y2="${chart.top + chart.height}" stroke="#626760"/><line x1="${chart.left}" y1="${chart.top + chart.height}" x2="${chart.left + chart.width}" y2="${chart.top + chart.height}" stroke="#626760"/><path d="${path}" fill="none" stroke="#69751d" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>${points}${labels}<line x1="64" y1="526" x2="1136" y2="526" stroke="#aeb3aa"/><text x="64" y="562" fill="#626760" font-family="monospace" font-size="12" letter-spacing="1">RECENT PPR / WEEK</text><text x="64" y="598" fill="#111310" font-family="monospace" font-size="24" font-weight="700">${recent === null ? "—" : number(recent, 1)}</text><text x="350" y="562" fill="#626760" font-family="monospace" font-size="12" letter-spacing="1">SEASON PPR</text><text x="350" y="598" fill="#111310" font-family="monospace" font-size="24" font-weight="700">${seasonPpr === null ? "—" : number(seasonPpr, 1)}</text><text x="636" y="562" fill="#626760" font-family="monospace" font-size="12" letter-spacing="1">LATEST WEEK</text><text x="636" y="598" fill="#111310" font-family="monospace" font-size="24" font-weight="700">${html(metric.format(shareCardMetricValue(metric, lastWeek)))}</text><text x="1136" y="598" fill="#626760" font-family="monospace" font-size="12" text-anchor="end">MISSED WEEKS = 0 · DILLO DYNASTY</text></svg>`;
}

function shareCardSvgPoster(weeks, player, trend, metricKey) {
  const metric = weeklyChartMetricDefinitions[metricKey] || weeklyChartMetricDefinitions.ppr;
  const width = 1200;
  const height = 675;
  const chart = { left: 430, top: 228, width: 670, height: 190 };
  const scale = weeklyChartScale(weeks, metricKey);
  const x = (index) => weeks.length <= 1 ? chart.left + chart.width / 2 : chart.left + (index / (weeks.length - 1)) * chart.width;
  const y = (value) => chart.top + chart.height - ((value - scale.min) / (scale.max - scale.min)) * chart.height;
  const ticks = Array.from({ length: 5 }, (_, index) => scale.min + (scale.max - scale.min) * index / 4);
  const gridMarkup = ticks.map((tick) => {
    const yPosition = y(tick).toFixed(2);
    return `<line x1="${chart.left}" y1="${yPosition}" x2="${chart.left + chart.width}" y2="${yPosition}" stroke="#dbcdb6" stroke-width="1"/><text x="${chart.left - 12}" y="${Number(yPosition) + 4}" fill="#665b4e" font-family="monospace" font-size="12" text-anchor="end">${html(metric.format(tick))}</text>`;
  }).join("");
  const labelStep = Math.max(1, Math.ceil(weeks.length / 8));
  const labels = weeks.map((row, index) => ({ row, index })).filter(({ index }) => index % labelStep === 0 || index === weeks.length - 1).map(({ row, index }) => `<text x="${x(index).toFixed(2)}" y="${chart.top + chart.height + 27}" fill="#665b4e" font-family="monospace" font-size="12" text-anchor="middle">W${number(row.week)}</text>`).join("");
  const path = weeks.map((row, index) => `${index ? "L" : "M"}${x(index).toFixed(2)},${y(shareCardMetricValue(metric, row)).toFixed(2)}`).join(" ");
  const points = weeks.map((row, index) => `<circle cx="${x(index).toFixed(2)}" cy="${y(shareCardMetricValue(metric, row)).toFixed(2)}" r="${row.is_observed === false ? 3 : 4}" fill="${row.is_observed === false ? "#dbcdb6" : "#f7edda"}" stroke="${row.is_observed === false ? "#9a8d7c" : "#c45a2b"}" stroke-width="2"/>`).join("");
  const lastWeek = weeks[weeks.length - 1] || {};
  const recent = numeric(player.trend_ppr_avg ?? trend.last4_ppr_avg);
  const seasonPpr = numeric(trend.season_ppr);
  const rank = numeric(player.dynasty_rank);
  const name = player.athlete_name || trend.athlete_name || "Player";
  const team = player.team || trend.team || player.team_name || player.school || "—";
  const position = player.position || trend.position || "—";
  const headshot = resolvedHeadshotUrl(player);
  const brandMark = typeof window !== "undefined" && window.location?.href
    ? new URL("./assets/dillo-armadillo.png", window.location.href).href
    : "./assets/dillo-armadillo.png";
  const nameSize = String(name).length > 18 ? 31 : 39;
  const headshotMarkup = headshot
    ? `<image href="${html(headshot)}" x="70" y="120" width="218" height="270" preserveAspectRatio="xMidYMid slice" clip-path="url(#photo-window)"/>`
    : `<text x="179" y="275" fill="#d6a83e" font-family="monospace" font-size="48" text-anchor="middle">${html(playerInitials(name))}</text>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${html(name)} ${html(metric.label)} weekly graph"><defs><clipPath id="photo-window"><rect x="70" y="120" width="218" height="270"/></clipPath></defs><rect width="${width}" height="${height}" fill="#f1e6d2"/><rect width="348" height="${height}" fill="#241913"/><rect x="348" width="852" height="134" fill="#a34d2c"/><path d="M348 134H1200V180H348Z" fill="#d6a83e"/><image href="${html(brandMark)}" x="1035" y="18" width="112" height="96" preserveAspectRatio="xMidYMid meet" style="mix-blend-mode:multiply"/><text x="58" y="62" fill="#f1e6d2" font-family="monospace" font-size="14" font-weight="700" letter-spacing="2">DILLO DYNASTY</text><text x="58" y="84" fill="#bcae99" font-family="monospace" font-size="11" letter-spacing="1">8-BIT SCOUTING DESK</text><text x="390" y="52" fill="#f6e7d0" font-family="monospace" font-size="13" font-weight="700" letter-spacing="2">WEEKLY CUT / ${calendarYear(trend.season || player.current_season)}</text><text x="390" y="111" fill="#f6e7d0" font-family="monospace" font-size="16" letter-spacing="1">${html(metric.label.toUpperCase())}</text><text x="1008" y="112" fill="#f6e7d0" font-family="monospace" font-size="72" font-weight="700" text-anchor="end">${html(metric.format(shareCardMetricValue(metric, lastWeek)))}</text><text x="1142" y="112" fill="#3d2117" font-family="monospace" font-size="12" text-anchor="end">THRU W${number(trend.latest_week)}</text><rect x="52" y="112" width="244" height="286" fill="#d6a83e"/><rect x="70" y="120" width="218" height="270" fill="#f1e6d2" stroke="#f1e6d2" stroke-width="2"/>${headshotMarkup}<rect x="52" y="412" width="64" height="5" fill="#c45a2b"/><text x="52" y="444" fill="#d6a83e" font-family="monospace" font-size="13" font-weight="700" letter-spacing="1">${html(position)} / DYNASTY #${rank === null ? "—" : number(rank)}</text><text x="52" y="485" fill="#f1e6d2" font-family="sans-serif" font-size="${nameSize}" font-weight="700">${html(name)}</text><text x="52" y="514" fill="#bcae99" font-family="monospace" font-size="15">${html(team)}</text><text x="52" y="590" fill="#bcae99" font-family="monospace" font-size="11" letter-spacing="1">PLAYER FILE / ${calendarYear(trend.season || player.current_season)}</text><text x="52" y="618" fill="#f1e6d2" font-family="monospace" font-size="12">FORM · ROLE · PRODUCTION</text><rect x="390" y="202" width="752" height="260" fill="#f7edda"/><text x="390" y="192" fill="#665b4e" font-family="monospace" font-size="12" letter-spacing="1">WEEKLY TRACE / MISSED WEEKS PLOTTED AT ZERO</text>${gridMarkup}<line x1="${chart.left}" y1="${chart.top}" x2="${chart.left}" y2="${chart.top + chart.height}" stroke="#665b4e"/><line x1="${chart.left}" y1="${chart.top + chart.height}" x2="${chart.left + chart.width}" y2="${chart.top + chart.height}" stroke="#665b4e"/><path d="${path}" fill="none" stroke="#c45a2b" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>${points}${labels}<path d="M390 493H1142" stroke="#bcae99"/><text x="390" y="533" fill="#665b4e" font-family="monospace" font-size="11" letter-spacing="1">RECENT PPR / WEEK</text><text x="390" y="568" fill="#241913" font-family="monospace" font-size="28" font-weight="700">${recent === null ? "—" : number(recent, 1)}</text><text x="640" y="533" fill="#665b4e" font-family="monospace" font-size="11" letter-spacing="1">SEASON PPR</text><text x="640" y="568" fill="#241913" font-family="monospace" font-size="28" font-weight="700">${seasonPpr === null ? "—" : number(seasonPpr, 1)}</text><text x="890" y="533" fill="#665b4e" font-family="monospace" font-size="11" letter-spacing="1">LATEST WEEK</text><text x="890" y="568" fill="#241913" font-family="monospace" font-size="28" font-weight="700">${html(metric.format(shareCardMetricValue(metric, lastWeek)))}</text><text x="1142" y="568" fill="#665b4e" font-family="monospace" font-size="11" text-anchor="end">DILLO DYNASTY / ${html(position)}</text><text x="390" y="625" fill="#665b4e" font-family="monospace" font-size="11">${calendarYear(trend.season || player.current_season)} / ${number(trend.latest_week)} WEEKS OF RECORD</text><text x="1142" y="625" fill="#665b4e" font-family="monospace" font-size="11" text-anchor="end">PUBLIC RESEARCH ARTIFACT</text></svg>`;
}

function shareCardMetricSummary(weeks, metric, trend) {
  const observed = weeks.filter((row) => row.is_observed !== false);
  const values = observed.map((row) => numeric(row[metric.key]) || 0);
  const totalMetrics = new Set(["attempts", "passing_yards", "passing_tds", "passing_interceptions", "carries", "rushing_yards", "rushing_tds", "targets", "touches", "receiving_yards"]);
  if (metric.key === "ppr") return { label: "FULL PPR / SEASON", value: numeric(trend.season_ppr) ?? values.reduce((sum, value) => sum + value, 0) };
  if (totalMetrics.has(metric.key)) return { label: `${metric.label.toUpperCase()} / SEASON`, value: values.reduce((sum, value) => sum + value, 0) };
  const average = values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  return { label: `${metric.label.toUpperCase()} / OBSERVED WEEKS`, value: average };
}

function shareCardSvgPosterLegacy(weeks, player, trend, metricKey) {
  const metric = weeklyChartMetricDefinitions[metricKey] || weeklyChartMetricDefinitions.ppr;
  const summary = shareCardMetricSummary(weeks, metric, trend);
  const width = 1200;
  const height = 675;
  const chart = { left: 430, top: 228, width: 670, height: 190 };
  const scale = weeklyChartScale(weeks, metricKey);
  const x = (index) => weeks.length <= 1 ? chart.left + chart.width / 2 : chart.left + (index / (weeks.length - 1)) * chart.width;
  const y = (value) => chart.top + chart.height - ((value - scale.min) / (scale.max - scale.min)) * chart.height;
  const ticks = Array.from({ length: 6 }, (_, index) => scale.min + (scale.max - scale.min) * index / 5);
  const gridMarkup = ticks.map((tick) => {
    const yPosition = y(tick).toFixed(2);
    return `<line x1="${chart.left}" y1="${yPosition}" x2="${chart.left + chart.width}" y2="${yPosition}" stroke="#dbcdb6" stroke-width="1"/><text x="${chart.left - 12}" y="${Number(yPosition) + 4}" fill="#665b4e" font-family="monospace" font-size="12" text-anchor="end">${html(metric.format(tick))}</text>`;
  }).join("");
  const labelStep = Math.max(1, Math.ceil(weeks.length / 8));
  const labels = weeks.map((row, index) => ({ row, index })).filter(({ index }) => index % labelStep === 0 || index === weeks.length - 1).map(({ row, index }) => `<text x="${x(index).toFixed(2)}" y="${chart.top + chart.height + 27}" fill="#665b4e" font-family="monospace" font-size="12" text-anchor="middle">W${number(row.week)}</text>`).join("");
  const noGameLabels = weeks.filter((row) => row.is_observed === false).map((row) => {
    const index = weeks.indexOf(row);
    return `<text x="${x(index).toFixed(2)}" y="${chart.top + chart.height + 46}" fill="#9a8d7c" font-family="monospace" font-size="9" text-anchor="middle">NO GAME</text>`;
  }).join("");
  const path = weeks.map((row, index) => `${index ? "L" : "M"}${x(index).toFixed(2)},${y(shareCardMetricValue(metric, row)).toFixed(2)}`).join(" ");
  const points = weeks.map((row, index) => `<circle cx="${x(index).toFixed(2)}" cy="${y(shareCardMetricValue(metric, row)).toFixed(2)}" r="${row.is_observed === false ? 3 : 4}" fill="${row.is_observed === false ? "#dbcdb6" : "#f7edda"}" stroke="${row.is_observed === false ? "#9a8d7c" : "#c45a2b"}" stroke-width="2"/>`).join("");
  const lastWeek = weeks[weeks.length - 1] || {};
  const recent = numeric(player.trend_ppr_avg ?? trend.last4_ppr_avg);
  const seasonPpr = numeric(trend.season_ppr);
  const rank = numeric(player.dynasty_rank);
  const name = player.athlete_name || trend.athlete_name || "Player";
  const team = player.team || trend.team || player.team_name || player.school || "—";
  const position = player.position || trend.position || "—";
  const headshot = resolvedHeadshotUrl(player);
  const brandMark = typeof window !== "undefined" && window.location?.href
    ? new URL("./assets/dillo-armadillo.png", window.location.href).href
    : "./assets/dillo-armadillo.png";
  const nameSize = String(name).length > 18 ? 31 : 39;
  const headshotMarkup = headshot
    ? `<image href="${html(headshot)}" x="78" y="132" width="182" height="225" preserveAspectRatio="xMidYMid slice" clip-path="url(#photo-window)"/>`
    : `<text x="169" y="252" fill="#d6a83e" font-family="monospace" font-size="48" text-anchor="middle">${html(playerInitials(name))}</text>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${html(name)} ${html(metric.label)} weekly graph"><defs><clipPath id="photo-window"><rect x="78" y="132" width="182" height="225"/></clipPath></defs><rect width="${width}" height="${height}" fill="#f1e6d2"/><rect width="348" height="${height}" fill="#241913"/><rect x="348" width="852" height="134" fill="#a34d2c"/><path d="M348 134H1200V180H348Z" fill="#d6a83e"/><image href="${html(brandMark)}" x="50" y="42" width="42" height="36" preserveAspectRatio="xMidYMid meet" style="mix-blend-mode:multiply"/><text x="106" y="62" fill="#f1e6d2" font-family="monospace" font-size="14" font-weight="700" letter-spacing="2">DILLO DYNASTY</text><text x="106" y="82" fill="#bcae99" font-family="monospace" font-size="11">WEEKLY DATA</text><text x="390" y="52" fill="#f6e7d0" font-family="monospace" font-size="13" font-weight="700" letter-spacing="2">${calendarYear(trend.season || player.current_season)} · WEEK ${number(trend.latest_week)}</text><text x="390" y="111" fill="#f6e7d0" font-family="monospace" font-size="16" letter-spacing="1">${html(summary.label)}</text><text x="1008" y="112" fill="#f6e7d0" font-family="monospace" font-size="72" font-weight="700" text-anchor="end">${html(metric.format(summary.value))}</text><rect x="52" y="112" width="228" height="252" fill="#d6a83e"/><rect x="70" y="122" width="198" height="245" fill="#f1e6d2" stroke="#f1e6d2" stroke-width="2"/>${headshotMarkup}<rect x="52" y="382" width="54" height="5" fill="#c45a2b"/><text x="52" y="414" fill="#d6a83e" font-family="monospace" font-size="13" font-weight="700" letter-spacing="1">${html(position)} / #${rank === null ? "—" : number(rank)}</text><text x="52" y="455" fill="#f1e6d2" font-family="sans-serif" font-size="${nameSize}" font-weight="700">${html(name)}</text><text x="52" y="484" fill="#bcae99" font-family="monospace" font-size="15">${html(team)}</text><text x="52" y="584" fill="#bcae99" font-family="monospace" font-size="12">${calendarYear(trend.season || player.current_season)} · W${number(trend.latest_week)}</text><rect x="390" y="202" width="752" height="260" fill="#f7edda"/><text x="390" y="192" fill="#665b4e" font-family="monospace" font-size="12" letter-spacing="1">${html(metric.label.toUpperCase())} / WEEKLY PATH</text>${gridMarkup}<line x1="${chart.left}" y1="${chart.top}" x2="${chart.left}" y2="${chart.top + chart.height}" stroke="#665b4e"/><line x1="${chart.left}" y1="${chart.top + chart.height}" x2="${chart.left + chart.width}" y2="${chart.top + chart.height}" stroke="#665b4e"/><path d="${path}" fill="none" stroke="#c45a2b" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>${points}${labels}${noGameLabels}<path d="M390 493H1142" stroke="#bcae99"/><text x="390" y="533" fill="#665b4e" font-family="monospace" font-size="11" letter-spacing="1">LAST ${number(player.trend_window || 4)} WEEKS / PPR</text><text x="390" y="568" fill="#241913" font-family="monospace" font-size="28" font-weight="700">${recent === null ? "—" : number(recent, 1)}</text><text x="640" y="533" fill="#665b4e" font-family="monospace" font-size="11" letter-spacing="1">SEASON PPR</text><text x="640" y="568" fill="#241913" font-family="monospace" font-size="28" font-weight="700">${seasonPpr === null ? "—" : number(seasonPpr, 1)}</text><text x="890" y="533" fill="#665b4e" font-family="monospace" font-size="11" letter-spacing="1">W${number(lastWeek.week)}</text><text x="890" y="568" fill="#241913" font-family="monospace" font-size="28" font-weight="700">${html(metric.format(shareCardMetricValue(metric, lastWeek)))}</text><text x="1142" y="568" fill="#665b4e" font-family="monospace" font-size="11" text-anchor="end">${html(position)} / FULL PPR</text><text x="390" y="625" fill="#665b4e" font-family="monospace" font-size="11">ZERO WEEKS REMAIN VISIBLE</text><text x="1142" y="625" fill="#665b4e" font-family="monospace" font-size="11" text-anchor="end">ROLLING SNAPSHOT</text></svg>`;
}

function shareCardSvg(weeks, player, trend, metricKey) {
  const metric = weeklyChartMetricDefinitions[metricKey] || weeklyChartMetricDefinitions.ppr;
  const summary = shareCardMetricSummary(weeks, metric, trend);
  const width = 1200;
  const height = 675;
  const paper = "#f3f0e7";
  const ink = "#171916";
  const muted = "#5d625b";
  const rule = "#c7c6bb";
  const olive = "#65741f";
  const missed = "#a3a49d";
  const chart = { left: 390, top: 220, width: 730, height: 194 };
  const scale = weeklyChartScale(weeks, metricKey);
  const x = (index) => weeks.length <= 1 ? chart.left + chart.width / 2 : chart.left + (index / (weeks.length - 1)) * chart.width;
  const y = (value) => chart.top + chart.height - ((value - scale.min) / (scale.max - scale.min)) * chart.height;
  const ticks = Array.from({ length: 6 }, (_, index) => scale.min + (scale.max - scale.min) * index / 5);
  const gridMarkup = ticks.map((tick) => {
    const yPosition = y(tick).toFixed(2);
    return `<line x1="${chart.left}" y1="${yPosition}" x2="${chart.left + chart.width}" y2="${yPosition}" stroke="${rule}" stroke-width="1"/><text x="${chart.left - 14}" y="${Number(yPosition) + 4}" fill="${muted}" font-family="Courier New, monospace" font-size="12" text-anchor="end">${html(metric.format(tick))}</text>`;
  }).join("");
  const labelStep = Math.max(1, Math.ceil(weeks.length / 8));
  const labels = weeks
    .map((row, index) => ({ row, index }))
    .filter(({ index }) => index % labelStep === 0 || index === weeks.length - 1)
    .map(({ row, index }) => `<text x="${x(index).toFixed(2)}" y="${chart.top + chart.height + 25}" fill="${muted}" font-family="Courier New, monospace" font-size="12" text-anchor="middle">W${number(row.week)}</text>`)
    .join("");
  const path = weeks.map((row, index) => `${index ? "L" : "M"}${x(index).toFixed(2)},${y(shareCardMetricValue(metric, row)).toFixed(2)}`).join(" ");
  const points = weeks.map((row, index) => {
    const isMissed = row.is_observed === false;
    return `<circle cx="${x(index).toFixed(2)}" cy="${y(shareCardMetricValue(metric, row)).toFixed(2)}" r="${isMissed ? 4 : 5}" fill="${isMissed ? paper : olive}" stroke="${isMissed ? missed : paper}" stroke-width="2"/>`;
  }).join("");
  const lastWeek = weeks[weeks.length - 1] || {};
  const recent = numeric(player.trend_ppr_avg ?? trend.last4_ppr_avg);
  const rank = numeric(player.dynasty_rank);
  const observedGames = weeks.filter((row) => row.is_observed !== false).length;
  const name = player.athlete_name || trend.athlete_name || "Player";
  const team = player.team || trend.team || player.team_name || player.school || "—";
  const position = player.position || trend.position || "—";
  const season = calendarYear(trend.season || player.current_season);
  const headshot = resolvedHeadshotUrl(player);
  const brandMark = typeof window !== "undefined" && window.location?.href
    ? new URL("./assets/dillo-armadillo.png", window.location.href).href
    : "./assets/dillo-armadillo.png";
  const nameSize = String(name).length > 15 ? 24 : 35;
  const headshotMarkup = headshot
    ? `<image href="${html(headshot)}" x="56" y="244" width="166" height="166" preserveAspectRatio="xMidYMid slice" clip-path="url(#photo-window)"/>`
    : `<text x="139" y="340" fill="${olive}" font-family="Courier New, monospace" font-size="44" text-anchor="middle">${html(playerInitials(name))}</text>`;
  const chartTitle = metric.key === "ppr" ? "Full PPR" : metric.label;
  const latestValue = metric.format(shareCardMetricValue(metric, lastWeek));
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${html(name)} ${html(chartTitle)} by week"><defs><clipPath id="photo-window"><rect x="56" y="244" width="166" height="166"/></clipPath></defs><rect width="${width}" height="${height}" fill="${paper}"/><rect x="28" y="28" width="1144" height="619" fill="none" stroke="${ink}" stroke-width="2"/><image href="${html(brandMark)}" x="56" y="46" width="31" height="28" preserveAspectRatio="xMidYMid meet" style="mix-blend-mode:multiply"/><text x="98" y="67" fill="${ink}" font-family="Courier New, monospace" font-size="15" font-weight="700" letter-spacing="1">DILLO DYNASTY</text><text x="1144" y="67" fill="${muted}" font-family="Courier New, monospace" font-size="14" text-anchor="end">${season} · THROUGH WEEK ${number(trend.latest_week)}</text><line x1="56" y1="96" x2="1144" y2="96" stroke="${rule}"/><text x="56" y="140" fill="${olive}" font-family="Courier New, monospace" font-size="14" font-weight="700">${html(position)} · ${html(team)}</text><text x="56" y="194" fill="${ink}" font-family="Georgia, serif" font-size="${nameSize}" font-weight="700">${html(name)}</text><text x="56" y="220" fill="${muted}" font-family="Courier New, monospace" font-size="13">Dynasty rank ${rank === null ? "—" : `#${number(rank)}`}</text><rect x="56" y="244" width="166" height="166" fill="#e9e6dc" stroke="${ink}" stroke-width="1"/>${headshotMarkup}<line x1="56" y1="438" x2="222" y2="438" stroke="${rule}"/><text x="56" y="472" fill="${muted}" font-family="Courier New, monospace" font-size="12">PLAYER TREND</text><text x="56" y="498" fill="${ink}" font-family="Courier New, monospace" font-size="14">${season} season</text><text x="330" y="140" fill="${ink}" font-family="Georgia, serif" font-size="27" font-weight="700">${html(chartTitle)} by week</text><text x="1144" y="143" fill="${olive}" font-family="Courier New, monospace" font-size="30" font-weight="700" text-anchor="end">${html(metric.format(summary.value))}<tspan fill="${muted}" font-size="12"> / SEASON</tspan></text><text x="330" y="168" fill="${muted}" font-family="Courier New, monospace" font-size="12">Calendar weeks · unplayed weeks shown as 0</text><text x="1144" y="168" fill="${muted}" font-family="Courier New, monospace" font-size="12" text-anchor="end">${number(observedGames)} games</text>${gridMarkup}<line x1="${chart.left}" y1="${chart.top}" x2="${chart.left}" y2="${chart.top + chart.height}" stroke="${ink}"/><line x1="${chart.left}" y1="${chart.top + chart.height}" x2="${chart.left + chart.width}" y2="${chart.top + chart.height}" stroke="${ink}"/><path d="${path}" fill="none" stroke="${olive}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>${points}${labels}<line x1="330" y1="486" x2="1144" y2="486" stroke="${rule}"/><text x="330" y="520" fill="${muted}" font-family="Courier New, monospace" font-size="12">LAST ${number(player.trend_window || 4)} WEEKS</text><text x="330" y="553" fill="${ink}" font-family="Courier New, monospace" font-size="25" font-weight="700">${recent === null ? "—" : number(recent, 1)}<tspan fill="${muted}" font-size="12"> PPR / WEEK</tspan></text><text x="620" y="520" fill="${muted}" font-family="Courier New, monospace" font-size="12">WEEK ${number(lastWeek.week)}</text><text x="620" y="553" fill="${ink}" font-family="Courier New, monospace" font-size="25" font-weight="700">${html(latestValue)}<tspan fill="${muted}" font-size="12"> ${html(metric.unit)}</tspan></text><text x="910" y="520" fill="${muted}" font-family="Courier New, monospace" font-size="12">DATA THROUGH</text><text x="910" y="553" fill="${ink}" font-family="Courier New, monospace" font-size="25" font-weight="700">W${number(trend.latest_week)}</text><text x="56" y="620" fill="${muted}" font-family="Courier New, monospace" font-size="11">${season} · ${html(metric.label)} · weekly values</text></svg>`;
}

function shareCardDataText(weeks, player, trend, metricKey) {
  const metric = weeklyChartMetricDefinitions[metricKey] || weeklyChartMetricDefinitions.ppr;
  const lastWeek = weeks[weeks.length - 1] || {};
  const name = player.athlete_name || trend.athlete_name || "Player";
  const position = player.position || trend.position || "—";
  const team = player.team || trend.team || player.team_name || player.school || "—";
  return `${name} · ${position} · ${team}\n${metric.label}: ${metric.format(shareCardMetricValue(metric, lastWeek))} in Week ${number(lastWeek.week)}\n${number(player.trend_ppr_avg ?? trend.last4_ppr_avg, 1)} PPR/week over the last ${number(player.trend_window || 4)} weeks · Dynasty rank #${number(player.dynasty_rank)}`;
}

async function shareCardAssetDataUrl(url) {
  const response = await fetch(url, { mode: "cors", cache: "force-cache" });
  if (!response.ok) throw new Error(`Asset unavailable: ${url}`);
  const blob = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function shareCardPngBlob(weeks, player, trend, metricKey) {
  let svg = shareCardSvg(weeks, player, trend, metricKey);
  const brandMark = typeof window !== "undefined" && window.location?.href
    ? new URL("./assets/dillo-armadillo.png", window.location.href).href
    : "./assets/dillo-armadillo.png";
  const assets = [brandMark, resolvedHeadshotUrl(player)].filter(Boolean);
  for (const asset of assets) {
    const escapedAsset = html(asset);
    try {
      const dataUrl = await shareCardAssetDataUrl(asset);
      svg = svg.split(escapedAsset).join(dataUrl);
    } catch (error) {
      // A blocked remote headshot should not prevent the branded card from exporting.
      svg = svg.split(escapedAsset).join("");
    }
  }
  const svgUrl = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }));
  const image = new Image();
  image.decoding = "async";
  image.src = svgUrl;
  return new Promise((resolve, reject) => {
    image.onload = () => {
      try {
        const exportScale = 2;
        const canvas = document.createElement("canvas");
        canvas.width = 1200 * exportScale;
        canvas.height = 675 * exportScale;
        const context = canvas.getContext("2d");
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        canvas.toBlob((blob) => {
          URL.revokeObjectURL(svgUrl);
          if (blob) resolve(blob);
          else reject(new Error("PNG conversion failed."));
        }, "image/png");
      } catch (error) {
        URL.revokeObjectURL(svgUrl);
        reject(error);
      }
    };
    image.onerror = () => {
      URL.revokeObjectURL(svgUrl);
      reject(new Error("PNG conversion failed."));
    };
  });
}

async function copyShareCardPng(blob) {
  if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
    throw new Error("Image clipboard is not supported in this browser.");
  }
  await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
}

function bindShareCard(payload) {
  const select = $("#share-card-metric");
  const preview = $("#share-card-preview");
  const status = $("#share-card-status");
  if (!select || !preview) return;
  const { player, trend, weeks } = payload;
  const setStatus = (message) => {
    if (status) status.textContent = message;
  };
  const render = () => {
    preview.innerHTML = shareCardSvg(weeks, player, trend, select.value);
    setStatus("");
  };
  select.addEventListener("change", render);
  $("#share-card-jump")?.addEventListener("click", () => $("#share-card-workbench")?.scrollIntoView({ behavior: "smooth", block: "start" }));
  $("#share-card-svg")?.addEventListener("click", () => {
    const svg = shareCardSvg(weeks, player, trend, select.value);
    const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${slug(player.athlete_name || "player")}-${select.value}-weekly.svg`;
    link.click();
    URL.revokeObjectURL(url);
    setStatus("SVG downloaded");
  });
  $("#share-card-png")?.addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    setStatus("Rendering PNG…");
    try {
      const blob = await shareCardPngBlob(weeks, player, trend, select.value);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${slug(player.athlete_name || "player")}-${select.value}-weekly.png`;
      link.click();
      URL.revokeObjectURL(url);
      setStatus("PNG downloaded");
    } catch (error) {
      setStatus("PNG unavailable — use SVG source");
    } finally {
      button.disabled = false;
    }
  });
  $("#share-card-copy-png")?.addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    setStatus("Rendering PNG…");
    try {
      const blob = await shareCardPngBlob(weeks, player, trend, select.value);
      await copyShareCardPng(blob);
      setStatus("PNG copied to clipboard");
    } catch (error) {
      setStatus("PNG copy unavailable — use download");
    } finally {
      button.disabled = false;
    }
  });
  $("#share-card-copy")?.addEventListener("click", async () => {
    try {
      await copyText(shareCardSvg(weeks, player, trend, select.value));
      setStatus("SVG copied to clipboard");
    } catch (error) {
      setStatus("Copy unavailable — use download");
    }
  });
  $("#share-card-copy-data")?.addEventListener("click", async () => {
    try {
      await copyText(shareCardDataText(weeks, player, trend, select.value));
      setStatus("Data segment copied");
    } catch (error) {
      setStatus("Copy unavailable");
    }
  });
  render();
}

function dynastyTrendCell(value, digits = 0, suffix = "") {
  return `<td><strong>${number(value, digits)}</strong>${suffix ? `<small>${suffix}</small>` : ""}</td>`;
}

function dynastyTrendPercentCell(value, suffix = "%") {
  return `<td><strong>${percent(value)}</strong>${suffix ? `<small>${suffix}</small>` : ""}</td>`;
}

function dynastyTrendRow(row, position) {
  const missed = row.is_observed === false;
  const weekCell = `<td><strong>W${number(row.week)}</strong><small>${missed ? "missed / no game" : html(row.team || "—")}</small></td>`;
  const common = dynastyTrendCell(row.ppr, 1, "PPR");
  const pos = String(position || "").toUpperCase();
  if (pos === "QB") {
    return `<tr class="${missed ? "trend-missed-row" : ""}">${weekCell}${common}${dynastyTrendCell(row.attempts, 0, "ATT")}${dynastyTrendPercentCell(row.pass_attempt_share, "PASS SHARE")}${dynastyTrendCell(row.passing_yards, 0, "PASS YDS")}${dynastyTrendCell(row.passing_tds, 0, "PASS TD")}${dynastyTrendCell(row.passing_interceptions, 0, "INT")}${dynastyTrendPercentCell(row.completion_rate, "COMP")}${dynastyTrendCell(row.yards_per_attempt, 1, "Y/A")}${dynastyTrendCell(row.passing_epa_per_attempt, 2, "EPA / ATT")}${dynastyTrendCell(row.passing_cpoe, 1, "CPOE")}${dynastyTrendPercentCell(row.sack_rate, "SACK")}${dynastyTrendCell(row.rushing_yards, 0, "RUSH YDS")}</tr>`;
  }
  if (pos === "RB") {
    return `<tr class="${missed ? "trend-missed-row" : ""}">${weekCell}${common}${dynastyTrendCell(row.carries, 0, "CAR")}${dynastyTrendPercentCell(row.carry_share, "CARRY SHARE")}${dynastyTrendCell(row.role_volume, 1, "OPP")}${dynastyTrendPercentCell(row.opportunity_share, "OPP SHARE")}${dynastyTrendCell(row.targets, 0, "TGT")}${dynastyTrendPercentCell(row.target_share, "TARGET SHARE")}${dynastyTrendCell(row.touches, 0, "TOUCH")}${dynastyTrendCell(row.rushing_yards, 0, "RUSH YDS")}${dynastyTrendCell(row.rushing_tds, 0, "RUSH TD")}${dynastyTrendCell(row.yards_per_carry, 1, "Y/C")}${dynastyTrendPercentCell(row.explosive_run_rate, "EXPLOSIVE")}</tr>`;
  }
  return `<tr class="${missed ? "trend-missed-row" : ""}">${weekCell}${common}${dynastyTrendCell(row.targets, 0, "TGT")}${dynastyTrendPercentCell(row.target_share, "TARGET SHARE")}${dynastyTrendCell(row.receptions, 0, "REC")}${dynastyTrendCell(row.receiving_yards, 0, "REC YDS")}${dynastyTrendCell(row.receiving_yards_per_target, 1, "Y/TGT")}${dynastyTrendCell(row.rushing_yards, 0, "RUSH YDS")}</tr>`;
}

function dynastyTrendTable(weeks, position) {
  const pos = String(position || "").toUpperCase();
  const headers = pos === "QB"
    ? ["WEEK", "PPR", "ATT", "PASS SHARE", "PASS YDS", "PASS TD", "INT", "COMP", "Y/A", "EPA / ATT", "CPOE", "SACK", "RUSH YDS"]
    : pos === "RB"
      ? ["WEEK", "PPR", "CAR", "CARRY SHARE", "OPP", "OPP SHARE", "TGT", "TARGET SHARE", "TOUCH", "RUSH YDS", "RUSH TD", "Y/C", "EXPLOSIVE"]
      : ["WEEK", "PPR", "TGT", "TARGET SHARE", "REC", "REC YDS", "Y/TGT", "RUSH YDS"];
  return `<div class="trend-week-table-wrap"><table class="trend-week-table"><thead><tr>${headers.map((header) => `<th>${header}</th>`).join("")}</tr></thead><tbody>${weeks.map((row) => dynastyTrendRow(row, position)).reverse().join("")}</tbody></table></div>`;
}

function renderDynastyTrendProfile(payload) {
  const player = payload.player || {};
  const trend = payload.weekly_trends || {};
  const weeks = Array.isArray(trend.weeks) ? trend.weeks : [];
  const position = player.position || trend.position || "—";
  const name = player.athlete_name || trend.athlete_name || "Player";
  const team = player.team || trend.team || "Unknown team";
  const recentWindow = numeric(player.trend_window) || 4;
  const recentPpr = player.trend_ppr_avg ?? trend[`last${recentWindow}_ppr_avg`];
  const recentDelta = player.trend_ppr_delta ?? trend[`last${recentWindow}_ppr_delta`];
  const recentRole = player.trend_role_avg ?? trend[`last${recentWindow}_role_avg`];
  const recentRoleDelta = player.trend_role_delta ?? trend[`last${recentWindow}_role_delta`];
  const productionLabel = player.trend_production_label || trend.production_trend || "—";
  const roleLabel = player.trend_role_label || trend.role_trend || "—";
  const evaluation = player.trend_evaluation || trend.trend_evaluation || "No weekly evaluation";
  const chartMarkup = weeks.length ? weeklyChartMarkup(weeks, position, "ppr") : `<div class="no-nfl"><strong>No weekly NFL rows available.</strong><p>This asset does not have a current-season weekly trend record.</p></div>`;
  const outlook = player.asset_type === "prospect"
    ? `<p class="quiet-copy">Prospects remain on the long-horizon dynasty board, but they are not included in the NFL weekly trend sample.</p>`
    : `<div class="trend-outlook-grid"><div><span>DYNASTY GRADE</span><strong>${grade(player.dynasty_grade)}</strong><small>${score(player.dynasty_value_points)} value points</small></div><div><span>Y1 OUTLOOK</span><strong>${number(player.predicted_y1_ppg, 1)} PPG</strong><small>${number(player.predicted_y1_ppg_low, 1)}–${number(player.predicted_y1_ppg_high, 1)} range</small></div><div><span>AGE / AVAILABILITY</span><strong>${number(player.current_age, 1)}</strong><small>${percent(player.availability_rate)} recent availability</small></div><div><span>MODEL CONFIDENCE</span><strong>${html(player.uncertainty_band || "—")}</strong><small>${percent(player.live_confidence)} live confidence</small></div></div>`;
  const profileHeadshot = playerHeadshot(player);
  const shareMetricOptions = weeklyChartMetricsForPosition(position).map(([key, metric]) => `<option value="${key}">${html(metric.label)}</option>`).join("");
  const shareCardMarkup = weeks.length ? `<section id="share-card-workbench" class="share-card-workbench"><div class="share-card-heading"><h3>Weekly graph</h3><span class="share-card-size">PNG export · 2400 × 1350</span></div><div class="share-card-tools"><label><span>METRIC</span><select id="share-card-metric">${shareMetricOptions}</select></label><button id="share-card-png" class="share-card-primary" type="button">DOWNLOAD PNG</button><button id="share-card-copy-png" type="button">COPY PNG</button><button id="share-card-svg" type="button">SVG SOURCE</button><button id="share-card-copy-data" type="button">COPY DATA</button><span id="share-card-status" role="status"></span></div><div id="share-card-preview" class="share-card-preview"></div></section>` : "";
  $("#detail-content").innerHTML = `<div class="trend-sheet"><header class="trend-profile-hero"><div class="trend-profile-topline"><span>NFL WEEKLY FILE</span><span>/</span><span>${html(position)}</span><span>/</span><span>${calendarYear(trend.season || player.current_season)} SEASON</span><span>/</span><span>THROUGH WEEK ${number(trend.latest_week)}</span>${weeks.length ? '<button id="share-card-jump" class="trend-share-trigger" type="button">SHARE CARD</button>' : ""}</div><div class="trend-profile-title"><div class="trend-profile-identity">${profileHeadshot}<div><h2>${html(name)}</h2><p>${html(team)} · ${html(player.status || "active")} · age ${number(player.current_age, 1)}</p></div></div><div class="trend-profile-rank"><span>DYNASTY RANK</span><strong>#${number(player.dynasty_rank)}</strong><small>${html(player.dynasty_tier || "—")}</small></div></div></header><main class="trend-profile-body"><section class="trend-profile-section"><div class="profile-section-head"><div><span class="eyebrow">WEEKLY EVALUATION</span><h3>${html(evaluation)}</h3></div><span class="profile-section-tag">LAST ${recentWindow} WEEKS</span></div><div class="trend-detail-metrics"><div><span>RECENT PPR / W</span><strong>${number(recentPpr, 1)}</strong><small>${signedValue(recentDelta, 1)} vs prior window</small></div><div><span>ROLE / W</span><strong>${number(recentRole, 1)}</strong><small>${signedValue(recentRoleDelta, 1)} vs prior window</small></div><div><span>PRODUCTION</span><strong class="${trendTone(productionLabel)}">${html(productionLabel)}</strong><small>${number(trend.current_week_ppr, 1)} PPR last calendar week</small></div><div><span>ROLE</span><strong class="${trendTone(roleLabel)}">${html(roleLabel)}</strong><small>${number(trend.season_games)} games played</small></div></div></section><section class="trend-profile-section"><div class="profile-section-head"><div><span class="eyebrow">PRODUCTION PATH</span><h3>Weekly production</h3></div><span class="profile-section-tag">${number(weeks.length)} CALENDAR WEEKS</span></div>${chartMarkup}</section>${shareCardMarkup}<section class="trend-profile-section"><div class="profile-section-head"><div><span class="eyebrow">WEEK LOG</span><h3>Production and role</h3></div><span class="profile-section-tag">POSITION-SPECIFIC</span></div>${weeks.length ? dynastyTrendTable(weeks, position) : ""}</section><section class="trend-profile-section"><div class="profile-section-head"><div><span class="eyebrow">LONG HORIZON</span><h3>Dynasty context</h3></div><span class="profile-section-tag">MODEL OUTPUT</span></div>${outlook}</section></main><div class="profile-footnote">Weekly trend fields are descriptive. Dynasty value remains the long-horizon model output.</div></div>`;
  // The profile header is inserted after the table's lazy-headshot pass has
  // already run. Initialize this newly-rendered image explicitly so the
  // popup does not remain stuck on initials.
  initLazyHeadshots($("#detail-content"));
  bindWeeklyChart(weeks);
  bindShareCard({ player, trend, weeks });
}

function closeProfile() {
  $("#detail-overlay").classList.add("hidden");
  $("#detail-overlay").setAttribute("aria-hidden", "true");
  document.body.classList.remove("drawer-open");
}

function openDynastyProfile(row) {
  const assetId = row.dataset.dynastyId;
  if (!assetId) return;
  if ((row.dataset.dynastyType || "").toLowerCase() === "prospect") {
    const playerId = assetId.replace(/^prospect:/, "");
    openProfile(playerId, row.dataset.dynastySeason || state.dynastyProspectSeason, "pre_draft");
    return;
  }
  $("#detail-overlay").classList.remove("hidden");
  $("#detail-overlay").setAttribute("aria-hidden", "false");
  $("#detail-content").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Building weekly file…</span></div>`;
  document.body.classList.add("drawer-open");
  const query = new URLSearchParams({
    asset_type: row.dataset.dynastyType || "nfl_player",
    season: state.dynastySeason,
    format: state.dynastyFormat,
    prospect_season: state.dynastyProspectSeason,
    prospect_model: state.dynastyPostDraft ? "post_draft" : "pre_draft",
    trend_window: state.dynastyTrendWindow,
  });
  request(`/api/dynasty-player/${encodeURIComponent(assetId)}?${query}`).then(renderDynastyTrendProfile).catch((error) => {
    $("#detail-content").innerHTML = `<div class="error-state"><strong>Weekly file unavailable.</strong><span>${html(error.message)}</span></div>`;
  });
}

function bindControls() {
  $$('[data-mode]').forEach((button) => button.addEventListener("click", () => setMode(button.dataset.mode)));
  $("#prospect-season").addEventListener("change", (event) => { state.prospectSeason = event.target.value; loadProspects(); });
  $("#prospect-snapshot-stage").addEventListener("change", (event) => { state.prospectSnapshotStage = event.target.value; loadProspects(); });
  $("#prospect-pool").addEventListener("change", (event) => { state.prospectPool = event.target.value; loadProspects(); });
  $("#prospect-position").addEventListener("change", (event) => { state.prospectPosition = event.target.value; loadProspects(); });
  $("#prospect-tier").addEventListener("change", (event) => { state.prospectTier = event.target.value; loadProspects(); });
  $("#prospect-sort").addEventListener("change", (event) => { state.prospectSort = event.target.value; state.prospectSortDirection = defaultProspectSortDirection(state.prospectSort); loadProspects(); });
  $("#prospect-metric").addEventListener("change", (event) => { state.prospectMetric = event.target.value; loadProspects(); });
  $("#prospect-volume-field").addEventListener("change", (event) => { state.prospectVolumeField = event.target.value; loadProspects(); });
  $("#prospect-metric-min").addEventListener("input", (event) => { state.prospectMetricMin = event.target.value; window.clearTimeout(bindControls.metricTimer); bindControls.metricTimer = window.setTimeout(loadProspects, 240); });
  $("#prospect-volume-min").addEventListener("input", (event) => { state.prospectVolumeMin = event.target.value; window.clearTimeout(bindControls.volumeTimer); bindControls.volumeTimer = window.setTimeout(loadProspects, 240); });
  $("#prospect-search").addEventListener("input", (event) => { state.prospectSearch = event.target.value; window.clearTimeout(bindControls.prospectTimer); bindControls.prospectTimer = window.setTimeout(loadProspects, 220); });
  $("#historical-season").addEventListener("change", (event) => { state.historicalSeason = event.target.value; loadHistorical(); });
  $("#historical-position").addEventListener("change", (event) => { state.historicalPosition = event.target.value; loadHistorical(); });
  $("#historical-status").addEventListener("change", (event) => { state.historicalStatus = event.target.value; loadHistorical(); });
  $("#historical-model").addEventListener("change", (event) => { state.historicalModel = event.target.value; loadHistorical(); });
  $("#historical-sort").addEventListener("change", (event) => { state.historicalSort = event.target.value; state.historicalSortDirection = defaultHistoricalSortDirection(state.historicalSort); loadHistorical(); });
  $("#historical-search").addEventListener("input", (event) => { state.historicalSearch = event.target.value; window.clearTimeout(bindControls.historicalTimer); bindControls.historicalTimer = window.setTimeout(loadHistorical, 220); });
  $("#dynasty-season").addEventListener("change", (event) => { state.dynastySeason = event.target.value; loadDynasty(); });
  $("#dynasty-format").addEventListener("change", (event) => { state.dynastyFormat = normalizeDynastyFormat(event.target.value); loadDynasty(); });
  $("#dynasty-prospect-season").addEventListener("change", (event) => { state.dynastyProspectSeason = event.target.value; loadDynasty(); });
  $("#dynasty-include-prospects").addEventListener("change", (event) => { state.dynastyIncludeProspects = event.target.checked; loadDynasty(); });
  $("#dynasty-trend-window")?.addEventListener("change", (event) => { state.dynastyTrendWindow = event.target.value; loadDynasty(); });
  $("#dynasty-show-fringe").addEventListener("change", (event) => { state.dynastyShowFringe = event.target.checked; loadDynasty(); });
  $("#dynasty-post-draft")?.addEventListener("change", (event) => { state.dynastyPostDraft = event.target.checked; loadDynasty(); });
  $("#dynasty-position").addEventListener("change", (event) => { state.dynastyPosition = event.target.value; loadDynasty(); });
  $("#dynasty-sort").addEventListener("change", (event) => { state.dynastySort = event.target.value; state.dynastySortDirection = defaultDynastySortDirection(state.dynastySort); loadDynasty(); });
  $("#dynasty-metric").addEventListener("change", (event) => { state.dynastyMetric = event.target.value; loadDynasty(); });
  $("#dynasty-metric-min").addEventListener("input", (event) => { state.dynastyMetricMin = event.target.value; window.clearTimeout(bindControls.dynastyMetricTimer); bindControls.dynastyMetricTimer = window.setTimeout(loadDynasty, 240); });
  $("#dynasty-search").addEventListener("input", (event) => { state.dynastySearch = event.target.value; window.clearTimeout(bindControls.dynastyTimer); bindControls.dynastyTimer = window.setTimeout(loadDynasty, 220); });
  $("#prospect-copy-cut").addEventListener("click", () => copyBoardCut("rookie"));
  $("#dynasty-copy-cut").addEventListener("click", () => copyBoardCut("dynasty"));
  $("#compare-format").addEventListener("change", (event) => { state.compareFormat = normalizeDynastyFormat(event.target.value); state.compareUniverse = []; state.compareUniversePromise = null; loadCompare(); });
  $("#compare-left").addEventListener("input", (event) => { state.compareLeft = event.target.value; renderCompare(); });
  $("#compare-right").addEventListener("input", (event) => { state.compareRight = event.target.value; renderCompare(); });
  $("#movers-trend-window").addEventListener("change", (event) => { state.moversTrendWindow = event.target.value; loadMovers(); });
  $("#movers-position").addEventListener("change", (event) => { state.moversPosition = event.target.value; loadMovers(); });
  $("#movers-refresh").addEventListener("click", loadMovers);
  $("#manager-league-name").addEventListener("input", (event) => { state.managerLeague.leagueName = event.target.value || "My dynasty league"; saveManagerState(); });
  $("#manager-active-team").addEventListener("change", (event) => { state.managerLeague.activeTeamId = event.target.value; saveManagerState(); syncManagerControls(); queueManagerRefresh(); });
  $("#manager-add-team").addEventListener("click", addManagerTeam);
  $("#manager-export").addEventListener("click", exportManagerJSON);
  $("#manager-import-button").addEventListener("click", () => $("#manager-import-file").click());
  $("#manager-import-file").addEventListener("change", (event) => { if (event.target.files?.[0]) importManagerJSON(event.target.files[0]); event.target.value = ""; });
  $("#manager-team-name").addEventListener("input", (event) => { const team = activeManagerTeam(); if (team) team.name = event.target.value || "My dynasty team"; saveManagerState(); populateManagerTeamSelect(); });
  $("#manager-pick-tier").addEventListener("change", syncManagerPickBuilder);
  $("#manager-add-pick").addEventListener("click", addManagerPick);
  $("#manager-pick-list").addEventListener("click", (event) => { const button = event.target.closest("[data-manager-remove-pick]"); if (button) removeManagerPick(button.dataset.managerRemovePick); });
  $("#manager-qb").addEventListener("change", (event) => { state.managerQb = event.target.value; state.managerLeague.settings.qb = state.managerQb; saveManagerState(); queueManagerRefresh(); });
  $("#manager-rb").addEventListener("change", (event) => { state.managerRb = event.target.value; state.managerLeague.settings.rb = state.managerRb; saveManagerState(); queueManagerRefresh(); });
  $("#manager-wr").addEventListener("change", (event) => { state.managerWr = event.target.value; state.managerLeague.settings.wr = state.managerWr; saveManagerState(); queueManagerRefresh(); });
  $("#manager-te").addEventListener("change", (event) => { state.managerTe = event.target.value; state.managerLeague.settings.te = state.managerTe; saveManagerState(); queueManagerRefresh(); });
  $("#manager-flex").addEventListener("change", (event) => { state.managerFlex = event.target.value; state.managerLeague.settings.flex = state.managerFlex; saveManagerState(); queueManagerRefresh(); });
  $("#manager-superflex-slots").addEventListener("change", (event) => { state.managerSuperflexSlots = event.target.value; state.managerLeague.settings.superflex_slots = state.managerSuperflexSlots; state.managerLeague.settings.superflex = state.managerSuperflexSlots; saveManagerState(); queueManagerRefresh(); });
  $("#manager-position").addEventListener("change", (event) => { state.managerPosition = event.target.value; loadManagerFinder(); });
  $("#manager-search").addEventListener("input", (event) => { state.managerSearch = event.target.value; window.clearTimeout(bindControls.managerTimer); bindControls.managerTimer = window.setTimeout(loadManagerFinder, 220); });
  $("#manager-analyze").addEventListener("click", loadManager);
  $("#history-season").addEventListener("change", (event) => { state.historySeason = event.target.value; loadHistory(); });
  $("#history-position").addEventListener("change", (event) => { state.historyPosition = event.target.value; loadHistory(); });
  $("#history-sort").addEventListener("change", (event) => { state.historySort = event.target.value; loadHistory(); });
  $("#history-search").addEventListener("input", (event) => { state.historySearch = event.target.value; window.clearTimeout(bindControls.historyTimer); bindControls.historyTimer = window.setTimeout(loadHistory, 220); });
  $("#prospect-grid").addEventListener("click", (event) => {
    const sortButton = event.target.closest("[data-prospect-sort]");
    if (sortButton) {
      toggleProspectSort(sortButton.dataset.prospectSort);
      return;
    }
    const row = event.target.closest("[data-prospect-id]");
    if (row) openProfile(row.dataset.prospectId, row.dataset.prospectSeason);
  });
  document.addEventListener("contextmenu", async (event) => {
    const row = event.target.closest("[data-prospect-id]");
    if (!row) return;
    event.preventDefault();
    try {
      await copyText(row.dataset.prospectId);
      showToast(`Copied ESPN ID ${row.dataset.prospectId}`);
    } catch (error) {
      showToast("Could not copy ESPN ID");
    }
  }, true);
  $("#prospect-grid").addEventListener("keydown", (event) => { const row = event.target.closest("[data-prospect-id]"); if (row && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); openProfile(row.dataset.prospectId, row.dataset.prospectSeason); } });
  $("#dynasty-grid").addEventListener("click", (event) => {
    const sortButton = event.target.closest("[data-dynasty-sort]");
    if (sortButton) {
      toggleDynastySort(sortButton.dataset.dynastySort);
      return;
    }
    const row = event.target.closest("[data-dynasty-id]");
    if (row) openDynastyProfile(row);
  });
  $("#dynasty-grid").addEventListener("keydown", (event) => { const row = event.target.closest("[data-dynasty-id]"); if (row && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); openDynastyProfile(row); } });
  $("#movers-view").addEventListener("click", (event) => {
    const row = event.target.closest("[data-mover-id]");
    if (row) openDynastyProfile({ dataset: { dynastyId: row.dataset.moverId, dynastyType: row.dataset.moverType || "nfl_player" } });
  });
  $("#historical-grid").addEventListener("click", (event) => {
    const sortButton = event.target.closest("[data-historical-sort]");
    if (sortButton) toggleHistoricalSort(sortButton.dataset.historicalSort);
    const row = event.target.closest("[data-historical-id]");
    if (row && !sortButton) openHistoricalProfile(row);
  });
  $("#historical-grid").addEventListener("keydown", (event) => {
    const row = event.target.closest("[data-historical-id]");
    if (row && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      openHistoricalProfile(row);
    }
  });
  $("#manager-finder").addEventListener("click", (event) => { const button = event.target.closest("[data-manager-add]"); if (button) addManagerAsset(button.dataset.managerAdd); });
  $("#manager-targets").addEventListener("click", (event) => { const button = event.target.closest("[data-manager-add]"); if (button) addManagerAsset(button.dataset.managerAdd); });
  $("#manager-waivers").addEventListener("click", (event) => { const button = event.target.closest("[data-manager-add]"); if (button) addManagerAsset(button.dataset.managerAdd); });
  $("#manager-roster").addEventListener("click", (event) => {
    const starterButton = event.target.closest("[data-manager-toggle-starter]");
    if (starterButton) {
      toggleManagerStarter(starterButton.dataset.managerToggleStarter);
      return;
    }
    const removeButton = event.target.closest("[data-manager-remove]");
    if (removeButton) removeManagerAsset(removeButton.dataset.managerRemove);
  });
  $("#manager-league-overview").addEventListener("click", (event) => {
    const row = event.target.closest("[data-manager-team]");
    if (!row) return;
    state.managerLeague.activeTeamId = row.dataset.managerTeam;
    saveManagerState();
    populateManagerTeamSelect();
    syncManagerControls();
    queueManagerRefresh();
  });
  $("#history-list").addEventListener("click", (event) => { const row = event.target.closest("[data-player-id]"); if (row) openProfile(row.dataset.playerId); });
  $("#history-list").addEventListener("keydown", (event) => { const row = event.target.closest("[data-player-id]"); if (row && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); openProfile(row.dataset.playerId); } });
  $("#detail-close").addEventListener("click", closeProfile);
  $("#detail-backdrop").addEventListener("click", closeProfile);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeProfile(); if (event.key === "/" && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) { event.preventDefault(); (state.mode === "prospects" ? $("#prospect-search") : state.mode === "historical" ? $("#historical-search") : state.mode === "dynasty" ? $("#dynasty-search") : state.mode === "compare" ? $("#compare-left") : state.mode === "manager" ? $("#manager-search") : $("#history-search")).focus(); } });
}

async function boot() {
  bindControls();
  readBoardHash();
  setSelectValue("prospect-season", state.prospectSeason);
  setSelectValue("prospect-snapshot-stage", state.prospectSnapshotStage);
  setSelectValue("prospect-pool", state.prospectPool);
  setSelectValue("prospect-position", state.prospectPosition);
  setSelectValue("prospect-tier", state.prospectTier);
  setSelectValue("prospect-sort", state.prospectSort);
  setSelectValue("prospect-metric", state.prospectMetric);
  setSelectValue("prospect-volume-field", state.prospectVolumeField);
  $("#prospect-metric-min").value = state.prospectMetricMin;
  $("#prospect-volume-min").value = state.prospectVolumeMin;
  $("#prospect-search").value = state.prospectSearch;
  setSelectValue("dynasty-season", state.dynastySeason);
  setSelectValue("dynasty-format", state.dynastyFormat);
  setSelectValue("dynasty-prospect-season", state.dynastyProspectSeason);
  setSelectValue("dynasty-position", state.dynastyPosition);
  setSelectValue("dynasty-trend-window", state.dynastyTrendWindow);
  setSelectValue("dynasty-sort", state.dynastySort);
  setSelectValue("dynasty-metric", state.dynastyMetric);
  $("#dynasty-show-fringe").checked = state.dynastyShowFringe;
  $("#dynasty-include-prospects").checked = state.dynastyIncludeProspects;
  $("#dynasty-metric-min").value = state.dynastyMetricMin;
  $("#dynasty-search").value = state.dynastySearch;
  setSelectValue("compare-format", state.compareFormat);
  setSelectValue("movers-trend-window", state.moversTrendWindow);
  setSelectValue("movers-position", state.moversPosition);
  if (staticSite) {
    document.body.classList.add("public-site");
    $$('[data-local-only="true"]').forEach((element) => element.remove());
    $$('[data-static-unavailable="true"]').forEach((element) => element.remove());
    const status = $(".app-status");
    if (status) status.innerHTML = '<span class="status-dot"></span><span>PUBLIC STATIC SITE</span><span class="status-divider">/</span><span id="topbar-context">ROOKIE BOARD</span>';
    const brand = document.querySelector(".brand-lockup small");
    if (brand) brand.textContent = "PUBLIC ROLLING SNAPSHOT";
    try {
      const manifest = await staticJSON("manifest.json");
      try {
        const localHeadshots = await staticJSON("headshots.json");
        if (localHeadshots && typeof localHeadshots === "object" && !Array.isArray(localHeadshots)) {
          headshotMap = localHeadshots;
        }
      } catch (error) {
        // Older bundles can continue using their original remote headshot URLs.
      }
      const updated = manifest.built_at ? new Date(manifest.built_at) : null;
      if (updated && !Number.isNaN(updated.getTime())) $("#site-updated").textContent = updated.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
    } catch (error) {
      // The board remains usable if the optional build manifest is unavailable.
    }
  }
  try {
    const savedLeague = JSON.parse(localStorage.getItem("dynasty-league-state") || "null");
    const savedLegacy = JSON.parse(localStorage.getItem("dynasty-manager-state") || "null");
    let serverStateLoaded = false;
    try {
      const serverState = await request("/api/league-state");
      if (serverState.state?.teams?.length) {
        state.managerLeague = normalizeLeague(serverState.state);
        serverStateLoaded = true;
        $("#manager-save-state").textContent = "AUTO-LOADED / dynasty_league.json";
      }
    } catch (error) {
      // Browser storage remains available when the local server is unavailable.
    }
    if (!serverStateLoaded && savedLeague?.teams?.length) {
      state.managerLeague = normalizeLeague(savedLeague);
    } else if (!serverStateLoaded && (savedLegacy?.roster?.length || savedLegacy?.teamName)) {
      state.managerLeague = createDefaultLeague();
      state.managerLeague.leagueName = "Imported local team";
      state.managerLeague.teams[0].name = savedLegacy.teamName || "My dynasty team";
      state.managerLeague.teams[0].roster = Array.isArray(savedLegacy.roster) ? savedLegacy.roster.map(String) : [];
      state.managerLeague.teams[0].picks = String(savedLegacy.picks || "").split(",").map((pick) => pick.trim()).filter(Boolean);
    }
    populateManagerTeamSelect();
    syncManagerControls();
    saveManagerState();
  } catch (error) {
    // Ignore malformed local state and use the clean manager defaults.
  }
  try {
    const summary = await request("/api/summary");
    const seasons = summary.college_seasons || [];
    $("#history-season").innerHTML = `<option value="ALL">All seasons</option>${seasons.slice().reverse().map((season) => `<option value="${season}">${season}</option>`).join("")}`;
    if (summary.model_seasons?.length) {
      $("#prospect-season").innerHTML = summary.model_seasons.slice().reverse().map((season) => `<option value="${season}">${season}</option>`).join("");
      setSelectValue("prospect-season", state.prospectSeason);
      $("#dynasty-prospect-season").innerHTML = summary.model_seasons.slice().reverse().map((season) => {
        const draftYear = Number(season) + 1;
        const label = draftYear === 2027 ? "2027 Draft Likelies" : `${draftYear} draft class`;
        return `<option value="${season}">${label}</option>`;
      }).join("");
      setSelectValue("dynasty-prospect-season", state.dynastyProspectSeason);
    }
    if (summary.active_model_season) {
      $("#dynasty-season").innerHTML = `<option value="${summary.active_model_season}">${summary.active_model_season}</option>`;
      setSelectValue("dynasty-season", state.dynastySeason);
    }
    if (state.mode === "dynasty") {
      $("#prospect-view").classList.add("hidden");
      $("#dynasty-view").classList.remove("hidden");
      $$('[data-mode]').forEach((button) => {
        button.classList.toggle("active", button.dataset.mode === "dynasty");
        button.setAttribute("aria-selected", button.dataset.mode === "dynasty" ? "true" : "false");
      });
      await loadDynasty();
    } else {
      await loadProspects();
    }
  } catch (error) {
    showToast(error.message);
    $("#prospect-grid").innerHTML = `<div class="error-state"><strong>Dataset unavailable.</strong><span>${html(error.message)}</span></div>`;
  }
}

boot();
