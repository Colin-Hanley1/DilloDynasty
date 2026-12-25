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
  dynastySeason: "2025",
  dynastyProspectSeason: "2026",
  dynastyIncludeProspects: true,
  dynastyPostDraft: false,
  dynastyMarketSources: [],
  marketSourceStatus: [],
  dynastyPosition: "ALL",
  dynastySort: "value",
  dynastySearch: "",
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

function playerHeadshot(player, className = "player-headshot") {
  const name = player?.headshot_alt || player?.athlete_name || "Player";
  const url = String(player?.headshot_url || "").trim();
  const fallback = playerInitials(name);
  const image = url
    ? `<img src="${html(url)}" alt="" loading="lazy" decoding="async" onerror="this.remove();this.parentElement.classList.add('headshot-missing')">`
    : "";
  return `<span class="${className}${url ? " has-image" : " headshot-missing"}" role="img" aria-label="${html(name)} headshot"><span class="headshot-initials">${fallback}</span>${image}</span>`;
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

function staticDynastyPayload(base, url) {
  const params = url.searchParams;
  const includeProspects = params.get("include_prospects") !== "false";
  const position = (params.get("position") || "ALL").toUpperCase();
  const search = (params.get("q") || "").trim().toLowerCase();
  const sort = params.get("sort") || "value";
  let rows = (base.rows || []).filter((row) => includeProspects || row.asset_type !== "prospect");
  if (position !== "ALL") rows = rows.filter((row) => String(row.position || "").toUpperCase() === position);
  if (search) rows = rows.filter((row) => `${row.athlete_name || ""} ${row.team_name || row.school || ""}`.toLowerCase().includes(search));
  const sortColumns = { y1: "predicted_y1", ceiling: "prospect_ceiling", market_average: "market_average_rank", position: "position", name: "athlete_name" };
  if (sort.startsWith("market_")) {
    const marketColumn = sort === "market_average" ? "market_average_rank" : `${sort}_rank`;
    rows.sort((a, b) => staticCompare(a[marketColumn], b[marketColumn], true));
  } else if (sort === "position" || sort === "name") rows.sort((a, b) => String(a[sortColumns[sort]] || "").localeCompare(String(b[sortColumns[sort]] || "")));
  else rows.sort((a, b) => staticCompare(a[sortColumns[sort] || "dynasty_value_points"], b[sortColumns[sort] || "dynasty_value_points"], false));
  return { ...base, total: rows.length, rows: rows.slice(0, 1000) };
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

async function staticRequest(path, options = {}) {
  const url = staticParamURL(path);
  if (options.method && options.method.toUpperCase() === "POST") {
    if (url.pathname === "/api/league-state") return { saved: false, local_only: true };
    throw new Error("This workspace action is available in the local app only.");
  }
  if (url.pathname.startsWith("/api/prospect/") || url.pathname.startsWith("/api/profile/")) return staticProfile(url.pathname);
  if (url.pathname === "/api/summary") return staticJSON("summary.json");
  if (url.pathname === "/api/market-sources") return staticJSON("market-sources.json");
  if (url.pathname === "/api/league-state") return { exists: false, state: null, local_only: true };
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
  if (url.pathname === "/api/players") return staticPlayersPayload(await staticJSON("players.json"), url);
  throw new Error("This public build does not expose that workspace endpoint.");
}

async function request(path, options = {}) {
  if (staticSite) return staticRequest(path, options);
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Request failed.");
  return payload;
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  window.clearTimeout(showToast.timeout);
  showToast.timeout = window.setTimeout(() => toast.classList.remove("show"), 2600);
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

function setMode(mode) {
  state.mode = mode;
  $$("[data-mode]").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
    button.setAttribute("aria-selected", button.dataset.mode === mode ? "true" : "false");
  });
  $("#prospect-view").classList.toggle("hidden", mode !== "prospects");
  $("#dynasty-view").classList.toggle("hidden", mode !== "dynasty");
  $("#manager-view").classList.toggle("hidden", mode !== "manager");
  $("#archive-view").classList.toggle("hidden", mode !== "archive");
  $("#topbar-context").textContent = mode === "prospects" ? "ROOKIE BOARD" : mode === "dynasty" ? "DYNASTY RANKINGS" : mode === "manager" ? "TEAM MANAGER" : "PLAYER ARCHIVE";
  if (mode === "prospects") loadProspects();
  else if (mode === "dynasty") loadDynasty();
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
  const useful = player.probability_hgb_useful_if_active_y1 ?? player.probability_hgb_useful_y3;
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
    <td class="player-cell" data-label="Prospect"><div class="player-cell-inner">${playerHeadshot(player)}<div class="player-cell-copy"><strong>${html(player.athlete_name)}</strong><span>${html(player.school || "Unknown school")}</span><small>${html(player.profile_cluster || "no profile cluster")} · ${html(experience)} ${rowFlagMarkup(player)}</small></div></div></td>
    <td class="position-cell" data-label="Position"><b>${html(player.position)}</b></td>
    <td class="snapshot-cell" data-label="Snapshot"><strong>${stage}</strong><small>${html(player.snapshot_label || "current snapshot")}</small></td>
    <td class="production-cell" data-label="Production"><strong>${number(player.current_fp_per_game, 1)} FP/G</strong><small>${prospectProductionLine(player)}</small><small>${number(player.career_fp_per_game, 1)} career · ${number(player.current_games)} games</small></td>
    <td class="usage-cell" data-label="Yard share / usage"><strong>${percent(share)} ${shareLabel}</strong><small>${number(player.current_opportunity_per_game, 1)} opp/G · ${percent(player.current_team_opportunity_share)} team opp</small></td>
    <td class="efficiency-cell" data-label="Advanced"><strong>${number(player.current_position_epa_per_play, 2)} EPA/play</strong><small>${percent(player.current_explosive_rate)} explosive · ${number(player.current_explosive_plays)}/${number(player.current_explosive_denominator)} plays</small><small>${number(efficiency, 1)} ${efficiencyLabel} · ${shareTrend(player.share_trend)}</small></td>
    <td class="context-cell" data-label="Team context"><strong>FPI ${number(player.team_fpi, 1)}</strong><small>${number(player.team_epa_offense, 1)} off EPA · ${percent(player.team_pass_rate)} pass rate</small></td>
    <td class="score-cell model-score" data-label="Model grade"><strong>${modelPrimary}</strong><small>${modelSecondary}</small><small>${number(player.predicted_snapshot_expected_ppg_3yr, 1)} expected fantasy points / game · ${grade(player.fantasy_grade_ceiling)} upside</small></td>
    <td class="prob-cell" data-label="Entry / useful"><strong>${percent(entry)}</strong><small>use ${percent(useful)} · ${html(player.uncertainty_band || "Unknown")}</small></td>
    <td class="tier-cell" data-label="Tier"><span class="tier-tag ${tier}">${html(player.board_tier || "Monitor")}</span><small>${html(player.board_signal || "No signal")}</small></td>
  </tr>`;
}

function renderProspectTable(rows) {
  if (!rows.length) {
    $("#prospect-grid").innerHTML = "";
    return;
  }
  const entryHeader = "3YR ENTRY / USEFUL";
  const combinedView = rows.some((row) => row.rank_scope === "combined eligible pool");
  const snapshotBoard = rows.some((row) => row.is_snapshot_model);
  const gradeHeader = snapshotBoard ? "BOARD SCORE" : combinedView ? "COMBINED MODEL" : "MODEL";
  const gradeSubheader = snapshotBoard ? "0–100 RANK DRIVER" : "MODEL GRADE";
  const header = (label, sort, sublabel, title = label) => {
    const active = state.prospectSort === sort;
    const direction = active ? state.prospectSortDirection : "";
    const arrow = active ? direction === "asc" ? "↑" : "↓" : "↕";
    const ariaSort = active ? direction === "asc" ? "ascending" : "descending" : "none";
    return `<th aria-sort="${ariaSort}" title="${html(title)}"><button class="table-sort-button prospect-sort-button${active ? " is-active" : ""}" type="button" data-prospect-sort="${html(sort)}"><span class="market-heading-name">${html(label)}</span><small class="market-heading-key">${html(sublabel)}</small><i aria-hidden="true">${arrow}</i></button></th>`;
  };
  $("#prospect-grid").innerHTML = `<table class="prospect-table rolling-table"><thead><tr>${header("RANK", "grade", "BOARD RANK", "Sort by board rank")}${header("PROSPECT", "name", "PLAYER NAME", "Sort alphabetically by player name")}${header("POS", "position", "POSITION", "Sort by position")}${header("SNAPSHOT", "snapshot", "MODEL STAGE", "Sort by snapshot stage")}${header("PRODUCTION", "fp_per_game", "FP / GAME", "Sort by current college fantasy points per game")}${header("YARD SHARE / USAGE", "share", "TEAM YARDS %", "Sort by position-adjusted share of team passing, rushing, or receiving yards")}${header("ADVANCED", "epa_play", "EPA / PLAY", "Sort by position-adjusted EPA/play; explosive rate is shown in the cell")}${header("TEAM CONTEXT", "team_fpi", "TEAM FPI", "Sort by team FPI")}${header(gradeHeader, "model_grade", gradeSubheader, snapshotBoard ? "Sort by the score that drives the rolling board rank" : "Sort by model grade")}${header("3YR ENTRY / USEFUL", "entry", "ENTRY PROBABILITY", "Sort by three-year entry probability")}${header("TIER", "tier", "BOARD TIER", "Sort by board tier")}</tr></thead><tbody>${rows.map(prospectTableRow).join("")}</tbody></table>`;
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

async function loadProspects() {
  const requestId = ++state.activeRequest;
  $("#prospect-grid").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Loading rolling snapshot rows…</span></div>`;
  const query = new URLSearchParams({ season: state.prospectSeason, pipeline: state.prospectPipeline, snapshot_stage: state.prospectSnapshotStage, pool: state.prospectPool, position: state.prospectPosition, tier: state.prospectTier, model: state.prospectModel, sort: state.prospectSort, direction: state.prospectSortDirection, metric: state.prospectMetric, metric_min: state.prospectMetricMin, volume_field: state.prospectVolumeField, volume_min: state.prospectVolumeMin, q: state.prospectSearch });
  try {
    const payload = await request(`/api/prospects?${query}`);
    if (requestId !== state.activeRequest) return;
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
    renderBoardMetrics(payload);
    renderBoardAnalytics(payload.rows || []);
    renderProspectTable(payload.rows || []);
    $("#prospect-empty").classList.toggle("hidden", Boolean(payload.rows?.length));
  } catch (error) {
    $("#prospect-grid").innerHTML = `<div class="error-state"><strong>Board unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

function marketSourceLabels(sources) {
  const labels = {
    dynastyprocess: "DynastyProcess",
    fantasypros: "FantasyPros",
    fantasycalc: "FantasyCalc",
    dynastynerds: "Dynasty Nerds",
  };
  return (sources || []).map((source) => labels[source] || source);
}

function marketSourceLabel(source) {
  return marketSourceLabels([source])[0] || source;
}

function signedDelta(value) {
  const parsed = numeric(value);
  return parsed === null ? "—" : `${parsed >= 0 ? "+" : ""}${number(parsed, 0)}`;
}

function marketRankCell(asset, source = null) {
  const average = !source;
  const rankKey = average ? "market_average_rank" : `market_${source}_rank`;
  const valueKey = average ? "market_average_value" : `market_${source}_value`;
  const modelDeltaKey = average ? "market_model_rank_delta" : `market_${source}_model_delta`;
  const averageDeltaKey = average ? null : `market_${source}_average_delta`;
  const rank = numeric(asset[rankKey]);
  const value = numeric(asset[valueKey]);
  const modelDelta = signedDelta(asset[modelDeltaKey]);
  const averageDelta = averageDeltaKey ? signedDelta(asset[averageDeltaKey]) : null;
  const secondary = [
    value === null ? null : `${number(value)} val`,
    `Δ model ${modelDelta}`,
    averageDelta === null ? null : `Δ avg ${averageDelta}`,
  ].filter(Boolean).join(" · ");
  return `<td class="score-cell market-score" data-label="${html(average ? "Market average" : marketSourceLabel(source))}" data-market-sort="${rank === null ? "" : rank}"><strong>${rank === null ? "—" : `#${number(rank)}`}</strong><small>${secondary || "no match"}</small></td>`;
}

function marketHeader(label, sortKey, sublabel) {
  return `<th class="market-heading" title="${html(label)}"><button class="table-sort-button" type="button" data-dynasty-sort="${html(sortKey)}"><span class="market-heading-name">${html(label)}</span><small class="market-heading-key">${html(sublabel)}</small><i aria-hidden="true">↕</i></button></th>`;
}

function syncMarketSourceControls(statuses = state.marketSourceStatus) {
  const statusBySource = Object.fromEntries((statuses || []).map((item) => [item.source, item]));
  $$('[data-market-source]').forEach((input) => {
    const item = statusBySource[input.dataset.marketSource];
    input.disabled = Boolean(item && !item.available);
    input.title = item?.available ? `${item.rows} rows · ${item.format || "format not tagged"} · ${item.as_of || "snapshot loaded"}` : item?.warning || (item ? `Missing ${item.path}` : "Optional local snapshot");
    input.checked = state.dynastyMarketSources.includes(input.dataset.marketSource);
  });
  $("#dynasty-sort")?.querySelectorAll("option[value^='market_']").forEach((option) => {
    if (option.value === "market_average") {
      option.disabled = !(statuses || []).some((item) => item.available);
      return;
    }
    const source = option.value.replace("market_", "");
    option.disabled = Boolean(statusBySource[source] && !statusBySource[source].available);
  });
}

function renderMarketSourceNote(payload = {}) {
  const market = payload.market || {};
  const requested = market.requested_sources || state.dynastyMarketSources;
  const statuses = market.source_status || state.marketSourceStatus || [];
  const statusBySource = Object.fromEntries(statuses.map((item) => [item.source, item]));
  if (!requested.length) {
    $("#market-source-note").textContent = "Choose source snapshots to compare against the model.";
    return;
  }
  const loaded = requested.filter((source) => statusBySource[source]?.available);
  const missing = requested.filter((source) => !statusBySource[source]?.available);
  const loadedText = loaded.length ? `${market.matched_assets || 0} matched assets · ${marketSourceLabels(loaded).join(" + ")}` : "no selected snapshots loaded";
  const missingText = missing.length ? ` · missing ${marketSourceLabels(missing).join(", ")}` : "";
  const attributionText = loaded.includes("fantasycalc") ? " · FantasyCalc attribution: fantasycalc.com" : "";
  const deltaText = loaded.length ? " · positive Δ = market ranks higher than model" : "";
  $("#market-source-note").textContent = loadedText + missingText + deltaText + attributionText;
}

function renderDynastyMetrics(payload) {
  const stats = payload.view_stats || {};
  const summary = payload.summary || {};
  const market = payload.market || {};
  const metrics = [
    ["ASSETS IN VIEW", payload.total, "shared ranking population", ""],
    ["NFL PLAYERS", stats.nfl_players, "active roster / game rows", "active-metric"],
    ["PROSPECTS", stats.prospects, "current class included", "ceiling-metric"],
    ["AVG VALUE", score(stats.avg_value), "weighted future full PPR", "risk-metric"],
    ["AVG Y1", score(stats.avg_y1), "near-term full PPR", ""],
    ["ELITE ASSETS", stats.elite_assets, "90th percentile value", ""],
  ];
  if (market.requested_sources?.length) {
    metrics.push(
      ["MARKET MATCH", percent(market.coverage), `${market.matched_assets || 0} matched assets`, "active-metric"],
      ["MEDIAN GAP", market.mean_gap === null || market.mean_gap === undefined ? "—" : `${market.mean_gap >= 0 ? "+" : ""}${number(market.mean_gap * 100, 0)}%`, "market percentile − model", market.mean_gap >= 0 ? "risk-metric" : "ceiling-metric"],
    );
  }
  $("#dynasty-metrics").innerHTML = metrics.map(([label, value, note, tone]) => `<div class="metric-card ${tone}"><span class="metric-label">${label}</span><strong>${value ?? "—"}</strong><small>${note}</small></div>`).join("");
  renderMarketSourceNote(payload);
  return summary;
}

function dynastyTableRow(asset, marketSources = []) {
  const prospect = asset.asset_type === "prospect";
  const typeLabel = prospect ? "PROSPECT" : "NFL PLAYER";
  const typeClass = prospect ? "prospect" : "nfl";
  const detailId = asset.profile_id || asset.player_id;
  const status = prospect && asset.status === "capital_available" ? `R${number(asset.draft_round)} · P${number(asset.draft_pick)}` : prospect ? "pre-draft" : (asset.status || "active");
  const gradeContext = prospect
    ? `rookie ${grade(asset.rookie_conditional_grade)} · ${percent(asset.rookie_entry_probability)} entry`
    : `pos ${number(asset.position_grade, 1)}`;
  const liveSignal = prospect
    ? `${html(asset.uncertainty_band || "Unknown")} uncertainty`
    : `${number(asset.smoothed_age_adjusted_ppr_per_game, 1)} PPG smoothed · age ${number(asset.current_age, 1)}`;
  const liveContext = prospect
    ? `ceil ${grade(asset.ceiling_grade)}`
    : `Y1 ${number(asset.predicted_y1_ppg_low, 1)}–${number(asset.predicted_y1_ppg_high, 1)} PPG · ${percent(asset.availability_rate)} avail · ${html(asset.uncertainty_band || "Unknown")}`;
  const marketCells = marketSources.length
    ? `${marketRankCell(asset)}${marketSources.map((source) => marketRankCell(asset, source)).join("")}`
    : "";
  return `<tr class="prospect-row dynasty-row" data-dynasty-id="${html(asset.asset_id)}" data-dynasty-type="${html(asset.asset_type)}" data-profile-id="${html(detailId)}" data-dynasty-season="${html(asset.class_season || state.dynastyProspectSeason)}" tabindex="0">
    <td class="rank-cell" data-label="Rank"><strong>#${number(asset.dynasty_rank)}</strong><small>${html(asset.position)} ${number(asset.position_rank)}</small></td>
    <td class="player-cell" data-label="Asset / team"><div class="player-cell-inner">${playerHeadshot(asset)}<div class="player-cell-copy"><strong>${html(asset.athlete_name)}</strong><span>${html(asset.team || "Unknown team")} · ${prospect ? `${calendarYear(asset.class_season)} class` : `${number(asset.experience_years)} NFL years`}</span><small>${html(status)}</small></div></div></td>
    <td class="position-cell" data-label="Position"><b>${html(asset.position)}</b></td>
    <td class="asset-type-cell" data-label="Type"><span class="asset-type-tag ${typeClass}">${typeLabel}</span><small>${html(asset.dynasty_tier || "—")}</small></td>
    <td class="score-cell active-score" data-label="Dynasty grade"><strong>${grade(asset.dynasty_grade)}</strong><small>${gradeContext}</small></td>
    <td class="score-cell risk-score" data-label="Value points"><strong>${score(asset.dynasty_value_points)}</strong><small>Y1 ${score(asset.predicted_y1)}</small></td>
    <td class="score-cell" data-label="Y2 / Y3"><strong>${score(asset.predicted_y2)}</strong><small>Y3 ${score(asset.predicted_y3)}</small></td>
    ${marketCells}<td class="score-cell ceiling-score" data-label="Live signal"><strong>${liveSignal}</strong><small>${liveContext}</small></td>
  </tr>`;
}

function renderDynastyTable(rows, market = {}) {
  if (!rows.length) {
    $("#dynasty-grid").innerHTML = "";
    return;
  }
  const available = new Set(market.available_sources || []);
  const marketSources = (market.requested_sources || state.dynastyMarketSources).filter((source) => available.has(source));
  const marketHeaders = marketSources.length
    ? `${marketHeader("Market avg", "market_average", "avg rank · Δ model")}${marketSources.map((source) => marketHeader(marketSourceLabel(source), `market_${source}`, "rank · Δ model · Δ avg")).join("")}`
    : "";
  $("#dynasty-grid").innerHTML = `<table class="prospect-table dynasty-table"><thead><tr><th>Rank</th><th>Asset / team</th><th>Pos</th><th>Type</th><th>Dynasty grade</th><th>Value points</th><th>Y2 / Y3</th>${marketHeaders}<th>Live signal</th></tr></thead><tbody>${rows.map((row) => dynastyTableRow(row, marketSources)).join("")}</tbody></table>`;
}

async function loadDynasty() {
  const requestId = ++state.activeRequest;
  $("#dynasty-grid").innerHTML = `<div class="loading-state"><span class="loader"></span><span>Loading combined value board…</span></div>`;
  const query = new URLSearchParams({
    season: state.dynastySeason,
    prospect_season: state.dynastyProspectSeason,
    include_prospects: state.dynastyIncludeProspects ? "true" : "false",
    prospect_model: state.dynastyPostDraft ? "post_draft" : "pre_draft",
    market_sources: state.dynastyMarketSources.join(","),
    position: state.dynastyPosition,
    sort: state.dynastySort,
    q: state.dynastySearch,
  });
  try {
    const payload = await request(`/api/dynasty?${query}`);
    if (requestId !== state.activeRequest) return;
    const summary = renderDynastyMetrics(payload);
    $("#topbar-context").textContent = "DYNASTY RANKINGS";
    $("#board-model-label").textContent = "LIVE NFL EWMA + AGE CURVE / PROSPECTS";
    $("#dynasty-count").textContent = number(payload.total);
    const activeAsOf = `NFL ${summary.active_season}${summary.active_week ? ` Week ${summary.active_week}` : ""}`;
    $("#dynasty-mode-note").textContent = !state.dynastyIncludeProspects
      ? `${activeAsOf} · prospects excluded`
      : summary.prospect_model_effective === "post_draft"
        ? `${activeAsOf} + ${summary.prospect_season} prospects · draft capital included`
        : summary.prospect_model_effective === "rolling_snapshot"
          ? `${activeAsOf} + ${summary.prospect_season} prospects · rolling snapshot rookie signal`
        : state.dynastyPostDraft
          ? `${activeAsOf} + ${summary.prospect_season} prospects · no capital-scored class artifact; using pre-draft V5`
          : `${activeAsOf} + ${summary.prospect_season} prospects · pre-draft V5 prospect signal`;
    renderDynastyTable(payload.rows || [], payload.market || {});
    $("#dynasty-empty").classList.toggle("hidden", Boolean(payload.rows?.length));
  } catch (error) {
    $("#dynasty-grid").innerHTML = `<div class="error-state"><strong>Dynasty board unavailable.</strong><span>${html(error.message)}</span></div>`;
    showToast(error.message);
  }
}

async function loadMarketSourceStatus() {
  try {
    const payload = await request("/api/market-sources");
    state.marketSourceStatus = payload.sources || [];
    syncMarketSourceControls(state.marketSourceStatus);
  } catch (error) {
    syncMarketSourceControls([]);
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
  const marketSources = (payload.trade_market?.sources || []).map((source) => source.toUpperCase());
  const marketSourceNote = marketSources.length ? `${marketSources.length} MARKET SOURCE${marketSources.length === 1 ? "" : "S"}` : "MODEL PROXY";
  const assetLabel = (asset) => asset.asset_type === "pick" ? (asset.label || asset.athlete_name || "Future pick") : (asset.athlete_name || "Asset");
  const assetNames = (assets) => (assets || []).map(assetLabel).join(", ");
  const packageModelValue = (assets) => (assets || []).reduce((total, asset) => total + (numeric(asset.model_value) || 0), 0);
  const packageMarketValue = (assets) => (assets || []).reduce((total, asset) => total + (numeric(asset.market_value) || 0), 0);
  $("#manager-trades").innerHTML = trades.length
    ? trades.slice(0, 6).map((trade) => {
      const give = trade.give_assets || (Array.isArray(trade.give) ? trade.give : trade.give ? [trade.give] : []);
      const receive = trade.receive_assets || (Array.isArray(trade.receive) ? trade.receive : trade.receive ? [trade.receive] : []);
      const giveModel = packageModelValue(give);
      const receiveModel = packageModelValue(receive);
      const giveMarket = packageMarketValue(give);
      const receiveMarket = packageMarketValue(receive);
      const marketDelta = numeric(trade.market_value_delta);
      const modelDelta = numeric(trade.model_value_delta);
      const marketProxy = numeric(trade.market_proxy_count);
      const marketFairness = numeric(trade.market_fairness) ?? numeric(trade.fairness);
      const activeY1 = numeric(trade.active_delta_y1);
      const activeY3 = numeric(trade.active_delta_y3);
      return `<article class="trade-card"><div class="trade-card-head"><span>WITH ${html(trade.partner_team_name)}</span><span>${give.length}-for-${receive.length} · ${number(marketFairness === null ? null : marketFairness * 100, 0)}% FAIR · ${marketSourceNote}</span></div><div class="trade-flow"><div class="trade-side"><span class="trade-side-label">GIVE ${give.length}</span><strong>${html(assetNames(give))}</strong><small>MODEL ${number(giveModel, 1)} · MARKET ${number(giveMarket, 1)}</small></div><span class="trade-arrow">↔</span><div class="trade-side receive-side"><span class="trade-side-label">GET ${receive.length}</span><strong>${html(assetNames(receive))}</strong><small>MODEL ${number(receiveModel, 1)} · MARKET ${number(receiveMarket, 1)}</small></div></div><p>${html(trade.rationale)}</p><div class="trade-meta"><span>MODEL EDGE ${modelDelta === null ? "—" : `${modelDelta >= 0 ? "+" : ""}${number(modelDelta, 1)}`}</span><span>MARKET Δ ${marketDelta === null ? "—" : `${marketDelta >= 0 ? "+" : ""}${number(marketDelta, 1)}`}${marketProxy ? ` · ${marketProxy} PROXY` : ""}</span><span>Y1 ${activeY1 === null ? "—" : `${activeY1 >= 0 ? "+" : ""}${score(activeY1)}`} · Y3 ${activeY3 === null ? "—" : `${activeY3 >= 0 ? "+" : ""}${score(activeY3)}`}</span></div></article>`;
    }).join("")
    : "<div class=\"manager-finder-empty\">No model-positive, market-fair packages cleared the trade filters.</div>";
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
    $("#manager-trade-status").textContent = payload.trade_analysis_deferred ? "REFRESHING MARKET…" : "MODEL EDGE / MARKET FAIR";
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
      $("#manager-trade-status").textContent = "MARKET REFRESH FAILED";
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
    <table class="model-table"><thead><tr><th>WINDOW</th><th>PROJECTED PPR</th><th>RISK-ADJUSTED</th><th>UPSIDE</th><th>NFL ENTRY</th><th>${rolling ? "3YR OUTCOME" : "USEFUL / ACTIVE"}</th></tr></thead><tbody>${horizonRows(model, prospect)}</tbody></table>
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
  return `<section id="profile-${prefix}" class="profile-section wr-sidecar-section"><div class="profile-section-head"><div><span class="eyebrow">${role} PLAYSTYLE</span><h3>${html(styleLabel)}</h3></div><span class="profile-section-tag">STYLE SIDECAR</span></div><div class="wr-style-lede"><div><p>${html(styleDescription)}</p><div class="wr-style-tags">${tagMarkup}</div></div><div class="wr-style-context"><span>USAGE CONTEXT</span><strong>${html(String(sidecar[sidecarField("usage_tier")] || "unknown").toUpperCase())}</strong><small>${number(sidecar[sidecarField("usage_score")], 0)}th percentile ${html(usageNote)}</small></div></div><div class="wr-style-axis-grid">${axisMarkup}</div><div class="wr-sidecar-kpis"><div><span>PROFILE ENTRY</span><strong>${percent(sidecar[sidecarField("role_blended_entry_rate")])}</strong><small>${number(sidecar[sidecarField("role_blended_outcome_n")])} historical outcomes</small></div><div><span>PROFILE USEFUL</span><strong>${percent(sidecar[sidecarField("role_blended_useful_rate")])}</strong><small>${number(sidecar[sidecarField("role_blended_useful_lift")], 2)}× average</small></div><div><span>PROFILE FAILURE</span><strong>${percent(sidecar[sidecarField("role_blended_failure_rate")])}</strong><small>historical rate</small></div><div><span>PROFILE 3YR PPR</span><strong>${number(sidecar[sidecarField("role_blended_expected_3yr_ppr")], 0)}</strong><small>${number(sidecar[sidecarField("role_blended_expected_3yr_ppg")], 1)} PPG average</small></div></div><div class="wr-sidecar-meta"><span>SUPPORT ${number(sidecar[sidecarField("cluster_support_n")])}</span><span>${number(metrics.selected_cluster_count || metrics.cluster_count)} STYLE PROFILES · SILHOUETTE ${number(metrics.selected_silhouette_score, 2)}</span><span>CONFIDENCE ${html(String(sidecar[sidecarField("style_confidence")] || "unknown").toUpperCase())}</span><span>MEMBERSHIP ${percent(sidecar[sidecarField("cluster_membership_max")])}${warning}</span></div>${membershipMarkup}<div class="wr-sidecar-table"><div class="wr-sidecar-table-head"><span>MEASURE</span><span>PLAYER</span><span>PROFILE AVG</span></div>${measures}</div></section>`;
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
  return `<section id="profile-snapshot" class="profile-section rolling-snapshot-profile"><div class="profile-section-head"><div><span class="eyebrow">ROOKIE OUTLOOK</span><h3>Current evidence</h3></div><span class="profile-section-tag">${html(snapshotLabel)}</span></div>${rollingGradeContext(prospect, model)}<div class="snapshot-kpi-grid"><div class="snapshot-kpi production"><span>COLLEGE FANTASY / G</span><strong>${number(value("current_fp_per_game"), 1)}</strong><small>${number(careerFp, 1)} career average · ${number(collegeGames)} games</small></div><div class="snapshot-kpi"><span>USAGE / G</span><strong>${number(value("current_opportunity_per_game"), 1)}</strong><small>${number(value("current_opportunity"))} current opportunities</small></div><div class="snapshot-kpi advanced"><span>EPA / PLAY</span><strong>${number(value("current_position_epa_per_play"), 2)}</strong><small>${html(prospect.position)} adjusted</small></div><div class="snapshot-kpi advanced"><span>EXPLOSIVE RATE</span><strong>${percent(value("current_explosive_rate"))}</strong><small>${number(value("current_explosive_plays"))}/${number(value("current_explosive_denominator"))} plays used</small></div><div class="snapshot-kpi"><span>TEAM YARD SHARE</span><strong>${percent(share)}</strong><small>${html(shareLabel)} · ${percent(value("current_team_opportunity_share"))} team usage</small></div></div><div class="snapshot-detail-grid"><div><span class="eyebrow">TEAM ENVIRONMENT</span><strong>FPI ${number(value("team_fpi"), 1)}</strong><small>${number(value("team_epa_offense"), 1)} offensive efficiency · ${percent(value("team_pass_rate"))} pass rate</small></div><div><span class="eyebrow">RECRUITING</span><strong>${number(value("recruiting_stars"), 1)} stars</strong><small>composite ${number(value("recruiting_composite"), 1)} · national #${number(value("recruiting_national_rank"))}</small></div></div></section>`;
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

function renderProfile(payload, prospectMode = false) {
  const profile = payload.profile || payload;
  const identity = profile.identity || {};
  const prospect = payload.prospect || {};
  const model = payload.model || {};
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
  const profileDescriptor = prospectMode
    ? `${calendarYear(prospect.class_season)} rookie outlook`
    : readableRole(identity.nfl_position, "college profile");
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
  const rolling = prospectMode && Boolean(prospect.is_snapshot_model || model.is_snapshot_model || payload.pipeline === "rolling");
  const rollingMarkup = rolling ? `${rollingSnapshotProfile(prospect, model)}${wrSidecarBlock(payload.wr_sidecar)}${rbSidecarBlock(payload.rb_sidecar)}` : "";
  const modelMarkup = prospectMode ? modelBlock(model, prospect) : "";
  const historicalComps = payload.historical_nfl_comps || profile.historical_nfl_comps || [];
  const historicalCompMeta = payload.historical_nfl_comp_meta || profile.historical_nfl_comp_meta || {};
  const compMarkup = prospectMode || historicalComps.length ? nflCompBlock(historicalComps, historicalCompMeta) : "";
  const heroGrade = prospectMode
    ? ""
    : `<div class="hero-grade"><span>LINKED NFL</span><strong>${nflRows.length}</strong><small>${nflRows.length === 1 ? "season" : "seasons"} in archive</small></div>`;
  const rankValue = prospectMode ? (value("board_rank") ? `#${number(value("board_rank"))}` : "—") : "ARCHIVE";
  const rankNote = prospectMode ? `${value("active_rank") ? `model #${number(value("active_rank"))}` : "not model-ranked"}` : `${number(career.college_seasons)} college seasons`;
  const profileFlags = flags.length ? `<div class="profile-flags">${flags.map((flag) => `<span>${html(flag)}</span>`).join("")}</div>` : "";
  const profileNavLinks = [
    rolling ? ["Overview", "profile-snapshot"] : null,
    modelMarkup ? ["Outlook", "profile-model"] : null,
    payload.wr_sidecar ? ["WR profile", "profile-wr"] : null,
    payload.rb_sidecar ? ["RB profile", "profile-rb"] : null,
    ["College", "profile-production"],
    compMarkup ? ["NFL comps", "profile-comps"] : null,
    ["Timeline", "profile-timeline"],
    ["NFL", "profile-nfl"],
  ].filter(Boolean).map(([label, id]) => `<a href="#${id}">${label}</a>`).join("");
  $("#detail-content").innerHTML = `<div class="profile-sheet"><header class="profile-hero"><div class="profile-hero-top"><div class="profile-topline"><span>PLAYER FILE</span><span>/</span><span>${html(position)}</span><span>/</span><span>${prospectMode ? `${calendarYear(prospect.class_season)} CLASS` : "HISTORICAL"}</span></div><span class="profile-source">${rolling ? "ROOKIE BOARD MODEL" : prospectMode ? html(modelLabel(value("primary_board_model"))) : "COLLEGE ARCHIVE"}</span></div><div class="profile-title-row"><div class="profile-identity">${profileHeadshot}<div><h2>${html(name)}</h2><p>${html(school)} · ${html(profileDescriptor)}</p></div></div><div class="profile-hero-scores">${heroGrade}<div class="profile-rank-block"><span>BOARD RANK</span><strong>${rankValue}</strong><small>${rankNote}</small></div></div></div><div class="profile-meta"><span>${prospectMode ? `${number(prospect.college_seasons)} college seasons` : `${number(career.college_seasons)} college seasons`}</span><span>${number(career.games)} college games</span><span>${nflRows.length ? `${nflRows.length} NFL seasons linked` : "No NFL production in record"}</span></div>${profileFlags}</header><nav class="profile-nav" aria-label="Profile sections"><span>JUMP TO</span>${profileNavLinks}</nav><main class="profile-body">
    ${rollingMarkup}
    ${modelMarkup}
    <section id="profile-production" class="profile-section production-section"><div class="profile-section-head"><div><span class="eyebrow">COLLEGE SIGNAL</span><h3>Production profile</h3></div><span class="profile-section-tag">CONTEXT ADJUSTED</span></div>${featureMarkup || `<p class="quiet-copy">No current model feature payload is available.</p>`}</section>
    ${compMarkup}
    <section id="profile-timeline" class="profile-section"><div class="profile-section-head"><div><span class="eyebrow">COLLEGE TIMELINE</span><h3>Season-by-season stats</h3></div><span class="profile-section-tag">${collegeRows.length} SEASONS</span></div><div class="season-stat-table-wrap"><table class="season-stat-table"><thead><tr><th>SEASON / SCHOOL</th><th>G</th><th>POSITION YARD SHARE</th><th colspan="6">PASSING</th><th colspan="5">RUSHING</th><th colspan="5">RECEIVING</th></tr><tr><th></th><th></th><th></th><th>ATT</th><th>YDS</th><th>TD</th><th>INT</th><th>Y/A · ADJ</th><th>EPA / ATT</th><th>ATT</th><th>YDS</th><th>TD</th><th>Y/C · ADJ</th><th>EPA / C</th><th>TGT</th><th>REC</th><th>YDS</th><th>TD</th><th>Y/T · ADJ</th><th>EPA / TGT</th></tr></thead><tbody>${collegeRows.map((row) => collegeRow(row, position)).join("")}</tbody></table></div></section>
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

function closeProfile() {
  $("#detail-overlay").classList.add("hidden");
  $("#detail-overlay").setAttribute("aria-hidden", "true");
  document.body.classList.remove("drawer-open");
}

function openDynastyProfile(row) {
  const profileId = row.dataset.profileId;
  if (!profileId || profileId === "nan") return;
  if (row.dataset.dynastyType === "prospect") openProfile(profileId, row.dataset.dynastySeason, state.dynastyPostDraft ? "post_draft" : "pre_draft");
  else openProfile(profileId);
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
  $("#dynasty-season").addEventListener("change", (event) => { state.dynastySeason = event.target.value; loadDynasty(); });
  $("#dynasty-prospect-season").addEventListener("change", (event) => { state.dynastyProspectSeason = event.target.value; loadDynasty(); });
  $("#dynasty-include-prospects").addEventListener("change", (event) => { state.dynastyIncludeProspects = event.target.checked; loadDynasty(); });
  $("#dynasty-post-draft").addEventListener("change", (event) => { state.dynastyPostDraft = event.target.checked; loadDynasty(); });
  $$('[data-market-source]').forEach((input) => input.addEventListener("change", (event) => {
    const source = event.target.dataset.marketSource;
    state.dynastyMarketSources = state.dynastyMarketSources.filter((item) => item !== source);
    if (event.target.checked) state.dynastyMarketSources.push(source);
    loadDynasty();
  }));
  $("#dynasty-position").addEventListener("change", (event) => { state.dynastyPosition = event.target.value; loadDynasty(); });
  $("#dynasty-sort").addEventListener("change", (event) => { state.dynastySort = event.target.value; loadDynasty(); });
  $("#dynasty-search").addEventListener("input", (event) => { state.dynastySearch = event.target.value; window.clearTimeout(bindControls.dynastyTimer); bindControls.dynastyTimer = window.setTimeout(loadDynasty, 220); });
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
  $("#prospect-grid").addEventListener("keydown", (event) => { const row = event.target.closest("[data-prospect-id]"); if (row && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); openProfile(row.dataset.prospectId, row.dataset.prospectSeason); } });
  $("#dynasty-grid").addEventListener("click", (event) => {
    const sortButton = event.target.closest("[data-dynasty-sort]");
    if (sortButton) {
      state.dynastySort = sortButton.dataset.dynastySort;
      setSelectValue("dynasty-sort", state.dynastySort);
      loadDynasty();
      return;
    }
    const row = event.target.closest("[data-dynasty-id]");
    if (row) openDynastyProfile(row);
  });
  $("#dynasty-grid").addEventListener("keydown", (event) => { const row = event.target.closest("[data-dynasty-id]"); if (row && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); openDynastyProfile(row); } });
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
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeProfile(); if (event.key === "/" && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) { event.preventDefault(); (state.mode === "prospects" ? $("#prospect-search") : state.mode === "dynasty" ? $("#dynasty-search") : state.mode === "manager" ? $("#manager-search") : $("#history-search")).focus(); } });
}

async function boot() {
  bindControls();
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
      const updated = manifest.built_at ? new Date(manifest.built_at) : null;
      if (updated && !Number.isNaN(updated.getTime())) $("#site-updated").textContent = updated.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
    } catch (error) {
      // The board remains usable if the optional build manifest is unavailable.
    }
  }
  await loadMarketSourceStatus();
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
      $("#dynasty-prospect-season").innerHTML = summary.model_seasons.slice().reverse().map((season) => `<option value="${season}">${season}</option>`).join("");
      setSelectValue("dynasty-prospect-season", state.dynastyProspectSeason);
    }
    if (summary.active_model_season) {
      $("#dynasty-season").innerHTML = `<option value="${summary.active_model_season}">${summary.active_model_season}</option>`;
      setSelectValue("dynasty-season", state.dynastySeason);
    }
    await loadProspects();
  } catch (error) {
    showToast(error.message);
    $("#prospect-grid").innerHTML = `<div class="error-state"><strong>Dataset unavailable.</strong><span>${html(error.message)}</span></div>`;
  }
}

boot();
