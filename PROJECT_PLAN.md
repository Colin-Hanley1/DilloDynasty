# Dynasty Fantasy Football Rookie Model — Project Plan

## 1. Purpose

Build a reproducible PBP-to-player-feature system that ingests collegiate play-by-play, computes advanced player and team metrics, adjusts those metrics for opponent strength, and uses compact derived rows to produce dynasty fantasy football rookie prospect grades.

The initial product should answer:

> Given the information available before or immediately after the NFL Draft, how strong is this rookie prospect for dynasty fantasy football, and what evidence supports the grade?

The system should support quarterbacks, running backs, wide receivers, and tight ends, while allowing each position to use a different feature set and model. Its central data product is not a permanent play-level warehouse; it is a versioned, compact row for each player-season-team, plus the smallest supporting opponent/team tables needed to reproduce and audit the adjustment.

## 2. Recommended product scope

### Version 1: pre-draft rookie evaluation

Use information available before the NFL Draft:

- Collegiate production and usage across the player’s career.
- Age, class year, games played, and experience.
- Athletic testing where available.
- Recruiting context, if a reliable and consistently available source can be licensed or collected.
- Competition and team context where measurable.

Do not mix post-draft information into the pre-draft grade. NFL draft capital, landing spot, depth chart, and offensive environment should be modeled as a separate post-draft adjustment or a separate post-draft grade.

### Version 1.1: post-draft dynasty value

Add:

- Draft round and pick.
- Team and offensive environment.
- Depth-chart opportunity and likely role.
- Contract, roster, and teammate context where practical.

Keep the pre-draft grade intact so the system can distinguish talent from situation and evaluate whether the model or the draft market was more informative.

### Out of scope initially

- Live lineup advice.
- Waiver-wire recommendations.
- Individual player medical diagnosis.
- A single model shared across all positions without position-specific validation.
- Claims that a grade is a precise probability of NFL success unless it has been calibrated and validated as one.

### Core storage principle

Play-by-play is an input and computation stream. Process it in chunks, update aggregate state, and materialize compact derived rows. Do not retain a full normalized PBP table in the primary working dataset unless a later research need justifies the storage cost.

The durable output should normally include:

- One `player_season_team` row per player, season, team, and position, plus an optional all-teams rollup for transfers.
- One `team_season_opponent_strength` row per team, season, phase, and metric family.
- One `team_fpi_end_of_year` row per covered team and completed season.
- Optional compact `player_game` rows only when needed for validation, trend analysis, or a research question.
- Source manifests, schema versions, feature definitions, and quality summaries.

Raw PBP may be retained in a separate cold/archive location or re-fetchable source cache, but it should not be required for ordinary model scoring.

## 3. Definition of success

The first useful release should:

1. Stream or chunk-ingest repeatable collegiate PBP for multiple seasons.
2. Produce opponent-strength adjusted player-season rows without storing every play in the primary dataset.
3. Produce one documented feature snapshot per prospect from those rows.
4. Generate position-specific grades, ranks, confidence levels, and explanations.
5. Evaluate prospects against out-of-sample NFL fantasy outcomes.
6. Prevent future information from leaking into historical evaluations, especially through opponent ratings.
7. Make it easy to add a new season or class with one documented command or workflow.

The model should be judged primarily by whether it improves rookie dynasty decisions over simple baselines, not by in-sample fit.

## 4. Key modeling decisions

### 4.1 Define the outcome before choosing the model

Use several outcomes instead of one ambiguous definition of “success.” Recommended initial targets:

- **Early career production:** fantasy points per game and total fantasy points in seasons 1–3.
- **Fantasy starter caliber:** whether the player reaches a position-specific fantasy starter threshold in any of the first three seasons.
- **Peak outcome:** best single-season finish in the first three seasons.
- **Durability/opportunity:** games played, games started, and meaningful offensive participation where data is available.
- **Dynasty value proxy:** a weighted combination of age-adjusted production, fantasy finish, and multi-year usability.

Choose one primary target for ranking and retain the others for diagnostics. The target should specify the fantasy scoring format, such as half-PPR, full PPR, or 4-point passing touchdowns. The scoring format must be a configuration value rather than a hidden assumption.

### 4.2 Use position-specific models

Quarterbacks, running backs, wide receivers, and tight ends have different development curves, workloads, and fantasy scoring distributions. Start with separate models and separate feature validation for each position.

### 4.3 Separate talent, opportunity, and market value

Maintain separate components:

- **Prospect grade:** pre-draft talent and probability of fantasy starter-caliber NFL production.
- **Situation adjustment:** draft capital, team, depth chart, and offensive environment.
- **Market comparison:** consensus rookie ADP or rankings, if available.

The final dynasty recommendation can combine these components, but the underlying values should remain visible.

### 4.4 Prefer calibrated tiers over false precision

Return a numeric score for sorting, but communicate results using tiers such as Elite, Strong, Developmental, Fringe, and Avoid/Insufficient Evidence. Add an uncertainty or confidence field based on data completeness, historical support, and model disagreement.

## 5. Data acquisition and source strategy

### 5.1 Data categories

The ingestion layer should be designed around these categories:

| Category | Examples of fields | Required for V1? |
|---|---|---:|
| Player identity | Name, position, school, class, birth date, player ID | Yes |
| Career participation | Season, games, starts, team, class year | Yes |
| Play-by-play | Game, drive, play type, offense, defense, players, yards, score state, penalties, outcome values | Yes |
| Team/game context | Opponent, home/away/neutral, date, possession, score differential, pace, weather where available | Yes |
| Passing | Attempts, completions, yards, touchdowns, interceptions, sacks | QB |
| Rushing | Attempts, yards, touchdowns, targets/receptions if available | Yes |
| Receiving | Targets, receptions, yards, touchdowns, first downs if available | RB/WR/TE |
| Efficiency | EPA, success rate, explosive plays, yards per attempt, yards per route/target if available | Preferred |
| Usage | Market share, red-zone usage, slot/outside alignment, rushing share | Preferred |
| Athletic testing | Height, weight, forty, agility, jumps, combine/pro-day source | Preferred |
| Context | Team strength, conference, teammates, games missed | Preferred |
| NFL outcomes | Draft, roster, snaps, touches, fantasy points, injuries where available | Required for training/evaluation |

### 5.2 Source hierarchy

Use a source hierarchy rather than coupling the project to one website:

1. Structured, redistributable historical datasets with stable identifiers.
2. Official league, school, or event data where permitted.
3. Well-documented public data sources with clear terms of use.
4. Manual review or controlled extraction for missing fields.

Before implementation, record each source’s coverage, update cadence, terms of use, rate limits, fields, and stable identifiers. Store the source URL or source record for every imported observation when practical.

The system should fail clearly when a source changes schema or becomes unavailable. Silent partial ingestion is unacceptable.

### 5.3 Identity resolution

Player identity is a core risk. Create a canonical player table with:

- Internal `player_id`.
- Source-specific IDs.
- Normalized name.
- School history.
- Position history.
- Class and draft year.
- Birth date when available.
- Data-quality flags.

Use deterministic matching first, then a review queue for ambiguous matches. Never rely on player name alone for joins.

### 5.4 Raw, normalized, and feature layers

Use four logical layers, with different storage policies:

1. **Source/cache:** source files or responses, with retrieval date, checksum, and source version. Keep outside the primary feature store when storage is constrained.
2. **Streaming PBP state:** temporary chunk-level aggregation state keyed by game, team, opponent, player, and metric family. Delete or compact it after successful materialization.
3. **Normalized derived rows:** player-season-team, optional player-game, team-season, and opponent-strength tables with standardized IDs, units, season labels, and null semantics.
4. **Features:** model-ready aggregates generated by versioned transformations from the derived rows.

The pipeline must support two modes:

- **Build mode:** fetch/read PBP, process it in chunks, calculate opponent strength, and write compact derived rows.
- **Score mode:** load the compact derived rows and generate features and grades without reading PBP.

This makes it possible to reproduce an old model, audit an input, and repair a transformation without making PBP a permanent query dependency.

### 5.5 PBP-to-row processing architecture

The PBP compiler should follow this sequence:

1. Validate the source schema and map source fields to a canonical play schema.
2. Resolve game, team, opponent, and player IDs.
3. Normalize play type, possession, yards, touchdowns, turnovers, penalties, and scoring state.
4. Derive play-level values needed by the model, such as EPA, success, explosiveness, and opportunity counts.
5. Update player, team, and opponent aggregate state as each chunk is processed.
6. Materialize player-game and team-game summaries only if configured for retention; otherwise roll them directly into season state.
7. Estimate opponent strength using the defined historical cutoff and adjustment method.
8. Write compact adjusted player-season rows and quality summaries.

The compiler should be restartable. A manifest should record each processed source file, season, chunk, parser version, and output partition so an interrupted run does not require a full rebuild.

### 5.6 Canonical play schema

The minimum canonical play record should define:

- `game_id`, `season`, `week`, `date`, `drive_id`, and `play_id`.
- `offense_team_id`, `defense_team_id`, `possession_team_id`, and field position when available.
- `primary_player_id` plus role-specific player IDs for passer, rusher, receiver, tackler, and interceptor when available.
- Play type and outcome: pass attempt, completion, target, rush, sack, interception, fumble, touchdown, penalty, and nullified-play flag.
- Raw yards, adjusted yards, air yards or depth of target where available, and score differential.
- Derived value fields: EPA, success indicator, explosive-play indicator, and red-zone indicator.

Every derived value must document whether it includes garbage-time, nullified plays, sacks, scrambles, laterals, and accepted penalties. These choices should be configuration, not hidden code behavior.

### 5.7 Storage and retention policy

Storage pressure should be managed as a first-class requirement, not optimized after the schema is built.

- Process one source file, game batch, or season partition at a time.
- Keep only numeric IDs in derived rows; store names and labels in dimension tables.
- Write compressed columnar files, partitioned by season and position or row type.
- Avoid repeating raw play text, URLs, school names, and source payloads in every player row.
- Retain counts and denominators, not the individual observations that produced them.
- Maintain a small audit sample of source plays and aggregate checksums for debugging.
- Make full raw PBP retention configurable: `discard_after_build`, `cold_archive`, or `retain_for_research`.
- Track bytes per season, rows per player-season, and temporary peak disk usage in pipeline tests.

The default production path should be able to rebuild the durable player rows from a source cache without requiring a large permanent local PBP database.

## 6. Proposed data model

The first implementation can use Parquet files or a relational database. The logical schema should include:

### Core entities

- `players`: canonical identity and biographical fields.
- `player_aliases`: source-specific names and IDs.
- `games`: compact game metadata, teams, season, week, and source lineage.
- `college_seasons`: one player-season-team-position row for participation and team context, with an all-teams rollup where needed.
- `player_season_raw`: compact unadjusted aggregates produced from PBP, such as opportunities, yards, EPA, success, explosive plays, and touchdowns.
- `player_season_adjusted`: opponent-strength adjusted aggregates and the adjustment metadata used to calculate them.
- `player_game`: optional compact game-level aggregates, retained only when enabled for QA or research.
- `team_season_raw`: team offensive and defensive aggregates used to calculate strength.
- `team_season_opponent_strength`: opponent ratings by metric family, phase, season, and cutoff.
- `team_fpi_end_of_year`: one compact ESPN-derived FPI/efficiency row per team-season for the model-facing feature store, generated from the weekly source cache.
- `team_fpi_weekly`: optional ESPN-derived weekly source cache used to rebuild end-of-year rows; retained outside the primary model input layer.
- `college_passing`, `college_rushing`, `college_receiving`: non-PBP supplemental season-level statistics when the PBP source does not cover a required field.
- `college_athletic_testing`: combine, pro-day, and verified testing observations.
- `college_context`: conference, team strength, teammate context, and schedule-related fields.
- `draft_results`: draft year, round, pick, team, and position.
- `nfl_seasons`: games, starts, snaps, touches, targets, fantasy points, and positional finishes.
- `source_records`: source, retrieval timestamp, source key, checksum, and parser version.
- `data_quality_issues`: missingness, conflicts, unresolved identity, and manual decisions.

PBP itself is not a required durable entity in the primary model store. If it is retained, keep it in a separately managed archive with a source manifest and retention policy. The normalized player rows must contain enough lineage to identify the source snapshot and compiler version that produced them.

### Compact player-season row

The principal model row should be wide enough to avoid repeated joins, but explicit enough to support auditing. Its key should be `player_id`, `season`, `team_id` or `all_teams`, and `position`. It should include:

- Identity: `player_id`, season, class year, position, school, and team.
- Opportunity: snaps or participation proxy, pass attempts, routes/targets where available, carries, receptions, and red-zone opportunities.
- Production: yards, touchdowns, first downs, explosive plays, and fantasy scoring components.
- Efficiency: EPA per play/opportunity, success rate, explosive rate, yards per opportunity, and turnover/error rates where applicable.
- Opponent-adjusted versions of each supported metric.
- Sample sizes and denominators for every rate.
- Strength-adjustment method and version.
- Missingness, coverage, and data-quality flags.

Do not store only rates. Counts and denominators are required to distinguish a strong rate over 10 opportunities from the same rate over 200 opportunities.

### Minimum adjusted-row contract

Every `player_season_adjusted` row should expose the following groups of fields:

| Field group | Examples |
|---|---|
| Identity | `player_id`, `season`, `team_id`, `position`, `row_scope` |
| Coverage | games, plays, opportunities, source coverage, missingness flags |
| Raw values | carries, targets, yards, touchdowns, EPA, success rate, explosive rate |
| Adjusted values | opponent-adjusted yards, EPA, success rate, explosive rate, touchdown/first-down rates |
| Adjustment evidence | opponent metric, opponent rating, rating sample size, shrinkage weight, `strength_cutoff`, method version |
| Lineage | source manifest ID, parser version, aggregate checksum, feature schema version |

The row must distinguish zero from missing, and a player with no qualifying PBP coverage must not be silently represented as a zero-production player.

### Feature snapshot

Every model input should be stored as a versioned snapshot containing:

- `player_id` and evaluation date.
- Draft year and position.
- Feature values and missingness indicators.
- Feature pipeline version.
- Data cutoff date.
- Model version.
- Predicted outcomes, grade, tier, rank, and confidence.

## 7. Feature engineering plan

Start with transparent, stable features. Add complexity only when it improves out-of-sample results.

### 7.1 Opponent-strength adjustment

Opponent strength must be metric-specific. A team can be strong against the run, average against the pass, and unusually vulnerable to explosive plays. Do not use one overall defensive ranking to adjust every player statistic.

For each season, phase, and metric family, calculate a team defensive allowance or prevention rating from PBP. Initial metric families should include:

- Rushing EPA and success rate allowed.
- Passing EPA and success rate allowed.
- Explosive-play rate allowed.
- Touchdown and first-down rate allowed.
- Sack, interception, and pressure proxies where the source supports them.

Recommended V1 procedure:

1. Aggregate team defensive outcomes by opponent, phase, and metric.
2. Estimate opponent ratings with shrinkage toward the league or conference mean so small samples do not create extreme adjustments.
3. For each player-game contribution, estimate the expected neutral-opponent value for that opportunity profile.
4. Convert the observed value into an adjusted value. Use additive residuals for EPA-like measures and multiplicative or ratio adjustments for rates and yardage measures.
5. Aggregate adjusted contributions into player-season rows using the actual opportunity counts as weights.
6. Store the raw value, adjusted value, opponent rating, sample size, shrinkage weight, and method version together.

The initial implementation should compare two transparent methods:

- **Allowance multiplier:** compare the opponent’s adjusted allowance with the league average, shrink the multiplier toward 1.0, and apply it to the player’s observed rate or yardage.
- **Regularized residual model:** estimate outcome as a function of offensive team, defensive opponent, game context, and play type, then use the opponent-neutral prediction or residual as the adjusted value.

Select the method by historical out-of-sample stability and interpretability. A future version can use hierarchical models, but the first version must make an adjustment traceable at the row level.

### 7.2 Leakage and timing rules for opponent strength

Every adjustment row needs a `strength_cutoff` and `strength_version`. At minimum:

- Exclude the target game from the opponent’s strength estimate so the player’s performance cannot mechanically affect the adjustment applied to that same performance.
- For prospective weekly or in-season use, use only games before the target game.
- For a final pre-draft prospect grade, a full-season strength estimate may be used only if the target game is still excluded and the feature definition documents that choice.
- Never use NFL outcomes, draft information, or later-season data in a pre-draft college feature.

Store the number of games and plays behind each opponent estimate, along with the amount of shrinkage. If coverage is too low, fall back to a broader estimate and set a quality flag rather than emitting an apparently precise adjustment.

### 7.3 Common features

- Career games, seasons, and games per season.
- Age at draft and age by season.
- Final-year and career production.
- Production trend: final year versus prior years.
- Share-based metrics rather than raw totals where team-level denominators are available.
- Missingness indicators for testing, advanced tracking, or incomplete seasons.
- Competition/team context features with explicit definitions.

### 7.4 Position examples

**Quarterback**

- Passing efficiency, adjusted completion rate if available, yards per attempt, touchdown/interception rate, sack rate, rushing value, rushing share, and final-year volume.
- Separate passing production from rushing production so the model can reflect fantasy scoring differences.

**Running back**

- Rushing share, receiving share, receptions per game, explosive-run rate, yards after contact if available, goal-line/rushing-touchdown share, and age-adjusted production.

**Wide receiver**

- Receiving market share, dominator-style production, yards per route or target where available, reception quality, touchdown share, breakout age, final-year role, and multi-season consistency.

**Tight end**

- Receiving share, receptions per game, age-adjusted production, blocking/route participation proxy if available, touchdown share, and development trend.

### 7.5 Feature discipline

For each feature, document:

- Definition and formula.
- Unit and denominator.
- Required source fields.
- Treatment of missing values.
- Whether it is available pre-draft or post-draft.
- Expected direction of relationship, if known.
- Version and tests.

Avoid combining highly correlated features without measuring whether they create instability. Winsorize or transform extreme values where appropriate, and preserve the raw feature for auditing.

## 8. Modeling approach

### Phase 1: transparent baselines

Implement position-specific baseline models first:

- Simple weighted score using a small set of expert-selected features.
- Regularized linear or ordinal regression.
- Historical position-average baseline.
- Draft-capital-only baseline for post-draft comparison.
- Market-only baseline when ADP or consensus rankings are available.

These baselines establish whether the collegiate data adds signal.

### Phase 2: supervised prediction

Compare a small set of interpretable models:

- Regularized linear regression for continuous fantasy outcomes.
- Logistic regression for threshold outcomes.
- Gradient-boosted trees for nonlinear relationships and interactions.
- Survival or time-to-event modeling if multi-season usability becomes a central target.

Use a model registry containing model type, feature version, training classes, target definition, hyperparameters, and evaluation results.

### Phase 3: ensemble and calibration

Only after the baselines are established:

- Blend models if this improves rolling out-of-sample performance.
- Calibrate probabilities using a method appropriate for the sample size.
- Estimate uncertainty with bootstrap resampling, ensembles, or prediction intervals.
- Preserve the raw model outputs alongside the final grade.

The first release should favor robust rankings and honest uncertainty over a complex black box.

## 9. Evaluation design

### 9.1 Time-based validation

Use draft classes as the unit of evaluation. Train on earlier classes and test on later classes. Do not randomly split player rows across train and test because that can leak era, source, or class-specific information.

Recommended evaluation modes:

- Leave-one-draft-class-out validation when the historical sample is small.
- Expanding-window validation for realistic “train on the past, predict the next class” behavior.
- A final untouched holdout class or group of classes.

### 9.2 Metrics

Report metrics separately by position and target:

- Spearman rank correlation.
- Kendall rank correlation where useful.
- Precision among the top 5, 10, and 20 prospects.
- Hit rate for predefined fantasy thresholds.
- Mean absolute error or rank error for continuous outcomes.
- Brier score and calibration plots for probabilities.
- Improvement over historical-average, draft-capital, and market baselines.

Also track whether the model is overly concentrated in one class, school, conference, archetype, or athletic profile.

### 9.3 Data leakage checks

Add tests that reject features using information unavailable at the evaluation cutoff, including:

- NFL draft capital in a pre-draft model.
- Post-draft team or depth-chart fields in a pre-draft model.
- Future NFL seasons in training features.
- Revised statistics that were not available at the historical cutoff, if backtesting requires real-time fidelity.
- Manual rankings that were created after the outcome occurred.

Add PBP compiler invariants as well:

- Every counted play maps to one valid game, offense, defense, and season.
- Nullified plays do not contribute to metrics unless the metric explicitly requires them.
- Offensive and defensive team totals reconcile at the game level where the source definition allows it.
- Player opportunity totals do not exceed the corresponding team opportunity totals.
- A target game is absent from the opponent-strength sample used to adjust that game.
- Reprocessing the same input is idempotent and produces the same aggregate checksums.
- The adjusted output preserves raw counts, denominators, source coverage, and adjustment version.
- Temporary PBP storage stays below the configured peak budget.

## 10. Grade and output design

Each prospect report should include:

- Prospect name, position, class, and evaluation date.
- Overall grade on a defined scale, such as 0–100.
- Position rank and overall rookie rank.
- Tier.
- Predicted outcomes for years 1–3.
- Probability of reaching each threshold.
- Confidence/data completeness score.
- Strengths, risks, and the three to five features that most influenced the result.
- Separate pre-draft talent score and post-draft situation adjustment when applicable.
- Source links or source identifiers for material inputs.

Example grade interpretation:

| Grade | Suggested interpretation |
|---:|---|
| 90–100 | Rare profile; strong dynasty priority absent extreme situation concerns |
| 80–89 | Strong prospect; meaningful long-term dynasty appeal |
| 70–79 | Fantasy starter-caliber prospect with clear strengths and notable questions |
| 60–69 | Developmental or situation-sensitive prospect |
| Below 60 | Limited evidence or low projected dynasty value |

The cutoffs should be calibrated against historical distributions rather than treated as universal truths.

## 11. Application and workflow

The initial interface can be a command-line workflow plus generated CSV/HTML reports. It should expose separate build and score commands:

### Build mode

1. Download or open a source PBP partition.
2. Validate schema and record source metadata.
3. Resolve game, team, opponent, and player identities.
4. Stream PBP into aggregate state without writing a permanent play table.
5. Calculate raw team and player aggregates.
6. Estimate opponent strength with the configured cutoff and shrinkage method.
7. Materialize compact adjusted player-season rows and quality summaries.
8. Persist manifests, checksums, and feature/adjustment versions.
9. Release temporary PBP state according to the retention policy.

### Score mode

1. Load compact player-season and context rows.
2. Generate a versioned feature set.
3. Train or load the selected model.
4. Score the new rookie class.
5. Export rankings, player reports, diagnostics, and data-quality warnings.

Possible later interfaces include a dashboard, sortable prospect table, player comparison page, and draft-class history explorer. The underlying pipeline should remain usable without the UI.

## 12. Suggested repository structure

```text
dynasty-model/
├── data/
│   ├── raw/                 # Immutable downloaded source files
│   ├── normalized/          # Standardized tables
│   └── features/            # Versioned model inputs
├── docs/
│   ├── data-dictionary.md
│   ├── source-register.md
│   └── modeling-decisions.md
├── src/
│   ├── ingest/              # Source adapters, chunking, and validation
│   ├── pbp/                 # Canonical play parsing and play-derived values
│   ├── aggregate/           # Streaming player/team/game aggregation
│   ├── opponent/            # Strength estimates and adjustment methods
│   ├── identity/            # Player matching and review queue
│   ├── normalize/           # Schema and unit normalization
│   ├── features/            # Position-specific feature generation
│   ├── models/              # Training, scoring, calibration
│   ├── evaluation/          # Time-based backtests and reports
│   └── reports/             # Rankings and player explanations
├── tests/
├── notebooks/               # Exploratory work only
├── configs/                 # Scoring, source, and model configuration
├── pyproject.toml
└── README.md
```

## 13. Implementation milestones

### Milestone 0 — finalize the specification

- Select fantasy scoring format and roster assumptions.
- Define the primary and secondary outcomes.
- Select the first historical draft classes.
- Decide whether V1 is pre-draft only or includes a post-draft adjustment.
- Approve source and licensing assumptions.

**Exit criteria:** a written target definition, source register, and data dictionary.

### Milestone 1 — build the data foundation

- Implement source manifests, retention configuration, and storage accounting.
- Implement canonical play, game, team, and player schemas.
- Create canonical player IDs and alias mappings.
- Ingest a small historical PBP slice end to end.
- Add schema, row-count, duplicate, range, nullified-play, and identity tests.

**Exit criteria:** the same PBP input produces the same compact aggregate output, storage usage is measured, and known data issues are visible rather than silently dropped.

### Milestone 2 — build the PBP compiler and adjustment layer

- Stream PBP in chunks and update aggregate state.
- Derive play-level values and opportunity counts.
- Calculate team defensive allowances and opponent-strength estimates.
- Produce raw and adjusted player-game/player-season rows.
- Add leave-one-game-out and cutoff-aware leakage tests.
- Compare allowance multipliers with regularized residual adjustments.

**Exit criteria:** a season can be processed without a permanent play-level table, and every adjusted player-season metric can be traced to its raw value, opponent estimate, denominator, and method version.

### Milestone 3 — create features and baselines

- Implement common features and one position first, preferably wide receiver or running back based on PBP coverage.
- Add missingness handling and feature documentation.
- Train transparent baseline models using adjusted and unadjusted features.
- Produce a first ranked report with explanations.

**Exit criteria:** a new draft class can be scored from compact rows and the value added by opponent adjustment is measurable against the unadjusted baseline.

### Milestone 4 — expand by position

- Add quarterback, running back, wide receiver, and tight end pipelines.
- Validate position-specific formulas and denominators.
- Compare feature coverage and data quality by position.

**Exit criteria:** each position has a functioning baseline and a documented list of known limitations.

### Milestone 5 — backtest and model selection

- Run expanding-window and leave-one-class-out evaluations.
- Compare baselines against supervised models.
- Investigate era effects, missingness bias, and overfitting.
- Select models by out-of-sample performance, stability, interpretability, and calibration.

**Exit criteria:** model cards with metrics, validation design, feature versions, and known failure modes.

### Milestone 6 — draft context and usable reports

- Add draft capital and situation as separate post-draft components.
- Add player reports, ranking exports, and data-quality warnings.
- Add a repeatable refresh command and release checklist.

**Exit criteria:** the workflow can generate a complete rookie board from a clean environment with documented inputs.

### Milestone 7 — ongoing research loop

- Track each class prospectively.
- Compare model, expert, ADP, and draft-capital performance.
- Refit only on a scheduled cadence.
- Review feature additions using a preregistered evaluation plan where practical.

**Exit criteria:** a repeatable annual update process with historical predictions preserved.

## 14. Quality, reproducibility, and governance

- Pin dependency versions and record model/data versions in every output.
- Use deterministic seeds where randomness is involved.
- Keep raw data immutable and do not overwrite prior feature snapshots.
- Log source retrieval dates, parser versions, and data transformations.
- Add automated tests for schema, identity, units, missingness, feature formulas, and leakage.
- Add PBP reconciliation, opponent-cutoff, idempotence, aggregate-checksum, and storage-budget tests.
- Keep a changelog for feature and target-definition changes.
- Do not present model estimates as facts when the underlying data is incomplete.
- Document source terms and avoid redistributing data where permission does not allow it.
- Store manual corrections in a reviewable table rather than editing source files.

## 15. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Inconsistent source coverage | Biased or incomplete grades | Source hierarchy, coverage report, missingness flags, fallback sources |
| Player identity collisions | Incorrect career aggregates | Canonical IDs, source IDs, ambiguous-match review queue |
| Small historical sample | Overfitting and unstable grades | Simple models, position-specific validation, bootstrap uncertainty |
| Era and rule changes | Misleading cross-era comparisons | Era features, normalization, rolling validation, sensitivity analysis |
| Changing data definitions | Broken trends | Versioned formulas and data dictionary |
| Selection bias in observed NFL players | Inflated success estimates | Include draft-eligible and low-outcome players where possible; report sample construction |
| Injury and opportunity noise | Talent and situation conflation | Separate talent grade from opportunity/situation adjustment |
| Data leakage | Unrealistic backtest results | Cutoff-aware feature registry and automated leakage tests |
| PBP schema or definition changes | Silent shifts in player metrics | Canonical schema adapter, source versioning, reconciliation tests, parser version in every output |
| Opponent adjustment instability | Over-correction from small samples | Metric-specific shrinkage, sample-size fields, neutral fallback, method comparison |
| Excessive intermediate storage | Pipeline failure or high operating cost | Chunk processing, compressed columnar output, configurable retention, peak-storage tests |
| False precision | Poor fantasy decisions | Tiers, confidence, intervals, and explanation fields |
| Source availability or terms changes | Pipeline failure or compliance issue | Source register, cached raw data, adapters, legal/terms review |

## 16. Immediate next steps

1. Select a small PBP source slice, such as one season or a few teams, for the compiler pilot.
2. Inventory the source’s play definitions, player IDs, coverage, terms, and access method.
3. Define the canonical play schema and the exact treatment of nullified plays, sacks, scrambles, penalties, and garbage time.
4. Set the storage retention mode and a peak temporary-storage budget.
5. Implement streaming aggregation into raw player/team rows without a permanent play table.
6. Implement one opponent-strength family first, such as rushing success rate allowed, with leave-one-game-out adjustment.
7. Compare adjusted and unadjusted player-season rows before adding prospect modeling.
8. Confirm the scoring format, roster assumptions, and target fantasy outcomes.
9. Choose the first position and historical draft classes for the pilot.

## 17. 2025 pilot status

The first implementation pass is scoped to the 2025 season:

- End-of-year team FPI is materialized for 2010–2025 in `data/team_fpi_end_of_year.parquet`.
- `scripts/ingest_player_2025.py` is ready to cache 2025 PBP, play participants, rosters, schedules, player box scores, and advanced passing/rushing/receiving tables.
- The pilot emits compact player-game, raw player-season, and FPI-neutralized player-season Parquet outputs.
- The published advanced player tables are the initial correctness baseline; the retained PBP and participant assets are reserved for the direct streaming compiler and reconciliation tests.
- The current environment could not materialize the GitHub source assets because DNS resolution for `github.com` failed. No partial source files or fabricated 2025 player rows were retained.
- `scripts/ingest_player_range.py` now parameterizes the validated season parser for 2014–2025 and combines the per-season compact outputs; the first 2014 fetch attempt is currently waiting on GitHub DNS availability.

When network access is available, run `python3 scripts/ingest_player_2025.py`; after the first successful build, use `--skip-download` for deterministic rebuilds from the checked source cache.

## 18. Comments and critiques

Use this section to record changes, disagreements, missing requirements, and decisions. Please leave comments in the format below so they can be incorporated into the next revision.

### Open questions

- [ ]

### Concerns or critiques

- [ ]

### Decisions to make

- [ ]

### Proposed changes

- [ ]

### Accepted decisions / resolved comments

- [ ]

