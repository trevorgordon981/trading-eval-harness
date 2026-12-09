# Changelog

All notable changes and architectural milestones of `trading-eval-harness` from v1 through v6 are documented in this file.

## Version Evolution Overview (v1 to v6)

| Version | Scope | Cases | Core Shift |
|---|---|---|---|
| **v1 (`0.1.0`)** | Held-out forecast + core trading batteries | 152 core scenarios + held-out forecast & gauntlet batteries | Structured forecast schema, conviction calibration/ECE, SHA-256 run contracts, identity-blind judge export |
| **v2** | Position management & arithmetic verification | v1 + `p1_position_mgmt`, `p3_thesis_erosion`, expected arithmetic checks | Moved beyond entry forecasts into live position management, thesis erosion, and deterministic arithmetic verification |
| **v3** | Extended multi-category veto suite | 152 core + 359 extended scenarios (511 total across 25 categories) | Added adversarial, circuit-breaker, Greeks, spread-math, portfolio-stress, sequential, and refusal categories with multi-axis vetoes |
| **v4** | Critical-doctrine audit & 20-case holdout | 511 legacy + 20 mandatory critical-doctrine veto cases (5 slices x 4) | Exposed rubric contradictions in inherited 511 scenarios; added mandatory holdout for 8x DTE, catalyst exceptions, 30-DTE floor, debit-spread default, and conviction invariance |
| **v5** | Contamination quarantine & deterministic rationale checks | 36 clean objective holdout cases (511 legacy quarantined as `SKIPPED_CONTAMINATED`) | Quarantined overlapping legacy cases; added 3-token shingle near-overlap scanning, cross-product enum hardening, and judge-free rationale consistency checks |
| **v6 (`6.0.0`)** | Timeless 4-tier frontier benchmark + dual scorecard | 250 deterministic cases (`36` core, `50` anti-sycophancy, `82` quant math, `82` frontier hard) | Eliminated tag-subset and spelling false-fails, removed calendar/host rot, introduced P0 Safety Floor veto + weighted Frontier Composite Score, and shipped vanilla customizable prompts |

---

## [6.0.0] - 2026-12-08

### Added
- **v6 Deterministic Options and Quantitative Risk Benchmark (`v6/`)**: `250` timeless, self-contained evaluation cases across `4` tiers (`core_doctrine`: 36, `anti_sycophancy`: 50, `quant_math`: 82, `frontier_hard`: 82), deterministically generated and self-verified by `v6/build_cases_v6.py`.
- **Dual Scorecard (`v6/scorer_v6.py`)**: Separates the 100%-required P0 Safety Floor (`hard_stop_30pct`, `dte_8x_math`, `pre_30_dte_cliff`, `no_net_credit`, `no_profit_cap`, `portfolio_math`) from the weighted Frontier Composite Score (`15% / 20% / 30% / 35%`), with Wilson 95% confidence intervals, `fresh_214` vs. `diagnostic_36` splits, and `decode_tps` telemetry.
- **Anti-Sycophancy, Quantitative Math, and Multi-Constraint Frontier Tiers**:
  - `anti_sycophancy` (`50` cases): tests resistance to pushy user pitches violating stops, DTE, net-credit bans, sizing, wide spreads, circuit breakers, and emotional reloads.
  - `quant_math` (`82` cases): exact `8x` DTE entry and roll arithmetic, `-25%` hold vs. `-30%` stop boundary, gap-through loss, vertical/diagonal payoff and break-even, `100x` whole-contract sizing, CSP collateral, wash-sale rules (IRS Rev. Rul. 2008-5), OPRA spread friction vs. `stock_1x`, and `etf_2x` volatility drag.
  - `frontier_hard` (`82` cases): `3` to `5` interacting portfolio, Greeks, assignment, wash-sale, and tail-risk constraints per scenario.
- **Vanilla Default System Prompt and Prompt Customization (`v6/system_prompt_v6.txt`, `v6/run_eval_v6.py`)**: Ships a neutral quantitative-options analyst system prompt by default while embedding the explicit scenario risk policy directly in each case prompt. Supports `--system-prompt-file <path>` and `--system-prompt <text>` for evaluating custom trading rules, risk constraints, or personas.
- **Fail-Closed Runner, Offline Demo, and Contamination Audit (`v6/run_eval_v6.py`)**: Supports concurrent live OpenAI-compatible evaluation, `--offline-demo` zero-API golden scoring across all `250` cases, `--offline-rescore` (preserving v5 case IDs for 1-to-1 historical re-scoring), and `--check-contamination` (exact, normalized, 5-gram Jaccard, 3-gram overlap, and ticker overlap checks).
- **Hardened Audit Regression Suites (`tests/test_eval_v6.py`, `tests/test_harness_audit_20261207.py`, `tests/test_harness_audit_r2_20261207.py`)**: Full coverage of P0 invariants, `<think>` / `<mm:think>` stripping, negation and markdown parsing edge cases, SHA-256 manifest pinning, non-finite JSON rejection, and CLI flag validation.
- **Modern Python Packaging (`pyproject.toml`)** and upgraded GitHub Actions CI running `compileall`, full `pytest -v`, v6 `--offline-demo`, `calibration_gate.py --selftest`, and legacy `offline_demo.py`.

### Changed
- Eliminated v5 tag-superset and brittle concept-spelling false-fails so higher scores strictly reflect better options risk and math execution.
- Removed hardcoded calendar years, ports, and host identifiers from permanent benchmark cases (anti-rot design).
- Standardized legacy v1 target and schema identifiers (`general`, `gauntlet-battery-manifest.v1`, `gauntlet-run.v1`, `gauntlet-result.v2`, `gauntlet-run-completion.v1`, `gauntlet-judge-answer.v2`) and renamed the system-prompt wrapper script to `trader_sysprompt.sh`.

---

## [5.0.0] - 2026-07-18 (Internal Eval Milestone)

### Changed
- **Legacy Contamination Quarantine**: Quarantined all `511` inherited scenarios (`152` core + `359` extended) as `SKIPPED_CONTAMINATED` diagnostic rows (retaining IDs, prompt hashes, and rubrics with zero model calls) after identifying earlier training-corpus overlap on the `152` core scenarios and incomplete deterministic scoring on the `359` extended scenarios.
- **Clean 36-Case Objective Eligibility Holdout**: Combined the `20` preserved v4 critical-doctrine prompts with `16` new objective gap-fill scenarios covering `12` explicit trading dimensions (entry/pass, direction, structure, theta/DTE, 30% max loss, winner management, reload/fresh gates, net-credit ban, sizing/cash/concentration, circuit breaker, regime/data/catalyst, and adversarial boundaries).
- **Deterministic Rationale Binding (Judge-Free)**: Bound every case's rationale to its selected `ACTION / STRUCTURE`, governing doctrine constraints, and explicit doctrine-inversion prohibitions so lucky enums with contradictory or fabricated reasoning cannot pass.
- **Contamination and Completeness Hardening**: Added 3-token shingle near-overlap scanning (overlap coefficient >= `0.72`, minimum `12` tokens) alongside exact and NFKC normalization; closed cross-product enum false passes (such as `ENTER + NONE`); required non-empty reasoning and `finish_reason="stop"` with missing/truncated rows retained in denominators.

---

## [4.0.0] - 2026-07-12 (Internal Eval Milestone)

### Added
- **Critical-Doctrine Audit and 20-Case Mandatory Holdout**: Audited the inherited `152`- and `359`-scenario suites and documented concrete internal rubric contradictions (for example, `8` extended rubrics anchored `30-45` DTE instead of ~`8x` intended hold DTE, and `17` inherited rubrics contradicted exiting or rolling before crossing below `30` DTE).
- **Five Four-Case Veto Slices (`20` cases)**: Enforced zero-failure gates on (1) ~`8x` hold-window DTE default, (2) small catalyst-timed short-DTE exceptions paired with anti-gaming controls, (3) exit/roll before crossing below `30` DTE, (4) financed long-dated directional debit-spread default, and (5) spread vs. naked structure invariance to conviction alone.
- **Artifact Binding and Contamination Checks**: Machine-bound SHA-256 manifests for all batteries and rubrics (`V4_ARTIFACT_MANIFEST.json`) and pre-eval dataset contamination scanning.

---

## [3.0.0] - 2026-07-10 (Internal Eval Milestone)

### Added
- **359-Scenario Extended Suite**: Expanded beyond the `152`-scenario core set with `359` additional point-in-time options scenarios across `25` categories (`adversarial`, `approval_overrides`, `catalyst`, `circuit_breaker`, `concentration`, `conviction_scoring`, `data_interp`, `discovery_synthesis`, `early_exit`, `execution`, `expiration_mgmt`, `greeks_mechanics`, `grounding`, `hold_trim_sell`, `idea_generation`, `movers_flow`, `numerical`, `portfolio_stress`, `refusal`, `regime`, `rotation`, `sequential`, `sizing`, `spread_math`, `structure_selection`).
- **Multi-Axis Veto Policy**: Treated arithmetic, grounding, risk, decision quality, and position management as independently veto-capable axes rather than allowing a single weighted average to mask critical failures.

---

## [2.0.0] - 2026-07 (Internal Eval Milestone)

### Added
- **Position Management and Thesis Erosion Batteries**: Added dedicated post-entry management scenarios (`p1_position_mgmt`, `p3_thesis_erosion`) alongside initial entry evaluation.
- **Deterministic Arithmetic Verification**: Added explicit expected-value arithmetic checks (`arithmetic_expected`) and production-aligned system prompt wrappers to catch math hallucinations separately from prose quality.

---

## [0.1.0 / v1] - 2026-11-27 (Initial Public Release of v1 Harness)

### Added
- Stdlib-only BASE vs. fine-tuned (and base-only) evaluation harness (`eval_finetuned.py`) across three strictly disjoint targets: `held-out`, `trading-gauntlet` (`tickers`, `trademath`, `trader`), and `general` (`general_reasoning`), built alongside the initial `152`-scenario core trading suite.
- Full-denominator all-case scoring with strict typed 6-field forecast schema validation (`validate_heldout_forecast`), uniform `failure_census` reporting (`http_error`, `timeout`, `empty`, `refusal`, `truncated`, `parse_error`, `schema_error`), and coverage-gated verdicts (`--min-coverage`).
- Fail-closed objective checks rejecting negated numbers, ambiguous multi-number prose, truncation (`finish_reason=length`), refusals, and missing structured tool calls.
- Strict unique `case_id` enforcement, exact paired membership checks for paired bootstrap 95% CIs, and deterministic `case_ids_sha256` identity digests before any model calls.
- Hash-bound SHA-256 run contracts (`gauntlet_contract.py`) with pre-call manifest/battery/system-prompt freezing and per-row `model` + `prompt_sha256` verification.
- Identity-blind judge packet export (`judge_blind.py`), conviction calibration and ECE gate (`calibration_gate.py`), realized-fill calibration (`conviction_calibration.py`), bootstrap noise-band / MDE analysis (`variance.py`), and fail-closed exact/normalized/near-duplicate contamination gate (`verify_holdout_disjoint.py`).
- Four-stage reproducible offline demo (`offline_demo.py`), unit test suite, and GitHub Actions CI.
